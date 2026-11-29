#include <cuda_runtime.h>
#include <stdint.h>

// One thread owns a storage byte for a batch instance during writes. Multiple
// ports are resolved inside that thread, avoiding sub-byte and same-address races.
struct Desc {
    int width, size, abits, offset, nr, nw, bytes;
    const int *ren, *rst, *ra, *rq, *we, *wa, *wd, *ce, *rv, *trans, *coll, *prio;
    __device__ Desc(const int* p) {
        width=p[0]; size=p[1]; abits=p[2]; offset=p[3]; nr=p[4]; nw=p[5]; bytes=p[6];
        ren=p+7; rst=ren+nr; ra=rst+nr; rq=ra+nr*abits;
        we=rq+nr*width; wa=we+nw*width; wd=wa+nw*abits;
        ce=wd+nw*width; rv=ce+nr; trans=rv+nr*width;
        coll=trans+nr*nw; prio=coll+nr*nw;
    }
};

__device__ int address(const uint8_t* v, const int* bits, int abits) {
    unsigned a=0;
    for (int i=0; i<abits; ++i) a |= unsigned(v[bits[i]] & 1) << i;
    return int(a);
}

__device__ bool active(const Desc& d, const uint8_t* v, int w, int addr, int bit) {
    return v[d.we[w*d.width+bit]] && address(v,d.wa+w*d.abits,d.abits)-d.offset == addr;
}

// -1 = no write, -2 = an unordered collision (undefined -> zero).
__device__ int winner(const Desc& d, const uint8_t* v, int addr, int bit) {
    int found=-1;
    for (int w=0; w<d.nw; ++w) {
        if (!active(d,v,w,addr,bit)) continue;
        bool suppressed=false;
        for (int j=0; j<d.nw; ++j)
            if (d.prio[j*d.nw+w] && active(d,v,j,addr,bit)) suppressed=true;
        if (!suppressed) {
            if (found != -1) return -2;
            found=w;
        }
    }
    return found;
}

__device__ bool effective(const Desc& d, const uint8_t* v, int w, int addr, int bit) {
    if (!active(d,v,w,addr,bit)) return false;
    for (int j=0; j<d.nw; ++j)
        if (d.prio[j*d.nw+w] && active(d,v,j,addr,bit)) return false;
    return true;
}

__device__ void read_elements(const uint8_t* V, const uint8_t* mem, const int* meta,
                         uint8_t* next, int batch, int cols, int64_t start, int64_t stride) {
    Desc d(meta);
    int64_t total=int64_t(batch)*d.nr*d.width;
    for (int64_t i=start; i<total; i+=stride) {
        int bit=i%d.width, r=(i/d.width)%d.nr, b=i/(d.width*d.nr);
        const uint8_t* v=V+int64_t(b)*cols;
        bool en=v[d.ren[r]];
        uint8_t value=v[d.rq[r*d.width+bit]];
        int addr=address(v,d.ra+r*d.abits,d.abits)-d.offset;
        if (en) {
            value=0;
            if (addr>=0 && addr<d.size) {
                value=(mem[(int64_t(b)*d.size+addr)*d.bytes+bit/8]>>(bit%8))&1;
                int w=winner(d,v,addr,bit);
                if (w>=0 && d.trans[r*d.nw+w]) value=v[d.wd[w*d.width+bit]];
                if (w==-2) {
                    for (int j=0; j<d.nw; ++j)
                        if (d.trans[r*d.nw+j] && effective(d,v,j,addr,bit)) value=0;
                }
                for (int j=0; j<d.nw; ++j)
                    if (d.coll[r*d.nw+j] && active(d,v,j,addr,bit)) value=0;
            }
        }
        if (v[d.rst[r]] && (en || !d.ce[r])) value=d.rv[r*d.width+bit];
        next[i]=value;
    }
}

__device__ void write_elements(const uint8_t* V, uint8_t* mem, const int* meta,
                               int batch, int cols, int64_t start, int64_t stride) {
    Desc d(meta);
    int64_t total=int64_t(batch)*d.bytes;
    for (int64_t i=start; i<total; i+=stride) {
        int byte=i%d.bytes, b=i/d.bytes;
        const uint8_t* v=V+int64_t(b)*cols;
        for (int w=0; w<d.nw; ++w) {
            int addr=address(v,d.wa+w*d.abits,d.abits)-d.offset;
            if (addr<0 || addr>=d.size) continue;
            int64_t idx=(int64_t(b)*d.size+addr)*d.bytes+byte;
            uint8_t value=mem[idx];
            for (int k=0; k<8 && byte*8+k<d.width; ++k) {
                int bit=byte*8+k, best=winner(d,v,addr,bit);
                if (best==-1) continue;
                int newbit=best<0 ? 0 : v[d.wd[best*d.width+bit]];
                value=(value & ~(1u<<k)) | ((newbit&1)<<k);
            }
            mem[idx]=value;
        }
    }
}

// Legacy per-cell entry points remain useful for differential checks.
__global__ void read_ram(const uint8_t* V, const uint8_t* mem, const int* meta,
                         uint8_t* next, int batch, int cols) {
    read_elements(V,mem,meta,next,batch,cols,
                  int64_t(blockIdx.x)*blockDim.x+threadIdx.x,int64_t(blockDim.x)*gridDim.x);
}
__global__ void write_ram(const uint8_t* V, uint8_t* mem, const int* meta, int batch, int cols) {
    write_elements(V,mem,meta,batch,cols,
                   int64_t(blockIdx.x)*blockDim.x+threadIdx.x,int64_t(blockDim.x)*gridDim.x);
}

// One block owns one memory and batch lane. Reads finish before that block
// mutates its image. Other blocks own disjoint storage; none modifies V here.
// Keep the global V commit in a separate launch: a RAM output may feed any
// other RAM's address/data/enable, so block-local barriers cannot protect V.
__global__ void sample_write_group(const uint8_t* V, const uint64_t* entries,
                                    int batch, int cols) {
    const uint64_t* e=entries+int64_t(blockIdx.x)*3;
    auto mem=reinterpret_cast<uint8_t*>(e[0]);
    auto meta=reinterpret_cast<const int*>(e[1]);
    auto next=reinterpret_cast<uint8_t*>(e[2]);
    Desc d(meta);
    for (int b=blockIdx.y; b<batch; b+=gridDim.y) {
        const uint8_t* v=V+int64_t(b)*cols;
        uint8_t* image=mem+int64_t(b)*d.size*d.bytes;
        uint8_t* rd=next+int64_t(b)*d.nr*d.width;
        read_elements(v,image,meta,rd,1,cols,threadIdx.x,blockDim.x);
        __syncthreads();
        write_elements(v,image,meta,1,cols,threadIdx.x,blockDim.x);
        __syncthreads();
    }
}
__global__ void commit_group(uint8_t* V, const uint64_t* entries, int batch, int cols) {
    const uint64_t* e=entries+int64_t(blockIdx.x)*3;
    Desc d(reinterpret_cast<const int*>(e[1]));
    const uint8_t* next=reinterpret_cast<const uint8_t*>(e[2]);
    for (int b=blockIdx.y; b<batch; b+=gridDim.y)
        for (int j=threadIdx.x; j<d.nr*d.width; j+=blockDim.x)
            V[int64_t(b)*cols+d.rq[j]]=next[int64_t(b)*d.nr*d.width+j];
}
extern "C" int sram_sample_write_group(const uint8_t* V, const uint64_t* entries,
                                        int count, int batch, int cols, cudaStream_t stream) {
    sample_write_group<<<dim3(count,batch<65535?batch:65535),128,0,stream>>>(V,entries,batch,cols);
    return int(cudaGetLastError());
}
extern "C" int sram_commit_group(uint8_t* V, const uint64_t* entries,
                                  int count, int batch, int cols, cudaStream_t stream) {
    commit_group<<<dim3(count,batch<65535?batch:65535),128,0,stream>>>(V,entries,batch,cols);
    return int(cudaGetLastError());
}

extern "C" int sram_read(const uint8_t* V, const uint8_t* mem, const int* meta,
                          uint8_t* next, int batch, int cols, cudaStream_t stream) {
    read_ram<<<128,256,0,stream>>>(V,mem,meta,next,batch,cols);
    return int(cudaGetLastError());
}
extern "C" int sram_write(const uint8_t* V, uint8_t* mem, const int* meta,
                           uint8_t*, int batch, int cols, cudaStream_t stream) {
    write_ram<<<128,256,0,stream>>>(V,mem,meta,batch,cols);
    return int(cudaGetLastError());
}
