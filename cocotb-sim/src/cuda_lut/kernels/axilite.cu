#include <cuda_runtime.h>
#include <stdint.h>

struct Ports {
    int aw,dw,sw,ni,no,reset,high;
    const int *awaddr,*awvalid,*wdata,*wstrb,*wvalid,*bready,*araddr,*arvalid,*rready;
    const int *awready,*wready,*bvalid,*bresp,*arready,*rvalid,*rdata,*rresp;
    __device__ Ports(const int* p) {
        aw=p[0]; dw=p[1]; sw=p[2]; ni=p[3]; no=p[4]; reset=p[5]; high=p[6];
        awaddr=p+7; awvalid=awaddr+aw; wdata=awvalid+1; wstrb=wdata+dw;
        wvalid=wstrb+sw; bready=wvalid+1; araddr=bready+1; arvalid=araddr+aw;
        rready=arvalid+1; awready=rready+1; wready=awready+1; bvalid=wready+1;
        bresp=bvalid+1; arready=bresp+2; rvalid=arready+1; rdata=rvalid+1; rresp=rdata+dw;
    }
};

__device__ void put(uint8_t* u,const int* cols,int width,uint64_t value) {
    for (int bit=0;bit<width;++bit) u[cols[bit]]=(value>>bit)&1;
}
__device__ uint64_t get(const uint8_t* row,const int* cols,int width=1) {
    uint64_t value=0;
    for (int bit=0;bit<width;++bit) value|=uint64_t(row[cols[bit]]&1)<<bit;
    return value;
}

__global__ void prepare(uint8_t* U,const uint8_t* base,const int64_t* code,
                        const int64_t* state,const int* meta,int batch,int slots) {
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if (b>=batch) return;
    Ports p(meta);
    uint8_t* u=U+int64_t(b)*p.ni;
    for (int i=0;i<p.ni;++i) u[i]=base[int64_t(b)*p.ni+i];
    const int64_t* s=state+int64_t(b)*8;
    if (s[5]) { u[p.reset]=p.high; return; }
    const int64_t* c=code+(int64_t(b)*slots+s[0])*8;
    if (s[7]) return;
    if (c[0]==1) {
        put(u,p.awaddr,p.aw,c[1]); put(u,p.wdata,p.dw,c[2]); put(u,p.wstrb,p.sw,c[3]);
        put(u,p.awvalid,1,!s[2] && s[1]>=c[4]);
        put(u,p.wvalid,1,!s[3] && s[1]>=c[5]);
        put(u,p.bready,1,s[1]>=c[6]);
    } else if (c[0]==2) {
        put(u,p.araddr,p.aw,c[1]); put(u,p.arvalid,1,!s[4] && s[1]>=c[4]);
        put(u,p.rready,1,s[1]>=c[6]);
    }
}

__global__ void observe(const uint8_t* U,const uint8_t* PO,const int64_t* code,
                        int64_t* state,int64_t* records,const int* meta,
                        int batch,int slots,int timeout) {
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if (b>=batch) return;
    Ports p(meta);
    const uint8_t *u=U+int64_t(b)*p.ni, *po=PO+int64_t(b)*p.no;
    int64_t* s=state+int64_t(b)*8;
    ++s[6];
    if (s[5]) { --s[5]; return; }
    int64_t pc=s[0],age=s[1],aw=s[2],w=s[3],ar=s[4];
    const int64_t* c=code+(int64_t(b)*slots+pc)*8;
    if (s[7] || !c[0]) return;
    int status=0,resp=0;
    uint64_t value=0;
    if (c[0]==3) {
        if (age+1>=c[7]) status=1;
    } else if (c[0]==1) {
        if (get(po,p.bvalid) && !(aw && w)) status=4;
        else if (get(po,p.bvalid) && get(u,p.bready)) {
            resp=get(po,p.bresp,2); status=resp ? 2 : 1;
        }
        s[2]|=get(u,p.awvalid) & get(po,p.awready);
        s[3]|=get(u,p.wvalid) & get(po,p.wready);
    } else {
        if (get(po,p.rvalid) && !ar) status=4;
        else if (get(po,p.rvalid) && get(u,p.rready)) {
            value=get(po,p.rdata,p.dw); resp=get(po,p.rresp,2); status=resp ? 2 : 1;
        }
        s[4]|=get(u,p.arvalid) & get(po,p.arready);
    }
    if (!status && c[0]!=3 && age+1>=timeout) status=3;
    if (status) {
        int64_t* r=records+(int64_t(b)*slots+pc)*4;
        r[0]=value; r[1]=resp; r[2]=status; r[3]=s[6];
        if (status==1) { s[0]=pc+1; s[1]=s[2]=s[3]=s[4]=0; }
        else s[7]=status;
    } else ++s[1];
}

extern "C" int axil_prepare(uint8_t* U,const uint8_t* base,const int64_t* code,
 const int64_t* state,const int* meta,int batch,int slots,cudaStream_t stream) {
    prepare<<<(batch+127)/128,128,0,stream>>>(U,base,code,state,meta,batch,slots);
    return int(cudaGetLastError());
}
extern "C" int axil_observe(const uint8_t* U,const uint8_t* PO,const int64_t* code,
 int64_t* state,int64_t* records,const int* meta,int batch,int slots,int timeout,cudaStream_t stream) {
    observe<<<(batch+127)/128,128,0,stream>>>(U,PO,code,state,records,meta,batch,slots,timeout);
    return int(cudaGetLastError());
}
