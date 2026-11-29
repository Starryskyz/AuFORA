#include <cuda_runtime.h>
#include <stdint.h>
struct Ports {
 int aw,dw,sw,iw,ni,no,reset,high;
 const int *awid,*awaddr,*awlen,*awsize,*awburst,*awvalid,*wdata,*wstrb,*wlast,*wvalid,*bready;
 const int *arid,*araddr,*arlen,*arsize,*arburst,*arvalid,*rready;
 const int *awready,*wready,*bid,*bresp,*bvalid,*arready,*rid,*rdata,*rresp,*rlast,*rvalid;
 __device__ Ports(const int* p) {
  aw=p[0];dw=p[1];sw=p[2];iw=p[3];ni=p[4];no=p[5];reset=p[6];high=p[7];
  awid=p+8;awaddr=awid+iw;awlen=awaddr+aw;awsize=awlen+8;awburst=awsize+3;awvalid=awburst+2;
  wdata=awvalid+1;wstrb=wdata+dw;wlast=wstrb+sw;wvalid=wlast+1;bready=wvalid+1;
  arid=bready+1;araddr=arid+iw;arlen=araddr+aw;arsize=arlen+8;arburst=arsize+3;arvalid=arburst+2;rready=arvalid+1;
  awready=rready+1;wready=awready+1;bid=wready+1;bresp=bid+iw;bvalid=bresp+2;
  arready=bvalid+1;rid=arready+1;rdata=rid+iw;rresp=rdata+dw;rlast=rresp+2;rvalid=rlast+1;
 }
};
__device__ void put(uint8_t* u,const int* c,int w,uint64_t v){for(int j=0;j<w;++j)u[c[j]]=(v>>j)&1;}
__device__ uint64_t get(const uint8_t* u,const int* c,int w=1){uint64_t v=0;for(int j=0;j<w;++j)v|=uint64_t(u[c[j]]&1)<<j;return v;}
__global__ void prepare(uint8_t* U,const uint8_t* base,const int64_t* code,const uint8_t* data,
 const uint8_t* mask,const int64_t* state,const int* meta,int batch,int slots,int beats){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=batch)return;Ports p(meta);
 uint8_t* u=U+int64_t(b)*p.ni;for(int j=0;j<p.ni;++j)u[j]=base[int64_t(b)*p.ni+j];
 const int64_t* s=state+int64_t(b)*10;if(s[8]){u[p.reset]=p.high;return;}
 const int64_t* c=code+(int64_t(b)*slots+s[0])*10;if(s[7])return;
 if(c[0]==1){
  put(u,p.awid,p.iw,c[4]);put(u,p.awaddr,p.aw,c[1]);put(u,p.awlen,8,c[2]-1);put(u,p.awsize,3,c[3]);put(u,p.awburst,2,1);
  put(u,p.awvalid,1,!s[2]&&s[1]>=c[6]);put(u,p.wvalid,1,s[3]<c[2]&&s[1]>=c[7]);
  put(u,p.wlast,1,s[3]==c[2]-1);put(u,p.bready,1,s[1]>=c[8]);
  if(s[3]<c[2])for(int j=0;j<p.sw;++j){int64_t idx=(int64_t(b)*beats+c[5]+s[3])*p.sw+j;
   put(u,p.wdata+j*8,8,data[idx]);u[p.wstrb[j]]=mask[idx];}
 }else if(c[0]==2){
  put(u,p.arid,p.iw,c[4]);put(u,p.araddr,p.aw,c[1]);put(u,p.arlen,8,c[2]-1);put(u,p.arsize,3,c[3]);put(u,p.arburst,2,1);
  put(u,p.arvalid,1,!s[4]&&s[1]>=c[6]);put(u,p.rready,1,s[1]>=c[8]);
 }
}
__global__ void observe(const uint8_t* U,const uint8_t* PO,const int64_t* code,int64_t* state,
 int64_t* records,uint8_t* data,uint8_t* responses,const int* meta,int batch,int slots,int beats,int timeout){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=batch)return;Ports p(meta);
 const uint8_t *u=U+int64_t(b)*p.ni,*po=PO+int64_t(b)*p.no;int64_t* s=state+int64_t(b)*10;
 ++s[6];if(s[8]){--s[8];return;}int64_t pc=s[0],age=s[1],aw=s[2],wb=s[3],ar=s[4],rb=s[5];
 const int64_t* c=code+(int64_t(b)*slots+pc)*10;if(s[7]||!c[0])return;int status=0,resp=0;
 if(c[0]==3){if(age+1>=c[9])status=1;}
 else if(c[0]==1){
  if(get(po,p.bvalid)&&(!aw||wb!=c[2]||get(po,p.bid,p.iw)!=c[4]))status=4;
  else if(get(po,p.bvalid)&&get(u,p.bready)){resp=get(po,p.bresp,2);status=resp?2:1;}
  s[2]|=get(u,p.awvalid)&get(po,p.awready);s[3]+=get(u,p.wvalid)&get(po,p.wready);
 }else{
  if(get(po,p.rvalid)&&(!ar||get(po,p.rid,p.iw)!=c[4]||get(po,p.rlast)!=(rb==c[2]-1)))status=4;
  else if(get(po,p.rvalid)&&get(u,p.rready)){
   int64_t idx=int64_t(b)*beats+c[5]+rb;
   for(int j=0;j<p.sw;++j)data[idx*p.sw+j]=get(po,p.rdata+j*8,8);
   resp=get(po,p.rresp,2);responses[idx]=resp;if(resp&&!s[9])s[9]=resp;++s[5];
   if(rb==c[2]-1){resp=s[9];status=resp?2:1;}
  }
  s[4]|=get(u,p.arvalid)&get(po,p.arready);
 }
 if(!status&&c[0]!=3&&age+1>=timeout)status=3;
 if(status){int64_t* r=records+(int64_t(b)*slots+pc)*4;r[0]=0;r[1]=resp;r[2]=status;r[3]=s[6];
  if(status==1){s[0]=pc+1;s[1]=s[2]=s[3]=s[4]=s[5]=s[9]=0;}else s[7]=status;
 }else ++s[1];
}
extern "C" int axi_prepare(uint8_t* U,const uint8_t* base,const int64_t* code,const uint8_t* data,
 const uint8_t* mask,const int64_t* state,const int* meta,int batch,int slots,int beats,cudaStream_t stream){
 prepare<<<(batch+127)/128,128,0,stream>>>(U,base,code,data,mask,state,meta,batch,slots,beats);return int(cudaGetLastError());}
extern "C" int axi_observe(const uint8_t* U,const uint8_t* PO,const int64_t* code,int64_t* state,
 int64_t* records,uint8_t* data,uint8_t* responses,const int* meta,int batch,int slots,int beats,int timeout,cudaStream_t stream){
 observe<<<(batch+127)/128,128,0,stream>>>(U,PO,code,state,records,data,responses,meta,batch,slots,beats,timeout);return int(cudaGetLastError());}
