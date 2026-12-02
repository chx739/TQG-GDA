// DIAGNOSTIC ONLY - NOT FOR UDA REPORTING OR MODEL SELECTION
// One graph per block, one warp per order. Derivatives are with respect to
// all ten logits before projection onto the centered, nine-dimensional space.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
struct Panel {
  int n;
  double *rho, *z, *scores, *eta;
  long long *offset;
};
#define CHECK(call) do {auto err=(call); if(err!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(err));return int(err);}}while(0)
extern "C" int create(int dev,int n,long long steps,const double *rho,const double *z,const long long *off,void **out) {
  CHECK(cudaSetDevice(dev)); Panel *p=new Panel; p->n=n;
  CHECK(cudaMalloc(&p->rho,steps*20*sizeof(double)));
  CHECK(cudaMalloc(&p->z,n*8*sizeof(double))); CHECK(cudaMalloc(&p->offset,(n*8+1)*sizeof(long long)));
  CHECK(cudaMalloc(&p->scores,n*11*sizeof(double))); CHECK(cudaMalloc(&p->eta,20*sizeof(double)));
  CHECK(cudaMemcpy(p->rho,rho,steps*20*sizeof(double),cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(p->z,z,n*8*sizeof(double),cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(p->offset,off,(n*8+1)*sizeof(long long),cudaMemcpyHostToDevice)); *out=p;
  return 0;
}
__device__ double log_sigmoid(double x){return x>=0 ? -log1p(exp(-x)) : x-log1p(exp(x));}
__global__ void graph_eval(Panel panel, bool extreme) {
  const int graph=blockIdx.x, order=threadIdx.x>>5, lane=threadIdx.x&31;
  const int graph_order=graph*8+order;
  double sum[11]={0};
  for(long long s=panel.offset[graph_order]+lane;s<panel.offset[graph_order+1];s+=32) {
    const double *r=panel.rho+s*20;
    double terms[2][10], moments[2]={0.,0.}, center[2]={0.,0.};
    for(int c=0;c<2;++c) {
      if(extreme){
        center[c]=-INFINITY;
        for(int j=0;j<10;++j) if(r[c*10+j]>0)
          center[c]=fmax(center[c],log(r[c*10+j])+panel.eta[j]);
      }
      for(int j=0;j<10;++j) {
        terms[c][j]=extreme ? (r[c*10+j]>0 ? exp(log(r[c*10+j])+panel.eta[j]-center[c]) : 0.) : r[c*10+j]*panel.eta[10+j];
        moments[c]+=terms[c][j];
      }
    }
    sum[0]+=(center[0]-center[1])+(log(moments[0])-log(moments[1]));
    for(int j=0;j<10;++j)sum[j+1]+=terms[0][j]/moments[0]-terms[1][j]/moments[1];
  }
  __shared__ double d[8][11];
  for(int j=0;j<11;++j){
    for(int shift=16;shift;shift/=2)sum[j]+=__shfl_down_sync(0xffffffff,sum[j],shift);
    if(lane==0)d[order][j]=sum[j]+(j==0?panel.z[graph_order]:0.);
  }
  __syncthreads();
  if(threadIdx.x<11){
    double pos[8],neg[8],mp=-INFINITY,mn=-INFINITY,sp=0.,sn=0.;
    for(int i=0;i<8;++i){
      pos[i]=log_sigmoid(d[i][0]); neg[i]=log_sigmoid(-d[i][0]);
      mp=fmax(mp,pos[i]);mn=fmax(mn,neg[i]);
    }
    for(int i=0;i<8;++i){sp+=exp(pos[i]-mp);sn+=exp(neg[i]-mn);}
    double value=(mp-mn)+(log(sp)-log(sn));
    if(lane>0){
      value=0.;
      for(int i=0;i<8;++i)value+=d[i][lane]*(exp(pos[i]-mp+neg[i])/sp+exp(neg[i]-mn+pos[i])/sn);
    }
    panel.scores[graph*11+lane]=value;
  }
}
extern "C" int evaluate(void *handle,const double *eta,double *out){
  Panel *p=(Panel*)handle; double params[20],mx=eta[0],mn=eta[0];
  for(int j=0;j<10;++j){mx=fmax(mx,eta[j]);mn=fmin(mn,eta[j]);}
  for(int j=0;j<10;++j){params[j]=eta[j];params[j+10]=exp(eta[j]-mx);}
  CHECK(cudaMemcpy(p->eta,params,sizeof(params),cudaMemcpyHostToDevice));
  graph_eval<<<p->n,256>>>(*p,mx-mn>450.); CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(out,p->scores,p->n*11*sizeof(double),cudaMemcpyDeviceToHost));return 0;
}
