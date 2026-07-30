# One-shot Colab benchmark

1. Open https://colab.research.google.com → **New notebook**
2. **Runtime → Change runtime type → T4 GPU → Save**
3. Paste the cell below → Run
4. Copy the final **RESUME TABLE** block back here (or into `results.md`)

```python
# GPU Monte Carlo European Call — MVP + shared-memory reduction @ 1M/10M/100M
!nvidia-smi --query-gpu=name --format=csv,noheader

code = r'''
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <numeric>

static constexpr double S0=100.0, K=100.0, R=0.05, SIGMA=0.20, T=1.0;
static constexpr int BLOCK=256;
#define CUDA_CHECK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));exit(1);}}while(0)

static double norm_cdf(double x){return 0.5*erfc(-x*M_SQRT1_2);}
static double bs_call(){
  double vs=SIGMA*sqrt(T);
  double d1=(log(S0/K)+(R+0.5*SIGMA*SIGMA)*T)/vs, d2=d1-vs;
  return S0*norm_cdf(d1)-K*exp(-R*T)*norm_cdf(d2);
}

static double cpu_mc(long long N,double& ms){
  auto t0=std::chrono::high_resolution_clock::now();
  double drift=(R-0.5*SIGMA*SIGMA)*T, vol=SIGMA*sqrt(T), disc=exp(-R*T);
  uint64_t st=42; auto u01=[&]{st=st*6364136223846793005ull+1ull;return (st>>11)*(1.0/9007199254740992.0);};
  double sum=0;
  for(long long i=0;i<N;i++){
    double u1=u01(),u2=u01(); if(u1<1e-12)u1=1e-12;
    double z=sqrt(-2.0*log(u1))*cos(2.0*M_PI*u2);
    double ST=S0*exp(drift+vol*z); sum+=(ST>K)?(ST-K):0.0;
  }
  ms=std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now()-t0).count();
  return disc*(sum/(double)N);
}

__global__ void mc_paths(double* pay,long long N,unsigned long long seed){
  long long i=blockIdx.x*(long long)blockDim.x+threadIdx.x; if(i>=N)return;
  curandStatePhilox4_32_10_t s; curand_init(seed,i,0,&s);
  double z=curand_normal_double(&s);
  double ST=S0*exp((R-0.5*SIGMA*SIGMA)*T + SIGMA*sqrt(T)*z);
  pay[i]=exp(-R*T)*((ST>K)?(ST-K):0.0);
}

#ifdef PARALLEL_REDUCE
__global__ void reduce_sum(const double* in,double* out,long long N){
  __shared__ double sm[BLOCK];
  long long tid=threadIdx.x, i=blockIdx.x*(long long)blockDim.x+tid;
  sm[tid]=(i<N)?in[i]:0.0; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) sm[tid]+=sm[tid+s]; __syncthreads(); }
  if(tid==0) out[blockIdx.x]=sm[0];
}
#endif

static void gpu_mc(long long N,double& price,double& kms,double& e2e){
  double* d; CUDA_CHECK(cudaMalloc(&d,N*sizeof(double)));
  int grid=(int)((N+BLOCK-1)/BLOCK);
  cudaEvent_t a,b; CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
  auto w0=std::chrono::high_resolution_clock::now();
  CUDA_CHECK(cudaEventRecord(a));
  mc_paths<<<grid,BLOCK>>>(d,N,1234ull); CUDA_CHECK(cudaGetLastError());
#ifdef PARALLEL_REDUCE
  int nb=grid; double* dp; CUDA_CHECK(cudaMalloc(&dp,nb*sizeof(double)));
  reduce_sum<<<nb,BLOCK>>>(d,dp,N); CUDA_CHECK(cudaGetLastError());
  while(nb>BLOCK){
    int nx=(nb+BLOCK-1)/BLOCK; double* dn; CUDA_CHECK(cudaMalloc(&dn,nx*sizeof(double)));
    reduce_sum<<<nx,BLOCK>>>(dp,dn,nb); CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(dp)); dp=dn; nb=nx;
  }
  CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b));
  float kms_f=0.f; CUDA_CHECK(cudaEventElapsedTime(&kms_f,a,b)); kms=kms_f;
  std::vector<double> h(nb); CUDA_CHECK(cudaMemcpy(h.data(),dp,nb*sizeof(double),cudaMemcpyDeviceToHost));
  double sum=std::accumulate(h.begin(),h.end(),0.0); CUDA_CHECK(cudaFree(dp));
#else
  CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b));
  float kms_f=0.f; CUDA_CHECK(cudaEventElapsedTime(&kms_f,a,b)); kms=kms_f;
  std::vector<double> h(N); CUDA_CHECK(cudaMemcpy(h.data(),d,N*sizeof(double),cudaMemcpyDeviceToHost));
  double sum=std::accumulate(h.begin(),h.end(),0.0);
#endif
  e2e=std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now()-w0).count();
  price=sum/(double)N; CUDA_CHECK(cudaFree(d));
  CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b));
}

int main(int argc,char**argv){
  long long N=argc>1?atoll(argv[1]):10000000;
  cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p,0));
  double bs=bs_call();
  {double x,y,z; gpu_mc(N<100000?N:100000,x,y,z);} // warmup
  double cms=0; long long cN=N>2000000?2000000:N; bool scaled=N>2000000;
  double cp=cpu_mc(cN,cms); if(scaled) cms*=(double)N/(double)cN;
  double gp,kms,e2e; gpu_mc(N,gp,kms,e2e);
  double err=fabs(gp-bs)/bs*100.0;
  printf("CSV: %lld,%.3f,%.3f,%.3f,%.2f,%.2f,%.6f,%.6f,%.4f,%s,%s\n",
    N,cms,kms,e2e,cms/kms,cms/e2e,gp,bs,err,p.name,
#ifdef PARALLEL_REDUCE
    "parallel"
#else
    "mvp"
#endif
  );
  return 0;
}
'''

open('mc_pricer.cu','w').write(code)
!nvcc -O3 -arch=sm_75 mc_pricer.cu -o mc_pricer
!nvcc -O3 -arch=sm_75 -DPARALLEL_REDUCE mc_pricer.cu -o mc_pricer_reduce

import subprocess
print("N,cpu_ms,gpu_kernel_ms,gpu_e2e_ms,speedup_kernel,speedup_e2e,gpu_price,bs_price,err_pct,gpu_name,reduction")
print("===== RESUME TABLE =====")
for label, binary in [("mvp", "./mc_pricer"), ("parallel", "./mc_pricer_reduce")]:
    for n in [1_000_000, 10_000_000, 100_000_000]:
        out = subprocess.check_output([binary, str(n)], text=True)
        for line in out.splitlines():
            if line.startswith("CSV:"):
                print(line[5:])
```
