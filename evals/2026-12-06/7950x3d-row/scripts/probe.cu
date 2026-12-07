// scratch: replicate Halocline's two H2D probes from an idle link, plus first-burst size sweep
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
static double gb(size_t b, float ms){return ms>0.001f? (double)b/(ms*1e-3)/1e9 : -1;}
int main(int argc,char**argv){
  std::string mode = argc>1?argv[1]:"startup";
  size_t mib = argc>2? atoi(argv[2]) : 256; int bursts = argc>3? atoi(argv[3]) : 4;
  int sync_warm = mode=="probe"; int warm = mode!="cold";
  size_t B = mib<<20; void*h,*d;
  cudaFree(0);
  if (mode=="pageable") { h = malloc(B); } else cudaMallocHost(&h,B);
  cudaMalloc(&d,B); memset(h,0,B);
  if (warm){ cudaMemcpyAsync(d,h,B,cudaMemcpyHostToDevice); if(sync_warm) cudaDeviceSynchronize(); }
  cudaEvent_t ev[65]; for(int i=0;i<=bursts;i++) cudaEventCreate(&ev[i]);
  cudaEventRecord(ev[0]);
  for(int b=0;b<bursts;b++){ cudaMemcpyAsync(d,h,B,cudaMemcpyHostToDevice); cudaEventRecord(ev[b+1]); }
  cudaEventSynchronize(ev[bursts]);
  printf("%s %zuMiB x%d warm=%d:", mode.c_str(), mib, bursts, warm); double best=0;
  for(int b=0;b<bursts;b++){float ms;cudaEventElapsedTime(&ms,ev[b],ev[b+1]);double g=gb(B,ms);best=g>best?g:best;printf(" %.1f",g);}
  printf("  best %.1f GB/s\n",best); return 0; }
