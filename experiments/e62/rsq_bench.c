#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
static inline uint32_t f2u(float x){uint32_t u;memcpy(&u,&x,4);return u;}
static inline float u2f(uint32_t u){float x;memcpy(&x,&u,4);return x;}
static float RSQ_T[256],RCP_T[256];
static inline float rsqrt_tab(float x){uint32_t b=f2u(x);int e=(int)((b>>23)&255)-127,odd=e&1,k=(e-odd)/2;
 float y=u2f(f2u(RSQ_T[(odd<<7)|((b>>16)&127)])-((uint32_t)k<<23));return y*(1.5f-0.5f*x*y*y);}
static inline float rcp_tab(float x){uint32_t b=f2u(x);int e=(int)((b>>23)&255)-127;
 float y=u2f(f2u(RCP_T[(b>>15)&255])-((uint32_t)e<<23));return y*(2.0f-x*y);}
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
#define N 4096
float xs[N];
int main(){
 for(int i=0;i<256;i++){double sc=(i>>7)?2.0:1.0,lo=sc*(1.0+(i&127)/128.0),hi=sc*(1.0+((i&127)+1)/128.0);
  RSQ_T[i]=(float)(1.0/sqrt(sqrt(lo*hi)));RCP_T[i]=(float)(1.0/sqrt((1.0+i/256.0)*(1.0+(i+1)/256.0)));}
 for(int i=0;i<N;i++) xs[i]=0.01f+i*0.37f;
 int R=500; volatile float sink; double t;
 #define BENCH(name,expr) { float a=0; t=now(); for(int r=0;r<R;r++) for(int i=0;i<N;i++){float x=xs[i]; a+=expr;} t=now()-t; sink=a; printf("%-14s %6.1f ns/call  (%.0f cycles at 1 GHz)\n",name,t/(R*(double)N)*1e9,t/(R*(double)N)*1e9); }
 BENCH("empty", x)
 BENCH("1/sqrtf (VFP)", 1.0f/sqrtf(x))
 BENCH("rsqrt_tab", rsqrt_tab(x))
 BENCH("1/x (VFP div)", 1.0f/x)
 BENCH("rcp_tab", rcp_tab(x))
 return 0;}
