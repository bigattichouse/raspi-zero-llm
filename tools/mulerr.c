/* mulerr.c - error of each approximate multiply level on random products.
 * Build: gcc -O2 -mavx2 -mfma -mf16c -Isrc -o mulerr tools/mulerr.c -lm -lmvec */
#include "q3math.h"
int main(void){
  const char *nm[]={"mitchell","lmul","ilm1","ilm2","ilm3"}; int lv[]={MUL_MITCHELL,MUL_LMUL,MUL_ILM1,MUL_ILM2,MUL_ILM3};
  for(int k=0;k<5;k++){ double mx=0,sum=0,sq=0; int n=0; unsigned s=12345;
    for(int i=0;i<1000000;i+=8){ float a[8],b[8],r[8];
      for(int j=0;j<8;j++){ s=s*1664525u+1013904223u; a[j]=((s>>8)/16777216.0f-0.5f)*4; s=s*1664525u+1013904223u; b[j]=((s>>8)/16777216.0f-0.5f)*0.2f; }
      _mm256_storeu_ps(r, mul_lv_v(lv[k], _mm256_loadu_ps(a), _mm256_loadu_ps(b)));
      for(int j=0;j<8;j++){ if((double)a[j]*b[j]==0) continue; double e=((double)r[j]-(double)a[j]*b[j])/((double)a[j]*b[j]); if(fabs(e)>mx)mx=fabs(e); sum+=e; sq+=e*e; n++; } }
    printf("%-9s max rel %.3e  mean %+.3e  rms %.3e\n", nm[k], mx, sum/n, sqrt(sq/n)); }
}
