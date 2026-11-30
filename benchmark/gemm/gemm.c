
#define ALPHA 3
#define BETA 2
#define NI 32
#define NJ 32
#define NK 32

void gemm(int inputX[NI][NK], int inputY[NK][NJ], int output[NI][NJ]) {

  
  int i,j,k;
  // #pragma unroll 2
  #pragma scop
  for(i = 0; i < NI; i ++) {
        for(j = 0; j < NJ; j ++) {
            int sum = 0;
            // #pragma unroll 4
            for(k = 0; k < NK; k++) {
              sum += inputX[i][k] * inputY[k][j];
            }
            output[i][j] = ALPHA * sum + BETA * output[i][j];
        }
    }
  #pragma endscop
}