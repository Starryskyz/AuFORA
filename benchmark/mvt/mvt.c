

#define N 32

void mvt(int A[N][N], int x1[N], int x2[N], int y1[N], int y2[N]) {
  #pragma scop
    int i, j;

    // x1 = x1 + A * y1 (矩阵-向量乘法)
    for (i = 0; i < N; i++){
        for (j = 0; j < N; j++){
            x1[i] = x1[i] + A[i][j] * y1[j];
            x2[i] = x2[i] + A[j][i] * y2[j];
        }
    }    
    // x2 = x2 + A^T * y2 (转置矩阵-向量乘法)
    // for (i = 0; i < N; i++)
    //     for (j = 0; j < N; j++)
    //         x2[i] = x2[i] + A[j][i] * y2[j];
  #pragma endscop
}