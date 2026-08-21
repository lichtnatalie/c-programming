#include <stdlib.h>
#include <assert.h>
#include <string.h>

#include "matlib.h"
#include "timing.h"

void transpose(int n, int m, double *B, const double *A) {
  for (int i = 0; i < n; i++){
    for (int j = 0; j < m; j++){
      B[j*n+i] = A[i*m+j];
    }
  }
}

void transpose_parallel(int n, int m, double *B, const double *A) {  
  #pragma omp parallel for 
  for (int i = 0; i < n; i++){
    for (int j = 0; j < m; j++){
      B[j*n+i] = A[i*m+j];
    }
  }
}

void transpose_blocked(int n, int m, double *B, const double *A) {
  int T = 2;

  for (int i = 0; i < n; i+= T){
    for (int j = 0; j < m; j++){
      for (int b = 0; b < T && i + b < n; ++b){
        B[j*n+i + b] = A[(i+b)*m+j];
      }
    }
  }
}

void transpose_blocked_parallel(int n, int m, double *B, const double *A){
  int T = 2;
  
  #pragma omp parallel for 
  for (int i = 0; i < n; i+= T){
    for (int j = 0; j < m; j++){
      for (int b = 0; b < T && i + b < n; ++b){
        B[j*n+i + b] = A[(i+b)*m+j];
      }
    }
  }
}

void matmul(int n, int m, int k,
            double* C, const double* A, const double* B) {
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < k; j++) {
      double acc = 0;
      for (int p = 0; p < m; p++) {
        acc += A[m * i + p] * B[k * p + j];
      }
      C[k * i + j] = acc; 
    }
  }
}

void matmul_locality(int n, int m, int k,
                     double* C, const double* A, const double* B) {
  memset(C, 0, sizeof(double) * n * k);
  
  for (int i = 0; i < n; i++) {
    for (int p = 0; p < m; p++) {
      double a = A[m * i + p];
      for (int j = 0; j < k; j++) {
        C[k * i + j] += a * B[k * p + j];
      }
    }
  }
}

void matmul_transpose(int n, int m, int k,
                      double* C, const double* A, const double* B) {
  
  double *B_T = calloc(m*k, sizeof(double)); 
  transpose(m, k, B_T, B);

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < k; j++) {
      double acc = 0;
      for (int p = 0; p < m; p++) {
        acc += A[m * i + p] * B_T[m * j + p];
      }
      C[k * i + j] = acc; 
    }
  }
  free(B_T);
}

void matmul_parallel(int n, int m, int k,
                     double* C, const double* A, const double* B) {
  #pragma omp parallel for 
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < k; j++) {
      double acc = 0;
      #pragma omp parallel for reduction (+:acc)
      for (int p = 0; p < m; p++) {
        acc += A[m * i + p] * B[k * p + j];
      }
      C[k * i + j] = acc; 
    }
  }
}

void matmul_locality_parallel(int n, int m, int k,
                              double* C, const double* A, const double* B) {

  memset(C, 0, sizeof(double) * n * k);
  #pragma omp parallel for collapse(3)
  for (int i = 0; i < n; i++) {
    for (int p = 0; p < m; p++) {
      double a = A[m * i + p];
      #pragma omp parallel for reduction (+:C)
      for (int j = 0; j < k; j++) {
        C[k * i + j] += a * B[k * p + j];
      }
    }
  }
}

void matmul_transpose_parallel(int n, int m, int k,
                               double* C, const double* A, const double* B) {
  double *B_T = calloc(m*k, sizeof(double)); 
  transpose_blocked(m, k, B_T, B);

  #pragma omp parallel for
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < k; j++) {
      double acc = 0;
      #pragma omp parallel for reduction (+:acc)
      for (int p = 0; p < m; p++) {
        acc += A[m * i + p] * B_T[m * j + p];
      }
      C[k * i + j] = acc; 
    }
  }
  free(B_T);
}
