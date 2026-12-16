/*
Compilar
gcc -g -fsanitize=address ejercicio9.c -o ejercicio9 -L/usr/local/lib -lTensors_cpu -lm -Wl,-rpath,/usr/local/lib
*/
#include <stdio.h>
#include "Tensors.h"

void verify_stationary_distribution(NDArrayHandle M, NDArrayHandle pi){
    NDArrayHandle result = dot(pi, M);
    NDArrayHandle verification = allclose(result, pi);

    printf("Matriz de transición:\n%s\n", asstr(M));
    printf("Vector estacionario:\n%s\n", asstr(pi));
    printf("Resultado de dot(pi, M):\n%s\n", asstr(result));

    if (asscalar(verification)){
        printf("Identidad verificada correctamente.\n");
    }else{
        printf("La identidad no se cumple.\n");
    }
    free_tensors(result, verification);
}

void main(){
    NDArrayHandle A = array(float32(0.9, 0.1, 0.5, 0.5), shape(2, 2));
    NDArrayHandle pi_A = array(float32(5.0/6.0, 1.0/6.0), shape(1, 2));

    NDArrayHandle B = array(float32(0.7, 0.2, 0.1, 0.3, 0.4, 0.3, 0.2, 0.3, 0.5), shape(3, 3));
    NDArrayHandle pi_B = array(float32(21.0/46.0, 13.0/46.0, 12.0/46.0), shape(1, 3));

    printf("\na)\n");
    verify_stationary_distribution(A, pi_A);

    printf("\nb)\n");
    verify_stationary_distribution(B, pi_B);

    free_tensors(A, B, pi_A, pi_B);
}