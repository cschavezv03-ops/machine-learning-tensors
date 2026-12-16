#include <stdio.h>
#include "Tensors.h"

NDArrayHandle stationary_distribution(NDArrayHandle M){
    NDArrayHandle Mt = transpose(M);
    NDArrayList eigen = eig(Mt);
    NDArrayHandle values = idx(eigen, 0);
    NDArrayHandle vectors = idx(eigen, 1);
    NDArrayHandle difference = sub(values, 1.0);
    NDArrayHandle distances = abs(difference);
    NDArrayHandle index = argmin(distances);
    int k = (int)asscalar(index);
    NDArrayHandle v = slice(vectors, ":", k);
    NDArrayHandle total = sum(v);
    NDArrayHandle pi = div(v, asscalar(total));
    free_tensors(Mt, difference, distances, index, v, total, eigen);
    return pi;
}

void main(){
    NDArrayHandle A = array(float32(0.9, 0.1, 0.5, 0.5), shape(2, 2));
    NDArrayHandle B = array(float32(0.7, 0.2, 0.1, 0.3, 0.4, 0.3, 0.2, 0.3, 0.5), shape(3, 3));
    NDArrayHandle pi_A = stationary_distribution(A);
    NDArrayHandle pi_B = stationary_distribution(B);
    printf("Distribucion estacionaria A:\n%s\n", asstr(pi_A));
    printf("Distribucion estacionaria B:\n%s\n", asstr(pi_B));
    free_tensors(A, B, pi_A, pi_B);
}