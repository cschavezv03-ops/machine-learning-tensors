// gcc -Ibook gmm.c ../../../book/sml.c ../../../book/tk_draw.c -o gmm -lTensors_cpu -ltcl -ltk
// ./gmm
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Tensors.h"
#include "../../../book/sml.h"

NDArrayList initialize_parameters(NDArrayHandle X, int K, const char *metodo, NDArrayList params_custom) {
    int N = len(X);
    int D = shape_dim(X, 1);
    NDArrayHandle means;

    if (strcmp(metodo, "custom") == 0 && params_custom.size == 3) {
        NDArrayHandle means0, covs0, weights0;
        unpack_tensors(params_custom, means0, covs0, weights0);
        return tolist(copy(means0), copy(covs0), copy(weights0));
    } else if (strcmp(metodo, "random") == 0) {
        means = uniform(0.0, 1.0, shape(K, D), dtype(X));
    } else if (strcmp(metodo, "random_from_data") == 0 && K <= N) {
        NDArrayHandle indices = arange(N, shape(-1));
        NDArrayHandle mezclados = shuffle(indices);
        NDArrayHandle elegidos = slice(mezclados, range(0, K));
        means = take(X, elegidos, 0);
        free_tensors(indices, mezclados, elegidos);
    } else {
        fprintf(stderr, "Inicializacion invalida: %s\n", metodo);
        exit(EXIT_FAILURE);
    }

    NDArrayHandle identidad = eye(D, D, 0, dtype(X));
    NDArrayHandle cov_base = mul(identidad, 0.01);
    NDArrayHandle covs = tile(cov_base, reps(K, 1, 1));
    NDArrayHandle unos = ones(shape(K), dtype(X));
    NDArrayHandle weights = div(unos, K);
    free_tensors(identidad, cov_base, unos);
    return tolist(means, covs, weights);
}

NDArrayHandle estimate_log_gaussian_prob(NDArrayHandle X, NDArrayHandle mean, NDArrayHandle cov) {
    int D = shape_dim(X, 1);
    NDArrayHandle identidad = eye(D, D, 0, dtype(X));
    NDArrayHandle regularizacion = mul(identidad, 1e-6);
    NDArrayHandle cov_estable = add(cov, regularizacion);
    NDArrayHandle L = linalg_potrf(cov_estable);
    NDArrayHandle diag_L = diagonal(L);
    NDArrayHandle log_diag_L = log(diag_L);
    NDArrayHandle suma_log = sum(log_diag_L);
    double log_det = 2.0 * asscalar(suma_log);

    NDArrayHandle centrado = sub(X, mean);
    NDArrayHandle centrado_T = transpose(centrado);
    NDArrayHandle Y = linalg_trsm(L, centrado_T);
    NDArrayHandle cuadrados = power(Y, 2);
    NDArrayHandle distancia = sum(cuadrados, axis(0));
    const double log_dos_pi = 1.8378770664093453;
    NDArrayHandle suma = add(distancia, D * log_dos_pi + log_det);
    NDArrayHandle log_prob = mul(suma, -0.5);
    free_tensors(identidad, regularizacion, cov_estable, L, diag_L, log_diag_L, suma_log);
    free_tensors(centrado, centrado_T, Y, cuadrados, distancia, suma);
    return log_prob;
}

NDArrayList e_step(NDArrayHandle X, NDArrayHandle means, NDArrayHandle covs, NDArrayHandle weights) {
    int K = len(weights);
    NDArrayHandle log_resp = zeros(shape(len(X), K), dtype(X));
    NDArrayHandle log_weights = log(weights);
    for (int k = 0; k < K; k++) {
        NDArrayHandle mean_k = slice(means, k, ":");
        NDArrayHandle cov_k = slice(covs, k, ":", ":");
        NDArrayHandle log_prob = estimate_log_gaussian_prob(X, mean_k, cov_k);
        NDArrayHandle log_weight_k = slice(log_weights, range(k, k + 1));
        NDArrayHandle log_ponderado = add(log_prob, log_weight_k);
        NDArrayHandle columna = reshape(log_ponderado, shape(-1, 1));
        slice_assign(log_resp, columna, ":", range(k, k + 1));
        free_tensors(mean_k, cov_k, log_prob, log_weight_k, log_ponderado, columna);
    }

    NDArrayHandle max_log = max(log_resp, axis(1), 1);
    NDArrayHandle diferencia = sub(log_resp, max_log);
    NDArrayHandle exp_diferencia = exp(diferencia);
    NDArrayHandle suma = sum(exp_diferencia, axis(1), dtype(X), 1);
    NDArrayHandle log_suma = log(suma);
    NDArrayHandle log_sum_exp = add(max_log, log_suma);
    NDArrayHandle resp = div(exp_diferencia, suma);
    NDArrayHandle lower_bound = sum(log_sum_exp);
    free_tensors(log_resp, log_weights, max_log, diferencia, exp_diferencia, suma, log_suma, log_sum_exp);
    return tolist(resp, lower_bound);
}

NDArrayList m_step(NDArrayHandle X, NDArrayHandle resp) {
    int N = len(X);
    int D = shape_dim(X, 1);
    int K = shape_dim(resp, 1);
    NDArrayHandle Nk = sum(resp, axis(0));
    NDArrayHandle weights = div(Nk, N);
    NDArrayHandle means = zeros(shape(K, D), dtype(X));
    NDArrayHandle covs = zeros(shape(K, D, D), dtype(X));

    for (int k = 0; k < K; k++) {
        NDArrayHandle Nk_k = slice(Nk, range(k, k + 1));
        double nk = asscalar(Nk_k);
        if (nk < 1e-10)
            nk = 1e-10;
        double escala = 1.0 / nk;

        NDArrayHandle r = slice(resp, ":", range(k, k + 1));
        NDArrayHandle X_ponderado = mul(X, r);
        NDArrayHandle suma = sum(X_ponderado, axis(0));
        NDArrayHandle mean_k = mul(suma, escala);
        NDArrayHandle fila = reshape(mean_k, shape(1, D));
        slice_assign(means, fila, range(k, k + 1), ":");

        NDArrayHandle diferencia = sub(X, mean_k);
        NDArrayHandle ponderada = mul(diferencia, r);
        NDArrayHandle ponderada_T = transpose(ponderada);
        NDArrayHandle producto = dot(ponderada_T, diferencia);
        NDArrayHandle cov_k = mul(producto, escala);
        NDArrayHandle matriz = reshape(cov_k, shape(1, D, D));
        slice_assign(covs, matriz, range(k, k + 1), ":", ":");
        free_tensors(Nk_k, r, X_ponderado, suma, mean_k, fila);
        free_tensors(diferencia, ponderada, ponderada_T, producto, cov_k, matriz);
    }
    free_tensors(Nk);
    return tolist(means, covs, weights);
}

NDArrayList fit(NDArrayHandle X, int K, int max_iter, double tol, const char *metodo,
                NDArrayList params_custom) {
    NDArrayHandle means, covs, weights, resp, lower_bound;
    unpack_tensors(initialize_parameters(X, K, metodo, params_custom), means, covs, weights);
    unpack_tensors(e_step(X, means, covs, weights), resp, lower_bound);
    double lower_anterior = asscalar(lower_bound);
    free_tensors(lower_bound);

    NDArrayHandle historial = zeros(shape(max_iter), "float64");
    int iter = 0;
    int convergio = 0;
    while (iter < max_iter) {
        free_tensors(means, covs, weights);
        unpack_tensors(m_step(X, resp), means, covs, weights);
        free_tensors(resp);
        unpack_tensors(e_step(X, means, covs, weights), resp, lower_bound);
        double lower = asscalar(lower_bound);
        NDArrayHandle registro = array(float64(lower), shape(1));
        slice_assign(historial, registro, range(iter, iter + 1));
        free_tensors(lower_bound, registro);
        iter++;

        double cambio = (lower - lower_anterior) / len(X);
        if (cambio < 0.0)
            cambio = -cambio;
        if (cambio < tol) {
            convergio = 1;
            printf("Convergencia alcanzada en iteracion %d\n", iter);
            break;
        }
        lower_anterior = lower;
    }
    if (!convergio)
        fprintf(stderr, "El algoritmo no convergio en %d iteraciones\n", max_iter);

    NDArrayHandle historial_ll = slice(historial, range(0, iter));
    free_tensors(historial);
    return tolist(resp, means, covs, weights, historial_ll);
}

static NDArrayHandle ordenar_matriz_confusion(NDArrayHandle matriz) {
    if (shape_dim(matriz, 0) != 3 || shape_dim(matriz, 1) != 3)
        return copy(matriz);

    int mejor_primera = 0, mejor_segunda = 1, mejor_tercera = 2;
    double mayor_diagonal = -1.0;
    // Prueba las seis permutaciones de los tres grupos, sin repetir columnas.
    for (int primera = 0; primera < 3; primera++) {
        for (int segunda = 0; segunda < 3; segunda++) {
            if (primera == segunda)
                continue;

            int tercera = 3 - primera - segunda;
            NDArrayHandle orden = array(int64(primera, segunda, tercera), shape(3));
            NDArrayHandle candidata = take(matriz, orden, 1);
            NDArrayHandle suma_diagonal = trace(candidata);
            double coincidencias = asscalar(suma_diagonal);
            free_tensors(orden, candidata, suma_diagonal);
            if (coincidencias > mayor_diagonal) {
                mayor_diagonal = coincidencias;
                mejor_primera = primera;
                mejor_segunda = segunda;
                mejor_tercera = tercera;
            }
        }
    }

    NDArrayHandle orden = array(int64(mejor_primera, mejor_segunda, mejor_tercera), shape(3));
    NDArrayHandle ordenada = take(matriz, orden, 1);
    free_tensors(orden);
    return ordenada;
}

void main(void) {
    seed(42);
    CSV_Container dataset = load_csv("../../../data/iris.csv", ",", 1);
    if (!dataset.dataset || dataset.cols != 5 || dataset.rows < 3) {
        free_csv_container(&dataset);
        exit(EXIT_FAILURE);
    }

    NDArrayHandle X = slice(dataset.dataset, ":", range(0, -1));
    NDArrayHandle Y = slice(dataset.dataset, ":", -1);
    NDArrayHandle minmax = dataset_minmax(X);
    normalize_dataset(X, minmax);
    NDArrayHandle medias = mean(X, axis(0));
    NDArrayHandle stdevs = std(X, axis(0), "float32", 0, 1);
    standardize_dataset(X, medias, stdevs);
    free_tensors(minmax, medias, stdevs);

    NDArrayHandle resp, means, covs, weights, historial;
    unpack_tensors(fit(X, 3, 100, 1e-3, "random_from_data", (NDArrayList){0}),
                   resp, means, covs, weights, historial);
    NDArrayHandle grupos = argmax(resp, 1);
    NDArrayHandle matriz = confusion_matrix(Y, grupos);
    printf("Matriz de confusion (filas: especies; columnas: grupos):\n%s\n", asstr(matriz));
    NDArrayHandle matriz_ordenada = ordenar_matriz_confusion(matriz);
    printf("Matriz de confusion ordenada:\n%s\n", asstr(matriz_ordenada));
    free_tensors(matriz_ordenada);
    free_tensors(X, Y, resp, means, covs, weights, historial, grupos, matriz);
    free_csv_container(&dataset);
}
