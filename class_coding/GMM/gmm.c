// gcc em.c -o em -lTensors_cpu -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "Tensors.h"

typedef struct {
    NDArrayHandle means0, covs0, weights0;
} ParamsCustom;

NDArrayList initialize_parameters(NDArrayHandle X, int K, const char *metodo, const ParamsCustom *params_custom) {
    NDArrayHandle means, covs, weights, indices, identidad, cov_base, cov_3d;
    NDArrayList temporales;
    unpack_shape(X, N, D);
    if (!strcmp(metodo, "custom")) {
        if (!params_custom || !params_custom->means0 || !params_custom->covs0 || !params_custom->weights0 ||
            ndim(params_custom->means0) != 2 || shape_dim(params_custom->means0, 0) != K || shape_dim(params_custom->means0, 1) != D ||
            ndim(params_custom->covs0) != 3 || shape_dim(params_custom->covs0, 0) != K || shape_dim(params_custom->covs0, 1) != D || shape_dim(params_custom->covs0, 2) != D ||
            ndim(params_custom->weights0) != 1 || len(params_custom->weights0) != K) {
            fprintf(stderr, "Parametros custom invalidos\n");
            exit(EXIT_FAILURE);
        }
        return tolist(astype(params_custom->means0, dtype(X)), astype(params_custom->covs0, dtype(X)), astype(params_custom->weights0, dtype(X)));
    }

    temporales = declare(1);
    if (!strcmp(metodo, "random_from_data") && K <= N) {
        indices = choice(N, shape(K), 0);
        idx(temporales, 0) = indices;
        means = take(X, indices);
    } else if (!strcmp(metodo, "random"))
        means = uniform(0.0, 1.0, shape(K, D), dtype(X));
    else {
        fprintf(stderr, "Metodo de inicializacion o K invalido\n");
        exit(EXIT_FAILURE);
    }
    identidad = eye(D, D, 0, dtype(X));
    cov_base = mul(identidad, 0.01);
    cov_3d = reshape(cov_base, shape(1, D, D));
    covs = broadcast_to(cov_3d, shape(K, D, D));
    weights = full(1.0 / K, shape(K), dtype(X));
    free_tensors(temporales, identidad, cov_base, cov_3d);
    return tolist(means, covs, weights);
}

NDArrayHandle estimate_log_gaussian_prob(NDArrayHandle X, NDArrayHandle mean, NDArrayHandle cov) {
    int D;
    double log_det;
    NDArrayHandle identidad, reg, cov_estable, L, diag_L, log_diag_L, total, X_centrado, X_centrado_T, Y, Y2, quad, suma, log_prob;
    D = shape_dim(X, 1);
    identidad = eye(D, D, 0, dtype(X));
    reg = mul(identidad, 1e-6);
    cov_estable = add(cov, reg);
    L = linalg_potrf(cov_estable);
    diag_L = diag(L);
    log_diag_L = log(diag_L);
    total = sum(log_diag_L);
    log_det = 2.0 * asscalar(total);
    X_centrado = sub(X, mean);
    X_centrado_T = transpose(X_centrado);
    Y = linalg_trsm(L, X_centrado_T, 0, 0, 1);
    Y2 = square(Y);
    quad = sum(Y2, axis(0), dtype(X), 0);
    suma = add(quad, D * (log)(2.0 * 3.141592653589793) + log_det);
    log_prob = mul(suma, -0.5);
    free_tensors(identidad, reg, cov_estable, L, diag_L, log_diag_L, total, X_centrado, X_centrado_T, Y, Y2, quad, suma);
    return log_prob;
}

NDArrayHandle weighted_log_prob(NDArrayHandle X, NDArrayHandle means, NDArrayHandle covs, NDArrayHandle weights, int k) {
    NDArrayHandle mean_k, cov_k, weight_k, log_weight, log_prob, columna_k;
    mean_k = slice(means, k, ":");
    cov_k = slice(covs, k, ":", ":");
    weight_k = slice(weights, range(k, k + 1));
    log_weight = log(weight_k);
    log_prob = estimate_log_gaussian_prob(X, mean_k, cov_k);
    columna_k = add(log_prob, log_weight);
    free_tensors(mean_k, cov_k, weight_k, log_weight, log_prob);
    return columna_k;
}

NDArrayList e_step(NDArrayHandle X, NDArrayHandle means, NDArrayHandle covs, NDArrayHandle weights) {
    int K, k;
    NDArrayList lista_columnas;
    NDArrayHandle log_resp, max_log, diferencia, exp_dif, suma, log_suma, log_sum_exp, log_normalizado, responsibilities, lower_bound;
    K = len(weights);
    lista_columnas = declare(K);
    for (k = 0; k < K; k++)
        idx(lista_columnas, k) = weighted_log_prob(X, means, covs, weights, k);
    log_resp = column_stack(&lista_columnas);
    max_log = max(log_resp, axis(1), 1);
    diferencia = sub(log_resp, max_log);
    exp_dif = exp(diferencia);
    suma = sum(exp_dif, axis(1), dtype(X), 1);
    log_suma = log(suma);
    log_sum_exp = add(max_log, log_suma);
    log_normalizado = sub(log_resp, log_sum_exp);
    responsibilities = exp(log_normalizado);
    lower_bound = sum(log_sum_exp);
    free_tensors(lista_columnas, log_resp, max_log, diferencia, exp_dif, suma, log_suma, log_sum_exp, log_normalizado);
    return tolist(responsibilities, lower_bound);
}

NDArrayList component_parameters(NDArrayHandle X, NDArrayHandle resp, NDArrayHandle Nk, int k) {
    double nk;
    NDArrayHandle nk_tensor, columna, r, X_ponderado, suma, mean_k, diff, diff_ponderado, diff_T, producto, cov_k, cov_3d;
    unpack_shape(X, N, D);
    nk_tensor = slice(Nk, range(k, k + 1));
    nk = fmax(asscalar(nk_tensor), 1e-10);
    columna = slice(resp, ":", range(k, k + 1));
    r = reshape(columna, shape(N, 1));
    X_ponderado = mul(X, r);
    suma = sum(X_ponderado, axis(0), dtype(X), 0);
    mean_k = div(suma, nk);
    diff = sub(X, mean_k);
    diff_ponderado = mul(diff, r);
    diff_T = transpose(diff_ponderado);
    producto = matmul(diff_T, diff);
    cov_k = div(producto, nk);
    cov_3d = reshape(cov_k, shape(1, D, D));
    free_tensors(nk_tensor, columna, r, X_ponderado, suma, diff, diff_ponderado, diff_T, producto, cov_k);
    return tolist(mean_k, cov_3d);
}

NDArrayList m_step(NDArrayHandle X, NDArrayHandle resp) {
    int N, K, k;
    NDArrayHandle Nk, weights, mean_k, cov_k, means_nuevo, covs_nuevo;
    NDArrayList lista_means, lista_covs;
    N = len(X);
    K = shape_dim(resp, 1);
    Nk = sum(resp, axis(0), dtype(X), 0);
    weights = div(Nk, (double)N);
    lista_means = declare(K);
    lista_covs = declare(K);
    for (k = 0; k < K; k++) {
        unpack_tensors(component_parameters(X, resp, Nk, k), mean_k, cov_k);
        idx(lista_means, k) = mean_k;
        idx(lista_covs, k) = cov_k;
    }
    means_nuevo = vstack(&lista_means);
    covs_nuevo = vstack(&lista_covs);
    free_tensors(Nk, lista_means, lista_covs);
    return tolist(means_nuevo, covs_nuevo, weights);
}

double em_iteration(NDArrayHandle X, NDArrayHandle means, NDArrayHandle covs, NDArrayHandle weights, NDArrayHandle resp) {
    NDArrayHandle responsibilities, lower_bound, means_nuevo, covs_nuevo, weights_nuevo;
    double lower;
    unpack_tensors(e_step(X, means, covs, weights), responsibilities, lower_bound);
    lower = asscalar(lower_bound);
    copyto(responsibilities, resp);
    unpack_tensors(m_step(X, resp), means_nuevo, covs_nuevo, weights_nuevo);
    copyto(means_nuevo, means);
    copyto(covs_nuevo, covs);
    copyto(weights_nuevo, weights);
    free_tensors(responsibilities, lower_bound, means_nuevo, covs_nuevo, weights_nuevo);
    return lower;
}

NDArrayList fit(NDArrayHandle X, int K, int max_iter, double tol, const char *init_param, const ParamsCustom *params_custom) {
    int N, iter, convergio, n_iter;
    double lower_old, lower, diff;
    NDArrayHandle means, covs, weights, resp, historial_ll, historial, resp_final, lower_final;
    if (ndim(X) != 2 || len(X) < 1 || shape_dim(X, 1) < 1 || K < 1 || max_iter < 1 || tol < 0 ||
        (strcmp(dtype(X), "float32") && strcmp(dtype(X), "float64"))) {
        fprintf(stderr, "Parametros de fit invalidos\n");
        exit(EXIT_FAILURE);
    }
    N = len(X);
    unpack_tensors(initialize_parameters(X, K, init_param, params_custom), means, covs, weights);
    resp = zeros(shape(N, K), dtype(X));
    historial = zeros(shape(max_iter), "float64");
    lower_old = -1e100;
    convergio = 0;
    for (iter = 1; iter <= max_iter; iter++) {
        lower = em_iteration(X, means, covs, weights, resp);
        slice_assign(historial, lower, iter - 1);
        diff = fabs(lower - lower_old) / N;
        if (diff < tol) {
            convergio = 1;
            printf("Convergencia alcanzada en iteracion %d\n", iter);
            break;
        }
        lower_old = lower;
    }
    if (!convergio) fprintf(stderr, "El algoritmo no convergio en %d iteraciones\n", max_iter);
    n_iter = iter <= max_iter ? iter : max_iter;
    historial_ll = slice(historial, range(0, n_iter));
    unpack_tensors(e_step(X, means, covs, weights), resp_final, lower_final);
    copyto(resp_final, resp);
    free_tensors(historial, resp_final, lower_final);
    return tolist(resp, means, covs, weights, historial_ll);
}

int main(void) {
    NDArrayHandle X, resp, means, covs, weights, historial_ll, asignaciones;
    int K;
    K = 2;
    X = array(float64(0.10, 0.10, 0.15, 0.20, 0.20, 0.10, 0.12, 0.16, 0.80, 0.80, 0.85, 0.90, 0.90, 0.80, 0.82, 0.86), shape(8, 2));
    unpack_tensors(fit(X, K, 100, 1e-3, "random_from_data", NULL), resp, means, covs, weights, historial_ll);
    asignaciones = argmax(resp, 1);
    printf("Responsabilidades:\n%s\n", asstr(resp));
    printf("Medias:\n%s\n", asstr(means));
    printf("Covarianzas:\n%s\n", asstr(covs));
    printf("Pesos:\n%s\n", asstr(weights));
    printf("Historial LL:\n%s\n", asstr(historial_ll));
    printf("Asignaciones:\n%s\n", asstr(asignaciones));
    free_tensors(X, resp, means, covs, weights, historial_ll, asignaciones);
    return 0;
}