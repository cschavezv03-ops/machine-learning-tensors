// Desde ml-lab, en ml shell:
// gcc -Ibook machine-learning-tensors/class_coding/GMM/gmm_validaciones.c book/sml.c book/tk_draw.c -o gmm_validaciones -lTensors_cpu -ltcl -ltk
// ./gmm_validaciones
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Tensors.h"
#include "sml.h"

static NDArrayList initialize_parameters(NDArrayHandle X, int K, const char *metodo,
                                  NDArrayList params_custom) {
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

static NDArrayHandle estimate_log_gaussian_prob(NDArrayHandle X, NDArrayHandle mean, NDArrayHandle cov) {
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

static NDArrayList e_step(NDArrayHandle X, NDArrayHandle means, NDArrayHandle covs, NDArrayHandle weights) {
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

static NDArrayList m_step(NDArrayHandle X, NDArrayHandle resp) {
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

static NDArrayList fit(NDArrayHandle X, int K, int max_iter, double tol, const char *metodo,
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

#define verificar(condicion, mensaje) do {               \
    if (!(condicion)) {                                 \
        fprintf(stderr, "FALLO: %s\n", (mensaje));        \
        exit(EXIT_FAILURE);                             \
    }                                                    \
} while (0)

static double error_maximo(NDArrayHandle obtenido, NDArrayHandle esperado) {
    verificar(ndim(obtenido) == ndim(esperado), "Numero de dimensiones");
    for (int eje = 0; eje < ndim(esperado); eje++)
        verificar(shape_dim(obtenido, eje) == shape_dim(esperado, eje), "Forma del tensor");

    NDArrayHandle diferencia = sub(obtenido, esperado);
    NDArrayHandle error = abs(diferencia);
    NDArrayHandle maximo = max(error);
    double resultado = asscalar(maximo);
    free_tensors(diferencia, error, maximo);
    return resultado;
}

static void validar_inicializacion(void) {
    NDArrayHandle X = array(float64(0.1, 0.2, 0.8, 0.9), shape(2, 2));
    NDArrayHandle X_invertido = flip(X, axis(0));
    NDArrayHandle covs_esperadas = array(float64(0.01, 0, 0, 0.01, 0.01, 0, 0, 0.01), shape(2, 2, 2));
    NDArrayHandle pesos_esperados = full(0.5, shape(2), "float64");
    NDArrayHandle means, covs, weights;

    unpack_tensors(initialize_parameters(X, 2, "random_from_data", (NDArrayList){0}), means, covs, weights);
    verificar(error_maximo(means, X) < 1e-6 || error_maximo(means, X_invertido) < 1e-6,
              "random_from_data selecciona filas sin reemplazo");
    verificar(error_maximo(covs, covs_esperadas) < 1e-6, "Covarianzas iniciales: 0.01 I");
    verificar(error_maximo(weights, pesos_esperados) < 1e-6, "Pesos iniciales: 1 / K");
    free_tensors(means, covs, weights);

    unpack_tensors(initialize_parameters(X, 2, "random", (NDArrayList){0}), means, covs, weights);
    NDArrayHandle minimo = min(means);
    NDArrayHandle maximo = max(means);
    verificar(ndim(means) == 2 && len(means) == 2 && shape_dim(means, 1) == 2, "Forma de las medias aleatorias");
    verificar(asscalar(minimo) >= 0.0 && asscalar(maximo) <= 1.0, "Medias aleatorias en [0, 1]");
    verificar(error_maximo(covs, covs_esperadas) < 1e-6, "Covarianzas de random");
    verificar(error_maximo(weights, pesos_esperados) < 1e-6, "Pesos de random");
    free_tensors(means, covs, weights, minimo, maximo);

    NDArrayHandle pesos_custom = array(float64(0.25, 0.75), shape(2));
    NDArrayList custom = tolist(X_invertido, covs_esperadas, pesos_custom);
    unpack_tensors(initialize_parameters(X, 2, "custom", custom), means, covs, weights);
    verificar(error_maximo(means, X_invertido) < 1e-6, "Medias de custom");
    verificar(error_maximo(covs, covs_esperadas) < 1e-6, "Covarianzas de custom");
    verificar(error_maximo(weights, pesos_custom) < 1e-6, "Pesos de custom");
    free_tensors(X, X_invertido, covs_esperadas, pesos_esperados, pesos_custom, means, covs, weights);
    puts("OK: inicializacion");
}

static void validar_gaussiana_y_expectativa(void) {
    NDArrayHandle X = array(float64(0.5, 0.5, 100.0, 100.0), shape(2, 2));
    NDArrayHandle mean = zeros(shape(2), "float64");
    NDArrayHandle cov = array(float64(0.25, 0, 0, 0.25), shape(2, 2));
    NDArrayHandle log_prob = estimate_log_gaussian_prob(X, mean, cov);
    NDArrayHandle ejemplo = slice(log_prob, range(0, 1));
    double resultado = asscalar(ejemplo);
    verificar(__builtin_fabs(resultado - (-1.4516)) < 5e-5, "Log-densidad del ejemplo del PDF");
    printf("OK: log-densidad del PDF = %.4f\n", resultado);

    NDArrayHandle means = zeros(shape(2, 2), "float64");
    NDArrayHandle covs = stack(0, cov, cov);
    NDArrayHandle weights = array(float64(0.25, 0.75), shape(2));
    NDArrayHandle esperadas = array(float64(0.25, 0.75, 0.25, 0.75), shape(2, 2));
    NDArrayHandle resp, lower;
    unpack_tensors(e_step(X, means, covs, weights), resp, lower);
    verificar(error_maximo(resp, esperadas) < 1e-6, "Responsabilidades normalizadas, incluso para el punto lejano");
    NDArrayHandle total = sum(log_prob);
    verificar(__builtin_fabs(asscalar(lower) - asscalar(total)) < 1e-6, "Log-verosimilitud de gaussianas identicas");
    free_tensors(X, mean, cov, log_prob, ejemplo, means, covs, weights, esperadas, resp, lower, total);
    puts("OK: paso E");

    X = array(float64(1.0, 1.5), shape(1, 2));
    mean = zeros(shape(2), "float64");
    cov = array(float64(1.0, 0.5, 0.5, 1.25), shape(2, 2));
    log_prob = estimate_log_gaussian_prob(X, mean, cov);
    verificar(__builtin_fabs(asscalar(log_prob) - (-2.8378770664)) < 1e-5,
              "Log-densidad con covarianza no diagonal");
    free_tensors(X, mean, cov, log_prob);
}

static void validar_maximizacion(void) {
    NDArrayHandle X = array(float64(0, 0, 2, 4), shape(2, 2));
    NDArrayHandle resp = array(float64(0.75, 0.25, 0.5, 0.5), shape(2, 2));
    NDArrayHandle medias_esperadas = array(float64(0.8, 1.6, 4.0 / 3, 8.0 / 3), shape(2, 2));
    NDArrayHandle covs_esperadas = array(float64(0.96, 1.92, 1.92, 3.84,
                                                8.0 / 9, 16.0 / 9, 16.0 / 9, 32.0 / 9), shape(2, 2, 2));
    NDArrayHandle pesos_esperados = array(float64(0.625, 0.375), shape(2));
    NDArrayHandle means, covs, weights;
    unpack_tensors(m_step(X, resp), means, covs, weights);
    verificar(error_maximo(means, medias_esperadas) < 1e-6, "Medias ponderadas");
    verificar(error_maximo(covs, covs_esperadas) < 1e-6, "Covarianzas ponderadas");
    verificar(error_maximo(weights, pesos_esperados) < 1e-6, "Pesos actualizados: Nk / N");
    free_tensors(resp, medias_esperadas, covs_esperadas, pesos_esperados, means, covs, weights);

    resp = array(float64(1, 0, 1, 0), shape(2, 2));
    unpack_tensors(m_step(X, resp), means, covs, weights);
    NDArrayHandle cov_vacia = slice(covs, 1, ":", ":");
    NDArrayHandle ceros = zeros(shape(2, 2), "float64");
    verificar(error_maximo(cov_vacia, ceros) < 1e-6, "Covarianza de un grupo vacio sin division por cero");
    free_tensors(X, resp, means, covs, weights, cov_vacia, ceros);
    puts("OK: paso M");
}

static void validar_convergencia(void) {
    NDArrayHandle X = array(float64(0.1, 0.1, 0.2, 0.2, 0.8, 0.8, 0.9, 0.9), shape(4, 2));
    NDArrayHandle medias_iniciales = array(float64(0.1, 0.1, 0.9, 0.9), shape(2, 2));
    NDArrayHandle covs_iniciales = array(float64(0.01, 0, 0, 0.01, 0.01, 0, 0, 0.01), shape(2, 2, 2));
    NDArrayHandle pesos_iniciales = full(0.5, shape(2), "float64");
    NDArrayList custom = tolist(medias_iniciales, covs_iniciales, pesos_iniciales);
    double tol = 1e-3;
    NDArrayHandle resp, means, covs, weights, historial;
    unpack_tensors(fit(X, 2, 100, tol, "custom", custom), resp, means, covs, weights, historial);

    int n_iter = len(historial);
    verificar(n_iter >= 2 && n_iter < 100, "Convergencia antes del limite");
    NDArrayHandle anterior = slice(historial, range(n_iter - 2, n_iter - 1));
    NDArrayHandle ultimo = slice(historial, range(n_iter - 1, n_iter));
    verificar(__builtin_fabs(asscalar(ultimo) - asscalar(anterior)) / len(X) < tol,
              "Cambio de log-verosimilitud por muestra");
    NDArrayHandle asignaciones = argmax(resp, 1);
    NDArrayHandle esperadas = array(int64(0, 0, 1, 1), shape(4));
    verificar(error_maximo(asignaciones, esperadas) == 0, "Asignaciones por maxima responsabilidad");
    free_tensors(resp, means, covs, weights, historial, anterior, ultimo, asignaciones, esperadas);

    custom = tolist(medias_iniciales, covs_iniciales, pesos_iniciales);
    unpack_tensors(fit(X, 2, 1, tol, "custom", custom), resp, means, covs, weights, historial);
    verificar(len(historial) == 1, "Limite de iteraciones");
    free_tensors(X, medias_iniciales, covs_iniciales, pesos_iniciales, resp, means, covs, weights, historial);
    puts("OK: convergencia y limite de iteraciones");
}

static void validar_iris(void) {
    CSV_Container dataset = load_csv("data/iris.csv", ",", 1);
    verificar(dataset.dataset && dataset.rows == 150 && dataset.cols == 5,
              "Iris contiene 150 filas y cuatro medidas");

    NDArrayHandle X = slice(dataset.dataset, ":", range(0, -1));
    NDArrayHandle Y = slice(dataset.dataset, ":", -1);
    NDArrayHandle minmax = dataset_minmax(X);
    normalize_dataset(X, minmax);
    NDArrayHandle medias = mean(X, axis(0));
    NDArrayHandle stdevs = std(X, axis(0), "float32", 0, 1);
    standardize_dataset(X, medias, stdevs);
    free_tensors(minmax, medias, stdevs);

    NDArrayHandle medias_X = mean(X, axis(0));
    NDArrayHandle desvios_X = std(X, axis(0), "float32", 0, 1);
    NDArrayHandle ceros = zeros(shape(4), "float32");
    NDArrayHandle unos = ones(shape(4), "float32");
    verificar(error_maximo(medias_X, ceros) < 1e-5, "Media cero por columna");
    verificar(error_maximo(desvios_X, unos) < 1e-5, "Desviacion uno por columna");
    free_tensors(medias_X, desvios_X, ceros, unos);

    seed(42);
    NDArrayHandle resp, means, covs, weights, historial;
    unpack_tensors(fit(X, 3, 100, 1e-3, "random_from_data", (NDArrayList){0}),
                   resp, means, covs, weights, historial);
    NDArrayHandle sumas = sum(resp, axis(1));
    NDArrayHandle esperadas = ones(shape(len(X)), dtype(X));
    verificar(error_maximo(sumas, esperadas) < 1e-6, "Responsabilidades de Iris normalizadas");
    NDArrayHandle suma_pesos = sum(weights);
    verificar(__builtin_fabs(asscalar(suma_pesos) - 1.0) < 1e-6, "Pesos de Iris normalizados");

    int n_iter = len(historial);
    verificar(n_iter >= 2 && n_iter < 100, "Convergencia en Iris antes del limite");
    NDArrayHandle iniciales = slice(historial, range(0, n_iter - 1));
    NDArrayHandle siguientes = slice(historial, range(1, n_iter));
    NDArrayHandle mejoras = sub(siguientes, iniciales);
    NDArrayHandle minima = min(mejoras);
    verificar(asscalar(minima) >= -1e-4, "Log-verosimilitud no decreciente en Iris");

    NDArrayHandle resp_final, lower_final;
    unpack_tensors(e_step(X, means, covs, weights), resp_final, lower_final);
    NDArrayHandle ultimo = slice(historial, range(n_iter - 1, n_iter));
    verificar(error_maximo(resp, resp_final) < 1e-10 &&
              __builtin_fabs(asscalar(ultimo) - asscalar(lower_final)) < 1e-10,
              "El ajuste devuelve las responsabilidades y la log-verosimilitud del modelo final");
    NDArrayHandle grupos = argmax(resp, 1);
    NDArrayHandle matriz = confusion_matrix(Y, grupos);
    NDArrayHandle conteo = sum(matriz);
    verificar(asscalar(conteo) == dataset.rows, "La matriz incluye todas las muestras");
    printf("OK: Iris estandarizado, %d iteraciones, log-verosimilitud final %.6f\n",
           n_iter, asscalar(ultimo));
    free_tensors(X, Y, grupos, matriz, conteo);
    free_tensors(resp, means, covs, weights, historial, sumas, esperadas, suma_pesos,
                 iniciales, siguientes, mejoras, minima, resp_final, lower_final, ultimo);
    free_csv_container(&dataset);
}

int main(void) {
    seed(42);
    validar_inicializacion();
    validar_gaussiana_y_expectativa();
    validar_maximizacion();
    validar_convergencia();
    validar_iris();
    puts("Todas las validaciones pasaron.");
    return EXIT_SUCCESS;
}
