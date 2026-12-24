/* M5 common timing driver for V1-V5.
 * Build with -DK_<KERNEL>; add -DCALL_SEQ to time <kernel>_seq instead of <kernel>_omp.
 * Usage: prog SIZE SEED RUNS   -> one JSON line. 1 warm-up run is not measured.
 * Allocation, input generation and verification are outside the timed region. */
#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(K_VECTOR_ADD)
#include "../common/vector_add.h"
#define FN(s) vector_add##s
#elif defined(K_MATRIX_MULTIPLY)
#include "../common/matrix_multiply.h"
#define FN(s) matrix_multiply##s
#elif defined(K_ARRAY_SUM)
#include "../common/array_sum.h"
#define FN(s) array_sum##s
#elif defined(K_MOVING_AVERAGE)
#include "../common/moving_average.h"
#define FN(s) moving_average##s
#elif defined(K_PREFIX_SUM)
#include "../common/prefix_sum.h"
#define FN(s) prefix_sum##s
#elif defined(K_HISTOGRAM)
#include "../common/histogram.h"
#define FN(s) histogram##s
#else
#error "define a kernel macro"
#endif

#ifdef CALL_SEQ
#define TARGET FN(_seq)
#else
#define TARGET FN(_omp)
#endif

#define WINDOW 100

static unsigned long long state;
static unsigned next_u(void) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (unsigned)(state >> 33);
}
static void *xalloc(size_t bytes) {
    void *p = calloc(1, bytes);
    if (!p) { fprintf(stderr, "allocation failed\n"); exit(2); }
    return p;
}
static double *random_doubles(size_t n) {
    double *p = xalloc(n * sizeof(double));
    for (size_t i = 0; i < n; i++) p[i] = (double)(next_u() % 2000) / 10.0 - 100.0;
    return p;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s size seed runs\n", argv[0]); return 2; }
    size_t n = strtoull(argv[1], NULL, 10);
    state = strtoull(argv[2], NULL, 10);
    int runs = atoi(argv[3]);
    if (n == 0 || runs < 1) return 2;

    /* count = number of output elements; out/ref hold them */
#if defined(K_MATRIX_MULTIPLY)
    size_t count = n * n;
#elif defined(K_ARRAY_SUM)
    size_t count = 1;
#elif defined(K_HISTOGRAM)
    size_t count = HISTOGRAM_BINS;
#else
    size_t count = n;
#endif

#if defined(K_HISTOGRAM)
    unsigned char *in = xalloc(n);
    for (size_t i = 0; i < n; i++) in[i] = (unsigned char)(next_u() % HISTOGRAM_BINS);
    size_t *out = xalloc(count * sizeof(size_t)), *ref = xalloc(count * sizeof(size_t));
#define CALL(f, o) f(in, o, n)
#else
    double *a = random_doubles(count > n ? count : n);
    double *out = xalloc(count * sizeof(double)), *ref = xalloc(count * sizeof(double));
#if defined(K_VECTOR_ADD)
    double *b = random_doubles(n);
#define CALL(f, o) f(a, b, o, n)
#elif defined(K_MATRIX_MULTIPLY)
    double *b = random_doubles(count);
#define CALL(f, o) f(a, b, o, n)
#elif defined(K_ARRAY_SUM)
#define CALL(f, o) ((o)[0] = f(a, n))
#elif defined(K_MOVING_AVERAGE)
#define CALL(f, o) f(a, o, n, WINDOW)
#else
#define CALL(f, o) f(a, o, n)
#endif
#endif

    CALL(FN(_seq), ref);
    CALL(TARGET, out); /* warm-up */

    int ok = 1;
    printf("{\"times_s\": [");
    for (int r = 0; r < runs; r++) {
        memset(out, 0, count * sizeof(*out));
        double t0 = omp_get_wtime();
        CALL(TARGET, out);
        double t1 = omp_get_wtime();
        printf("%s%.9f", r ? ", " : "", t1 - t0);
        for (size_t i = 0; i < count; i++) {
#if defined(K_HISTOGRAM)
            if (out[i] != ref[i]) ok = 0;
#else
            double scale = fmax(1.0, fmax(fabs(out[i]), fabs(ref[i])));
            if (!(fabs(out[i] - ref[i]) <= 1e-8 * scale)) ok = 0;
#endif
        }
    }
    printf("], \"correct\": %s}\n", ok ? "true" : "false");
    return 0;
}
