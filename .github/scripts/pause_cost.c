// Time of the PAUSE instruction on this CPU, and of the 4000-PAUSE spin the
// parallel collector's reader runs before it sleeps.
//
//     gcc -O2 -o pause_cost pause_cost.c && ./pause_cost
//
// Prints one JSON object: the median nanoseconds of one PAUSE and of the
// whole spin, over many runs.
#include <emmintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define SPIN 4000
#define RUNS 501

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void) {
    static double t[RUNS];
    for (int r = 0; r < RUNS; r++) {
        double t0 = now_ns();
        for (int i = 0; i < SPIN; i++) _mm_pause();
        t[r] = now_ns() - t0;
    }
    qsort(t, RUNS, sizeof t[0], cmp);
    double spin = t[RUNS / 2];
    printf("{\"spin_pauses\": %d, \"spin_ns\": %.0f, \"pause_ns\": %.2f, \"spin_p10_ns\": %.0f, \"spin_p90_ns\": %.0f}\n",
           SPIN, spin, spin / SPIN, t[RUNS / 10], t[RUNS * 9 / 10]);
    return 0;
}
