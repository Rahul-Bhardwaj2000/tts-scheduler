// readbw.c - pure READ memory-bandwidth test (no stores in the timed loop).
// Sums a large array of doubles with AVX-512, 8 independent zmm accumulators
// per thread so the loop is not limited by the FP-add dependency chain.
// Array is first-touched in parallel with the same static schedule used to read it.
// Build: gcc -O3 -march=native -fopenmp readbw.c -o readbw
// Run:   OMP_NUM_THREADS=n OMP_PLACES="{0},{2}" OMP_PROC_BIND=true ./readbw [bytes] [passes]
#define _GNU_SOURCE
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>

#ifndef __AVX512F__
#error "AVX-512F not enabled; compile with -march=native on an avx512f machine"
#endif

static double sum_chunk(const double *p, size_t n) { // n multiple of 64
    __m512d a0 = _mm512_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
    __m512d a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (size_t i = 0; i < n; i += 64) {
        a0 = _mm512_add_pd(a0, _mm512_load_pd(p + i));
        a1 = _mm512_add_pd(a1, _mm512_load_pd(p + i + 8));
        a2 = _mm512_add_pd(a2, _mm512_load_pd(p + i + 16));
        a3 = _mm512_add_pd(a3, _mm512_load_pd(p + i + 24));
        a4 = _mm512_add_pd(a4, _mm512_load_pd(p + i + 32));
        a5 = _mm512_add_pd(a5, _mm512_load_pd(p + i + 40));
        a6 = _mm512_add_pd(a6, _mm512_load_pd(p + i + 48));
        a7 = _mm512_add_pd(a7, _mm512_load_pd(p + i + 56));
    }
    a0 = _mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3));
    a4 = _mm512_add_pd(_mm512_add_pd(a4, a5), _mm512_add_pd(a6, a7));
    return _mm512_reduce_add_pd(_mm512_add_pd(a0, a4));
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    size_t bytes = argc > 1 ? strtoull(argv[1], 0, 10) : (1ULL << 30);
    int passes = argc > 2 ? atoi(argv[2]) : 20;
    int nt = omp_get_max_threads();
    size_t n = (bytes / 8) & ~(size_t)(64 * 64 - 1); // multiple of 4096 elements
    size_t per = (n / nt) & ~(size_t)511;            // per-thread chunk: multiple of 512 doubles (4 KiB)
    n = per * nt;
    bytes = n * 8;

    double *a = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (a == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(a, bytes, MADV_HUGEPAGE);

    // parallel first touch, same thread->chunk mapping as the read loop
    #pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num();
        double *p = a + (size_t)t * per;
        for (size_t i = 0; i < per; i++) p[i] = 1.0;
        cpu_set_t set; sched_getaffinity(0, sizeof set, &set);
        #pragma omp critical
        {
            printf("thread %d running on cpu %d, affinity mask:", t, sched_getcpu());
            for (int c = 0; c < 64; c++) if (CPU_ISSET(c, &set)) printf(" %d", c);
            printf("\n");
        }
    }
    printf("threads=%d array=%.3f GiB (%zu bytes) per-thread chunk=%.1f MiB passes=%d\n",
           nt, bytes / 1073741824.0, bytes, per * 8 / 1048576.0, passes);

    double *times = malloc(sizeof(double) * passes);
    volatile double sink = 0;
    double expect = (double)n, total = 0;
    for (int k = 0; k < passes; k++) {
        double s = 0;
        double t0 = omp_get_wtime();
        #pragma omp parallel num_threads(nt) reduction(+:s)
        {
            int t = omp_get_thread_num();
            s += sum_chunk(a + (size_t)t * per, per);
        }
        double t1 = omp_get_wtime();
        times[k] = t1 - t0;
        sink = s; total = s;
        if (s != expect) { printf("CHECKSUM MISMATCH pass %d: %f != %f\n", k, s, expect); return 2; }
    }
    qsort(times, passes, sizeof(double), cmpd);
    double gb = bytes / 1e9;
    printf("checksum ok (sum=%.0f)\n", total);
    printf("READ GB/s (1e9 bytes): best=%.2f median=%.2f worst=%.2f  (best time %.4f s)\n",
           gb / times[0], gb / times[passes / 2], gb / times[passes - 1], times[0]);
    (void)sink;
    return 0;
}
