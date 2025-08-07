#include <stdio.h>
#include <stdlib.h>
#include "convolution.h"
#include "image_io.h"
#include "utils.h"

void benchmark_sizes()
{
    printf("=== Performance Scaling Test ===\n\n");

    size_t sizes[] = {256, 512, 1024, 1920, 2560, 3840};
    int num_sizes = 6;

    Kernel *kernel = create_kernel(3);
    set_kernel_from_array(kernel, KERNEL_GAUSSIAN_3x3);

    printf("Image Size | Baseline | SSE     | AVX2    | AVX-512\n");
    printf("-----------|----------|---------|---------|----------\n");

    for (int i = 0; i < num_sizes; i++)
    {
        size_t size = sizes[i];
        Image *src = create_image(size, size, 1);
        fill_image_random(src);

        Image *dst = create_image(size, size, 1);

        printf("%4zux%-4zu |", size, size);

        // Baseline
        PerformanceResult r = measure_performance(
            convolution_baseline, "Baseline", src, dst, kernel, 10);
        printf(" %7.2f |", r.elapsed_time * 1000);

        // SSE
        r = measure_performance(
            convolution_sse, "SSE", src, dst, kernel, 10);
        printf(" %7.2f |", r.elapsed_time * 1000);

        // AVX2
        r = measure_performance(
            convolution_avx2, "AVX2", src, dst, kernel, 10);
        printf(" %7.2f |", r.elapsed_time * 1000);

        // AVX-512
        r = measure_performance(
            convolution_avx512, "AVX-512", src, dst, kernel, 10);
        printf(" %7.2f\n", r.elapsed_time * 1000);

        free_image(src);
        free_image(dst);
    }

    free_kernel(kernel);
}

void benchmark_kernels()
{
    printf("\n=== Kernel Size Impact ===\n\n");

    size_t kernel_sizes[] = {3, 5, 7, 9, 11};
    int num_kernels = 5;

    Image *src = create_image(1024, 1024, 1);
    fill_image_random(src);
    Image *dst = create_image(1024, 1024, 1);

    printf("Kernel | Baseline | SSE     | AVX2    | AVX-512\n");
    printf("-------|----------|---------|---------|----------\n");

    for (int i = 0; i < num_kernels; i++)
    {
        size_t ksize = kernel_sizes[i];
        Kernel *kernel = create_gaussian_kernel(ksize, ksize / 3.0f);

        printf("%2zux%-2zu |", ksize, ksize);

        // Test each implementation
        PerformanceResult r = measure_performance(
            convolution_baseline, "Baseline", src, dst, kernel, 10);
        printf(" %7.2f |", r.elapsed_time * 1000);

        r = measure_performance(
            convolution_sse, "SSE", src, dst, kernel, 10);
        printf(" %7.2f |", r.elapsed_time * 1000);

        r = measure_performance(
            convolution_avx2, "AVX2", src, dst, kernel, 10);
        printf(" %7.2f |", r.elapsed_time * 1000);

        r = measure_performance(
            convolution_avx512, "AVX-512", src, dst, kernel, 10);
        printf(" %7.2f\n", r.elapsed_time * 1000);

        free_kernel(kernel);
    }

    free_image(src);
    free_image(dst);
}

int main()
{
    print_cpu_info();
    print_simd_support();
    printf("\n");

    benchmark_sizes();
    benchmark_kernels();

    return 0;
}