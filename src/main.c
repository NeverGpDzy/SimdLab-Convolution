#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "convolution.h"
#include "image_io.h"
#include "utils.h"

int main(int argc, char *argv[])
{
    // 解析参数
    size_t width = 1920;
    size_t height = 1080;
    size_t kernel_size = 3;
    int iterations = 100;

    if (argc > 1)
        width = atoi(argv[1]);
    if (argc > 2)
        height = atoi(argv[2]);
    if (argc > 3)
        kernel_size = atoi(argv[3]);
    if (argc > 4)
        iterations = atoi(argv[4]);

    printf("=== Image Convolution Benchmark ===\n\n");

    // 打印系统信息
    print_cpu_info();
    print_simd_support();
    printf("\n");

    printf("Configuration:\n");
    printf("  Image size: %zu x %zu\n", width, height);
    printf("  Kernel size: %zu x %zu\n", kernel_size, kernel_size);
    printf("  Iterations: %d\n", iterations);
    printf("\n");

    // 创建测试数据
    Image *src = create_image(width, height, 1);
    fill_image_random(src);

    Image *dst_baseline = create_image(width, height, 1);
    Image *dst_sse = create_image(width, height, 1);
    Image *dst_avx2 = create_image(width, height, 1);
    Image *dst_avx512 = create_image(width, height, 1);

    // 创建卷积核
    Kernel *kernel = create_kernel(kernel_size);
    if (kernel_size == 3)
    {
        set_kernel_from_array(kernel, KERNEL_GAUSSIAN_3x3);
    }
    else if (kernel_size == 5)
    {
        set_kernel_from_array(kernel, KERNEL_GAUSSIAN_5x5);
    }
    else
    {
        // 创建高斯核
        free_kernel(kernel);
        kernel = create_gaussian_kernel(kernel_size, kernel_size / 3.0f);
    }

    printf("Using kernel:\n");
    print_kernel(kernel);
    printf("\n");

    // 测试各个实现
    printf("Performance Results:\n");
    printf("%-15s %-12s %-12s %-12s %-12s\n",
           "Implementation", "Time(ms)", "GFLOPS", "GB/s", "Speedup");
    printf("================================================================\n");

    // Baseline
    PerformanceResult baseline_result = measure_performance(
        convolution_baseline, "Baseline", src, dst_baseline, kernel, iterations);
    printf("%-15s %-12.3f %-12.2f %-12.2f %-12s\n",
           baseline_result.implementation,
           baseline_result.elapsed_time * 1000,
           baseline_result.gflops,
           baseline_result.gb_per_sec,
           "1.00x");

    // SSE
    PerformanceResult sse_result = measure_performance(
        convolution_sse, "SSE", src, dst_sse, kernel, iterations);
    double sse_speedup = baseline_result.elapsed_time / sse_result.elapsed_time;
    printf("%-15s %-12.3f %-12.2f %-12.2f %-12.2fx\n",
           sse_result.implementation,
           sse_result.elapsed_time * 1000,
           sse_result.gflops,
           sse_result.gb_per_sec,
           sse_speedup);

    // AVX2
    PerformanceResult avx2_result = measure_performance(
        convolution_avx2, "AVX2", src, dst_avx2, kernel, iterations);
    double avx2_speedup = baseline_result.elapsed_time / avx2_result.elapsed_time;
    printf("%-15s %-12.3f %-12.2f %-12.2f %-12.2fx\n",
           avx2_result.implementation,
           avx2_result.elapsed_time * 1000,
           avx2_result.gflops,
           avx2_result.gb_per_sec,
           avx2_speedup);

    // AVX-512
    PerformanceResult avx512_result = measure_performance(
        convolution_avx512, "AVX-512", src, dst_avx512, kernel, iterations);
    double avx512_speedup = baseline_result.elapsed_time / avx512_result.elapsed_time;
    printf("%-15s %-12.3f %-12.2f %-12.2f %-12.2fx\n",
           avx512_result.implementation,
           avx512_result.elapsed_time * 1000,
           avx512_result.gflops,
           avx512_result.gb_per_sec,
           avx512_speedup);

    printf("\n");

    // 验证正确性
    printf("Correctness Check (RMSE vs Baseline):\n");
    printf("  SSE:     %.6e %s\n",
           calculate_rmse(dst_baseline, dst_sse),
           verify_correctness(dst_baseline, dst_sse, 1e-5) ? "✓" : "✗");
    printf("  AVX2:    %.6e %s\n",
           calculate_rmse(dst_baseline, dst_avx2),
           verify_correctness(dst_baseline, dst_avx2, 1e-5) ? "✓" : "✗");
    printf("  AVX-512: %.6e %s\n",
           calculate_rmse(dst_baseline, dst_avx512),
           verify_correctness(dst_baseline, dst_avx512, 1e-5) ? "✓" : "✗");

    // 清理
    free_image(src);
    free_image(dst_baseline);
    free_image(dst_sse);
    free_image(dst_avx2);
    free_image(dst_avx512);
    free_kernel(kernel);

    return 0;
}