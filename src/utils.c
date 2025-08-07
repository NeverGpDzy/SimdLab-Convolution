#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <cpuid.h>

// 获取时间
double get_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// 对齐内存分配
void *aligned_malloc(size_t size, size_t alignment)
{
    void *ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0)
    {
        return NULL;
    }
    return ptr;
}

// 释放对齐内存
void aligned_free(void *ptr)
{
    free(ptr);
}

// 测量性能
PerformanceResult measure_performance(
    ConvolutionFunc func,
    const char *name,
    const Image *src,
    Image *dst,
    const Kernel *kernel,
    int iterations)
{
    PerformanceResult result;
    result.implementation = name;

    // 预热
    for (int i = 0; i < 2; i++)
    {
        func(src, dst, kernel);
    }

    // 计时
    double start = get_time();
    for (int i = 0; i < iterations; i++)
    {
        func(src, dst, kernel);
    }
    double end = get_time();

    result.elapsed_time = (end - start) / iterations;

    // 计算GFLOPS
    size_t valid_pixels = (src->width - kernel->size + 1) *
                          (src->height - kernel->size + 1) *
                          src->channels;
    size_t ops_per_pixel = kernel->size * kernel->size * 2;
    double total_ops = valid_pixels * ops_per_pixel;
    result.gflops = (total_ops / 1e9) / result.elapsed_time;

    // 计算带宽
    size_t bytes_read = src->width * src->height * src->channels * sizeof(float);
    size_t bytes_written = dst->width * dst->height * dst->channels * sizeof(float);
    result.gb_per_sec = ((bytes_read + bytes_written) / 1e9) / result.elapsed_time;

    return result;
}

// 计算RMSE
double calculate_rmse(const Image *img1, const Image *img2)
{
    if (!img1 || !img2)
        return -1.0;
    if (img1->width != img2->width ||
        img1->height != img2->height ||
        img1->channels != img2->channels)
    {
        return -1.0;
    }

    size_t total = img1->width * img1->height * img1->channels;
    double sum = 0.0;

    for (size_t i = 0; i < total; i++)
    {
        double diff = img1->data[i] - img2->data[i];
        sum += diff * diff;
    }

    return sqrt(sum / total);
}

// 验证正确性
int verify_correctness(const Image *reference, const Image *test, double tolerance)
{
    double rmse = calculate_rmse(reference, test);
    if (rmse < 0)
        return 0;
    return rmse < tolerance;
}

// 打印CPU信息
void print_cpu_info(void)
{
    char cpu_brand[48];
    unsigned int eax, ebx, ecx, edx;

    // 获取CPU品牌字符串
    __cpuid(0x80000002, eax, ebx, ecx, edx);
    memcpy(cpu_brand + 0, &eax, 4);
    memcpy(cpu_brand + 4, &ebx, 4);
    memcpy(cpu_brand + 8, &ecx, 4);
    memcpy(cpu_brand + 12, &edx, 4);

    __cpuid(0x80000003, eax, ebx, ecx, edx);
    memcpy(cpu_brand + 16, &eax, 4);
    memcpy(cpu_brand + 20, &ebx, 4);
    memcpy(cpu_brand + 24, &ecx, 4);
    memcpy(cpu_brand + 28, &edx, 4);

    __cpuid(0x80000004, eax, ebx, ecx, edx);
    memcpy(cpu_brand + 32, &eax, 4);
    memcpy(cpu_brand + 36, &ebx, 4);
    memcpy(cpu_brand + 40, &ecx, 4);
    memcpy(cpu_brand + 44, &edx, 4);

    cpu_brand[47] = '\0';
    printf("CPU: %s\n", cpu_brand);
}

// 打印SIMD支持
void print_simd_support(void)
{
    unsigned int eax, ebx, ecx, edx;

    __cpuid(1, eax, ebx, ecx, edx);
    printf("SIMD Support:\n");
    printf("  SSE:     %s\n", (edx & (1 << 25)) ? "Yes" : "No");
    printf("  SSE2:    %s\n", (edx & (1 << 26)) ? "Yes" : "No");
    printf("  SSE3:    %s\n", (ecx & (1 << 0)) ? "Yes" : "No");
    printf("  SSSE3:   %s\n", (ecx & (1 << 9)) ? "Yes" : "No");
    printf("  SSE4.1:  %s\n", (ecx & (1 << 19)) ? "Yes" : "No");
    printf("  SSE4.2:  %s\n", (ecx & (1 << 20)) ? "Yes" : "No");
    printf("  AVX:     %s\n", (ecx & (1 << 28)) ? "Yes" : "No");

    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    printf("  AVX2:    %s\n", (ebx & (1 << 5)) ? "Yes" : "No");
    printf("  AVX512F: %s\n", (ebx & (1 << 16)) ? "Yes" : "No");
}