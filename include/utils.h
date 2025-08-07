#ifndef UTILS_H
#define UTILS_H

#include "convolution.h"
#include <stddef.h>

// 时间测量
double get_time(void);

// 性能测量
PerformanceResult measure_performance(
    ConvolutionFunc func,
    const char *name,
    const Image *src,
    Image *dst,
    const Kernel *kernel,
    int iterations);

// 正确性验证
double calculate_rmse(const Image *img1, const Image *img2);
int verify_correctness(const Image *reference, const Image *test, double tolerance);

// 内存对齐辅助
void *aligned_malloc(size_t size, size_t alignment);
void aligned_free(void *ptr);

// 系统信息
void print_cpu_info(void);
void print_simd_support(void);

#endif // UTILS_H