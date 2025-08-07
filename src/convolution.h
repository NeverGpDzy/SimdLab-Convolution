#ifndef CONVOLUTION_H
#define CONVOLUTION_H

#include <stdint.h>
#include <stddef.h>

// 图像结构
typedef struct
{
    float *data;     // 像素数据
    size_t width;    // 宽度
    size_t height;   // 高度
    size_t channels; // 通道数（RGB=3, 灰度=1）
} Image;

// 卷积核结构
typedef struct
{
    float *data; // 核数据
    size_t size; // 核大小（假设是正方形）
} Kernel;

// 预定义的卷积核
extern const float KERNEL_GAUSSIAN_3x3[9];
extern const float KERNEL_SOBEL_X_3x3[9];
extern const float KERNEL_SOBEL_Y_3x3[9];
extern const float KERNEL_SHARPEN_3x3[9];
extern const float KERNEL_EDGE_DETECT_3x3[9];
extern const float KERNEL_BOX_BLUR_5x5[25];
extern const float KERNEL_GAUSSIAN_5x5[25];

// 函数接口（所有版本实现相同接口）
typedef void (*ConvolutionFunc)(const Image *src, Image *dst, const Kernel *kernel);

// 不同实现版本
void convolution_baseline(const Image *src, Image *dst, const Kernel *kernel);
void convolution_sse(const Image *src, Image *dst, const Kernel *kernel);
void convolution_avx2(const Image *src, Image *dst, const Kernel *kernel);
void convolution_avx512(const Image *src, Image *dst, const Kernel *kernel);

// 辅助函数
Image *create_image(size_t width, size_t height, size_t channels);
void free_image(Image *img);
Kernel *create_kernel(size_t size);
void free_kernel(Kernel *kernel);
void normalize_kernel(Kernel *kernel);

// 性能测量
typedef struct
{
    double elapsed_time;
    double gflops;
    double gb_per_sec;
    const char *implementation;
} PerformanceResult;

#endif // CONVOLUTION_H