#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include "convolution.h"
#include <stdio.h>

// 图像创建和销毁
Image *create_image(size_t width, size_t height, size_t channels);
void free_image(Image *img);
Image *copy_image(const Image *src);

// 核创建和销毁
Kernel *create_kernel(size_t size);
void free_kernel(Kernel *kernel);
Kernel *create_gaussian_kernel(size_t size, float sigma);

// 图像初始化
void fill_image_random(Image *img);
void fill_image_constant(Image *img, float value);
void fill_image_gradient(Image *img);

// 核初始化
void normalize_kernel(Kernel *kernel);
void set_kernel_from_array(Kernel *kernel, const float *data);

// 图像IO（简单的二进制格式）
int save_image_binary(const Image *img, const char *filename);
Image *load_image_binary(const char *filename);

// 调试输出
void print_image_info(const Image *img);
void print_kernel(const Kernel *kernel);

#endif // IMAGE_IO_H