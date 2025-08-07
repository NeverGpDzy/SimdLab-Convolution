#include "convolution.h"
#include <string.h>

// 预定义卷积核
const float KERNEL_GAUSSIAN_3x3[9] = {
    1.0f / 16, 2.0f / 16, 1.0f / 16,
    2.0f / 16, 4.0f / 16, 2.0f / 16,
    1.0f / 16, 2.0f / 16, 1.0f / 16};

const float KERNEL_SOBEL_X_3x3[9] = {
    -1, 0, 1,
    -2, 0, 2,
    -1, 0, 1};

const float KERNEL_SOBEL_Y_3x3[9] = {
    -1, -2, -1,
    0, 0, 0,
    1, 2, 1};

const float KERNEL_SHARPEN_3x3[9] = {
    0, -1, 0,
    -1, 5, -1,
    0, -1, 0};

const float KERNEL_EDGE_DETECT_3x3[9] = {
    -1, -1, -1,
    -1, 8, -1,
    -1, -1, -1};

const float KERNEL_BOX_BLUR_3x3[9] = {
    1.0f / 9, 1.0f / 9, 1.0f / 9,
    1.0f / 9, 1.0f / 9, 1.0f / 9,
    1.0f / 9, 1.0f / 9, 1.0f / 9};

const float KERNEL_BOX_BLUR_5x5[25] = {
    0.04f, 0.04f, 0.04f, 0.04f, 0.04f,
    0.04f, 0.04f, 0.04f, 0.04f, 0.04f,
    0.04f, 0.04f, 0.04f, 0.04f, 0.04f,
    0.04f, 0.04f, 0.04f, 0.04f, 0.04f,
    0.04f, 0.04f, 0.04f, 0.04f, 0.04f};

const float KERNEL_GAUSSIAN_5x5[25] = {
    1.0f / 273, 4.0f / 273, 7.0f / 273, 4.0f / 273, 1.0f / 273,
    4.0f / 273, 16.0f / 273, 26.0f / 273, 16.0f / 273, 4.0f / 273,
    7.0f / 273, 26.0f / 273, 41.0f / 273, 26.0f / 273, 7.0f / 273,
    4.0f / 273, 16.0f / 273, 26.0f / 273, 16.0f / 273, 4.0f / 273,
    1.0f / 273, 4.0f / 273, 7.0f / 273, 4.0f / 273, 1.0f / 273};

// Baseline标量实现
void convolution_baseline(const Image *src, Image *dst, const Kernel *kernel)
{
    const size_t width = src->width;
    const size_t height = src->height;
    const size_t channels = src->channels;
    const size_t k_size = kernel->size;
    const size_t k_half = k_size / 2;

    // 清空目标图像
    memset(dst->data, 0, width * height * channels * sizeof(float));

    // 对每个通道分别处理
    for (size_t c = 0; c < channels; c++)
    {
        // 对每个有效像素（考虑边界）
        for (size_t y = k_half; y < height - k_half; y++)
        {
            for (size_t x = k_half; x < width - k_half; x++)
            {
                float sum = 0.0f;

                // 应用卷积核
                for (size_t ky = 0; ky < k_size; ky++)
                {
                    for (size_t kx = 0; kx < k_size; kx++)
                    {
                        size_t img_y = y + ky - k_half;
                        size_t img_x = x + kx - k_half;

                        size_t img_idx = (img_y * width + img_x) * channels + c;
                        size_t kernel_idx = ky * k_size + kx;

                        sum += src->data[img_idx] * kernel->data[kernel_idx];
                    }
                }

                size_t dst_idx = (y * width + x) * channels + c;
                dst->data[dst_idx] = sum;
            }
        }
    }
}