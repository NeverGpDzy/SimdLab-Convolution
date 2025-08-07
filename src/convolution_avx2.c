#include "convolution.h"
#include <immintrin.h>
#include <string.h>

void convolution_avx2(const Image *src, Image *dst, const Kernel *kernel)
{
    const size_t width = src->width;
    const size_t height = src->height;
    const size_t channels = src->channels;
    const size_t k_size = kernel->size;
    const size_t k_half = k_size / 2;

    // 清空目标图像
    memset(dst->data, 0, width * height * channels * sizeof(float));

    if (channels == 1 && k_size == 3)
    {
        // 3x3核的AVX2优化
        __m256 k[9];
        for (int i = 0; i < 9; i++)
        {
            k[i] = _mm256_set1_ps(kernel->data[i]);
        }

        for (size_t y = 1; y < height - 1; y++)
        {
            size_t x;

            // AVX2处理8个像素
            for (x = 1; x <= width - 1 - 8; x += 8)
            {
                __m256 sum = _mm256_setzero_ps();

                // 展开的3x3卷积
                for (int ky = -1; ky <= 1; ky++)
                {
                    size_t row = (y + ky) * width;

                    __m256 p0 = _mm256_loadu_ps(&src->data[row + x - 1]);
                    __m256 p1 = _mm256_loadu_ps(&src->data[row + x]);
                    __m256 p2 = _mm256_loadu_ps(&src->data[row + x + 1]);

                    int ki = (ky + 1) * 3;
                    sum = _mm256_fmadd_ps(p0, k[ki + 0], sum);
                    sum = _mm256_fmadd_ps(p1, k[ki + 1], sum);
                    sum = _mm256_fmadd_ps(p2, k[ki + 2], sum);
                }

                _mm256_storeu_ps(&dst->data[y * width + x], sum);
            }

            // SSE处理剩余4个
            if (x <= width - 1 - 4)
            {
                __m128 sum = _mm_setzero_ps();

                for (int ky = -1; ky <= 1; ky++)
                {
                    size_t row = (y + ky) * width;

                    __m128 p0 = _mm_loadu_ps(&src->data[row + x - 1]);
                    __m128 p1 = _mm_loadu_ps(&src->data[row + x]);
                    __m128 p2 = _mm_loadu_ps(&src->data[row + x + 1]);

                    __m128 k0 = _mm_set1_ps(kernel->data[(ky + 1) * 3 + 0]);
                    __m128 k1 = _mm_set1_ps(kernel->data[(ky + 1) * 3 + 1]);
                    __m128 k2 = _mm_set1_ps(kernel->data[(ky + 1) * 3 + 2]);

                    sum = _mm_add_ps(sum, _mm_mul_ps(p0, k0));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p1, k1));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p2, k2));
                }

                _mm_storeu_ps(&dst->data[y * width + x], sum);
                x += 4;
            }

            // 标量处理最后的像素
            for (; x < width - 1; x++)
            {
                float sum = 0.0f;
                for (int ky = -1; ky <= 1; ky++)
                {
                    for (int kx = -1; kx <= 1; kx++)
                    {
                        sum += src->data[(y + ky) * width + (x + kx)] *
                               kernel->data[(ky + 1) * 3 + (kx + 1)];
                    }
                }
                dst->data[y * width + x] = sum;
            }
        }
    }
    else if (channels == 1)
    {
        // 通用核大小的AVX2实现
        for (size_t y = k_half; y < height - k_half; y++)
        {
            size_t x;

            for (x = k_half; x <= width - k_half - 8; x += 8)
            {
                __m256 sum = _mm256_setzero_ps();

                for (size_t ky = 0; ky < k_size; ky++)
                {
                    for (size_t kx = 0; kx < k_size; kx++)
                    {
                        size_t img_y = y + ky - k_half;
                        size_t img_x = x + kx - k_half;

                        __m256 pixels = _mm256_loadu_ps(&src->data[img_y * width + img_x]);
                        __m256 k_val = _mm256_set1_ps(kernel->data[ky * k_size + kx]);
                        sum = _mm256_fmadd_ps(pixels, k_val, sum);
                    }
                }

                _mm256_storeu_ps(&dst->data[y * width + x], sum);
            }

            // 标量处理剩余
            for (; x < width - k_half; x++)
            {
                float sum = 0.0f;
                for (size_t ky = 0; ky < k_size; ky++)
                {
                    for (size_t kx = 0; kx < k_size; kx++)
                    {
                        sum += src->data[(y + ky - k_half) * width + (x + kx - k_half)] *
                               kernel->data[ky * k_size + kx];
                    }
                }
                dst->data[y * width + x] = sum;
            }
        }
    }
    else
    {
        // 多通道回退到baseline
        convolution_baseline(src, dst, kernel);
    }
}