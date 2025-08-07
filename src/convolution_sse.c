#include "convolution.h"
#include <immintrin.h>
#include <string.h>

void convolution_sse(const Image *src, Image *dst, const Kernel *kernel)
{
    const size_t width = src->width;
    const size_t height = src->height;
    const size_t channels = src->channels;
    const size_t k_size = kernel->size;
    //const size_t k_half = k_size / 2;

    // 清空目标图像
    memset(dst->data, 0, width * height * channels * sizeof(float));

    // 只处理灰度图像的优化版本
    if (channels == 1 && k_size == 3)
    {
        // 预加载卷积核值
        __m128 k[9];
        for (int i = 0; i < 9; i++)
        {
            k[i] = _mm_set1_ps(kernel->data[i]);
        }

        for (size_t y = 1; y < height - 1; y++)
        {
            size_t x;

            // SSE处理4个像素
            for (x = 1; x <= width - 1 - 4; x += 4)
            {
                __m128 sum = _mm_setzero_ps();

                // 展开的3x3卷积
                for (int ky = -1; ky <= 1; ky++)
                {
                    size_t row = (y + ky) * width;

                    // 加载并处理每行
                    __m128 p0 = _mm_loadu_ps(&src->data[row + x - 1]);
                    __m128 p1 = _mm_loadu_ps(&src->data[row + x]);
                    __m128 p2 = _mm_loadu_ps(&src->data[row + x + 1]);

                    int ki = (ky + 1) * 3;
                    sum = _mm_add_ps(sum, _mm_mul_ps(p0, k[ki + 0]));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p1, k[ki + 1]));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p2, k[ki + 2]));
                }

                _mm_storeu_ps(&dst->data[y * width + x], sum);
            }

            // 标量处理剩余像素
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
    else
    {
        // 通用情况，回退到baseline
        convolution_baseline(src, dst, kernel);
    }
}