#include "image_io.h"
#include "utils.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 创建图像
Image *create_image(size_t width, size_t height, size_t channels)
{
    Image *img = (Image *)malloc(sizeof(Image));
    if (!img)
        return NULL;

    img->width = width;
    img->height = height;
    img->channels = channels;
    img->stride = width * channels * sizeof(float);

    // 64字节对齐分配
    img->data = (float *)aligned_malloc(width * height * channels * sizeof(float), 64);
    if (!img->data)
    {
        free(img);
        return NULL;
    }

    memset(img->data, 0, width * height * channels * sizeof(float));
    return img;
}

// 释放图像
void free_image(Image *img)
{
    if (img)
    {
        if (img->data)
        {
            aligned_free(img->data);
        }
        free(img);
    }
}

// 复制图像
Image *copy_image(const Image *src)
{
    if (!src)
        return NULL;

    Image *dst = create_image(src->width, src->height, src->channels);
    if (!dst)
        return NULL;

    memcpy(dst->data, src->data,
           src->width * src->height * src->channels * sizeof(float));
    return dst;
}

// 创建卷积核
Kernel *create_kernel(size_t size)
{
    Kernel *kernel = (Kernel *)malloc(sizeof(Kernel));
    if (!kernel)
        return NULL;

    kernel->size = size;
    kernel->data = (float *)aligned_malloc(size * size * sizeof(float), 64);
    if (!kernel->data)
    {
        free(kernel);
        return NULL;
    }

    memset(kernel->data, 0, size * size * sizeof(float));
    return kernel;
}

// 释放卷积核
void free_kernel(Kernel *kernel)
{
    if (kernel)
    {
        if (kernel->data)
        {
            aligned_free(kernel->data);
        }
        free(kernel);
    }
}

// 创建高斯核
Kernel *create_gaussian_kernel(size_t size, float sigma)
{
    Kernel *kernel = create_kernel(size);
    if (!kernel)
        return NULL;

    int half = size / 2;
    float sum = 0.0f;

    for (int y = -half; y <= half; y++)
    {
        for (int x = -half; x <= half; x++)
        {
            float val = expf(-(x * x + y * y) / (2.0f * sigma * sigma));
            kernel->data[(y + half) * size + (x + half)] = val;
            sum += val;
        }
    }

    // 归一化
    for (size_t i = 0; i < size * size; i++)
    {
        kernel->data[i] /= sum;
    }

    return kernel;
}

// 填充随机数据
void fill_image_random(Image *img)
{
    size_t total = img->width * img->height * img->channels;
    for (size_t i = 0; i < total; i++)
    {
        img->data[i] = (float)rand() / RAND_MAX;
    }
}

// 填充常数
void fill_image_constant(Image *img, float value)
{
    size_t total = img->width * img->height * img->channels;
    for (size_t i = 0; i < total; i++)
    {
        img->data[i] = value;
    }
}

// 填充渐变
void fill_image_gradient(Image *img)
{
    for (size_t y = 0; y < img->height; y++)
    {
        for (size_t x = 0; x < img->width; x++)
        {
            for (size_t c = 0; c < img->channels; c++)
            {
                size_t idx = (y * img->width + x) * img->channels + c;
                img->data[idx] = (float)(x + y) / (img->width + img->height);
            }
        }
    }
}

// 归一化核
void normalize_kernel(Kernel *kernel)
{
    float sum = 0.0f;
    size_t total = kernel->size * kernel->size;

    for (size_t i = 0; i < total; i++)
    {
        sum += kernel->data[i];
    }

    if (sum != 0.0f)
    {
        for (size_t i = 0; i < total; i++)
        {
            kernel->data[i] /= sum;
        }
    }
}

// 从数组设置核
void set_kernel_from_array(Kernel *kernel, const float *data)
{
    size_t total = kernel->size * kernel->size;
    memcpy(kernel->data, data, total * sizeof(float));
}

// 保存图像（简单二进制格式）
int save_image_binary(const Image *img, const char *filename)
{
    FILE *f = fopen(filename, "wb");
    if (!f)
        return -1;

    // 写入头部
    fwrite(&img->width, sizeof(size_t), 1, f);
    fwrite(&img->height, sizeof(size_t), 1, f);
    fwrite(&img->channels, sizeof(size_t), 1, f);

    // 写入数据
    size_t total = img->width * img->height * img->channels;
    fwrite(img->data, sizeof(float), total, f);

    fclose(f);
    return 0;
}

// 加载图像
Image *load_image_binary(const char *filename)
{
    FILE *f = fopen(filename, "rb");
    if (!f)
        return NULL;

    size_t width, height, channels;
    fread(&width, sizeof(size_t), 1, f);
    fread(&height, sizeof(size_t), 1, f);
    fread(&channels, sizeof(size_t), 1, f);

    Image *img = create_image(width, height, channels);
    if (!img)
    {
        fclose(f);
        return NULL;
    }

    size_t total = width * height * channels;
    fread(img->data, sizeof(float), total, f);

    fclose(f);
    return img;
}

// 打印图像信息
void print_image_info(const Image *img)
{
    printf("Image: %zu x %zu x %zu\n", img->width, img->height, img->channels);
    printf("Data range: [%.3f, %.3f]\n",
           img->data[0], img->data[img->width * img->height * img->channels - 1]);
}

// 打印核
void print_kernel(const Kernel *kernel)
{
    printf("Kernel %zu x %zu:\n", kernel->size, kernel->size);
    for (size_t y = 0; y < kernel->size; y++)
    {
        for (size_t x = 0; x < kernel->size; x++)
        {
            printf("%7.4f ", kernel->data[y * kernel->size + x]);
        }
        printf("\n");
    }
}