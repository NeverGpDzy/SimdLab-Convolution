#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include "convolution.h"
#include "image_io.h"
#include "utils.h"

void test_small_image()
{
    printf("Testing small image (10x10)...\n");

    Image *src = create_image(10, 10, 1);
    fill_image_constant(src, 1.0f);

    Kernel *kernel = create_kernel(3);
    set_kernel_from_array(kernel, KERNEL_BOX_BLUR_3x3);

    Image *dst1 = create_image(10, 10, 1);
    Image *dst2 = create_image(10, 10, 1);

    convolution_baseline(src, dst1, kernel);
    convolution_avx512(src, dst2, kernel);

    double rmse = calculate_rmse(dst1, dst2);
    assert(rmse < 1e-6);

    printf("  ✓ Small image test passed (RMSE: %.6e)\n", rmse);

    free_image(src);
    free_image(dst1);
    free_image(dst2);
    free_kernel(kernel);
}

void test_edge_cases()
{
    printf("Testing edge cases...\n");

    // Test minimum size
    Image *src = create_image(3, 3, 1);
    fill_image_random(src);

    Kernel *kernel = create_kernel(3);
    set_kernel_from_array(kernel, KERNEL_GAUSSIAN_3x3);

    Image *dst = create_image(3, 3, 1);
    convolution_baseline(src, dst, kernel);

    // Check center pixel is computed
    assert(dst->data[4] != 0.0f);

    printf("  ✓ Edge case test passed\n");

    free_image(src);
    free_image(dst);
    free_kernel(kernel);
}

void test_all_implementations()
{
    printf("Testing all implementations...\n");

    size_t sizes[] = {64, 128, 256, 513, 1024};
    size_t kernel_sizes[] = {3, 5, 7};

    for (int s = 0; s < 5; s++)
    {
        for (int k = 0; k < 3; k++)
        {
            size_t size = sizes[s];
            size_t ksize = kernel_sizes[k];

            printf("  Testing %zux%zu image with %zux%zu kernel...\n",
                   size, size, ksize, ksize);

            Image *src = create_image(size, size, 1);
            fill_image_random(src);

            Kernel *kernel = create_gaussian_kernel(ksize, ksize / 3.0f);

            Image *dst_base = create_image(size, size, 1);
            Image *dst_sse = create_image(size, size, 1);
            Image *dst_avx2 = create_image(size, size, 1);
            Image *dst_avx512 = create_image(size, size, 1);

            convolution_baseline(src, dst_base, kernel);
            convolution_sse(src, dst_sse, kernel);
            convolution_avx2(src, dst_avx2, kernel);
            convolution_avx512(src, dst_avx512, kernel);

            assert(verify_correctness(dst_base, dst_sse, 1e-5));
            assert(verify_correctness(dst_base, dst_avx2, 1e-5));
            assert(verify_correctness(dst_base, dst_avx512, 1e-5));

            printf("    ✓ All implementations match\n");

            free_image(src);
            free_image(dst_base);
            free_image(dst_sse);
            free_image(dst_avx2);
            free_image(dst_avx512);
            free_kernel(kernel);
        }
    }
}

int main()
{
    printf("=== Correctness Tests ===\n\n");

    test_small_image();
    test_edge_cases();
    test_all_implementations();

    printf("\n✓ All correctness tests passed!\n");
    return 0;
}