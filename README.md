# SIMD Convolution

**📚 Educational project** demonstrating high-performance image convolution using x86 SIMD instructions, achieving significant speedups over scalar implementations.

> **Note**: This project is in **early development stage** and primarily designed for **learning and educational purposes**. It serves as a practical example of SIMD optimization techniques and performance analysis.

## ✨ Features

- **Multiple SIMD Implementations**: SSE, AVX2, and AVX-512 optimizations
- **High Performance**: 12-16x speedup with AVX-512 on modern CPUs
- **Comprehensive Benchmarks**: Detailed performance analysis and visualization
- **Educational**: Well-documented code showing SIMD optimization techniques
- **Production Ready**: Memory-aligned, cache-friendly implementations

## 🚀 Performance Results

### Image Size Scaling (3x3 Kernel)

| Image Size | Baseline | SSE     | AVX2    | AVX-512 | Best Speedup        |
| ---------- | -------- | ------- | ------- | ------- | ------------------- |
| 256×256    | 2.10ms   | 0.13ms  | 0.09ms  | 0.10ms  | **23.3x** (AVX2)    |
| 512×512    | 5.35ms   | 0.36ms  | 0.22ms  | 0.24ms  | **24.3x** (AVX2)    |
| 1024×1024  | 16.52ms  | 2.00ms  | 1.43ms  | 0.93ms  | **17.8x** (AVX-512) |
| 1920×1920  | 32.22ms  | 3.06ms  | 2.16ms  | 2.38ms  | **14.9x** (AVX2)    |
| 3840×3840  | 131.33ms | 15.93ms | 12.60ms | 13.86ms | **10.4x** (AVX2)    |

### Kernel Size Impact (1920×1920 Image)

| Kernel Size | Baseline | SSE     | AVX2    | AVX-512 | Best Speedup       |
| ----------- | -------- | ------- | ------- | ------- | ------------------ |
| 3×3         | 9.09ms   | 0.72ms  | 0.67ms  | 0.86ms  | **13.6x** (AVX2)   |
| 5×5         | 15.66ms  | 15.79ms | 2.06ms  | 1.82ms  | **8.6x** (AVX-512) |
| 7×7         | 31.04ms  | 31.16ms | 4.58ms  | 3.22ms  | **9.6x** (AVX-512) |
| 11×11       | 54.24ms  | 54.38ms | 12.46ms | 7.45ms  | **7.3x** (AVX-512) |

*Results on Intel Xeon Gold 6348 @ 2.60GHz*

> **Observations**: 
> - AVX2 excels on small kernels (3×3) and smaller images
> - AVX-512 shows advantages with larger kernels (5×5+)  
> - SSE optimization currently limited to 3×3 kernels
> - Performance varies significantly with problem size

## 📦 Quick Start

### Prerequisites

- GCC 9+ or Clang 10+ with SIMD support
- Linux/macOS (Windows support via WSL)
- CPU with SSE4.1+ (AVX2/AVX-512 recommended)

### Build and Run

```bash
# Clone the repository
git clone https://github.com/NeverGpDzy/SimdLab-Convolution.git
cd SimdLab-Convolution

# Setup environment (optional, for optimal performance)
./scripts/setup_env.sh

# Build the project
make clean && make all

# Quick performance test
./convolution_bench 1920 1080 3 100

# Run comprehensive benchmark suite
./scripts/run_all_tests.sh
```

### Example Output

```
CPU: Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz
SIMD Support:
  SSE:     Yes
  SSE2:    Yes
  SSE3:    Yes
  SSSE3:   Yes
  SSE4.1:  Yes
  SSE4.2:  Yes
  AVX:     Yes
  AVX2:    Yes
  AVX512F: Yes

=== Performance Scaling Test ===
| Image Size | Baseline | SSE  | AVX2 | AVX-512 |
| ---------- | -------- | ---- | ---- | ------- |
| 256x256    | 2.10     | 0.13 | 0.09 | 0.10    |
| 512x512    | 5.35     | 0.36 | 0.22 | 0.24    |
| 1024x1024  | 16.52    | 2.00 | 1.43 | 0.93    |
| 1920x1920  | 32.22    | 3.06 | 2.16 | 2.38    |

=== Kernel Size Impact ===
| Kernel | Baseline | SSE   | AVX2 | AVX-512 |
| ------ | -------- | ----- | ---- | ------- |
| 3x3    | 9.09     | 0.72  | 0.67 | 0.86    |
| 5x5    | 15.66    | 15.79 | 2.06 | 1.82    |
| 7x7    | 31.04    | 31.16 | 4.58 | 3.22    |

✓ Performance analysis complete
```

## 🏗️ Project Structure

```
simd-convolution/
├── src/                    # Source code
│   ├── convolution_baseline.c    # Scalar implementation
│   ├── convolution_sse.c         # SSE optimization
│   ├── convolution_avx2.c        # AVX2 optimization
│   ├── convolution_avx512.c      # AVX-512 optimization
│   ├── image_io.c                # Image utilities
│   └── utils.c                   # Performance utilities
├── include/                # Header files
├── tests/                  # Unit and performance tests
├── scripts/                # Automation scripts
│   ├── run_all_tests.sh          # Complete benchmark suite
│   ├── plot_results.py           # Visualization
│   └── perf_analysis.sh          # Detailed profiling
├── results/                # Generated benchmark results
└── Makefile               # Build configuration
```

## 🎯 Supported Convolution Kernels

- **3x3 Gaussian Blur** - Image smoothing
- **3x3 Sobel** (X/Y) - Edge detection  
- **3x3 Sharpen** - Image enhancement
- **5x5 Gaussian** - Strong blur effect
- **Custom kernels** - User-defined filters

## 📊 Visualization

The project includes Python scripts to generate performance visualizations:

```bash
# Generate charts and HTML report
python3 scripts/plot_results.py results/latest/

# View results
open results/latest/report.html
```

## 🔧 Advanced Usage

### Custom Kernel Testing

```bash
# Test different image sizes
./convolution_bench 512 512 3 50    # Small image
./convolution_bench 4096 2160 5 10  # 4K image

# Performance analysis with Linux perf
sudo ./scripts/perf_analysis.sh
```

### Integration Example

```c
#include "convolution.h"

// Create image and kernel
Image* img = create_image(1920, 1080, 1);
Kernel* kernel = create_kernel(3);
set_kernel_from_array(kernel, KERNEL_GAUSSIAN_3x3);

// Apply convolution
Image* result = create_image(1920, 1080, 1);
convolution_avx512(img, result, kernel);

// Cleanup
free_image(img);
free_image(result);
free_kernel(kernel);
```

## 🛠️ Build Options

```bash
# Release build (default)
make all

# Debug build with symbols
make debug

# Performance analysis build
make profile

# Clean build
make clean
```

## 📈 Benchmarking

The project includes comprehensive benchmarking tools:

- **Correctness Tests**: Verify SIMD implementations match scalar results
- **Performance Tests**: Measure throughput across different configurations
- **Scalability Tests**: Analyze performance vs. image size
- **Cache Analysis**: Memory access pattern optimization

## 🎓 Educational Value

**This is primarily an educational project** designed to teach SIMD optimization concepts through practical examples.

### Learning Outcomes:

- **SIMD Programming**: Hands-on experience with SSE, AVX2, and AVX-512 instructions
- **Performance Optimization**: Understanding cache-friendly algorithms and memory alignment
- **Benchmarking**: Learning rigorous performance measurement techniques
- **Code Organization**: Clean, maintainable C code architecture
- **Real-world Results**: Analyzing actual performance characteristics and trade-offs

### Perfect For:
- 📚 **Computer Science Students** - Understanding low-level optimization
- 🔬 **HPC Researchers** - Learning vectorization techniques  
- 💻 **Software Engineers** - Exploring performance optimization
- 🎯 **Self-learners** - Hands-on SIMD instruction exploration

### Current Development Status:
- ✅ Core SIMD implementations (SSE, AVX2, AVX-512)
- ✅ Performance benchmarking framework
- ✅ Correctness validation
- 🚧 **In Progress**: Optimization for larger kernels
- 🚧 **In Progress**: Advanced memory access patterns
- 📋 **Planned**: ARM NEON support
- 📋 **Planned**: GPU implementations

## 🤝 Contributing

**This project welcomes contributions from learners and experts alike!** Since this is an educational project in early development, it's a perfect opportunity to:

### For Students & Learners:
- 🐛 **Report issues** you encounter while learning
- 📝 **Improve documentation** and add explanations
- 🧪 **Add test cases** for different scenarios
- 🔍 **Analyze performance** on different hardware

### For Experienced Developers:
- 🚀 **Optimize algorithms** for better performance
- 🏗️ **Add new architectures** (ARM NEON, GPU)
- 📊 **Enhance benchmarking** tools
- 🎯 **Implement new kernels** and filters

### Areas for Improvement:
- Performance optimization for larger kernels (5×5, 7×7+)
- Memory access pattern improvements
- ARM NEON implementations
- CUDA/OpenCL GPU versions
- Windows native support
- Advanced visualization tools
- More comprehensive test coverage

**Getting Started**: Check the [Issues](../../issues) page for beginner-friendly tasks labeled with `good-first-issue` and `educational`.

## 📚 Learning Resources

### SIMD Programming:
- [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)
- [Agner Fog's Optimization Manuals](https://www.agner.org/optimize/)
- [SIMD Programming Tutorial](https://chryswoods.com/vector_c++/)

### Performance Analysis:
- [Linux perf Tutorial](https://perf.wiki.kernel.org/index.php/Tutorial)
- [Intel VTune Profiler](https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html)

## ⚠️ Disclaimer

This is an **educational project in early development**. While functional, it may not be optimized for production use. The code is intended for:
- Learning SIMD programming concepts
- Understanding performance optimization techniques  
- Benchmarking different vectorization approaches
- Academic research and experimentation

For production image processing, consider established libraries like OpenCV, IPP, or similar.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Intel for comprehensive SIMD documentation and intrinsics
- The HPC community for vectorization best practices
- Open source performance analysis tools (perf, VTune)
- Contributors and learners who help improve this project

---

**⭐ Star this repo if it helped you learn SIMD programming!**  
**🔄 Fork it to experiment with your own optimizations!**