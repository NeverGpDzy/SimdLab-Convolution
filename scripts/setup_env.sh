#!/bin/bash

# 环境设置和依赖检查

echo "Setting up environment for convolution benchmark..."

# 检查编译器
if ! command -v gcc &> /dev/null; then
    echo "Error: gcc not found!"
    exit 1
fi

# 检查CPU特性
echo "CPU Features:"
grep -E "sse|avx|avx2|avx512" /proc/cpuinfo | head -1

# 设置CPU频率（需要root权限）
if [ "$EUID" -eq 0 ]; then
    echo "Setting CPU governor to performance..."
    cpupower frequency-set -g performance
else
    echo "Note: Run as root to set CPU governor to performance mode"
fi

# 禁用Turbo Boost（可选，为了稳定测试）
# echo 1 > /sys/devices/system/cpu/intel_pstate/no_turbo

# 设置线程亲和性
export OMP_NUM_THREADS=1
export KMP_AFFINITY=granularity=fine,compact,1,0

# 创建必要的目录
mkdir -p results images

# 下载测试图像（可选）
# wget -O images/test.jpg https://example.com/test_image.jpg

echo "Environment setup complete!"