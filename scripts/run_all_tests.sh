#!/bin/bash

# 设置环境
export OMP_NUM_THREADS=1  # 单线程测试
export KMP_AFFINITY=granularity=fine,compact

# 创建结果目录
RESULT_DIR="results/$(date +%Y%m%d_%H%M%S)"
mkdir -p $RESULT_DIR

echo "Running comprehensive benchmark suite..."
echo "Results will be saved to: $RESULT_DIR"

# 编译
make clean
make -j

# 功能：运行测试并保存结果
run_test() {
    local width=$1
    local height=$2
    local kernel=$3
    local iterations=$4
    local output_file=$5
    
    echo "Testing: ${width}x${height}, kernel=${kernel}x${kernel}"
    
    # 运行基准测试
    ./convolution_bench $width $height $kernel $iterations > $output_file 2>&1
    
    # 运行perf分析
    perf stat -e cycles,instructions,cache-misses,L1-dcache-load-misses \
        ./convolution_bench $width $height $kernel 10 2>> $output_file
}

# 测试不同配置
SIZES="512 1024 1920 2560 3840"
KERNELS="3 5 7"

for size in $SIZES; do
    for kernel in $KERNELS; do
        output_file="$RESULT_DIR/test_${size}x${size}_k${kernel}.txt"
        run_test $size $size $kernel 50 $output_file
    done
done

# 生成汇总报告
echo "Generating summary report..."
python3 scripts/plot_results.py $RESULT_DIR

echo "Benchmark complete! Check $RESULT_DIR for results."