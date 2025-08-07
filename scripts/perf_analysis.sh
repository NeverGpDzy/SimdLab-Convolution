#!/bin/bash

# 详细的性能分析脚本

echo "Detailed Performance Analysis"
echo "============================="

# 编译优化版本
make clean
make CFLAGS="-O3 -march=native -g"

# 1. 基础性能统计
echo -e "\n1. Basic Performance Counters:"
perf stat -d ./convolution_bench 1920 1080 3 100

# 2. 缓存性能分析
echo -e "\n2. Cache Performance:"
perf stat -e L1-dcache-loads,L1-dcache-load-misses,\
L1-icache-loads,L1-icache-load-misses,\
LLC-loads,LLC-load-misses,\
dTLB-loads,dTLB-load-misses \
./convolution_bench 1920 1080 3 100

# 3. 向量化指令统计
echo -e "\n3. Vectorization Instructions:"
perf stat -e fp_arith_inst_retired.scalar_single,\
fp_arith_inst_retired.128b_packed_single,\
fp_arith_inst_retired.256b_packed_single,\
fp_arith_inst_retired.512b_packed_single \
./convolution_bench 1920 1080 3 100

# 4. 分支预测
echo -e "\n4. Branch Prediction:"
perf stat -e branches,branch-misses,\
branch-loads,branch-load-misses \
./convolution_bench 1920 1080 3 100

# 5. 生成热点分析
echo -e "\n5. Hotspot Analysis:"
perf record -g ./convolution_bench 1920 1080 3 100
perf report --stdio --no-children | head -50

# 6. 生成带注释的汇编
echo -e "\n6. Annotated Assembly (top functions):"
perf annotate --stdio | head -200

echo -e "\nAnalysis complete!"