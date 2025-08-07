#!/usr/bin/env python3

import sys
import os
import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def parse_results(filename):
    """解析单个结果文件"""
    with open(filename, 'r') as f:
        content = f.read()

    # 提取性能数据
    results = {}
    pattern = r'(\w+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x'
    matches = re.findall(pattern, content)

    for match in matches:
        impl, time_ms, gflops, gb_s, speedup = match
        results[impl] = {
            'time': float(time_ms),
            'gflops': float(gflops),
            'bandwidth': float(gb_s),
            'speedup': float(speedup.replace('x', ''))
        }

    return results


def plot_performance(result_dir):
    """生成性能图表"""
    result_path = Path(result_dir)

    # 收集所有结果
    all_results = {}
    for file in result_path.glob('test_*.txt'):
        # 解析文件名
        match = re.match(r'test_(\d+)x\d+_k(\d+).txt', file.name)
        if match:
            size = int(match.group(1))
            kernel = int(match.group(2))

            results = parse_results(file)
            all_results[(size, kernel)] = results

    if not all_results:
        print("No results found!")
        return

    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Convolution Performance Analysis', fontsize=16)

    # 1. 不同实现的加速比
    ax1 = axes[0, 0]
    implementations = ['Baseline', 'SSE', 'AVX2', 'AVX-512']
    colors = ['blue', 'green', 'orange', 'red']

    sizes = sorted(set(s for s, _ in all_results.keys()))
    x = np.arange(len(sizes))
    width = 0.2

    for i, impl in enumerate(implementations):
        speedups = []
        for size in sizes:
            # 使用3x3核的结果
            if (size, 3) in all_results and impl in all_results[(size, 3)]:
                speedups.append(all_results[(size, 3)][impl]['speedup'])
            else:
                speedups.append(0)

        ax1.bar(x + i * width, speedups, width, label=impl, color=colors[i])

    ax1.set_xlabel('Image Size')
    ax1.set_ylabel('Speedup')
    ax1.set_title('Speedup vs Image Size (3x3 kernel)')
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels([f'{s}x{s}' for s in sizes])
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. GFLOPS性能
    ax2 = axes[0, 1]

    for i, impl in enumerate(implementations):
        gflops = []
        for size in sizes:
            if (size, 3) in all_results and impl in all_results[(size, 3)]:
                gflops.append(all_results[(size, 3)][impl]['gflops'])
            else:
                gflops.append(0)

        ax2.plot(sizes, gflops, marker='o', label=impl,
                 color=colors[i], linewidth=2)

    ax2.set_xlabel('Image Size')
    ax2.set_ylabel('GFLOPS')
    ax2.set_title('Computational Throughput')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. 核大小影响
    ax3 = axes[1, 0]
    kernel_sizes = sorted(set(k for _, k in all_results.keys()))
    test_size = 1920  # 使用1920x1920作为测试

    for impl in implementations:
        times = []
        for kernel in kernel_sizes:
            if (test_size, kernel) in all_results and impl in all_results[(test_size, kernel)]:
                times.append(all_results[(test_size, kernel)][impl]['time'])
            else:
                times.append(0)

        if any(times):
            ax3.plot(kernel_sizes, times, marker='s', label=impl, linewidth=2)

    ax3.set_xlabel('Kernel Size')
    ax3.set_ylabel('Time (ms)')
    ax3.set_title(f'Kernel Size Impact ({test_size}x{test_size} image)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. 带宽利用率
    ax4 = axes[1, 1]

    for i, impl in enumerate(implementations):
        bandwidth = []
        for size in sizes:
            if (size, 3) in all_results and impl in all_results[(size, 3)]:
                bandwidth.append(all_results[(size, 3)][impl]['bandwidth'])
            else:
                bandwidth.append(0)

        ax4.plot(sizes, bandwidth, marker='^',
                 label=impl, color=colors[i], linewidth=2)

    ax4.set_xlabel('Image Size')
    ax4.set_ylabel('Bandwidth (GB/s)')
    ax4.set_title('Memory Bandwidth Utilization')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 保存图表
    plt.tight_layout()
    output_file = result_path / 'performance_analysis.png'
    plt.savefig(output_file, dpi=150)
    print(f"Performance plot saved to: {output_file}")

    # 生成汇总报告
    report_file = result_path / 'summary_report.txt'
    with open(report_file, 'w') as f:
        f.write("Performance Summary Report\n")
        f.write("=" * 50 + "\n\n")

        for (size, kernel), results in sorted(all_results.items()):
            f.write(f"Image Size: {size}x{size}, Kernel: {kernel}x{kernel}\n")
            f.write("-" * 40 + "\n")

            for impl, data in results.items():
                f.write(f"  {impl:12s}: {data['time']:8.3f} ms, "
                        f"{data['gflops']:8.2f} GFLOPS, "
                        f"{data['speedup']:6.2f}x speedup\n")
            f.write("\n")

        # 计算平均加速比
        f.write("Average Speedups (vs Baseline):\n")
        for impl in ['SSE', 'AVX2', 'AVX-512']:
            speedups = []
            for results in all_results.values():
                if impl in results:
                    speedups.append(results[impl]['speedup'])
            if speedups:
                avg_speedup = np.mean(speedups)
                f.write(f"  {impl}: {avg_speedup:.2f}x\n")

    print(f"Summary report saved to: {report_file}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python plot_results.py <result_directory>")
        sys.exit(1)

    plot_performance(sys.argv[1])
