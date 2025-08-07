CC = gcc
CFLAGS = -O3 -march=native -ffast-math -fopenmp
CFLAGS += -Wall -Wextra -Wpedantic
CFLAGS += -I./include
LDFLAGS = -lm

# 源文件
MAIN_SRCS = src/main.c \
            src/convolution_baseline.c \
            src/convolution_sse.c \
            src/convolution_avx2.c \
            src/convolution_avx512.c \
            src/image_io.c \
            src/utils.c

TEST_CORRECT_SRCS = tests/test_correctness.c \
                    src/convolution_baseline.c \
                    src/convolution_sse.c \
                    src/convolution_avx2.c \
                    src/convolution_avx512.c \
                    src/image_io.c \
                    src/utils.c

TEST_PERF_SRCS = tests/test_performance.c \
                 src/convolution_baseline.c \
                 src/convolution_sse.c \
                 src/convolution_avx2.c \
                 src/convolution_avx512.c \
                 src/image_io.c \
                 src/utils.c

# 对象文件
MAIN_OBJS = $(MAIN_SRCS:.c=.o)
TEST_CORRECT_OBJS = $(TEST_CORRECT_SRCS:.c=.o)
TEST_PERF_OBJS = $(TEST_PERF_SRCS:.c=.o)

# 目标
TARGETS = convolution_bench test_correctness test_performance

# Perf事件
PERF_EVENTS = cycles,instructions,cache-references,cache-misses,\
              L1-dcache-loads,L1-dcache-load-misses,\
              branches,branch-misses

all: $(TARGETS)

convolution_bench: $(MAIN_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_correctness: $(TEST_CORRECT_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_performance: $(TEST_PERF_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# 运行基准测试
run: convolution_bench
	./convolution_bench 1920 1080 3 100

# 运行所有测试
test: test_correctness test_performance
	./test_correctness
	./test_performance

# 性能分析
perf: convolution_bench
	perf stat -e $(PERF_EVENTS) ./convolution_bench 1920 1080 3 10

# 生成火焰图（需要FlameGraph工具）
flamegraph: convolution_bench
	perf record -F 99 -g ./convolution_bench 1920 1080 3 100
	perf script | ~/FlameGraph/stackcollapse-perf.pl | ~/FlameGraph/flamegraph.pl > flame.svg

# 清理
clean:
	rm -f $(MAIN_OBJS) $(TEST_CORRECT_OBJS) $(TEST_PERF_OBJS)
	rm -f $(TARGETS)
	rm -f perf.data perf.data.old flame.svg
	rm -rf results/*

# 创建必要的目录
dirs:
	mkdir -p results images

.PHONY: all clean run test perf flamegraph dirs