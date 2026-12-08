#include "convert.cuh"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Standalone test linked with ggml/src/ggml-cuda/convert.cu.
void ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fprintf(stderr, "%s:%d: ", file, line);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
    std::abort();
}

void ggml_cuda_error(const char * stmt, const char *, const char * file, int line, const char * msg) {
    ggml_abort(file, line, "%s failed: %s", stmt, msg);
}

int ggml_cuda_get_device() {
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static const auto info = [] {
        ggml_cuda_device_info result = {};
        const int device = ggml_cuda_get_device();
        cudaDeviceProp props;
        CUDA_CHECK(cudaGetDeviceProperties(&props, device));
        result.devices[device].cc = 100*props.major + 10*props.minor;
        return result;
    }();
    return info;
}

struct test_pool : ggml_cuda_pool {
    void * storage = nullptr;
    const size_t capacity;

    explicit test_pool(size_t capacity) : capacity(capacity) {
        CUDA_CHECK(cudaMalloc(&storage, capacity));
    }
    ~test_pool() override {
        CUDA_CHECK(cudaFree(storage));
    }
    void * alloc(size_t size, size_t * actual_size) override {
        GGML_ASSERT(size <= capacity);
        *actual_size = size;
        return storage;
    }
    void free(void *, size_t) override {}
};

static void check_rows(to_fp16_rows_cuda_t convert_rows, int width, int count, const std::vector<int32_t> & rows,
        bool expect_full = false) {
    constexpr uint16_t sentinel = 0xA5A5;
    const size_t n = size_t(width)*count;
    const size_t output_bytes = n*sizeof(half);
    std::vector<block_q4_0> blocks(n/QK4_0);
    uint32_t state = 1;
    for (auto & block : blocks) {
        state = 1664525u*state + 1013904223u;
        block.d = __ushort_as_half((state >> 16) & 0xFBFFu);
        for (uint8_t & byte : block.qs) {
            state = 1664525u*state + 1013904223u;
            byte = state >> 24;
        }
    }
    blocks[0].d = __ushort_as_half(0x8000); // negative zero
    blocks.back().d = __ushort_as_half(0x0001); // subnormal

    block_q4_0 * input;
    half * output;
    int32_t * indices = nullptr;
    CUDA_CHECK(cudaMalloc(&input, (blocks.size() + 1)*sizeof(block_q4_0)));
    CUDA_CHECK(cudaMalloc(&output, output_bytes));
    // Offset by 18 bytes so the first quant block is only two-byte aligned.
    CUDA_CHECK(cudaMemcpy(input + 1, blocks.data(), blocks.size()*sizeof(block_q4_0), cudaMemcpyHostToDevice));
    if (!rows.empty()) {
        CUDA_CHECK(cudaMalloc(&indices, rows.size()*sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(indices, rows.data(), rows.size()*sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    test_pool pool(((count + 31)/32)*sizeof(unsigned int));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    ggml_get_to_fp16_cuda(GGML_TYPE_Q4_0)(input + 1, output, n, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> dense(n), actual(n);
    CUDA_CHECK(cudaMemcpy(dense.data(), output, output_bytes, cudaMemcpyDeviceToHost));

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    convert_rows(input + 1, output, width, count, indices, rows.size(), pool, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    std::vector<bool> selected(count, expect_full);
    selected[0] = true;
    for (int32_t row : rows) {
        if (row >= 0 && row < count) {
            selected[row] = true;
        }
    }
    for (int replay = 0; replay < 2; ++replay) {
        CUDA_CHECK(cudaMemsetAsync(output, sentinel & 0xFF, output_bytes, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(actual.data(), output, output_bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) {
            const uint16_t expected = selected[i/width] ? dense[i] : sentinel;
            if (actual[i] != expected) {
                ggml_abort(__FILE__, __LINE__, "width %d, row %zu, element %zu, replay %d: %04x != %04x",
                        width, i/width, i%width, replay, unsigned(actual[i]), unsigned(expected));
            }
        }
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(indices));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(input));
}

int main(int argc, char ** argv) {
    const bool expect_enabled = argc == 2 && std::strcmp(argv[1], "--enabled") == 0;
    if (argc != 1 && !expect_enabled) {
        std::fprintf(stderr, "Usage: %s [--enabled]\n", argv[0]);
        return 2;
    }
    const auto convert_rows = ggml_get_to_fp16_rows_cuda(GGML_TYPE_Q4_0);
    GGML_ASSERT((convert_rows != nullptr) == expect_enabled);
    GGML_ASSERT(ggml_get_to_fp16_rows_cuda(GGML_TYPE_Q8_0) != nullptr);
    if (convert_rows) {
        check_rows(convert_rows, 512, 257, {});
        check_rows(convert_rows, 32, 262144, {262143, 31, -1, 64, 31, 0, 262144, -4, 262143});
        check_rows(convert_rows, 544, 259, {258, 29, -1, 0, 130, 258, 0, 29});
        check_rows(convert_rows, 32, 16, {1}, true);
    }
    std::puts(expect_enabled ? "Q4_0 selected rows match dense FP16 conversion" : "Q4_0 selected conversion is disabled");
}
