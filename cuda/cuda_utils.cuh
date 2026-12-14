// cuda_utils.cuh: three small helpers every CUDA program needs.
//   1. CUDA_CHECK      stop with a clear message when a GPU call fails
//   2. DeviceBuffer    GPU memory that frees itself (like a std::vector, but living on the GPU)
//   3. GpuTimer        measure how long GPU work really took
//
// TWO KINDS OF MEMORY
//   The CPU and the GPU each have their own memory ("host" memory and "device" memory).
//   A pointer into GPU memory can NOT be read by CPU code, and the other way round. Data moves
//   between them only with an explicit copy (cudaMemcpy), and every copy costs time. That's why
//   the engine copies the weights to the GPU once and then keeps everything there.
#pragma once
#include <cuda_runtime.h>   // NVIDIA's CUDA functions: cudaMalloc, cudaMemcpy, cudaFree, ...
#include <cstdio>
#include <cstdlib>
#include <vector>

// Every CUDA function returns an error code. If you ignore it, a failure goes unnoticed: the GPU
// just leaves garbage behind, and you get a confusing crash much later.
// Wrapping each call in CUDA_CHECK(...) stops right away and prints the file and line.
// (A #define "macro" is pasted in by the compiler wherever you write CUDA_CHECK(...). The
//  do { ... } while (0) wrapper just lets it be used like a normal statement ending in ';'.
//  __FILE__ and __LINE__ are filled in by the compiler with the current file name and line number.)
#define CUDA_CHECK(call)                                                                       \
    do {                                                                                       \
        cudaError_t error_code = (call);                                                       \
        if (error_code != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(error_code), \
                         __FILE__, __LINE__, cudaGetErrorString(error_code));                  \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

// Starting a kernel (kernel<<<...>>>(...)) returns nothing, so we ask "did that work?" right after.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// DeviceBuffer<T>: owns `count` values of type T in GPU memory.
// T is a template parameter, exactly like the T in std::vector<T>: DeviceBuffer<float> holds floats,
// DeviceBuffer<int> holds ints.
// cudaMalloc when memory is allocated, cudaFree in the destructor, so it can't leak (RAII).
// Copying is forbidden: two owners would both call cudaFree on the same memory.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;                               // empty: no GPU memory yet; call allocate() later
    explicit DeviceBuffer(size_t count) { allocate(count); }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Reserve room for `count` values on the GPU (frees any memory this buffer had before).
    void allocate(size_t count) {
        release();
        CUDA_CHECK(cudaMalloc(&gpu_pointer_, count * sizeof(T)));
        count_ = count;
    }

    T* get() const { return gpu_pointer_; }   // the GPU address, to hand to kernels
    size_t size() const { return count_; }

    // upload = copy from normal (CPU) memory to the GPU; download = copy from the GPU back to the CPU.
    void upload(const T* cpu_values, size_t count) {
        CUDA_CHECK(cudaMemcpy(gpu_pointer_, cpu_values, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* cpu_values, size_t count) const {
        CUDA_CHECK(cudaMemcpy(cpu_values, gpu_pointer_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    // Conveniences for the tests: copy a whole std::vector up (allocating room for it), or the whole buffer down.
    void upload_vector(const std::vector<T>& cpu_values) {
        allocate(cpu_values.size());
        upload(cpu_values.data(), cpu_values.size());
    }
    std::vector<T> download_vector() const {
        std::vector<T> cpu_values(count_);
        download(cpu_values.data(), count_);
        return cpu_values;
    }

private:
    void release() {
        if (gpu_pointer_ != nullptr) cudaFree(gpu_pointer_);
        gpu_pointer_ = nullptr;
        count_ = 0;
    }

    T* gpu_pointer_ = nullptr;
    size_t count_ = 0;
};

// GpuTimer: when the CPU starts a kernel, it doesn't wait for it to finish; it carries on at once.
// So a normal CPU clock would only measure "how long it took to ASK". CUDA events are timestamps
// recorded by the GPU itself, in order with the kernels, so the difference is the real GPU time.
//   GpuTimer timer;  timer.start();  ...launch kernels...  float ms = timer.stop_ms();
class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_event_));
        CUDA_CHECK(cudaEventCreate(&stop_event_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_event_);
        cudaEventDestroy(stop_event_);
    }
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start() { CUDA_CHECK(cudaEventRecord(start_event_)); }

    float stop_ms() {
        CUDA_CHECK(cudaEventRecord(stop_event_));
        CUDA_CHECK(cudaEventSynchronize(stop_event_));   // wait until the GPU reaches the stop timestamp
        float milliseconds = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_event_, stop_event_));
        return milliseconds;
    }

private:
    cudaEvent_t start_event_, stop_event_;
};
