#include <cuda_runtime.h>

__global__ void slackmoji_silu_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int elements) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < elements) {
    const float value = input[index];
    output[index] = value / (1.0f + expf(-value));
  }
}

extern "C" int slackmoji_silu_cuda(
    const float* input,
    float* output,
    int elements,
    void* stream) {
  constexpr int threads = 256;
  const int blocks = (elements + threads - 1) / threads;
  slackmoji_silu_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      input, output, elements);
  return static_cast<int>(cudaGetLastError());
}
