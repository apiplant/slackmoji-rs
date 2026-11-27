#include <cuda_runtime.h>
#include <cstdint>

__global__ void slackmoji_clip_pool_gather_kernel(
    const float* __restrict__ input,
    const int64_t* __restrict__ indices,
    float* __restrict__ output,
    int sequence,
    int columns) {
  const int element = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (element >= columns) return;

  int64_t row = indices[0];
  if (row < 0) row += sequence;
  if (row >= 0 && row < sequence) {
    output[element] = input[row * columns + element];
  } else {
    output[element] = 0.0f;
  }
}

extern "C" int slackmoji_clip_pool_gather_cuda(
    const float* input,
    const int64_t* indices,
    float* output,
    int sequence,
    int columns,
    void* stream) {
  constexpr int threads = 256;
  const int blocks = (columns + threads - 1) / threads;
  slackmoji_clip_pool_gather_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      input, indices, output, sequence, columns);
  return static_cast<int>(cudaGetLastError());
}
