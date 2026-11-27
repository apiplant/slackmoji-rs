#include <cuda_runtime.h>

__global__ void slackmoji_rms_norm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ scale,
    float* __restrict__ output,
    int columns,
    float epsilon,
    float numerator,
    bool apply_scale) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  extern __shared__ float partial[];

  float sum = 0.0f;
  const int row_base = row * columns;
  for (int column = lane; column < columns; column += blockDim.x) {
    const float value = input[row_base + column];
    sum = __fadd_rn(sum, __fmul_rn(value, value));
  }
  partial[lane] = sum;
  __syncthreads();

  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (lane < offset) partial[lane] = __fadd_rn(partial[lane], partial[lane + offset]);
    __syncthreads();
  }

  const float mean_square = __fdiv_rn(partial[0], static_cast<float>(columns));
  const float variance = __fadd_rn(mean_square, epsilon);
  const float inverse_rms = __fdiv_rn(numerator, sqrtf(variance));
  for (int column = lane; column < columns; column += blockDim.x) {
    const float normalized = __fmul_rn(input[row_base + column], inverse_rms);
    output[row_base + column] = apply_scale
        ? __fmul_rn(normalized, scale[column])
        : normalized;
  }
}

__global__ void slackmoji_rms_norm_affine_kernel(
    const float* __restrict__ input,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int columns,
    int rank,
    int dim0,
    int dim1,
    int dim2,
    int dim3,
    int scale_stride0,
    int scale_stride1,
    int scale_stride2,
    int scale_stride3,
    int bias_stride0,
    int bias_stride1,
    int bias_stride2,
    int bias_stride3,
    float epsilon,
    float numerator) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  extern __shared__ float partial[];

  float sum = 0.0f;
  const int row_base = row * columns;
  for (int column = lane; column < columns; column += blockDim.x) {
    const float value = input[row_base + column];
    sum = __fadd_rn(sum, __fmul_rn(value, value));
  }
  partial[lane] = sum;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (lane < offset) partial[lane] = __fadd_rn(partial[lane], partial[lane + offset]);
    __syncthreads();
  }

  const float mean_square = __fdiv_rn(partial[0], static_cast<float>(columns));
  const float inverse_rms = __fdiv_rn(numerator, sqrtf(__fadd_rn(mean_square, epsilon)));
  const int dims[4] = {dim0, dim1, dim2, dim3};
  const int scale_strides[4] = {
      scale_stride0, scale_stride1, scale_stride2, scale_stride3};
  const int bias_strides[4] = {
      bias_stride0, bias_stride1, bias_stride2, bias_stride3};

  for (int column = lane; column < columns; column += blockDim.x) {
    const int flat = row_base + column;
    int remainder = flat;
    int scale_index = 0;
    int bias_index = 0;
    for (int axis = rank - 1; axis >= 0; --axis) {
      const int coordinate = remainder % dims[axis];
      remainder /= dims[axis];
      scale_index += coordinate * scale_strides[axis];
      bias_index += coordinate * bias_strides[axis];
    }
    const float normalized = __fmul_rn(input[flat], inverse_rms);
    const float scaled = __fmul_rn(normalized, scale[scale_index]);
    output[flat] = __fadd_rn(scaled, bias[bias_index]);
  }
}

extern "C" int slackmoji_rms_norm_cuda(
    const float* input,
    const float* scale,
    float* output,
    int rows,
    int columns,
    float epsilon,
    float numerator,
    void* stream) {
  constexpr int threads = 256;
  slackmoji_rms_norm_kernel<<<rows, threads, threads * sizeof(float), static_cast<cudaStream_t>(stream)>>>(
      input, scale, output, columns, epsilon, numerator, true);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int slackmoji_rms_norm_core_cuda(
    const float* input,
    float* output,
    int rows,
    int columns,
    float epsilon,
    float numerator,
    void* stream) {
  constexpr int threads = 256;
  slackmoji_rms_norm_kernel<<<rows, threads, threads * sizeof(float), static_cast<cudaStream_t>(stream)>>>(
      input, nullptr, output, columns, epsilon, numerator, false);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int slackmoji_rms_norm_affine_cuda(
    const float* input,
    const float* scale,
    const float* bias,
    float* output,
    int rows,
    int columns,
    int rank,
    int dim0,
    int dim1,
    int dim2,
    int dim3,
    int scale_stride0,
    int scale_stride1,
    int scale_stride2,
    int scale_stride3,
    int bias_stride0,
    int bias_stride1,
    int bias_stride2,
    int bias_stride3,
    float epsilon,
    float numerator,
    void* stream) {
  constexpr int threads = 256;
  slackmoji_rms_norm_affine_kernel<<<rows, threads, threads * sizeof(float), static_cast<cudaStream_t>(stream)>>>(
      input, scale, bias, output, columns, rank, dim0, dim1, dim2, dim3,
      scale_stride0, scale_stride1, scale_stride2, scale_stride3,
      bias_stride0, bias_stride1, bias_stride2, bias_stride3,
      epsilon, numerator);
  return static_cast<int>(cudaGetLastError());
}
