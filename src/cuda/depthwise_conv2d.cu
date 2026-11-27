#include <cuda_runtime.h>
#include <stdint.h>

__global__ void slackmoji_depthwise_conv2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weights,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch,
    int channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width,
    int kernel_height,
    int kernel_width,
    int stride_height,
    int stride_width,
    int pad_top,
    int pad_left,
    int dilation_height,
    int dilation_width,
    int64_t total) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;

  const int out_x = static_cast<int>(index % output_width);
  const int out_y = static_cast<int>((index / output_width) % output_height);
  const int channel = static_cast<int>((index / (static_cast<int64_t>(output_width) * output_height)) % channels);
  const int batch_index = static_cast<int>(index / (static_cast<int64_t>(output_width) * output_height * channels));
  const int input_base = ((batch_index * channels + channel) * input_height) * input_width;
  const int weight_base = channel * kernel_height * kernel_width;
  const int input_y = out_y * stride_height - pad_top;
  const int input_x = out_x * stride_width - pad_left;
  float sum = bias[channel];
  for (int ky = 0; ky < kernel_height; ++ky) {
    const int source_y = input_y + ky * dilation_height;
    if (source_y < 0 || source_y >= input_height) continue;
    for (int kx = 0; kx < kernel_width; ++kx) {
      const int source_x = input_x + kx * dilation_width;
      if (source_x >= 0 && source_x < input_width) {
        const int input_offset = input_base + source_y * input_width + source_x;
        const int weight_offset = weight_base + ky * kernel_width + kx;
        sum = fmaf(input[input_offset], weights[weight_offset], sum);
      }
    }
  }
  output[index] = sum;
}

extern "C" int slackmoji_depthwise_conv2d_cuda(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    int batch,
    int channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width,
    int kernel_height,
    int kernel_width,
    int stride_height,
    int stride_width,
    int pad_top,
    int pad_left,
    int dilation_height,
    int dilation_width,
    void* stream) {
  const int64_t total = static_cast<int64_t>(batch) * channels * output_height * output_width;
  constexpr int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  slackmoji_depthwise_conv2d_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      input, weights, bias, output, batch, channels, input_height, input_width,
      output_height, output_width, kernel_height, kernel_width,
      stride_height, stride_width, pad_top, pad_left,
      dilation_height, dilation_width, total);
  return static_cast<int>(cudaGetLastError());
}
