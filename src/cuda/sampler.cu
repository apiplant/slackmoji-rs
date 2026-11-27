#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {
constexpr int kPixels = 256;
constexpr int kPalette = 512;
constexpr int kMask = 512;
constexpr float kNmsThreshold = 0.9f;
constexpr float kChoiceTemperature = 2.0f;

__device__ __forceinline__ uint32_t mulberry32(uint32_t seed, uint64_t draw) {
  uint32_t t = seed + 0x6d2b79f5u * static_cast<uint32_t>(draw + 1);
  t = (t ^ (t >> 15)) * (t | 1u);
  t ^= t + ((t ^ (t >> 7)) * (t | 61u));
  return t ^ (t >> 14);
}

__device__ __forceinline__ double uniform01(uint32_t seed, uint64_t draw) {
  return static_cast<double>(mulberry32(seed, draw)) / 4294967296.0;
}

__global__ void guided_softmax_sample(
    const float* logits,
    const float* old_state,
    float* next_state,
    int sprites,
    float guidance,
    float fraction,
    uint32_t seed,
    uint64_t draw_base) {
  const int row = blockIdx.x;
  const int sprite = row / kPixels;
  const int pixel = row % kPixels;
  const int color = threadIdx.x;
  __shared__ float work[kPalette];

  const int64_t row_size = static_cast<int64_t>(kPixels) * kPalette;
  const int64_t conditional = static_cast<int64_t>(sprite) * row_size +
                              static_cast<int64_t>(pixel) * kPalette + color;
  const int64_t unconditional = static_cast<int64_t>(sprite + sprites) * row_size +
                                static_cast<int64_t>(pixel) * kPalette + color;
  const float cond = logits[conditional];
  const float uncond = logits[unconditional];
  const float value = uncond + guidance * (cond - uncond);
  work[color] = value;
  __syncthreads();

  for (int stride = kPalette / 2; stride > 0; stride >>= 1) {
    if (color < stride) work[color] = fmaxf(work[color], work[color + stride]);
    __syncthreads();
  }
  const float maximum = work[0];
  __syncthreads();
  const float exp_value = expf(value - maximum);
  work[color] = exp_value;
  __syncthreads();

  for (int stride = kPalette / 2; stride > 0; stride >>= 1) {
    if (color < stride) work[color] += work[color + stride];
    __syncthreads();
  }
  const float sum = work[0];
  __syncthreads();
  const float probability = exp_value / sum;
  work[color] = probability;

  const int64_t x_count = static_cast<int64_t>(sprites) * kPixels;
  const int64_t sc_count = static_cast<int64_t>(sprites) * 2 * kPixels * kPalette;
  const int64_t sc_base = x_count;
  const int64_t p_row = static_cast<int64_t>(sprite) * row_size +
                        static_cast<int64_t>(pixel) * kPalette + color;
  next_state[sc_base + p_row] = probability;
  next_state[sc_base + sc_count / 2 + p_row] = probability;
  __syncthreads();

  if (color == 0) {
    const uint64_t cat_draw = draw_base + static_cast<uint64_t>(sprite) * 2 * kPixels + pixel;
    double threshold = uniform01(seed, cat_draw);
    int chosen = kPalette - 1;
    for (int c = 0; c < kPalette; ++c) {
      threshold -= work[c];
      if (threshold <= 0.0f) {
        chosen = c;
        break;
      }
    }
    const float selected = work[chosen];
    const uint64_t gumbel_draw = cat_draw + kPixels;
    double uniform = uniform01(seed, gumbel_draw);
    uniform = fmin(fmax(uniform, 1.0e-10), 1.0 - 1.0e-10);
    const float gumbel = static_cast<float>(-log(-log(uniform)));
    const float score = logf(fmaxf(selected, 1.0e-12f)) +
                        kChoiceTemperature * (1.0f - fraction) * gumbel;
    const int64_t sample_base = x_count + sc_count;
    next_state[sample_base + row] = static_cast<float>(chosen);
    next_state[sample_base + sprites * kPixels + row] = selected;
    next_state[sample_base + 2 * sprites * kPixels + row] = score;
  }
  (void)old_state;
}

__device__ __forceinline__ bool eligible(
    int pixel,
    const float* tokens,
    const float* selected,
    const float* scores) {
  if (selected[pixel] >= kNmsThreshold) return true;
  const int row = pixel / 16;
  const int col = pixel % 16;
  float local_max = -1.0e30f;
  for (int dr = -1; dr <= 1; ++dr) {
    const int rr = row + dr;
    if (rr < 0 || rr >= 16) continue;
    for (int dc = -1; dc <= 1; ++dc) {
      const int cc = col + dc;
      if (cc < 0 || cc >= 16) continue;
      const int neighbor = rr * 16 + cc;
      if (tokens[neighbor] == static_cast<float>(kMask) &&
          selected[neighbor] < kNmsThreshold) {
        local_max = fmaxf(local_max, scores[neighbor]);
      }
    }
  }
  return scores[pixel] >= local_max;
}

__global__ void commit_topk(
    const float* old_state,
    float* next_state,
    int sprites,
    int n_commit) {
  const int sprite = blockIdx.x;
  const int pixel = threadIdx.x;
  __shared__ float tokens[kPixels];
  __shared__ float selected[kPixels];
  __shared__ float scores[kPixels];
  __shared__ float samples[kPixels];
  __shared__ float priorities[kPixels];

  const int64_t x_count = static_cast<int64_t>(sprites) * kPixels;
  const int64_t sc_count = static_cast<int64_t>(sprites) * 2 * kPixels * kPalette;
  const int64_t scratch = x_count + sc_count;
  const int64_t base = static_cast<int64_t>(sprite) * kPixels;
  tokens[pixel] = old_state[base + pixel];
  selected[pixel] = next_state[scratch + sprites * kPixels + base + pixel];
  scores[pixel] = next_state[scratch + 2 * sprites * kPixels + base + pixel];
  samples[pixel] = next_state[scratch + base + pixel];
  __syncthreads();

  if (tokens[pixel] == static_cast<float>(kMask)) {
    priorities[pixel] = scores[pixel]
        + (eligible(pixel, tokens, selected, scores) ? 10000.0f : 0.0f);
  }
  __syncthreads();

  if (tokens[pixel] != static_cast<float>(kMask)) {
    next_state[base + pixel] = tokens[pixel];
    return;
  }

  const float pixel_priority = priorities[pixel];
  int rank = 0;
  for (int other = 0; other < kPixels; ++other) {
    if (tokens[other] != static_cast<float>(kMask) || other == pixel) continue;
    const float other_priority = priorities[other];
    if (other_priority > pixel_priority ||
        (other_priority == pixel_priority && other < pixel)) {
      ++rank;
    }
  }
  next_state[base + pixel] = rank < n_commit ? samples[pixel] : tokens[pixel];
}
}  // namespace

extern "C" int slackmoji_sample_step_cuda(
    const float* logits,
    const float* old_state,
    float* next_state,
    int sprites,
    int n_commit,
    float guidance,
    float fraction,
    uint32_t seed,
    uint64_t draw_base,
    cudaStream_t stream) {
  if (logits == nullptr || old_state == nullptr || next_state == nullptr ||
      sprites < 1 || sprites > 8 || n_commit < 1 || n_commit > kPixels) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  guided_softmax_sample<<<sprites * kPixels, kPalette, 0, stream>>>(
      logits, old_state, next_state, sprites, guidance, fraction, seed, draw_base);
  cudaError_t status = cudaPeekAtLastError();
  if (status != cudaSuccess) return static_cast<int>(status);
  commit_topk<<<sprites, kPixels, 0, stream>>>(old_state, next_state, sprites, n_commit);
  return static_cast<int>(cudaPeekAtLastError());
}
