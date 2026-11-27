# Performance and parity status

## Current evidence

On the RTX 4090, Rust Candle reached a 129.615 ms median for direct generation, compared with 138.713 ms for the original Python generator through ONNX Runtime 1.32.0 CUDA EP. Both used the pinned model revision, the same prompt, four 16×16 sprites, 16 steps, guidance 3.0, and seed 7. After one generation warmup, 20 measured calls had a p90 of 131.449 ms in Rust and 140.574 ms in Python. These calls include RGBA output and exclude model loading, PNG encoding, and HTTP. The CUDA self-test matched 243/256 argmax choices with mean top-logit error 0.081041. Three separate Rust runs with seed 7 produced byte-identical PNGs after fixing a shared-memory race in the sampler. Pixel parity with Python remains unverified.

The retained path leaves Slice controls on the host, uses view-based unit-step slices, prepares static GPU weight transforms once, and fuses the FP16 attention scores and probabilities through FP32 softmax reductions. The sampler synchronizes its shared reductions and computes pixel priorities once per step. Its final readback now copies a 4 KiB token buffer instead of the full 4,210,688-byte state for the four-sprite workload. Palette expansion runs where the token IDs already reside, on the host. An additional FlashAttention experiment did not improve the five-sample median (133.558 ms vs. 131.018 ms) and was removed.

Fetch-time conversion folds static int8 dequantization, opset-18 reduction axes, LayerNormalization, Gemm, Constant, Sigmoid, and ConstantOfShape constructs into a Candle-compatible graph. CUDA inference uses fused depthwise Conv2D, SiLU, RMSNorm, and CLIP pooling row-gather kernels. Shape/control values, including floating scalars derived from Shape→Gather→Slice→Cast→Sqrt, stay on CPU; only a scalar crossing into a model operation is copied to the model device. The sampler uses a custom CUDA kernel. Palette expansion uses the token IDs already on the host. CLIP runs on CPU in CPU builds; CUDA builds keep CLIP outputs on the GPU and use a one-row custom gather for the exported pooling graph, which avoids Candle 0.11's failing CUDA `index_select` at that node.

Earlier, before the fused CUDA operators, a warm request on the shared RTX 4090 generated four 128 × 128 sprites at 16 steps in 5.598 s, and the Candle CPU request took 186.575 s. These historical numbers are not the current CUDA path. The CUDA build used `CUDARC_CUDA_VERSION=13040` because the installed CUDA 13.5 toolkit is newer than the pinned `cudarc` support. The source Space's approximately one-second WebGPU report is not a comparable measurement.

An isolated CPU-only `check-model` measurement put the CLIP graph at 72.421, 73.431, 75.332, 73.486, and 73.604 ms; median 73.486 ms. Output materialization took about 0.005 ms, so graph execution dominated. This was about 27% of the 0.273101 s request latency. After moving the CLIP graph to CUDA and keeping its outputs on-device, Rust warm HTTP requests measured 0.238152, 0.215146, 0.212826, 0.214616, and 0.220230 s; median 0.215146 s. A matched official Python run used ONNX Runtime 1.32.0 CUDA EP and the same four sprites, prompt “a sleepy cat with a tiny crown,” seed 7, 16 steps, and guidance 3.0; after one warmup its five runs were 0.143462, 0.136625, 0.135524, 0.134937, and 0.135218 s; median 0.135524 s. Rust is about 1.59× slower. The HTTP timings include inference, PNG encoding, and response transfer. The CUDA CLIP self-test passed at 243/256 matching argmax values (94.9%), with mean top-logit error 0.0811. This is within the check threshold, but weaker than CPU CLIP's 247/256 matches and 0.0158 mean error.

A direct generation comparison removed the HTTP and PNG timing boundary. Both sides used four sprites, 16 steps, prompt “a sleepy cat with a tiny crown,” seed 7, guidance 3.0, and 16×16 output. Rust called `SlackMoji::generate`; Python called the upstream `Tessera.generate` with ONNX Runtime 1.32.0 CUDA EP. After one warmup, Rust measured 211.491, 210.395, 211.220, 257.004, and 211.974 ms (median 211.491 ms); Python measured 140.378, 135.623, 137.710, 136.352, and 136.345 ms (median 136.352 ms). Rust is about 1.55× slower on this matched generation boundary. The Rust outputs include palette expansion to 16×16 RGBA, while Python returns 16×16 PIL images; neither measurement includes PNG encoding or HTTP.

Preparing invariant FP16 weight conversions and transposes at model load and using Candle's fused CUDA softmax for contiguous last-axis softmax reduced the direct Rust warm times to 186.943, 188.858, 197.719, 198.045, and 189.448 ms. The 189.448 ms median is 10.4% below the preceding 211.491 ms Rust median. The CUDA model check matched 243/256 argmax choices with mean top-logit error 0.0812 (previously 0.0811). This measurement preceded the move of palette expansion to the CPU.

A later experiment narrowed CPU metadata routing and aligned a shape-derived attention mask at its CUDA consumer. The same CUDA self-test passed at 243/256 matches with 0.0811 mean top-logit error. Five warm HTTP requests measured 0.245157, 0.228343, 0.222109, 0.223338, and 0.223073 s; median 0.223338 s. The experiment was reverted in favor of the faster 0.215146 s known-good path. A delayed Nsight capture spanning one warm and one measured request found 8,138 DtoH API calls / 174.649 ms and 26,088 HtoD calls / 48.773 ms total, or 4,069 calls / 87.3 ms DtoH and 13,044 calls / 24.4 ms HtoD per request. The prior CUDA-CLIP profile had 4,929 DtoH calls / 77.2 ms and 13,700 HtoD calls / 34.6 ms per request. Combined transfer API time was effectively unchanged (111.7 vs 111.8 ms per request), so the classifier change did not justify keeping its extra boundary handling.

An opt-in shape-output cache (`SLACKMOJI_SHAPE_OUTPUT_CACHE=1`) stores only helper values with deterministic Shape/Size and static-control provenance, keyed by sorted model input names and shapes. It excludes data-dependent Gather indices and bounds the cache to eight shape keys. The cache-enabled CUDA self-test passed at 243/256 matches with 0.0811 mean top-logit error. After one discarded warmup, five warm HTTP requests measured 0.236926, 0.228599, 0.219028, 0.215146, and 0.215386 s; median 0.219028 s. This did not beat the 0.215146 s known-good median, so the feature remains opt-in and disabled by default.

A warmed-only Nsight capture from the earlier CPU-CLIP build, after model load and one discarded request, reported 4,929 DtoH calls / 77.7 ms, 13,316 HtoD calls / 23.3 ms, 18,096 kernel-launch API calls, and 32,244 async alloc/free pairs each. Host shape routing had reduced DtoH from 14,561 calls / 157 ms. Adding 16 SiLU patterns reduced launch API calls from 22,176 to 20,896; fusing the remaining 25 normalization cores reduced them again to 18,096. Together, 27 full RMSNorm and 25 core-only RMSNorm patterns launched fused RMS kernels 832 times per 4×16-step request. In the profile before affine-tail fusion, `bmul_f32` ran 2,944 times / 24.2 ms, `badd_f32` 2,224 / 11.0 ms, and the RMSNorm kernel 832 / 7.6 ms. After affine-tail fusion, a capture spanning two requests observed 800 `slackmoji_rms_norm_affine_kernel` launches (400 per request, matching 25 patterns × 16 steps) and 864 full RMSNorm kernel launches (432 per request, matching 27 patterns × 16 steps). The affine kernel consumed 7.82 ms across those two requests. That capture included model startup, so its aggregate CUDA API counts are not comparable to the prior warmed-only capture. 

A gated evaluator census traced the repeated scalar readbacks to `Slice` control tensors. Axes, starts, ends, and steps each caused 1,184 one-element I64 reads per four-sprite, 16-step generation, or 4,736 DtoH reads total. The evaluator leaves those controls on CPU and uses `narrow` views for unit-step slices. A subsequent single-request Nsight capture recorded zero eight-byte GPU readbacks and 192 four-byte GPU readbacks.

A CUDA-only mixed-precision experiment kept graph activations in F32 and cast MatMul operands to F16 before casting outputs back to F32. It passed the pinned self-test at 247/256 argmax matches, with mean top-logit error 0.0159, but did not improve latency: five earlier warm requests had a 4.428 s median, about 31.4× slower than the Python CUDA baseline. Full-F16 conversion was rejected at 100/256 matches (39.1%) and mean top-logit error 3.7631. The CUDA build uses the mixed-precision MatMul graph cache; the CPU path remains F32.

## Reproducible measurements to collect

Record the CPU model and GPU, driver/toolkit, Rust version, commit, model revision, requested precision, output count, steps, seed, and whether timings include model load, PNG encoding, or HTTP transfer. Keep each timing boundary identical between implementations.

```sh
# Cold start: includes model download/parse and inference.
time target/release/slackmoji-rs generate "a sleepy cat with a tiny crown" /tmp/cold.png --count 4 --seed 7

# Warm starts: model cache is present; each invocation includes process/model load.
for run in 1 2 3 4 5; do
  /usr/bin/time -f '%e sec' target/release/slackmoji-rs generate "a sleepy cat with a tiny crown" "/tmp/warm-$run.png" --count 4 --seed 7
done

# Keep a single process and measure only requests after model load.
target/release/slackmoji-rs serve --addr 127.0.0.1:8080
curl -sS http://127.0.0.1:8080/generate -H 'content-type: application/json' \
  -d '{"prompt":"a sleepy cat with a tiny crown","count":4,"seed":7}' -o /tmp/request.png
```

For a source comparison, use the same pinned ONNX artifacts, CPU/GPU, output count, seed, and inclusion/exclusion of model initialization. Capture at least five warm runs and report median plus p90. Compare output quality with the upstream `selftest.json` reference and fixed-prompt sprite fixtures. Do not compare this Rust CPU path with upstream WebGPU or an unrelated model precision and call the difference a speedup.

## Known limitations

- The Candle ONNX evaluator interprets the fetch-converted graph rather than compiling it into a model-specific Candle module. The timings above compare it with the original ONNX Runtime implementation.
- Exact pixel parity can vary because different floating-point kernels can perturb close logits; sampler seed handling is deterministic within this implementation but is not guaranteed to reproduce every browser/runtime result.
- The measured CUDA denoiser path executed a complete 4 × 16 request, but this evidence does not establish a speedup over the Space implementation. CUDA 13.5 needs the `CUDARC_CUDA_VERSION=13040` build override until the dependency supports that toolkit version. The CUDA executable links `libcudart` dynamically, so that library and the NVIDIA driver remain runtime dependencies.
