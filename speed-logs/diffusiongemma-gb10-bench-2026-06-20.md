# DiffusionGemma-26B-A4B — BF16 vs NVFP4 throughput on DGX Spark (GB10)

**Date:** 2026-06-20
**Goal:** baseline vLLM serving throughput, BF16 vs NVFP4, c=1 & c=16. Re-run after optimizations / upstream patches to compare.

## Environment
- **HW:** NVIDIA DGX Spark — GB10 (Grace-Blackwell, sm_121), aarch64, ~121 GB **unified** CPU/GPU LPDDR. Driver 580.142, CUDA 13.0. *(External fans added — stock cooling overheat-reboots under sustained load; see Gotchas.)*
- **vLLM:** source build, repo `/home/ran/workspace/vllm`, venv `/home/ran/workspace/vllm/.venv` (Python 3.12)
  - version `0.1.dev17808+gecf9d8352`, **commit `ecf9d83520eb217401b47d8a5451a27c5231b8c2`** (branch `main`, 2026-06-19)
  - torch `2.11.0+cu130`, transformers `5.12.1`
- **Models** (HF cache): `google/diffusiongemma-26B-A4B-it` (BF16, ~49 GB) · `nvidia/diffusiongemma-26B-A4B-it-NVFP4` (NVFP4/modelopt, ~18 GB)

## Results (random 1024-in / 512-out, `ignore_eos`, CUDA graphs ON)
| Conc. | Model | Output tok/s | Total tok/s | TPOT p50 (ms) | TTFT p50 | Dur |
|------:|-------|-------------:|------------:|--------------:|---------:|----:|
| 1  | NVFP4 | **45.4** | 136 | 10.5 | 5.8 s  | 271 s |
| 1  | BF16  | **22.1** | 66  | 22.1 | 12.1 s | 557 s |
| 16 | NVFP4 | **73.1** | 219 | 53.3 | 85 s   | 672 s |
| 16 | BF16  | **48.6** | 146 | 79.1 | 127 s  | 1012 s |

- **NVFP4 vs BF16 output tok/s: 2.06× (c=1), 1.51× (c=16).** NVFP4 also ~⅓ memory. Output quality equivalent (separately validated).
- Diffusion saturates GPU at **c=1** (96% util — 256-token canvas denoised in parallel) → weak concurrency scaling (NVFP4 1.6×, BF16 2.2× from c1→c16; rest is queueing → huge TTFT).
- **Peak ~80°C / ~65 W, no throttle** (throttle ≈95–100°C) → numbers are not thermally capped.

## Reproduce
Run servers one at a time (unified memory — can't host both). `VB=/home/ran/workspace/vllm/.venv/bin/vllm`.
```bash
# 1) Serve (NVFP4: util 0.4 ; BF16: model=google/diffusiongemma-26B-A4B-it, util 0.6)
HF_HUB_DISABLE_XET=1 $VB serve nvidia/diffusiongemma-26B-A4B-it-NVFP4 \
  --port 8000 --gpu-memory-utilization 0.4 --max-model-len 2048 --max-num-seqs 32
# wait for /health == 200

# 2) Bench each concurrency (C=1 -> N=24, C=16 -> N=96). Warmup first: --max-concurrency 4 --num-prompts 8 (discard).
$VB bench serve --backend openai --endpoint /v1/completions \
  --model <MODEL_ID> --host localhost --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 512 \
  --random-range-ratio 0 --ignore-eos \
  --max-concurrency <C> --num-prompts <N> \
  --save-result --result-dir ./bench --result-filename <model>_c<C>.json
```
Key JSON fields: `output_throughput`, `total_token_throughput`, `median_tpot_ms`, `median_ttft_ms`.

## Gotchas (GB10-specific — cost hours)
- **`HF_HUB_DISABLE_XET=1`** for all HF downloads — Xet client hangs on this box (use classic HTTPS).
- **`--gpu-memory-utilization` is a fraction of the WHOLE 121 GB unified pool.** 0.8–0.9 reserves ~108 GB → starves system RAM → swap thrash → server hangs in startup (port never binds, GPU ~5%). Use **0.4 (NVFP4) / 0.6 (BF16)**.
- **Do NOT override `cudagraph_capture_sizes`** with small values — diffusiongemma = `num_speculative_tokens=255` (256-token canvas), so capture sizes must be multiples of 256; the default works.
- **Cooling:** stock DGX Spark overheat-reboots ~95°C under sustained graph-capture+bench load. With added fans, peaks ~80°C. No power cap available (`nvidia-smi -pl` unsupported); util% unreliable — watch power + `nvidia-smi -q` `GPU T.Limit Temp` (margin to throttle).

## TODO / next run
- [ ] Re-benchmark after optimization / upstream vLLM patches → record new commit hash + compare table.
- [ ] Sweep higher concurrency (32/64) to find the throughput plateau (both models GPU-bound, not latency-bound here).
- Raw JSONs + `run_bench.sh` for this run saved in `./diffusiongemma-gb10-bench-2026-06-20-data/`.
