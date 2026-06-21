# notes

Personal lab notes for the DGX Spark (GB10) work. Each note is a self-contained
folder with its own `README.md` (+ optional `data/` for small raw results).

## Speed logs
- [diffusiongemma-gb10-bench-2026-06-20](speed-logs/diffusiongemma-gb10-bench-2026-06-20/) —
  DiffusionGemma-26B-A4B BF16 vs NVFP4 serving throughput on GB10 (NVFP4 **2.06×** @ c=1, 1.51× @ c=16).

## Bug repros / trackers
- [vllm-gb10-repro](bug-repros/vllm-gb10-repro/) — vLLM DFlash + Qwen3.5 linear-attention MoE
  crash in `unify_kv_cache_spec_page_size`; tracks upstream vllm#43626 / #45181 / #45207.
  Has a re-check procedure: check PR status → rebuild local vLLM → re-run repro.

## Conventions
- **One folder per note.** Benchmarks are dated: `<topic>-<host>-<date>`.
- Keep small raw result files (JSON/CSV/sh) under the note's `data/`.
- **Don't commit large/binary artifacts** (model weights, images, archives, big logs) — the
  `.gitignore` excludes them; link to paths under `/home/ran/workspace` instead.
- Each note pins **date + hardware + software commit** so it can be re-run/compared later.
