# notes

Personal lab notes for the DGX Spark (GB10). Two kinds: **speed logs** and **bug repros**.
Each note is a single markdown file (a speed log may have a sibling `<name>-data/` for small raw results).

## Speed logs
- [diffusiongemma-gb10-bench-2026-06-20](speed-logs/diffusiongemma-gb10-bench-2026-06-20.md) —
  DiffusionGemma-26B-A4B BF16 vs NVFP4 throughput on GB10 (NVFP4 **2.06×** @ c=1). Raw JSONs in the sibling `-data/`.

## Bug repros
- [vllm-gb10-dflash-kv-unify](bug-repros/vllm-gb10-dflash-kv-unify.md) — vLLM DFlash + Qwen3.5
  linear-attention MoE crash in `unify_kv_cache_spec_page_size`; tracks vllm#43626 / #45181 / #45207
  (re-check: PR status → rebuild local vLLM → re-run repro).

## Conventions
- **One markdown file per note** — descriptive name, dated for benchmarks. No per-note subfolders.
- Bug repros are named `<target>-<bug>.md`; add more vLLM-on-GB10 repros as flat files in `bug-repros/`
  (e.g. `vllm-gb10-<next-bug>.md`).
- A speed log's small raw results go in a sibling `<name>-data/`. `.gitignore` excludes large/binary
  artifacts (weights, images, archives, big logs) — link to `/home/ran/workspace` paths instead.
- Pin **date + hardware + software commit** in each note so it's re-runnable and comparable later.
