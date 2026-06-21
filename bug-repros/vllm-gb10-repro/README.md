# vLLM on GB10 — DFlash + Qwen3.5 linear-attention KV-unify crash (repro & tracking)

**One line:** serving a Qwen3.5 *linear-attention* MoE target with a DFlash (or any) draft model
crashes at engine init in `unify_kv_cache_spec_page_size`. It's a **known upstream vLLM bug**
(vllm#43626) with fixes **in flight but not merged** (vllm#45181, #45207). Not fixed on our build yet.

---

## Experiment (the data point this note records)

| | |
|---|---|
| **Date** | 2026-06-20 |
| **Host** | DGX Spark — NVIDIA **GB10** (Blackwell, compute cap **12.1**), ARM64, CUDA 13 |
| **vLLM** | from-source editable checkout at `/home/ran/workspace/vllm`, venv `…/vllm/.venv` |
| **vLLM commit** | `ecf9d83520eb217401b47d8a5451a27c5231b8c2` (2026-06-19) — version `0.1.dev17808+gecf9d8352` |
| **torch / transformers / flashinfer** | `2.11.0+cu130` / `5.12.1` / `0.6.12` |
| **flash_attn** | **NOT available** (no flash_attn backend built for this platform; flashinfer only) |
| **Target model** | `RedHatAI/Qwen3.6-35B-A3B-NVFP4` — `model_type=qwen3_5_moe_text`, `layer_types=linear_attention` + `full_attention_interval=4`, NVFP4 |
| **Draft model** | `z-lab/Qwen3.6-35B-A3B-DFlash` — `model_type=qwen3`, sliding-window attention |

(HF downloads on this box need IPv4: prefix commands with `PYTHONPATH=/home/ran/workspace/spec-wt/_net`,
which auto-loads a `sitecustomize.py` forcing IPv4. Otherwise IPv6 stalls.)

---

## The bug

**Repro (FAILS):**
```bash
cd /tmp
HF_HUB_OFFLINE=1 PYTHONPATH=/home/ran/workspace/spec-wt/_net \
/home/ran/workspace/vllm/.venv/bin/vllm serve RedHatAI/Qwen3.6-35B-A3B-NVFP4 \
  --speculative-config '{"method":"dflash","model":"z-lab/Qwen3.6-35B-A3B-DFlash","num_speculative_tokens":8}' \
  --max-model-len 8192 --gpu-memory-utilization 0.7 --enforce-eager -tp 1
```

**Failure:** bare `AssertionError` at engine init, in
`vllm/v1/core/kv_cache_utils.py` → `unify_kv_cache_spec_page_size` (def ~L1029;
`assert new_spec.page_size_bytes == max_page_size` ~L1064 *in this commit — grep the function name, line drifts*).

**Call path:**
`EngineCore init → _initialize_kv_caches → determine_available_memory →
profile_cudagraph_memory → _init_minimal_kv_cache_for_profiling →
get_kv_cache_groups → unify_kv_cache_spec_page_size`.

**Root cause:** the target's **linear-attention (DeltaNet/Mamba-style) layers** have a KV
`page_size_bytes` that does **not** scale with `block_size`. vLLM unifies differing page sizes by
scaling `block_size` of smaller-page layers — a no-op for those layers — so the post-scaling assert
fires. Spec decode adds the draft model's (different) page-size geometry, which triggers the unify.

**Control (PASSES) — proves it's spec-decode-specific, not the model/stack:**
```bash
HF_HUB_OFFLINE=1 PYTHONPATH=/home/ran/workspace/spec-wt/_net \
/home/ran/workspace/vllm/.venv/bin/vllm serve RedHatAI/Qwen3.6-35B-A3B-NVFP4 \
  --max-model-len 8192 --gpu-memory-utilization 0.7 --enforce-eager -tp 1 --port 8001
# generates fine ("The capital of France is Paris…"). NVFP4 + Blackwell + flashinfer all OK.
```

---

## Upstream tracking (status checked 2026-06-20 — all OPEN, none merged)

| # | type | title | relevance |
|---|---|---|---|
| [vllm#43626](https://github.com/vllm-project/vllm/issues/43626) | bug | AssertionError in `unify_kv_cache_spec_page_size` — dense draft + hybrid DeltaNet+SWA main | **exact match** (same fn, same traceback path) |
| [vllm#45207](https://github.com/vllm-project/vllm/pull/45207) | PR | Pad Mamba page size instead of scaling block_size | **root-cause fix**, says "Fixes #43626" |
| [vllm#45181](https://github.com/vllm-project/vllm/pull/45181) | PR | [Spec Decode] Support mixed KV page sizes for DFlash | **most direct** to our case (DFlash padding fallback + padded KV reshape) |
| [vllm#46032](https://github.com/vllm-project/vllm/pull/46032) | PR | Add support for SWA draft models in speculative decoding | for the sliding-window z-lab drafter |

flash-attention (Dao-AILab/flash-attention) is **not** involved — the bug is entirely in vLLM's `kv_cache_utils`.

---

## Re-check procedure (run this next time)

```bash
# 1) Are the fixes merged yet?
for n in 45181 45207 46032 43626; do
  gh api repos/vllm-project/vllm/issues/$n \
    --jq '"#\(.number) [\(.state)\(if .pull_request.merged_at then " MERGED "+.pull_request.merged_at[0:10] else "" end)] \(.title[0:70])"'
done
```

2. **If any fix PR merged → sync + rebuild local vLLM:**
   ```bash
   cd /home/ran/workspace/vllm
   git fetch origin && git log --oneline -1 origin/main
   git pull                          # or checkout the merge commit
   # rebuild the compiled kernels into the venv (same from-source process that built this checkout):
   #   /home/ran/workspace/vllm/.venv/bin/pip install -e . --no-build-isolation
   git rev-parse HEAD                # <-- record the NEW commit in this file
   ```

3. **Re-run the FAILS repro command above.**
   - **Loads + serves** → fixed. Record the fixing commit + which PR landed it. Then optionally measure
     acceptance with the harness (see Artifacts) to close out #613-style numbers on the exact model.
   - **Still `AssertionError`** → not fixed for our exact config (linear-attn MoE + DFlash + NVFP4 on
     Blackwell). Consider: comment on #43626 with this data point, or review/help #45181 / #45207.

---

## Artifacts

- Full #613 investigation (incl. this blocker): `/home/ran/workspace/spec-wt/dflash-613/repro/FINDINGS.md`
- Failing serve log w/ real traceback: `/home/ran/workspace/spec-wt/dflash-613/repro/logs/serve_e1_zlab_baseline.log`
- Serve+measure harness: `run_serve_eval.sh`, `measure.py`, `test_target_only.sh` (same `repro/` dir)
- IPv4 download shim: `/home/ran/workspace/spec-wt/_net/sitecustomize.py`

## Note (separate, not this bug)
The #613 acceptance issue itself (good validation / low serve acceptance) is a **train/serve
distribution mismatch** — maintainers already aware; not pursuing. This note is only about the
**vLLM serving blocker** that prevents measuring the exact model on GB10.
