#!/bin/bash
# usage: run_bench.sh <model_id> <label>
# Benchmarks a running vLLM server (port 8000) at concurrency 1 and 16.
# random dataset, exact 1024-in / 512-out, ignore_eos. Saves JSON per run.
set -u
MODEL="$1"; LABEL="$2"
VB=/home/ran/workspace/vllm/.venv/bin/vllm
mkdir -p /tmp/bench

common=(--backend openai --endpoint /v1/completions --model "$MODEL"
        --host localhost --port 8000 --dataset-name random
        --random-input-len 1024 --random-output-len 512 --random-range-ratio 0
        --ignore-eos)

echo "### WARMUP ($LABEL) ###"
$VB bench serve "${common[@]}" --max-concurrency 4 --num-prompts 8 >/dev/null 2>&1
echo "warmup done"

for C in 1 16; do
  if [ "$C" -eq 1 ]; then NP=24; else NP=96; fi
  echo "### BENCH $LABEL concurrency=$C num_prompts=$NP ###"
  $VB bench serve "${common[@]}" \
      --max-concurrency "$C" --num-prompts "$NP" \
      --save-result --result-dir /tmp/bench --result-filename "${LABEL}_c${C}.json" 2>&1 \
    | grep -iE "Successful requests|Benchmark duration|Request throughput|Output token throughput|Total Token throughput|Mean TTFT|Median TTFT|P99 TTFT|Mean TPOT|Median TPOT|Mean ITL|error|Traceback|Exception" \
    | sed 's/^/    /'
  echo "--- cooldown 15s ---"; sleep 15
done
echo "BENCH_DONE $LABEL"
