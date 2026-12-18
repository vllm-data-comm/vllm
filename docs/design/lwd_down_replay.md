# LWD DOWN replay (down-v1)

One edge engine and one worker on the same host, monotonic nanoseconds.
Set `VLLM_LWD_LOG_LEVEL=DEBUG` before launching the edge. Keep raw logs local:
other DEBUG records may contain token IDs. Capture both engine and worker logs
once each for one isolated run. Exclude warmup, drain before stopping. Compare
against a separate uninstrumented run to check logging bias.

```bash
uv run --offline --no-project python tools/lwd_down_replay.py summary edge.log --run q1 --config qwen-a --bench bench.json
uv run --offline --no-project python tools/lwd_down_replay.py profile edge.log --run q1 --config qwen-a > costs.jsonl
uv run --offline --no-project python tools/lwd_down_replay.py summary holdout.log --run q2 --config qwen-a --profile costs.jsonl --rows 8 16 32 --wait-us 0 100
```

Use public aliases. Change config when model, device, precision, parallelism,
runner or sampling changes. Optional bench input is one vllm bench serve result
JSON. Its numeric metrics are reported separately, never simulated. Reports
are JSONL with 350 lines per page including header (`--limit 400` maximum,
`--page 2` etc.). SHA256 covers all body lines joined with LF, no trailing LF.
Import requires a single-page profile. Keep the complete trace on site.

```mermaid
flowchart LR
  Notify --> Post --> Ready --> End
  Ready --> Profile
  End --> Profile
  Profile --> Replay
  Notify --> Replay
  Ready --> Replay
```

Marker `[down-v1]` plus notify/done, edge/cloud/dp/seq, then notify timestamp
or post/ready/end timestamps and physical/accepted rows. Negative control-only
seq is skipped. Duplicate, missing, malformed, overlapping or out-of-order
records block replay (exit 2). Entirely missing leading/trailing traffic cannot
be detected. Separate TP worker logs before analysis. No cross-host subtraction.

Observed dispatch includes queueing; recv includes submission and wait; service
is host elapsed from completed receive through token reconstruction, not a kernel
time. Edge tail stops before client delivery. Conditional P50 service by physical
rows defaults to five samples minimum. Unsupported shapes require calibration;
no extrapolation. Validate on a separate run before interpreting predictions.

Compare cap=0 (one frame) with positive caps within each scenario. One FIFO
server, whole packets, oversized packets alone. Wait budget starts at oldest
arrival. Delays are per packet from scenario arrival to modeled completion.
Ready freezes actual receive completions (serialized by the current worker);
notify assumes instant data availability at notification, an optimistic what-if.
Neither models changing network pressure, EMBED contention, packing overhead,
or feedback to cloud admission. Busy time and span are not end-to-end speedups.
