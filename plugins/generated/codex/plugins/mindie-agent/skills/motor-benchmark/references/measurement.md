# Measurement integrity

Probe the existing evaluator/client environment; do not silently install or
upgrade it. Use task-owned mutable configs/output rather than editing shared
client source. Keep secrets in supported environment/reference mechanisms;
if a wrapper persists API keys into generated files, resolve that before use.

When a small smoke is needed, derive it from the selected formal workload and
supported client flags; do not invent an unrelated fixed workload. Distinguish
smoke from formal results. Inspect debug flags: a debug/single-thread client can
limit load. Use a supported non-debug formal path; record any task-copy patch.

Require complete native JSON/JSONL/CSV output, exact command, tool revision,
request settings, time window and exit status. A summary grep or wrapper CSV
alone is not authoritative. Reject empty/all-failed/stale results, sentinels and
mixed outputs. Total requests are not successful requests. Distinguish target
from achieved load, input from generated tokens and per-request from per-token
latency. Check actual tokens against context limits, including chat templates.

For prefix experiments, constructed prefix ratio is not observed hit rate.
Preserve before/after raw counters and cover the intended instances; resets,
mixed traffic or missing instances make hit-rate attribution inconclusive.
Archive repetitions independently; do not average invalid runs into a result.

Comparisons need matching or explicitly accounted model/tokenizer, hardware,
software, topology/config, workload, generation settings, warmup/cache state,
client and measurement window. Show remaining gaps instead of declaring a
regression from incomparable samples. Baseline thresholds belong to the user's
acceptance criterion, never to a hardcoded legacy test case.
