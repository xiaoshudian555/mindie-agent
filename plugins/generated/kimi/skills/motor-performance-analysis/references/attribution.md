# Attribution across serving layers

Align client output, Motor logs, P/D metrics and traces to one measurement
window, software revision and workload. Separate startup, warmup, steady state
and teardown. Check timestamps/clock domains before comparing durations.

Establish latency distributions, success rate and achieved load. Distinguish
client-side queueing from service response, Motor selection/retries from engine
queueing, prefill from decode, and handoff from compute. Interpret named Motor
stages (for example select_and_allocate or late_select_d) only after checking
the producing revision's code; do not assume they are exhaustive or additive.
Per-request sums require request-correlated non-overlapping intervals. Otherwise
report bounds, sample coverage and unresolved overlaps.

For each metric state endpoint/instance/role/service scope, counter vs gauge vs
histogram, unit and aggregation. Cumulative counters require aligned deltas;
resets and mixed traffic prevent a valid delta. P/D transfer remains unresolved
without evidence spanning both sides. Queue growth or inactive workers alone
is not proof of a scheduler bug.

Deep profiling is justified when a valid service symptom and narrowed owning
layer make the proposed capture discriminating. State target, window/steps,
clock domain, required load, expected evidence and resource ownership before
capture. Prefer existing shared profiler/diagnostics capabilities. Preserve
raw traces and limits; no universal temperature threshold or utilization-to-
root-cause shortcut. Optimization experiments vary controlled factors and
verify correctness as well as a compatible performance improvement.
