---
name: motor-performance-analysis
description: "Analyze Motor latency, throughput and scheduling regressions from valid artifacts and source. Use for Motor 性能定位、TTFT/TPOT 退化、P/D 不均衡 and deciding whether deeper engine profiling is justified."
---

# Motor performance attribution

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
for remote work and [Motor knowledge](../motor-knowledge/SKILL.md) when prior
experience or a verified reusable result is relevant. Use current source and
live evidence to check applicability; knowledge failure does not block other work.

Begin with supplied benchmark output, logs, metrics or traces; live access is
optional. Read [attribution guidance](references/attribution.md). Validate the
observation, time alignment and comparability before attributing it.

Form competing causes across client, Motor routing/queueing, engine service,
P/D handoff, communication and hardware. Choose measurements that distinguish
them. Resolve metric semantics and timing boundaries from the source revision
that produced the data. Aggregate correlation is not per-request causality.

Keep conclusions proportional to evidence. Report supporting, refuting and
missing observations, confidence and the smallest next measurement. Use
[motor-benchmark](../motor-benchmark/SKILL.md) if a new controlled workload is
requested; failed traffic/unhealthy services route through motor-diagnose first.

When traces justify engine-level profiling, inspect the actual advertised
profiler/diagnostics CLI/tool schemas and the
[MindIE Agent routing guide](../mindie-agent/SKILL.md). Collection with
new load, process attachment or instrumentation must fit existing authorization;
analysis of supplied artifacts is read-only. Do not invent a Motor profiler API
or assert a kernel/HCCL/device root cause from Coordinator aggregates alone.
