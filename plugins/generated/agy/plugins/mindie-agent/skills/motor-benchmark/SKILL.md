---
name: motor-benchmark
description: "Run a controlled Motor serving workload and preserve valid performance measurements. Use for Motor 压测、打流、TTFT、TPOT、吞吐 or prefix-cache experiments; attribution belongs to motor-performance-analysis."
---

# Motor performance measurement

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
for remote work and [Motor knowledge](../motor-knowledge/SKILL.md) when prior
experience or a verified reusable result is relevant. Use current source and
live evidence to check applicability; knowledge failure does not block other work.

Use the existing AISBench or user-selected supported load client after inspecting
its current help, version and native output schema. Prefer native functionality;
a specialized prefix wrapper is optional only when it provides a needed capability.
Read [measurement rules](references/measurement.md) before constructing a run.

Derive target/model, context limits, topology and runtime from current evidence.
Resolve workload shape, request count, arrival rate/concurrency, dataset/tokenizer,
generation settings, warmup/cache intent, output location and deadline from the
request/config. Do not invent a formal baseline or load target. Missing critical
parameters block formal load while independent environment inspection continues.

Confirm selected service health and resource ownership. K8s owns its allocation;
use a verified reservation for bare-metal load and avoid double-leasing scheduler-
owned devices. Perform only the authorized load. Track one remote job, preserve
its native artifacts and reconcile on timeout before launching another.

Extract total/success/failure counts, achieved rate/concurrency, throughput,
TTFT, TPOT/ITL/E2E, token distributions and units. Label invalid or client-limited
measurements explicitly. Compare only compatible runs. Apply the shared policy:
startup/client errors, timeouts, invalid/empty results and unexpected achieved
load require investigation as well as request errors or unhealthy targets.
Valid results missing an established performance target go to
[motor-performance-analysis](../motor-performance-analysis/SKILL.md); never invent
a missing threshold. Carry the same explicit opt-out into either route.
