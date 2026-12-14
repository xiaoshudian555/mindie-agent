---
name: motor-accuracy
description: "Run a selected Motor model accuracy evaluation with an existing evaluator and explicit dataset/scoring contract. Use for Motor 精度评测、GPQA、答案正确率 and other supported datasets; alarms alone are diagnosis."
---

# Motor accuracy evaluation

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
for remote work and [Motor knowledge](../motor-knowledge/SKILL.md) when prior
experience or a verified reusable result is relevant. Use current source and
live evidence to check applicability; knowledge failure does not block other work.

An existing GPQA profile is an example, not the only supported evaluation.
Resolve dataset identity/revision, scoring method, prompt/chat template,
generation settings, sample scope, expected metric and any acceptance threshold
from the task and actual evaluator implementation. Do not reuse a legacy
threshold for another model, dataset or scoring protocol.

Inspect the installed AISBench or requested evaluator's version/help, supported
configuration and authoritative result schema. Confirm dataset/tokenizer paths,
served model, context limits and actual endpoint/auth. Derive facts before
asking; do not invent missing data or install a new evaluator without setup
scope. Use task-owned configs/output and reference-based secrets.

Confirm target health and resource ownership. Run a small supported smoke when
needed, then only the authorized formal evaluation as one monitored job.
Preserve per-sample/aggregate native results, failures, command, versions,
dataset hashes and resolved generation settings. Empty/all-failed/partial or
mixed artifacts are invalid measurements, not low model accuracy.

Report the raw metric and denominator/coverage, scoring identity, comparability
gaps and explicit threshold assertion if supplied. Dataset availability or
inference success is not accuracy PASS. A recovery/precision alarm requires
motor-diagnose to investigate its trigger; do not start evaluation merely
because such an alarm exists. New evaluation profiles need a source-backed
contract, not a public skill edit during every run.
