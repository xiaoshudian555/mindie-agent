---
name: motor-diagnose
description: "Investigate Motor failures and anomalies from live services, logs, source or experiment artifacts. Use for Motor 排障、定位、启动失败、运行异常、请求错误、性能退化、精度告警; repairs follow the user-authorized scope."
---

# Motor evidence-driven diagnosis

Read and apply [shared unexpected-result handling](references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Investigate the user's actual symptom, including cases absent from the reference
examples. Start from available live state, supplied logs, request/benchmark
artifacts or source. No successful deploy, workspace record, local checkout or
Kubernetes cluster is required to begin.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
when collecting remotely. For offline evidence record its origin, revision,
time range and gaps; do not present it as a current live observation.

When entered automatically, use the originating operation's target, expected/
observed mismatch, time window, handles and evidence. Do not make the user repeat
them or ask whether diagnosis is wanted. When already investigating, incorporate
check failures into the same hypotheses; do not recursively invoke this skill.

## Establish what needs explaining

Record expected versus actual behavior, affected requests/components, time
window, last relevant change, reproducibility and current impact. Preserve the
first failure and any original execution handle. Resolve unknown facts from
available evidence; only dependent checks wait for missing access or choices.

## Choose checks by information gained

Form plausible competing explanations with supporting, contradictory and
missing evidence. Use [investigation guidance](references/routing.md) as clues,
not an exhaustive taxonomy or mandatory checklist. Select the smallest next
check that can distinguish the candidates, then revise them from the result.

Follow the implicated path across client, API/service, Motor control/routing,
engine, transfer, runtime and environment as the evidence requires. Inspect
current source and callers when a code-level claim matters. Compare config
intent, generated resources, effective config and loaded package only where
relevant. Do not infer a code defect or device root cause from a log keyword.

Collect bounded evidence from the failing stage. Kubernetes events/describes,
current/previous container logs and owner resources are useful for cluster
failures; absent Pods or an unavailable previous log do not invalidate other
checks. Offline diagnosis need not run kubectl. Preserve commands, timestamps,
request IDs, raw artifact references and uncertainty; redact secrets.

Use [motor-performance-analysis](../motor-performance-analysis/SKILL.md) for
performance attribution and [motor-accuracy](../motor-accuracy/SKILL.md) for an
explicit evaluation request. Neither starts load just because diagnosis needs
more evidence. A precision alarm is not proof of wrong answers.

## Conclude or continue within scope

Stop when the evidence explains the cause, or the remaining candidates require
unavailable evidence or an action beyond current authorization. Return the
smallest discriminating next check in the latter case, with root cause unknown.
Distinguish symptom, proximate cause, root cause and proposed correction.

Read-only diagnosis does not authorize repair, extra load, restart, destructive
experiments or installing tools. If the user requested diagnosis AND repair,
carry the established scope into [motor-deploy](../motor-deploy/SKILL.md) or the
owning skill, show the evidenced change, execute and verify without asking again
for the same authorization. Ask only for genuinely new scope or missing choices.
An unknown external write is reconciled, never replayed as a diagnostic probe.

Report the causal evidence, confidence, alternatives ruled out, unresolved
hypotheses and next action. Use [Motor knowledge](../motor-knowledge/SKILL.md) to
retrieve relevant experience and record tested reuse outcomes. Distill selected
verified findings at milestones; keep hypotheses distinct from reproduced facts.
