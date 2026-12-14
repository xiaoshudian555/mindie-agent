---
name: motor-smoke-suite
description: "Compose a requested Motor acceptance subset using the existing native tests and Motor skills. Use for Motor 验收套组、全量验收、smoke suite; plain readiness belongs to motor-validate."
---

# Motor acceptance composition

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
for remote work and [Motor knowledge](../motor-knowledge/SKILL.md) when prior
experience or a verified reusable result is relevant. Use current source and
live evidence to check applicability; knowledge failure does not block other work.

Resolve the user's acceptance goal, selected cases, target/model/config, native
test source if available, thresholds, time/load budget, mutation scope and
restoration/cleanup requirements. A historical six-case Pymotor suite is an
example, not a universal definition of full acceptance. Never claim execution
of legacy cases whose implementation is unavailable.

Prefer an existing executable suite when supplied and inspected; preserve its
setup/case/assertion/restoration semantics. Otherwise compose selected owning
skills: motor-validate, motor-functional, motor-scale, motor-reliability,
motor-accuracy and motor-benchmark. Use motor-deploy only for required and
requested setup. State which assertions each case proves before live work.

Carry already granted scope through all cases; do not re-prompt at each subskill.
A suite request does not authorize unspecified fault injection, namespace
removal or arbitrary load. For scheduled runs require explicit preauthorization
of target/actions/limits and use the existing scheduler's mechanism; do not
invent signed profiles or a new orchestration daemon.

On failure preserve evidence and execute mandatory in-scope restoration, then
investigate unexpected results per the shared rule unless explicitly opted out.
Proceed
to another case only when its preconditions hold and the target is proven safe
for it; otherwise stop with the blocked cases and unresolved impact. Report
case-level PASS/FAIL/BLOCKED/NOT RUN, raw artifact paths, thresholds, cleanup and
restoration. Overall PASS requires every selected assertion and required cleanup;
partial/component checks never substitute for full acceptance.
