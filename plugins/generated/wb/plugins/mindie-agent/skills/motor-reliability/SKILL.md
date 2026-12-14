---
name: motor-reliability
description: "Design and execute an explicitly authorized Motor fault/recovery experiment with evidence and restoration. Use for Motor RAS、容错、故障注入、主备切换; novel scenarios need current capability and restoration checks."
---

# Motor reliability experiments

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
for remote work and [Motor knowledge](../motor-knowledge/SKILL.md) when prior
experience or a verified reusable result is relevant. Use current source and
live evidence to check applicability; knowledge failure does not block other work.

A reliability question may need only a plan or analysis of existing recovery
evidence. Do not inject a fault to answer it. For an actual experiment define
the selected failure model, exact target, detection/recovery expectations,
impact, baseline, observation deadline and restoration transaction before acting.
Read [experiment rules](references/experiments.md).

Use current source/config and live topology to establish supported recovery
semantics. Existing Coordinator failover, Decode engine restart or Prefill link
isolation examples are starting points, not an exhaustive supported list.
An unlisted scenario may proceed only when its effect, target identity,
observation and restoration can be demonstrated and explicitly authorized.

Establish health and selected inference baseline, then execute the agreed
injection once and observe detection, transition, recovery and restoration.
Preserve exact commands, identities, timestamps and raw evidence. Recheck target
identity immediately before injection. Do not reinject to improve log coverage.
On unexpected effects preserve evidence, perform the agreed mandatory restoration
and stop expansion; continue permitted investigation per the shared rule rather
than ending with the fault notice. Expected injected effects alone do not trigger
an incident; failed recovery/restoration assertions do. If restoration cannot be
verified, report RESTORATION FAILED
and unresolved impact even if service traffic recovered.

Report each baseline/fault/recovery/restoration assertion separately. Recovery
is not proof of uninterrupted availability; that requires a continuous probe
with declared traffic/error budget spanning the transition. Do not silently
start that load, replace another fault with Pod deletion, or change detection
configuration inside the experiment.
