---
name: motor-scale
description: "Plan and verify a supported Motor online topology change using the current native scaler. Use for Motor 在线扩缩容、P/D 实例数调整; supported transitions are derived from the selected revision."
---

# Motor online scaling

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
for remote work and [Motor knowledge](../motor-knowledge/SKILL.md) when prior
experience or a verified reusable result is relevant. Use current source and
live evidence to check applicability; knowledge failure does not block other work.

Resolve current and desired topology, roles, native config, revisions and service
scope. Inspect current deployer help and scaling implementation plus relevant
Controller support to establish whether this exact transition is supported.
Do not limit support to a historical 1P→2P example, and do not infer downscale,
U/hybrid or role-conversion support from a similarly named field.

Establish a healthy baseline: live role/instance topology, readiness and selected
inference, including Pod/process identities and resource ownership. Define exact
config delta, native command, expected transitions/final counts, deadline,
validation and restoration if agreed. For revisions supporting it, instance
count updates use deploy.py --update_instance_num, not --update_config. Verify
that command against the actual version; unsupported transitions are BLOCKED.

Carry explicit scale authorization into this transaction; a baseline-only
request does not authorize mutation. Apply only the selected fields and native
operation once. Poll actual topology, endpoints/readiness and post-scale
inference; a log count or successful command alone is insufficient. Preserve
intermediate evidence. On failure use motor-diagnose before retry/rollback.
Downscale is not implicit cleanup. Report before/after, assertion outcomes and
unknown effects; execute restoration only when already included in scope.
