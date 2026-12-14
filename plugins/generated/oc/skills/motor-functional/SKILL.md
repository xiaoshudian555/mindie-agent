---
name: motor-functional
description: "Validate a selected Motor feature or API behavior against its current contract. Use for Motor 功能验证、流式推理、鉴权、metrics、tracing、参数透传 and unlisted supported features."
---

# Motor feature validation

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md)
for remote work and [Motor knowledge](../motor-knowledge/SKILL.md) when prior
experience or a verified reusable result is relevant. Use current source and
live evidence to check applicability; knowledge failure does not block other work.

For connectivity/readiness/basic inference use [motor-validate](../motor-validate/SKILL.md).
For a feature assertion, inspect the current API/config/implementation and tests
and define the observable behavior, inputs, expected output and failure criterion.
An existing case is a starting point, not a restriction on features.

Resolve actual endpoint, protocol, enabled config, model and authentication.
For streaming verify generated events and stream termination according to the
actual protocol; HTTP 200 alone is insufficient. For passthrough prove the field
reaches or changes the intended behavior. For metrics use before/after samples
and request correlation; for tracing verify the trace backend and IDs, not just
injection of a header. For auth/TLS distinguish transport, identity and API errors.

Choose the smallest controlled check within authorized scope. Explain material
load or changes required for negative/concurrency tests before running them;
feature verification never silently enables a feature or modifies server auth.
Reuse existing clients and shared remote-dev; keep secrets reference-based and
track/clean owned port-forwards. Preserve exact sanitized requests, responses
and server evidence. Disabled features or missing instrumentation are BLOCKED/
NOT RUN, not PASS. Route unexplained failures to motor-diagnose.

Report selected assertions and evidence individually; feature success does not
prove accuracy, performance or reliability. New cases do not require editing
the public plugin or a persistent case catalog during ordinary execution.
