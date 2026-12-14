---
name: motor-validate
description: "Validate a live Motor service's Coordinator readiness and basic real inference through shared remote-dev. Use for Motor 基础验证、readiness、冒烟、推理连通性. Does not replace accuracy, performance or RAS acceptance."
---

# Motor basic validation

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Read [target and transport](../motor-deploy/references/target-and-transport.md).
Resolve selected context/namespace, served model, Coordinator Services and
current endpoints from native config and live resources. Read current API/service
configuration for actual ports and protocol: 1026 management and 1025 inference
below are familiar defaults, not forced overrides of a verified target setup.
Distinguish connection
validation, readiness-only and readiness-plus-inference scope. A request only
for remote read-only connectivity does not authorize inference load.

## Connection-only

Use existing authentication and shared remote-dev to run read-only `hostname`,
`id`, `pwd` and, if a cluster is selected, an explicit-context kubectl query.
Do not install keys, create test files or mutate the cluster. Return only
connection/access observations; do not claim readiness or inference PASS.

## Coordinator readiness

Discover the actual management Service and ready endpoints. Query its configured management
port (commonly 1026) `GET /readiness` after confirming this version's contract.
Pod Ready, TCP connectivity, `/health`, `/startup`,
`/liveness` or `/v1/models` cannot replace this assertion.

Poll with a bounded wait (default interval 15 seconds, maximum 600 seconds).
HTTP 200 plus JSON `ready=true` passes. HTTP 200 plus `ready=false` means WAITING
until the deadline; persistent HTTP errors, invalid JSON, or deadline expiry
fail this assertion. Record UTC time, status, body and elapsed time on each poll.
A selected timeout overrides the default; do not silently extend it.

If direct reachability is unavailable, start a temporary `kubectl --context
<ctx> -n <ns> port-forward service/<management-service> <free-local-port>:1026`
on the remote host using the advertised remote command tool (see
[target and transport](../motor-deploy/references/target-and-transport.md));
substitute the verified target
management port when it differs from the default. Confirm that the listener belongs
to this session before querying it. Stop only that session in a finally-style
cleanup on success, failure or cancellation. Do not change a Service or expose
a new NodePort to make validation work.

## Basic inference (only when requested/authorized)

After readiness passes, discover the separate inference endpoint and configured port (commonly 1025).
Use its reachable address or a separate tracked temporary port-forward using the discovered port. Never
POST inference to the management port. Confirm actual served model name and
supported API from native config/version. For the supported completions API,
send one controlled POST `/v1/completions` with `model`, a short `prompt`, small
`max_tokens` and `stream=false`. Preserve the exact chosen request, HTTP status,
parsed response shape and returned completion. Require HTTP success, no API
error, matching model identity where supplied, and an actual completion result;
an empty/error result or a models listing is not inference PASS. Use an explicit
user-provided protocol if different; do not guess endpoint support.

Read authentication from an existing secret reference/environment without
printing or persisting credentials. Missing auth blocks the request; it does
not authorize changing server security. Stop all owned port-forwards afterwards.
A failed assertion routes to [Motor diagnosis](../motor-diagnose/SKILL.md). Failure
itself grants no repair permission; retain repair scope already explicitly granted.

## Feature checks and partial state

For streaming, metrics/traces, auth or another selected feature, use
[motor-functional](../motor-functional/SKILL.md) with the current implementation's
assertions. Basic validation is not an exhaustive feature catalog. An unready
service can still be diagnosed; do not force inference solely to finish a table.
Carry the scope from an authorized deploy/repair task instead of asking again
for checks already included in that task. Connection-only remains connection-only.

## Results

Report connection, workloads, readiness, inference and temporary-resource cleanup
separately as `PASS`, `FAIL`, `BLOCKED` or `NOT RUN`, with commands, response
and task/artifact references. Mark inference NOT RUN for connection/readiness-only
requests. This proves only the selected basic assertions, never model accuracy,
performance, prefix-cache behavior, RAS or full Motor acceptance.

## Private Motor knowledge

For relevant prior experience, use [Motor private knowledge](../motor-knowledge/SKILL.md)
with `domain: motor`. Verify retrieved conditions against current evidence.
After a verified reusable milestone, follow its selected-evidence write workflow
and report local vs private-PR status separately. Knowledge failure does not
prevent live evidence collection. Do not bulk-import transcripts or publish
upstream as a side effect of this workflow.
