# Investigation guidance

These are starting points, not allowed categories or an exhaustive fault list.
A new symptom remains investigable. Load only evidence that can change a decision.

| Observation | Useful discriminating evidence |
| --- | --- |
| Deployment fails before Pods exist | CLI stderr/exit, config parsing, generated manifests, API response |
| Pending / image pull / mount failure | selected Pod events, actual node constraints, resource requests, registry/storage access |
| Process crash or hang | current/previous logs, process/stack evidence if already available, installed paths/revisions |
| Registration or topology fails to converge | expected vs observed roles/endpoints, Controller/Coordinator/NodeManager timelines |
| Readiness true but requests fail | exact sanitized request/response, Service route, request correlation to engine |
| Performance degrades | valid workload and comparable baseline, aligned metrics/traces; use motor-performance-analysis |
| Precision/recovery alarm | alarm producer and trigger semantics, sampling mode, affected request evidence, recovery decision |
| A change seems ineffective | intent → rendered resource → mounted config → effective process config/package |
| Only offline logs are supplied | origin/revision/time coverage, first failure, cross-component IDs and missing slices |

For a bad image value investigate configuration; for a valid image denied by a
registry investigate access; for a correct value lost during rendering inspect
the deployer. The stage hints at ownership but does not prove it.

Use bounded namespace/owner-scoped kubectl queries when relevant; expand to
cluster scope only for a discriminating reason and with available permissions.
A missing previous log, truncated preview or denied query means unavailable,
not absence of a fault. Recover full relevant artifacts without dumping secrets.

For slow requests separate client queueing, Motor selection/retries, engine
queue/prefill/decode and handoff. Do not sum uncorrelated timings. For recovery
termination distinguish intentional Controller action from the alarm's validity.
A killed process does not itself establish incorrect output.

Track observations separately from inferences. A useful loop is: candidate →
predicted observation → check → support/refute/unresolved → next candidate.
Stop when a causal chain supports the conclusion or available checks cannot
discriminate. A hypothesis may be recorded as such; it is never a root-cause PASS.
