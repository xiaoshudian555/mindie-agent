# Shared Motor unexpected-result policy

Apply to every Motor skill, including configuration, builds, resource inventory,
knowledge operations, validation, benchmarks, lifecycle, scaling and reliability.
**Default: when an observed result differs from an established expectation,
preserve the evidence and continue investigation in the same task. Do not end
with a failure notice or ask whether to diagnose.** Skip investigation only when
the user explicitly opts out for that scope (for example “失败别定位” or “只要结果，
不要分析”). A request for a quick check, a failure status or missing tools is
not itself an opt-out. Respect a later stop/cancel instruction immediately.

## Establish and compare expectations

Use the user's requested outcome, current version's interface/feature contract,
selected test assertions, or a genuinely comparable confirmed baseline. Record
expected versus observed and the source of the expectation. Do not invent a
performance/accuracy threshold or define a root cause merely from an error word.
If an expectation is ambiguous, resolve available facts and ask only for the
material missing criterion; do not fabricate a failure or root cause.

Unexpected outcomes include nonzero exit/tool error, timeout or unknown external
effects, missing/invalid artifacts, a command that succeeds without achieving its
goal, ineffective config/package changes, incorrect response behavior, missed
agreed performance/accuracy targets, absent required cache reuse, incomplete
convergence/recovery, and failed cleanup. Exit 0 or HTTP 200 cannot override a
failed behavior assertion. This list is illustrative, not a trigger whitelist.

Planned negative-test rejection, the declared fault effect during a reliability
experiment, and convergence still within its agreed window are expected states.
Compare the test's actual assertion, recovery and deadline before escalating.
A valid result without a target/baseline is not a fabricated performance failure.
Ordinary exploratory no-match is not a broken system. If it prevents the requested
goal, establish and explain the actual limitation within the allowed sources;
do not launch an open-ended search to manufacture a result.

## Continue with evidence, not another permission gate

1. Preserve the first mismatch, exact command/request and result, UTC window,
   target/context/config/revision, original execution handle and artifact refs.
   Carry existing scope and authorization into investigation. An opt-out still
   requires an honest original result and any already-required cleanup, but no
   investigative expansion; ordinary result validation and reconciliation needed
   before an authorized write still apply. Record diagnosis as skipped by user
   instruction.
2. Reconcile an uncertain command against its original job and actual state;
   never resubmit it just to obtain a cleaner error. Fulfil already-authorized
   mandatory fault restoration and owned temporary-resource cleanup before an
   extended investigation when delaying them would prolong the fault/impact.
3. For unexplained execution, configuration, runtime or result-integrity issues,
   use [motor-diagnose](../SKILL.md). For a valid performance result missing an
   established target, use
   [motor-performance-analysis](../../motor-performance-analysis/SKILL.md).
   These are routes to investigation, not mutually exclusive fault categories;
   follow the actual owning layer and evidence when a symptom spans them.
4. Form competing explanations and run the smallest available discriminating
   checks within scope. Continue without asking “要不要定位”. A failed diagnostic
   check becomes evidence/missing access in this same investigation, not another
   recursive call or a reason to repeat a known-denied command. Preserve useful
   evidence even if the knowledge feed or one tool is unavailable.
5. Conclude only with an evidenced explanation, or when the remaining checks
   are concretely blocked by unavailable evidence/access, an unresolved user
   choice or an action outside authorization. State what was checked, the
   remaining hypotheses and the smallest next check; do not stop merely because
   the first collection command failed while independent checks remain possible.

Automatic investigation is read-only/analytical by default. It does not itself
authorize repairs, restarts, config edits, installs, extra load, profiler capture,
fault reinjection or publication. Execute such work only when already covered by
the user's task; ask for newly required scope at that point, not for permission
to begin diagnosis. Preserve target, privacy, two-repository recipe limits,
consent, project scope and transport constraints. Never bypass them to diagnose.

## Reporting and completion

Keep original action results separate from investigation results: a diagnosed
failure remains a failed original assertion until an authorized correction and
real verification prove otherwise. Report expected/observed, evidence, explanation
and confidence, unresolved facts, diagnosis outcome (explained, blocked, or
skipped by explicit user instruction), any authorized correction and verification,
and cleanup/restoration status. Root cause may remain unknown.

In suites, diagnose a case's unexpected result after required restoration;
continue an independent case only if its preconditions and safe restored state
hold. Do not postpone every diagnosis to a generic final failure summary. In an
active investigation continue this loop rather than entering another diagnose
instance. This is skill instruction orchestration; no background watcher or
runtime exception hook guarantees model compliance.
