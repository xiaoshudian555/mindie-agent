# Private Motor knowledge workflow

## Configuration and boundaries

The registered `motor` engine has its own community settings, consent authority,
admission store and Git feed. Keep its registration separate from the shipped
public domain catalog so runtime provisioning preserves the manual route.
Read and publication targets must select the same private repository and branch.
The bridge checks GitHub visibility before writes; the shared engine checks
saved consent, generation and authorized project roots. If the current cwd is
outside those roots, stop and report it rather than widening authorization.

The existing framework calls outbound permission `contribute`, including writes
to a private repository. `local-only` prevents all GitHub uploads, so it cannot
mean private GitHub publication. Keep the private consent separate from the
installation's public-domain consent. Do not enable global sharing, fault
reporting or raw transcript capture as part of a Motor write.

## Selected evidence and foreground proposal

Each `inputs` item declares `kind`, `outcome`, `source_locator`, `content`, and
`evidence_refs`; `repetitions` defaults to one. Supported source kinds include
`ecosystem_repo`, `authorized_transcript`, `run_manifest`, `experiment_ledger`,
`hardware_spec` and `ablation_receipt`. Preserve actual observed outcomes; do not
turn failed or still-running evidence into verified execution. Select at most
256 KiB of input. The engine redacts selected evidence and scans proposed units.

For the complete installed proposal schema, use the configured MindIE Python:

```bash
<mindie-python> -c 'import json; from mindie_knowledge.graded.distill import decision_schema; print(json.dumps(decision_schema(), ensure_ascii=False, indent=2))'
```

`proposal` uses `schema_version: mindie-distill-decision/1`, sorted unique source
kinds in `evidence_inputs`, `action: propose_graded_units`, `drop_reason: null`,
and `units`. Omit `session_digest`; the shared service binds it to the real host
session. Each unit supplies `operation`, `target_unit_id`, `target_tier`,
`category`, `evidence_strength`, `domain_path`, `frontmatter`, `markdown_body`.
The mirrored fields must agree. Use stable `unit-...` IDs and `motor/<topic>`
paths, bilingual keywords, minimal recorded conditions, and provenance bound to
one selected source. Omit optional source_digest if it would not match the
engine's sanitized evidence; never invent one. Use `software_contract` for
source-backed contracts, `single_observation` for one observed result. No L4
without the framework's required ablation evidence.

`task_state` describes the wider task independently of selected evidence:
`in_flight`, `verified_milestone`, or `completed`. A Stop event is not completion.
Return an explicit `noop` proposal when evidence is unverified or already covered.

## Receipts and publication

The existing outbox publishes to an internal PR in the configured private repo.
It does not merge that PR or publish to an upstream repo. Distinguish local
application, pending publication, submitted PR, merged content, and synchronized
feed. On `unknown`, inspect/reconcile the existing batch before any retry; never
replay solely because a timeout occurred. Attach private evidence only to private
artifacts, never to tracked plugin files.

## Historical sources (not enabled)

Existing Agent records can supply future selected evidence, but are not all
verified knowledge. Inventory formats and scopes first, then select Motor
sessions, redact, deduplicate, preserve corrections and provenance, and distill
small resumable batches. Do not scan or import chat history during ordinary
Motor execution. Raw historical transcript publication needs its own explicit
scope and approval.
