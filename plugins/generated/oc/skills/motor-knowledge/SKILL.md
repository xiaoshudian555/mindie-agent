---
name: motor-knowledge
description: "Search Motor private knowledge and distill verified Motor deployment, diagnosis and validation findings into the configured private repository. Use for Motor 知识库、查经验、经验沉淀. Historical transcript import is a separate explicit task."
---

# Motor private knowledge

Read and apply [shared unexpected-result handling](../motor-diagnose/references/unexpected-results.md) before execution.
Unexpected outcomes automatically continue to investigation unless the user
explicitly opts out; preserve existing scope and required cleanup.

Use the registered `motor` domain. Repository and authorization live in the
user's MindIE config, never in this public plugin or a model-supplied URL.
Read [the private workflow](references/private-workflow.md) before writing.

## Retrieve

Use the active MindIE MCP knowledge tools (`kb_query` / `kb_explain` in v0.2.0,
with `node_prefix: "motor"`; or legacy `knowledge_query` / `knowledge_explain`
with `domain: motor`) along with the goal or symptom and known applicability
conditions (for example `framework: motor`). Cite revisions and check against
current source and live evidence. No match and a failed feed are different
outcomes. Record feedback only for actual attempted reuse, keeping inconclusive
outcomes explicit.

No match permits investigation from current evidence. A hit is not an executable
runbook: verify version, topology, backend and observation conditions before use.
Record feedback only for actual attempted reuse, including inconclusive outcomes.
This applies equally to configuration, builds, functional/accuracy checks,
performance, scaling and reliability; never publish raw histories as a side effect.

## Distill

At a verified milestone, select only relevant evidence and prepare a foreground
`mindie-distill-decision/1` proposal using the installed runtime schema. Do not
start a second Agent or claim a software contract is a successful deployment.
Query related units first; revise a unit only after loading its full body.

The current host MCP may omit the native cwd required for a new scoped write
lease. Use the bundled bridge for Motor writes: it takes the host-exported chat
identity and actual cwd, checks the live private target, and calls the installed
shared `knowledge_distill` dispatcher. It does not grant consent or bypass scope.

```bash
python3 <this-skill>/scripts/knowledge.py distill < selected-evidence.json
```

The JSON file contains ordinary tool arguments, including `inputs`, `task_state`
and `proposal`. Never add internal identity fields. The bridge also accepts
`query`, `explain`, `sync` and `feedback` with the corresponding tool arguments.
Do not silently switch interfaces after an uncertain write: inspect its receipt.

A local `applied` result is not a GitHub write receipt. Report the private PR and
head commit only after checking actual remote state. New content becomes a
shared feed result after its private PR is merged into the configured read
branch and synchronized. Merge task-owned reviewed private PRs only when covered
by the user's current task; otherwise leave them for review.
Public upstream PRs always remain a separately authorized action.
