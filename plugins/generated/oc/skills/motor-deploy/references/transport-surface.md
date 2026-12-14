# Host remote-dev transport surface (`canonical`)

This host uses the `canonical` MindIE Agent MCP tool surface (`mindie-agent`; exec: `remote_bash` & `remote_job`):

| Operation | Tool |
| --- | --- |
| Remote command execution (kubectl, HTTP, deploy.py) | `remote_bash` |
| Job status, incremental output, stdin, explicit cancellation | `remote_job` |
| Remote file read / write / edit / patch / search | `remote_read`/`remote_write`/`remote_edit`/`remote_apply_patch`/`remote_glob`/`remote_grep`/`remote_ls` |
| Ascend / Motor knowledge lookup | `kb_query` (`node_prefix: "motor"`), `kb_explain` |
| Host auth, probe, artifact transfer, cluster & diagnostics | `mindie-agent {host,probe,container,lease,diag,check,debug} ... --json` |

Keep returned job/session handles exact; check pending jobs before retrying; pass `confirm=true` only for explicitly authorized destructive actions.
