# Host remote-dev transport surface (`canonical`)

This host uses the canonical MindIE Agent MCP tool surface (`mindie-agent`):

| Operation | Tool |
| --- | --- |
| Remote command execution (kubectl, HTTP, deploy.py) | `remote_bash` |
| Job status, incremental output, stdin, explicit cancellation | `remote_job` |
| Remote file read / write / edit / patch | `remote_read`, `remote_write`, `remote_edit`, `remote_apply_patch` |
| Remote search and directory listing | `remote_glob`, `remote_grep`, `remote_ls` |
| Ascend / Motor knowledge lookup | `kb_query`, `kb_explain` |
| Host auth, probe, artifact pull/push, cluster & diagnostics | `mindie-agent {host,probe,container,lease,diag,check,debug} ... --json` |

Keep returned job handles exact; check pending jobs before retrying; pass
`confirm=true` only for explicitly authorized destructive actions.
