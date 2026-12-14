# Host remote-dev transport surface (`codex`)

This host uses the `codex` MindIE Agent MCP tool surface (`mindie-agent`; exec: `remote_exec_command` & `remote_write_stdin`):

| Operation | Tool |
| --- | --- |
| Remote command execution (kubectl, HTTP, deploy.py) | `remote_exec_command` |
| Continue command / consume incremental output | `remote_write_stdin` (preserve exact returned handle type) |
| Remote file read / write / edit / patch / search | `remote_read`/`remote_write`/`remote_edit`/`remote_apply_patch`/`remote_glob`/`remote_grep`/`remote_ls` |
| Ascend / Motor knowledge lookup | `kb_query` (`node_prefix: "motor"`), `kb_explain` |
| Host auth, probe, artifact transfer, cluster & diagnostics | `mindie-agent {host,probe,container,lease,diag,check,debug} ... --json` |

Keep returned job/session handles exact; check pending jobs before retrying; pass `confirm=true` only for explicitly authorized destructive actions.
