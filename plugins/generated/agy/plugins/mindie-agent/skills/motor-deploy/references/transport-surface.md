# Host remote-dev transport surface (`agy`)

This host uses the `agy` MindIE Agent MCP tool surface (`mindie-agent`; exec: `remote_run_command` & `remote_manage_task`):

| Operation | Tool |
| --- | --- |
| Remote command execution (kubectl, HTTP, deploy.py) | `remote_run_command` |
| Background job status / output / stdin / cancellation | `remote_manage_task` (pass exact `TaskId`) |
| Remote file read / write / edit / patch / search | `remote_read_file`/`remote_write_file`/`remote_edit_file`/`remote_apply_patch`/`remote_find_by_name`/`remote_grep_search`/`remote_list_dir` |
| Ascend / Motor knowledge lookup | `kb_query` (`node_prefix: "motor"`), `kb_explain` |
| Host auth, probe, artifact transfer, cluster & diagnostics | `mindie-agent {host,probe,container,lease,diag,check,debug} ... --json` |

Keep returned job/session handles exact; check pending jobs before retrying; pass `confirm=true` only for explicitly authorized destructive actions.
