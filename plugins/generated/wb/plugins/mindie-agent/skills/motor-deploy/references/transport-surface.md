# Host remote-dev transport surface (`claude_wb`)

This host uses the `claude_wb` MindIE Agent MCP tool surface (`mindie-agent`; exec: `remote_Bash` & `remote_Task`):

| Operation | Tool |
| --- | --- |
| Remote command execution (kubectl, HTTP, deploy.py) | `remote_Bash` |
| Background job status / output / stdin / cancellation | `remote_Task` |
| Remote file read / write / edit / patch / search | `remote_Read`/`remote_Write`/`remote_Edit`/`remote_ApplyPatch`/`remote_Glob`/`remote_Grep`/`remote_Ls` |
| Ascend / Motor knowledge lookup | `kb_query` (`node_prefix: "motor"`), `kb_explain` |
| Host auth, probe, artifact transfer, cluster & diagnostics | `mindie-agent {host,probe,container,lease,diag,check,debug} ... --json` |

Keep returned job/session handles exact; check pending jobs before retrying; pass `confirm=true` only for explicitly authorized destructive actions.
