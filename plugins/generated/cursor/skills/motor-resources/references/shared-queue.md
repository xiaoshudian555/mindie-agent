# Shared environment queue: automatic connection

For explicit booking, use bundled `scripts/resource_queue.py`. It defaults to
this fork's smoke portal. No repository checkout, manual token, CA file or
shell environment setup is needed. The client contains the selected portal's
PUBLIC certificate; it validates TLS and never downloads unverified trust.

```bash
python3 <skill>/scripts/resource_queue.py status --session-id <actual-agent-session>
```

If exit code is 4, show only `verification_uri`, `user_code` and expiry to the
user. Ask them to open that link, log into their own portal account if needed,
compare the code and click “确认此 Agent 代表我”. Never approve on their behalf or
use somebody else's browser session. After they confirm, rerun the original
command with its original idempotency key; optionally use `connect --wait 45`
while waiting. A timeout is not approval. If status is requested only, connecting
does not authorize a booking submission.

The backend checks permanent/temporary owner whitelist. For a new member, an
administrator adds the account/contact and shares its bound registration invite.
Being named in a whitelist is not a substitute for browser identity verification.
Missing/expired/disabled whitelist access requires administrator coordination;
never switch owners or bypass it. Removing or changing a whitelist entry revokes
previous Agent grants. Re-enabling requires a fresh browser confirmation.

Approved access and rotating renewal credentials are saved automatically in an
owner-only local per-portal directory under the platform user data location
(`~/.local/share/mindie-agent/resource-queue/` on POSIX, `LOCALAPPDATA` on Windows).
They are never printed. Later operations renew a one-hour access token before
expiry. Renewal lasts at most 30 days since last renewal and is capped by the
temporary whitelist deadline. A long-unused/revoked connection needs confirmation
again. Do not read or copy private state into model context or knowledge storage.

```bash
python3 <skill>/scripts/resource_queue.py submit --purpose "Motor smoke validation" \
  --minutes 60 --namespace <selected-business-namespace> \
  --session-id <actual-agent-session> --idempotency-key <stable-operation-id>
python3 <skill>/scripts/resource_queue.py claim --request-id <id> --handoff-confirmed \
  --session-id <actual-agent-session>
python3 <skill>/scripts/resource_queue.py end --request-id <id> \
  --note "My work stopped; awaiting handoff" --session-id <actual-agent-session>
python3 <skill>/scripts/resource_queue.py cancel --request-id <queued-id> \
  --session-id <actual-agent-session>
```

Actions have distinct scope. Claim needs actual handoff confirmation; never add
the flag automatically. Attribution derives from the authenticated human owner;
label and actual chat/session identify the Agent. Credentials cannot invoke web
administrator powers. Ending requests handoff, not workload deletion. A web
administrator confirms release. No idle sample, disconnect, expiry or revoked
owner automatically clears an environment holder.

On an uncertain write, inspect the original request/state before retrying; retain
its idempotency key. Credential renewal rotates secrets, so a lost renewal reply
may require fresh confirmation. Do not retry writes with new identities.

Legacy `MOTOR_QUEUE_URL`, `MOTOR_QUEUE_TOKEN_FILE`, `MOTOR_QUEUE_CA_FILE` remain
supported for explicitly configured deployments. The bundled certificate is only
used for the bundled origin. Other origins need system-trusted HTTPS or an
explicit CA. Never disable TLS checking or silently accept a changed certificate.
