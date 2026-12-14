# Fault experiment checks

Match injected effect to the claim: killing an engine process differs from
restarting its Pod; failing the active Coordinator differs from killing standby;
link isolation differs from stopping traffic at a client. Discover exact roles,
PIDs/Pod UIDs and device/link mapping; ambiguous identity blocks injection.

For process failure record old/new process identity and supervising policy.
For failover prove active/standby roles using endpoints/readiness and role logs,
then prove exactly the intended final roles and request behavior. A Pod Ready
flag or a single topology log is not sufficient.

For physical/network faults prove the selected link/device is not shared with
unrelated work. Inspect installed tools and capture complete pre-state. Have an
exact supported restoration command before mutation, reapply the original state
and read it back. Never guess an hccn_tool up/down syntax or mistake virtual
health checks for restored physical state. If restoration is not feasible with
available access, provide a plan and mark execution BLOCKED.

Derive bounded detection/convergence deadlines from actual lease/probe/fault
settings or the user's criterion. Capture transient states via trustworthy
alternate signals when too short to observe; do not repeat injection by default.
Clean up only observers/probes owned by this experiment and preserve raw evidence.
