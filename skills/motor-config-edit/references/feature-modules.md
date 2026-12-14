# Composable feature modules

A feature is an independent JSON entry under references/features/. It maps stable
names/aliases to a supported handler, source evidence, prerequisites, conflicts,
hardware choices and runtime checks. The helper loads entries on each invocation;
removing an entry removes it from future selection, not from a running service.
Explicit disable changes a new candidate; it does not stop existing components.

Keep a small maintained mapping, not a second exhaustive Motor schema. Current
modules: mmc and prefix-cache. Add an entry for another feature only after reading
the current native implementation, documenting incompatible modes, and testing
its composition/conflicts. Simple flags use engine_flag; structural changes such
as MMC need a focused handler. No eval, dynamic imports or executable registry.

Existing user configurations can compose features independently of recipe search:

```bash
python3 <skill>/scripts/recipes.py compose \
  --motor-root <motor-checkout> --base-config <existing-native-config-dir> \
  --feature mmc --output <new-task-config-dir>
```

No vLLM-Ascend source is needed for compose. Existing model, namespace, image and
env remain unchanged unless an explicit site override is supplied. Enable/disable
both operate on a new copy. A removed registry entry blocks new selection; it
does not undo a running deployment. Use explicit disable while its mapping is
installed if you want to generate a configuration without that feature.

## MMC / MemCache pooling

Intent examples: MMC, mmc池化, memcache, MemCache池化. The current mapping supports
vLLM native P/D recipes. It preserves the existing MooncakeConnectorV1/V2 or
MooncakeHybridConnector and its role/port/options, wraps it with MultiConnector,
and adds one matching-role AscendStoreConnector with backend=memcache. The global
kv_cache_store_config uses the same backend. An existing different store backend,
unknown connector chain, wrong role or duplicate pool is a blocker.

Hardware modes and protocols are in mmc.json, backed by the selected Motor KV
store and MemCache documents. A2/A5 use inprocess; A3 permits inprocess or explicit
standalone. Actual 950 networking/backend versions need site verification; no
protocol value is chosen just from an ambiguous “池化” request.

```bash
# Add to the prepare arguments for a supported P/D model:
--feature mmc \
--feature-options '{"mmc":{"local_service_mode":"inprocess","dram_size":"1GB","protocol":"device_rdma"}}'
```

This is an explicit small allocation example for A2, not a universal production
size. Derive the per-worker/process memory budget from the target and role/device
count. A3 standalone allocates in the standalone conf and leaves the client at
0GB; inprocess does the reverse. No SSD or block-device setup is implied.

With capacity/protocol supplied, prepare stages both native conf files under
mmc/ and records their destinations under examples/deployer/startup/roles/
kv_store_backends/memcache/. Without these choices, it generates the connector
candidate but explicitly records unresolved feature setup. It never modifies
shared files or claims the feature ready.

Before dry-run/deploy, the Agent must use a task-owned native deployer tree with
these conf files at the recorded native destinations, or a supported current
native path whose distribution/mount behavior is verified. Reuse shared remote
artifact/patch tools. Do not add custom Motor config keys for this staging layer.
Verify deployment actually distributes these files, the selected image contains
matching backend libraries, and the configured capacity/protocol/NIC/address is
valid. If no isolated supported path exists, report BLOCKED rather than patching
shared templates. The native deployer creates the required pool service only
when the actual selected config/version supports it.

Feature acceptance needs generated kv-store resources, MetaService/LocalService
state, configured DRAM and a controlled caching/reuse observation with adequate
prompt shape and per-role evidence. Pod Ready or a connector field alone does
not establish a working pool. Extra inference/load stays within task scope.

Repeated enable is idempotent. --disable-feature mmc removes its store connector
and unwraps a recognized ordinary transfer chain, refusing custom MultiConnector
settings that would be lost. It removes the associated global memcache settings
from the candidate; it neither deletes storage nor alters an existing deployment.

## Prefix caching

--feature prefix-cache resolves conflicting negative/underscore spellings in
active vLLM engine sections and enables the flag; --disable-feature prefix-cache
writes the explicit negative flag. It preserves unrelated engine settings.
Confirm model/engine support and actual cache-hit behavior before claiming PASS.
This flag is independent from MMC; neither automatically enables the other.
