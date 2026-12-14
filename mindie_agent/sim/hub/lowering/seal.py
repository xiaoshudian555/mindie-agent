# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Execution envelope and superkernel region sealing for lowered physical kernel plans.

[Role] Seal placement, capacity, runner transfers, request views, die physics, and superkernel phases.
[Invariants] Sealed envelopes carry deterministic digests and verified port/capacity bindings.
[Timeouts & Locks] Synchronous in-memory sealing with no locks.
[Side-Effect Policy] Reads bundled primitives/hardware metadata and returns immutable sealed records.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from math import ceil, isfinite
from typing import Literal

from mindie_agent.sim.hub.abi_resolver import (
    DCCI_AFTER_KERNEL_END,
    SUPERKERNEL_FAMILY,
    SuperKernelAbiBinding,
    superkernel_capability_gap,
    superkernel_dcci_floor,
)
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    ResolvedHardwareEnv,
    ValidatedDomainId,
)
from mindie_agent.sim.ir.domain_types import HostDmaRateEntry, ResourceKey
from mindie_agent.sim.ir.hub_contracts import canonical_sha256
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph, LogicalNodeKey
from mindie_agent.sim.ir.op_enums import parse_execution_phase
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalKernelPlan,
    ReplayBurstPenalty,
    ReplayPhysicsRecord,
    ReplayPrefixIdentity,
    ReplayRequestView,
    ReplayScopeSpec,
    ReplaySsmBoundary,
    ReplayStars,
    SealedCapacityState,
    SealedDiePhysics,
    SealedExecutionEnvelope,
    SealedPlacementPhysics,
    SealedPrimitiveSupply,
    SealedRegionProgram,
    SealedRunnerSchedule,
    SealedRunnerTransfers,
    executable_port_bindings,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.collectives.ports import (
    host_dma_resources_for_dies,
    host_transfer_demand,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    RunnerTransfers,
    requires_pre_replay_sync,
    submission_policy_for,
)
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.primitives.loader import load_primitives
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_devices
from mindie_agent.sim.schema.device_input import MemoryAccessSpec, StarsSpec
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.json_wire import encode_json
from mindie_agent.sim.schema.workload import RecoverSsmBoundary, RequestView

from .types import _abi_dtype, _declared_abi_layout


@dataclass(frozen=True, slots=True)
class SuperKernelTransaction:
    """An HBM transaction accounted for by a phase delivery counter."""

    transaction_id: str
    direction: Literal["read", "write"]
    bytes: int
    producer: LogicalNodeKey
    consumers: tuple[LogicalNodeKey, ...]
    version: int
    coherence_domain: ValidatedDomainId


@dataclass(frozen=True, slots=True, kw_only=True)
class SealedSuperKernelProgram(SealedRegionProgram):
    """Serial compiler phases with the ABI and post-kernel cache effect sealed in."""

    abi: SuperKernelAbiBinding
    dcci_writeback_bytes: Slot[int]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = SealedRegionProgram.canonical_fields(self, encode)
        fields.update(abi=encode(self.abi), dcci_writeback_bytes=encode(self.dcci_writeback_bytes))
        return fields


def _superkernel_traffic(
    phases: tuple[LeafExecutionProgram, ...], transactions: Mapping[str, SuperKernelTransaction],
) -> frozenset[str]:
    delivered: defaultdict[str, float] = defaultdict(float)
    for phase in phases:
        for stage, count in phase.stage_runs():
            amounts: defaultdict[str, float] = defaultdict(float)
            for term in stage.deliveries:
                if (tx := transactions.get(term.counter_id)) is not None:
                    if term.amount <= 0 or not isfinite(term.amount):
                        raise ModelingError(f"superkernel_invalid_delivery:{term.counter_id}")
                    delivered[term.counter_id] += term.amount * count
                    amounts[tx.direction] += term.amount
            for direction, raw in (("read", stage.work.hbm_read_bytes), ("write", stage.work.hbm_write_bytes)):
                actual = (
                    sum(access.dram_service_bytes for access in stage.hbm_accesses if access.direction == direction)
                    if stage.hbm_accesses else raw
                )
                if actual != amounts[direction]:
                    raise ModelingError(
                        f"superkernel_unbound_hbm_transaction:{phase.occurrence_key}:{stage.stage_id}:{direction}"
                    )
    for tx_id, amount in delivered.items():
        if amount != transactions[tx_id].bytes:
            raise ModelingError(f"superkernel_transaction_bytes_mismatch:{tx_id}")
    return frozenset(delivered)


def _superkernel_elimination_peak(
    op: PhysicalKernelOp, abi: SuperKernelAbiBinding, hw: ResolvedHardwareEnv,
    phases: tuple[LeafExecutionProgram, ...], unfused: tuple[LeafExecutionProgram, ...],
    transactions: tuple[SuperKernelTransaction, ...],
) -> int:
    witnesses = abi.region.eliminations
    peak = max(phase.memory_delta.l2_working_set_bytes for phase in phases)
    if not witnesses and not unfused and not transactions:
        return peak
    if tuple(phase.occurrence_key for phase in unfused) != tuple(phase.occurrence_key for phase in phases):
        raise ModelingError("superkernel_unfused_phase_identity_mismatch")
    by_id = {tx.transaction_id: tx for tx in transactions}
    if len(by_id) != len(transactions):
        raise ModelingError("superkernel_duplicate_transaction_id")
    old = _superkernel_traffic(unfused, by_id)
    new = _superkernel_traffic(phases, by_id)
    if old - new != {witness.transaction_id for witness in witnesses} or old | new != by_id.keys():
        raise ModelingError("superkernel_elimination_inventory_mismatch")
    arch = hw.microarch.value
    capacity = int(arch.l2_bytes * arch.l2_effective_fraction)
    position = {member: index for index, member in enumerate(abi.region.members)}
    reservations = [phase.memory_delta.l2_working_set_bytes for phase in phases]
    l2_demand = [sum(stage.work.l2_bytes * count for stage, count in phase.stage_runs()) for phase in phases]
    resident_deliveries: list[defaultdict[str, float]] = []
    for phase in phases:
        delivery: defaultdict[str, float] = defaultdict(float)
        for stage, count in phase.stage_runs():
            for term in stage.deliveries:
                delivery[term.counter_id] += term.amount * count
        resident_deliveries.append(delivery)
    residences: set[str] = set()
    for witness in witnesses:
        tx = by_id[witness.transaction_id]
        producer = position.get(tx.producer, -1)
        consumers = tuple(position.get(member, -1) for member in tx.consumers)
        if (
            not consumers or producer < 0 or min(consumers) <= producer
            or witness.producer.value_or((-1, "")) != tx.producer or witness.consumers != tx.consumers
            or witness.version != tx.version or witness.bytes != tx.bytes
            or not witness.coherence_domain.present or witness.coherence_domain.value != tx.coherence_domain
            or tx.coherence_domain.value != f"die:{op.occurrence_key[2]}:l2"
        ):
            raise ModelingError(f"superkernel_elimination_identity_mismatch:{tx.transaction_id}")
        if (
            witness.life_lo > producer or not max(consumers) <= witness.life_hi < len(phases)
            or witness.capacity_bytes > capacity or witness.replacement_residence_id in residences
            or witness.replacement_residence_id in by_id
        ):
            raise ModelingError(f"superkernel_elimination_residence_mismatch:{tx.transaction_id}")
        residences.add(witness.replacement_residence_id)
        for index in (producer, *consumers):
            l2_demand[index] -= witness.bytes
            if l2_demand[index] < 0:
                raise ModelingError(f"superkernel_replacement_l2_service_required:{tx.transaction_id}")
            if resident_deliveries[index][witness.replacement_residence_id] != witness.bytes:
                raise ModelingError(f"superkernel_replacement_delivery_mismatch:{tx.transaction_id}")
        for index in range(witness.life_lo, witness.life_hi + 1):
            reservations[index] += witness.bytes
    peak = max(reservations)
    if peak > capacity:
        raise ModelingError(f"superkernel_simultaneous_l2_capacity_exceeded:{peak}:{capacity}")
    return peak


def _superkernel_dcci_phase(
    op: PhysicalKernelOp, last: LeafExecutionProgram, writeback_bytes: int, floor_ms: float,
) -> LeafExecutionProgram:
    work = ResourceWorkTerms(l2_bytes=writeback_bytes, hbm_write_bytes=writeback_bytes)
    return LeafExecutionProgram(
        op.occurrence_key, op.family, op.abi_binding.implementation_id, "dag", work,
        replace(
            last.lineage, occurrence_key=op.occurrence_key, family=op.family,
            implementation_id=op.abi_binding.implementation_id, aclnn_symbol=op.abi_binding.aclnn_symbol,
            source_logical_ids=op.source_logical_ids,
        ),
        StreamOverlapContract(op.stream_id, last.stream_overlap.stream_domain),
        stages=(LeafStageSpec(DCCI_AFTER_KERNEL_END, work=work, latency_ms=floor_ms, keep_empty=True),),
    )


def _superkernel_ports_match(signatures: tuple[OperandPortSig, ...], ports: tuple[TensorPortContract, ...]) -> bool:
    return len(signatures) == len(ports) and all(
        (sig.role, sig.dtype, sig.shape, sig.layout) == (
            port.port_name, _abi_dtype(port.dtype), port.logical_shape, _declared_abi_layout(port.storage_format),
        )
        for sig, port in zip(signatures, ports, strict=True)
    )


def seal_superkernel_region(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, phases: tuple[LeafExecutionProgram, ...], *,
    unfused: tuple[LeafExecutionProgram, ...] = (), transactions: tuple[SuperKernelTransaction, ...] = (),
    dcci_writeback_bytes: Slot[int] = EMPTY_SLOT, phase_handoffs_ms: Slot[tuple[float, ...]] = EMPTY_SLOT,
) -> SealedSuperKernelProgram:
    """Seal compiler-supplied physical phases for an already contracted occurrence."""
    abi = op.abi_binding
    if not isinstance(abi, SuperKernelAbiBinding) or op.family != SUPERKERNEL_FAMILY:
        superkernel_capability_gap(op.family, "superkernel_verified_abi_required", entry="phase_lowering")
    if (
        abi.query.soc_arch != hw.soc_arch or abi.query.sku_id.lower() != hw.canonical_sku.lower()
        or not _superkernel_ports_match(abi.query.operands, op.input_ports)
        or not _superkernel_ports_match(abi.query.outputs, op.output_ports)
        or len(op.inputs) != len(op.input_ports) or len(op.outputs) != len(op.output_ports)
    ):
        raise ModelingError("superkernel_phase_abi_binding_mismatch")
    replica, stage, die, _ = op.occurrence_key
    members = tuple((phase.occurrence_key[0], phase.occurrence_key[3]) for phase in phases)
    if (
        not phases or members != abi.region.members
        or tuple(member[1] for member in members) != op.source_logical_ids
        or any(
            phase.occurrence_key[1] != stage or phase.occurrence_key[2] != die
            or phase.occurrence_key[0] != replica or phase.execution_kind == "native_peer"
            for phase in phases
        )
    ):
        raise ModelingError("superkernel_phase_membership_mismatch")
    if any(phase.stream_overlap.wait_events or phase.stream_overlap.signal_events for phase in phases):
        raise ModelingError("superkernel_phase_stream_events_require_region_boundary_binding")
    has_cube = any(phase.total_work.total_aic_flops > 0 for phase in phases)
    has_vector = any(phase.total_work.total_aiv_ops > 0 for phase in phases)
    if has_cube != (abi.core_type == "MIX_AIC") or not has_vector:
        raise ModelingError(f"superkernel_phase_core_mismatch:{abi.core_type}")
    floor_ms = superkernel_dcci_floor(hw, abi.aclnn_symbol, abi.core_type, dcci_enabled=abi.dcci_enabled)
    if abi.dcci_enabled:
        capacity = hw.microarch.value.l2_bytes
        if (
            not dcci_writeback_bytes.present or type(dcci_writeback_bytes.value) is not int
            or not 0 <= dcci_writeback_bytes.value <= capacity
        ):
            superkernel_capability_gap(
                DCCI_AFTER_KERNEL_END, "superkernel_dcci_writeback_evidence_required",
                entry="phase_lowering",
            )
    elif dcci_writeback_bytes.present:
        raise ModelingError("superkernel_unexpected_dcci_writeback")
    l2_peak = _superkernel_elimination_peak(op, abi, hw, phases, unfused, transactions)
    if l2_peak > hw.microarch.value.l2_bytes * hw.microarch.value.l2_effective_fraction:
        raise ModelingError(f"superkernel_simultaneous_l2_capacity_exceeded:{l2_peak}")
    if phase_handoffs_ms.present and len(phase_handoffs_ms.value) != len(phases):
        raise ModelingError("superkernel_handoff_phase_count_mismatch")
    if abi.dcci_enabled:
        phases = (*phases, _superkernel_dcci_phase(op, phases[-1], dcci_writeback_bytes.value, floor_ms))
        if phase_handoffs_ms.present:
            phase_handoffs_ms = Slot.of((*phase_handoffs_ms.value, 0.0))
    return SealedSuperKernelProgram(
        phases, handoff_ms=0.0, phase_handoffs_ms=phase_handoffs_ms,
        memory_delta=MemoryFootprintDelta(l2_working_set_bytes=l2_peak),
        abi=abi, dcci_writeback_bytes=dcci_writeback_bytes,
    )


def _seal_memory_access(access: MemoryAccessSpec) -> ReplayPhysicsRecord:
    return ReplayPhysicsRecord(
        sector_bytes=access.sector_bytes,
        burst_turn_penalty=tuple(
            ReplayBurstPenalty(
                row.domain, row.min_stride_bytes, row.max_stride_bytes, row.penalty_bytes, row.evidence_id,
            )
            for row in access.burst_turn_penalty
        ),
        l2_line_bytes=access.l2_line_bytes,
        l2_sector_bytes=access.l2_sector_bytes,
        hbm_burst_granule_bytes=access.hbm_burst_granule_bytes,
        hbm_scatter_row_open_bytes=access.hbm_scatter_row_open_bytes,
    )


def _seal_stars(stars: StarsSpec) -> ReplayStars:
    return ReplayStars(
        queue_scope=stars.queue_scope,
        queue_depth=stars.queue_depth,
        lanes=stars.lanes,
        issue_interval_us=stars.issue_interval_us,
        first_issue_us=stars.first_issue_us,
        release_policy=stars.release_policy,
        evidence_id=stars.evidence_id,
    )


def _seal_ssm_boundary(boundary: RecoverSsmBoundary) -> ReplaySsmBoundary:
    return ReplaySsmBoundary(
        null_block_id=boundary.null_block_id,
        source_state_idx=boundary.source_state_idx.entries,
        final_state_idx=boundary.final_state_idx,
        boundary_state_idx=boundary.boundary_state_idx,
        boundary_tokens=boundary.boundary_tokens,
    )


def seal_request_view(view: RequestView) -> ReplayRequestView:
    """Project the admitted request into its architecture-neutral replay record."""
    return ReplayRequestView(
        request_id=view.request_id,
        q_len=view.q_len,
        context=view.context,
        samples=view.samples,
        phase=parse_execution_phase(view.phase),
        prefix_tokens=view.prefix_tokens,
        priority=view.priority,
        padding=view.padding,
        semantic_phase=parse_execution_phase(view.semantic_phase) if view.semantic_phase else "",
        execution_mode=view.execution_mode,
        media_encoded=view.media_encoded,
        draft_verify=view.draft_verify,
        draft_prepare=view.draft_prepare,
        draft_proposal_tokens=view.draft_proposal_tokens,
        draft_accepted_tokens=view.draft_accepted_tokens,
        draft_advanced_tokens=view.draft_advanced_tokens,
        prompt_tokens=view.prompt_tokens,
        global_q_len=view.global_q_len,
        query_ranges=view.query_ranges,
        prefix_identity=ReplayPrefixIdentity(view.prefix_identity.cache_key, view.prefix_identity.generation),
        padded_q_len=view.padded_q_len,
        padded_seq_len=view.padded_seq_len,
        state_version=view.state_version,
        state_slot=view.state_slot,
        state_generation=view.state_generation,
        previous_state_publication=view.previous_state_publication,
        next_draft_proposal_tokens=view.next_draft_proposal_tokens,
        mamba_block_table=view.mamba_block_table,
        recover_ssm_boundary=view.recover_ssm_boundary.map(_seal_ssm_boundary),
        draft_acceptance_resolved=view.draft_acceptance_resolved,
    )


def seal_die_physics(devices: tuple[Device, ...]) -> tuple[SealedDiePhysics, ...]:
    service_classes: dict[tuple[Hashable, ...], int] = {}
    result = []
    for device in devices:
        service_class = service_classes.setdefault(device.resource_signature, len(service_classes))
        _, datapath = datapath_for_devices((device,))
        hierarchy = device.physical_mechanisms.memory_hierarchy
        result.append(SealedDiePhysics(
            device.rank, device.node, device.package, service_class, str(datapath.arch_id),
            int(hierarchy.l2_capacity_bytes * hierarchy.l2_effective_fraction),
            datapath.memory_access.map(_seal_memory_access), datapath.stars_spec.map(_seal_stars),
        ))
    return tuple(result)


def seal_execution(
    plan: PhysicalKernelPlan, graph: LogicalModelGraph, case: Case,
    views: Mapping[int, tuple[RequestView, ...]], *,
    scope: Literal["model", "body", "subgraph"], primitive_table: Slot[PrimitiveTable] = EMPTY_SLOT,
    logical_boundary: tuple[str, tuple[tuple[int, str], ...]] | None = None,
) -> SealedExecutionEnvelope:
    """Resolve fixed placement, submission and capacity before entering replay."""
    hardware = plan.hardware_env
    machine, runtime = case.machine, case.runtime
    parallel = runtime.parallel
    topology = Topology(machine, parallel)
    query = max(
        (sum(view.logical_q_len + view.draft_proposal_tokens for view in requests) for requests in views.values()),
        default=0,
    )
    memory = Memory(case, workspace_tokens=max(1, query))
    baseline = memory.resident_memory_ledger(graph, plan, views, scheduled_by_die={})
    block_tokens = graph.checkpoint_quant.cache_state_abi.kv_block_size_tokens
    pool_blocks = max(
        (sum(ceil((view.context + view.q_len) / block_tokens) for view in requests if not view.padding)
         for requests in views.values()),
        default=0,
    )
    bottleneck = baseline.bottleneck_die
    kv_bytes = sum(
        plane.allocated_hbm_bytes for plane in bottleneck.state_planes.planes
        if plane.plane in {"gqa_kv", "mla_latent", "index_k"}
    )
    submission = submission_policy_for(runtime.submission)
    runner_io = runtime.model_runner_v2 and not submission.device_only
    transfers = []
    if runner_io:
        for replica, requests in sorted(views.items()):
            if requests and all(view.phase == "decode" for view in requests):
                transfer = RunnerTransfers.for_decode(runtime, requests)
                transfers.append((replica, SealedRunnerTransfers(
                    transfer.index_bytes, transfer.query_offsets_bytes, transfer.logits_offsets_bytes, transfer.state_bytes,
                )))
    host_rates = tuple(
        HostDmaRateEntry(ResourceKey(resource.name), resource.rate)
        for resource in host_dma_resources_for_dies(machine, machine.dies)
    ) if transfers else ()
    host_paths = tuple(
        (die.rank, tuple(host_transfer_demand(machine, die, "h2d", 1)),
         tuple(host_transfer_demand(machine, die, "d2h", 1)))
        for die in machine.dies
    ) if transfers else ()
    capture: Literal["aclgraph_full", "aclgraph_piecewise", "eager"] = (
        "aclgraph_full" if runtime.graph_capture_mode == "full" else (
            "aclgraph_piecewise" if runtime.graph_capture_mode == "piecewise" else "eager"
        )
    )
    primitive = hardware.primitive_binding
    table = primitive_table.value if primitive_table.present else None
    if primitive.mode == "bundled" and table is None:
        table = load_primitives(hardware.canonical_sku)
    if primitive.mode == "disabled":
        table = None
    if logical_boundary is None:
        payload_sha256 = graph.graph_payload_sha256
        logical_roots = (
            graph.boundary_roots if graph.nodes_by_rank or not plan.replay_context.present
            else plan.replay_context.value.logical_op_ids
        )
    else:
        payload_sha256, logical_roots = logical_boundary
    return SealedExecutionEnvelope(
        ReplayScopeSpec(step_scope=scope),
        SealedPlacementPhysics(
            hardware.env_sha256, len(machine.dies), sum(die.hbm_bytes for die in machine.dies),
            canonical_sha256(hardware.fabric), seal_die_physics(machine.dies),
            tuple(
                ((replica, stage), topology.ranks(replica, stage))
                for replica in range(parallel.external_dp * parallel.dp) for stage in range(parallel.pp)
            ),
            len({die.rank // hardware.die_count_per_node for die in machine.dies}), host_rates, host_paths,
        ),
        SealedRunnerSchedule(
            capture, "device_only" if submission.device_only else "framework",
            len({op.stream_id for _, kernels in plan.kernels_by_rank for op in kernels}),
            submission, runner_io, tuple(transfers),
            requires_pre_replay_sync(runtime, "aclgraph_full", draft=False),
            requires_pre_replay_sync(runtime, "aclgraph_full", draft=True),
        ),
        SealedCapacityState(
            runtime.gpu_memory_utilization, pool_blocks if kv_bytes else 0,
            ceil(kv_bytes / pool_blocks) if pool_blocks else 0,
            bottleneck.weights.resident_hbm_total_bytes, Slot.of(baseline),
        ),
        SealedPrimitiveSupply(
            table.envelope_sha256 if table is not None else primitive.manifest_sha256,
            canonical_sha256(table.provenance.to_dict()) if table is not None else primitive.manifest_sha256,
            len(primitive.bands), encode_json(table.to_envelope_dict()) if table is not None else "",
        ),
        canonical_sha256(tuple(sorted({
            (op.family, op.abi_binding.implementation_id)
            for _, kernels in plan.kernels_by_rank for op in kernels
        }))),
        logical_roots=logical_roots,
        logical_graph_payload_sha256=payload_sha256,
        subgraph_demand_sha256=plan.subgraph_demand.value.ledger_sha256 if plan.subgraph_demand.present else "",
        pre_contraction_demand_sha256=(
            plan.pre_contraction_demand.value.ledger_sha256 if plan.pre_contraction_demand.present else ""
        ),
    ).with_port_bindings(plan.logical_graph_sha256, executable_port_bindings(plan.kernels_by_rank))
