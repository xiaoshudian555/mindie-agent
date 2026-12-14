# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Device companion expansion, persistent buffer aggregation, and rank template reuse for hub lowering.

[Role] Synthesize RoPE precompute and AICPU communication companion kernels, aggregate persistent buffers,
       and rebind equivalent replica kernel plans across ranks.
[Invariants] Companion expansion preserves parent control lineage; rank reuse verifies strict structural identity.
[Timeouts & Locks] Pure synchronous graph projections with no locks.
[Side-Effect Policy] Returns immutable PhysicalKernelOp, PersistentBufferSpec, and StreamOverlapContract records.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil, prod

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.graph_rewrite import affine_parent_id
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import (
    StreamEventHandle,
    StreamOverlapContract,
    StreamWaitHandle,
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_specs import (
    ROTARY_COEFFICIENT_PORTS,
    AicpuCommKernelSpec,
    CollectiveKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics
from mindie_agent.sim.ir.physical_plan import (
    PersistentBufferSpec,
    PhysicalKernelOp,
    PhysicalTensorLayout,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    resolve_aicpu_kernel_expansion,
)
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.schema.abi import resolve_l1_backend_kind
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.step import RankOps
from mindie_agent.sim.schema.workload import RequestView

from .affine import _communication_group, _RankInputs
from .physical_inputs import _persistent_port_role
from .types import (
    _SPLIT_QKV_ROPE_SIMT,
    _SPLIT_QKV_SHARED_ABI,
    ROPE_PRECOMPUTE_SYMBOL,
    _same_rank_operator,
    _same_rank_value,
)


def companion_parent_id(op: PhysicalKernelOp) -> str:
    """Resolve the source call that owns a device companion's capture declaration."""
    if op.family == "aicpu_comm":
        return op.occurrence_key[-1].removesuffix(".aicpu_comm")
    if op.abi_binding.aclnn_symbol == ROPE_PRECOMPUTE_SYMBOL:
        return op.occurrence_key[-1].removesuffix(".rope_precompute")
    return affine_parent_id(op)


def _uses_1d_text_rope(model: ModelSpec) -> bool:
    facts = dict(model.catalog_facts)
    rope = facts.get("rope_parameters")
    return not (
        model.vision.present or facts.get("gemma4_v_norm")
        or facts.get("mrope_section") or "mrope_interleaved" in facts
        or (isinstance(rope, Mapping) and (rope.get("mrope_section") or "mrope_interleaved" in rope))
        or model.attention == "gdn" or any(
            layer.attention == "gdn" or layer.q_output_gate
            for layer in model.layer_plans
        )
    )


def _kernel_companions(
    kernel: PhysicalKernelOp, hw: ResolvedHardwareEnv, *, uses_1d_text_rope: bool,
) -> Iterator[PhysicalKernelOp]:
    replica, stage, rank, op_id = kernel.occurrence_key
    abi, spec = kernel.abi_binding, kernel.spec
    semantics = kernel.semantics.value if kernel.semantics.present else None
    is_mrope = isinstance(semantics, RotaryPositionalSemantics) and (
        semantics.rope_variant == "mrope_3d" or len(semantics.section_dims) > 1
    )
    is_simt = abi.aclnn_symbol == _SPLIT_QKV_ROPE_SIMT or (
        abi.aclnn_symbol == _SPLIT_QKV_SHARED_ABI and kernel.capture_mode != "eager"
        and isinstance(spec, VectorNormKernelSpec) and spec.variant == "split_qkv_rmsnorm_rope"
    )
    if hw.soc_arch == "A5" and uses_1d_text_rope and is_simt and not is_mrope and isinstance(spec, VectorNormKernelSpec):
        existing = next((port for port in kernel.input_ports if port.port_name in ROTARY_COEFFICIENT_PORTS), None)
        rotary = spec.rotary.value if spec.rotary.present else None
        query = next((port for port in kernel.output_ports if port.port_name in {"query", "out_q"}), None)
        width = rotary.rotary_dim if rotary is not None else spec.head_dim or (
            query.logical_shape[-1] if query is not None else spec.width
        )
        query_rows = prod(query.physical_shape) // rotary.head_dim if query is not None and rotary is not None else spec.rows
        shape = existing.physical_shape if existing is not None else (query_rows, width)
        dtype = existing.dtype if existing is not None else spec.input_dtype
        dtype_code = parse_dtype_code(dtype)
        size = ceil(prod(shape) * dtype_bytes(dtype))
        buffer = f"r{rank}:rope_coefficients"
        companion_id = f"{op_id}.rope_precompute"
        output_layout = PhysicalTensorLayout(f"{companion_id}.cos_sin_table", shape, shape, "ND", dtype_code, size, size)
        output_port = TensorPortContract("cos_sin_table", "ND", dtype_code, shape, shape, size, size)
        yield PhysicalKernelOp(
            (replica, stage, rank, companion_id), (), "vector",
            ResolvedAbiCapability(
                cann_symbols.Cast, ROPE_PRECOMPUTE_SYMBOL, True, EMPTY_SLOT, "triton", abi.binding_origin,
                EMPTY_SLOT, upstream_source_ref=abi.upstream_source_ref,
                abi_verification_basis=(
                    "theoretical_hardware_envelope" if abi.binding_origin == "ideal_hardware_primitive"
                    else "caller_unverified"
                ),
                l1_backend=resolve_l1_backend_kind("triton"),
            ),
            (PhysicalTensorLayout(buffer, shape, shape, "ND", dtype_code, size, size),), (output_layout,),
            VectorNormKernelSpec(variant="rope_precompute", input_dtype=dtype, output_dtype=dtype),
            0, EMPTY_SLOT, kernel.stream_id, kernel.capture_mode, (), kernel.control_deps,
            (TensorPortContract(
                "cos_sin_table", "ND", dtype_code, shape, shape, size, size,
                producer_op_id=buffer, producer_port_name="cos_sin_table",
            ),),
            (output_port,),
            capture_eligibility=kernel.capture_eligibility,
            semantics=kernel.semantics, logical_attrs=kernel.logical_attrs,
        )
        # The fused leaf already charges coefficient traffic. Precompute carries
        # the resident operand and shares the capture group's replay launch.
        kernel = replace(kernel, control_deps=(*kernel.control_deps, companion_id))
    expansion = resolve_aicpu_kernel_expansion(kernel, hw)
    if (
        expansion.companion_kernel and isinstance(spec, CollectiveKernelSpec)
        and kernel.hccl_group.present and expansion.mode and expansion.collective
    ):
        group = kernel.hccl_group.value
        companion_id = f"{op_id}.aicpu_comm"
        if kernel.stream_overlap.present:
            overlap = kernel.stream_overlap.value
            kernel_waits = tuple(w for w in overlap.wait_events if not w.wait_stage)
            stage_waits = tuple(w for w in overlap.wait_events if w.wait_stage)
            companion_overlap: Slot[StreamOverlapContract] = Slot.of(
                replace(overlap, wait_events=kernel_waits, signal_events=()),
            )
            primary_overlap: Slot[StreamOverlapContract] = Slot.of(replace(overlap, wait_events=stage_waits))
        else:
            companion_overlap = EMPTY_SLOT
            primary_overlap = EMPTY_SLOT
        companion_deps = tuple(dict.fromkeys((*kernel.data_deps, *kernel.control_deps)))
        yield PhysicalKernelOp(
            (replica, stage, rank, companion_id), (), "aicpu_comm",
            ResolvedAbiCapability(
                "aicpu_comm_companion", expansion.companion_kernel, True, EMPTY_SLOT, "hccl",
                abi.binding_origin, EMPTY_SLOT, upstream_source_ref=abi.upstream_source_ref,
                abi_verification_basis=(
                    "theoretical_hardware_envelope" if abi.binding_origin == "ideal_hardware_primitive"
                    else "caller_unverified"
                ),
                hccl_expansion_mode=Slot.of(expansion.mode),
                device_kernel_expansion=(expansion.companion_kernel,),
            ),
            (), (),
            AicpuCommKernelSpec(
                collective=expansion.collective, comm_axis=spec.comm_axis,
                comm_domain=group.group_id, group_ranks=group.ranks,
                stream_kind="aicpu_comm", payload_bytes=spec.payload_bytes,
                dtype=spec.dtype, transfers=(),
                eager_unfold_event_count=expansion.eager_unfold_event_count,
            ),
            0, kernel.hccl_group, kernel.stream_id, kernel.capture_mode, (), companion_deps,
            stream_overlap=companion_overlap, capture_eligibility=kernel.capture_eligibility,
            semantics=kernel.semantics, logical_attrs=kernel.logical_attrs,
        )
        updated_abi = (
            replace(abi, device_kernel_expansion=(expansion.substitute_primary_kernel,))
            if expansion.substitute_primary_kernel else abi
        )
        kernel = replace(
            kernel,
            abi_binding=updated_abi,
            spec=replace(spec, aicpu_launch_externalized=True),
            control_deps=(*kernel.control_deps, companion_id),
            stream_overlap=primary_overlap,
        )
    yield kernel


def _symmetric_receive_buffers(kernels: Mapping[int, Sequence[PhysicalKernelOp]]) -> tuple[PersistentBufferSpec, ...]:
    capacities: dict[tuple[int, str], int] = defaultdict(int)
    for ops in kernels.values():
        for kernel in ops:
            spec = kernel.spec
            if (
                spec.kind != "moe_dispatch" or not spec.symmetric_recv_buffer_bytes
                or not spec.variant.startswith(("mc2_", "megamoe_", "dispatch_ffn_combine"))
            ):
                continue
            group = kernel.hccl_group.value if kernel.hccl_group.present else None
            ranks = group.ranks if group else (kernel.occurrence_key[2],)
            group_id = group.group_id if group else "local"
            for rank in ranks:
                key = rank, group_id
                capacities[key] = max(capacities[key], ceil(spec.symmetric_recv_buffer_bytes))
    return tuple(
        PersistentBufferSpec(
            f"megamoe_symbuf:{group_id}:r{rank}", "megamoe_symbuf", rank,
            PhysicalTensorLayout("megamoe_symbuf", (size,), (size,), "ND", DTypeCode.UINT8, size, size),
        )
        for (rank, group_id), size in sorted(capacities.items())
    )


def _receipt_owned_buffers(kernels: Mapping[int, Sequence[PhysicalKernelOp]]) -> tuple[PersistentBufferSpec, ...]:
    buffers: dict[tuple[int, str], PersistentBufferSpec] = {}
    for rank, ops in kernels.items():
        for op in ops:
            for port, layout in zip(op.input_ports, op.inputs, strict=True):
                if not port.producer_op_id.startswith(f"r{rank}:"):
                    continue
                role = _persistent_port_role(port.port_name, port.producer_op_id, rank)
                if role is None:
                    continue
                spec = PersistentBufferSpec(port.producer_op_id, role, rank, layout)
                key = rank, spec.buffer_id
                previous = buffers.get(key)
                if previous is None or previous.layout.physical_bytes < layout.physical_bytes:
                    buffers[key] = spec
    return tuple(buffers[key] for key in sorted(buffers))


@dataclass(frozen=True, slots=True)
class _CompiledRank:
    entry: RankOps
    logical: tuple[LogicalOpNode, ...]
    requests: tuple[RequestView, ...]
    prepared: _RankInputs
    kernels: tuple[PhysicalKernelOp, ...]


def _rebase_stream(overlap: StreamOverlapContract, source: int, destination: int) -> StreamOverlapContract:
    if not (overlap.wait_events or overlap.signal_events):
        return overlap
    prefix = f"r{source}:"

    def rebase_event(event: StreamEventHandle) -> StreamEventHandle:
        return replace(event, event_id=f"r{destination}:" + event.event_id.removeprefix(prefix))

    def rebase_wait(event: StreamWaitHandle) -> StreamWaitHandle:
        return replace(event, event_id=f"r{destination}:" + event.event_id.removeprefix(prefix))

    return replace(
        overlap,
        wait_events=tuple(map(rebase_wait, overlap.wait_events)),
        signal_events=tuple(map(rebase_event, overlap.signal_events)),
    )


def _reuse_rank(
    template: _CompiledRank, entry: RankOps, logical: tuple[LogicalOpNode, ...], requests: tuple[RequestView, ...],
    topology: Topology, hw: ResolvedHardwareEnv, *, rank_invariant_ep_owner: bool = False,
) -> Slot[dict[str, PhysicalKernelOp]]:
    if len(template.requests) != len(requests) or not all(
        _same_rank_value(old, replace(new, request_id=old.request_id))
        for old, new in zip(template.requests, requests, strict=True)
    ):
        return EMPTY_SLOT
    request_ids = {old.request_id: new.request_id for old, new in zip(template.requests, requests, strict=True)}
    destination_ids = set(request_ids.values())
    if (
        len(request_ids) != len(requests) or len(destination_ids) != len(requests)
        or len(template.logical) != len(logical)
    ):
        return EMPTY_SLOT
    for prior_node, node in zip(template.logical, logical, strict=True):
        if prior_node is not node and prior_node != node:
            return EMPTY_SLOT
    changed = set()
    ops = {}
    for old, new in zip(template.entry.ops, entry.ops, strict=True):
        if tuple(request_ids.get(key, key) for key in old.requests) != new.requests:
            return EMPTY_SLOT
        if any(key not in request_ids and key in destination_ids for key in old.requests):
            return EMPTY_SLOT
        comparison = new
        if rank_invariant_ep_owner and old.family == new.family == "grouped_gemm" and old.sharding.ep_rank != new.sharding.ep_rank:
            comparison = new.with_sharding(replace(new.sharding, ep_rank=old.sharding.ep_rank))
        if not _same_rank_operator(old, comparison):
            return EMPTY_SLOT
        if not _same_rank_value(old.owner_schedule, new.owner_schedule):
            changed.add(new.op_id)
        ops[new.op_id] = new
    rebound = {}
    source, destination = template.entry.replica, entry.replica
    rank_by_stage = {
        stage: topology.ranks(destination, stage)[0]
        for stage in {kernel.occurrence_key[1] for kernel in template.kernels}
    }
    for kernel in template.kernels:
        _, stage, source_rank, op_id = kernel.occurrence_key
        dest_rank = rank_by_stage[stage]
        if op_id in changed or kernel.family == "cache_transfer":
            continue
        if kernel.hccl_group.present:
            op = ops[op_id]
            group = _communication_group(
                topology, destination, op, hw, owner_rank=dest_rank, axis="" if op.link_bytes else "dcp",
            )
            if (
                not group.present
                or replace(group.value, comm_quant_mode=kernel.hccl_group.value.comm_quant_mode) != kernel.hccl_group.value
            ):
                # ABI admission and transfer geometry can depend on the full
                # communication group, including its placement and identity.
                continue
        rank_prefix = f"r{source_rank}:"
        input_ports = tuple(
            replace(port, producer_op_id=f"r{dest_rank}:" + port.producer_op_id.removeprefix(rank_prefix))
            if source_rank != dest_rank and port.producer_op_id.startswith(rank_prefix) else port
            for port in kernel.input_ports
        )
        inputs = tuple(
            replace(layout, name=f"r{dest_rank}:" + layout.name.removeprefix(rank_prefix))
            if source_rank != dest_rank and layout.name.startswith(rank_prefix) else layout
            for layout in kernel.inputs
        )
        rebound[op_id] = replace(
            kernel,
            occurrence_key=(destination, stage, dest_rank, op_id),
            inputs=inputs,
            hccl_group=kernel.hccl_group,
            input_ports=input_ports,
            stream_overlap=Slot(tuple(
                _rebase_stream(overlap, source, destination) for overlap in kernel.stream_overlap.entries
            )),
        )
    return Slot.of(rebound)
