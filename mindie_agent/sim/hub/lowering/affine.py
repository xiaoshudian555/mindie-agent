# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stream overlap, communication group resolution, and affine view legalization for hub lowering.

[Role] Resolve per-rank stream synchronization, HCCL/PCIe communication groups, affine glue legalization,
       and structural alias witnesses prior to per-op compilation.
[Invariants] Strictly pure projections over typed OpSpec records and Topology.
[Timeouts & Locks] Synchronous in-memory graph passes with no locks.
[Side-Effect Policy] Returns immutable _RankInputs, StreamOverlapContract, and HcclCommGroup values.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import prod
from typing import Final, Literal

from mindie_agent.sim.catalog.subgraph_obligations import source_output_address_runs
from mindie_agent.sim.hub.graph_rewrite import (
    CAST_ABSORBING_ABIS,
    QKV_AFFINE_ABIS,
    AffineRankRewrite,
    executable_edges,
    prepare_affine_ports,
)
from mindie_agent.sim.ir.affine_legalize import (
    AbsorbedByFusedKernelWitness,
    AliasZeroCopyWitness,
    AuthorizedBitRegion,
    BitAffineLayout,
    ConsumerPortContract,
    ExplicitCapabilityGap,
    LegalizationVerdict,
    MaterializeGlueOpWitness,
    legalize_affine_edge,
)
from mindie_agent.sim.ir.bindings import ResolvedHardwareEnv, domain_id_text, parse_dtype_code
from mindie_agent.sim.ir.leaf_linkage import (
    StreamDomain,
    StreamEventHandle,
    StreamOverlapContract,
    StreamWaitHandle,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, StructuralAliasWitness
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.values.typed import typed_value
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import RankOps
from mindie_agent.sim.schema.tensors import TensorLayout

from .types import (
    _BITS_PER_BYTE,
    _OFFLOAD_DIRECTIONS,
    _abi_dtype,
    _axis,
    _Edges,
    _is_paired_mla_pool_anchor,
    _RankOpsById,
    _Values,
    _ValuesById,
)
from .values import _inputs, _ordered_edges, _ports, _produced

_AFFINE_VIEW_FAMILIES: Final[frozenset[str]] = frozenset({"slice_view", "tensor_view"})


def _stream_domain(op: OpSpec) -> StreamDomain:
    if op.stream in {"shared_expert", "compute_shared_expert", "aux", "shared_stream"}:
        return "compute_shared_expert"
    if op.link_bytes:
        group_axis = op.sharding.group_axis if op.sharding.group_axis.present else op.sharding.comm_axis
        axis = group_axis.value.value if group_axis.present else ""
        domains: dict[str, StreamDomain] = {
            "ep": "comm_hccl_ep_mc2", "pcp": "comm_hccl_cp_ring", "dcp": "comm_hccl_dcp",
            "pp": "comm_hccl_pp", "ulysses": "comm_hccl_ulysses",
        }
        return domains.get(axis, "comm_hccl_tp_sp")
    if op.family.startswith("kv_offload"):
        return "dma_cache_offload"
    if op.family == "attention_metadata":
        return "aicpu_metadata"
    return "compute_main"


def _stream_links(
    ops: tuple[OpSpec, ...], graph_edges: Mapping[str, _Edges], stream_ids: Mapping[str, int], replica: int,
) -> dict[str, StreamOverlapContract]:
    domains = {op.op_id: _stream_domain(op) for op in ops}
    streams = {op.op_id: stream_ids[op.stream or "main"] for op in ops}
    signals: dict[str, StreamEventHandle] = {}
    waits: dict[str, list[StreamWaitHandle]] = defaultdict(list)
    for consumer, (data, controls) in graph_edges.items():
        for producer in dict.fromkeys((*data, *controls), True):
            if producer not in streams or streams[producer] == streams[consumer]:
                continue
            signal = signals.setdefault(producer, StreamEventHandle(
                f"r{replica}:{producer}", producer, streams[producer], domains[producer],
            ))
            waits[consumer].append(StreamWaitHandle(signal.event_id, streams[consumer], domains[consumer]))
    return {
        op.op_id: StreamOverlapContract(
            streams[op.op_id], domains[op.op_id], wait_events=tuple(waits[op.op_id]),
            signal_events=(signals[op.op_id],) if op.op_id in signals else (),
        )
        for op in ops
    }


def _communication_group(
    topology: Topology, replica: int, op: OpSpec, hw: ResolvedHardwareEnv, *, owner_rank: int, axis: str = "",
) -> Slot[HcclCommGroup]:
    if (direction := _OFFLOAD_DIRECTIONS.get(op.family)) is not None:
        tier_name: Literal["host_d2h", "host_h2d"] = "host_d2h" if direction == "d2h" else "host_h2d"
        if not hw.fabric.present or not (host_tier := hw.fabric.value.tier(tier_name)).found:
            raise ModelingError(f"cache_offload_host_tier_missing:{op.op_id}:{tier_name}")
        host = host_tier.value
        if owner_rank not in topology.ranks(replica, op.stage):
            raise ModelingError(f"communication_group_owner_missing:{op.op_id}:{tier_name}:rank={owner_rank}")
        return Slot.of(HcclCommGroup(
            f"{tier_name}:{owner_rank}", (owner_rank,), "PCIe_D2H" if direction == "d2h" else "PCIe_H2D",
            fabric_tier=tier_name, link_semantics=host.semantics,
            effective_rank_peak_gbps=host.aggregate_physical_peak_gbps(1),
        ))
    if not op.link_bytes and not axis:
        return EMPTY_SLOT
    sharding = op.sharding
    axis = axis or _axis(op)
    axis = axis or ("pp" if op.family == "cache_transfer" else "tp")
    stage = sharding.source_stage.value_or(op.stage)
    ranks = next(
        (group for group in topology.groups(axis, replica, stage, sharding=sharding) if owner_rank in group),
        None,
    )
    if ranks is None:
        raise ModelingError(f"communication_group_owner_missing:{op.op_id}:{axis}:rank={owner_rank}")
    fabric = hw.fabric.value if hw.fabric.present else None
    transport: Literal["HCCS", "RoCE", "URMA", "PCIe_H2D", "PCIe_D2H"] = (
        "RoCE" if op.link_scope in {"inter_node", "roce"} else "HCCS"
    )
    group_id = f"{axis}:{','.join(map(str, ranks))}"
    if fabric is None:
        return Slot.of(HcclCommGroup(group_id, ranks, transport))
    if op.family == "engram_rh2d":
        tier = tier_result.value if (tier_result := fabric.tier("host_h2d")).found else None
        transport = "PCIe_H2D"
    else:
        pod_width = (fabric.superpod_size.value if fabric.superpod_size.present else None) or fabric.ranks_per_node
        tier = fabric.resolve_tier_for_group(
            len(ranks), spans_packages=len({rank // fabric.dies_per_package for rank in ranks}) > 1,
            spans_nodes=transport == "RoCE" or len({rank // fabric.ranks_per_node for rank in ranks}) > 1,
            spans_pods=len({rank // pod_width for rank in ranks}) > 1,
        )
        if "URMA" in tier.protocol:
            transport = "URMA"
        elif "ROCE" in tier.protocol.upper():
            transport = "RoCE"
    if tier is None:
        return Slot.of(HcclCommGroup(group_id, ranks, transport))
    return Slot.of(HcclCommGroup(
        group_id, ranks, transport, fabric_tier=tier.tier,
        link_semantics=tier.semantics,
        effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)),
    ))


@dataclass(frozen=True, slots=True)
class _AffineAbsorber:
    op_id: str
    abi_symbol: str


def _affine_glue(
    op: OpSpec, inputs: _Values, outputs: _Values, *, absorber: _AffineAbsorber | None = None,
) -> LegalizationVerdict | None:
    """Legalize one declared view or conversion against its named producer port."""
    view = op.family in _AFFINE_VIEW_FAMILIES
    source = op.ports.source_layout
    if view and not source.present and op.ports.alias_of.present:
        source = op.ports.output_layout
    copy = op.family == "tensor_copy" and op.ports.materialization_reason.text_or("") in {
        "layout_conversion", "token_slice", "split_qkv_native_output",
    }
    if not (view or copy or op.family == "cast") or len(inputs) != 1 or len(outputs) != 1:
        return None
    if not source.present and view:
        if op.layout.strip().lower() == "strided":
            src = parse_dtype_code(_abi_dtype(inputs[0]["dtype"]))
            dst = parse_dtype_code(_abi_dtype(outputs[0]["dtype"]))
            return MaterializeGlueOpWitness(
                "Slice" if src == dst else "Cast", src, dst, "declared_strided_view",
            )
        return None

    parent, = inputs
    producer = parent.get("layout")
    src_dtype = parse_dtype_code(_abi_dtype(parent["dtype"]))
    dst_dtype = parse_dtype_code(_abi_dtype(outputs[0]["dtype"]))
    if producer is None or (not source.present and src_dtype == dst_dtype):
        return None
    bits = int(_BITS_PER_BYTE * dtype_bytes(src_dtype))
    alignment = max(_BITS_PER_BYTE, bits)
    shape = source.value.shape.value_or(op.local_shape) if source.present else producer["shape"]
    offset = source.value.offset if source.present else producer["offset"]
    strides = source.value.strides if source.present else producer["strides"]
    if not strides and shape:
        if op.layout.strip().lower() == "strided":
            return MaterializeGlueOpWitness("Slice", src_dtype, dst_dtype, "declared_strided_view")
        strides = TensorLayout.contiguous(shape).strides
    shape_alloc_bits = prod(producer["storage_shape"]) * bits
    declared_storage_bytes = parent.get("storage_bytes")
    if (
        parent.get("materialized")
        and isinstance(declared_storage_bytes, (int, float))
        and declared_storage_bytes >= 0
    ):
        alloc_bits = min(shape_alloc_bits, int(declared_storage_bytes * _BITS_PER_BYTE))
    else:
        alloc_bits = shape_alloc_bits
    if (
        parent.get("materialized") and producer["offset"] == 0 and producer["storage_shape"]
        and parent.get("write_bytes") == parent.get("storage_bytes")
    ):
        start, end = 0, alloc_bits
    else:
        producer_offset = producer["offset"] * bits
        producer_deltas = tuple(
            (extent - 1) * stride * bits
            for extent, stride in zip(producer["shape"], producer["strides"], strict=True)
        ) if 0 not in producer["shape"] else ()
        start = producer_offset + sum(min(0, delta) for delta in producer_deltas)
        end = producer_offset + sum(max(0, delta) for delta in producer_deltas) + (
            bits if 0 not in producer["shape"] else 0
        )
    version = parent.get("state_version")
    auth = AuthorizedBitRegion(parent["producer"], str(parent["output"]), version or 0, start, end)
    layout = BitAffineLayout(
        parent["value_id"], alloc_bits, alignment, offset * bits, shape,
        tuple(stride * bits for stride in strides), bits, src_dtype,
    )
    conversion = "Slice" if src_dtype == dst_dtype else "Cast"
    accepted = QKV_AFFINE_ABIS if conversion == "Slice" else CAST_ABSORBING_ABIS
    fused_owner = absorber.op_id if absorber is not None and absorber.abi_symbol in accepted else ""
    return legalize_affine_edge(layout, auth, ConsumerPortContract(
        op.op_id, "src", dst_dtype, alignment, absorbed_by_fused_op_id=fused_owner,
        absorbed_conversion=conversion if fused_owner else "",
    ))


def _affine_fusion_owners(
    ops: tuple[OpSpec, ...], edges: Mapping[str, _Edges],
) -> dict[str, _AffineAbsorber]:
    """Bind retained conversion declarations to a contraction with the raw operands."""
    owners: dict[str, _AffineAbsorber] = {}
    used = {dep for data, _ in edges.values() for dep in data}
    for op in ops:
        fusion = op.execution.fusion
        for boundary in (*fusion.fusion_boundary.entries, *fusion.transform_boundary.entries):
            native = domain_id_text(boundary.native)
            if native not in QKV_AFFINE_ABIS | CAST_ABSORBING_ABIS:
                continue
            operands = frozenset(edges[op.op_id][0])
            for source in boundary.replaced_occurrences:
                if (
                    source in edges and source != op.op_id and source not in used
                    and edges[source][0] and operands.issuperset(edges[source][0])
                ):
                    owners[source] = _AffineAbsorber(op.op_id, native)
    return owners


def _rank_affine_edges(
    ops: tuple[OpSpec, ...], by_id: _RankOpsById, values: dict[str, _Values], edges: Mapping[str, _Edges],
) -> tuple[frozenset[str], dict[str, MaterializeGlueOpWitness], dict[str, tuple[AbsorbedByFusedKernelWitness, ...]]]:
    aliases: set[str] = set()
    glue: dict[str, MaterializeGlueOpWitness] = {}
    absorbed: defaultdict[str, list[AbsorbedByFusedKernelWitness]] = defaultdict(list)
    owners = _affine_fusion_owners(ops, edges)
    for op in ops:
        family = op.family
        if family not in _AFFINE_VIEW_FAMILIES | {"cast", "tensor_copy"}:
            continue
        if family != "cast" and not op.ports.source_layout.present and op.layout.strip().lower() != "strided":
            continue
        verdict = _affine_glue(
            op, _inputs(op, edges[op.op_id][0], values, by_id), values[op.op_id],
            absorber=owners.get(op.op_id),
        )
        match verdict:
            case ExplicitCapabilityGap():
                raise ModelingError(f"affine_legalization:{op.op_id}:{verdict.reason}")
            case AbsorbedByFusedKernelWitness():
                aliases.add(op.op_id)
                absorbed[verdict.fused_op_id].append(verdict)
            case AliasZeroCopyWitness() if family in _AFFINE_VIEW_FAMILIES and not op.ports.materialized.value_or(False):
                aliases.add(op.op_id)
            case MaterializeGlueOpWitness():
                glue[op.op_id] = verdict
                if family in _AFFINE_VIEW_FAMILIES:
                    # Publish the dense allocation before binding downstream views or ABI operands.
                    old, = values[op.op_id]
                    values[op.op_id] = (typed_value(
                        producer=op.op_id, output=old["output"], dtype=old["dtype"],
                        shape=old["logical_shape"], materialized=True, layout_kind="ND",
                        role=old["role"], source="affine_materialization",
                    ),)
    return frozenset(aliases), glue, {owner: tuple(witnesses) for owner, witnesses in absorbed.items()}


@dataclass(frozen=True, slots=True)
class _RankInputs:
    values: _ValuesById
    edges: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]]
    executable_edges: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]]
    stream_ids: Mapping[str, int]
    overlaps: Mapping[str, StreamOverlapContract]
    replay_scope: str
    affine_glue: Mapping[str, MaterializeGlueOpWitness]
    absorbed_conversions: Mapping[str, tuple[AbsorbedByFusedKernelWitness, ...]]
    affine: AffineRankRewrite


def _rank_inputs(entry: RankOps) -> _RankInputs:
    ops = entry.ops
    by_id = {op.op_id: op for op in ops}
    values = {op.op_id: _produced(op, by_id) for op in ops}
    for op in ops:
        if _is_paired_mla_pool_anchor(op):
            values[op.op_id][0]["alias_of"] = op.ports.alias_of.value.value
    streams = dict.fromkeys(("main", *(op.stream or "main" for op in ops)), True)
    stream_ids = {stream: index for index, stream in enumerate(streams)}
    edges = {op.op_id: _ordered_edges(op, by_id) for op in ops}
    aliases, affine_glue, absorbed = _rank_affine_edges(ops, by_id, values, edges)
    affine = prepare_affine_ports(entry, by_id, values, edges, _inputs, aliases, affine_glue)
    ops = affine.ops
    executable = executable_edges(ops, edges, aliases, affine_glue)
    overlaps = _stream_links(
        tuple(op for op in ops if op.op_id in executable), executable, stream_ids, entry.replica,
    )
    replay_scope = next(
        (scope for op in ops if (scope := op.capture_replay.graph_replay_scope.text_or(""))),
        "none",
    )
    return _RankInputs(values, edges, executable, stream_ids, overlaps, replay_scope, affine_glue, absorbed, affine)


def _structural_aliases(
    entry: RankOps, prepared: _RankInputs, topology: Topology,
) -> Iterator[StructuralAliasWitness]:
    by_id = {op.op_id: op for op in prepared.affine.ops}
    for op in entry.ops:
        if op.op_id in prepared.executable_edges or op.ports.materialized.value_or(False):
            continue
        deps = prepared.edges[op.op_id][0]
        inputs = prepared.affine.inputs.get(op.op_id)
        if inputs is None:
            inputs = _inputs(op, deps, prepared.values, by_id)
        if len(inputs) != 1:
            continue
        operand, = inputs
        parent = by_id.get(operand["producer"])
        if parent is None:
            continue
        owner = topology.ranks(entry.replica, op.stage)[0]
        producer_die = topology.ranks(entry.replica, parent.stage)[0]
        for port in _ports(prepared.values[op.op_id]):
            yield StructuralAliasWitness(
                (entry.replica, op.stage, owner, op.op_id),
                (entry.replica, parent.stage, producer_die, parent.op_id),
                str(operand["output"]), port.port_name, port.payload_bytes,
                source_output_address_runs(op, port.port_name, port.logical_shape, port.dtype, port.payload_bytes),
                parse_dtype_code(port.dtype), port.logical_shape,
            )
