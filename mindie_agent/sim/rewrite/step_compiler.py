# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""The step compilation and SSA node boundary used by rewrite and sweep policies.

[Role] Compile scenario steps and provide the single ``# TEMP_B2_TO_B4_BRIDGE``
  conversion and typed query layer between ``LogicalOpNode`` and unmigrated
  Wave B4 ``OpSpec`` callers inside ``mindie_agent.sim.rewrite``.
[Invariants] Strictly pure in-memory projections with zero legacy recipe-string reads or
  mutable module-level caches.
[Timeouts & Locks] Pure synchronous calls; no locks or external I/O.
[Side-Effect Policy] Returns immutable ``LogicalOpNode`` / ``OpSpec`` records only.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from sqlite3 import Connection
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypeAlias

from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.cache_abi import dtype_bytes
from mindie_agent.sim.ir.domain_types import DTypeFlops, OpFamilyId, dtype_flop_entries
from mindie_agent.sim.ir.feature_plan import StepPhase
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import EMPTY_LOGICAL_OP_ATTRIBUTES, TensorGeometry
from mindie_agent.sim.ir.op_semantics import (
    CollectiveSemantics,
    LinearSemantics,
    NormPointwiseSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.operators import (
    OpSpec,
    TensorPrecisionABI,
    control_dependency_names,
    declared_control_order,
    input_port_entries,
)
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.scenario import ScenarioContract
from mindie_agent.sim.schema.stack import RuntimeQuantPlan, StackLoweringPlan
from mindie_agent.sim.schema.step import LoweringRequest, RankOps, ResolvedBase
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.schema.workload import RequestView

LogicalRankNodes: TypeAlias = tuple[int, tuple[LogicalOpNode, ...]]

_KERNEL_FAMILY_ALIASES: Mapping[str, op_enums.KernelFamily] = MappingProxyType({
    "grouped_matmul": "grouped_gemm",
    "routed_moe": "grouped_gemm",
    "dispatch": "alltoall",
    "combine": "alltoall",
    "all_reduce": "allreduce",
    "all_gather": "allgather",
    "reducemean": "reduce",
    "l2norm": "norm",
    "eager_split_barrier": "barrier",
    "d2h_sync": "barrier",
    "host_d2h_sync": "barrier",
    "control": "barrier",
})
_HOST_SYNC_SEMANTIC_FAMILIES: frozenset[str] = frozenset({
    "eager_split_barrier", "d2h_sync", "host_d2h_sync",
})
_MATRIX_FLOPS_FACTOR = 2
_DEFAULT_BRIDGE_DTYPE = DTypeCode.BF16


@dataclass(frozen=True, slots=True)
class _BridgeWork:
    """# TEMP_B2_TO_B4_BRIDGE: read-only pre-baked scalar carry for unmigrated OpSpec callers."""

    flops: float = 0.0
    matrix_flops_typed: tuple[DTypeFlops, ...] = ()
    hbm_bytes: float = 0.0
    mte2_bytes: float = 0.0
    mte3_bytes: float = 0.0
    vector_ops: float = 0.0
    link_bytes: float = 0.0
    link_scope: str = "d2d"
    dtype: str = ""
    family: str = ""
    layout: str = "contiguous"
    shape_dims: tuple[int, ...] = ()
    semantic_dims: tuple[int, ...] = ()
    padded_dims: tuple[int, ...] = ()
    launch_dims: tuple[int, ...] = ()
    precision_abi: Slot[TensorPrecisionABI] = EMPTY_SLOT


_BridgeWorkMap: TypeAlias = Mapping[str, _BridgeWork]
_RankBridgeWorkMap: TypeAlias = Mapping[tuple[int, str], _BridgeWork]


class _PrimitiveTrainingStore(Protocol):
    @property
    def connection(self) -> Connection: ...


class _PreparedGraph(Protocol):
    @property
    def base(self) -> ResolvedBase: ...

    @property
    def executable(self) -> tuple[RankOps, ...]: ...

    @property
    def streams(self) -> tuple[StreamPlan, ...]: ...

    @property
    def request_views(self) -> Mapping[int, tuple[RequestView, ...]]: ...


class _PreparedRewriteStep(Protocol):
    @property
    def case(self) -> Case: ...

    @property
    def graph(self) -> _PreparedGraph: ...

    @property
    def graph_id(self) -> str: ...

    @property
    def operators(self) -> Sequence[OpSpec]: ...

    @property
    def scenario_contract(self) -> ScenarioContract | None: ...

    @property
    def runtime_quant_plan(self) -> RuntimeQuantPlan | None: ...

    @property
    def semantic_regions(self) -> tuple[SemanticRegion, ...]: ...


if TYPE_CHECKING:
    PreparedStep = _PreparedRewriteStep
else:
    PreparedStep = CanonicalOriginSpine.PreparedStep


class StepCompiler(Protocol):
    def lower(
        self,
        case: Case,
        request: LoweringRequest,
        /,
        *,
        scenario_contract: ScenarioContract,
        runtime_quant_plan: RuntimeQuantPlan,
        stack_lowering_plan: StackLoweringPlan,
    ) -> PreparedStep: ...


def compile_step(
    case: Case, request: LoweringRequest, *, spine: StepCompiler | None = None,
) -> PreparedStep:
    compiler = CanonicalOriginSpine(case) if spine is None else spine
    scenario, quant, lowering = resolve_step_contracts(
        case, request.step.value if request.step.present else None,
        stack_id=request.stack.value if request.stack.present else None, tier=request.tier,
    )
    return compiler.lower(
        case, request, scenario_contract=scenario,
        runtime_quant_plan=quant, stack_lowering_plan=lowering,
    )


def _resolve_semantic_kind(raw_family: str) -> op_enums.KernelFamily:
    token = raw_family.strip()
    if token in _KERNEL_FAMILY_ALIASES:
        return _KERNEL_FAMILY_ALIASES[token]
    return op_enums.parse_kernel_family(token)


def _resolve_dtype_code(raw: str) -> DTypeCode:
    token = raw.strip()
    if not token:
        return _DEFAULT_BRIDGE_DTYPE
    lowered = token.lower()
    if lowered in {"w8a8", "w4a8"}:
        return DTypeCode.INT8
    if lowered in {"w4a16", "w8a16"}:
        return DTypeCode.BF16
    if lowered == "int16":
        return DTypeCode.FP16
    return parse_dtype_code(token)


def _tensor_logical_bytes(shape: tuple[int, ...], dtype: DTypeCode) -> int:
    if not shape or any(dim <= 0 for dim in shape):
        return 0
    return int(round(prod(shape) * dtype_bytes(dtype.value)))


def _resolve_logical_role(raw_phase: str) -> LogicalRole:
    if raw_phase in ("draft", "draft_prefill"):
        return "draft"
    if raw_phase == "prefill":
        return "prefill"
    if raw_phase == "mixed":
        return "mixed"
    if raw_phase == "verify":
        return "verify"
    return "decode"


def _step_phase_from_role(role: LogicalRole) -> StepPhase:
    if role == "prefill":
        return "prefill"
    if role == "mixed":
        return "mixed"
    return "decode"


def opspec_bridge_work(op: OpSpec) -> _BridgeWork:
    """# TEMP_B2_TO_B4_BRIDGE: capture legacy pre-baked OpSpec scalars for lossless round-trip."""
    mat_typed = op.matrix_flops_typed or (dtype_flop_entries(op.matrix_flops) if op.matrix_flops else ())
    return _BridgeWork(
        flops=float(op.flops),
        matrix_flops_typed=mat_typed,
        hbm_bytes=float(op.hbm_bytes),
        mte2_bytes=float(op.mte2_bytes),
        mte3_bytes=float(op.mte3_bytes),
        vector_ops=float(op.vector_ops),
        link_bytes=float(op.link_bytes),
        link_scope=op.link_scope,
        dtype=op.dtype,
        family=op.family,
        layout=op.layout,
        shape_dims=op.local_shape,
        semantic_dims=op.semantic_shape,
        padded_dims=op.padded_shape,
        launch_dims=op.launch_shape,
        precision_abi=op.precision_abi,
    )


def opspec_to_logical_node(
    op: OpSpec, *, by_id: Mapping[str, OpSpec] = MappingProxyType({}),
) -> LogicalOpNode:
    """# TEMP_B2_TO_B4_BRIDGE: project one unmigrated OpSpec onto a typed LogicalOpNode."""
    semantic_kind = _resolve_semantic_kind(op.family)
    role = _resolve_logical_role(op.phase)
    dtype_code = _resolve_dtype_code(
        op.quant.output_format.text_or("")
        or (op.quant.output_dtype.value.value if op.quant.output_dtype.present else "")
        or op.dtype
    )
    ctrl_names = control_dependency_names(op, by_id)
    control_deps = tuple(dict.fromkeys((
        *declared_control_order(op),
        *(dep for dep in op.deps if dep in ctrl_names),
    )))
    data_deps = tuple(dict.fromkeys(dep for dep in op.deps if dep not in ctrl_names))

    outputs: list[TensorSpec] = []
    seen_out: set[str] = set()
    for tensor in op.ports.tensor_outputs:
        name = tensor.port.value
        if name in seen_out:
            continue
        t_shape = tensor.shape.value_or(op.local_shape)
        t_dtype = tensor.dtype.value if tensor.dtype.present else dtype_code
        t_bytes = (
            int(tensor.storage_bytes.value)
            if tensor.storage_bytes.present
            else _tensor_logical_bytes(t_shape, t_dtype)
        )
        outputs.append(TensorSpec(name, t_shape, t_dtype, t_bytes))
        seen_out.add(name)
    primary = op.ports.primary_output.value.value if op.ports.primary_output.present else "output"
    for name in (primary, "output", *op.returns):
        if name and name not in seen_out:
            outputs.append(
                TensorSpec(name, op.local_shape, dtype_code, _tensor_logical_bytes(op.local_shape, dtype_code)),
            )
            seen_out.add(name)

    inputs: list[TensorSpec] = []
    producers: list[tuple[int, str, str]] = []
    if op.ports.tensor_inputs:
        for idx, tensor in enumerate(op.ports.tensor_inputs):
            t_shape = tensor.shape.value_or(op.local_shape)
            t_dtype = tensor.dtype.value if tensor.dtype.present else dtype_code
            t_bytes = (
                int(tensor.storage_bytes.value)
                if tensor.storage_bytes.present
                else _tensor_logical_bytes(t_shape, t_dtype)
            )
            inputs.append(TensorSpec(tensor.port.value, t_shape, t_dtype, t_bytes))
            if tensor.producer.present:
                prod_port = tensor.producer_port.value_or(tensor.port).value
                producers.append((idx, tensor.producer.value.value, prod_port))
    elif (explicit := input_port_entries(op)):
        for idx, (dep, port_ref) in enumerate(explicit):
            short = port_ref.removeprefix(f"{dep}:")
            if short == "out":
                short = "output"
            inputs.append(TensorSpec(port_ref, op.local_shape, dtype_code, 0))
            producers.append((idx, dep, short or "output"))
    else:
        for idx, dep in enumerate(data_deps):
            inputs.append(TensorSpec(f"{dep}.output", op.local_shape, dtype_code, 0))
            producers.append((idx, dep, "output"))

    execution = op.execution
    if op.family in _HOST_SYNC_SEMANTIC_FAMILIES and not execution.lowering.semantic_family.present:
        execution = replace(
            execution,
            lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(op.family))),
        )
    members = tuple(opspec_to_logical_node(child, by_id=by_id) for child in op.contraction_members)
    quant_role: op_enums.QuantRole = (
        execution.lowering.structure_role.value
        if execution.lowering.structure_role.present
        else semantic_kind
    )
    return LogicalOpNode(
        op_id=op.op_id,
        semantic_kind=semantic_kind,
        layer_idx=op.layer,
        role=role,
        logical_inputs=tuple(inputs),
        logical_outputs=tuple(outputs),
        data_deps=data_deps,
        control_deps=control_deps,
        quant_role=quant_role,
        semantics=op.semantics,
        input_producers=tuple(producers),
        is_component_exit=op.ports.component_exit.value_or(False),
        published_call_output_port=(
            Slot.of(op.ports.published_call_output.value.value)
            if op.ports.published_call_output.present else EMPTY_SLOT
        ),
        logical_attrs=EMPTY_LOGICAL_OP_ATTRIBUTES,
        ports=op.ports,
        quant=op.quant,
        sharding=op.sharding,
        execution=execution,
        capture=op.capture,
        provenance=op.provenance,
        stage=op.stage,
        requests=op.requests,
        stream=op.stream,
        source_boundary=op.source_boundary,
        contraction_members=members,
        speculative_role=op.speculative_role,
        kv_pointwise_kind=op.kv_pointwise_kind,
    )


def opspecs_to_logical_nodes(
    ops: Sequence[OpSpec],
) -> tuple[tuple[LogicalOpNode, ...], dict[str, _BridgeWork], dict[str, OpSpec]]:
    """# TEMP_B2_TO_B4_BRIDGE: project one rank OpSpec sequence into SSA LogicalOpNodes."""
    by_id = {op.op_id: op for op in ops}
    nodes = tuple(opspec_to_logical_node(op, by_id=by_id) for op in ops)
    work = {op.op_id: opspec_bridge_work(op) for op in ops}
    return nodes, work, by_id


def rank_ops_to_logical(
    entries: Sequence[RankOps],
) -> tuple[tuple[LogicalRankNodes, ...], dict[tuple[int, str], _BridgeWork], dict[tuple[int, str], OpSpec]]:
    """# TEMP_B2_TO_B4_BRIDGE: project per-rank OpSpec tuples into SSA LogicalRankNodes."""
    ranks: list[LogicalRankNodes] = []
    work_by_site: dict[tuple[int, str], _BridgeWork] = {}
    orig_by_site: dict[tuple[int, str], OpSpec] = {}
    for entry in entries:
        nodes, rank_work, rank_orig = opspecs_to_logical_nodes(entry.ops)
        ranks.append((entry.replica, nodes))
        for oid, item in rank_work.items():
            work_by_site[entry.replica, oid] = item
        for oid, op in rank_orig.items():
            orig_by_site[entry.replica, oid] = op
    return tuple(ranks), work_by_site, orig_by_site


def _node_to_fresh_opspec(
    node: LogicalOpNode, *, default_phase: StepPhase = "decode",
) -> OpSpec:
    """# TEMP_B2_TO_B4_BRIDGE: project one native LogicalOpNode to OpSpec without hub.lowering edges."""
    attrs = node.logical_attrs
    if attrs.matrix_geometry.present:
        geo = attrs.matrix_geometry.value
        shape: tuple[int, ...] = (geo.m, geo.n, geo.k)
    elif node.logical_outputs:
        shape = node.logical_outputs[0].shape
    elif node.logical_inputs:
        shape = node.logical_inputs[0].shape
    else:
        shape = ()
    dtype = (
        node.logical_outputs[0].dtype.value if node.logical_outputs
        else node.logical_inputs[0].dtype.value if node.logical_inputs
        else _DEFAULT_BRIDGE_DTYPE.value
    )
    phase = "draft" if node.role == "draft" else node.role or default_phase
    deps = tuple(dict.fromkeys((*node.data_deps, *node.control_deps)))
    returns = tuple(spec.name for spec in node.logical_outputs[1:]) if len(node.logical_outputs) > 1 else ()
    producers_by_index = {index: (producer, port) for index, producer, port in node.input_producers}
    tensor_inputs = tuple(
        TensorGeometry(
            PortName(spec.name), Slot.of(spec.dtype), Slot.of(spec.shape),
            storage_bytes=Slot.of(spec.logical_bytes),
            producer=Slot.of(NodeId(producers_by_index[idx][0])) if idx in producers_by_index else EMPTY_SLOT,
            producer_port=Slot.of(PortName(producers_by_index[idx][1])) if idx in producers_by_index else EMPTY_SLOT,
        )
        for idx, spec in enumerate(node.logical_inputs)
    )
    tensor_outputs = tuple(
        TensorGeometry(
            PortName(spec.name), Slot.of(spec.dtype), Slot.of(spec.shape),
            storage_bytes=Slot.of(spec.logical_bytes),
        )
        for spec in node.logical_outputs
    )
    input_bindings = tuple(
        PortBindingRecord(NodeId(producer), PortName(port))
        for _, producer, port in node.input_producers
    )
    control_edges = tuple(ControlEdgeRecord(NodeId(dep), "control_deps") for dep in node.control_deps)
    base_ports = node.ports
    ports = replace(
        base_ports,
        tensor_inputs=base_ports.tensor_inputs or tensor_inputs,
        tensor_outputs=base_ports.tensor_outputs or tensor_outputs,
        input_bindings=base_ports.input_bindings if base_ports.input_bindings.present else (
            Slot.of(input_bindings) if input_bindings else EMPTY_SLOT
        ),
        control_edges=base_ports.control_edges if base_ports.control_edges.present else (
            Slot.of(control_edges) if control_edges else EMPTY_SLOT
        ),
        component_exit=base_ports.component_exit if base_ports.component_exit.present else (
            Slot.of(True) if node.is_component_exit else EMPTY_SLOT
        ),
        published_call_output=base_ports.published_call_output if base_ports.published_call_output.present else (
            Slot.of(PortName(node.published_call_output_port.value))
            if node.published_call_output_port.present else EMPTY_SLOT
        ),
        materialization_reason=(
            base_ports.materialization_reason if base_ports.materialization_reason.present
            else attrs.materialization_reason
        ),
        source_views=base_ports.source_views or attrs.source_views,
    )
    members = tuple(_node_to_fresh_opspec(member, default_phase=default_phase) for member in node.contraction_members)
    return OpSpec(
        op_id=node.op_id, family=node.semantic_kind, phase=phase, stage=node.stage, layer=node.layer_idx,
        requests=node.requests, semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        deps=deps, dtype=dtype, returns=returns, stream=node.stream, source_boundary=node.source_boundary,
        semantics=node.semantics, capture=node.capture, ports=ports, quant=node.quant,
        sharding=node.sharding, execution=node.execution, provenance=node.provenance, precision_abi=EMPTY_SLOT,
        kv_pointwise_kind=node.kv_pointwise_kind if node.kv_pointwise_kind.present else attrs.kv_pointwise_kind,
        speculative_role=node.speculative_role if node.speculative_role.present else attrs.speculative_role,
        contraction_members=members,
    )


def logical_node_to_opspec(
    node: LogicalOpNode,
    *,
    default_phase: StepPhase = "decode",
    original: OpSpec | None = None,
    work: _BridgeWork | None = None,
    clear_dispatch_tag: bool = False,
) -> OpSpec:
    """# TEMP_B2_TO_B4_BRIDGE: adapt a native LogicalOpNode back to OpSpec for Wave B4 callers."""
    deps = tuple(dict.fromkeys((*node.data_deps, *node.control_deps)))
    returns = tuple(
        spec.name for spec in node.logical_outputs
        if spec.name not in {"output", "out"}
    )
    if original is not None and not clear_dispatch_tag:
        orig_kind = _resolve_semantic_kind(original.family)
        family = original.family if node.semantic_kind == orig_kind else node.semantic_kind
        orig_ports = {t.port.value for t in original.ports.tensor_outputs} | set(original.returns)
        if original.ports.primary_output.present:
            orig_ports.add(original.ports.primary_output.value.value)
        orig_ports.discard("output")
        orig_ports.discard("out")
        updated_returns = original.returns if set(returns) == orig_ports else returns
        if work is not None:
            return replace(
                original,
                op_id=node.op_id,
                family=family,
                stage=node.stage,
                layer=node.layer_idx,
                requests=node.requests,
                deps=deps,
                returns=updated_returns,
                stream=node.stream,
                source_boundary=node.source_boundary,
                semantics=node.semantics,
                capture=node.capture,
                ports=node.ports,
                quant=node.quant,
                sharding=node.sharding,
                execution=node.execution,
                provenance=node.provenance,
                kv_pointwise_kind=node.kv_pointwise_kind,
                speculative_role=node.speculative_role,
                flops=work.flops,
                matrix_flops_typed=work.matrix_flops_typed,
                hbm_bytes=work.hbm_bytes,
                mte2_bytes=work.mte2_bytes,
                mte3_bytes=work.mte3_bytes,
                vector_ops=work.vector_ops,
                link_bytes=work.link_bytes,
                link_scope=work.link_scope,
                semantic_shape=work.semantic_dims or original.semantic_shape,
                local_shape=work.shape_dims or original.local_shape,
                padded_shape=work.padded_dims or original.padded_shape,
                launch_shape=work.launch_dims or original.launch_shape,
                dtype=work.dtype or original.dtype,
                layout=work.layout or original.layout,
                precision_abi=work.precision_abi if work.precision_abi.present else original.precision_abi,
            )
        return replace(
            original,
            op_id=node.op_id,
            family=family,
            stage=node.stage,
            layer=node.layer_idx,
            requests=node.requests,
            deps=deps,
            returns=updated_returns,
            stream=node.stream,
            source_boundary=node.source_boundary,
            semantics=node.semantics,
            capture=node.capture,
            ports=node.ports,
            quant=node.quant,
            sharding=node.sharding,
            execution=node.execution,
            provenance=node.provenance,
            kv_pointwise_kind=node.kv_pointwise_kind,
            speculative_role=node.speculative_role,
        )
    base = _node_to_fresh_opspec(node, default_phase=default_phase)
    if original is not None and clear_dispatch_tag:
        orig_kind = _resolve_semantic_kind(original.family)
        family = original.family if node.semantic_kind == orig_kind else node.semantic_kind
        base = replace(
            base,
            family=family,
            returns=original.returns,
            coverage=original.coverage,
            port_precision_reqs=original.port_precision_reqs,
            kernel_binding=original.kernel_binding,
            owner_schedule=original.owner_schedule,
            precision_abi=original.precision_abi,
        )
    if work is None:
        return base
    shape = work.shape_dims or base.local_shape
    return replace(
        base,
        semantic_shape=work.semantic_dims or shape,
        local_shape=shape,
        padded_shape=work.padded_dims or shape,
        launch_shape=work.launch_dims or shape,
        flops=work.flops,
        matrix_flops_typed=work.matrix_flops_typed,
        hbm_bytes=work.hbm_bytes,
        mte2_bytes=work.mte2_bytes,
        mte3_bytes=work.mte3_bytes,
        vector_ops=work.vector_ops,
        link_bytes=work.link_bytes,
        link_scope=work.link_scope,
        dtype=work.dtype or base.dtype,
        layout=work.layout or base.layout,
        precision_abi=work.precision_abi if work.precision_abi.present else base.precision_abi,
    )


def logical_ranks_to_rank_ops(
    ranks: Sequence[LogicalRankNodes],
    *,
    default_phase: StepPhase = "decode",
    work_by_site: _RankBridgeWorkMap = MappingProxyType({}),
    orig_by_site: Mapping[tuple[int, str], OpSpec] = MappingProxyType({}),
) -> tuple[RankOps, ...]:
    """# TEMP_B2_TO_B4_BRIDGE: adapt per-rank LogicalOpNodes back to RankOps."""
    result: list[RankOps] = []
    for replica, nodes in ranks:
        ops = tuple(
            logical_node_to_opspec(
                node,
                default_phase=default_phase,
                original=orig_by_site.get((replica, node.op_id)),
                work=work_by_site.get((replica, node.op_id)),
                clear_dispatch_tag=(
                    node.execution.transport.present
                    and node.execution.transport.value.device_group_list_elide_d2h.value_or(False)
                    and node.execution.lowering.implementation.value_or("").startswith("rewrite_device_counts:")
                ),
            )
            for node in nodes
        )
        result.append(RankOps(replica, ops))
    return tuple(result)


def node_deps(node: LogicalOpNode) -> tuple[str, ...]:
    """Return ordered unique logical dependency IDs for ``node``."""
    return tuple(dict.fromkeys((*node.data_deps, *node.control_deps)))


def node_returns(node: LogicalOpNode) -> tuple[str, ...]:
    """Return non-primary declared return port names on ``node``."""
    return tuple(
        spec.name for spec in node.logical_outputs
        if spec.name not in {"output", "out"}
    )


def node_shape(node: LogicalOpNode, work: _BridgeWork | None = None) -> tuple[int, ...]:
    """Resolve canonical local geometry strictly from typed SSA node fields (or bridge carry)."""
    if work is not None and work.shape_dims:
        return work.shape_dims
    if node.execution.matrix.present and node.execution.matrix.value.matrix_shape.present:
        return node.execution.matrix.value.matrix_shape.value
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        return (geo.m, geo.n, geo.k)
    if node.logical_outputs and node.logical_outputs[0].shape:
        return node.logical_outputs[0].shape
    if node.logical_inputs and node.logical_inputs[0].shape:
        return node.logical_inputs[0].shape
    return ()


def node_dtype(node: LogicalOpNode, work: _BridgeWork | None = None) -> str:
    """Resolve canonical primary dtype string strictly from typed SSA node fields."""
    if work is not None and work.dtype:
        return work.dtype
    if node.logical_outputs:
        return node.logical_outputs[0].dtype.value
    if node.quant.output_format.present:
        return node.quant.output_format.text_or("")
    if node.logical_inputs:
        return node.logical_inputs[0].dtype.value
    if node.quant.activation_format.present:
        return node.quant.activation_format.value.value
    return ""


def node_matrix_flops(
    node: LogicalOpNode, work: _BridgeWork | None = None,
) -> tuple[tuple[str, float], ...]:
    """Resolve per-dtype matrix FLOPs from typed semantics / resource_work (or bridge carry)."""
    if work is not None:
        if work.matrix_flops_typed:
            return tuple((row.dtype.value, float(row.flops)) for row in work.matrix_flops_typed)
        if work.flops > 0.0:
            dt = work.dtype or node_dtype(node)
            return ((dt, work.flops),) if dt else ()
        return ()
    if node.execution.lowering.resource_work.present:
        aic = node.execution.lowering.resource_work.value.aic_flops
        if aic:
            return tuple((str(dt), float(val)) for dt, val in aic if val > 0.0)
    if node.semantics.present and isinstance(node.semantics.value, LinearSemantics):
        shape = node_shape(node)
        if len(shape) == 3 and min(shape) > 0:
            dt = node_dtype(node)
            if dt:
                return ((dt, float(_MATRIX_FLOPS_FACTOR * prod(shape))),)
    return ()


def node_flops(node: LogicalOpNode, work: _BridgeWork | None = None) -> float:
    """Resolve total matrix FLOPs for ``node``."""
    if work is not None:
        return work.flops
    return sum(val for _, val in node_matrix_flops(node))


def node_vector_ops(node: LogicalOpNode, work: _BridgeWork | None = None) -> float:
    """Resolve vector operations from typed semantics / resource_work (or bridge carry)."""
    if work is not None:
        return work.vector_ops
    if node.execution.lowering.resource_work.present:
        val = float(node.execution.lowering.resource_work.value.total_aiv_ops)
        if val > 0.0:
            return val
    if node.semantics.present:
        sem = node.semantics.value
        if isinstance(sem, VectorSemantics):
            return float(sum(term.operations for term in sem.terms))
        if isinstance(sem, NormPointwiseSemantics) and sem.variance_reduction.present:
            shape = node_shape(node)
            if shape:
                return float(prod(shape[:-1]) * max(0, shape[-1] - 1))
    return 0.0


def node_hbm_bytes(node: LogicalOpNode, work: _BridgeWork | None = None) -> float:
    """Resolve HBM bytes from resource_work / tensor specs (or bridge carry)."""
    if work is not None:
        return work.hbm_bytes
    if node.execution.lowering.resource_work.present:
        rw = node.execution.lowering.resource_work.value
        return float(rw.hbm_read_bytes + rw.hbm_write_bytes)
    in_b = sum(spec.logical_bytes for spec in node.logical_inputs)
    out_b = sum(spec.logical_bytes for spec in node.logical_outputs)
    return float(in_b + out_b)


def node_mte2_bytes(node: LogicalOpNode, work: _BridgeWork | None = None) -> float:
    """Resolve MTE2 read bytes from resource_work / logical inputs (or bridge carry)."""
    if work is not None:
        return work.mte2_bytes
    if node.execution.lowering.resource_work.present:
        rw = node.execution.lowering.resource_work.value
        return float(rw.mte2_aic_bytes + rw.mte2_aiv_bytes)
    return float(sum(spec.logical_bytes for spec in node.logical_inputs))


def node_mte3_bytes(node: LogicalOpNode, work: _BridgeWork | None = None) -> float:
    """Resolve MTE3 write bytes from resource_work / logical outputs (or bridge carry)."""
    if work is not None:
        return work.mte3_bytes
    if node.execution.lowering.resource_work.present:
        return float(node.execution.lowering.resource_work.value.mte3_bytes)
    return float(sum(spec.logical_bytes for spec in node.logical_outputs))


def node_link_bytes(node: LogicalOpNode, work: _BridgeWork | None = None) -> float:
    """Resolve collective link bytes from resource_work / CollectiveSemantics (or bridge carry)."""
    if work is not None:
        return work.link_bytes
    if node.execution.lowering.resource_work.present:
        return float(node.execution.lowering.resource_work.value.hccl_bytes)
    if node.semantics.present and isinstance(node.semantics.value, CollectiveSemantics):
        if node.sharding.wire_bytes.present:
            return float(node.sharding.wire_bytes.value)
        return float(sum(spec.logical_bytes for spec in node.logical_outputs))
    return 0.0


def node_link_scope(node: LogicalOpNode, work: _BridgeWork | None = None) -> str:
    """Resolve collective link scope from bridge carry or typed sharding contract."""
    if work is not None:
        return work.link_scope
    return "d2d"


def node_precision_abi(node: LogicalOpNode, work: _BridgeWork | None = None) -> Slot[TensorPrecisionABI]:
    """Return typed precision ABI when supplied via the Wave B2->B4 bridge carry."""
    del node
    return work.precision_abi if work is not None else EMPTY_SLOT


def node_layout(node: LogicalOpNode, work: _BridgeWork | None = None) -> str:
    """Resolve primary tensor layout from bridge carry or port contract."""
    if work is not None and work.layout:
        return work.layout
    for tensor in node.ports.tensor_outputs:
        if tensor.layout.present:
            return tensor.layout.value.format
    return "contiguous"


def node_implementation_id(node: LogicalOpNode) -> str:
    """Return typed bound implementation or ABI identifier on ``node``."""
    lowering = node.execution.lowering
    if lowering.implementation.present and lowering.implementation.value:
        return lowering.implementation.value
    if lowering.abi_id.present and lowering.abi_id.value:
        return lowering.abi_id.value
    return ""


def with_node_implementation(node: LogicalOpNode, identifier: str) -> LogicalOpNode:
    """Attach a typed bound implementation identifier onto ``node.execution.lowering``."""
    return replace(
        node,
        execution=replace(
            node.execution,
            lowering=replace(node.execution.lowering, implementation=Slot.of(identifier)),
        ),
    )


def ensure_logical_node(
    op: LogicalOpNode | OpSpec,
    *,
    by_id: Mapping[str, OpSpec] = MappingProxyType({}),
) -> tuple[LogicalOpNode, _BridgeWork | None]:
    """# TEMP_B2_TO_B4_BRIDGE: accept native LogicalOpNode or adapt legacy OpSpec once."""
    if isinstance(op, LogicalOpNode):
        return op, None
    return opspec_to_logical_node(op, by_id=by_id), opspec_bridge_work(op)


def logical_input_port_entries(node: LogicalOpNode) -> tuple[tuple[str, str], ...]:
    """Return ordered ``(producer_id, port_name)`` pairs from ``node.ports.input_bindings``."""
    if node.ports.input_bindings.present:
        return tuple((rec.producer.value, rec.port.value) for rec in node.ports.input_bindings.value)
    return ()


def logical_control_deps(
    node: LogicalOpNode, all_nodes: Mapping[str, LogicalOpNode] = MappingProxyType({}),
) -> frozenset[str]:
    """Return declared control prerequisite IDs for ``node``."""
    controls = set(node.control_deps)
    if node.ports.control_edges.present:
        controls.update(edge.predecessor.value for edge in node.ports.control_edges.value)
    if all_nodes:
        for dep in node.data_deps:
            pred = all_nodes.get(dep)
            if pred is not None and pred.semantic_kind in {"barrier", "event", "sync", "acceptance"}:
                controls.add(dep)
    return frozenset(controls)


def logical_operand_ports(
    node: LogicalOpNode, all_nodes: Mapping[str, LogicalOpNode] = MappingProxyType({}),
) -> tuple[tuple[str, str], ...]:
    """Resolve full positional operand ``(producer_id, port_name)`` bindings on ``node``."""
    explicit = logical_input_port_entries(node)
    if explicit:
        return explicit
    controls = logical_control_deps(node, all_nodes)
    return tuple(
        (dep, f"{dep}:out")
        for dep in node.data_deps
        if dep not in controls
    )


def compile_step_logical(
    case: Case, request: LoweringRequest, *, spine: StepCompiler | None = None,
) -> tuple[PreparedStep, tuple[LogicalRankNodes, ...]]:
    """Compile a step and expose its native SSA ``LogicalOpNode`` rank streams."""
    prepared = compile_step(case, request, spine=spine)
    logical_ranks, _, _ = rank_ops_to_logical(prepared.graph.executable)
    return prepared, logical_ranks


def _rewire_node_inputs_for_ports(
    node: LogicalOpNode,
    entries: Sequence[tuple[str, str]],
) -> LogicalOpNode:
    """Replace ``node.ports.input_bindings`` and keep ``input_producers`` synchronized."""
    from mindie_agent.sim.ir.op_contracts import PortBindingRecord

    bindings = tuple(PortBindingRecord(NodeId(dep), PortName(port)) for dep, port in entries)
    ports = replace(node.ports, input_bindings=Slot.of(bindings) if bindings else EMPTY_SLOT)
    producers = tuple(
        (idx, dep, "output" if (short := port.removeprefix(f"{dep}:")) in {"", "out"} else short)
        for idx, (dep, port) in enumerate(entries)
    )
    return replace(node, ports=ports, input_producers=producers)


def _node_family_label(node: LogicalOpNode, work: _BridgeWork | None = None) -> str:
    """Return canonical family label, preserving specialized host-sync or bridged family aliases."""
    sf = node.execution.lowering.semantic_family
    if sf.present and sf.value.value in _HOST_SYNC_SEMANTIC_FAMILIES:
        return sf.value.value
    if work is not None and work.family and _resolve_semantic_kind(work.family) == node.semantic_kind:
        return work.family
    return node.semantic_kind


def _extract_logical_ranks(
    logical_nodes: Sequence[LogicalRankNodes],
    executable: Sequence[RankOps],
) -> tuple[tuple[LogicalRankNodes, ...], dict[tuple[int, str], _BridgeWork], dict[tuple[int, str], OpSpec]]:
    """Return SSA rank streams alongside bridge carry without re-lowering unchanged graphs."""
    if logical_nodes and not executable:
        return tuple(logical_nodes), {}, {}
    if logical_nodes and len(logical_nodes) == len(executable):
        aligned = True
        for (l_rep, l_nodes), entry in zip(logical_nodes, executable, strict=True):
            if l_rep != entry.replica or len(l_nodes) != len(entry.ops):
                aligned = False
                break
            for node, op in zip(l_nodes, entry.ops, strict=True):
                if (
                    node.op_id != op.op_id
                    or node.stage != op.stage
                    or node.stream != op.stream
                    or node.semantics != op.semantics
                    or node.ports != op.ports
                    or node.quant != op.quant
                    or node.sharding != op.sharding
                    or node_deps(node) != tuple(dict.fromkeys(op.deps))
                    or (op.family not in _HOST_SYNC_SEMANTIC_FAMILIES and node.execution != op.execution)
                ):
                    aligned = False
                    break
            if not aligned:
                break
        if aligned:
            work_by_site = {
                (entry.replica, op.op_id): opspec_bridge_work(op)
                for entry in executable for op in entry.ops
            }
            orig_by_site = {
                (entry.replica, op.op_id): op
                for entry in executable for op in entry.ops
            }
            return tuple(logical_nodes), work_by_site, orig_by_site
    return rank_ops_to_logical(executable)


def _step_phase_default(ranks: Iterable[LogicalRankNodes]) -> StepPhase:
    for _, nodes in ranks:
        for node in nodes:
            return _step_phase_from_role(node.role)
    return "decode"

