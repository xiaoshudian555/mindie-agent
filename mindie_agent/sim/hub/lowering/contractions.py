# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pre-compilation graph contractions and pre-contraction demand freezing for hub lowering.

[Role] Perform MLA floating transpose BMM binding, grouped SwiGLU/SiTU-MX contractions,
       and pre-contraction SubgraphDemandLedger freezing.
[Invariants] Contractions preserve work conservation and verify shipping ABI admission before replacing ops.
[Timeouts & Locks] Synchronous in-memory graph rewrites with no locks.
[Side-Effect Policy] Returns rewritten immutable RankOps and SubgraphDemandLedger records.
"""
from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import Final

from mindie_agent.sim.catalog.ops import gemm_op
from mindie_agent.sim.catalog.subgraph_obligations import freeze_pre_contraction_demand
from mindie_agent.sim.hub.abi_resolver import grouped_swiglu_abi, resolve_abi_registry
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ResolvedHardwareEnv,
    domain_id_text,
    parse_dtype_code,
)
from mindie_agent.sim.ir.conservation import NodeId, PortName
from mindie_agent.sim.ir.domain_types import DTypeFlops, SymbolName
from mindie_agent.sim.ir.hub_contracts import CannAbiSnapshot
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec, MxQuantEpilogueParams, mx_quant_terms
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph, LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    NormPointwiseSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.physical_plan import FloatingTransposePrecision, vector_semantic_work
from mindie_agent.sim.ir.subgraph_conservation import (
    CUBE_WORK_KINDS,
    PrecisionTransition,
    SemanticWorkItem,
    SubgraphDemandLedger,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.gated_activation import situ_vector_semantics
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import grouped_swiglu_candidate
from mindie_agent.sim.prediction.frontend.moe_router_builders import MX32_SCALE_GROUP
from mindie_agent.sim.prediction.fusion_regions import fold_fusion_execution
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.values.uses import consumer_index
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import OpSpec, declared_control_order
from mindie_agent.sim.schema.step import RankOps

from .abi_query import _abi_query
from .geometry import _scale_kind
from .logical import _logical_attributes, logical_nodes
from .scale_ports import _FUSED_MOE_MSD_SCALE_GROUP
from .semantics_vector import _semantic_dtype
from .specs_matrix_attn import _matrix_spec
from .types import (
    _FLOPS_PER_MAC,
    _GROUPED_SITU_MX,
    _MATRIX_SHAPE_RANK,
    _MSD_W4A8_FLOP_MULTIPLIER,
    _SCALE_OUTPUTS,
    _SITU_MX,
    _abi_dtype,
    _is_swiglu_quantize,
    _matrix_execution,
    _native_view_kind,
    _text,
    _Values,
)
from .values import _abi_ports, _inputs, _ordered_edges, _ports, _produced

_ABSORPTION_LINEAR_ROLES: Final[frozenset[str]] = frozenset({"key_absorption", "value_expansion"})
_GROUPED_OUTPUT_CATEGORY: Final[str] = "mla.o_a"


def _bind_floating_mla_transpose_bmm(
    entry: RankOps, hw: ResolvedHardwareEnv,
    witnesses: dict[tuple[int, str], FloatingTransposePrecision] | None = None,
) -> RankOps:
    """Bind floating operands for MLA transpose BMM callers."""
    by_id = {op.op_id: op for op in entry.ops}
    bypassed = set()
    rebound = False
    for op in entry.ops:
        matrix = _matrix_execution(op)
        abi = op.precision_abi.value if op.precision_abi.present else None
        if _native_view_kind(op) != "transpose_batchmatmul" or abi is None:
            continue
        floating_absorption = (
            hw.soc_arch == "A5"
            and op.execution.lowering.linear_role.text_or("") in _ABSORPTION_LINEAR_ROLES
            and abi.input_dtype == abi.weight_dtype
            and (abi.input_dtype == "int8" or (abi.input_dtype == "fp8_e4m3" and abi.linear_method != "mx_fp8"))
        )
        floating_grouped_output = domain_id_text(matrix.quant_category) == _GROUPED_OUTPUT_CATEGORY and (
            abi.linear_method == "w4a16"
            or (hw.soc_arch in {"A3", "A5"} and abi.input_dtype == "int8" and abi.weight_dtype in {"int8", "int4"})
            or (hw.soc_arch == "A5" and abi.input_dtype == abi.weight_dtype == "fp8_e4m3" and abi.linear_method != "mx_fp8")
        )
        if not (floating_absorption or floating_grouped_output):
            continue
        deps = op.deps
        conversion = ""
        if deps and (
            _text(op.ports.activation_producer) == "explicit_quantization"
            or ((producer := by_id.get(deps[0])) is not None and producer.family == "quantize")
        ):
            conversion, *other = deps
            deps = (*by_id[conversion].deps, *other)
            bypassed.add(conversion)
        rebound = True
        # SFA's weight loader supplies dense KV-B slices. The floating grouped
        # output caller binds dense w_uv weights as well.
        dtype = abi.output_dtype
        if witnesses is not None:
            dst_code = parse_dtype_code(dtype)
            witnesses[entry.replica, op.op_id] = FloatingTransposePrecision(
                PrecisionTransition(parse_dtype_code(abi.input_dtype), dst_code),
                PrecisionTransition(parse_dtype_code(abi.weight_dtype), dst_code),
                conversion,
            )
        quant = QuantSpec(name=dtype, weight_format=dtype, activation_format=dtype, native_format=dtype)
        m, n, k = op.local_shape
        grouped_weight = next((view for view in op.ports.native_tensor_views if view.port.value == "weight"), None)
        groups = grouped_weight.shape.value[0] if grouped_weight is not None and grouped_weight.shape.present else 1
        dense = gemm_op(
            op_id=op.op_id, deps=deps, stage=op.stage, layer=op.layer,
            requests=op.requests, m=m, n=n, k=k, quant=quant, category=domain_id_text(matrix.quant_category),
            phase=op.phase, family=op.family,
            weight_count=op.execution.lowering.matrix_groups.value_or(groups),
            semantic_shape=Slot.of(op.semantic_shape),
        )
        by_id[op.op_id] = replace(
            op, deps=deps, dtype=dense.dtype, layout=dense.layout, matrix_flops_typed=dense.matrix_flops_typed,
            precision_abi=dense.precision_abi, quant=dense.quant,
            ports=replace(op.ports, activation_producer=EMPTY_SLOT),
            execution=replace(op.execution, matrix=Slot.of(replace(
                matrix, mx_quant=EMPTY_SLOT, matrix_output_contract=EMPTY_SLOT,
                activation_scale_pack=EMPTY_SLOT, weight_scale_pack=EMPTY_SLOT,
            ))),
            vector_ops=0.0,
        )
    if not rebound:
        return entry
    consumed = {dependency for op in by_id.values() for dependency in op.deps}
    return replace(entry, ops=tuple(op for op in by_id.values() if op.op_id not in bypassed or op.op_id in consumed))


def _bind_grouped_swiglu(
    entry: RankOps, nodes: tuple[LogicalOpNode, ...], hw: ResolvedHardwareEnv,
    snapshot: CannAbiSnapshot, graph: LogicalModelGraph, symbols: frozenset[str],
) -> RankOps:
    """Contract only a closed gate-up/activation/quantizer with a verified caller ABI."""
    registry = resolve_abi_registry()
    entries_by_symbol = {
        sym: frozenset(row.entry_id for row in snapshot.entries if row.symbol_or_kernel == sym)
        for sym in symbols
    }
    by_id, consumers = consumer_index(entry.ops)
    node_by_id = {node.op_id: node for node in nodes}
    control_sources = {dep for op in entry.ops for dep in declared_control_order(op.ports)}
    removed: set[str] = set()
    control_aliases: dict[str, str] = {}
    replacements: dict[str, OpSpec] = {}
    for gate in entry.ops:
        gate_users = consumers.get(gate.op_id, ())
        if (
            gate.family != "grouped_gemm"
            or gate.execution.moe.expert_slot_weight_kind != Slot.of("gate_up")
            or not gate.precision_abi.present or len(gate.local_shape) != _MATRIX_SHAPE_RANK
            or len(gate_users) != 1
        ):
            continue
        _, activation = gate_users[0]
        activation_users = [
            item for item in consumers.get(activation.op_id, ())
            if activation.op_id in item[1].deps
            and activation.op_id not in declared_control_order(item[1].ports)
        ]
        scalar = activation.semantics.value if activation.semantics.present else None
        in_abi = _abi_dtype(gate.precision_abi.value.input_dtype)
        clipped_swiglu = (
            isinstance(scalar, NormPointwiseSemantics)
            and ((hw.soc_arch == "A5" and in_abi == "fp8_e4m3fn")
                 or (hw.soc_arch == "A3" and in_abi == "int8"))
            and scalar.activation.kind == "clipped_swiglu"
            and scalar.activation.alpha == 1.0 and scalar.activation.beta == 0.0
        )
        is_clipped = (
            (isinstance(scalar, NormPointwiseSemantics) and scalar.activation.kind == "clipped_swiglu")
            or activation.execution.pointwise.activation.text_or("") in {"swiglu_clamped", "swigluoai", "swiglustep"}
        )
        plain_swiglu = activation.family == "swiglu" and not is_clipped
        if (plain_swiglu or clipped_swiglu) and len(activation_users) == 1:
            _, tail = activation_users[0]
            members = [gate, activation, tail]
        elif _is_swiglu_quantize(activation):
            tail = activation
            members = [gate, tail]
        else:
            continue
        if (
            tail.family != "quantize" or tail.op_id not in node_by_id
            or any(right.deps != (left.op_id,) for left, right in zip(members[:-1], members[1:], strict=True))
            or any(
                not any(
                    group.role.text_or("") == "grouped_gate_up_activation_quant"
                    for group in op.execution.lowering.structure_subgraph_memberships
                )
                for op in members[:-1]
            )
            or any(op.ports.component_exit.value_or(False) or op.ports.published_call_output.present for op in members[:-1])
            or any(
                op.plan_required or op.source_boundary or op.link_bytes
                or (op.stage, op.layer, op.phase, op.stream, op.capture_replay.segment) != (
                    gate.stage, gate.layer, gate.phase, gate.stream, gate.capture_replay.segment
                )
                or op.capture_replay.graph_captured != gate.capture_replay.graph_captured
                for op in members
            )
        ):
            continue
        outputs = _produced(tail, by_id)
        rows, columns, _ = gate.local_shape
        if (
            len(outputs) != 2 or outputs[0]["logical_shape"] != [rows, columns // 2]
            or columns % 2 or outputs[1]["output"] not in _SCALE_OUTPUTS
        ):
            continue
        fused = grouped_swiglu_candidate(
            gate, tail, members, outputs, _matrix_execution(gate),
            _matrix_spec(gate, gate.dtype, EMPTY_SLOT, gate.family).mx_quant.value_or(MxQuantEpilogueParams()),
            _scale_kind(outputs[0]["dtype"], "", Slot.of(outputs[1])),
            clipped_activation=activation.semantics if clipped_swiglu else EMPTY_SLOT,
        )
        data, _ = _ordered_edges(fused, by_id)
        values = {dep: _produced(by_id[dep], by_id) for dep in data if dep in by_id}
        inputs: _Values = tuple(
            {**value, "layout_name": "FRACTAL_NZ"} if value["role"] == "weight" else value
            for value in _inputs(fused, data, values, by_id)
        )
        node = replace(
            node_by_id[tail.op_id], semantic_kind=fused.family,
            logical_attrs=_logical_attributes(fused, graph.checkpoint_quant.cache_state_abi),
        )
        query = _abi_query(
            node, hw, snapshot, graph, EMPTY_SLOT,
            tuple(_abi_ports(inputs, tuple(_ports(inputs, inputs=True)), matrix_inputs=True)),
            tuple(_abi_ports(outputs, tuple(_ports(outputs)))), fused, by_id,
        )
        if not query.present:
            continue
        gate_abi = grouped_swiglu_abi(hw.soc_arch, weight_dtype=_abi_dtype(gate.precision_abi.value.weight_dtype))
        gate_entries = entries_by_symbol.get(gate_abi.symbol) if gate_abi is not None else None
        if not gate_entries:
            continue
        verdict = registry.verify(query.value, entry_ids=gate_entries)
        if verdict.status == "admitted_shipping" and verdict.matched_entry_id in gate_entries:
            replacements[tail.op_id] = fused
            for member in members[:-1]:
                removed.add(member.op_id)
                if member.op_id in control_sources:
                    control_aliases[member.op_id] = tail.op_id
    if not removed:
        return entry
    rewritten_ops: list[OpSpec] = []
    for op in entry.ops:
        if op.op_id in removed:
            continue
        current = replacements.get(op.op_id, op)
        if control_aliases:
            if any(dep in control_aliases for dep in current.deps):
                remapped_list: list[str] = []
                for dep in current.deps:
                    target = control_aliases.get(dep, dep)
                    if target != current.op_id and target not in remapped_list:
                        remapped_list.append(target)
                current = replace(current, deps=tuple(remapped_list))
            if current.ports.control_edges.present:
                edges = current.ports.control_edges.value
                if any(edge.predecessor.value in control_aliases for edge in edges):
                    remapped_edges = tuple(
                        new_edge
                        for new_edge in (
                            replace(
                                edge,
                                predecessor=NodeId(control_aliases[edge.predecessor.value]),
                                rewritten_from=Slot.of(edge.predecessor),
                            )
                            if edge.predecessor.value in control_aliases else edge
                            for edge in edges
                        )
                        if new_edge.predecessor.value != current.op_id
                    )
                    current = replace(
                        current,
                        ports=replace(
                            current.ports,
                            control_edges=Slot.of(remapped_edges) if remapped_edges else EMPTY_SLOT,
                        ),
                    )
        rewritten_ops.append(current)
    return replace(entry, ops=tuple(rewritten_ops))


def _bind_situ_tensor_capacity(op: OpSpec, inputs: tuple[int, ...], outputs: tuple[int, ...]) -> OpSpec:
    matrix = replace(
        _matrix_execution(op), matrix_capacity_rows=Slot.of(outputs[0]),
        matrix_input_capacity_shape=Slot.of(inputs), matrix_output_capacity_shape=Slot.of(outputs),
    )
    geometry = tuple(
        replace(port, layout=Slot.of(TensorLayoutDeclaration(
            shape=port.shape, storage_shape=Slot.of((outputs[0], *port.shape.value[1:])), format="ND",
        )))
        for port in op.ports.tensor_outputs
    )
    return replace(op, ports=replace(op.ports, tensor_outputs=geometry), execution=replace(op.execution, matrix=Slot.of(matrix)))


def _bind_situ_mx(entry: RankOps, snapshot: CannAbiSnapshot, model: ModelSpec) -> RankOps:
    """Contract the admitted A5 SiTU caller and its E8M0 quantizer."""
    by_id, consumers = consumer_index(entry.ops)
    control_sources = {dep for op in entry.ops for dep in declared_control_order(op.ports)}
    removed: set[str] = set()
    replacements: dict[str, OpSpec] = {}
    for activation in entry.ops:
        users = consumers.get(activation.op_id)
        algebra = activation.semantics.value if activation.semantics.present else None
        if (
            activation.family != "situ" or len(activation.deps) != 1 or users is None or len(users) != 1
            or not isinstance(algebra, VectorSemantics) or not algebra.situ.present
            or activation.dtype != "bf16" or len(activation.local_shape) != 2
        ):
            continue
        situ = algebra.situ.value
        _, tail = users[0]
        if tail.family != "quantize" or tail.deps != (activation.op_id,):
            continue
        gate = by_id.get(activation.deps[0])
        if gate is None:
            continue
        outputs = _produced(tail, by_id)
        ports = tuple(_ports(outputs))
        rows, width = activation.local_shape
        if (
            len(ports) != 2 or ports[0].dtype not in {"fp8_e4m3", "fp8_e5m2"}
            or ports[1].dtype != "fp8_e8m0" or ports[0].logical_shape != (rows, width)
            or width % (2 * MX32_SCALE_GROUP) or ports[1].logical_shape != (rows, width // (2 * MX32_SCALE_GROUP), 2)
        ):
            continue
        grouped = False
        matrix = _matrix_execution(gate)
        matrix_spec: MatrixKernelSpec | None = None
        if (
            gate.family == "grouped_gemm" and gate.precision_abi.present and len(consumers[gate.op_id]) == 1
            and situ.linear_beta.value_or(0.0) > 0
        ):
            matrix_spec = _matrix_spec(gate, gate.dtype, EMPTY_SLOT, gate.family)
            grouped = (
                matrix_spec.grouped.present and matrix_spec.grouped.value.group_list_type != "key_value"
                and _abi_dtype(matrix_spec.dtype_a) == "fp8_e4m3fn" and _abi_dtype(matrix_spec.dtype_b) == "fp4_e2m1"
                and matrix_spec.n == 2 * width
                and matrix_spec.mx_quant.present and matrix_spec.mx_quant.value.weight_scale_group_size == MX32_SCALE_GROUP
                and _GROUPED_SITU_MX in snapshot.available_symbols
            )
        members: tuple[OpSpec, ...] = (gate, activation, tail) if grouped else (activation, tail)
        if any(
            member.op_id in control_sources or member.ports.component_exit.value_or(False)
            or member.ports.published_call_output.present or member.source_boundary or member.plan_required
            or member.link_bytes or (member.stage, member.layer, member.phase, member.stream, member.capture_replay.segment)
            != (tail.stage, tail.layer, tail.phase, tail.stream, tail.capture_replay.segment)
            for member in members[:-1]
        ):
            continue
        symbol, device = (_GROUPED_SITU_MX, "GroupedMatmulSituQuant") if grouped else (_SITU_MX, "SituMxQuant")
        if symbol not in snapshot.available_symbols:
            continue
        packed_shape = (rows, 2 * width)
        packed_bytes = prod(packed_shape) * 2
        packed = TensorPortContract(
            "packed", "ND", DTypeCode.BF16, packed_shape, packed_shape, packed_bytes, packed_bytes,
            onchip_ub_resident=grouped,
        )
        vector = situ_vector_semantics(packed, ports[0], situ, scales=Slot.of(ports[1]), group_size=MX32_SCALE_GROUP)
        if grouped and matrix_spec is not None:
            fused = grouped_swiglu_candidate(
                gate, tail, members, outputs, matrix, matrix_spec.mx_quant.value, "e8m0_block1x32",
                clipped_activation=Slot.of(vector),
            )
            precision = replace(fused.precision_abi.value, weight_layout="FRACTAL_NZ")
            fused = replace(fused, precision_abi=Slot.of(precision), quant=replace(
                fused.quant, precision_abi_signature=Slot.of(precision.abi_signature),
            ))
            fused = fused.with_execution(replace(fused.execution, matrix=Slot.of(replace(
                _matrix_execution(fused),
                mx_quant=Slot.of(replace(
                    _matrix_execution(fused).mx_quant.value, epilogue_activation="situ",
                    act_mx_scaled=True, weight_mx_scaled=True, act_mx_padded=True, weight_mx_padded=True,
                )),
            ))))
            tail_users = consumers.get(tail.op_id)
            if tail_users is not None and len(tail_users) == 1:
                _, down = tail_users[0]
                allocation = down.execution.moe.assignment_ledger
                if (
                    down.family == "grouped_gemm" and down.deps == (tail.op_id,)
                    and allocation.present and allocation.value.allocated_global_tokens.present
                    and 0 <= down.layer < len(model.layer_plans)
                ):
                    capacity = allocation.value.allocated_global_tokens.value * model.layer_plans[down.layer].top_k
                    if capacity > rows:
                        fused = _bind_situ_tensor_capacity(fused, (capacity, matrix_spec.k), (capacity, width))
                        _, output_width, input_width = down.local_shape
                        output_dtype = down.quant.output_format.text_or(down.dtype)
                        output = TensorGeometry(
                            down.ports.primary_output.value_or(PortName("output")), Slot.of(DTypeCode(output_dtype)),
                            Slot.of((down.local_shape[0], output_width)),
                        )
                        down = down.with_ports(replace(down.ports, tensor_outputs=(output,)))
                        replacements[down.op_id] = _bind_situ_tensor_capacity(
                            down, (capacity, input_width), (capacity, output_width),
                        )
        else:
            fused = replace(tail, deps=activation.deps, semantics=Slot.of(vector),
                            execution=fold_fusion_execution(tail, members, implementation=device))
        replacements[tail.op_id] = fused.with_execution(replace(
            fused.execution, lowering=replace(
                fused.execution.lowering, native_kind=Slot.of(SymbolName(device)),
                native_implementation=Slot.of(NativeCallDeclaration(abi_id=Slot.of(symbol), native_kinds=(device,))),
            ),
        ))
        removed.update(member.op_id for member in members[:-1])
    bound = {**by_id, **replacements}
    return replace(entry, ops=tuple(bound[op.op_id] for op in entry.ops if op.op_id not in removed)) if removed else entry


def _fused_expert_source_members(fused: OpSpec) -> tuple[OpSpec, ...]:
    geometry = fused.execution.moe.megamoe_geometry.value
    revised = []
    for member in fused.contraction_members:
        slot_kind = member.execution.moe.expert_slot_weight_kind.text_or("")
        if slot_kind in {"gate_up", "down"}:
            msd = geometry.gmm1_msd_w4a8 if slot_kind == "gate_up" else geometry.gmm2_msd_w4a8
            if msd:
                base_flops = (
                    sum(term.flops for term in member.matrix_flops_typed)
                    if member.matrix_flops_typed
                    else (
                        float(_FLOPS_PER_MAC * prod(member.local_shape))
                        if len(member.local_shape) == _MATRIX_SHAPE_RANK
                        else 0.0
                    )
                )
                flops = base_flops * _MSD_W4A8_FLOP_MULTIPLIER
                precision_abi = member.precision_abi
                if precision_abi.present and precision_abi.value.weight_block in {(), (1, 1)}:
                    updated_precision = replace(precision_abi.value, weight_block=(1, _FUSED_MOE_MSD_SCALE_GROUP))
                    member = replace(
                        member, flops=flops, matrix_flops_typed=(DTypeFlops(DTypeCode.INT4, flops),),
                        precision_abi=Slot.of(updated_precision),
                        quant=replace(member.quant, precision_abi_signature=Slot.of(updated_precision.abi_signature)),
                    )
                else:
                    member = replace(member, flops=flops, matrix_flops_typed=(DTypeFlops(DTypeCode.INT4, flops),))
        revised.append(member)
    return tuple(revised)


def _freeze_sources(
    graph: LogicalModelGraph, snapshot: tuple[RankOps, ...], topology: Topology, executable: tuple[RankOps, ...],
) -> SubgraphDemandLedger:
    expanded: list[RankOps] = []
    recovered: dict[tuple[int, str], LogicalOpNode] = {}
    for entry in snapshot:
        members = tuple(member for op in entry.ops for member in op.contraction_members)
        if not members:
            expanded.append(entry)
            continue
        ops = tuple(
            member for op in entry.ops for member in (
                _fused_expert_source_members(op) if op.contraction_members else (op,)
            )
        )
        member_ids = {member.op_id for member in members}
        recovered.update({
            (entry.replica, node.op_id): node
            for node in logical_nodes(ops, graph.phase, graph.checkpoint_quant.cache_state_abi)
            if node.op_id in member_ids
        })
        expanded.append(replace(entry, ops=ops))
    owners = {(entry.replica, op.stage) for entry in expanded for op in entry.ops}
    prolog_members = frozenset(
        (entry.replica, source) for entry in executable for op in entry.ops
        if op.execution.fusion.fusion_role.text_or("") == "mla_prolog"
        for source in op.contraction_source_ids
    )
    frozen = freeze_pre_contraction_demand(
        graph, expanded, die_by_replica_stage={owner: topology.ranks(*owner)[0] for owner in owners},
        contracted_nodes=recovered, fused_members=frozenset(recovered), prolog_members=prolog_members,
    )
    programs: dict[tuple[int, str], tuple[VectorTermBinding, ...]] = {}
    for entry in expanded:
        by_id = {op.op_id: op for op in entry.ops}
        for op in entry.ops:
            declaration = op.semantics.value if op.semantics.present else None
            if isinstance(declaration, VectorSemantics):
                programs[entry.replica, op.op_id] = declaration.terms
            elif op.family == "quantize" and len(op.deps) == 1 and op.deps[0] in by_id:
                source = by_id[op.deps[0]]
                upstream = source.semantics.value if source.semantics.present else None
                shape, scale = op.local_shape, op.quant.activation_scale_shape
                group = op.quant.activation_group_size.value_or(0)
                if (
                    isinstance(upstream, VectorSemantics) and upstream.situ.present and scale.present
                    and group == MX32_SCALE_GROUP and shape and shape[-1] % (2 * group) == 0
                    and op.quant.activation_scale_format.text_or("") == "fp8_e8m0"
                ):
                    programs[entry.replica, op.op_id] = mx_quant_terms(
                        "input", shape, scale.value, _semantic_dtype(op.quant.output_format.text_or(op.dtype)),
                        group, input_dtype=_semantic_dtype(source.dtype),
                    )
    if not programs:
        return frozen
    demands = []
    for item in frozen.entries:
        terms = programs.get((item.replica, item.source_id))
        if terms is not None and item.semantic_role == f"{item.source_id}:compute":
            vector = tuple(
                SemanticWorkItem(
                    f"{item.source_id}:{kind}:{dtype}", kind, dtype, amount, ("aiv_simd", "aiv_simt"),
                    replica=item.replica, pp_stage=item.pp_stage, die=item.die,
                )
                for (kind, dtype), amount in vector_semantic_work(terms).items()
            )
            item = replace(
                item, required_aiv_ops=sum(work.logical_ops for work in vector),
                semantic_work=(*tuple(work for work in item.semantic_work if work.kind in CUBE_WORK_KINDS), *vector),
            )
        demands.append(item)
    return SubgraphDemandLedger.from_entries(tuple(demands), lineage=frozen.lineage)
