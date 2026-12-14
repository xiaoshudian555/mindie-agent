# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Representation conversions and structural kernel fusion over SSA ``LogicalOpNode`` graphs."""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.compose.bindings import binding_origin
from mindie_agent.sim.ir import (
    ResolvedFeaturePlan,
    op_contracts,
    op_enums,
    op_execution_contracts,
    op_extended_contracts,
)
from mindie_agent.sim.ir.bindings import NodeId, PortName, domain_id_text, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName, dtype_flop_entries
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.graph_rewriter import PortRef, SubgraphRewriteSession
from mindie_agent.sim.ir.leaf_specs import group_quant_work
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.frontend import moe_ffn_rewrite as mfr
from mindie_agent.sim.prediction.frontend import norm_quant_rewrite as nqr
from mindie_agent.sim.prediction.frontend.mla_resource_fusion import _capture_segment_key_logical
from mindie_agent.sim.prediction.frontend.shared_expert_builders import lower_shared_experts
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, declared_field
from mindie_agent.sim.schema.json_wire import JsonValue
from mindie_agent.sim.schema.operators import OpSpec, replace_input_ports
from mindie_agent.sim.schema.stack import STACK_HOOKS, StackValue

from . import rewrite_mhc_rules as mhc
from .sharding import ffn_rules
from .sharding.local_tp import tp_mc2_overlap_fusion

if TYPE_CHECKING:
    from .frontend.software_bindings import Selection

    class _ApplyMatrixWrapper(Protocol):
        def __call__(
            self, ops: Sequence[OpSpec], implementation: str, options: _MatrixWrapperOptions,
            runtime: Software, /, *, local_tokens: int | None,
        ) -> tuple[OpSpec, ...]: ...

    class _ApplyMxMatrix(Protocol):
        def __call__(
            self, ops: Sequence[OpSpec], selection: Selection, /, *, local_tokens: int | None,
        ) -> tuple[OpSpec, ...]: ...


CaptureAssignment = tuple[bool | None, CaptureSegmentKey | None]
CaptureState = dict[str, CaptureAssignment]
_LoweringPass = Callable[[Sequence[OpSpec], str], Sequence[OpSpec]]
_LogicalPass = Callable[[Sequence[LogicalOpNode], str], Sequence[LogicalOpNode]]
_PostPassHook = Callable[[tuple[LogicalOpNode, ...], str, bool, bool], tuple[LogicalOpNode, ...]]
_BeforeMoeHook = Callable[[tuple[LogicalOpNode, ...]], tuple[LogicalOpNode, ...]]
_AfterPassesHook = Callable[[tuple[LogicalOpNode, ...], bool], tuple[LogicalOpNode, ...]]


class _LoweringOptions(TypedDict, total=False):
    passes: Mapping[str, _LoweringPass] | None
    resource_fusion: bool
    local_tokens: int | None
    skip_passes: Collection[str]
    preactivated: bool
    machine: Hardware | Mapping[str, StackValue] | None
    feature_plan: ResolvedFeaturePlan | None


TORCH_COMPILE_PASSES = frozenset({"norm_quant", "activation_quant", "gmm_swiglu_quant", "moe_tail_residual"})
NPUGRAPH_EX_PASSES = frozenset({"gmm_swiglu_quant", "moe_tail_residual"})
NATIVE_EXCLUSION_ROLES = MappingProxyType({
    "activation_quant": frozenset({"situ_quant", "grouped_gate_up_situ_quant", "grouped_gate_up_activation_quant"}),
    "mhc_boundary_pr": frozenset({"hc_pre", "hc_post"}),
    "mhc_boundary_ideal": frozenset({"hc_pre", "hc_post"}),
})
_LOW_PRECISION_ACTIVATION_FORMATS = frozenset({"int8", "int4", "fp8", "fp8_e4m3", "fp8_e5m2", "fp4", "fp4_e2m1", "mxfp8", "mxfp4"})
_STATIC_ACT_QUANT_PREFIX = "static_act_quant."
_STATIC_ROLE_BY_CATEGORY: Mapping[str, str] = MappingProxyType({
    "mla.q_a": "mla.q_a_proj", "mla.kv_a": "mla.kv_a_proj_with_mqa",
    "mla.q_b": "mla.q_b_proj", "mla.o": "mla.o_proj", "indexer.wq": "mla.q_b_proj",
})
_PHASE_DEP = re.compile(r"^(.*)\.(?:prefill|decode)_(\d+)(?:\.(.*))?$")
_SCALE_PORTS = frozenset({"activation_scales", "scale"})
_NON_ACTIVATION_PORTS = frozenset({"activation_scales", "scale", "group_list"})
_ROUTING_OUTPUT_PORTS = frozenset({"weights", "probs", "ids", "expert_idx", "inverse_indices", "group_list"})
NO_WORK, LOCAL_REDUCTION_SHARDS, COMPLETE_LOCAL_REDUCTION = 0, 1, "complete_local"
NO_PORTS: Mapping[str, str] = MappingProxyType({})


class _MatrixWrapperOptions:
    def __init__(self, options: Mapping[str, StackValue]) -> None:
        raw = options.get("projection_recipes", ())
        if not isinstance(raw, (list, tuple)):
            raise ModelingError("operator_array_expected:projection_recipes")
        if not all(isinstance(item, str) for item in raw):
            raise ModelingError("operator_text_expected:projection_recipes")
        self.projection_recipes = tuple(str(item) for item in raw)

    def text_list(self, key: str) -> tuple[str, ...]:
        if key == "projection_recipes":
            return self.projection_recipes
        raise ModelingError(f"matrix_wrapper_unknown_option:{key}")


@dataclass(frozen=True, slots=True)
class _ActivationScaleGeometry:
    group_size: int
    shape: tuple[int, ...]
    format: str
    byte_count: float


@dataclass(frozen=True, slots=True)
class _ResolvedMatmulInput:
    producer: str
    output_port: str
    read_dtype: str
    logical_shape: tuple[int, ...]
    storage_shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset: int
    read_bytes: float
    state_key: tuple[Hashable, ...]


def _native_group_members_logical(nodes: Sequence[LogicalOpNode], roles: Collection[str]) -> frozenset[str]:
    if not roles:
        return frozenset()
    return frozenset(n.op_id for g, _, g_nodes in fr.resolve_subgraph_groups_logical(nodes) if g.role.text_or("") in roles for n in g_nodes)


def _rewrite_outside_native_groups_logical(
    fn: _LogicalPass, nodes: Sequence[LogicalOpNode], source_dtype: str, excluded: Collection[str],
) -> tuple[LogicalOpNode, ...]:
    kept = tuple(n for n in nodes if n.op_id not in excluded)
    transformed = tuple(fn(kept, source_dtype))
    t_by_id = {n.op_id: n for n in transformed}
    rep_of: dict[str, str] = {}
    for n in transformed:
        for origin in n.execution.fusion.fused_origin_scopes:
            if origin.op_id not in t_by_id:
                rep_of.setdefault(origin.op_id, n.op_id)
    rebuilt = [fr.lookup_or(t_by_id, n.op_id, n) for n in nodes if n.op_id in t_by_id or n.op_id in excluded]
    seen = {n.op_id for n in rebuilt}
    rebuilt.extend(n for n in transformed if n.op_id not in seen)
    aliased = [
        replace(n, data_deps=deps, input_producers=prods) if deps != n.data_deps or prods != n.input_producers else n
        for n in rebuilt
        if (deps := tuple(dict.fromkeys(fr.lookup_or(rep_of, d, d) for d in n.data_deps))) is not None
        and (prods := tuple((i, fr.lookup_or(rep_of, p, p), port) for i, p, port in n.input_producers)) is not None
    ]
    removed = {n.op_id for n in kept} - set(t_by_id)
    return tuple(nodes) if any(d in removed for n in aliased for d in n.data_deps) else tuple(aliased)


def _clean_float_matmul_stale_scales_logical(node: LogicalOpNode) -> tuple[LogicalOpNode, bool]:
    if node.execution.lowering.program_kind.text_or("") != "matmul":
        return node, False
    q = node.quant
    act_fmt = q.activation_format.value.value if q.activation_format.present else fr.node_primary_dtype(node).value
    if act_fmt.lower().replace("-", "_") in _LOW_PRECISION_ACTIVATION_FORMATS:
        return node, False
    ex = node.execution
    if ex.operands.present and ex.operands.value.activation_scale_in_mte2.present:
        ex = replace(ex, operands=Slot.of(replace(ex.operands.value, activation_scale_in_mte2=EMPTY_SLOT)))
    return replace(node, execution=ex, quant=_clear_static_act_scales_logical(node).quant), True


def _clear_static_act_scales_logical(node: LogicalOpNode) -> LogicalOpNode:
    return replace(node, quant=replace(node.quant, activation_group_size=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT))


def _row_shape_logical(node: LogicalOpNode, shape: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    cap = node.capture
    active = cap.value.graph_active_query_rows.value_or(-1) if cap.present else -1
    physical = cap.value.graph_physical_query_rows.value_or(-1) if cap.present else -1
    seg = node.execution.operands.present and bool(node.execution.operands.value.activation_input_segments)
    if (shape and 0 <= active <= physical and shape[0] == physical and not node.execution.token_work.expected_rows.present
            and not node.execution.moe.routing_basis.present and not node.quant.packed_layout.present and not seg):
        return (active, *shape[1:]), shape
    return shape, shape


def _primary_output_name_logical(node: LogicalOpNode) -> str:
    if node.ports.primary_output.present:
        return node.ports.primary_output.value.value
    if node.semantic_kind in {"quantize", "rmsnorm_quant", "add_rmsnorm_quant"}:
        return "payload"
    if node.semantic_kind in {"rmsnorm", "add_rmsnorm", "layernorm", "normalization"}:
        return "norm"
    return node.logical_outputs[0].name if node.logical_outputs else "output"


def _select_node_output(node: LogicalOpNode | None, requested: str | None) -> tuple[TensorSpec | None, str]:
    if node is None or not node.logical_outputs:
        return None, ""
    if requested:
        if (spec := fr.node_output_spec(node, requested)) is not None:
            return spec, requested
        if requested == (pname := _primary_output_name_logical(node)):
            return node.logical_outputs[0], pname
    first = node.logical_outputs[0]
    return first, first.name if first.name != "output" else _primary_output_name_logical(node)


def _resolve_matmul_input_logical(
    node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], source_dtype: str, shape_rows: int, expected_rows: float, cols: int,
) -> _ResolvedMatmulInput:
    operands = node.execution.operands.value_or(op_extended_contracts.OperandExecutionDeclaration())
    if not node.data_deps and not (source_dtype or node.quant.input_format.present):
        raise ModelingError("activation_quantization_requires_typed_operand:" + node.op_id)
    grp_prod = operands.group_list_producer.value.value if operands.group_list_producer.present else ""
    act_deps = tuple(d for d in node.data_deps if d != grp_prod)
    ports_by_dep: dict[str, list[str]] = {}
    for prod, port in (
        ((r.producer.value, r.port.value) for r in node.ports.input_bindings.value) if node.ports.input_bindings.present
        else ((p, pt) for _, p, pt in node.input_producers)
    ):
        ports_by_dep.setdefault(prod, []).append(port)
    scale_prod = operands.activation_scale_producer.value.value if operands.activation_scale_producer.present else next(
        (d for d in act_deps if d in ports_by_dep and any(p in _SCALE_PORTS for p in ports_by_dep[d])), "",
    )
    payload_prod = node.ports.payload_producer.value.value if node.ports.payload_producer.present else ""
    payload_out = node.ports.source_output.value.value if node.ports.source_output.present else ""

    def _selected(dep_id: str) -> tuple[TensorSpec | None, str]:
        prod_n = by_id.get(dep_id)
        dep_ports = fr.lookup_or(ports_by_dep, dep_id, ())
        for p in (*(x for x in dep_ports if x not in _SCALE_PORTS), *dep_ports):
            if (res := _select_node_output(prod_n, p))[0] is not None:
                return res
        return _select_node_output(prod_n, None)

    if payload_prod:
        dep = payload_prod
    else:
        cands = tuple(d for d in act_deps if d != scale_prod) or act_deps
        port_dep = next((d for d in act_deps if d in ports_by_dep and any(p not in _NON_ACTIVATION_PORTS for p in ports_by_dep[d])), "")
        if node.semantic_kind in {"grouped_gemm", "grouped_moe"}:
            axis = -2 if operands.is_a_trans.value_or(False) else -1
            port_dep = next((d for d in cands if (s := _selected(d))[0] is not None and s[1] not in _ROUTING_OUTPUT_PORTS and len(s[0].shape) >= 2 and s[0].shape[axis] == cols), port_dep)
        dep = port_dep or (cands[0] if cands else "")
    spec, out_name = _select_node_output(by_id.get(dep), payload_out) if dep and payload_out else (None, "")
    if spec is None and dep:
        spec, out_name = _selected(dep)
    logical, storage = _row_shape_logical(node, (shape_rows, cols))
    exp_elems = expected_rows * cols if node.execution.token_work.expected_rows.present and expected_rows != shape_rows else None
    joined = operands.activation_concat_shape.present
    if operands.activation_concat_axis.present:
        view = node.ports.native_tensor_view
        if not view.present or not view.value.shape.present:
            raise ModelingError("activation_concat_requires_native_tensor_shape")
        logical, storage, joined = *_row_shape_logical(node, view.value.shape.value), True
    elif not joined and not payload_prod and len(act_deps) > 1 and (
        _PHASE_DEP.fullmatch(dep) or (node.role == "mixed" and domain_id_text(node.execution.matrix.value_or(op_extended_contracts.MatrixExecutionDeclaration()).quant_category) == "mla.o")
    ):
        joined = all(by_id.get(d) is not None and bool(by_id[d].logical_outputs) for d in dict.fromkeys(act_deps))
    strides: tuple[int, ...]
    state_key: tuple[Hashable, ...]
    if spec is None:
        read_dtype = (source_dtype if dep not in by_id and source_dtype else "") or node.quant.input_format.text_or("") or (node.quant.activation_format.value.value if node.quant.activation_format.present else "")
        if not read_dtype:
            raise ModelingError("activation_quantization_requires_typed_operand:" + node.op_id)
        out_name, strides, offset, lay_storage, state_key = "activation", (), 0, storage, (EMPTY_SLOT, EMPTY_SLOT)
    else:
        prod_node = by_id[dep]
        read_dtype, lay = spec.dtype.value, prod_node.ports.output_layout.value if prod_node.ports.output_layout.present else None
        strides, offset = (lay.strides, lay.offset) if lay is not None else ((), 0)
        lay_storage = lay.storage_shape.value if lay is not None and lay.storage_shape.present else storage
        state_key = (prod_node.ports.input_port_versions, prod_node.ports.materialization)
    read_bytes = (
        float(expected_rows * cols * dtype_bytes(read_dtype)) if (storage and logical and storage != logical and expected_rows == storage[0]) or not logical
        else (float(math.prod(logical)) if exp_elems is None else float(exp_elems)) * dtype_bytes(read_dtype)
    )
    return _ResolvedMatmulInput("" if joined else dep, out_name or "output", read_dtype, logical, lay_storage, strides, offset, read_bytes, state_key)


def _build_activation_quantizer_logical(
    node: LogicalOpNode, cols: int, shape_rows: int, expected_rows: float, resolved: _ResolvedMatmulInput,
    output_dtype: str, scale: _ActivationScaleGeometry, by_id: Mapping[str, LogicalOpNode], *, static_per_tensor: bool = False,
) -> LogicalOpNode:
    operands, src_low = node.execution.operands.value_or(op_extended_contracts.OperandExecutionDeclaration()), node.execution.lowering
    deps = node.data_deps[:operands.activation_concat_inputs.value_or(len(node.data_deps))]
    lowering = op_execution_contracts.OpLoweringContract(
        structure_block=src_low.structure_block, structure_role=src_low.structure_role,
        native_kind=Slot.of(SymbolName("AscendQuantV2")) if static_per_tensor else EMPTY_SLOT,
    )
    quant_contract = op_contracts.OpQuantContract(
        input_format=Slot.of(op_enums.parse_numeric_format(resolved.read_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(output_dtype)),
        activation_group_size=EMPTY_SLOT if static_per_tensor else Slot.of(scale.group_size),
        activation_scale_shape=EMPTY_SLOT if static_per_tensor else Slot.of(scale.shape),
        activation_scale_format=EMPTY_SLOT if static_per_tensor else Slot.of(op_enums.parse_scale_format(scale.format)),
        activation_scale_bytes=EMPTY_SLOT if static_per_tensor else Slot.of(scale.byte_count),
    )
    source_id = resolved.producer or (node.data_deps[0] if node.data_deps else "")
    source = by_id.get(source_id)
    sp_view = source is not None and source.sharding.sequence_parallel.present and source.ports.materialization.text_or("") == "view"
    in_b = () if sp_view else (op_contracts.PortBindingRecord(NodeId(source_id), PortName(resolved.output_port)),)
    in_spec = TensorSpec(resolved.output_port, resolved.logical_shape, parse_dtype_code(resolved.read_dtype), round(resolved.read_bytes))
    out_specs = (
        TensorSpec("payload", (shape_rows, cols), parse_dtype_code(output_dtype), round(expected_rows * cols * dtype_bytes(output_dtype))),
        *(() if static_per_tensor else (TensorSpec("activation_scales", scale.shape or ((shape_rows,) if shape_rows else ()), parse_dtype_code(scale.format), round(scale.byte_count)),)),
    )
    return LogicalOpNode(
        op_id=node.op_id + ".quantize", semantic_kind="quantize", layer_idx=node.layer_idx, role=node.role,
        logical_inputs=() if sp_view else (in_spec,), logical_outputs=out_specs, data_deps=deps, control_deps=(),
        quant_role=src_low.structure_role.value if src_low.structure_role.present else "quantize",
        input_producers=() if sp_view else ((0, source_id, resolved.output_port),), logical_attrs=LogicalOpAttributes(),
        ports=op_contracts.OpPortContract(primary_output=Slot.of(PortName("payload")), input_bindings=Slot.of(in_b) if in_b else EMPTY_SLOT),
        quant=quant_contract, capture=node.capture, stage=node.stage, requests=node.requests, stream=node.stream,
        source_boundary="kernel" if static_per_tensor else "",
        execution=op_execution_contracts.OpExecutionContract(
            token_work=op_execution_contracts.OpTokenWorkContract(expected_rows=node.execution.token_work.expected_rows), lowering=lowering,
            operands=Slot.of(op_extended_contracts.OperandExecutionDeclaration(activation_concat_inputs=operands.activation_concat_inputs, activation_concat_shape=operands.activation_concat_shape)),
        ),
    )


def activation_quantization_logical(
    nodes: Sequence[LogicalOpNode], source_dtype: str, *, static_roles: Collection[str] = (),
) -> tuple[LogicalOpNode, ...]:
    """Insert deduplicated dynamic or static per-tensor activation quantizers in pure SSA."""
    result: list[LogicalOpNode] = []
    conversions: dict[tuple[Hashable, ...], LogicalOpNode] = {}
    by_id = {n.op_id: n for n in nodes}
    mlapo_members = (
        {m.value for it in nodes if it.execution.lowering.native_call.present
         and "MlaPreprocess" in it.execution.lowering.native_call.value.native_kinds
         for sg in it.execution.lowering.structure_subgraphs
         if sg.role.text_or("") == "mla_prolog" and sg.key.endswith(".mla_prolog") for m in sg.member_ids}
        if static_roles else set()
    )
    for node in nodes:
        node, is_float = _clean_float_matmul_stale_scales_logical(node)
        quant = node.quant
        scale_b = quant.activation_scale_bytes.value_or(0.0)
        if is_float or bool(node.source_boundary) or node.execution.lowering.program_kind.text_or("") != "matmul" or node.ports.activation_producer.present or not scale_b:
            result.append(node)
            continue
        rows, _, cols = fr.node_matrix_shape(node)
        decl_exp = node.execution.token_work.expected_rows
        expected_rows = decl_exp.value_or(float(rows))
        shape_rows = int(math.ceil(expected_rows)) if expected_rows > 0 else 0
        compute_dt = quant.compute_format.text_or(fr.node_primary_dtype(node).value)
        output_dtype = quant.activation_format.value.value if quant.activation_format.present else compute_dt
        scale = _ActivationScaleGeometry(quant.activation_group_size.value_or(0), quant.activation_scale_shape.value_or(()), quant.activation_scale_format.text_or(""), scale_b)
        resolved = _resolve_matmul_input_logical(node, by_id, source_dtype, shape_rows, expected_rows, cols)
        cat = domain_id_text(node.execution.matrix.value.quant_category) if node.execution.matrix.present else ""
        is_static = bool(static_roles) and output_dtype == "int8" and scale.group_size in (0, cols) and not node.ports.packed_projection_slices and _STATIC_ROLE_BY_CATEGORY.get(cat) in static_roles
        if is_static and node.op_id in mlapo_members:
            result.append(_clear_static_act_scales_logical(node))
            continue
        sig: tuple[Hashable, ...] = (
            node.data_deps, node.stage, node.role, node.layer_idx, node.requests, node.stream, rows, cols, compute_dt,
            source_dtype, resolved.read_dtype, output_dtype, scale, decl_exp.present, expected_rows, resolved.producer,
            resolved.output_port, resolved.strides, resolved.offset, resolved.storage_shape, resolved.state_key, resolved.read_bytes, is_static,
        )
        if node.stream in {"dsa_kv_stream", "dsa_indexer_aux"} and sig not in conversions:
            ctrl = {e.predecessor.value for e in node.ports.control_edges.value_or(())}
            primary_sig = (tuple(d for d in node.data_deps if d not in ctrl) if ctrl else node.data_deps, *sig[1:5], "", *sig[6:])
            if primary_sig in conversions:
                sig = primary_sig
        if sig not in conversions:
            q_new = _build_activation_quantizer_logical(node, cols, shape_rows, expected_rows, resolved, output_dtype, scale, by_id, static_per_tensor=is_static)
            result.append(q_new)
            conversions[sig] = q_new
        q_node = conversions[sig]
        old_prod = resolved.producer or (node.data_deps[0] if node.data_deps else "")
        operands = node.execution.operands.value_or(op_extended_contracts.OperandExecutionDeclaration())
        part_cnt = operands.activation_concat_inputs.value_or(0)
        conv_deps = set(node.data_deps[:part_cnt]) if part_cnt else {old_prod}
        ret_deps = tuple(dict.fromkeys((q_node.op_id, *(d for d in node.data_deps if d not in conv_deps))))
        prod_id = NodeId(q_node.op_id)
        new_b = (
            *(b for b in node.ports.input_bindings.value_or(()) if b.producer.value not in conv_deps),
            op_contracts.PortBindingRecord(prod_id, PortName("payload")),
            *(() if is_static else (op_contracts.PortBindingRecord(prod_id, PortName("activation_scales")),)),
        )
        kept = [(i, p, port) for i, p, port in node.input_producers if p not in conv_deps]
        new_in = [node.logical_inputs[i] for i, _, _ in kept if i < len(node.logical_inputs)]
        new_pr = [(idx, p, port) for idx, (_, p, port) in enumerate(kept)]
        for sp in q_node.logical_outputs:
            new_pr.append((len(new_in), q_node.op_id, sp.name))
            new_in.append(sp)
        consumer = replace(
            node, data_deps=ret_deps, logical_inputs=tuple(new_in), input_producers=tuple(new_pr),
            ports=replace(node.ports, activation_producer=Slot.of(prod_id), input_bindings=Slot.of(new_b)),
            execution=replace(node.execution, operands=Slot.of(replace(
                operands, activation_concat_inputs=EMPTY_SLOT, activation_concat_shape=EMPTY_SLOT,
                activation_scale_in_mte2=EMPTY_SLOT if is_static else operands.activation_scale_in_mte2,
            ))),
        )
        result.append(_clear_static_act_scales_logical(consumer) if is_static else consumer)
    return tuple(result)


def online_indexer_topk_logical(nodes: Sequence[LogicalOpNode], source_dtype: str) -> tuple[LogicalOpNode, ...]:
    """Contract single-shard local indexer score + topk pairs via ``ir.graph_rewriter``."""
    del source_dtype
    work = tuple(nodes)
    by_id, users = {n.op_id: n for n in work}, fr.node_users_map(work)
    rewrites: list[tuple[str, str, LogicalOpNode]] = []
    for topk in work:
        if topk.semantic_kind != "topk" or bool(topk.source_boundary) or len(topk.data_deps) != LOCAL_REDUCTION_SHARDS:
            continue
        score = by_id.get(topk.data_deps[NO_WORK])
        if score is None or bool(score.source_boundary) or score.semantic_kind != "indexer" or users[score.op_id] != [topk.op_id] or score.stage != topk.stage or score.stream != topk.stream:
            continue
        attn = score.execution.attention
        if (attn.index_score_shards.value_or(0) != LOCAL_REDUCTION_SHARDS or attn.index_context_partitions.value_or(0) != LOCAL_REDUCTION_SHARDS
                or attn.index_candidate_filter.value_or(False) or attn.index_head_reduction.text_or("") != COMPLETE_LOCAL_REDUCTION
                or _capture_segment_key_logical(score) != _capture_segment_key_logical(topk)):
            continue
        rewrites.append((score.op_id, topk.op_id, replace(
            topk, semantic_kind="indexer", data_deps=score.data_deps, control_deps=score.control_deps,
            logical_inputs=score.logical_inputs, input_producers=score.input_producers,
            ports=replace(topk.ports, input_bindings=score.ports.input_bindings),
            execution=fr.fold_fusion_execution_logical(topk, (score, topk), implementation="index_online_topk"),
            quant=replace(topk.quant, output_format=Slot.of("int32")), provenance=topk.provenance.merged(score.provenance),
        )))
    if not rewrites:
        return work
    session = SubgraphRewriteSession(work)
    for score_id, topk_id, fused in rewrites:
        cur = session.by_id
        if score_id not in cur or topk_id not in cur:
            continue
        cs, ct = cur[score_id], cur[topk_id]
        cf = replace(fused, data_deps=cs.data_deps, control_deps=cs.control_deps, logical_inputs=cs.logical_inputs, input_producers=cs.input_producers, ports=replace(fused.ports, input_bindings=cs.ports.input_bindings))
        out_map = {**{PortRef(NodeId(score_id), PortName(s.name)): PortRef(NodeId(topk_id), PortName(ct.logical_outputs[0].name)) for s in cs.logical_outputs}, **{PortRef(NodeId(topk_id), PortName(s.name)): PortRef(NodeId(topk_id), PortName(s.name)) for s in ct.logical_outputs}}
        fr.apply_subgraph_rewrite_session(session, (cs, ct), (cf,), out_map, preserve_shape=False, preserve_dtype=False, execution_aliases={score_id: topk_id, topk_id: topk_id})
    return session.result()


def _append_control_deps_logical(node: LogicalOpNode, preds: Iterable[str]) -> LogicalOpNode:
    edges = list(node.ports.control_edges.value_or(()))
    deps, ctrl, changed = list(node.data_deps), list(node.control_deps), False
    for pred in preds:
        if pred not in deps:
            deps.append(pred)
            changed = True
        if pred not in ctrl:
            ctrl.append(pred)
            changed = True
        if (edge := op_contracts.ControlEdgeRecord(NodeId(pred))) not in edges:
            edges.append(edge)
            changed = True
    return replace(node, data_deps=tuple(deps), control_deps=tuple(ctrl), ports=replace(node.ports, control_edges=Slot.of(tuple(edges)))) if changed else node


def insert_representations_logical(nodes: Sequence[LogicalOpNode], runtime: Software, source_dtype: str) -> tuple[tuple[LogicalOpNode, ...], bool]:
    """Insert representation/quantizer SSA nodes and DSA stream barriers."""
    inserted = False
    result = tuple(
        replace(n, stream="") if n.stream == "shared_stream" and (n.role == "draft" or (n.capture.present and n.capture.value.producer_scope == "draft")) else n
        for n in nodes
    )
    if any(n.stream == "dsa_kv_stream" for n in result):
        by_id = {n.op_id: n for n in result}
        result = tuple(
            _append_control_deps_logical(n, (hc_id,))
            if (n.stream == "dsa_kv_stream" and n.op_id.endswith((".kv_a", ".index_weights", ".compress_input_cast", ".compress_values", ".compress_gates"))
                and (norm := by_id.get(f"{n.op_id.rsplit('.', 1)[0]}.norm1")) is not None and norm.data_deps
                and (hc_id := norm.data_deps[0]).endswith(".attention.hc_mix") and hc_id in by_id)
            else n for n in result
        )
    static_roles = frozenset(k.removeprefix(_STATIC_ACT_QUANT_PREFIX) for k, v in runtime.tensor_layouts.items()
                             if isinstance(k, str) and k.startswith(_STATIC_ACT_QUANT_PREFIX) and v == "static_per_tensor")
    for name in runtime.lowering_passes:
        if name == "activation_quantization":
            result, inserted = activation_quantization_logical(result, source_dtype, static_roles=static_roles), True
    if any(n.stream == "dsa_kv_stream" for n in result):
        tails: dict[str, list[str]] = {}
        weights: dict[str, str] = {}
        for n in result:
            if n.stream == "dsa_kv_stream":
                pfx, _, sfx = n.op_id.rpartition(".")
                if sfx in {"index_weights", "index_weights_fp32", "index_weights_fp16", "index_weights_scale"}:
                    weights[pfx] = n.op_id
                elif sfx in {"kv_store", "compressed_store"}:
                    tails.setdefault(pfx, []).append(n.op_id)
        for pfx, w_id in weights.items():
            tails.setdefault(pfx, []).append(w_id)
        if tails:
            has_inv = {n.op_id.rpartition(".")[0] for n in result if n.op_id.endswith(".output_inverse_rotary")}
            seen, joined = set[str](), list[LogicalOpNode]()
            for n in result:
                pfx, _, sfx = n.op_id.rpartition(".")
                if (sfx == "output_inverse_rotary" if pfx in has_inv else sfx in {"grouped_output_a", "o_proj"}) and pfx in tails and pfx not in seen:
                    seen.add(pfx)
                    n = _append_control_deps_logical(n, tails[pfx])
                joined.append(n)
            result = tuple(joined)
    return result, inserted


def _resolve_runtime_arch_family(runtime: Software | None, machine: Hardware | Mapping[str, StackValue] | None = None) -> str:
    cands: list[StackValue | None] = []
    if machine is not None:
        cands.extend((machine.get("arch_family"), machine.get("architecture"), machine.get("sku")) if isinstance(machine, Mapping) else (machine.arch_family, machine.sku))
    entries = runtime.metadata if runtime is not None else ()
    cands.append(next(iter(declared_field(entries, "arch_family").entries), None))
    if isinstance((va := declared_field(entries, "va_profile").value_or({})), Mapping):
        cands.extend((va.get("hardware_arch"), va.get("sku")))
    for raw in cands:
        low = str(raw or "").strip().lower()
        if low in {"a5", "arch35", "dav_3510"} or low.startswith(("ascend950", "ascend910_95")):
            return "a5"
        if low in {"a3", "arch22"} or low.startswith("ascend910_93"):
            return "a3"
        if low in {"a2", "arch20"} or low.startswith("ascend910b"):
            return "a2"
    return ""


def _fp32_residual_enabled(entries: Sequence[tuple[str, StackValue]]) -> bool:
    report = declared_field(entries, "feature_track_report").value_or({})
    if not isinstance(report, Mapping):
        return False
    for k in ("active_mechanisms", "unmerged_pr_mechanisms"):
        items = report.get(k)
        if (isinstance(items, Sequence) and not isinstance(items, str)
                and any(isinstance(m, Mapping) and (m.get("id") or m.get("mechanism_id")) == "fp32_residual_norm_fusion" for m in items)):
            return True
    return False


def _validate_hccl_arch_compatibility(runtime: Software | None, machine: Hardware | Mapping[str, StackValue] | None = None) -> None:
    bindings = runtime.kernels.get("hccl") if runtime is not None else None
    if not isinstance(bindings, Mapping) or not bindings or (arch := _resolve_runtime_arch_family(runtime, machine=machine)) not in {"a2", "a3"}:
        return
    for coll, raw in bindings.items():
        if isinstance(raw, (dict, FrozenJsonMapping)) and (exp := str(raw.get("expansion") or "").strip().upper()).startswith("CCU"):
            raise ModelingError(f"hccl_ccu_unsupported_on_arch:{arch.upper()}:{coll}:{exp}")


def _resolve_native_fusion_options(
    runtime: Software, *, local_tokens: int | None, feature_plan: ResolvedFeaturePlan | None,
) -> Mapping[str, JsonValue] | None:
    from .frontend.software_bindings import select

    bindings = raw if isinstance((raw := runtime.kernels.get("lowerings")), Mapping) else {}
    native = select(bindings, "native_fusion")
    if native is None:
        return None
    entries = runtime.metadata
    spine = declared_field(entries, "single_spine").value_or({})
    role = declared_field(entries, "deployment_role").value_or("") or (spine.get("deployment_mode") if isinstance(spine, Mapping) else "")
    mla_enabled = feature_plan.fusions.mla_prolog_enabled if feature_plan is not None else role != "pd_prefill"
    suppressed = {"mla_prolog"} if not mla_enabled or local_tokens == 0 else set()
    dec_roles = native.options.get("roles")
    roles = tuple(r for r in dec_roles if isinstance(r, str)) if isinstance(dec_roles, (list, tuple)) else ()
    if suppressed.intersection(roles):
        opts = dict(native.options)
        roles = tuple(name for name in roles if name not in suppressed)
        if not roles:
            return None
        opts["roles"] = list(roles)
        for key in ("program_profiles", "program_options", "traffic_profile"):
            if isinstance((val := opts.get(key)), dict):
                opts[key] = {k: v for k, v in val.items() if k not in suppressed}
        return opts
    return native.options


def apply_resource_fusion_logical(
    nodes: Sequence[LogicalOpNode], runtime: Software, *, local_tokens: int | None = None,
    public_outputs: tuple[str, ...] = (), feature_plan: ResolvedFeaturePlan | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Contract declared native resource-fusion subgraphs on a pure SSA graph."""
    work = tuple(nodes)
    options = _resolve_native_fusion_options(runtime, local_tokens=local_tokens, feature_plan=feature_plan)
    if options is None:
        return work
    from .frontend.mla_resource_fusion import lower_native_fusions_logical

    return lower_native_fusions_logical(work, runtime, options, public_outputs=public_outputs,
                                        binding_required=binding_origin(runtime, "lowerings", "native_fusion") == "caller")


LOWERING_PASSES_LOGICAL: Mapping[str, _LogicalPass] = MappingProxyType({
    "activation_quantization": activation_quantization_logical,
    "norm_quant": nqr.norm_quant_logical,
    "residual_norm": nqr.residual_norm_logical,
    "indexer_online_topk": online_indexer_topk_logical,
    "mhc_boundary_pr": partial(mhc.mhc_boundary_fusion_overlap_logical, max_rows=mhc.MHC_DEFAULT_CUTOFF_ROWS, require_captured=True),
    "mhc_boundary_ideal": partial(mhc.mhc_boundary_fusion_overlap_logical, max_rows=0, require_captured=False),
    "activation_quant": mfr.activation_quant_fusion_logical,
    "gmm_swiglu_quant": mfr.gmm_swiglu_quant_fusion_logical,
    "qkv_norm_rope": mhc.qkv_norm_rope_fusion_logical,
    "kda_in_kernel_l2norm": mhc.kda_in_kernel_l2norm_logical,
    "gdn_projection_overlap": mhc.gdn_projection_overlap_logical,
    "moe_tail_residual": mfr.moe_tail_residual_fusion_logical,
})


def lower_implementations_logical(
    nodes: Sequence[LogicalOpNode], runtime: Software, source_dtype: str, *,
    passes: Mapping[str, _LogicalPass] | None = None, resource_fusion: bool = True,
    local_tokens: int | None = None, capture_state: CaptureState | None = None,
    skip_passes: Collection[str] = (), preactivated: bool = False,
    machine: Hardware | Mapping[str, StackValue] | None = None, feature_plan: ResolvedFeaturePlan | None = None,
    _before_moe_hook: _BeforeMoeHook | None = None, _post_pass_hook: _PostPassHook | None = None,
    _after_passes_hook: _AfterPassesHook | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Single-truth lowering pass scheduler over SSA ``LogicalOpNode`` graphs."""
    from .frontend.software_bindings import select

    work = tuple(nodes)
    bindings = raw if isinstance((raw := runtime.kernels.get("lowerings")), Mapping) else {}
    consumers, ext_out = nqr._norm_quant_domain(runtime.kernels)
    registry: dict[str, _LogicalPass] = {**LOWERING_PASSES_LOGICAL, "norm_quant": partial(nqr.norm_quant_logical, consumers=consumers, external_output=ext_out), **(passes or {})}
    act_q = bool(preactivated)
    native = select(bindings, "native_fusion")
    sel_roles = native.options.get("roles") if native else None
    native_roles = {r for r in sel_roles if isinstance(r, str)} if isinstance(sel_roles, (list, tuple)) else set()
    en_compile = runtime.enable_torch_compile
    en_ex = en_compile and runtime.enable_npugraph_ex
    entries = runtime.metadata
    qkv_fx = declared_field(entries, "qkv_norm_rope_mode").value_or("") == "fx"
    lpasses = tuple(runtime.lowering_passes)
    before_moe = _before_moe_hook
    for idx, name in enumerate(lpasses):
        if name in skip_passes or (name in TORCH_COMPILE_PASSES and not en_compile) or (name in NPUGRAPH_EX_PASSES and not en_ex) or (name == "qkv_norm_rope" and qkv_fx and not en_ex):
            continue
        if before_moe is not None and act_q and name in {"activation_quant", "gmm_swiglu_quant"}:
            work, before_moe = before_moe(work), None
        ex_roles = NATIVE_EXCLUSION_ROLES.get(name)
        excluded = _native_group_members_logical(work, NATIVE_EXCLUSION_ROLES[name]) if name == "mhc_boundary_pr" else (_native_group_members_logical(work, ex_roles & native_roles) if ex_roles else frozenset())
        act_q |= name == "activation_quantization"
        if name not in registry:
            continue
        if passes is None and name in {"norm_quant", "residual_norm"}:
            st = {k: (c, s) for k, (c, s) in capture_state.items() if c is not None and s is not None} if capture_state is not None else None
            tx: Sequence[LogicalOpNode] = nqr.norm_quant_logical(work, source_dtype, consumers=consumers, external_output=ext_out, capture_state=st) if name == "norm_quant" else nqr.residual_norm_logical(work, source_dtype, capture_state=st)
        elif excluded:
            tx = _rewrite_outside_native_groups_logical(registry[name], work, source_dtype, excluded)
        else:
            tx = registry[name](work, source_dtype)
        work = tuple(tx)
        pend_res = "residual_norm" in lpasses[idx + 1:] and "residual_norm" not in skip_passes and ("residual_norm" not in TORCH_COMPILE_PASSES or en_compile)
        if _post_pass_hook is not None:
            work = _post_pass_hook(work, name, act_q, pend_res)
    if _after_passes_hook is not None:
        work = _after_passes_hook(work, act_q)
    else:
        arch, spine = _resolve_runtime_arch_family(runtime, machine=machine), declared_field(entries, "single_spine").value_or({})
        work = nqr.lower_standalone_unit_offset_norms_logical(
            work, arch=arch, fp32_residual=_fp32_residual_enabled(entries),
            mrope_qk_shift=(arch == "a5" or (isinstance(spine, Mapping) and spine.get("workload_domain") == "vlm")),
        )
    return apply_resource_fusion_logical(work, runtime, local_tokens=local_tokens, feature_plan=feature_plan) if resource_fusion else work


# ---------------------------------------------------------------------------
# TEMP_B2_TO_B4_BRIDGE: Thin OpSpec public wrappers (deleted in Wave B3/B4)
# ---------------------------------------------------------------------------

def _project_activation_quantization_bridge(
    rw: Sequence[LogicalOpNode], orig_ops: Sequence[OpSpec], orig_nodes: Sequence[LogicalOpNode],
) -> list[OpSpec]:
    orig_by_id = {op.op_id: op for op in orig_ops}
    out: list[OpSpec] = []
    for op, node in zip(fr.bridge_logical_to_ops(rw, orig_ops, orig_nodes), rw, strict=True):
        if node.op_id in orig_by_id or node.semantic_kind != "quantize" or not node.op_id.endswith(".quantize") or (parent := orig_by_id.get(node.op_id[:-len(".quantize")])) is None:
            out.append(op)
            continue
        rows, _, cols = parent.local_shape
        exp_r = node.execution.token_work.expected_rows.value_or(float(rows))
        sh_r = int(math.ceil(exp_r)) if exp_r > 0 else 0
        rd_dt, out_dt = node.quant.input_format.text_or(parent.dtype), node.quant.output_format.text_or(parent.dtype)
        is_static = node.source_boundary == "kernel"
        rd_b = float(node.logical_inputs[0].logical_bytes) if node.logical_inputs else float(exp_r * cols * dtype_bytes(rd_dt))
        out_b = exp_r * cols * dtype_bytes(out_dt) + (0.0 if is_static else node.quant.activation_scale_bytes.value_or(0.0))
        q_alu, q_red = group_quant_work(exp_r, cols, node.quant.activation_group_size.value_or(0))
        q_op = replace(vector_op(
            op_id=node.op_id, deps=node.data_deps, stage=node.stage, layer=node.layer_idx, requests=node.requests,
            elements=rows * cols, ops_per_element=0, vector_ops_override=Slot.of(q_alu if is_static else q_alu + q_red),
            dtype=rd_dt, family="quantize", phase=parent.phase, recipe="dynamic_quantize", shape=Slot.of((sh_r, cols)),
            read_bytes_override=Slot.of(rd_b), write_bytes_override=Slot.of(out_b),
            returns=() if is_static else ("activation_scales",), capture=node.capture, execution=node.execution,
            ports=op_contracts.OpPortContract(primary_output=Slot.of(PortName("payload"))), quant_contract=node.quant,
        ), stream=node.stream, source_boundary=node.source_boundary)
        out.append(replace_input_ports(q_op, node.ports.input_bindings.value) if node.ports.input_bindings.present else q_op)
    return out


def activation_quantization(ops: Sequence[OpSpec], source_dtype: str, *, static_roles: Collection[str] = ()) -> list[OpSpec]:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec stream to ``activation_quantization_logical``."""
    orig = fr.bridge_ops_to_logical(ops)
    rw = activation_quantization_logical(orig, source_dtype, static_roles=static_roles)
    return list(ops) if rw == orig else _project_activation_quantization_bridge(rw, ops, orig)


def online_indexer_topk(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec stream to ``online_indexer_topk_logical``."""
    orig = fr.bridge_ops_to_logical(ops)
    rw = online_indexer_topk_logical(orig, source_dtype)
    if rw == orig:
        return list(ops)
    orig_by_id = {op.op_id: op for op in ops}
    out: list[OpSpec] = []
    for op, node in zip(fr.bridge_logical_to_ops(rw, ops, orig), rw, strict=True):
        m_ids = node.execution.fusion.fused_members
        if len(m_ids) == 2 and m_ids[0] in orig_by_id and m_ids[1] in orig_by_id and node.op_id == m_ids[1]:
            sc, tk = orig_by_id[m_ids[0]], orig_by_id[m_ids[1]]
            sc_b = float(sc.mte3_bytes)
            hbm = sc.hbm_bytes + tk.hbm_bytes - sc_b - tk.mte2_bytes
            if sc_b != float(tk.mte2_bytes) or hbm < NO_WORK:
                return list(ops)
            mat: dict[str, float] = {}
            for item in (sc, tk):
                for dt, amt in (dict(item.matrix_flops) or ({item.dtype: item.flops} if item.flops else {})).items():
                    mat[dt] = fr.lookup_or(mat, dt, NO_WORK) + amt
            out.append(replace(
                op, recipe="index_online_topk", dtype=sc.dtype, flops=sc.flops + tk.flops,
                matrix_flops_typed=dtype_flop_entries(sorted(mat.items())), vector_ops=sc.vector_ops + tk.vector_ops,
                hbm_bytes=hbm, mte2_bytes=sc.mte2_bytes, mte3_bytes=tk.mte3_bytes,
                provenance=node.provenance.with_entry("removed_score_roundtrip_bytes", str(sc_b + tk.mte2_bytes)),
            ))
        else:
            out.append(op)
    return out


LOWERING_PASSES: Mapping[str, _LoweringPass] = MappingProxyType({
    "activation_quantization": activation_quantization, "norm_quant": nqr.norm_quant, "residual_norm": nqr.residual_norm,
    "indexer_online_topk": online_indexer_topk,
    "mhc_boundary_pr": partial(mhc.mhc_boundary_fusion_overlap, max_rows=mhc.MHC_DEFAULT_CUTOFF_ROWS, require_captured=True),
    "mhc_boundary_ideal": partial(mhc.mhc_boundary_fusion_overlap, max_rows=0, require_captured=False),
    "activation_quant": ffn_rules.activation_quant_fusion, "gmm_swiglu_quant": ffn_rules.gmm_swiglu_quant_fusion,
    "qkv_norm_rope": mhc.qkv_norm_rope_fusion, "kda_in_kernel_l2norm": mhc.kda_in_kernel_l2norm,
    "gdn_projection_overlap": mhc.gdn_projection_overlap, "moe_tail_residual": ffn_rules.moe_tail_residual_fusion,
    "tp_mc2_overlap": tp_mc2_overlap_fusion,
})


def insert_representations(ops: Iterable[OpSpec], runtime: Software, source_dtype: str) -> tuple[tuple[OpSpec, ...], bool]:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec stream to ``insert_representations_logical``."""
    orig_ops = tuple(ops)
    orig = fr.bridge_ops_to_logical(orig_ops)
    rw, inserted = insert_representations_logical(orig, runtime, source_dtype)
    return (orig_ops, inserted) if rw == orig else (tuple(_project_activation_quantization_bridge(rw, orig_ops, orig)), inserted)


def apply_resource_fusion(
    ops: tuple[OpSpec, ...], runtime: Software, *, local_tokens: int | None = None,
    public_outputs: tuple[str, ...] = (), feature_plan: ResolvedFeaturePlan | None = None,
) -> tuple[OpSpec, ...]:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec stream to ``apply_resource_fusion_logical``."""
    options = _resolve_native_fusion_options(runtime, local_tokens=local_tokens, feature_plan=feature_plan)
    if options is None:
        return tuple(ops)
    orig = fr.bridge_ops_to_logical(ops)
    rw = apply_resource_fusion_logical(orig, runtime, local_tokens=local_tokens, public_outputs=public_outputs, feature_plan=feature_plan)
    if rw == orig:
        return tuple(ops)
    from .frontend.mla_resource_fusion import _project_native_fusions_bridge

    return _project_native_fusions_bridge(rw, ops, orig, options)


def lower_implementations(
    ops: Sequence[OpSpec], runtime: Software, source_dtype: str, *,
    passes: Mapping[str, _LoweringPass] | None = None, resource_fusion: bool = True,
    local_tokens: int | None = None, replay_scope: str | None = None,
    capture_state: CaptureState | None = None, skip_passes: Collection[str] = (),
    preactivated: bool = False, machine: Hardware | Mapping[str, StackValue] | None = None,
    feature_plan: ResolvedFeaturePlan | None = None,
) -> tuple[OpSpec, ...]:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec lowering pipeline to ``lower_implementations_logical``."""
    from .frontend.software_bindings import lower_operators, select
    from .program.implementation_audit import capture_partition

    bindings = raw if isinstance((raw := runtime.kernels.get("lowerings")), Mapping) else {}
    cur_ops: tuple[OpSpec, ...] = lower_operators(ops, bindings)
    if (moe_init := select(bindings, "moe_init_routing")) is not None:
        apply_mi: Callable[[Sequence[OpSpec], Software], tuple[OpSpec, ...]] = moe_init.module.apply
        cur_ops = apply_mi(cur_ops, runtime)
    consumers, ext_out = nqr._norm_quant_domain(runtime.kernels)
    op_reg: dict[str, _LoweringPass] = {**LOWERING_PASSES, "norm_quant": partial(nqr.norm_quant, consumers=consumers, external_output=ext_out), **(passes or {})}
    native = select(bindings, "native_fusion")
    sel_roles = native.options.get("roles") if native else None
    native_roles = {r for r in sel_roles if isinstance(r, str)} if isinstance(sel_roles, (list, tuple)) else set()
    entries, shared_expert, spine = runtime.metadata, select(bindings, "shared_expert"), declared_field(runtime.metadata, "single_spine").value_or({})
    stack_id = spine.get("stack_id") if isinstance(spine, Mapping) else None
    stack = feature_plan.stack_id if feature_plan is not None else (stack_id if isinstance(stack_id, str) else runtime.stack_impl)
    def_stack = STACK_HOOKS.get().default_stack_id.replace("_", "-")
    on_def = stack.replace("_", "-") == def_stack
    shared_caller = not is_raw_eager(runtime) and (shared_expert is not None or on_def)
    rev = runtime.stack_version.strip().lower().removeprefix(f"{def_stack}-") if on_def else runtime.stack_version
    rev = StackReleasePin.ASCEND_V0340RC1.value if on_def and rev in {"", "shipping"} else rev
    init_nodes = fr.bridge_ops_to_logical(cur_ops)
    op_idx, node_idx, def_phase = {op.op_id: op for op in cur_ops}, {n.op_id: n for n in init_nodes}, cur_ops[0].phase if cur_ops else "decode"
    state_ops, state_nodes, shared_done = [cur_ops], [init_nodes], [False]

    def _sync(new_ops: Sequence[OpSpec]) -> tuple[LogicalOpNode, ...]:
        op_t = tuple(new_ops)
        if len(op_t) == len(state_ops[0]) and all(a is b for a, b in zip(op_t, state_ops[0], strict=True)):
            return state_nodes[0]
        state_ops[0], state_nodes[0] = op_t, (n_t := fr.bridge_ops_to_logical(op_t))
        for o, n in zip(op_t, n_t, strict=True):
            op_idx[o.op_id], node_idx[n.op_id] = o, n
        return n_t

    def _ops_of(nodes: Sequence[LogicalOpNode]) -> tuple[OpSpec, ...]:
        return tuple(fr.bridge_logical_to_op(n, orig_by_id=op_idx, orig_node_by_id=node_idx, default_phase=def_phase) for n in nodes)

    def _wrap(pname: str, fn: _LoweringPass) -> _LogicalPass:
        def _run(nodes: Sequence[LogicalOpNode], src_dt: str) -> tuple[LogicalOpNode, ...]:
            in_ops = _ops_of(nodes)
            if pname in {"norm_quant", "residual_norm"}:
                st = {k: (c, s) for k, (c, s) in capture_state.items() if c is not None and s is not None} if capture_state is not None else capture_partition(in_ops, runtime, replay_scope)
                return _sync(nqr.norm_quant(in_ops, src_dt, consumers=consumers, external_output=ext_out, capture_state=st) if pname == "norm_quant" else nqr.residual_norm(in_ops, src_dt, capture_state=st))
            return _sync(fn(in_ops, src_dt))
        return _run

    def _before_moe(nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
        if not shared_caller or shared_done[0]:
            return nodes
        shared_done[0] = True
        return _sync(lower_shared_experts(_ops_of(nodes), rev, explicit=shared_expert is not None))

    def _post_pass(nodes: tuple[LogicalOpNode, ...], _name: str, act_q: bool, pend_res: bool) -> tuple[LogicalOpNode, ...]:
        step_b = {k: v for k, v in bindings.items() if k != "rmsnorm_quant"} if (pend_res and "rmsnorm_quant" in bindings) else bindings
        lowered = lower_operators(_ops_of(nodes), step_b, activation_quantized=act_q)
        if capture_state is not None and (gen := capture_partition(lowered, runtime, replay_scope)):
            for ident, val in gen.items():
                capture_state.setdefault(ident, val)
        return _sync(lowered)

    def _after_passes(nodes: tuple[LogicalOpNode, ...], act_q: bool) -> tuple[LogicalOpNode, ...]:
        from mindie_agent.sim.prediction.frontend.collective_builders import lower_hccl
        from mindie_agent.sim.prediction.sharding.context_parallel import (
            rewrite_quantized_allreduce,
        )

        out = lower_operators(rewrite_quantized_allreduce(_ops_of(nodes), runtime, source_dtype), bindings, activation_quantized=act_q, final=True)
        if shared_caller and not shared_done[0] and (act_q or shared_expert is not None):
            out = lower_shared_experts(out, rev, explicit=shared_expert is not None)
        arch = _resolve_runtime_arch_family(runtime, machine=machine)
        out = nqr.lower_standalone_unit_offset_norms(out, arch=arch, fp32_residual=_fp32_residual_enabled(entries), mrope_qk_shift=(arch == "a5" or (isinstance(spine, Mapping) and spine.get("workload_domain") == "vlm")))
        if arch == "a5":
            from mindie_agent.sim.prediction.frontend.gated_activation import (
                expand_a5_clipped_swiglu_chain,
            )
            out = expand_a5_clipped_swiglu_chain(out)
        if (g_i8 := select(bindings, "grouped_int8_caller")) is not None:
            li8: Callable[[Sequence[OpSpec], Mapping[str, StackValue], Collection[str]], tuple[OpSpec, ...]] = g_i8.module.lower
            out = li8(out, g_i8.options, native_roles)
        if (g_l := select(bindings, "group_list_prefix")) is not None:
            lgl: Callable[[Sequence[OpSpec], Collection[str]], tuple[OpSpec, ...]] = g_l.module.lower
            out = lgl(out, native_roles)
        if (w := select(bindings, "matrix_wrapper")) is not None:
            aw: _ApplyMatrixWrapper = w.module.apply_matrix_wrapper
            out = aw(out, w.name, _MatrixWrapperOptions(w.options), runtime, local_tokens=local_tokens)
        if (mx := select(bindings, "mx_matrix")) is not None:
            amx: _ApplyMxMatrix = mx.module.apply
            out = amx(out, mx, local_tokens=local_tokens)
        _validate_hccl_arch_compatibility(runtime, machine=machine)
        state_ops[0] = tuple(lower_hccl(tuple(out), runtime, source_dtype))
        return ()

    lower_implementations_logical(init_nodes, runtime, source_dtype, passes={k: _wrap(k, fn) for k, fn in op_reg.items()}, resource_fusion=False, local_tokens=local_tokens, capture_state=capture_state, skip_passes=skip_passes, preactivated=preactivated, machine=machine, feature_plan=feature_plan, _before_moe_hook=_before_moe, _post_pass_hook=_post_pass, _after_passes_hook=_after_passes)
    return apply_resource_fusion(state_ops[0], runtime, local_tokens=local_tokens, feature_plan=feature_plan) if resource_fusion else state_ops[0]


def lower_implementations_with_capture(
    ops: Sequence[OpSpec], runtime: Software, source_dtype: str, *,
    replay_scope: str | None = None, capture_state: Mapping[str, CaptureAssignment] | None = None,
    **kwargs: Unpack[_LoweringOptions],
) -> tuple[tuple[OpSpec, ...], CaptureState]:
    """Return lowered ops and complete capture state including inserted quantizers."""
    state = dict(capture_state) if capture_state is not None else {}
    return lower_implementations(ops, runtime, source_dtype, replay_scope=replay_scope, capture_state=state, **kwargs), state
