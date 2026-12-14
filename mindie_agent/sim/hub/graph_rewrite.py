# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared SSA dependency redirection, affine realization, and graph contraction."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from types import MappingProxyType

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import STAGE_E_OFFICIAL_TRACK_PINS
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry
from mindie_agent.sim.ir import (
    affine_legalize,
    leaf_specs,
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
    physical_plan,
    subgraph_conservation,
)
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, NodeId, PortName, SymbolName
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.graph_rewriter import SubgraphRewriteSession
from mindie_agent.sim.ir.hub_contracts import CannAbiSnapshot
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import VectorSemantics, VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.execution.submission import ZERO_KERNEL_VIEW_FAMILIES
from mindie_agent.sim.prediction.frontend.moe_native_calls import bind_mc2_call as bind_mc2_call
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.program.recipes import expand_call
from mindie_agent.sim.prediction.rewrite_mhc_rules import (
    HC_SCALE_PARAMETERS,
    hc_down_logical_shape_logical,
)
from mindie_agent.sim.prediction.rewrite_mhc_rules import (
    rewrite_hyper_connections_logical as rewrite_hyper_connections_logical,
)
from mindie_agent.sim.prediction.values.typed import LoweringValue, typed_value
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.operators import rewritten_control_edges as rewritten_control_edges
from mindie_agent.sim.schema.step import RankOps
from mindie_agent.sim.schema.tensors import TensorLayout
from mindie_agent.sim.schema.workload import RequestView

_Values = tuple[LoweringValue, ...]
_Edges = tuple[tuple[str, ...], tuple[str, ...]]
_PortKey = tuple[str, str]
_ReadersByVersion = dict[tuple[str, int], dict[str, None]]
_BindInputs = Callable[[OpSpec, tuple[str, ...], Mapping[str, _Values], Mapping[str, OpSpec]], _Values]
_BindLogicalInputs = Callable[[LogicalOpNode, tuple[str, ...], Mapping[str, _Values], Mapping[str, LogicalOpNode]], _Values]

rewritten_control_metadata = rewritten_control_edges
QKV_AFFINE_ABIS = frozenset({"split_qkv_rmsnorm_rope_kernel", "split_qkv_rmsnorm_rope_simt_kernel", "split_qkv_rmsnorm_mrope_kernel"})
CAST_ABSORBING_ABIS = frozenset({cann_symbols.QuantBatchMatmulV3, cann_symbols.AddRmsNormDynamicQuant, cann_symbols.AddRmsNormDynamicQuantV2})
_AFFINE_FAMILIES: Mapping[str, op_enums.KernelFamily] = MappingProxyType({
    "Slice": "slice", "Cast": "cast", "ContiguousTensorMove": "contiguous_tensor_move",
    "AsStrided": "as_strided", "Transpose": "transpose", "ViewCopy": "view_copy", "TensorMove": "tensor_move",
})
_CONTIGUOUS_REF = SourceRef("ops-math", "3cc7e5bcbb8a592ee327319692ea390567a8dac6", "conversion/contiguous/op_host/op_api/contiguous.cpp", "")
_AFFINE_SOURCE_REFS = MappingProxyType({
    "Slice": f"{_CONTIGUOUS_REF.relative_path}#L412-L417", "AsStrided": f"{_CONTIGUOUS_REF.relative_path}#L460-L485",
    "Transpose": f"{_CONTIGUOUS_REF.relative_path}#L428-L435", "ViewCopy": f"{_CONTIGUOUS_REF.relative_path}#L671-L726",
    "TensorMove": f"{_CONTIGUOUS_REF.relative_path}#L683-L695",
    "Cast": SourceRef(_CONTIGUOUS_REF.repository, _CONTIGUOUS_REF.revision, "math/cast/op_api/aclnn_cast.cpp", "").relative_path,
})
_SLICE_CALL_REF = SourceRef(_CONTIGUOUS_REF.repository, _CONTIGUOUS_REF.revision, "conversion/slice/op_api/aclnn_slice.cpp#L182-L190", "").relative_path
_HC_POST_SYMBOL, _HC_PRE_SYMBOL = "_C_ascend.hc_post", "_C_ascend.hc_pre"
HC_NATIVE_ROLES = frozenset({"pre_fused", "post_fused", "text_gated_residual", "final_collapse_mix", "combine_norm", "combine", "post_mix"})
_RANK_2D, _BITS_UNIT = 2, 8
_NIGHTLY_ALLREDUCE_TENSOR_MOVE_MIN_BYTES, _NIGHTLY_SK_PLACEHOLDERS_PER_BOUNDARY = 393_216, 2
_NIGHTLY_SK_DAV_BY_ARCH: Mapping[str, str] = MappingProxyType({"A3": "2201", "A5": "3510"})
_NIGHTLY_TENSOR_MOVE_DTYPES = frozenset({DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32})
_NIGHTLY_MOE_NORM_FAMILIES = frozenset({"rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant"})
_P253_STACK_REVISIONS = frozenset(pin.value for pin, cann in STAGE_E_OFFICIAL_TRACK_PINS.items() if cann == "9.3.0.P253")
_NIGHTLY_SK_MARKER_SHAPE, _NIGHTLY_SK_MARKER_BYTES = (1,), 2


def remap_dependencies(dependencies: Iterable[str], aliases: Mapping[str, str]) -> tuple[str, ...]:
    """Redirect producer IDs and retain first-occurrence order."""
    return tuple(dict.fromkeys((fr.lookup_or(aliases, dep, dep) for dep in dependencies), True))


def contraction_features(family: str, sources: tuple[str, ...]) -> tuple[str, ...]:
    return ("add_rmsnorm_quant_fusion",) if family == "add_rmsnorm_quant" and len(sources) > 1 else ()


def bound_operand(
    name: str, dtype: str, shape: tuple[int, ...], *, producer: str = "", output: str = "",
    layout: str = "ND", storage_shape: tuple[int, ...] | None = None,
) -> LoweringValue:
    return {
        **typed_value(producer=producer, dtype=dtype, shape=shape, storage_shape=storage_shape,
                      output=output or name, role="input", source="physical_operand", layout_name=layout),
        "consumer_field": name,
    }


def native_hc_iterations(model: ModelSpec, snapshot: CannAbiSnapshot, registry: ProbedAbiRegistry) -> dict[int, int]:
    iterations = {layer.index: layer.hc_sinkhorn_iters for layer in model.layer_plans if layer.hyper_connections}
    if not iterations or snapshot.soc_arch not in {"A3", "A5"} or _HC_POST_SYMBOL not in snapshot.available_symbols:
        return {}
    admitted = {entry.entry_id for entry in snapshot.entries}
    rows = registry.lookup(_HC_PRE_SYMBOL, snapshot.soc_arch, available_only=True)
    if not any(r.entry_id in admitted and model.hidden_size % (r.shape_constraints.hidden_divisibility or 1) == 0 for r in rows):
        return {}
    return iterations


def text_gated_admitted(snapshot: CannAbiSnapshot) -> bool:
    return cann_symbols.TextGatedResidual in snapshot.available_symbols and any(
        r.symbol_or_kernel == cann_symbols.TextGatedResidual and "TextGatedResidual" in r.device_kernel_expansion
        and snapshot.soc_arch in {"A3", "A5"} for r in snapshot.entries
    )


def _hc_projection_slice(value: LoweringValue, start: int, width: int) -> LoweringValue:
    layout = TensorLayout.contiguous(tuple(value["logical_shape"])).narrow(-1, start, width)
    payload = prod(layout.shape) * dtype_bytes(value["dtype"])
    return {**value, "logical_shape": layout.shape, "layout": layout.to_dict(), "shape": list(layout.shape), "bytes": payload, "read_bytes": payload}


def hc_physical_inputs_logical(node: LogicalOpNode, inputs: _Values, by_id: Mapping[str, LogicalOpNode], *, rank: int) -> _Values:
    """Resolve physical hyper-connection input operands from typed SSA ``LogicalOpNode`` contracts."""
    spec = node.execution.kernels.value_or(KernelExecutionDeclarations()).hyper_connection
    role, dtype = node.execution.pointwise.hc_role.text_or(""), fr.node_primary_dtype(node).value
    if role == "pre_fused":
        (residual,), p = inputs, spec.value.mhc.value
        return ({**residual, "consumer_field": "x"}, bound_operand("hc_fn", "fp32", (p.n_mix, p.hc_mult * spec.value.hidden_size)),
                bound_operand("hc_scale", "fp32", (HC_SCALE_PARAMETERS,)), bound_operand("hc_base", "fp32", (p.n_mix,)))
    if role in {"post_fused", "post_mix"} and len(inputs) == 4:
        by_port = {str(v["output"]): v for v in inputs if v["output"] in {"post", "comb"}}
        if by_port.keys() == {"post", "comb"}:
            data = tuple(v for v in inputs if v["output"] not in by_port)
            return tuple({**v, "consumer_field": r} for v, r in zip((*data, by_port["post"], by_port["comb"]), ("x", "residual", "post", "comb"), strict=True))
    if role == "text_gated_residual":
        (residual,), t = inputs, spec.value.text_gated.value
        return ({**residual, "consumer_field": "x"}, bound_operand("w_down", dtype, (t.rank, t.d_dim)),
                bound_operand("w_up", dtype, (t.d_dim, t.rank)),
                *((bound_operand("w_gate", dtype, (t.hc_mult, t.d_dim)),) if t.has_gate else ()),
                *((bound_operand("gamma", "fp32", (t.d_dim,), producer=f"r{rank}:{node.op_id}.gamma", output="weight"),) if t.has_gamma else ()))
    if role == "lowrank_silu" and len(inputs) == 1 and len(silu_sh := fr.node_primary_shape(node)) == _RANK_2D:
        (down,) = inputs
        prod_node = by_id.get(down["producer"])
        if prod_node is not None and prod_node.execution.pointwise.hc_role == Slot.of("lowrank_down_inject"):
            return (_hc_projection_slice(down, 0, silu_sh[-1]),)
    if role in {"combine", "final_collapse_mix", "combine_norm"} and (role != "final_collapse_mix" or node.execution.pointwise.hidden_size.present):
        block, residual, *args = inputs
        res: _Values = ({**residual, "consumer_field": "residual"}, {**block, "consumer_field": "block_output"})
        if args:
            (inj,) = args
            if role != "final_collapse_mix":
                ch, prod_node = node.execution.pointwise.hc_mult.value, by_id.get(inj["producer"])
                if prod_node is not None and prod_node.execution.pointwise.hc_role == Slot.of("lowrank_down_inject"):
                    inj = _hc_projection_slice(inj, hc_down_logical_shape_logical(prod_node)[1] - ch, ch)
            res += ({**inj, "consumer_field": "injection"},)
        if role == "combine_norm":
            res += (bound_operand("weight", dtype, (spec.value.hidden_size * spec.value.mhc.value.hc_mult,)),)
        return res
    return inputs


def materialize_affine_op_logical(node: LogicalOpNode, glue: affine_legalize.MaterializeGlueOpWitness, outputs: _Values) -> LogicalOpNode:
    """Materialize a unary affine view or cast node on pure SSA ``LogicalOpNode``."""
    if node.semantic_kind == "cast" and node.quant.input_format.present and node.quant.output_format.present:
        return node
    shape, dst_code, family = tuple(outputs[0]["logical_shape"]), parse_dtype_code(glue.dst_dtype), _AFFINE_FAMILIES[glue.kind]
    quant = (
        replace(node.quant, input_format=Slot.of(op_enums.parse_numeric_format(glue.src_dtype)),
                output_format=Slot.of(op_enums.parse_numeric_format(glue.dst_dtype)))
        if family == "cast" else node.quant
    )
    out_name = node.logical_outputs[0].name if node.logical_outputs else "output"
    return replace(
        node, semantic_kind=family, quant=quant,
        logical_outputs=(TensorSpec(out_name, shape, dst_code, round(prod(shape) * dtype_bytes(glue.dst_dtype))), *node.logical_outputs[1:]),
    )


def _is_zero_kernel_view_node(node: LogicalOpNode) -> bool:
    family, strided = node.semantic_kind, node.logical_attrs.view.value_or(False)
    if strided or family in {"slice_view", "tensor_view"}:
        if node.ports.materialized.value_or(False):
            return False
        declared = node.ports.source_layout if node.ports.source_layout.present else (node.ports.output_layout if node.ports.alias_of.present else EMPTY_SLOT)
        if declared.present:
            src, q, fb = declared.value, node.quant, fr.node_primary_dtype(node).value
            shape = src.shape.value_or(fr.node_primary_shape(node))
            src_dt = q.input_dtype.value.value if q.input_dtype.present else q.input_format.text_or(fb)
            dst_dt = q.output_dtype.value.value if q.output_dtype.present else q.output_format.text_or(fb)
            if src_dt.casefold() != dst_dt.casefold():
                return False
            eb = int(_BITS_UNIT * dtype_bytes(dst_dt))
            if src.strides or not shape:
                return src.offset * eb % max(_BITS_UNIT, eb) == 0 and affine_legalize.is_dense_bits(shape, tuple(s * eb for s in src.strides), eb)
            return not strided and src.offset * eb % max(_BITS_UNIT, eb) == 0
        if strided:
            return False
    if family in ZERO_KERNEL_VIEW_FAMILIES or node.ports.alias_of.present or node.execution.lowering.launch_count.value_or(-1) == 0:
        return True
    if family != "tensor_view" or node.ports.materialized.value_or(False):
        return False
    if node.execution.lowering.resource_work.present:
        w = node.execution.lowering.resource_work.value
        if (any((w.aiv_ops, w.mte1_bytes, w.mte2_aic_bytes, w.mte2_aiv_bytes, w.mte3_bytes, w.fixpipe_bytes,
                 w.hbm_read_bytes, w.hbm_write_bytes, w.l2_bytes, w.hccl_bytes, w.aicpu_ms))
                or any(a for _, a in (*w.aic_flops, *w.aiv_ops_by_dtype))
                or any(t.amount for t in w.extended) or any(t.byte_count for t in w.fabric_work)):
            return False
    return not any((node.execution.memory.mte1_bytes.value_or(0.0), node.quant.fixpipe_bytes.value_or(0.0), fr.node_has_collective(node)))


def _structural_node(node: LogicalOpNode, aliases: frozenset[str], affine_glue: Mapping[str, affine_legalize.MaterializeGlueOpWitness]) -> bool:
    return (
        node.semantic_kind == "barrier" or node.op_id in aliases
        or (node.op_id not in affine_glue and _is_zero_kernel_view_node(node))
        or (node.semantic_kind == "engram_broadcast" and node.sharding.group_axis == Slot.of(AxisName("local")))
    )


def executable_edges_logical(
    nodes: Sequence[LogicalOpNode], edges: Mapping[str, _Edges], aliases: frozenset[str],
    affine_glue: Mapping[str, affine_legalize.MaterializeGlueOpWitness],
) -> dict[str, _Edges]:
    """Contract structural boundaries before executable ABI admission on SSA ``LogicalOpNode``s."""
    structural = {n.op_id for n in nodes if _structural_node(n, aliases, affine_glue)}
    contracted: dict[str, tuple[str, ...]] = {}

    def expand(plane: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(p for dep in plane for p in fr.lookup_or(contracted, dep, (dep,))))

    for node in nodes:
        if node.op_id in structural:
            contracted[node.op_id] = expand((*edges[node.op_id][0], *edges[node.op_id][1]))
    return {n.op_id: (expand(edges[n.op_id][0]), expand(edges[n.op_id][1])) for n in nodes if n.op_id not in structural}


def validate_affine_contraction_logical(
    node: LogicalOpNode, abi: ResolvedAbiCapability, witnesses: tuple[affine_legalize.AbsorbedByFusedKernelWitness, ...], inputs: _Values,
) -> None:
    """Validate absorbed affine conversion witnesses against a ``LogicalOpNode`` and bound ABI."""
    if not witnesses:
        return
    decls, operands = {p.port_name: p for p in node.ports.affine_realizations}, {_operand_name(v): v for v in inputs}
    for w in witnesses:
        accepted = QKV_AFFINE_ABIS if w.absorbed_conversion == "Slice" else CAST_ABSORBING_ABIS
        if (w.fused_op_id != node.op_id or abi.aclnn_symbol not in accepted
                or (w.abi_symbol and (not abi.abi_available or abi.aclnn_symbol != w.abi_symbol
                    or not _matches_affine_operand(w, decls.get(w.port_name), operands.get(w.port_name))))):
            raise ModelingError(f"affine_fusion_abi_mismatch:{node.op_id}:{w.absorbed_conversion}:{abi.aclnn_symbol}")


def _matches_affine_operand(
    w: affine_legalize.AbsorbedByFusedKernelWitness, decl: affine_legalize.AffinePortRealization | None, val: LoweringValue | None,
) -> bool:
    if (decl is None or decl.fused_abi != w.abi_symbol or val is None or not w.auth.present or not w.source.present
            or "layout" not in val or (val["producer"], str(val["output"]), val.get("state_version") or 0)
            != (w.auth.value.producer_op_id, w.auth.value.producer_port_name, w.auth.value.version)
            or not affine_legalize.check_authorized_bit_region(w.source.value, w.auth.value)):
        return False
    operand, _ = _producer_layout(val, {})
    if w.operand_geometry != Slot.of(operand.geometry):
        return False
    if decl.source.present:
        idx = decl.source.value
        return w.source.value.geometry == (idx.base_offset_bits, idx.domain_shape, idx.stride_bits, idx.elem_bits)
    return w.source.value.geometry == operand.geometry


@dataclass(frozen=True, slots=True)
class _AffineCopyKey:
    temporary: str
    producer_version: affine_legalize.AuthorizedBitRegion
    views: tuple[affine_legalize.AffineTransfer, ...]
    placement: tuple[int, int, str]
    capture_lifetime: Slot[op_contracts.PhysicalCaptureDeclaration]


@dataclass(frozen=True, slots=True)
class AffineLogicalRankRewrite:
    nodes: tuple[LogicalOpNode, ...]
    inputs: Mapping[str, _Values]
    transfers: Mapping[str, affine_legalize.AffineTransfer]
    verdicts: Mapping[tuple[str, str], affine_legalize.LegalizationVerdict]
    absorbed: Mapping[str, tuple[affine_legalize.AbsorbedByFusedKernelWitness, ...]]


@dataclass(frozen=True, slots=True)
class AffineRankRewrite:
    ops: tuple[OpSpec, ...]
    inputs: Mapping[str, _Values]
    transfers: Mapping[str, affine_legalize.AffineTransfer]
    verdicts: Mapping[tuple[str, str], affine_legalize.LegalizationVerdict]
    absorbed: Mapping[str, tuple[affine_legalize.AbsorbedByFusedKernelWitness, ...]]


def _operand_name(value: LoweringValue) -> str:
    return str(value["consumer_field"] if "consumer_field" in value else value["output"])


def _producer_layout(
    value: LoweringValue, backing: Mapping[_PortKey, tuple[affine_legalize.BitAffineLayout, affine_legalize.AuthorizedBitRegion]],
) -> tuple[affine_legalize.BitAffineLayout, affine_legalize.AuthorizedBitRegion]:
    geo = value.get("layout")
    if geo is None:
        raise ModelingError(f"affine_producer_geometry_required:{value['value_id']}")
    bits = int(affine_legalize.BITS_PER_BYTE * dtype_bytes(value["dtype"]))
    cap = prod(geo["storage_shape"]) * bits
    alloc_b = min(cap, int(value["storage_bytes"] * affine_legalize.BITS_PER_BYTE)) if value["materialized"] else cap
    full = value["materialized"] and not geo["offset"] and (value.get("write_bytes") or 0) * affine_legalize.BITS_PER_BYTE == cap and tuple(geo["shape"]) == tuple(value["logical_shape"])
    layout = affine_legalize.BitAffineLayout(
        value.get("alias_of") or value["value_id"], alloc_b, max(affine_legalize.BITS_PER_BYTE, bits), geo["offset"] * bits,
        tuple(geo["storage_shape"] if full else geo["shape"]), tuple(s * bits for s in geo["strides"]), bits, parse_dtype_code(value["dtype"]),
    )
    ver, parent = value.get("state_version"), backing.get((value["producer"], str(value["output"])))
    if parent is not None:
        alloc, preg = parent
        layout = replace(layout, alloc_id=alloc.alloc_id, alloc_align_bits=alloc.alloc_align_bits, alloc_bits=alloc.alloc_bits)
        ver = preg.version if ver is None else ver
    first, end = layout.bounds()
    if parent is not None:
        first, end = max(first, parent[1].start_bits), min(end, parent[1].end_bits)
    return layout, affine_legalize.AuthorizedBitRegion(value["producer"], str(value["output"]), ver or 0, first, end)


def _view_value(value: LoweringValue, view: affine_legalize.BitAffineLayout, name: str) -> LoweringValue:
    layout = (
        TensorLayout(view.shape, tuple(s // view.elem_bits for s in view.strides_bits), view.offset_bits // view.elem_bits, tuple(value["storage_shape"]))
        if all(b % view.elem_bits == 0 for b in (view.offset_bits, *view.strides_bits)) else TensorLayout.contiguous(view.shape)
    )
    repeats = 1 if (raw := value.get("repeats")) is None else raw
    return {
        **value, "layout": layout.to_dict(), "shape": list(view.shape), "logical_shape": view.shape,
        "dtype": view.dtype.value, "bytes": view.payload_bytes, "read_bytes": view.payload_bytes * repeats,
        "consumer_field": name, "layout_kind": "ND" if view.dense else "strided",
    }


def _write_target_logical(
    node: LogicalOpNode, decl: affine_legalize.AffinePortRealization, produced: Mapping[_PortKey, LoweringValue],
    preds: frozenset[str], backing: Mapping[_PortKey, tuple[affine_legalize.BitAffineLayout, affine_legalize.AuthorizedBitRegion]],
) -> tuple[Slot[affine_legalize.BitAffineLayout], Slot[affine_legalize.AuthorizedBitRegion], Slot[LoweringValue]]:
    if not decl.write_target.present:
        return EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT
    tgt = decl.write_target.value
    cand = produced.get((tgt.producer_op_id, tgt.producer_port_name))
    if tgt.producer_op_id not in preds or cand is None:
        raise ModelingError(f"affine_write_target_unbound:{node.op_id}:{decl.port_name}")
    layout, auth = _producer_layout(cand, backing)
    if tgt.version.present and auth.version != tgt.version.value:
        raise ModelingError(f"affine_write_target_version_mismatch:{node.op_id}:{decl.port_name}")
    return Slot.of(layout), Slot.of(auth), Slot.of(cand)


def _expand_affine_transfer_logical(
    node: LogicalOpNode, port: str, stages: tuple[affine_legalize.AffineTransfer, ...], value: LoweringValue,
    destination: Slot[LoweringValue], controls: tuple[str, ...], by_id: dict[str, LogicalOpNode],
    edges: dict[str, _Edges], values: dict[str, _Values], transfers: dict[str, affine_legalize.AffineTransfer],
    inputs: dict[str, _Values], expanded: list[LogicalOpNode], readers: _ReadersByVersion, *, after_call: bool = False,
) -> LoweringValue:
    previous: affine_legalize.AffineTransfer | None = None
    for index, stage in enumerate(stages):
        op_id = f"{node.op_id}.affine.{'after' if after_call else 'before'}.{port}.{index}"
        if op_id in by_id:
            raise ModelingError(f"duplicate_affine_occurrence:{op_id}")
        if previous is not None:
            src_auth = affine_legalize.AuthorizedBitRegion(value["producer"], str(value["output"]), previous.destination_version, *previous.destination.bounds())
            stage = replace(stage, source=replace(stage.source, alloc_id=previous.destination.alloc_id), source_version=src_auth.version, source_auth=Slot.of(src_auth))
        target = stage.destination if stage.destination.alloc_id else replace(stage.destination, alloc_id=f"{op_id}.output")
        stage = replace(stage, destination=target, consumer_op_id=node.op_id)
        shape, inputs[op_id] = target.shape, (_view_value(value, stage.source, "src"),)
        write_target = destination.present and stage.destination_version > 0
        backing = destination.value if write_target else None
        result = typed_value(
            producer=op_id, output="output", dtype=target.dtype.value, shape=shape, layout_kind="ND",
            role="output", source="affine_materialization", state_version=stage.destination_version,
            alias_of=target.alloc_id if write_target else "", write_bytes=target.payload_bytes,
        )
        if backing is not None:
            result["storage_shape"], result["storage_bytes"] = backing["storage_shape"], backing["storage_bytes"]
        values[op_id] = (_view_value(result, target, "output"),)
        data: tuple[str, ...] = (value["producer"],)
        preds: tuple[str, ...] = controls if (index == 0 and not after_call and node.stream) else ()
        if backing is not None:
            data = tuple(dict.fromkeys((*data, backing["producer"]), True))
            outstanding = readers.pop((target.alloc_id, stage.destination_version - 1), None)
            preds = controls if outstanding is None else (*controls, *outstanding)
        waits = tuple(dict.fromkeys((d for d in preds if d not in data), True))
        readers.setdefault((stage.source.alloc_id, stage.source_version), {})[op_id] = None
        family = _AFFINE_FAMILIES[stage.kind]
        glue = LogicalOpNode(
            op_id=op_id, semantic_kind=family, layer_idx=node.layer_idx, role=node.role,
            logical_inputs=(TensorSpec("src", stage.source.shape, stage.source.dtype, round(stage.source.payload_bytes)),),
            logical_outputs=(TensorSpec("output", shape, target.dtype, round(target.payload_bytes)),),
            data_deps=data, control_deps=waits, quant_role=family,
            input_producers=((0, value["producer"], str(value["output"])),),
            ports=op_contracts.OpPortContract(materialized=Slot.of(True)),
            stage=node.stage, requests=node.requests, stream=node.stream, capture=node.capture,
        )
        edges[op_id], by_id[op_id], transfers[op_id] = (data, waits), glue, stage
        expanded.append(glue)
        value, previous = values[op_id][0], stage
    return value


def _record_affine_readers(
    op_id: str, operands: _Values, produced: Mapping[_PortKey, LoweringValue],
    backing: Mapping[_PortKey, tuple[affine_legalize.BitAffineLayout, affine_legalize.AuthorizedBitRegion]],
    transfers: Mapping[str, affine_legalize.AffineTransfer], readers: _ReadersByVersion,
) -> None:
    for opnd in operands:
        key = opnd["producer"], str(opnd["output"])
        if (tr := transfers.get(key[0])) is not None:
            ver = tr.destination.alloc_id, tr.destination_version
        elif (val := produced.get(key)) is not None:
            st = val.get("state_version")
            ver = (p[0].alloc_id, p[1].version if st is None else st) if (p := backing.get(key)) is not None else (val.get("alias_of") or val["value_id"], st or 0)
        else:
            continue
        readers.setdefault(ver, {})[op_id] = None


def prepare_affine_ports_logical(
    nodes: Sequence[LogicalOpNode], replica: int, by_id: dict[str, LogicalOpNode], values: dict[str, _Values],
    edges: dict[str, _Edges], bind_inputs: _BindLogicalInputs, structural_aliases: frozenset[str],
    affine_glue: Mapping[str, affine_legalize.MaterializeGlueOpWitness],
) -> AffineLogicalRankRewrite:
    """Legalize affine realizations and emit typed SSA ``LogicalOpNode`` glue operators."""
    node_tuple = tuple(nodes)
    if not any(n.ports.affine_realizations for n in node_tuple):
        return AffineLogicalRankRewrite(node_tuple, {}, {}, {}, {})
    inputs, transfers = dict[str, _Values](), dict[str, affine_legalize.AffineTransfer]()
    verdicts: dict[tuple[str, str], affine_legalize.LegalizationVerdict] = {}
    absorbed: defaultdict[str, list[affine_legalize.AbsorbedByFusedKernelWitness]] = defaultdict(list)
    expanded, copies, published, completed_writes = list[LogicalOpNode](), dict[_AffineCopyKey, LoweringValue](), dict[_PortKey, LoweringValue](), dict[str, str]()
    produced = {(oid, str(v["output"])): v for oid, outs in values.items() for v in outs}
    backing: dict[_PortKey, tuple[affine_legalize.BitAffineLayout, affine_legalize.AuthorizedBitRegion]] = {}
    versions: dict[str, int] = {}
    readers: _ReadersByVersion = {}
    track_readers = any(p.write_target.present for n in node_tuple for p in n.ports.affine_realizations)
    for node in node_tuple:
        data, controls = edges[node.op_id]
        structural = _structural_node(node, structural_aliases, affine_glue)
        after: list[tuple[str, tuple[affine_legalize.AffineTransfer, ...], LoweringValue, Slot[LoweringValue]]] = []
        if node.ports.affine_realizations or any(dep in completed_writes for dep in (*data, *controls)):
            bound = list(bind_inputs(node, data, values, by_id))
            orig_prods = [v["producer"] for v in bound]
            indices: defaultdict[str, list[int]] = defaultdict(list)
            for idx, v in enumerate(bound):
                indices[_operand_name(v)].append(idx)
                if (new := published.get((v["producer"], str(v["output"])))) is not None:
                    bound[idx] = {**new, "consumer_field": _operand_name(v)}
            formal, replaced_in = {d.port_name for d in node.ports.affine_realizations}, set[int]()
            for d in node.ports.affine_realizations:
                if d.operand_port and len(indices[d.operand_port]) == 1:
                    (src_idx,) = indices[d.operand_port]
                    indices[d.port_name].append(len(bound))
                    bound.append(bound[src_idx])
                    orig_prods.append(orig_prods[src_idx])
                    if d.operand_port not in formal:
                        replaced_in.add(src_idx)
            data_preds = frozenset(data)
            preds = data_preds.union(controls)
            controls = tuple(dict.fromkeys((*controls, *(completed_writes[d] for d in (*data, *controls) if d in completed_writes)), True))
            retained = [d for d in data if d not in frozenset(orig_prods)]
            for decl in node.ports.affine_realizations:
                if structural and decl.intent == "view_write" and node.ports.materialization_reason.text_or("") == "caller_owned_output":
                    decl = replace(decl, intent="copy_into")
                name, key = decl.port_name, (node.op_id, decl.port_name)
                if len(indices[name]) != 1 or key in verdicts:
                    raise ModelingError(f"affine_consumer_port_not_unique:{node.op_id}:{name}")
                (idx,) = indices[name]
                operand = bound[idx]
                original = produced.get((operand["producer"], str(operand["output"])))
                if original is None:
                    raise ModelingError(f"affine_producer_port_unbound:{node.op_id}:{name}")
                source, auth = _producer_layout(original, backing)
                target, target_auth, target_value = _write_target_logical(node, decl, produced, preds, backing)
                if auth.version < (versions.get(source.alloc_id) or 0) or (target.present and target_auth.value.version < (versions.get(target.value.alloc_id) or 0)):
                    raise ModelingError(f"affine_stale_producer_version:{node.op_id}:{name}")
                req_dt = decl.required_dtype if isinstance(decl.required_dtype, DTypeCode) else source.dtype
                verdict = affine_legalize.legalize_affine_edge(source, auth, affine_legalize.ConsumerPortContract(
                    node.op_id, name, req_dt, decl.required_align_bits, accepts_strided=decl.accepts_strided, realization=Slot.of(decl),
                ), write_layout=target, write_auth=target_auth)
                match verdict:
                    case affine_legalize.ExplicitCapabilityGap():
                        raise ModelingError(f"affine_legalization:{node.op_id}:{name}:{verdict.reason}")
                    case affine_legalize.AbsorbedByFusedKernelWitness():
                        layout, _ = _producer_layout(operand, backing)
                        verdict = replace(verdict, operand_geometry=Slot.of(layout.geometry))
                        absorbed[node.op_id].append(verdict)
                        bound[idx] = {**operand, "state_version": auth.version}
                    case affine_legalize.AliasZeroCopyWitness():
                        bound[idx] = _view_value(operand, verdict.layout, name)
                    case _:
                        stages = verdict.before_stages
                        ckey = _AffineCopyKey(decl.shared_temporary, auth, stages, (replica, node.stage, node.stream or "main"), node.capture)
                        reusable = bool(decl.shared_temporary) and not target.present
                        realized = copies.get(ckey) if reusable else None
                        if realized is None:
                            st_ctrl = (*controls, *retained) if (structural and not reusable and retained) else controls
                            realized = _expand_affine_transfer_logical(
                                node, name, stages, operand, EMPTY_SLOT if verdict.after_stages else target_value,
                                st_ctrl, by_id, edges, values, transfers, inputs, expanded, readers,
                            )
                            produced[realized["producer"], str(realized["output"])] = realized
                            if target.present and not verdict.after_stages:
                                versions[target.value.alloc_id] = stages[-1].destination_version
                            if reusable:
                                copies[ckey] = realized
                        if verdict.after_stages:
                            packed, version = transfers[realized["producer"]].destination, verdict.after_stages[0].source_version
                            mut = _view_value(typed_value(
                                producer=node.op_id, output=name, dtype=packed.dtype, shape=packed.shape, layout_kind="ND",
                                role="output", source="affine_parent_mutation", state_version=version, alias_of=packed.alloc_id, write_bytes=packed.payload_bytes,
                            ), packed, name)
                            outs = values[node.op_id]
                            values[node.op_id] = tuple(mut if v["output"] == name else v for v in outs) if any(v["output"] == name for v in outs) else (*outs, mut)
                            src_auth = affine_legalize.AuthorizedBitRegion(node.op_id, name, version, *packed.bounds())
                            after.append((name, (replace(verdict.after_stages[0], source=packed, source_auth=Slot.of(src_auth)), *verdict.after_stages[1:]), mut, target_value))
                        bound[idx] = {**realized, "consumer_field": name}
                verdicts[key] = verdict
            edges[node.op_id] = tuple(dict.fromkeys((*(v["producer"] for i, (v, p) in enumerate(zip(bound, orig_prods, strict=True)) if i not in replaced_in and p in data_preds), *retained), True)), controls
            inputs[node.op_id] = tuple(v for i, v in enumerate(bound) if i not in replaced_in)
        if structural and len(data) == 1 and (views := tuple(v for v in values[node.op_id] if not v["materialized"])):
            opnds = inputs[node.op_id] if node.op_id in inputs else bind_inputs(node, data, values, by_id)
            named = {v["output"]: v for v in opnds}
            for v in views:
                parent = opnds[0] if len(opnds) == 1 else named.get(v["output"])
                if parent is not None and parent["dtype"] == v["dtype"] and "layout" in parent:
                    tr = transfers.get(parent["producer"])
                    backing[node.op_id, str(v["output"])] = (
                        _producer_layout(parent, backing) if tr is None
                        else (tr.destination, affine_legalize.AuthorizedBitRegion(parent["producer"], str(parent["output"]), tr.destination_version, *tr.destination.bounds()))
                    )
        if track_readers and data and not structural:
            _record_affine_readers(node.op_id, inputs[node.op_id] if node.op_id in inputs else bind_inputs(node, data, values, by_id), produced, backing, transfers, readers)
        expanded.append(node)
        for name, stages, mut, target_value in after:
            prior = completed_writes.get(node.op_id)
            res = _expand_affine_transfer_logical(
                node, name, stages, mut, target_value, controls if prior is None else (*controls, prior),
                by_id, edges, values, transfers, inputs, expanded, readers, after_call=True,
            )
            tr = transfers[res["producer"]]
            versions[tr.destination.alloc_id] = tr.destination_version
            produced[res["producer"], str(res["output"])] = res
            published[node.op_id, name], completed_writes[node.op_id] = res, res["producer"]
    return AffineLogicalRankRewrite(tuple(expanded), inputs, transfers, verdicts, {k: tuple(v) for k, v in absorbed.items()})


def bind_affine_transfer(
    transfer: affine_legalize.AffineTransfer, snapshot: CannAbiSnapshot, soc_arch: str, *, ideal: bool = False,
) -> ResolvedAbiCapability:
    anchor = transfer.aclnn_symbol
    if not ideal and (soc_arch != snapshot.soc_arch or not snapshot.entries or (anchor not in snapshot.available_symbols and anchor not in {cann_symbols.Contiguous, cann_symbols.Slice})):
        raise ModelingError(f"affine_device_abi_unavailable:{soc_arch}:{transfer.kind}:{anchor}")
    src = _SLICE_CALL_REF if anchor == cann_symbols.Slice else _AFFINE_SOURCE_REFS[transfer.kind]
    return ResolvedAbiCapability(
        cann_symbols.Cast if transfer.kind == "Cast" else cann_symbols.InplaceCopy, anchor, True, EMPTY_SLOT, cann_symbols.CANN_CALL_NAMESPACE,
        "ideal_hardware_primitive" if ideal else "auto_default", EMPTY_SLOT,
        upstream_source_ref=f"{_CONTIGUOUS_REF.repository}@{_CONTIGUOUS_REF.revision}:{src}", abi_id=anchor,
        abi_verification_basis="theoretical_hardware_envelope" if ideal else "range_inferred_shipping", device_kernel_expansion=(transfer.kind,),
    )


def affine_leaf_spec(transfer: affine_legalize.AffineTransfer) -> leaf_specs.VectorNormKernelSpec:
    return leaf_specs.VectorNormKernelSpec(
        variant="affine_transfer", rows=1, width=prod(transfer.destination.shape),
        input_dtype=transfer.source.dtype, output_dtype=transfer.destination.dtype, affine_transfer=Slot.of(transfer),
    )


def affine_parent_id(kernel: physical_plan.PhysicalKernelOp) -> str:
    return (kernel.spec.affine_transfer.value.consumer_op_id or kernel.occurrence_key[-1]) if (kernel.spec.kind == "vector_norm" and kernel.spec.affine_transfer.present) else kernel.occurrence_key[-1]


def seal_affine_inputs(kernel: physical_plan.PhysicalKernelOp, rewrite: AffineRankRewrite) -> physical_plan.PhysicalKernelOp:
    op_id = kernel.occurrence_key[-1]
    if (tr := rewrite.transfers.get(op_id)) is not None:
        return replace(
            kernel,
            inputs=(replace(kernel.inputs[0], affine_view=Slot.of(tr.source), affine_version=Slot.of(tr.source_version)),),
            outputs=(replace(kernel.outputs[0], affine_view=Slot.of(tr.destination), affine_version=Slot.of(tr.destination_version)),),
            output_address_runs=(physical_plan.OutputAddressRunBinding(PortName("output"), physical_plan.affine_output_runs(tr.destination)),),
        )
    if op_id not in rewrite.inputs:
        return kernel
    layouts = list(kernel.inputs)
    for idx, port in enumerate(kernel.input_ports):
        v = rewrite.verdicts.get((op_id, port.port_name))
        if isinstance(v, affine_legalize.AliasZeroCopyWitness):
            layouts[idx] = replace(layouts[idx], affine_view=Slot.of(v.layout), affine_version=Slot.of(v.auth.version))
        elif (copied := rewrite.transfers.get(port.producer_op_id)) is not None:
            layouts[idx] = replace(layouts[idx], affine_view=Slot.of(copied.destination), affine_version=Slot.of(copied.destination_version))
    return replace(kernel, inputs=tuple(layouts))


def _nightly_copy_semantics(term_name: str, shape: tuple[int, ...], dt: DTypeCode, nbytes: int) -> VectorSemantics:
    return VectorSemantics(
        inputs=((PortName("x"), TensorPortContract("x", "ND", dt, shape, shape, nbytes, nbytes)),),
        terms=(VectorTermBinding(term_name, "indexed_move", "copy", ("x",), shape, dt),),
        outputs=((PortName(term_name), TensorPortContract("out", "ND", dt, shape, shape, nbytes, nbytes)),),
    )


def _nightly_sk_marker_node(anchor: LogicalOpNode, *, op_id: str, symbol: str, control_dep: str) -> LogicalOpNode:
    dt = DTypeCode.BF16
    in_g = (op_domain_contracts.TensorGeometry(PortName("x"), Slot.of(dt), Slot.of(_NIGHTLY_SK_MARKER_SHAPE)),)
    out_g = (op_domain_contracts.TensorGeometry(PortName("out"), Slot.of(dt), Slot.of(_NIGHTLY_SK_MARKER_SHAPE)),)
    ctrls = (op_contracts.ControlEdgeRecord(NodeId(control_dep)),) if control_dep else ()
    return LogicalOpNode(
        op_id=op_id, semantic_kind="elementwise", layer_idx=anchor.layer_idx, role=anchor.role,
        logical_inputs=(TensorSpec("x", _NIGHTLY_SK_MARKER_SHAPE, dt, _NIGHTLY_SK_MARKER_BYTES),),
        logical_outputs=(TensorSpec("out", _NIGHTLY_SK_MARKER_SHAPE, dt, _NIGHTLY_SK_MARKER_BYTES),),
        data_deps=(), control_deps=(control_dep,) if control_dep else (), quant_role="elementwise",
        semantics=Slot.of(_nightly_copy_semantics("marker", _NIGHTLY_SK_MARKER_SHAPE, dt, _NIGHTLY_SK_MARKER_BYTES)),
        stage=anchor.stage, requests=anchor.requests, stream=anchor.stream, capture=anchor.capture,
        ports=op_contracts.OpPortContract(tensor_inputs=in_g, tensor_outputs=out_g, control_edges=Slot.of(ctrls) if ctrls else EMPTY_SLOT),
        execution=op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(
            native_kind=Slot.of(SymbolName(symbol)), native_kinds=(SymbolName(symbol),),
            native_implementation=Slot.of(op_domain_contracts.NativeCallDeclaration(abi_id=Slot.of(symbol), inputs=in_g, outputs=out_g, native_kinds=(symbol,))),
        )),
    )


def _nightly_allreduce_tensor_move_node(ar: LogicalOpNode, shape: tuple[int, ...]) -> LogicalOpNode:
    dt = fr.node_primary_dtype(ar)
    nbytes = round(prod(shape) * dtype_bytes(dt.value))
    p_port = Slot.of(ar.ports.input_bindings.value[0].port) if ar.ports.input_bindings.present and ar.ports.input_bindings.value else EMPTY_SLOT
    in_g = (op_domain_contracts.TensorGeometry(PortName("x"), Slot.of(dt), Slot.of(shape), producer=Slot.of(NodeId(ar.data_deps[0])), producer_port=p_port),)
    out_g = (op_domain_contracts.TensorGeometry(PortName("out"), Slot.of(dt), Slot.of(shape)),)
    return LogicalOpNode(
        op_id=f"{ar.op_id}.nightly_tensor_move", semantic_kind="tensor_copy", layer_idx=ar.layer_idx, role=ar.role,
        logical_inputs=ar.logical_inputs or (TensorSpec("x", shape, dt, nbytes),),
        logical_outputs=(TensorSpec("out", shape, dt, nbytes),),
        data_deps=ar.data_deps, control_deps=(), quant_role="tensor_copy", input_producers=ar.input_producers,
        semantics=Slot.of(_nightly_copy_semantics("copied", shape, dt, nbytes)),
        stage=ar.stage, requests=ar.requests, stream=ar.stream, capture=ar.capture,
        ports=op_contracts.OpPortContract(input_shape=Slot.of(shape), output_shape=Slot.of(shape), input_bindings=ar.ports.input_bindings, tensor_inputs=in_g, tensor_outputs=out_g),
        execution=op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(
            aclnn_symbol=Slot.of(SymbolName(cann_symbols.InplaceCopy)), native_kind=Slot.of(SymbolName("TensorMove")),
            native_kinds=(SymbolName("TensorMove"),),
            native_implementation=Slot.of(op_domain_contracts.NativeCallDeclaration(abi_id=Slot.of("TensorMove"), inputs=in_g, outputs=out_g, native_kinds=("TensorMove",))),
        )),
    )


def apply_release_track_isolation_logical(
    nodes: Sequence[LogicalOpNode], *, soc_arch: str, feature_plan: ResolvedFeaturePlan, stack_revision: str,
) -> tuple[LogicalOpNode, ...]:
    """Emit verified CANN 9.3.0.P253 runtime kernels on pure SSA ``LogicalOpNode``s."""
    work = tuple(nodes)
    if stack_revision not in _P253_STACK_REVISIONS or soc_arch not in _NIGHTLY_SK_DAV_BY_ARCH:
        return work
    ar_targets = [
        (n, sh) for n in work
        if (sh := fr.node_primary_shape(n)) and n.semantic_kind in {"allreduce", "tp_allreduce"}
        and (dt := fr.node_primary_dtype(n)) in _NIGHTLY_TENSOR_MOVE_DTYPES and len(n.data_deps) == 1
        and prod(sh) * dtype_bytes(dt.value) >= _NIGHTLY_ALLREDUCE_TENSOR_MOVE_MIN_BYTES
    ]
    if ar_targets:
        session = SubgraphRewriteSession(work)
        for orig_ar, shape in ar_targets:
            ar = session.by_id.get(orig_ar.op_id)
            if ar is None:
                continue
            tm = _nightly_allreduce_tensor_move_node(ar, shape)
            rw_ports = replace(ar.ports, input_bindings=Slot.of((op_contracts.PortBindingRecord(NodeId(tm.op_id), PortName("out")),))) if ar.ports.input_bindings.present else ar.ports
            rw_ar = replace(ar, data_deps=(tm.op_id,), logical_inputs=tm.logical_outputs, input_producers=((0, tm.op_id, "out"),), ports=rw_ports)
            fr.apply_subgraph_rewrite_session(session, (ar,), (tm, rw_ar), {NodeId(ar.op_id): NodeId(ar.op_id)})
        work = session.result()
    if not (
        feature_plan.moe.multistream_overlap_shared_expert and feature_plan.capture.capture_mode != "NONE"
        and not feature_plan.capture.raw_eager_baseline and "enable_super_kernel" not in feature_plan.enabled_feature_ids
    ):
        return work
    dav = _NIGHTLY_SK_DAV_BY_ARCH[soc_arch]
    begin_s, ph_s, end_s = f"sk_scope_kernel_begin_dav_{dav}", f"sk_placeholder_kernel_dav_{dav}", f"sk_scope_kernel_end_dav_{dav}"
    entry_ins, exit_ins = dict[int, tuple[str, ...]](), dict[int, tuple[str, ...]]()
    for exit_idx, node in enumerate(work):
        if node.execution.moe.ffn_role != Slot.of("shared_join"):
            continue
        key, norm_idx = (node.stage, node.layer_idx, node.role), -1
        for idx in range(exit_idx - 1, -1, -1):
            c = work[idx]
            if (c.stage, c.layer_idx, c.role) != key:
                break
            if c.execution.pointwise.hc_role == Slot.of("gate_mix") or c.semantic_kind in _NIGHTLY_MOE_NORM_FAMILIES:
                norm_idx = idx
                break
        if 0 <= norm_idx < exit_idx - 1:
            entry_ins[norm_idx + 1] = (begin_s, *(ph_s,) * _NIGHTLY_SK_PLACEHOLDERS_PER_BOUNDARY)
            exit_ins[exit_idx] = (*(ph_s,) * _NIGHTLY_SK_PLACEHOLDERS_PER_BOUNDARY, end_s)
    if not entry_ins and not exit_ins:
        return work
    out: list[LogicalOpNode] = []
    for idx, node in enumerate(work):
        prev_id, added_tail = (out[-1].op_id if out else ""), ""
        for tag, table in (("entry", entry_ins), ("exit", exit_ins)):
            if idx not in table:
                continue
            cursor = prev_id
            for seq, sym in enumerate(table[idx]):
                m = _nightly_sk_marker_node(node, op_id=f"{node.op_id}.nightly_{tag}_sk_{seq}", symbol=sym, control_dep=cursor)
                out.append(m)
                cursor = m.op_id
            added_tail = prev_id = cursor
        if added_tail:
            node = replace(
                node, control_deps=(*node.control_deps, added_tail),
                ports=replace(node.ports, control_edges=Slot.of((*node.ports.control_edges.value_or(()), op_contracts.ControlEdgeRecord(NodeId(added_tail))))),
            )
        out.append(node)
    return tuple(out)


def expand_source_calls_logical(nodes: Sequence[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    """Expand source-owned call boundaries on an SSA ``LogicalOpNode`` sequence."""
    from mindie_agent.sim.prediction.frontend.context_parallel_attention import (
        expand_dcp_merge_call,
    )

    out: list[LogicalOpNode] = []
    for node in nodes:
        if node.source_boundary == "call" and ((node.execution.kernels.present and node.execution.kernels.value.dcp_lse_merge.present) or node.semantic_kind == "attention_merge"):
            src = fr.bridge_logical_to_op(node)
            out.extend(fr.bridge_op_to_logical(k.with_source_call_capture(src)) for k in expand_call(src, expand_dcp_merge_call))
        elif node.source_boundary == "call":
            raise ModelingError(f"source_kernel_expansion_required:{node.op_id}:{node.semantic_kind}")
        else:
            out.append(node)
    return tuple(out)


# ---------------------------------------------------------------------------
# TEMP_B2_TO_B4_BRIDGE: Thin OpSpec public wrappers (deleted in Wave B3/B4)
# ---------------------------------------------------------------------------

def bind_capture_regions(ops: tuple[OpSpec, ...], views: tuple[RequestView, ...], runtime: Software) -> tuple[OpSpec, ...]:
    """Apply the graph boundary after source calls have expanded into kernels."""
    policy = GraphPolicy()
    bucket, scope = policy.select(views, runtime)
    if scope == "none":
        return tuple(ops)
    phase, phases = views[0].phase, {v.phase for v in views}
    return policy.apply(ops, scope, runtime, pool_key=f"{phase if len(phases) == 1 else 'mixed'}:{bucket}",
                        invocation_id=",".join(v.request_id for v in views), phase=phase if len(phases) == 1 else None)


def expand_source_calls(operators: tuple[OpSpec, ...], kernels: Mapping[str, JsonValue]) -> tuple[OpSpec, ...]:
    """# TEMP_B2_TO_B4_BRIDGE: thin OpSpec adapter over ``expand_source_calls_logical``."""
    del kernels
    if not any(op.source_boundary == "call" for op in operators):
        return operators
    orig = fr.bridge_ops_to_logical(operators)
    return tuple(fr.bridge_logical_to_ops(expand_source_calls_logical(orig), operators, orig))


def _hc_down_logical_shape(down: OpSpec) -> tuple[int, ...]:
    return hc_down_logical_shape_logical(fr.bridge_op_to_logical(down))


def rewrite_hyper_connections(ops: tuple[OpSpec, ...], iterations: Mapping[int, int], *, text_gated: bool, combine_norm: bool) -> tuple[OpSpec, ...]:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec stream to ``rewrite_hyper_connections_logical``."""
    orig = fr.bridge_ops_to_logical(ops)
    rw = rewrite_hyper_connections_logical(orig, iterations, text_gated=text_gated, combine_norm=combine_norm)
    return ops if rw == orig else tuple(fr.bridge_logical_to_ops(rw, ops, orig))


def hc_physical_inputs(op: OpSpec, inputs: _Values, by_id: Mapping[str, OpSpec], *, rank: int) -> _Values:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec to ``hc_physical_inputs_logical``."""
    needed = {v["producer"] for v in inputs if v["producer"] in by_id}
    return hc_physical_inputs_logical(fr.bridge_op_to_logical(op), inputs, {p: fr.bridge_op_to_logical(by_id[p]) for p in needed}, rank=rank)


def materialize_affine_op(op: OpSpec, glue: affine_legalize.MaterializeGlueOpWitness, outputs: _Values) -> OpSpec:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec to ``materialize_affine_op_logical``."""
    node = fr.bridge_op_to_logical(op)
    upd = materialize_affine_op_logical(node, glue, outputs)
    if upd is node:
        return op
    sz = prod(outputs[0]["logical_shape"])
    rd, wr = sz * dtype_bytes(glue.src_dtype), sz * dtype_bytes(glue.dst_dtype)
    return replace(op, family=upd.semantic_kind, dtype=glue.dst_dtype, quant=upd.quant, vector_ops=sz if upd.semantic_kind == "cast" else 0, mte2_bytes=rd, mte3_bytes=wr, hbm_bytes=rd + wr)


def executable_edges(ops: tuple[OpSpec, ...], edges: Mapping[str, _Edges], aliases: frozenset[str], affine_glue: Mapping[str, affine_legalize.MaterializeGlueOpWitness]) -> dict[str, _Edges]:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec stream to ``executable_edges_logical``."""
    return executable_edges_logical(fr.bridge_ops_to_logical(ops), edges, aliases, affine_glue)


def validate_affine_contraction(op: OpSpec, abi: ResolvedAbiCapability, witnesses: tuple[affine_legalize.AbsorbedByFusedKernelWitness, ...], inputs: _Values) -> None:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec to ``validate_affine_contraction_logical``."""
    if witnesses:
        validate_affine_contraction_logical(fr.bridge_op_to_logical(op), abi, witnesses, inputs)


def has_affine_ports(entry: RankOps) -> bool:
    return any(op.ports.affine_realizations for op in entry.ops)


def _affine_glue_to_op(node: LogicalOpNode, tr: affine_legalize.AffineTransfer | None) -> OpSpec:
    sh, dt = fr.node_primary_shape(node), fr.node_primary_dtype(node).value
    rd = float(tr.source.payload_bytes if tr is not None else sum(s.logical_bytes for s in node.logical_inputs))
    wr = float(tr.destination.payload_bytes if tr is not None else sum(s.logical_bytes for s in node.logical_outputs))
    return OpSpec(node.op_id, node.semantic_kind, node.role, node.stage, node.layer_idx, node.requests,
                  sh, sh, sh, sh, hbm_bytes=rd + wr, mte2_bytes=rd, mte3_bytes=wr, vector_ops=prod(sh) if node.semantic_kind == "cast" else 0,
                  deps=node.data_deps, dtype=dt, layout="ND", stream=node.stream, capture=node.capture, precision_abi=EMPTY_SLOT, ports=node.ports)


def prepare_affine_ports(
    entry: RankOps, by_id: dict[str, OpSpec], values: dict[str, _Values], edges: dict[str, _Edges],
    bind_inputs: _BindInputs, structural_aliases: frozenset[str], legacy_glue: Mapping[str, affine_legalize.MaterializeGlueOpWitness],
) -> AffineRankRewrite:
    """# TEMP_B2_TO_B4_BRIDGE: adapt RankOps to ``prepare_affine_ports_logical``."""
    if not has_affine_ports(entry):
        return AffineRankRewrite(entry.ops, {}, {}, {}, {})
    orig = fr.bridge_ops_to_logical(entry.ops)
    node_by_id = {n.op_id: n for n in orig}

    def _bind_node(node: LogicalOpNode, deps: tuple[str, ...], vals: Mapping[str, _Values], n_by_id: Mapping[str, LogicalOpNode]) -> _Values:
        for oid, cand in n_by_id.items():
            if oid not in by_id:
                by_id[oid] = _affine_glue_to_op(cand, None)
        return bind_inputs(by_id[node.op_id], deps, vals, by_id)

    lrw = prepare_affine_ports_logical(orig, entry.replica, node_by_id, values, edges, _bind_node, structural_aliases, legacy_glue)
    orig_by_id = {op.op_id: op for op in entry.ops}
    out_ops = [orig_by_id[n.op_id] if n.op_id in orig_by_id else by_id.setdefault(n.op_id, _affine_glue_to_op(n, lrw.transfers.get(n.op_id))) for n in lrw.nodes]
    return AffineRankRewrite(tuple(out_ops), lrw.inputs, lrw.transfers, lrw.verdicts, lrw.absorbed)


def affine_transfer_demands(entry: RankOps, rewrite: AffineRankRewrite, owner_die: Callable[[int, int], int]) -> Iterable[subgraph_conservation.SubgraphDemandEntry]:
    for op in rewrite.ops:
        if (tr := rewrite.transfers.get(op.op_id)) is None:
            continue
        tgt, owner = tr.destination, (entry.replica, op.stage, owner_die(entry.replica, op.stage))
        casts = prod(tgt.shape) if tr.kind == "Cast" else 0
        yield subgraph_conservation.SubgraphDemandEntry(
            *owner, op.op_id, f"{op.op_id}:affine:output", required_aiv_ops=casts, required_payload_bytes=tgt.payload_bytes,
            address_runs=physical_plan.affine_output_runs(tgt),
            semantic_work=(subgraph_conservation.SemanticWorkItem(f"{op.op_id}:cast", "vector_alu", tr.source.dtype, casts, ("aiv_simd", "aiv_simt"), replica=owner[0], pp_stage=owner[1], die=owner[2]),) if casts else (),
            precision_transitions=(subgraph_conservation.PrecisionTransition(tr.source.dtype, tgt.dtype),) if casts else (),
            payload_dtype=tgt.dtype, payload_shape=Slot.of(tgt.shape), bound_output_port="output",
        )


def apply_release_track_isolation(ops: tuple[OpSpec, ...], *, soc_arch: str, feature_plan: ResolvedFeaturePlan, stack_revision: str) -> tuple[OpSpec, ...]:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec stream to ``apply_release_track_isolation_logical``."""
    if stack_revision not in _P253_STACK_REVISIONS or soc_arch not in _NIGHTLY_SK_DAV_BY_ARCH:
        return ops
    orig = fr.bridge_ops_to_logical(ops)
    rw = apply_release_track_isolation_logical(orig, soc_arch=soc_arch, feature_plan=feature_plan, stack_revision=stack_revision)
    return ops if rw == orig else tuple(fr.bridge_logical_to_ops(rw, ops, orig))
