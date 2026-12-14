# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Logical graph edge ordering, value production, input resolution, and port projection.

[Role] Derive data/control edges, produced values, consumer inputs, layouts, and ABI port signatures.
[Invariants] Every value and port preserves typed shape, dtype, layout, and scale-plane lineage.
[Timeouts & Locks] Pure in-memory projections with no I/O or locks.
[Side-Effect Policy] Constructs immutable IR value and port descriptors without mutating input ops.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from math import ceil, prod
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.graph_rewrite import bound_operand as _bound_operand
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code, parse_optional_dtype_code
from mindie_agent.sim.ir.conservation import PortName
from mindie_agent.sim.ir.leaf_linkage import ScalePlane, TensorPortContract
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.physical_plan import PhysicalTensorLayout, parse_physical_storage_format
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.program.implementation_audit import input_ports
from mindie_agent.sim.prediction.values.rewrite import add_input_ports
from mindie_agent.sim.prediction.values.typed import (
    LoweringValue,
    index_selection_value,
    produced_values,
    typed_value,
)
from mindie_agent.sim.prediction.values.uses import producer_input_values
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import (
    OpSpec,
    control_dependency_names,
    declared_control_order,
    input_port_entries,
)
from mindie_agent.sim.schema.tensors import TensorLayout

from .geometry import _pair_packed_e8m0_shape, _scale_kind, _sparse_mla_prefill
from .types import (
    _AGMM_KINDS,
    _INDEXER_FAMILIES,
    _MATRIX_SHAPE_RANK,
    _MX_SCALE_DEFAULT_GROUP,
    _QSA_MASK_COPY_NATIVE_KIND,
    _QSA_MASK_PREP_NATIVE_KIND,
    _QSA_MASK_SCATTER_NATIVE_KIND,
    _SCALE_OUTPUTS,
    _abi_dtype,
    _AbiPorts,
    _declared_abi_port,
    _Edges,
    _is_moe_receive_reorder,
    _is_operand_layout,
    _is_route_pack_op,
    _is_route_unpack_op,
    _is_router_weight_gather,
    _kernels,
    _layout_shape,
    _operands,
    _RankOpsById,
    _storage_format,
    _text,
    _Values,
    _ValuesById,
)

_KDA_BFG_MATERIALIZATION_REASONS: Final[frozenset[str]] = frozenset({
    "packed_BFG_beta_Cast.AutoContiguous",
    "packed_BFG_beta_float",
    "packed_BFG_raw_gate_contiguous",
})
_SPARSE_REMAP_KERNEL: Final[str] = "_remap_sort"


def _ordered_edges(op: OpSpec, by_id: _RankOpsById) -> _Edges:
    controls = control_dependency_names(op, by_id)
    if op.execution.attention.cache_kind.text_or("") == "index_store":
        controls |= frozenset(
            dep for dep in op.deps if dep in by_id
            and by_id[dep].execution.attention.cache_kind.text_or("") == "index_scale_store"
        )
    data_aliases: dict[str, str] = {}
    if op.phase == "draft" and op.family in {"rmsnorm", "add_rmsnorm", "elementwise"}:
        for dep in op.deps:
            if (scatter := by_id.get(dep)) is not None and scatter.execution.speculation.draft_vocab_size.present:
                # Decoding the next EAGLE step waits for the vocabulary remap.
                # The recurrent feature is the selected hidden row feeding logits.
                source = scatter
                while len(source.deps) == 1:
                    parent = by_id.get(source.deps[0])
                    if parent is None:
                        break
                    if source.family == "logits":
                        data_aliases[dep] = parent.op_id
                        controls |= {dep}
                        break
                    source = parent
    # Unary KDA beta/decay stages append stream waits after the source operand.
    if (
        (op.stream == "kda_bfg" and op.family in {"view", "cast", "tensor_copy", "sigmoid"})
        or op.ports.materialization_reason.text_or("") in _KDA_BFG_MATERIALIZATION_REASONS
    ):
        explicit = {port["op"] for port in input_ports(op) if port.get("output")}
        controls |= frozenset(op.deps[1:]) - explicit
    if op.family == "rmsnorm" and op.op_id.endswith(".post_experts_norm"):
        # The sandwich norm reads the joined expert payload and waits for the branch norms.
        prefix = op.op_id.removesuffix(".post_experts_norm")
        explicit = {dep for dep, _ in input_port_entries(op.ports)}
        branch_norms = {f"{prefix}.pre_experts_norm", f"{prefix}.router_norm"}
        controls |= branch_norms.intersection(op.deps) - explicit
    order = (*op.deps, *declared_control_order(op.ports))
    data = (data_aliases.get(dep, dep) for dep in op.deps if dep not in controls or dep in data_aliases)
    return tuple(dict.fromkeys(data, True)), tuple(dict.fromkeys((dep for dep in order if dep in controls), True))


def _produced(op: OpSpec, by_id: _RankOpsById) -> _Values:
    kernels = _kernels(op)
    topk = op.execution.attention.sel_topk.value_or(kernels.sel_topk.value_or(0))
    if kernels.indexer_kind.text_or("") == "qsa_lightning_indexer_v2" and topk:
        # Scoring describes dot-product geometry. The fused operator publishes indices.
        rows = (
            kernels.sparse_indexer.value.query_tokens
            if kernels.sparse_indexer.present
            else (
                sum(sequence.query for sequence in op.execution.attention.sequences)
                or (op.local_shape[0] if op.local_shape else 0)
            )
        )
        op = replace(
            op, ports=replace(op.ports, output_shape=Slot.of((rows, topk))),
            quant=replace(op.quant, output_format=Slot.of("int32")),
        )
    if (
        op.family in _INDEXER_FAMILIES and kernels.sparse_indexer.present
        and kernels.sparse_indexer.value.fused_topk
        and op.quant.selection_output_dtype == Slot.of(DTypeCode.INT32)
        and not op.ports.tensor_outputs
    ):
        call = kernels.sparse_indexer.value
        op = replace(
            op, ports=replace(op.ports, output_shape=Slot.of((call.query_tokens, call.topk_items))),
            quant=replace(op.quant, output_format=Slot.of("int32")),
        )
    if op.family in _AGMM_KINDS and len(op.local_shape) == _MATRIX_SHAPE_RANK:
        # The absorbed gather declares its intermediate buffer, while the GEMM produces M x N.
        op = op.with_ports(replace(op.ports, output_shape=Slot.of((op.local_shape[0], op.local_shape[1]))))
    # Older allreduce emitters put wire volume in the shape field.
    if (
        op.family == "allreduce" and len(op.local_shape) == 1 and op.local_shape[0] == op.link_bytes
        and len(op.deps) == 1 and (source := by_id.get(op.deps[0])) is not None
        and source.family != "allreduce" and (values := produced_values(source))
    ):
        shape = tuple(values[0]["logical_shape"])
        op = replace(op, local_shape=shape)
    if _is_route_pack_op(op):
        producer = op.ports.payload_producer
        source = by_id.get(producer.value.value) if producer.present else None
        if source is not None and (payload := produced_values(source)) and payload[0]["logical_shape"]:
            pointwise = op.execution.pointwise
            width = pointwise.hidden_size.value_or(payload[0]["logical_shape"][-1])
            op = op.with_execution(replace(op.execution, pointwise=replace(pointwise, hidden_size=Slot.of(width))))
    if (
        op.execution.attention.inverse.value_or(False)
        and _text(op.execution.lowering.native_kind) == "InplacePartialRotaryMul"
        and len(op.deps) == 1 and not op.ports.native_tensor_view.present
    ):
        source = by_id.get(op.deps[0])
        if source is not None and (values := produced_values(source)):
            op = op.with_ports(replace(op.ports, output_shape=Slot.of(tuple(values[0]["logical_shape"]))))
    has_declared_output = bool(
        op.dtype or op.ports.tensor_outputs or op.returns
        or op.quant.output_format.present or op.quant.output_dtype.present
        or (op.precision_abi.present and op.precision_abi.value.output_dtype)
    )
    if op.execution.recurrent.state_contract.text_or() == "state_publish" or not has_declared_output:
        return ()
    return produced_values(op)


def _tensors(values: _Values) -> tuple[TensorSpec, ...]:
    return tuple(TensorSpec(
        value["value_id"], tuple(value["logical_shape"]), parse_dtype_code(value["dtype"]), ceil(value["bytes"]),
    ) for value in values)


def _vision_input(
    name: str, dtype: str, shape: tuple[int, ...], *,
    source: Slot[LoweringValue] = EMPTY_SLOT, layout: Slot[TensorLayout] = EMPTY_SLOT,
) -> LoweringValue:
    return {
        **typed_value(
            producer=source.value["producer"] if source.present else "", dtype=dtype, shape=shape,
            output=source.value["output"] if source.present else name, role="input",
            source="vision_operand", layout=layout.value if layout.present else None,
        ),
        "consumer_field": name,
    }


def _inputs(op: OpSpec, data_deps: tuple[str, ...], values: _ValuesById, by_id: _RankOpsById) -> _Values:
    op = replace(op, deps=data_deps)
    if op.execution.lowering.semantic_family.text_or("") == "vision_position_embedding":
        rows, width = op.local_shape
        return (
            _vision_input("self", op.dtype, (op.execution.token_work.pos_embed_tokens.value_or(0), width)),
            _vision_input("indices", "int32", (rows,)),
        )
    if slice_shape := op.ports.vision_slice_shape.value_or(()):
        source, = (values[dep][0] for dep in data_deps)
        layout = TensorLayout.contiguous(source["logical_shape"])
        if op.ports.vision_slice_start.present:
            row, column = op.ports.vision_slice_start.value
            batch, length, heads, dim = slice_shape
            layout = layout.narrow(0, row, batch * length).narrow(1, column, heads * dim)
            view_layout = layout.reshape_view(slice_shape)
            if not view_layout.found:
                raise ModelingError(f"vision_qkv_slice_layout_invalid:{op.op_id}")
            layout = view_layout.value
        else:
            layout = layout.narrow(-1, 0, slice_shape[-1])
        return (_vision_input("src", source["dtype"], slice_shape, source=Slot.of(source), layout=Slot.of(layout)),)
    if width := _kernels(op).vision_bias_width.value_or(0):
        activation, = producer_input_values(op, values, op.dtype)
        return activation, _vision_input("bias", op.dtype, (width,))
    sparse_metadata = any(binding.port.value == "metadata" for binding in op.ports.input_bindings.value_or(()))
    if _kernels(op).paired_float_sfa.value_or(False) or _sparse_mla_prefill(op) or sparse_metadata:
        inputs = producer_input_values(op, values, op.dtype)
        bound: list[LoweringValue] = []
        for value in inputs:
            source_op = by_id.get(value["producer"])
            if (
                _abi_dtype(value["dtype"]) == "int32" and source_op is not None
                and (
                    source_op.family in {"indexer", "sparse_indexer", "lightning_indexer", "pooled_indexer", "topk"}
                    or _kernels(source_op).candidate_merge.present
                    or _operands(source_op).selection_capacity.present
                    or _text(source_op.execution.lowering.kernel) == _SPARSE_REMAP_KERNEL
                )
            ):
                value = value.copy()
                value["consumer_field"] = "sparse_indices"
            elif sparse_metadata and source_op is not None and source_op.family in {"cache_store", "kv_cache_write"}:
                value = value.copy()
                value["consumer_field"] = "ori_kv"
            bound.append(value)
        return tuple(bound)
    if op.family == "elementwise" and op.returns == ("candidate_lengths",):
        selection, = data_deps
        value = index_selection_value(by_id[selection], values[selection][0])
        return producer_input_values(op, {selection: (value,)}, op.dtype)
    if _text(op.execution.lowering.native_kind) == cann_symbols.QuantSparseLightningIndexer and data_deps:
        query_id = data_deps[0]
        op = add_input_ports(op, (
            {"op": query_id, "output": "payload"},
            {"op": query_id, "output": "index_scales"},
        ))
    if (
        op.family == "cast" and len(data_deps) == 1 and data_deps[0] in values
        and not (op.ports.source_output.present or input_ports(op))
    ):
        source_dtype = op.quant.input_dtype.text_or(op.quant.input_format.text_or(""))
        matched = tuple(
            str(value["output"]) for value in values[data_deps[0]]
            if source_dtype and _abi_dtype(value["dtype"]) == _abi_dtype(source_dtype)
            and tuple(value["logical_shape"]) == op.local_shape
        )
        if len(matched) == 1:
            op = replace(op, ports=replace(op.ports, source_output=Slot.of(PortName(matched[0]))))
    if (
        op.phase.startswith("draft") and op.layer == -1 and op.family == "gemm"
        and not op.execution.lowering.context_projection_mode.present
        and not (
            len(data_deps) == 1
            and (dep_op := by_id.get(data_deps[0])) is not None
            and dep_op.family == "rmsnorm"
            and not dep_op.execution.lowering.native_implementation.present
        )
    ):
        # Readiness edges can carry token IDs or individual feature slices.
        # The projection reads the assembled feature matrix declared by the GEMM.
        dtype = op.precision_abi.value.input_dtype if op.precision_abi.present else op.quant.input_format.text_or("")
        return producer_input_values(replace(op, deps=()), values, dtype)
    routing_fields: tuple[tuple[str, tuple[str, ...], str], ...] = ()
    is_weight_gather = _is_router_weight_gather(op)
    is_route_pack = _is_route_pack_op(op)
    if is_route_pack or is_weight_gather:
        role = "indices" if is_weight_gather else "expert_idx"
        routing_fields = ((_text(op.ports.topk_ids_producer), ("ids", "expert_idx", "topk_ids"), role),)
    elif _is_route_unpack_op(op):
        routing_fields = (
            (_text(_operands(op).inverse_index_producer), ("inverse_indices", "expanded_row_idx"), "inverse_indices"),
            (next((dep for dep in data_deps if any(value["output"] == "weights" for value in values.get(dep, ()))), ""),
             ("weights",), "weights"),
        )
    if routing_fields:
        explicit = {port["op"] for port in input_ports(op) if port.get("output")}
        ports, roles = [], {}
        for producer, outputs, role in routing_fields:
            if producer not in data_deps:
                continue
            produced = values.get(producer, ())
            selected = next((value for value in produced if value["output"] in outputs), None)
            if selected is None and role in {"indices", "expert_idx"} and produced:
                selected = produced[0] if _abi_dtype(produced[0]["dtype"]) == "int32" else None
            if selected is not None:
                if producer not in explicit:
                    ports.append({"op": producer, "output": str(selected["output"])})
                roles[producer, selected["output"]] = role
        if (
            is_route_pack and not op.execution.moe.moe_init_routing.present
            and _text(op.ports.payload_producer) in data_deps and roles
        ):
            bound_ids = {_text(op.ports.payload_producer), *explicit, *(producer for producer, _ in roles)}
            op = replace(op, deps=tuple(dep for dep in data_deps if dep in bound_ids))
        inputs = producer_input_values(add_input_ports(op, ports), values, op.dtype)
        bound = []
        for value in inputs:
            if bound_role := roles.get((value["producer"], value["output"])):
                value = value.copy()
                value["consumer_field"] = bound_role
            bound.append(value)
        return tuple(bound)
    if op.family == "add_rmsnorm":
        explicit = {port["op"] for port in input_ports(op) if port.get("output")}
        dtype = _abi_dtype(op.dtype)
        residuals = []
        for dep in data_deps:
            produced = values.get(dep, ())
            if (
                dep not in explicit and produced and produced[0]["output"] == "payload"
                and _abi_dtype(produced[0]["dtype"]) != dtype
                and any(value["output"] == "residual" and _abi_dtype(value["dtype"]) == dtype for value in produced)
            ):
                residuals.append({"op": dep, "output": "residual"})
        op = add_input_ports(op, residuals)
    inputs = producer_input_values(op, values, op.dtype)
    if _is_moe_receive_reorder(op):
        ids, = op.ports.tensor_inputs
        return (*inputs, _bound_operand(ids.port.value, ids.dtype.value.value, ids.shape.value))
    native_kind = _text(op.execution.lowering.native_kind)
    if native_kind == _QSA_MASK_PREP_NATIVE_KIND:
        compact, = inputs
        shape = op.ports.compact_indices_shape.value_or(())
        compact = compact.copy()
        compact["logical_shape"] = shape
        compact["bytes"] = prod(shape) * dtype_bytes(compact["dtype"])
        visible = typed_value(
            producer="", dtype="int32", shape=(op.local_shape[0],),
            output="visible_lens", role="input", source="qsa_fia_caller",
        )
        return (compact, visible)
    if native_kind == _QSA_MASK_SCATTER_NATIVE_KIND:
        destination, *updates = inputs
        destination = destination.copy()
        destination["logical_shape"] = destination["storage_shape"]
        destination["bytes"] = destination["storage_bytes"]
        return (destination, *updates)
    if native_kind == _QSA_MASK_COPY_NATIVE_KIND and op.family == "copy":
        source, = inputs
        layout = TensorLayout.contiguous(tuple(source["storage_shape"])).narrow(-1, 0, op.local_shape[-1])
        return (typed_value(
            producer=source["producer"], dtype=source["dtype"], layout=layout,
            shape=op.local_shape, output=source["output"], role="input", source="qsa_fia_mask_copy",
        ),)
    if op.family == "o_projection" and _operands(op).activation_concat_axis.present:
        # Equal-width attention groups occupy consecutive slices of the Wo input.
        activation, *parameters = inputs
        rows, _, width = op.local_shape
        shape = (rows, width)
        activation = activation.copy()
        activation["logical_shape"] = shape
        activation["storage_shape"] = shape
        return (activation, *parameters)
    return inputs


def _caller_output_port(op: OpSpec) -> str:
    if op.ports.published_call_output.present:
        return op.ports.published_call_output.value.value
    if (
        op.family == "tensor_copy" and op.ports.materialization_reason.text_or("") == "caller_owned_output"
        and op.execution.operands.present
    ):
        target = op.execution.operands.value.target_output
        if target.present and target.value.value.startswith("caller:"):
            return target.value.value.removeprefix("caller:")
    return ""


def _layouts(values: _Values) -> tuple[PhysicalTensorLayout, ...]:
    return tuple(PhysicalTensorLayout(
        value["value_id"], tuple(value["logical_shape"]), tuple(value["storage_shape"]),
        parse_physical_storage_format(
            value["layout_name"] if "layout_name" in value and value["layout_name"] else value["layout_kind"]
        ),
        parse_dtype_code(value["dtype"]),
        ceil(value["bytes"]), ceil(value["storage_bytes"]),
        ceil(value["storage_bytes"]) if value["role"] == "scale" else 0,
    ) for value in values)


def _ports(values: _Values, *, inputs: bool = False) -> Iterator[TensorPortContract]:
    scales = {value["producer"]: value for value in values if value["output"] in _SCALE_OUTPUTS}
    payload_producers = {
        value["producer"] for value in values
        if value["output"] not in _SCALE_OUTPUTS and value["producer"]
    }
    detached_scales = tuple(
        value for value in values
        if inputs and value["output"] in _SCALE_OUTPUTS
        and value["producer"] not in payload_producers
    )
    for value, layout in zip(values, _layouts(values), strict=True):
        producer = value["producer"]
        name = str(value["output"])
        quant = value.get("quant", "")
        live = bool(layout.logical_shape) and min(layout.logical_shape) > 0
        quantized = live and bool(producer) and name not in _SCALE_OUTPUTS and (
            bool(quant) or _abi_dtype(layout.dtype) in {"int8", "int4", "fp8_e4m3fn", "fp8_e5m2", "fp4_e2m1"}
        )
        scale = scales.get(producer) if quantized else None
        detached = False
        is_weight = name == "weight" or ("consumer_field" in value and value["consumer_field"] == "weight")
        if scale is None and inputs and detached_scales and quantized and not is_weight:
            matches = tuple(
                candidate for candidate in detached_scales
                if candidate["logical_shape"] and tuple(candidate["logical_shape"])[:1] == layout.logical_shape[:1]
            )
            if len(matches) == 1:
                scale = matches[0]
                detached = True
        plane = _scale_kind(layout.dtype, quant, Slot.of(scale) if scale is not None else EMPTY_SLOT)
        group = 0
        scale_port = ""
        if scale is not None and not detached:
            scale_port = str((scale.get("consumer_field") if inputs else None) or scale["output"])
        if plane == "e8m0_block1x32" and scale is not None:
            scale_elements = prod(scale["logical_shape"])
            extent, remainder = divmod(prod(layout.logical_shape), scale_elements) if scale_elements else (0, 0)
            group = extent if extent >= _MX_SCALE_DEFAULT_GROUP and not remainder else _MX_SCALE_DEFAULT_GROUP
        elif scale is not None and len(scale["logical_shape"]) == 2 and layout.logical_shape:
            groups = scale["logical_shape"][-1]
            if groups > 0 and layout.logical_shape[-1] % groups == 0:
                group = layout.logical_shape[-1] // groups
        phys_shape = layout.physical_shape
        phys_bytes = layout.physical_bytes
        if name in _SCALE_OUTPUTS and live and _abi_dtype(layout.dtype) == "fp8_e8m0":
            packed_shape = _pair_packed_e8m0_shape(phys_shape)
            if packed_shape != phys_shape:
                phys_shape = packed_shape
                phys_bytes = ceil(prod(packed_shape) * dtype_bytes(layout.dtype))
        if scale is not None:
            raw_scale_shape = tuple(scale["storage_shape"])
            scale_shape = _pair_packed_e8m0_shape(raw_scale_shape) if plane == "e8m0_block1x32" else raw_scale_shape
            scale_bytes = (
                ceil(prod(scale_shape) * dtype_bytes(scale["dtype"]))
                if scale_shape != raw_scale_shape else ceil(scale["storage_bytes"])
            )
        else:
            scale_shape = ()
            scale_bytes = (
                phys_bytes if name in _SCALE_OUTPUTS and live and phys_shape != layout.physical_shape
                else (layout.scale_bytes if live else 0)
            )
        yield TensorPortContract(
            str(value.get("consumer_field", name)) if inputs else name,
            _storage_format(layout.storage_format), layout.dtype, layout.logical_shape,
            phys_shape, layout.payload_bytes, phys_bytes,
            scales=ScalePlane(
                plane, parse_optional_dtype_code(scale["dtype"]) if scale else "", "",
                scale_shape, scale_bytes, group, scale_port,
            ),
            producer_op_id=producer if inputs else "",
            producer_port_name=name if inputs else "",
            quant_already_materialized=bool(quant and value["materialized"]),
        )


def _abi_ports(
    values: _Values, ports: tuple[TensorPortContract, ...], *,
    matrix_inputs: bool = False, launch_rows: int = 0, launch_cols: int = 0,
) -> Iterator[OperandPortSig]:
    for value, port in zip(values, ports, strict=True):
        if matrix_inputs and value["output"] in _SCALE_OUTPUTS:
            continue
        layout = str(value.get("layout_name") or value["layout_kind"]).upper()
        layout = "FRACTAL_NZ" if layout == "NZ" else "PA_BBND" if layout == "PA_BSND" else layout
        abi_layout = layout if _is_operand_layout(layout) else (
            port.storage_format if _is_operand_layout(port.storage_format) else "ND"
        )
        shape = port.logical_shape
        access = value.get("access_shape")
        if (
            matrix_inputs and value["role"] == "activation" and access
            and shape and port.physical_shape and shape[0] < port.physical_shape[0]
            and prod(access) == prod(port.physical_shape)
        ):
            # The projection reads the full token-row allocation, including padding.
            shape = port.physical_shape
        if len(shape) == len(port.physical_shape) >= 2:
            row_pad = bool(launch_rows and shape[0] < launch_rows == port.physical_shape[0])
            col_pad = bool(launch_cols and shape[-1] < launch_cols == port.physical_shape[-1])
            if (row_pad and shape[1:] == port.physical_shape[1:]) or (
                col_pad and (shape[:-1] == port.physical_shape[:-1] or (row_pad and shape[1:-1] == port.physical_shape[1:-1]))
            ):
                shape = port.physical_shape
        group_shape = (port.scale_group_size,) if port.scale_group_size else ()
        yield OperandPortSig.create(
            port.port_name, _abi_dtype(port.dtype), abi_layout,
            bool(value.get("transposed")), shape,
            str(value.get("quant") or "none"), group_shape,
            _abi_dtype(port.scale_dtype) if port.scale_dtype else "none", port.scale_shape,
        )


def _ideal_input_ports(inputs: _Values, ports: tuple[TensorPortContract, ...]) -> _AbiPorts:
    # Several producer edges may expose the same output name to one consumer.
    # The ideal signature identifies those inputs by occurrence position.
    counts = Counter(port.port_name for port in ports)
    return tuple(
        replace(port, role=f"{index}:{port.role}") if counts[port.role] > 1 else port
        for index, port in enumerate(_abi_ports(inputs, ports))
    )


def _materialization_inputs(node: LogicalOpNode, op: OpSpec, inputs: _AbiPorts, output: OperandPortSig) -> _AbiPorts:
    """Use the caller's tensor views when producer edges expose whole allocations."""
    if node.semantic_kind != "tensor_copy":
        return inputs
    ports = op.ports
    reason = ports.materialization_reason.text_or("")
    if reason == "concatenate":
        layouts = tuple(view.layout.value for view in ports.source_views if view.layout.present)
        shapes = tuple(layout.shape.value_or(()) for layout in layouts)
        if shapes and sum(prod(shape) for shape in shapes) == prod(output.shape):
            if len(inputs) == 1 and all(layout.storage_shape.value_or(()) == inputs[0].shape for layout in layouts):
                inputs = inputs * len(shapes)
            if len(inputs) == len(shapes):
                return tuple(replace(port, shape=shape) for port, shape in zip(inputs, shapes, strict=True))
        return inputs
    source_shape = _layout_shape(ports.source_layout)
    if not source_shape:
        return inputs
    if not inputs and ports.source_input.present and (dtype := op.quant.input_format.text_or("")):
        return (_declared_abi_port("src", dtype, source_shape),)
    if not inputs or prod(source_shape) > prod(inputs[0].shape):
        return inputs
    source = replace(inputs[0], shape=source_shape)
    if len(inputs) == 2 and reason == "caller_owned_output":
        destination_shape = _layout_shape(ports.target_layout)
        if destination_shape and prod(destination_shape) <= prod(inputs[1].shape):
            return (source, replace(inputs[1], shape=destination_shape))
    return (source, *inputs[1:])
