# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed-contract ABI port builders for matrix, QFA, attention, rotary, norm, and cache kernels.

[Role] Derive OperandPortSig tuples for core compute and cache operators directly from typed IR contracts.
[Invariants] Isolates CANN ABI port projection onto typed IR contracts; returns immutable OperandPortSig tuples.
[Timeouts & Locks] Synchronous in-memory projections with no locks.
[Side-Effect Policy] Read-only over immutable OpSpec records; returns OperandPortSig tuples.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.bindings import domain_id_text
from mindie_agent.sim.ir.leaf_specs import RecurrentKernelSpec
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.physical_plan import HC_COMBINE, HC_COMBINE_FINAL, HC_COMBINE_NORM
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.attention.leaf import qfa_query_scale
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec, TensorPrecisionABI

from .geometry import (
    _matrix_transposes,
    _rotary_params,
    _typed_attention_geometry_tuple,
    _typed_input_port_shape,
)
from .types import (
    _ATTN_4D_RANK,
    _ATTN_5D_RANK,
    _EMPTY_VIEW,
    _FOLD_INDEXER_CACHE_SYMBOL,
    _MATRIX_AUXILIARY_ROLES,
    _MATRIX_SHAPE_RANK,
    _MAX_ROW_TENSOR_RANK,
    _MIN_ROW_TENSOR_RANK,
    _MLA_FAMILIES,
    _MX_SCALE_DEFAULT_GROUP,
    _ROUTING_SIDE_ROLES,
    _SCATTER_CACHE_NATIVE_KIND,
    _abi_dtype,
    _AbiPorts,
    _attention_geometry,
    _declared_abi_layout,
    _declared_abi_port,
    _kernels,
    _matrix_execution,
    _native_view_kind,
    _RankOpsById,
    _request_shapes,
    _storage_format,
    _tensor_port,
    _text,
)

_QFA_PAGE_TOKENS: Final[int] = 512
_QFA_SCALE_GROUP: Final[int] = 32
_QFA_SCALE_FRAGMENT: Final[int] = 16
_MAX_ROTARY_TENSOR_RANK: Final[int] = 4
_HC_PRE_SYMBOL: Final[str] = "_C_ascend.hc_pre"
_HC_POST_SYMBOL: Final[str] = "_C_ascend.hc_post"
_HC_NPU_POST_SYMBOL: Final[str] = "_C_ascend.npu_hc_post"
_HC_TEXT_GATED_MOTIF: Final[str] = "text_gated_residual"
_HC_COMBINE_NORM_MOTIF: Final[str] = "hc_combine_norm"
_HC_POST_INPUT_COUNT: Final[int] = 4
_HC_FINAL_INPUT_COUNT: Final[int] = 3

_KDA_PACKED_SLICE_BY_CATEGORY: Final[Mapping[str, str]] = MappingProxyType({
    "kda.f_b": "f_a",
    "kda.g_b": "g_a",
})


def _matrix_quant_port(
    port: OperandPortSig, *, weight: bool, precision: Slot[TensorPrecisionABI], activation_scale: str,
) -> OperandPortSig:
    binding = precision.value if precision.present else None
    if binding is not None and binding.output_dtype == "int32" and not (
        binding.weight_scale_dtype if weight else binding.act_scale_dtype
    ):
        return replace(port, quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=())
    scale_dtype, group_shape = port.scale_dtype, port.group_shape
    if weight and binding is not None and binding.weight_scale_dtype:
        scale_dtype = _abi_dtype(binding.weight_scale_dtype)
    elif not weight and scale_dtype == "none" and activation_scale:
        scale_dtype = _abi_dtype(activation_scale)
    if scale_dtype == "fp8_e8m0" and port.dtype in {"fp4_e2m1", "fp8_e4m3fn", "fp8_e5m2"}:
        mode, group_shape = ("mx_fp4" if port.dtype == "fp4_e2m1" else "mx_fp8"), (_MX_SCALE_DEFAULT_GROUP,)
    elif port.dtype in {"int8", "int4"} and scale_dtype in {"fp32", "bf16", "fp16", "uint64"}:
        mode = ("w4a8_int" if port.dtype == "int4" else "per_channel_int8") if weight else "per_token_int8"
    elif port.dtype in {"fp8_e4m3fn", "fp8_e5m2"} and scale_dtype in {"fp32", "bf16", "fp16", "uint64"}:
        mode = "per_channel_fp8" if weight else "per_token_fp8"
    else:
        mode = "dense" if port.dtype in {"bf16", "fp16", "fp32"} else port.quant_mode
    return replace(port, quant_mode=mode, group_shape=group_shape, scale_dtype=scale_dtype)


def _matrix_abi_ports(
    op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts, by_id: _RankOpsById,
) -> tuple[_AbiPorts, _AbiPorts, bool]:
    grouped = op.family in {"grouped_gemm", "grouped_moe"}
    banks = op.execution.lowering.matrix_weight_bank_groups.value_or(0) if grouped else 0
    weight_index = next(
        (idx for idx, port in enumerate(inputs)
         if port.role == "weight" or (banks and port.role.startswith("weight_slice"))),
        None,
    )
    if len(inputs) < 2 or len(outputs) != 1 or weight_index is None:
        return inputs, outputs, False
    weights = {weight_index}
    if banks:
        weights.update(idx for idx, port in enumerate(inputs) if port.role.startswith("weight_slice"))
    weight = inputs[weight_index]
    transpose_a, transpose_b = _matrix_transposes(op)
    expected_k = weight.shape[-2 if not transpose_b else -1] if len(weight.shape) >= 2 else None
    candidates = tuple(
        (idx, port) for idx, port in enumerate(inputs)
        if idx not in weights and len(port.shape) >= (2 if transpose_a else 1)
        and port.role not in _MATRIX_AUXILIARY_ROLES
    )
    if not candidates:
        return inputs, outputs, False
    activation_index, activation = next(
        ((idx, port) for idx, port in candidates if port.shape[-2 if transpose_a else -1] == expected_k),
        candidates[0],
    )
    auxiliary = tuple(
        port for idx, port in enumerate(inputs)
        if idx not in weights and idx != activation_index and port.role not in _ROUTING_SIDE_ROLES
    )
    output = outputs[0]
    batched = _native_view_kind(op) == "transpose_batchmatmul"
    precision = op.precision_abi.value if op.precision_abi.present else None
    resident = (precision.weight_layout if precision else op.ports.layout_b.text_or("")) or op.quant.weight_layout.text_or("")
    if resident and _storage_format(resident) == "NZ":
        weight = replace(weight, layout="FRACTAL_NZ")
    act_scale = precision.act_scale_dtype if precision else op.quant.activation_scale_format.text_or("")
    activation = _matrix_quant_port(activation, weight=False, precision=op.precision_abi, activation_scale=act_scale)
    weight = _matrix_quant_port(weight, weight=True, precision=op.precision_abi, activation_scale=act_scale)
    if banks and len(weight.shape) == _MATRIX_SHAPE_RANK:
        # The native grouped call binds the rank's full weight tensor while
        # physical input ports describe active bank slices.
        scale_shape = weight.scale_shape
        if len(scale_shape) >= len(weight.shape) and scale_shape[0] == weight.shape[0]:
            scale_shape = (banks, *scale_shape[1:])
        weight = replace(
            weight,
            shape=(banks, *(dim for index, dim in enumerate(weight.shape) if index)),
            scale_shape=scale_shape,
        )
    activation = replace(activation, role="x" if grouped else "x1", transposed=transpose_a)
    weight = replace(weight, role="w" if grouped else "x2", transposed=transpose_b)
    output = replace(output, role="y")
    matrix = _matrix_execution(op)
    if batched:
        views = (*op.ports.native_tensor_views, *op.ports.tensor_inputs)
        if op.execution.lowering.native_implementation.present:
            call = op.execution.lowering.native_implementation.value
            views = (*views, *call.inputs, *call.outputs)
        shapes = {view.port.value: view.shape.value for view in views if view.shape.present}
        activation = replace(
            activation,
            shape=shapes.get("input", op.ports.input_shape.value_or(
                matrix.matrix_input_capacity_shape.value_or(activation.shape),
            )),
            layout="ND", transposed=False,
        )
        weight = replace(weight, shape=shapes.get("weight", weight.shape), layout="ND", transposed=False)
        output = replace(
            output,
            shape=shapes.get("output", op.ports.output_shape.value_or(
                matrix.matrix_output_capacity_shape.value_or(output.shape),
            )),
            layout="ND",
        )
    elif (
        not grouped and len(activation.shape) > _MATRIX_SHAPE_RANK and not activation.transposed
        and activation.shape[-1] == expected_k
    ):
        activation = replace(activation, shape=(prod(activation.shape[:-1]), expected_k), layout="ND")
        if len(output.shape) > 2 and prod(output.shape[:-1]) == activation.shape[0]:
            output = replace(output, shape=(activation.shape[0], output.shape[-1]), layout="ND")
    elif (
        not grouped and not activation.transposed and expected_k
        and (len(activation.shape) == 1 or (len(activation.shape) >= _MATRIX_SHAPE_RANK and activation.shape[-1] != expected_k))
    ):
        rows, remainder = divmod(prod(activation.shape), expected_k)
        leading_rows = {prod(activation.shape[:axis]) for axis in range(len(activation.shape))}
        if len(op.local_shape) == _MATRIX_SHAPE_RANK:
            leading_rows.add(op.local_shape[0])
        if not remainder and rows in leading_rows:
            activation = replace(activation, shape=(rows, expected_k), layout="ND")
            if len(output.shape) != 2 and prod(output.shape) == rows * weight.shape[-2 if transpose_b else -1]:
                output = replace(output, shape=(rows, weight.shape[-2 if transpose_b else -1]), layout="ND")
    elif len(op.local_shape) == _MATRIX_SHAPE_RANK:
        m, _, k = op.local_shape
        expected = (k, m) if activation.transposed else (m, k)
        factor = _KDA_PACKED_SLICE_BY_CATEGORY.get(domain_id_text(matrix.quant_category))
        packed_slice = factor is not None and any(
            part.port.value == factor
            and (part.rows.stop - part.rows.start, part.columns.stop - part.columns.start) == expected
            for dep in op.deps if dep in by_id for part in by_id[dep].ports.packed_projection_slices
        )
        zero_pruned = (
            grouped and matrix.zero_expert_num.value_or(0)
            and len(activation.shape) == 2 and activation.shape[1] == k
            and 0 < m <= activation.shape[0] and output.shape[0] == m
        )
        if packed_slice or zero_pruned or (not grouped and prod(activation.shape) == prod(expected)):
            activation = replace(
                activation, shape=expected,
                layout="ND" if activation.layout == "TND" else activation.layout,
            )
            if (
                op.family in {"gemm", "matmul", "quant_matmul"} and len(output.shape) == 2
                and output.shape[0] != m and output.shape[1] == op.local_shape[1]
            ):
                output = replace(
                    output, shape=(m, output.shape[1]),
                    layout="ND" if output.layout == "TND" else output.layout,
                )
    if grouped and (capacity := matrix.matrix_input_capacity_shape).present:
        activation = replace(activation, shape=capacity.value)
        output = replace(output, shape=matrix.matrix_output_capacity_shape.value_or(output.shape))
    if (
        not grouped and precision and precision.linear_method == "w4a16"
        and weight.dtype == "int4" and len(weight.shape) == 2
    ):
        group = precision.weight_block[-1]
        k, n = reversed(weight.shape) if weight.transposed else weight.shape
        activation = replace(activation, role="x")
        weight = replace(
            weight, role="weight", quant_mode="antiquant_per_group", group_shape=(group,),
            scale_shape=((k + group - 1) // group, n),
        )
        scale = _declared_abi_port("antiquant_scale", weight.scale_dtype, weight.scale_shape)
        return (activation, weight, scale, *auxiliary), (output,), batched
    return (activation, weight, *auxiliary), (output,), batched


def _qfa_abi_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    q, k, v = inputs
    if len(q.shape) != _MAX_ROW_TENSOR_RANK:
        return inputs, outputs
    rows, heads, width = q.shape
    geometry = _attention_geometry(op)
    kv_heads = (
        geometry.value.num_kv_heads if geometry.present
        else op.execution.attention.kv_heads.value_or(k.shape[-2] if len(k.shape) >= _MAX_ROW_TENSOR_RANK else 0)
    )
    if not kv_heads or k.dtype != v.dtype or k.dtype != "fp8_e4m3fn":
        return inputs, outputs
    if geometry.present:
        lengths = geometry.value.sequences
    else:
        lengths = tuple((sequence.query, sequence.context) for sequence in op.execution.attention.sequences)
    if not lengths:
        lengths = tuple((query, query + history) for query, history in _request_shapes(op)) or ((rows, op.local_shape[1]),)
    page_counts = tuple(ceil(kv / _QFA_PAGE_TOKENS) for _, kv in lengths)
    blocks = sum(page_counts)
    max_query = max(query for query, _ in lengths)
    scale_layout, q_scale_shape = qfa_query_scale(rows, heads, kv_heads, width, max_query)
    v_width = outputs[0].shape[-1]
    k_shape, v_shape = (
        (blocks, kv_heads, dim // _QFA_SCALE_GROUP, _QFA_PAGE_TOKENS, _QFA_SCALE_GROUP)
        for dim in (width, v_width)
    )
    scale_groups, scale_pair = q_scale_shape[-2:]
    k_scale_shape = (
        blocks, kv_heads, _QFA_PAGE_TOKENS // _QFA_SCALE_FRAGMENT,
        scale_groups, _QFA_SCALE_FRAGMENT, scale_pair,
    )
    v_scale_shape = (
        blocks, kv_heads, v_width // _QFA_SCALE_FRAGMENT,
        _QFA_PAGE_TOKENS // (_QFA_SCALE_GROUP * scale_pair), _QFA_SCALE_FRAGMENT, scale_pair,
    )
    scales = tuple(
        replace(_declared_abi_port(role, "fp8_e8m0", shape, layout), quant_mode="none")
        for role, shape, layout in (
            ("q_descale", q_scale_shape, scale_layout),
            ("k_descale", k_scale_shape, "PA_NZ"),
            ("v_descale", v_scale_shape, "PA_NZ"),
        )
    )
    payload = tuple(
        replace(
            port, dtype=k.dtype, shape=shape, layout=_declared_abi_layout(layout), quant_mode="mx_fp8",
            group_shape=(_QFA_SCALE_GROUP,), scale_dtype=scale.dtype, scale_shape=scale.shape,
        )
        for port, shape, layout, scale in zip(
            (q, k, v), (q.shape, k_shape, v_shape), ("TND", "PA_NZ", "PA_NZ"), scales, strict=True,
        )
    )
    table = replace(_declared_abi_port("block_table", "int32", (len(lengths), max(page_counts))), quant_mode="none")
    return (*payload, *scales, table), (replace(outputs[0], role="attn_out", layout="TND"),)


def _attention_abi_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    attention = op.execution.attention
    view = attention.attention_tensor_view.value_or(_EMPTY_VIEW)
    geometry = _attention_geometry(op)
    if view.query.present and view.key.present and view.value.present:
        inputs = tuple(
            _tensor_port(tensor, role, op.dtype)
            for role, tensor in (("q", view.query.value), ("k", view.key.value), ("v", view.value.value))
        )
        if view.output.present:
            output = _tensor_port(view.output.value, "out", outputs[0].dtype)
            return inputs, (output, *outputs[1:])
    elif (
        _kernels(op).mla_attention_mode.text_or("") == "unabsorbed_prefill"
        or attention.unabsorbed_mla_prefill.value_or(False)
    ) and (len(op.local_shape) == _ATTN_5D_RANK or bool(op.ports.tensor_inputs)):
        rows, cache_rows, heads, key_width, value_width = _typed_attention_geometry_tuple(op)
        inputs = (
            _declared_abi_port("q", op.dtype, (rows, heads, key_width)),
            _declared_abi_port("k", op.dtype, (cache_rows, heads, key_width)),
            _declared_abi_port("v", op.dtype, (cache_rows, heads, value_width)),
        )
        outputs = (replace(outputs[0], shape=(rows, heads, value_width)), *outputs[1:])
    elif (
        view.query.present and view.key.present and not view.value.present
        and not attention.attention_contract.present
    ):
        q = _tensor_port(view.query.value, "q", op.dtype)
        key = _tensor_port(view.key.value, "k", _text(op.quant.kv_cache_dtype, op.dtype))
        output = _tensor_port(view.output.value, "out", outputs[0].dtype) if view.output.present else replace(outputs[0], role="out")
        k_in = _typed_input_port_shape(op, frozenset({"k", "key"}))
        cache_rows = (
            (sum(length for _, length in geometry.value.sequences) if geometry.present else 0)
            or sum(seq.context for seq in attention.sequences)
            or attention.context_rows.value_or(0)
            or (k_in[0] if k_in else 0)
            or (op.local_shape[1] if len(op.local_shape) >= _ATTN_4D_RANK else 0)
        )
        if len(key.shape) == 2 and cache_rows:
            key = replace(key, shape=(cache_rows, *key.shape))
        value = replace(key, role="v", shape=(*key.shape[:-1], output.shape[-1]))
        return (q, key, value), (output, *outputs[1:])
    elif len(op.local_shape) == _ATTN_4D_RANK or (
        len(op.local_shape) == _MAX_ROW_TENSOR_RANK and bool(op.ports.tensor_inputs)
        and not _kernels(op).paired_float_sfa.value_or(False)
        and op.family not in _MLA_FAMILIES
        and not (geometry.present and geometry.value.mla.present)
    ):
        rows, cache_rows, heads, width, typed_v_width = _typed_attention_geometry_tuple(op)
        declared = geometry.value if geometry.present else None
        width = attention.head_dim.value_or(declared.head_dim if declared else width)
        heads = attention.heads.value_or(declared.num_q_heads if declared else heads)
        kv_heads = declared.num_kv_heads if declared else op.ports.kv_ports[0].heads if op.ports.kv_ports else heads
        value_width = attention.v_head_dim.value_or(
            declared.v_head_dim if declared else (outputs[0].shape[-1] if outputs and outputs[0].shape else typed_v_width)
        )
        query_shape = view.query.value.shape.value_or((rows, heads, width)) if view.query.present else (rows, heads, width)
        if not all((kv_heads, width, value_width, cache_rows)):
            return inputs, outputs
        query = next((port for port in inputs if prod(port.shape) == prod(query_shape)), None)
        packed = next(
            (port for port in inputs if port is not query and len(port.shape) == 2
             and port.shape[-1] == kv_heads * (width + value_width)),
            None,
        )
        kv_rows = packed.shape[0] if packed else cache_rows
        query_dtype = _text(op.quant.query_dtype, declared.query_dtype if declared else query.dtype if query else op.dtype)
        kv_dtype = _text(op.quant.kv_cache_dtype, declared.kv_dtype if declared else packed.dtype if packed else "")
        if not query_dtype or not kv_dtype:
            return inputs, outputs
        inputs = (
            _declared_abi_port("q", query_dtype, query_shape),
            _tensor_port(view.key.value, "k", kv_dtype) if view.key.present else _declared_abi_port("k", kv_dtype, (kv_rows, kv_heads, width)),
            _tensor_port(view.value.value, "v", kv_dtype) if view.value.present else _declared_abi_port("v", kv_dtype, (kv_rows, kv_heads, value_width)),
        )
    else:
        return inputs, outputs
    return inputs, (replace(outputs[0], role="out", layout="ND"), *outputs[1:])


def _rotary_abi_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts, semantic_kind: str) -> tuple[_AbiPorts, _AbiPorts]:
    output = outputs[0]
    params = _rotary_params(op, semantic_kind, 1, output.shape[-1] if output.shape else 0)
    if params.partial_inplace:
        x = replace(inputs[0], role="x", layout="ND", quant_mode="dense")
        coefficient_shape = (x.shape[0], *((1,) * (len(x.shape) - 2)), params.rotary_dim)
        coefficients = tuple(_declared_abi_port(role, params.coefficient_dtype, coefficient_shape) for role in ("cos", "sin"))
        return (x, *coefficients), (replace(x, quant_mode="none"), *outputs[1:])
    shape = op.execution.attention.prefill_rotary_shape.value_or(()) or output.shape
    width = op.execution.attention.rotary_dim.value_or(params.rotary_dim if op.execution.attention.rope_parameters.present else 0)
    if len(shape) == 1:
        rows = next((port.shape[0] for port in inputs if len(port.shape) >= 2), 0)
        width = width or (shape[0] // rows if rows and shape[0] % rows == 0 else 0)
        if not width or shape[0] % width:
            return inputs, outputs
        shape = (shape[0] // width, width)
    elif _MIN_ROW_TENSOR_RANK <= len(shape) <= _MAX_ROTARY_TENSOR_RANK:
        shape = (*shape[:-1], width or shape[-1])
    else:
        return inputs, outputs
    width = shape[-1]
    coefficient_shape = (shape[0], *((1,) * (len(shape) - 2)), width)
    x = _declared_abi_port("x", output.dtype, shape)
    coefficients = tuple(_declared_abi_port(role, output.dtype, coefficient_shape) for role in ("r1", "r2"))
    return (x, *coefficients), (replace(x, role="y", quant_mode="none"),)


def _norm_abi_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    added = op.family == "add_rmsnorm"
    roles = ("x1", "x2") if added else ("self",)
    weight_roles = {"gamma", "weight"}
    activations = tuple(port for port in inputs if port.role not in weight_roles)
    output = outputs[0]
    shape = output.shape
    if not shape or op.execution.pointwise.norm_weight_offset.value_or(0.0) or (
        op.execution.pointwise.hc_mult.value_or(0) and op.execution.pointwise.hidden_size.value_or(0)
    ):
        return inputs, outputs
    if not added and len(activations) > 1 and op.quant.norm_weight_dtype.present and op.execution.pointwise.reduction_width.present:
        activations = activations[:1]
    if len(activations) != len(roles):
        return inputs, outputs
    sliced = op.execution.pointwise.reduction_width.present or bool(op.ports.affine_realizations)
    for port in activations:
        if not port.shape or port.dtype != output.dtype:
            return inputs, outputs
        if prod(port.shape) == prod(shape):
            continue
        same_rows = len(port.shape) >= 2 and port.shape[0] == shape[0]
        if not added and same_rows and (
            (sliced and prod(port.shape[1:]) >= prod(shape[1:]))
            or (len(port.shape) == _MAX_ROW_TENSOR_RANK and len(shape) == 2 and port.shape[-1] == shape[-1])
        ):
            continue
        return inputs, outputs
    operands = tuple(_declared_abi_port(role, port.dtype, shape) for role, port in zip(roles, activations, strict=True))
    gamma = next((port for port in inputs if port.role in weight_roles), None)
    if gamma is None:
        dtype = _text(op.quant.norm_parameter_dtype) or _text(op.quant.norm_weight_dtype) or output.dtype
        gamma = _declared_abi_port("gamma", dtype, (shape[-1],))
    else:
        gamma = replace(gamma, role="gamma", quant_mode="dense")
    rstd = _declared_abi_port("rstd", "fp32", (*shape[:-1], 1))
    results: _AbiPorts = (replace(output, role="y", layout="ND"), rstd)
    if added:
        residual = next((port for port in outputs if port.role == "residual"), output)
        results += (replace(residual, role="x_out", shape=shape, layout="ND"),)
    return (*operands, gamma), results


def _cache_abi_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    quantizes_source = op.execution.memory.cache_source_residency.present
    if (
        op.execution.attention.cache_kind.text_or("") in {"index_store", "index_scale_store"}
        and len(inputs) == _MAX_ROW_TENSOR_RANK and (inputs[1].role, inputs[2].role) == ("key_cache", "slot_mapping")
    ):
        payload, cache, slots = inputs
        width = cache.shape[-1]
        cache = replace(cache, layout="ND", shape=(prod(cache.shape[:-1]), width))
        slots = replace(slots, layout="ND", shape=(prod(slots.shape), 1))
        return (cache, slots, replace(payload, role="updates", layout="ND")), (cache,)
    if op.execution.attention.packed_cache.present and op.execution.attention.kv_plane_count == Slot.of(1):
        payload, cache, slots = inputs
        cache = replace(cache, shape=(prod(cache.shape[:-1]), cache.shape[-1]))
        return (cache, replace(slots, shape=(*slots.shape, 1)), payload), (cache,)
    if tuple(port.role for port in inputs) == ("key", "value", "key_cache", "value_cache", "slot_mapping"):
        key, value, key_cache, value_cache, slots = inputs
        if quantizes_source:
            key, value = replace(key, dtype=key_cache.dtype), replace(value, dtype=value_cache.dtype)
        return (key, value, key_cache, value_cache, slots), (key_cache, value_cache)
    if len(inputs) >= _MAX_ROW_TENSOR_RANK and inputs[-1].role == "slot_mapping" and inputs[-2].role in {"key_cache", "value_cache"}:
        inputs = inputs[:-2]
    native_kind = _text(op.execution.lowering.native_kind)
    if (
        len(inputs) == 1
        and (
            native_kind in {_FOLD_INDEXER_CACHE_SYMBOL, _SCATTER_CACHE_NATIVE_KIND, "ScatterPaCache"}
            or op.family == "scatter_pa_kv_cache"
        )
    ):
        return (replace(inputs[0], role="key", quant_mode="dense"),), (replace(outputs[0], role="key_cache"), *outputs[1:])
    if (
        op.family in {"cache_store", "kv_store", "kv_cache_write"}
        and len(inputs) == len(outputs) == 1
        and inputs[0].role == "key"
        and outputs[0].dtype in {"int8", "fp8_e4m3fn"}
        and inputs[0].dtype in {"bf16", "fp16"}
    ):
        return (replace(inputs[0], role="key", dtype=outputs[0].dtype),), outputs
    planes = op.ports.kv_ports
    if len(inputs) != 2 or (op.family not in {"cache_store", "kv_store", "kv_cache_write"} and not (op.family == "kv_compress" and planes)):
        return inputs, outputs
    operands = tuple(replace(port, role=role, quant_mode="dense") for port, role in zip(inputs, ("key", "value"), strict=True))
    if len(planes) == 2:
        key, combined = operands
        value_width = planes[1].heads * planes[1].width
        if len(combined.shape) == 2 and combined.shape == (key.shape[0], key.shape[-1] + value_width):
            operands = (key, replace(combined, shape=(combined.shape[0], value_width)))
        if len(outputs) == 1:
            outputs = tuple(
                replace(
                    outputs[0], role=f"{plane.port.value}_cache", dtype=_abi_dtype(plane.dtype.value),
                    shape=(*outputs[0].shape[:-2], plane.heads, plane.width),
                )
                for plane in planes
            )
    if (
        quantizes_source and len(operands) == len(outputs)
        and all(
            source.dtype in {"bf16", "fp16"} and target.dtype in {"int8", "fp8_e4m3fn"}
            for source, target in zip(operands, outputs, strict=True)
        )
    ):
        operands = tuple(replace(source, dtype=target.dtype) for source, target in zip(operands, outputs, strict=True))
    return operands, outputs


def hc_native_abi_ports(
    op_id: str, execution: OpExecutionContract, inputs: _AbiPorts, outputs: _AbiPorts,
) -> tuple[str, str, _AbiPorts, _AbiPorts, tuple[tuple[str, float], ...]]:
    """Build hyper-connection ABI operand/output ports strictly from typed execution contracts."""
    inputs = tuple(replace(port, layout="ND", quant_mode="dense") for port in inputs)
    params: tuple[tuple[str, float], ...] = ()
    hc_role = execution.pointwise.hc_role.text_or("")
    if hc_role == "pre_fused":
        spec = execution.kernels.value.hyper_connection.value
        mhc = spec.mhc.value
        inputs = (replace(inputs[0], shape=(spec.tokens, mhc.hc_mult, spec.hidden_size)), *inputs[1:])
        outputs = tuple(replace(port, role=role) for port, role in zip(outputs, ("y", "post", "comb_frag"), strict=True))
        return _HC_PRE_SYMBOL, "mhc_pre", inputs, outputs, params
    if hc_role in {"post_fused", "post_mix"}:
        if len(inputs) == _HC_POST_INPUT_COUNT:
            x, residual, post, comb = inputs
            rows, branches = post.shape
            hidden = execution.pointwise.hidden_size.value
            inputs = (replace(x, shape=(rows, hidden)), replace(residual, shape=(rows, branches, hidden)), post, comb)
        symbol, result = (_HC_POST_SYMBOL, "y") if hc_role == "post_fused" else (_HC_NPU_POST_SYMBOL, "out")
        return symbol, "mhc_post", inputs, (replace(outputs[0], role=result, shape=inputs[1].shape),), params
    if hc_role == "text_gated_residual":
        spec = execution.kernels.value.hyper_connection.value
        text = spec.text_gated.value
        x, down, up, *optional = inputs
        rows = outputs[0].shape[0]
        expected = tuple(role for role, present in (("w_gate", text.has_gate), ("gamma", text.has_gamma)) if present)
        if tuple(port.role for port in optional) != expected or len(outputs) != 1 + text.has_gate:
            raise ModelingError(f"text_gated_residual_optional_ports:{op_id}")
        if text.has_gate and (
            optional[0].shape != (text.hc_mult, text.d_dim) or optional[0].dtype != x.dtype
            or outputs[1].shape != (rows, text.hc_mult) or outputs[1].dtype != x.dtype
        ):
            raise ModelingError(f"text_gated_residual_injection_signature:{op_id}")
        if text.has_gamma and (optional[-1].shape != (text.d_dim,) or optional[-1].dtype != "fp32"):
            raise ModelingError(f"text_gated_residual_gamma_signature:{op_id}")
        inputs = (replace(x, shape=(1, rows, text.d_dim)), down, up)
        mixed = replace(outputs[0], role="mixed", shape=(1, rows, spec.hidden_size))
        params = (("channels", float(text.hc_mult)), ("eps", execution.pointwise.norm_eps.value))
        return cann_symbols.TextGatedResidual, _HC_TEXT_GATED_MOTIF, inputs, (mixed,), params
    if hc_role == "combine_norm":
        normalized, combined = outputs
        return HC_COMBINE_NORM, _HC_COMBINE_NORM_MOTIF, inputs, (combined, replace(normalized, role="normalized")), params
    if hc_role == "final_collapse_mix" and len(inputs) == _HC_FINAL_INPUT_COUNT:
        residual, block, injection = inputs
        rows, branches = outputs[0].shape[0], execution.pointwise.hc_mult.value
        if injection.role != "injection" or injection.shape != (rows, branches):
            raise ModelingError(f"hc_final_injection_signature:{op_id}")
        if injection.dtype == residual.dtype:
            inputs = (residual, block)
    symbol, motif = (HC_COMBINE_FINAL, "hc_post_mix") if hc_role == "final_collapse_mix" else (HC_COMBINE, "hc_combine")
    return symbol, motif, inputs, outputs, params


def gdn_verify_abi_ports(call: RecurrentKernelSpec) -> _AbiPorts:
    """Build GDN speculative-verify ABI input ports directly from RecurrentKernelSpec."""
    gdn, tokens = call.gdn.value, sum(call.lengths)
    batch = len(call.lengths)
    return (
        OperandPortSig.create("q", call.dtype, "ND", False, (tokens, gdn.hq, gdn.dk), "dense", (), "none", ()),
        OperandPortSig.create("k", call.dtype, "ND", False, (tokens, gdn.hk, gdn.dk), "dense", (), "none", ()),
        OperandPortSig.create("v", call.dtype, "ND", False, (tokens, gdn.hv, gdn.dv), "dense", (), "none", ()),
        OperandPortSig.create("state", call.state_dtype, "ND", False, (batch, gdn.hv, gdn.dv, gdn.dk),
                              "dense", (), "none", ()),
        OperandPortSig.create("query_start_loc", "int32", "ND", False, (batch + 1,), "none", (), "none", ()),
    )
