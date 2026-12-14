# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed tensor geometry, cache byte accounting, rotary, and scale-plane derivation.

[Role] Derive shapes, cache write bytes, matrix transposes, rotary params, and scale kinds from typed IR contracts.
[Invariants] Prefer declared OpPortContract/OpExecutionContract/OpAlgebraicSemantics geometry over flat fallbacks.
[Timeouts & Locks] Pure arithmetic with no I/O or locks.
[Side-Effect Policy] Read-only projections over immutable IR records.
"""
from __future__ import annotations

from math import ceil, prod
from types import MappingProxyType
from typing import Literal

from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code, parse_optional_dtype_code
from mindie_agent.sim.ir.leaf_linkage import ScalePlaneKind
from mindie_agent.sim.ir.leaf_specs import RotaryParams
from mindie_agent.sim.ir.op_semantics import (
    AttentionSemantics,
    LinearSemantics,
    RotaryPositionalSemantics,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.values.typed import LoweringValue
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec

from .types import (
    _ATTN_3D_RANK,
    _ATTN_4D_RANK,
    _ATTN_5D_RANK,
    _MATRIX_SHAPE_RANK,
    _MX_SCALE_PACK,
    _NON_VECTOR_ROW_WIDTH_FAMILIES,
    _abi_dtype,
    _attention_geometry,
    _collective,
    _is_matrix,
    _is_route_pack_op,
    _is_route_unpack_op,
    _kernels,
    _matrix_execution,
    _operands,
    _RankOpsById,
    _text,
    _Values,
)


def _declared_cache_row_bytes(op: OpSpec) -> float:
    memory = op.execution.memory
    if memory.cache_row_bytes.present:
        return memory.cache_row_bytes.value
    if memory.kv_row_bytes.present:
        return memory.kv_row_bytes.value
    if memory.physical_row_bytes.present:
        return memory.physical_row_bytes.value
    return 0.0


def _declared_cache_write_bytes(
    op: OpSpec, *, by_id: _RankOpsById = MappingProxyType({}), output_dtype: str = "",
) -> float | None:
    memory = op.execution.memory
    if memory.memfabric_call.present and memory.memfabric_call.value.payload_bytes.present:
        return memory.memfabric_call.value.payload_bytes.value
    if _text(op.execution.lowering.native_kind) == "_store_qsa_rows_kernel" and op.local_shape:
        elem_dtype = output_dtype or op.dtype
        if (
            op.execution.attention.valid_store_rows.present
            and any(
                dep in by_id
                and by_id[dep].execution.lowering.native_kind == op.execution.lowering.native_kind
                for dep in op.deps
            )
        ):
            return float(
                op.execution.attention.valid_store_rows.value
                * prod(op.local_shape[1:])
                * dtype_bytes(elem_dtype)
            )
        return float(prod(op.local_shape) * dtype_bytes(elem_dtype))
    write_accesses = tuple(access.bytes for access in memory.memory_accesses if access.direction == "write")
    if write_accesses:
        return float(sum(write_accesses))
    if op.ports.kv_ports and op.local_shape:
        rows = op.local_shape[0]
        return float(sum(
            ceil(rows * plane.heads * plane.width * dtype_bytes(plane.dtype.value))
            for plane in op.ports.kv_ports
        ))
    if op.ports.tensor_outputs:
        return float(sum(
            port.storage_bytes.value if port.storage_bytes.present
            else ceil(prod(port.shape.value) * dtype_bytes(port.dtype.value))
            for port in op.ports.tensor_outputs
            if port.storage_bytes.present or (port.shape.present and port.dtype.present)
        ))
    row_bytes = _declared_cache_row_bytes(op)
    if row_bytes and op.local_shape:
        return float(op.local_shape[0]) * row_bytes
    return None


def _cache_write_bytes(
    op: OpSpec, *, by_id: _RankOpsById = MappingProxyType({}), output_dtype: str = "",
) -> float:
    declared = _declared_cache_write_bytes(op, by_id=by_id, output_dtype=output_dtype)
    return 0.0 if declared is None else declared


def _offload_payload_bytes(op: OpSpec) -> int:
    declaration = op.execution.memory.memfabric_call
    if declaration.present and declaration.value.payload_bytes.present:
        return round(declaration.value.payload_bytes.value)
    if write_bytes := _cache_write_bytes(op):
        return round(write_bytes)
    if op.local_shape and op.dtype:
        return ceil(prod(op.local_shape) * dtype_bytes(op.dtype))
    return 0


def _collective_reduction(
    op: OpSpec, collective: str,
) -> Literal["none", "sum", "max", "min", "prod", "avg"]:
    if collective not in {"allreduce", "reduce_scatter"}:
        return "none"
    protocol = _collective(op).protocol
    reduction = protocol.value.reduction_op_kind if protocol.present else "auto"
    if reduction == "none":
        raise ModelingError("collective_requires_reduction_op")
    return op.sharding.reduce_op.value_or("sum") if reduction == "auto" else reduction


def _typed_input_port_shape(op: OpSpec, names: frozenset[str] = frozenset()) -> tuple[int, ...]:
    for port in op.ports.tensor_inputs:
        if port.shape.present and (not names or port.port.value in names):
            return port.shape.value
    if not names and op.ports.source_layout.present and op.ports.source_layout.value.shape.present:
        return op.ports.source_layout.value.shape.value
    return ()


def _typed_output_port_shape(op: OpSpec) -> tuple[int, ...]:
    if op.ports.tensor_outputs and op.ports.tensor_outputs[0].shape.present:
        return op.ports.tensor_outputs[0].shape.value
    if op.ports.output_layout.present and op.ports.output_layout.value.shape.present:
        return op.ports.output_layout.value.shape.value
    return ()


def _typed_output_storage_shape(op: OpSpec) -> tuple[int, ...]:
    if (
        op.ports.tensor_outputs and op.ports.tensor_outputs[0].layout.present
        and op.ports.tensor_outputs[0].layout.value.storage_shape.present
    ):
        return op.ports.tensor_outputs[0].layout.value.storage_shape.value
    if op.ports.output_layout.present and op.ports.output_layout.value.storage_shape.present:
        return op.ports.output_layout.value.storage_shape.value
    if op.ports.target_layout.present and op.ports.target_layout.value.storage_shape.present:
        return op.ports.target_layout.value.storage_shape.value
    return ()


def _typed_matrix_mnk(op: OpSpec, family: str = "") -> tuple[int, int, int]:
    if len(op.local_shape) == _MATRIX_SHAPE_RANK:
        return op.local_shape[0], op.local_shape[1], op.local_shape[2]
    if family == "dequant_swiglu_quant" or op.family == "dequant_swiglu_quant":
        if op.local_shape:
            m_dim, n_dim, k_dim = (*op.local_shape, 0, 0, 0)[:_MATRIX_SHAPE_RANK]
            return m_dim, n_dim, k_dim
        out_shape = _typed_output_port_shape(op)
        if len(out_shape) >= 2:
            return prod(out_shape[:-1]), out_shape[-1], 0
        return 0, 0, 0
    if not op.local_shape or bool(op.ports.tensor_outputs):
        matrix = _matrix_execution(op)
        if matrix.matrix_shape.present and len(matrix.matrix_shape.value) == _MATRIX_SHAPE_RANK:
            m_dim, n_dim, k_dim = matrix.matrix_shape.value
            return m_dim, n_dim, k_dim
        out_shape = _typed_output_port_shape(op)
        in_shape = _typed_input_port_shape(op, frozenset({"x", "activation", "input"})) or _typed_input_port_shape(op)
        if len(out_shape) >= 2:
            m_dim = prod(out_shape[:-1])
            n_dim = out_shape[-1]
            k_dim = in_shape[-1] if in_shape else (op.local_shape[2] if len(op.local_shape) >= _MATRIX_SHAPE_RANK else 0)
            return m_dim, n_dim, k_dim
    m_dim, n_dim, k_dim = (*op.local_shape, 0, 0, 0)[:_MATRIX_SHAPE_RANK]
    return m_dim, n_dim, k_dim


def _typed_attention_geometry_tuple(op: OpSpec) -> tuple[int, int, int, int, int]:
    attention = op.execution.attention
    if len(op.local_shape) == _ATTN_5D_RANK:
        rows, kv_rows, heads, qk_width, v_width = op.local_shape
        return rows, kv_rows, heads, qk_width, v_width
    if len(op.local_shape) == _ATTN_4D_RANK:
        rows, kv_rows, heads, qk_width = op.local_shape
        v_width = attention.v_head_dim.value_or(attention.value_head_dim.value_or(qk_width))
        return rows, kv_rows, heads, qk_width, v_width
    q_shape = _typed_input_port_shape(op, frozenset({"q", "query"}))
    k_shape = _typed_input_port_shape(op, frozenset({"k", "key"}))
    v_shape = _typed_input_port_shape(op, frozenset({"v", "value"}))
    out_shape = _typed_output_port_shape(op) or op.local_shape
    sem = op.semantics.value if op.semantics.present and isinstance(op.semantics.value, AttentionSemantics) else None
    rows = attention.query_rows.value_or(q_shape[0] if q_shape else (out_shape[0] if out_shape else 0))
    kv_rows = (
        k_shape[0] if k_shape
        else attention.context_rows.value_or(sum(seq.context for seq in attention.sequences))
    )
    heads = attention.heads.value_or(
        sem.q_heads_local if sem is not None
        else q_shape[-2] if len(q_shape) >= _ATTN_3D_RANK
        else out_shape[-2] if len(out_shape) >= _ATTN_3D_RANK else 0,
    )
    qk_width = attention.head_dim.value_or(
        (sem.qk_nope_dim + sem.qk_rope_dim) if sem is not None and (sem.qk_nope_dim or sem.qk_rope_dim)
        else q_shape[-1] if q_shape
        else k_shape[-1] if k_shape else 0,
    )
    v_width = attention.v_head_dim.value_or(attention.value_head_dim.value_or(
        sem.v_head_dim if sem is not None and sem.v_head_dim
        else v_shape[-1] if v_shape
        else out_shape[-1] if out_shape else qk_width,
    ))
    return rows, kv_rows, heads, qk_width, v_width


def _typed_rows_width(op: OpSpec, family: str, outputs: _Values) -> tuple[int, int]:
    if op.local_shape:
        return prod(op.local_shape[:-1]), op.local_shape[-1]
    if (
        outputs and outputs[0]["logical_shape"]
        and not _is_matrix(family, op)
        and family not in _NON_VECTOR_ROW_WIDTH_FAMILIES
        and not _is_route_pack_op(op)
        and not _is_route_unpack_op(op)
    ):
        out_shape = tuple(outputs[0]["logical_shape"])
        return prod(out_shape[:-1]), out_shape[-1]
    return 0, 0


def _matrix_transposes(op: OpSpec) -> tuple[bool, bool]:
    semantics = op.semantics.value if op.semantics.present else None
    if isinstance(semantics, LinearSemantics):
        return semantics.transpose_a, semantics.transpose_b
    return _operands(op).is_a_trans.value_or(False), _matrix_execution(op).b_transposed.value_or(True)


def _optional_scale_dtype(raw: str) -> DTypeCode | Literal[""]:
    return "" if raw == "none" else parse_optional_dtype_code(raw)


def _scale_kind(dtype: str, quant: str, scale: Slot[LoweringValue]) -> ScalePlaneKind:
    if not scale.present:
        return "none"
    if _abi_dtype(scale.value["dtype"]) == "fp8_e8m0":
        return "e8m0_block1x32"
    if "group" in quant:
        return "per_group_fp16"
    if "channel" in quant:
        return "per_channel_fp32"
    if "turboquant" in dtype or "turboquant" in quant:
        return "per_head_fp32"
    return "per_token_fp32"


def _pair_packed_e8m0_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape or shape[-1] % _MX_SCALE_PACK == 0:
        return shape
    return (*shape[:-1], ceil(shape[-1] / _MX_SCALE_PACK) * _MX_SCALE_PACK)


def _sparse_mla_prefill(op: OpSpec) -> bool:
    if _kernels(op).pcp_sparse_prefill.value_or(False):
        return True
    geometry = _attention_geometry(op)
    return (
        op.phase == "prefill" and op.family == "attention" and geometry.present
        and geometry.value.variant == "dsa_sparse_mla" and geometry.value.kv_dtype in {"bf16", "fp16"}
        and op.execution.attention.compress_ratio.value_or(1) == 1 and not geometry.value.window_size
    )


def _rotary_params(
    op: OpSpec, family: str, heads: int, width: int, *, coefficient_dtype: str | DTypeCode = DTypeCode.FP32,
) -> RotaryParams:
    attention = op.execution.attention
    if attention.rope_parameters.present:
        return attention.rope_parameters.value
    rotary_dim = attention.rotary_dim.value_or(width)
    semantics = op.semantics.value if op.semantics.present else None
    positional = semantics if isinstance(semantics, RotaryPositionalSemantics) else None
    partial_inplace = (
        family == "inplace_partial_rotary_mul"
        or _text(op.execution.lowering.native_kind) == "InplacePartialRotaryMul"
    )
    return RotaryParams(
        rotary_dim, rotary_dim, attention.heads.value_or(heads), attention.head_dim.value_or(width),
        parse_dtype_code(coefficient_dtype),
        partial_inplace,
        interleaved=positional is not None and positional.rope_variant == "interleaved_1d",
        coefficient_sections=positional.section_dims if positional and positional.rope_variant == "mrope_3d" else (),
    )
