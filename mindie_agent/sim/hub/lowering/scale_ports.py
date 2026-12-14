# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scale-plane port binding and occurrence-level quantization resolution for hub lowering.

[Role] Attach ScalePlane contracts to matrix, fused-MoE, and MLA-prolog tensor ports and resolve LayerQuantBinding.
[Invariants] Pure read-only bindings derived strictly from LeafKernelSpec and typed quant declarations.
[Timeouts & Locks] Synchronous in-memory projections with no locks.
[Side-Effect Policy] Returns immutable TensorPortContract tuples and LayerQuantBinding values.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import ceil, prod
from typing import Final, Literal

from mindie_agent.sim.catalog.draft import draft_quant
from mindie_agent.sim.catalog.quant import apply_layer_quant_override
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.hub_contracts import LayerQuantBinding
from mindie_agent.sim.ir.leaf_linkage import ScalePlane, ScalePlaneKind, TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    LeafKernelSpec,
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.abi import AbiQueryKey
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.model_types import DraftSpec
from mindie_agent.sim.schema.operators import OpSpec

from .types import (
    _MX_SCALE_DEFAULT_GROUP,
    _MX_SCALE_PACK,
    _is_vision_op,
    _Values,
)

_FUSED_MOE_MX_SCALE_GROUP: Final[int] = 32
_FUSED_MOE_MSD_SCALE_GROUP: Final[int] = 128
_MLA_PROLOG_FP8_BLOCK: Final[int] = 128
_MLA_PROLOG_FP8_WEIGHT_MODE: Final[int] = 4
_MLA_PROLOG_MX_SCALE_GROUP: Final[int] = 32
_MLA_PROLOG_MX_SCALE_PACK: Final[int] = 2
_MLA_PROLOG_MXFP8_WEIGHT_MODE: Final[int] = 3
_INT8_SCALE_OFFSET_SLOTS: Final[int] = 2


def _bind_matrix_scale_ports(
    op: OpSpec, spec: LeafKernelSpec, ports: tuple[TensorPortContract, ...], inputs: _Values,
) -> tuple[TensorPortContract, ...]:
    if not isinstance(spec, MatrixKernelSpec):
        return ports
    dtype = spec.weight_scale_format
    if not spec.m or not spec.n or not spec.k:
        return ports
    if any(port.port_name in {"weight_scale", "weight_scales", "scale_b", "x2_scale", "antiquant_scale"} for port in ports):
        return ports
    block = op.precision_abi.value.weight_block if op.precision_abi.present else ()
    if spec.grouped.present and any(
        port.port_name.startswith("weight_slice")
        or (port.port_name == "weight" and len(port.logical_shape) == len(value["storage_shape"]) == 3
            and port.logical_shape[0] < value["storage_shape"][0])
        for port, value in zip(ports, inputs, strict=True)
    ):
        return _bind_sliced_weight_scales(ports, inputs, spec, dtype, block)
    if len(block) == 2 and block[0] > 1 and dtype in {"bf16", "fp16", "fp32", "e8m0", "fp8_e8m0", "ue8m0"}:
        return _bind_block_weight_scales(ports, spec, dtype, (block[0], block[1]))
    if dtype not in {"bf16", "fp16", "fp32"}:
        return ports
    epilogue = spec.mx_quant
    group = epilogue.value.weight_scale_group_size if epilogue.present else 0
    if spec.dtype_b == "int4" and op.precision_abi.present and op.precision_abi.value.weight_block:
        group = op.precision_abi.value.weight_block[-1]
    banks = op.execution.lowering.matrix_groups.value_or(1)
    result = []
    for port in ports:
        if port.port_name == "weight" and not port.scale_dtype:
            experts = port.logical_shape[:-2] or ((banks,) if banks > 1 else ())
            slots = _INT8_SCALE_OFFSET_SLOTS if op.quant.int8_weight_metadata.text_or("") == "scale_offset" else 1
            shape = (*experts, spec.n, ceil(spec.k / group) if group else slots)
            scales = ScalePlane(
                "per_channel_fp32", parse_dtype_code(dtype), "scale_offset" if slots > 1 and not group else "",
                shape, ceil(prod(shape) * dtype_bytes(dtype)), group,
            )
            port = replace(port, scales=scales)
        result.append(port)
    return tuple(result)


def _bind_sliced_weight_scales(
    ports: tuple[TensorPortContract, ...], inputs: _Values, spec: MatrixKernelSpec, dtype: str,
    block: tuple[int, ...],
) -> tuple[TensorPortContract, ...]:
    packed = dtype in {"e8m0", "fp8_e8m0", "ue8m0"}
    if not packed and dtype not in {"bf16", "fp16", "fp32"}:
        return ports
    block_rows, group = block if len(block) == 2 and (block != (1, 1) or spec.dtype_b == "int4") else (
        1, _MX_SCALE_DEFAULT_GROUP if packed else spec.k,
    )
    groups = ceil(spec.k / group)
    if packed:
        groups = ceil(groups / _MX_SCALE_PACK) * _MX_SCALE_PACK
    kind: ScalePlaneKind = "e8m0_block1x32" if packed else "per_channel_fp32"
    result = []
    for port, value in zip(ports, inputs, strict=True):
        if (port.port_name == "weight" or port.port_name.startswith("weight_slice")) and not port.scale_dtype:
            count, columns, reduction = port.logical_shape
            layout = value["layout"]
            _, full_columns, _ = value["storage_shape"]
            bank_size = full_columns * reduction
            start = layout["offset"] // bank_size
            stride = layout["strides"][0] // bank_size
            shape = count, ceil(columns / block_rows), groups
            port = replace(port, scales=ScalePlane(
                kind, parse_dtype_code(dtype), "block2d", shape, ceil(prod(shape) * dtype_bytes(dtype)), group,
                expert_banks=tuple(range(start, start + count * stride, stride)),
            ))
        result.append(port)
    return tuple(result)


def _bind_block_weight_scales(
    ports: tuple[TensorPortContract, ...], spec: MatrixKernelSpec, dtype: str, block: tuple[int, int],
) -> tuple[TensorPortContract, ...]:
    block_rows, block_cols = block
    kind: ScalePlaneKind = "e8m0_block1x32" if dtype in {"e8m0", "fp8_e8m0", "ue8m0"} else "per_channel_fp32"
    groups = ceil(spec.k / block_cols)
    if kind == "e8m0_block1x32":
        groups = ceil(groups / _MX_SCALE_PACK) * _MX_SCALE_PACK
    dtype_code = parse_dtype_code(dtype)
    return tuple(
        replace(port, scales=ScalePlane(
            kind, dtype_code, "block2d",
            (blocks := (*port.logical_shape[:-2], ceil(spec.n / block_rows), groups)),
            ceil(prod(blocks) * dtype_bytes(dtype)), block_cols,
        )) if port.port_name == "weight" and not port.scale_dtype else port
        for port in ports
    )


def _gmm2_width_for_fused_moe(op: OpSpec, intermediate: int) -> int:
    level = op.execution.moe.megamoe_geometry.value.base.effective_enable_fused_mc2.value
    ungated = op.execution.pointwise.activation.text_or("") in {"gelu", "gelu_tanh"}
    return 2 * intermediate if ungated and level != 1 else intermediate


def _fused_expert_scale_ports(
    op: OpSpec, spec: LeafKernelSpec, quant: LayerQuantBinding, layer: LayerPlan | None,
) -> tuple[TensorPortContract, ...]:
    if (
        not op.contraction_members or not isinstance(spec, MoeDispatchKernelSpec)
        or spec.stage != "fused_dispatch_ffn_combine" or layer is None
    ):
        return ()
    geometry = op.execution.moe.megamoe_geometry.value
    tokens, width, intermediate = round(spec.tokens), spec.hidden_size, spec.intermediate_size
    routing = spec.routing.value
    rows, active_banks = routing.local_received_tokens, routing.active_experts_per_rank
    mx = spec.fused_mc2_mode != 1 and spec.dispatch_dtype != "int8"
    if not mx and spec.dispatch_dtype in {"bf16", "fp16"}:
        return ()
    result = []

    def plane(name: str, payload_dtype: str, records: int, columns: int, group: int, *, weight: bool) -> None:
        if not records or not columns:
            return
        payload_shape = (records, columns)
        shape: tuple[int, ...]
        if mx:
            groups = ceil(columns / _FUSED_MOE_MX_SCALE_GROUP)
            shape = records, ceil(groups / 2), 2
            scale = ScalePlane("e8m0_block1x32", DTypeCode.FP8_E8M0, "", shape, prod(shape), _FUSED_MOE_MX_SCALE_GROUP)
        else:
            shape = (records, ceil(columns / group)) if group else (records,)
            kind: ScalePlaneKind = "per_channel_fp32" if weight else "per_token_fp32"
            scale = ScalePlane(kind, DTypeCode.FP32, "", shape, ceil(prod(shape) * dtype_bytes("fp32")), group)
        payload_bytes = ceil(prod(payload_shape) * dtype_bytes(payload_dtype))
        result.append(TensorPortContract(
            name, "ND", parse_dtype_code(payload_dtype), payload_shape, payload_shape, payload_bytes, payload_bytes,
            scales=scale, onchip_ub_resident=True,
        ))

    dtype = canonical_format(quant.ffn_routed_weight)
    input_dtype = "fp8_e4m3" if mx else spec.dispatch_dtype
    up_cols = intermediate if op.execution.pointwise.activation.text_or("") in {"gelu", "gelu_tanh"} and not mx else 2 * intermediate
    down_cols = _gmm2_width_for_fused_moe(op, intermediate)
    up_group = _FUSED_MOE_MSD_SCALE_GROUP if geometry.gmm1_msd_w4a8 else 0
    down_group = _FUSED_MOE_MSD_SCALE_GROUP if geometry.gmm2_msd_w4a8 else 0
    plane("weight1", dtype, active_banks * up_cols, width, up_group, weight=True)
    plane("weight2", dtype, active_banks * width, down_cols, down_group, weight=True)
    plane("dispatch_source", input_dtype, tokens * spec.top_k, width, 0, weight=False)
    plane("dispatch_received", input_dtype, rows, width, 0, weight=False)
    plane("down_activation", input_dtype, rows, down_cols, 0, weight=False)
    if shared := geometry.shared_intermediate:
        shared_dtype = canonical_format(quant.ffn_shared_weight)
        plane("shared_weight1", shared_dtype, 2 * shared, width, 0, weight=True)
        plane("shared_weight2", shared_dtype, width, shared, 0, weight=True)
        plane("shared_activation", input_dtype, tokens, width, 0, weight=False)
        plane("shared_down_activation", input_dtype, tokens, shared, 0, weight=False)
    return tuple(result)


def _prolog_scale_ports(
    op: OpSpec, spec: LeafKernelSpec, query: AbiQueryKey | None,
) -> tuple[TensorPortContract, ...]:
    if not isinstance(spec, AttentionKernelSpec) or not spec.prolog.present or query is None:
        return ()
    prolog = spec.prolog.value
    scale_offset = op.quant.int8_weight_metadata.text_or("") == "scale_offset"
    int8_slots = _INT8_SCALE_OFFSET_SLOTS if scale_offset else 1
    result = []
    for operand in query.operands:
        if operand.role in {"wdqkv", "wuq"} and len(operand.shape) == 2 and operand.dtype == "int8":
            reduced, columns = operand.shape
            splits = (
                (("weight_dq", prolog.q_lora_rank), ("weight_dkv_kr", columns - prolog.q_lora_rank))
                if operand.role == "wdqkv" and prolog.q_lora_rank < columns else (("weight_uq_qr", columns),)
            )
            for name, width in splits:
                payload = ceil(reduced * width * dtype_bytes("int8"))
                scale_bytes = ceil(int8_slots * width * dtype_bytes("fp32"))
                result.append(TensorPortContract(
                    name, "NZ", DTypeCode.INT8, (width, reduced), (width, reduced), payload, payload,
                    scales=ScalePlane(
                        "per_channel_fp32", DTypeCode.FP32, "scale_offset" if scale_offset else "",
                        (int8_slots, width), scale_bytes, 0,
                    ),
                ))
            continue
        if operand.role not in {"weight_dq", "weight_dkv_kr", "weight_uq_qr"} or len(operand.shape) != 2:
            continue
        reduced, columns = operand.shape
        dtype = "fp8_e4m3" if operand.dtype == "fp8_e4m3fn" else canonical_format(operand.dtype)
        payload = ceil(reduced * columns * dtype_bytes(dtype))
        pack = ""
        group = 0
        shape = operand.scale_shape
        scale_dtype_code: DTypeCode | Literal[""] = (
            "" if operand.scale_dtype in {"", "none"} else parse_dtype_code(operand.scale_dtype)
        )
        if prolog.weight_quant_mode == _MLA_PROLOG_FP8_WEIGHT_MODE:
            group = _MLA_PROLOG_FP8_BLOCK
            pack = "block2d"
            shape = ceil(columns / group), ceil(reduced / group)
            scale_dtype_code = DTypeCode.FP32
        elif operand.group_shape:
            group = operand.group_shape[-1]
        elif scale_offset and dtype == "int8" and scale_dtype_code is DTypeCode.FP32 and shape == (1, columns):
            pack = "scale_offset"
            shape = (int8_slots, columns)
        scale_bytes = ceil(prod(shape) * dtype_bytes(scale_dtype_code)) if shape and scale_dtype_code else 0
        kind: ScalePlaneKind = "none"
        if scale_bytes:
            kind = "e8m0_block1x32" if scale_dtype_code is DTypeCode.FP8_E8M0 else "per_channel_fp32"
        result.append(TensorPortContract(
            operand.role, "NZ", parse_dtype_code(dtype), (columns, reduced), (columns, reduced), payload, payload,
            scales=ScalePlane(kind, scale_dtype_code, pack, shape, scale_bytes, group),
        ))
    if not prolog.emit_query_norm_out and (
        spec.query_dtype == "int8"
        or prolog.weight_quant_mode in {_MLA_PROLOG_FP8_WEIGHT_MODE, _MLA_PROLOG_MXFP8_WEIGHT_MODE}
    ):
        rows, width = spec.query_tokens, prolog.q_lora_rank
        payload = ceil(rows * width * dtype_bytes(spec.query_dtype))
        if prolog.weight_quant_mode == _MLA_PROLOG_MXFP8_WEIGHT_MODE:
            groups = ceil(width / _MLA_PROLOG_MX_SCALE_GROUP)
            scale_shape: tuple[int, ...] = (
                rows, ceil(groups / _MLA_PROLOG_MX_SCALE_PACK), _MLA_PROLOG_MX_SCALE_PACK,
            )
            scale = ScalePlane(
                "e8m0_block1x32", DTypeCode.FP8_E8M0, "", scale_shape,
                prod(scale_shape), _MLA_PROLOG_MX_SCALE_GROUP,
            )
        else:
            group = width if spec.query_dtype == "int8" else _MLA_PROLOG_FP8_BLOCK
            scale_shape = (rows, ceil(width / group))
            scale = ScalePlane(
                "per_token_fp32", DTypeCode.FP32, "", scale_shape,
                ceil(prod(scale_shape) * dtype_bytes("fp32")), group,
            )
        result.append(TensorPortContract(
            "query_norm_out", "ND", parse_dtype_code(spec.query_dtype), (rows, width), (rows, width), payload, payload,
            scales=scale, onchip_ub_resident=True,
        ))
    return tuple(result)


def _occurrence_quant(
    op: OpSpec,
    layer_bindings: Mapping[int, LayerQuantBinding],
    case: Case,
    *,
    draft: DraftSpec | None = None,
    layer: LayerPlan | None = None,
) -> LayerQuantBinding:
    if op.layer != -1 and not op.phase.startswith("draft") and not _is_vision_op(op):
        if op.layer not in layer_bindings:
            raise ModelingError(f"layer_quant_binding_required:{op.op_id}:{op.layer}")
        return layer_bindings[op.layer]
    precision = op.precision_abi.value if op.precision_abi.present else None
    if (
        precision is None
        and op.phase.startswith("draft")
        and draft is not None
        and case.model.quant.present
    ):
        dq = draft_quant(case.model, draft)
        if layer is not None:
            dq = apply_layer_quant_override(dq, layer)
        qkv_cat, out_cat = ("mla", "mla.o") if (layer is not None and layer.attention == "mla") else ("attn.qkv", "attn.o")
        qkv_act = parse_dtype_code(dq.for_category(qkv_cat).activation_format)
        routed_act = parse_dtype_code(dq.for_category("routed_expert").activation_format)
        qkv_weight = dq.format_for(qkv_cat)
        out_weight = dq.format_for(out_cat)
        routed_weight = dq.format_for("routed_expert")
        shared_weight = dq.format_for("shared_expert")
        routed_slot = Slot.of(routed_act) if layer is not None and layer.num_experts and routed_act != qkv_act else EMPTY_SLOT
        return LayerQuantBinding(
            op.layer, qkv_weight, out_weight, routed_weight, shared_weight,
            qkv_act, "stack_default", EMPTY_SLOT, routed_activation_dtype=routed_slot,
        )
    activation = parse_dtype_code(precision.input_dtype if precision else op.dtype or case.model.activation_dtype)
    weight = (precision.weight_dtype if precision else "") or activation.value
    return LayerQuantBinding(op.layer, weight, weight, weight, weight, activation, "stack_default")
