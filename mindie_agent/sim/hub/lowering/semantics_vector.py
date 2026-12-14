# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA vector semantics synthesis for AttnRes, pointwise device ops, and affine transfers.

[Role] Construct VectorSemantics graphs for vector/norm ops and legalized affine transfers.
[Invariants] Pure functional projection over typed IR contracts and resolved ABI metadata.
[Timeouts & Locks] Synchronous in-memory synthesis with no locks.
[Side-Effect Policy] Returns immutable VectorSemantics records.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.affine_legalize import AffineTransfer
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.conservation import PortName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import AttnResParams, vector_cast
from mindie_agent.sim.ir.op_semantics import (
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.native_norm_builders import rms_terms
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.operators import OpSpec

from .geometry import _typed_input_port_shape, _typed_output_port_shape
from .types import (
    _BITS_PER_BYTE,
    _PURE_COPY_FAMILIES,
    _QSA_MASK_COPY_NATIVE_KIND,
    _kernels,
    _matrix_execution,
    _text,
    _Values,
)

_MASKED_FILL_MAX_OPERANDS: Final[int] = 3

_SEMANTIC_DTYPES: Final[Mapping[str, DTypeCode]] = MappingProxyType({
    **{dtype.value: dtype for dtype in DTypeCode},
    "fp8": DTypeCode.FP8_E4M3, "fp8_e4m3fn": DTypeCode.FP8_E4M3, "fp4": DTypeCode.FP4_E2M1,
    "e8m0": DTypeCode.FP8_E8M0, "ue8m0": DTypeCode.FP8_E8M0,
    "mx_fp4": DTypeCode.MXFP4, "mx_fp8": DTypeCode.MXFP8,
    "packed_int64_fp32": DTypeCode.INT64,
})


def _semantic_dtype(value: str, default: DTypeCode = DTypeCode.BF16) -> DTypeCode:
    if not value.strip() or value in {"none", "auto"}:
        return default
    normalized = canonical_format(value.lower())
    return _SEMANTIC_DTYPES.get(normalized, default)


def _reduction(
    dtype: DTypeCode = DTypeCode.FP32, *,
    order: ReductionOrderKind = ReductionOrderKind.PAIRWISE_TREE,
) -> ReductionTreeSpec:
    return ReductionTreeSpec((-1,), order, 1, dtype, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)


def _attn_res_vector(
    op: OpSpec, geometry: AttnResParams, inputs: tuple[TensorPortContract, ...],
    outputs: tuple[TensorPortContract, ...], norm_eps: float,
) -> VectorSemantics:
    out_dims = (
        outputs[0].logical_shape if outputs and len(outputs[0].logical_shape) >= 2
        else (_typed_output_port_shape(op) or op.local_shape)
    )
    rows, width = out_dims[0], out_dims[1]
    row = (rows, width)
    fp32 = DTypeCode.FP32
    dtype = _semantic_dtype(op.dtype)
    source = {port.port_name: port for port in inputs}
    for operand in op.ports.tensor_inputs:
        name = operand.port.value
        if name not in source and operand.shape.present and operand.dtype.present:
            shape = operand.shape.value
            size = ceil(prod(shape) * dtype_bytes(operand.dtype.value))
            source[name] = TensorPortContract(
                name, "ND", operand.dtype.value, shape, shape, size, size,
                producer_op_id=operand.producer.value.value if operand.producer.present else "",
                producer_port_name=operand.producer_port.value.value if operand.producer_port.present else "output",
            )
    prefix = "prefix_sum"
    terms: list[VectorTermBinding] = []
    if geometry.fuse_add:
        terms.extend((
            vector_cast("prefix32", prefix, row, dtype, fp32),
            vector_cast("addend32", "addend", row, dtype, fp32),
            VectorTermBinding("updated_prefix", "binary", "add", ("prefix32", "addend32"), row, fp32),
            vector_cast("raw_prefix", "updated_prefix", row, fp32, dtype),
        ))
        prefix = "raw_prefix"
    result = prefix
    if geometry.valid_history:
        bank_shape = (rows, geometry.valid_history, width)
        history = (rows, geometry.valid_history + 1, width)
        scores = (rows, geometry.valid_history + 1)
        bytes_used = ceil(prod(bank_shape) * dtype_bytes(dtype))
        bank = source["block_residual"]
        source["block_residual"] = replace(
            bank, logical_shape=bank_shape, physical_shape=bank_shape,
            payload_bytes=bytes_used, physical_bytes=bytes_used,
        )
        terms.extend((
            VectorTermBinding("history", "indexed_move", "scatter", ("block_residual", prefix), history, dtype),
            vector_cast("history32", "history", history, dtype, fp32),
            vector_cast("norm_weight32", "norm_weight", (width,), dtype, fp32),
            vector_cast("proj_weight32", "proj_weight", (1, width), dtype, fp32),
            *rms_terms("score_norm", "history32", "norm_weight32", history, norm_eps),
            VectorTermBinding("project", "binary", "mul", ("score_norm", "proj_weight32"), history, fp32),
            VectorTermBinding("scores", "reduce", "sum", ("project",), history, fp32, reduction=Slot.of(_reduction())),
            VectorTermBinding("max_score", "reduce", "max", ("scores",), scores, fp32, reduction=Slot.of(_reduction())),
            VectorTermBinding("shift", "binary", "sub", ("scores", "max_score"), scores, fp32),
            VectorTermBinding("exp_scores", "unary", "exp", ("shift",), scores, fp32),
            VectorTermBinding("sum_scores", "reduce", "sum", ("exp_scores",), scores, fp32, reduction=Slot.of(_reduction())),
            VectorTermBinding("weights", "binary", "div", ("exp_scores", "sum_scores"), scores, fp32),
            VectorTermBinding("weighted", "binary", "mul", ("history32", "weights"), history, fp32),
            VectorTermBinding(
                "mixed", "reduce", "sum", ("weighted",), history, fp32,
                reduction=Slot.of(replace(_reduction(), axes=(-2,))),
            ),
            vector_cast("mixed_narrow", "mixed", row, fp32, dtype),
        ))
        result = "mixed_narrow"
    hidden = result
    if geometry.output_norm:
        terms.extend((
            vector_cast("norm_x", result, row, dtype, fp32),
            vector_cast("output_gamma", "output_norm_weight", (width,), dtype, fp32),
            *rms_terms("output_norm", "norm_x", "output_gamma", row, norm_eps),
            vector_cast("hidden", "output_norm", row, fp32, dtype),
        ))
        hidden = "hidden"
    sources = {operand for term in terms for operand in term.operands if isinstance(operand, str)}
    sources.add("prefix_sum")
    results = {"prefix_out": prefix, "hidden_states": hidden, "materialized": result, "block_residual": prefix}
    updates = {item.port.value: item for item in op.ports.tensor_outputs}
    if not geometry.fuse_add:
        results.pop("prefix_out")
    if not geometry.output_norm and result == prefix:
        results["hidden_states"] = prefix
    return VectorSemantics(
        tuple((PortName(name), port) for name, port in source.items() if name in sources), tuple(terms),
        tuple((PortName(results[port.port_name]), port) for port in outputs if port.port_name in results
              and not (port.port_name in updates and updates[port.port_name].producer_port.present)),
        independent_rows=rows,
    )


def _bound_vector(
    op: OpSpec, abi: ResolvedAbiCapability, inputs: tuple[TensorPortContract, ...],
    outputs: tuple[TensorPortContract, ...], values: _Values, norm_eps: float,
) -> Slot[VectorSemantics]:
    declaration = op.semantics.value if op.semantics.present else None
    if isinstance(declaration, VectorSemantics):
        if abi.abi_id == "GroupedMatmulSituQuant":
            return Slot.of(declaration)
        named_inputs = {port.port_name: port for port in inputs}
        named_outputs = {port.port_name: port for _, port in declaration.outputs}
        named_outputs.update((port.port_name, port) for port in outputs)
        return Slot.of(replace(
            declaration,
            inputs=tuple(
                (name, named_inputs[port.port_name] if port.port_name in named_inputs
                 else inputs[index] if len(inputs) == len(declaration.inputs) else port)
                for index, (name, port) in enumerate(declaration.inputs)
            ),
            outputs=tuple((name, named_outputs[port.port_name]) for name, port in declaration.outputs),
        ))
    symbol = abi.aclnn_symbol.removeprefix(cann_symbols.CANN_ENTRY_PREFIX)
    if "AttnResFwd" in abi.device_kernel_expansion or abi.aclnn_symbol == "_C_ascend.attn_res_fwd":
        geometry = _kernels(op).hyper_connection
        if geometry.present and geometry.value.attn_res.present:
            return Slot.of(_attn_res_vector(op, geometry.value.attn_res.value, inputs, outputs, norm_eps))
    if "PadV3" in abi.device_kernel_expansion:
        device = "PadV3"
    else:
        device = abi.device_kernel_expansion[-1] if abi.device_kernel_expansion else symbol
    device = device.removeprefix(cann_symbols.CANN_ENTRY_PREFIX)
    if not outputs or len(outputs) != 1:
        return EMPTY_SLOT
    output, = outputs
    shape = output.logical_shape
    dtype = _semantic_dtype(output.dtype)
    refs = tuple((f"input_{index}", port) for index, port in enumerate(inputs))
    operands = tuple(name for name, _ in refs)
    terms: tuple[VectorTermBinding, ...]
    if device in {"Cast", "CastV2"} and len(refs) == 1:
        arithmetic_dtype = op.quant.input_dtype.value_or(_semantic_dtype(op.quant.input_format.text_or(op.dtype)))
        terms = (vector_cast(
            "result", operands[0], shape, _semantic_dtype(inputs[0].dtype), dtype,
            arithmetic_dtype=Slot.of(arithmetic_dtype),
        ),)
    elif device == "LogicalNot" and len(refs) == 1:
        terms = (VectorTermBinding("result", "unary", "not", operands, shape, DTypeCode.BOOL),)
    elif device == "LogicalAnd" and len(refs) == 2:
        terms = (VectorTermBinding("result", "binary", "and", operands, shape, DTypeCode.BOOL),)
    elif device in {"Fill", "InplaceFillScalar", "InplaceZero", "MemSet"}:
        scalar = _matrix_execution(op).group_list_values
        fill_value = scalar.value[0] if scalar.present else 0
        refs = ()
        terms = (VectorTermBinding("result", "fill", "constant", (fill_value,), shape, dtype),)
    elif device == "BroadcastTo" and len(refs) == 1:
        if not values[0]["materialized"]:
            return Slot.of(VectorSemantics((), (), ()))
        terms = (VectorTermBinding("result", "broadcast", "expand", operands, shape, dtype),)
    elif (
        device in {"MaskedFill", "InplaceMaskedFillScalar"}
        and len(refs) in {2, _MASKED_FILL_MAX_OPERANDS}
        and sum(port.dtype == "bool" for _, port in refs) == 1
    ):
        refs = tuple((name, port) for name, port in refs if port.port_name != "fill_value")
        mask = next(name for name, port in refs if port.dtype == "bool")
        payload = next(name for name, port in refs if port.dtype != "bool")
        terms = (
            VectorTermBinding("predicate", "broadcast", "expand", (mask,), shape, DTypeCode.BOOL),
            VectorTermBinding("result", "select", "where", ("predicate", 0, payload), shape, dtype),
        )
    elif device == "PadV3" and len(refs) == 1 and len(inputs[0].logical_shape) == len(shape):
        source = op.ports.input_shape.value_or(_typed_input_port_shape(op) or inputs[0].logical_shape)
        layout = op.ports.target_layout
        destination = layout.value.storage_shape.value_or(output.physical_shape) if layout.present else output.physical_shape
        extra = prod(destination) - prod(source)
        if extra < 0 or any(left > right for left, right in zip(source, destination, strict=True)):
            raise ModelingError(f"vector_pad_source_outside_output:{op.op_id}")
        output = replace(output, physical_shape=destination, physical_bytes=ceil(prod(destination) * dtype_bytes(dtype)))
        size = ceil(prod(source) * dtype_bytes(dtype))
        refs = ((operands[0], replace(inputs[0], logical_shape=source, payload_bytes=size, physical_bytes=size)),)
        item_bits = round(_BITS_PER_BYTE * dtype_bytes(dtype))
        placement = Slot.of(BitAffineIndexMap(
            source, 0, BitAffineIndexMap.dense_strides(destination, item_bits), item_bits,
        )) if 0 not in source else EMPTY_SLOT
        terms = (
            VectorTermBinding("padding", "fill", "constant", (0,), (extra,), dtype),
            VectorTermBinding(
                "result", "indexed_move", "pad", (operands[0], "padding"), source, dtype,
                result_shape=Slot.of(destination), destination_index=placement,
            ),
        )
    elif (
        device in {"TensorMove", "ViewCopy", "InplaceCopy", "Slice"} and len(refs) == 1
        and inputs[0].logical_shape == shape and inputs[0].dtype == output.dtype
        and op.family in _PURE_COPY_FAMILIES
        and _text(op.execution.lowering.native_kind) != _QSA_MASK_COPY_NATIVE_KIND
    ):
        terms = (VectorTermBinding("result", "indexed_move", "copy", operands, shape, dtype),)
    else:
        return EMPTY_SLOT
    return Slot.of(VectorSemantics(
        tuple((PortName(name), port) for name, port in refs), terms, ((PortName("result"), output),),
    ))


def _affine_vector_semantics(
    transfer: AffineTransfer, inputs: tuple[TensorPortContract, ...], outputs: tuple[TensorPortContract, ...],
) -> VectorSemantics:
    source, destination = transfer.source, transfer.destination
    source_dtype, output_dtype = _semantic_dtype(source.dtype), _semantic_dtype(destination.dtype)
    if transfer.kind == "Cast":
        term = vector_cast("result", "src", destination.shape, source_dtype, output_dtype)
    else:
        term = VectorTermBinding(
            "result", "indexed_move", "copy", ("src",), source.shape, source_dtype,
            result_dtype=Slot.of(output_dtype), result_shape=Slot.of(destination.shape),
        )
    term = replace(
        term,
        source_index=Slot.of(BitAffineIndexMap(source.shape, source.offset_bits, source.strides_bits, source.elem_bits))
        if 0 not in source.shape else EMPTY_SLOT,
        destination_index=Slot.of(BitAffineIndexMap(
            destination.shape, destination.offset_bits, destination.strides_bits, destination.elem_bits,
        )) if 0 not in destination.shape else EMPTY_SLOT,
    )
    return VectorSemantics(((PortName("src"), inputs[0]),), (term,), ((PortName("result"), outputs[0]),))
