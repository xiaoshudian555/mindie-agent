# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ABI query construction from lowered logical nodes and typed IR contracts.

[Role] Construct AbiQueryKey records for ABI registry verification using typed port builders.
[Invariants] Isolates CANN ABI query construction onto typed IR contracts and upstream port delegates.
[Timeouts & Locks] Synchronous in-memory projections with no locks.
[Side-Effect Policy] Read-only against ABI snapshots; returns immutable Slot[AbiQueryKey].
"""
from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.hub.abi_resolver import _release, grouped_swiglu_abi
from mindie_agent.sim.ir.bindings import ResolvedHardwareEnv
from mindie_agent.sim.ir.domain_types import PortName, SymbolName
from mindie_agent.sim.ir.hub_contracts import CannAbiSnapshot
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph, LogicalOpNode
from mindie_agent.sim.ir.op_extended_contracts import Mc2MatrixDeclaration
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics, VectorSemantics
from mindie_agent.sim.ir.physical_plan import HcclCommGroup
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.moe_fusion_declarations import grouped_situ_abi_query
from mindie_agent.sim.prediction.frontend.shared_expert_builders import swiglu_boundary
from mindie_agent.sim.schema.abi import AbiQueryKey
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec, operator_choice

from .abi_ports_core import (
    _attention_abi_ports,
    _cache_abi_ports,
    _matrix_abi_ports,
    _norm_abi_ports,
    _qfa_abi_ports,
    _rotary_abi_ports,
    gdn_verify_abi_ports,
    hc_native_abi_ports,
)
from .abi_ports_native import (
    _MQSMLA_ABIS,
    _MQSMLA_ROPE_WIDTH,
    _QUANT_INDEXER_BASE_INPUTS,
    _QUANT_INDEXER_FILTERED_INPUTS,
    _SCATTER_ND_ALL_KINDS,
    _VECTOR_NATIVE_PORTS,
    _gbsa_metadata_abi_ports,
    _gdn_packed_prefill_abi_ports,
    _gdn_prepare_abi_ports,
    _kv_compress_abi_ports,
    _kv_rmsnorm_rope_cache_abi_ports,
    _mla_prolog_abi_ports,
    _mqsmla_abi_ports,
    _offload_abi_ports,
    _pool_key_indexer_abi_ports,
    _qsa_indexer_abi_ports,
    _quant_indexer_v2_abi_ports,
    _routing_abi_ports,
    _sparse_mla_prefill_abi_ports,
)
from .geometry import _sparse_mla_prefill, _typed_input_port_shape
from .types import (
    _AGMM_KINDS,
    _ATTN_RES_INPUTS,
    _COLLECTIVE_FAMILY_ALIASES,
    _COLLECTIVES,
    _GROUPED_SITU_MX,
    _KEY_POOL_SYMBOL,
    _MATRIX_AUXILIARY_ROLES,
    _MAX_ROW_TENSOR_RANK,
    _MC2_MATRIX_KINDS,
    _MIN_ROW_TENSOR_RANK,
    _OFFLOAD_DIRECTIONS,
    _POOL_KEY_INDEXER_SYMBOL,
    _PREPARE_NONEMPTY_SYMBOL,
    _SITU_MX,
    _AbiPorts,
    _attention_geometry,
    _axis,
    _declared_abi_port,
    _is_attn_res,
    _is_dcp_query_allgather,
    _is_draft_context_query_ready,
    _is_hc_native_op,
    _is_matrix,
    _is_moe_combine_unorder,
    _is_moe_receive_reorder,
    _is_pcp_index_gather,
    _is_route_pack_op,
    _is_route_unpack_op,
    _is_sp_right_pad,
    _is_split_qkv_rope,
    _is_swiglu_quantize,
    _is_vision_attention,
    _kernels,
    _layout_shape,
    _matrix_execution,
    _native_tensor_port,
    _RankOpsById,
    _tensor_port,
    _text,
    _transport,
)
from .values import _materialization_inputs

_MAX_TOPK_SCORE_OPERANDS: Final[int] = 2
_ROUTER_GROUP_TOP2: Final[int] = 2
_TRANSPOSE_BMM_PERM_X1: Final[float] = 102.0
_PACK_QSA_INDICES_SYMBOL: Final[str] = "_pack_qsa_group_indices_kernel"
_WEIGHT_3D_RANK: Final[int] = 3
_BLOCK_QUANT_OUT_DTYPES: Final[frozenset[str]] = frozenset({
    "float4_e2m1fn_x2", "float8_e4m3fn", "float8_e5m2", "fp4_e2m1",
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "hifloat8",
    "mx_fp4", "mx_fp8", "mxfp4", "mxfp8",
})


def _is_gdn_chunk_products(op: OpSpec, by_id: _RankOpsById) -> bool:
    return (
        op.family == "recurrent_local"
        and op.execution.recurrent.recurrent_attention_kind.text_or("") == "gdn"
        and not any(dep in by_id and by_id[dep].family == "triangular_solve" for dep in op.deps)
    )


def _is_gdn_chunk_fwd_h(op: OpSpec) -> bool:
    return (
        op.family == "recurrent_scan"
        and op.execution.recurrent.recurrent_attention_kind.text_or("") == "gdn"
        and op.source_boundary == "kernel"
    )


def _abi_query(
    node: LogicalOpNode, hw: ResolvedHardwareEnv, snapshot: CannAbiSnapshot, graph: LogicalModelGraph,
    group: Slot[HcclCommGroup], inputs: _AbiPorts, outputs: _AbiPorts,
    op: OpSpec, by_id: _RankOpsById, *, ideal: bool = False,
) -> Slot[AbiQueryKey]:
    """[Cohesive-Pipeline] Build the ABI query from the lowered node's operand signatures."""
    native = op.execution.lowering.native_implementation
    boundary = swiglu_boundary(op).text_or()
    declared_ports = (
        not ideal and not boundary and native.present and native.value.abi_id.present
        and bool(native.value.inputs and native.value.outputs)
    )
    if outputs:
        inputs = outputs if node.semantic_kind == "fill" and len(outputs) == 1 else _materialization_inputs(node, op, inputs, outputs[0])
    if (not inputs or not outputs) and not declared_ports and op.family not in _OFFLOAD_DIRECTIONS:
        return EMPTY_SLOT
    attributes, recurrent_call = node.logical_attrs, _kernels(op).recurrent
    if (
        len(inputs) == len(outputs) == 1
        and op.family == "elementwise" and op.ports.source_layout.present and not op.semantics.present
    ):
        caller_shape = _layout_shape(op.ports.source_layout)
        if caller_shape == outputs[0].shape and prod(caller_shape) <= prod(inputs[0].shape):
            inputs = (replace(inputs[0], shape=caller_shape),)
    abi_id: str = node.semantic_kind
    motif: str = node.semantic_kind
    params: tuple[tuple[str, float], ...] = ()
    algebra = op.semantics.value if op.semantics.present else None
    vector = algebra if isinstance(algebra, VectorSemantics) else None
    native_kind = _text(op.execution.lowering.native_kind)
    if vector is not None and native.present and native.value.abi_id.value_or("") == _GROUPED_SITU_MX:
        rows, columns, width = op.local_shape
        rows = _matrix_execution(op).matrix_capacity_rows.value_or(rows)
        experts = op.execution.lowering.matrix_weight_bank_groups.value_or(0)
        if not experts:
            experts = next(port.shape[0] for port in inputs if port.role == "weight" and len(port.shape) == _WEIGHT_3D_RANK)
        return Slot.of(grouped_situ_abi_query(
            sku=hw.canonical_sku, release=_release(snapshot).raw_version, rows=rows,
            input_width=width, expert_width=columns // 2, experts=experts,
            payload_dtype=vector.outputs[0][1].dtype,
        ))
    if vector is not None and native.present and native.value.abi_id.value_or("") == _SITU_MX:
        abi_id, motif = _SITU_MX, "situ_mx_quant"
        (_, situ_payload), (_, situ_scales) = vector.outputs
        inputs = (replace(inputs[0], role="x", layout="ND", quant_mode="dense"),)
        outputs = (
            _declared_abi_port("y", situ_payload.dtype, situ_payload.logical_shape),
            _declared_abi_port("mxscale", situ_scales.dtype, situ_scales.logical_shape),
        )
    elif vector is not None and native.present and native.value.abi_id.value_or("") in _VECTOR_NATIVE_PORTS:
        abi_id = native.value.abi_id.value
        roles, out_roles, motif = _VECTOR_NATIVE_PORTS[abi_id]
        inputs = tuple(
            replace(
                _declared_abi_port(role, port.dtype, port.shape),
                quant_mode="none" if port.dtype in {"int32", "int64", "uint32", "uint64", "bool"} and abi_id in {
                    "_fused_eh_norm_kernel", "_indexer_quant_cache_int8_kernel",
                } or role in {"key_cache", "scale_cache"} else "dense",
            )
            for role, port in zip(roles, inputs, strict=True)
        )
        outputs = tuple(
            _declared_abi_port(out_role, port.dtype, port.shape)
            for out_role, port in zip(out_roles, outputs, strict=True)
        )
    elif vector is not None and native.present and native.value.abi_id == Slot.of(cann_symbols.Slice):
        abi_id, motif = cann_symbols.Slice, "slice"
        inputs = tuple(_declared_abi_port("src", port.dtype, port.shape) for port in inputs)
        outputs = tuple(_declared_abi_port("out", port.dtype, port.shape) for port in outputs)
    elif vector is not None and vector.situ.present and len(vector.terms) == 1:
        abi_id = native.value.abi_id.value
        term = vector.terms[0]
        if term.operation in {"div", "mul"} and len(vector.inputs) == 1:
            motif = "situ_gate_div" if term.operation == "div" else "situ_gate_scale"
        elif term.operation in {"tanh", "sigmoid", "mul", "convert"}:
            motif = "cast" if term.operation == "convert" else term.operation
        inputs = tuple(replace(port, layout="ND", quant_mode="dense") for port in inputs)
    elif vector is not None and op.execution.lowering.native_kind == Slot.of(SymbolName("RmsNormDynamicMxQuant")):
        abi_id, motif = cann_symbols.RmsNormDynamicMxQuant, "rmsnorm_dynamic_mx_quant"
        operands = {port.role: port for port in inputs}
        gamma = operands.get("gamma") or operands.get("weight")
        norm_payload = next(port for port in outputs if port.dtype != "fp8_e8m0")
        norm_scales = next(port for port in outputs if port.dtype == "fp8_e8m0")
        if gamma is None:
            gamma = _declared_abi_port("gamma", vector.inputs[1][1].dtype, (norm_payload.shape[-1],))
        activation = next(port for port in inputs if port.role not in {"gamma", "weight"})
        inputs = (replace(activation, role="x"), replace(gamma, role="gamma"))
        outputs = (
            replace(norm_payload, role="y"), replace(norm_scales, role="mxscale"),
            _declared_abi_port("rstd", "fp32", (*norm_payload.shape[:-1], 1)),
        )
    elif declared_ports:
        abi_id = native.value.abi_id.value_or(abi_id)
        motif = next((row.graph_motif for row in snapshot.entries if abi_id in {row.symbol_or_kernel, row.abi_id}), motif)
        inputs, outputs = (
            tuple(_native_tensor_port(port, op.dtype) for port in ports)
            for ports in (native.value.inputs, native.value.outputs)
        )
    elif op.family in _OFFLOAD_DIRECTIONS:
        abi_id, motif, inputs, outputs = _offload_abi_ports(op)
    elif (
        node.semantic_kind == "mul" and len(inputs) == 2 and len(outputs) == 1
        and all(port.layout in {"ND", "TND"} and prod(port.shape) == prod(outputs[0].shape) for port in inputs)
    ):
        inputs = tuple(replace(port, layout="ND", shape=outputs[0].shape) for port in inputs)
    elif _is_vision_attention(op):
        # The result's BSND allocation is published as contiguous token rows.
        outputs = (replace(outputs[0], shape=inputs[0].shape),)
        params = (("scale", op.execution.attention.softmax_scale.value_or(0.0)),)
    elif native_kind == cann_symbols.MsaIndexScore and len(inputs) == 2 and len(outputs) == 1:
        inputs = (replace(inputs[0], role="q", quant_mode="dense"), replace(inputs[1], role="k", quant_mode="dense"))
        outputs = (replace(outputs[0], role="scores"),)
    elif (
        attributes.native_kind == Slot.of(SymbolName(cann_symbols.QuantLightningIndexerV2))
        and len(inputs) == len(op.deps)
        and len(inputs) in {_QUANT_INDEXER_BASE_INPUTS, _QUANT_INDEXER_FILTERED_INPUTS}
    ):
        inputs = _quant_indexer_v2_abi_ports(op, graph, inputs, outputs, by_id)
    elif not ideal and _is_hc_native_op(op):
        abi_id, motif, inputs, outputs, params = hc_native_abi_ports(op.op_id, op.execution, inputs, outputs)
    elif node.semantic_kind == "embedding":
        weight, token_ids = inputs
        inputs = (replace(weight, role="x", quant_mode="dense"), replace(token_ids, role="idx", quant_mode="none"))
        outputs = (replace(outputs[0], role="y"),)
    elif native_kind == cann_symbols.KvRmsNormRopeCacheV2:
        abi_id, motif, inputs, outputs = _kv_rmsnorm_rope_cache_abi_ports(inputs)
    elif _sparse_mla_prefill(op) or _kernels(op).paired_float_sfa.value_or(False):
        abi_id, motif, inputs, outputs = _sparse_mla_prefill_abi_ports(op, snapshot, graph, inputs, outputs)
    elif node.semantic_kind == "pad" and len(inputs) == len(outputs) == 1:
        # The pad writes the full allocation before the graph takes a TP-local view.
        source_shape = tuple(op.ports.input_shape.value_or(_typed_input_port_shape(op) or inputs[0].shape))
        sp_pad_target = (
            op.ports.target_layout.value.storage_shape.value
            if op.ports.target_layout.present and op.ports.target_layout.value.storage_shape.present
            else op.padded_shape
        )
        target_shape = _kernels(op).full_allocation_shape.value_or(
            sp_pad_target if _is_sp_right_pad(op) else outputs[0].shape,
        )
        inputs = (replace(inputs[0], shape=source_shape),)
        outputs = (replace(outputs[0], shape=target_shape),)
    elif boundary == "grouped_epilogue":
        fused_payload, fused_scale = outputs
        inputs, (fused_payload,), _ = _matrix_abi_ports(op, inputs, (fused_payload,), by_id)
        weight_dtype = inputs[1].dtype if len(inputs) >= 2 else _text(op.quant.weight_dtype)
        fused_abi = grouped_swiglu_abi(hw.soc_arch, weight_dtype=weight_dtype)
        if fused_abi is None:
            raise ModelingError(f"grouped_swiglu_unsupported_arch:{hw.soc_arch}")
        abi_id, motif = fused_abi.symbol, "gmm_swiglu_quant"
        if abi_id == cann_symbols.GroupedMatmulSwigluQuant and len(inputs) == 2:
            x, weight = inputs
            if x.scale_shape and len(weight.shape) == _WEIGHT_3D_RANK:
                _, columns, _ = op.local_shape
                experts = weight.shape[0]
                inputs = (
                    x, replace(weight, role="weight"),
                    _declared_abi_port("weight_scale", weight.scale_dtype, (experts, columns)),
                    _declared_abi_port("x_scale", x.scale_dtype, x.scale_shape),
                    replace(_declared_abi_port("group_list", "int64", (experts,)), quant_mode="none"),
                )
        outputs = (fused_payload, replace(fused_scale, role="y_scale"))
    elif _is_matrix(node.semantic_kind, op):
        inputs, outputs, batched = _matrix_abi_ports(op, inputs, outputs, by_id)
        if boundary == "shared_accumulator":
            abi_id, motif = cann_symbols.QuantMatmulV5, "quant_matmul"
        if node.semantic_kind in _MC2_MATRIX_KINDS:
            motif = "allgather_matmul" if node.semantic_kind in _AGMM_KINDS else "matmul_reducescatter"
            if (
                motif == "allgather_matmul"
                and _transport(op).mc2_contract.value_or(Mc2MatrixDeclaration()).padding.value_or("none") == "right_to_tp"
                and group.present and len(inputs) == 2 and len(inputs[0].shape) == 2
            ):
                shards = len(group.value.ranks)
                m = inputs[0].shape[-1 if inputs[0].transposed else -2] * shards
                y = outputs[0]
                if len(y.shape) == 2 and 0 <= m - y.shape[0] < shards:
                    outputs = (replace(y, shape=(m, y.shape[1])),)
            if motif == "matmul_reducescatter" and len(inputs) == 2 and len(op.local_shape) == _WEIGHT_3D_RANK:
                m, n, k = op.local_shape
                shard = tuple(op.ports.output_shape.value_or(()))
                padding = _transport(op).mc2_contract.value_or(Mc2MatrixDeclaration()).padding.value_or("none")
                if (
                    shard and group.present and shard == (m // len(group.value.ranks), n)
                    and len(inputs[0].shape) == 2 and inputs[0].shape[-1] == k
                    and (inputs[0].shape[0] == m or (padding == "right_to_tp" and inputs[0].shape[0] < m))
                ):
                    inputs = (replace(inputs[0], shape=(m, k)), inputs[1])
                    outputs = (replace(outputs[0], shape=shard),)
        elif batched:
            abi_id, motif = cann_symbols.TransposeBatchMatMul, "transpose_batchmatmul"
            params = (("perm_x1", _TRANSPOSE_BMM_PERM_X1),)
    elif (
        (
            node.semantic_kind in {"kv_compress", "kv_compress_epilog"}
            and (
                len(inputs[0].shape) in {_MIN_ROW_TENSOR_RANK, _MAX_ROW_TENSOR_RANK}
                or op.execution.attention.direct_cache_write.value_or(False)
                or (not op.ports.kv_ports and inputs[0].dtype == op.dtype == "bf16")
            )
            and (
                not op.ports.kv_ports
                or op.execution.attention.direct_cache_write.value_or(False)
                or native_kind in {"KvCompressEpilog", "KvCompressEpilogV2"}
            )
        )
        or (
            node.semantic_kind in {"cache_store", "kv_cache_write", "kv_compress", "kv_compress_epilog"}
            and native_kind in _SCATTER_ND_ALL_KINDS
            and len(inputs) == 1
        )
    ):
        inputs, outputs = _kv_compress_abi_ports(op, hw, graph, inputs[0])
    elif (
        not ideal
        and op.execution.attention.attention_contract.present
        and op.execution.attention.attention_contract.value.abi.value in _MQSMLA_ABIS
    ):
        abi_id, motif, inputs, outputs = _mqsmla_abi_ports(op)
    elif node.semantic_kind == "mla_prolog" and (geometry := _attention_geometry(op)).present and geometry.value.prolog.present:
        inputs, outputs = _mla_prolog_abi_ports(op, geometry.value)
    elif _is_attn_res(op):
        residual_ports = {view.port.value: view for view in op.ports.tensor_inputs}
        inputs = tuple(_tensor_port(residual_ports[role], role, op.dtype) for role in _ATTN_RES_INPUTS if role in residual_ports)
        # The residual bank is caller-owned state. Only the returned tensors are ABI outputs.
        outputs = tuple(port for role in op.returns for port in outputs if port.role == role)
    elif node.semantic_kind in {"attention", "qf", "mla", "paged_mla", "paged_mla_attention"}:
        inputs, outputs = _attention_abi_ports(op, inputs, outputs)
        if attributes.fa_quant_mode.text_or("") == "mxfp8_qfa" and node.semantic_kind in {"attention", "qf"} and len(inputs) == _WEIGHT_3D_RANK:
            inputs, outputs = _qfa_abi_ports(op, inputs, outputs)
    elif node.semantic_kind == "gdn_gating" and op.ports.tensor_inputs:
        gate_views = {view.port.value: view for view in op.ports.tensor_inputs}
        inputs = tuple(_tensor_port(gate_views[role], role, op.dtype) for role in ("alpha", "beta"))
    elif node.semantic_kind == "gdn_prepare":
        inputs = _gdn_prepare_abi_ports(op, inputs)
    elif _is_gdn_chunk_products(op, by_id):
        tokens, heads, dk, _ = op.local_shape
        keys = _kernels(op).key_heads.value_or(heads)
        chunk = op.execution.recurrent.chunk.value
        inputs = tuple(
            _declared_abi_port(role, dtype, shape)
            for role, dtype, shape in (
                ("k", op.dtype, (tokens, keys, dk)), ("beta", op.dtype, (tokens, heads)), ("g_cumsum", "fp32", (tokens, heads)),
            )
        )
        outputs = (_declared_abi_port("a", "fp32", (tokens, heads, chunk)),)
    elif _is_gdn_chunk_fwd_h(op):
        tokens, heads, dk, dv = op.local_shape
        keys, chunks = _kernels(op).key_heads.value_or(heads), op.execution.recurrent.chunks.value_or(0)
        state_dtype = graph.checkpoint_quant.cache_state_abi.mamba_ssm_state_dtype
        chunk_state_shape = (heads, dk, dv)
        inputs = tuple(
            _declared_abi_port(role, dtype, shape)
            for role, dtype, shape in (
                ("k", op.dtype, (tokens, keys, dk)), ("v", op.dtype, (tokens, heads, dv)),
                ("w", op.dtype, (tokens, heads, dk)), ("g", "fp32", (tokens, heads)), ("h0", state_dtype, chunk_state_shape),
            )
        )
        outputs = tuple(
            _declared_abi_port(role, dtype, shape)
            for role, dtype, shape in (
                ("h", op.dtype, (chunks, *chunk_state_shape)), ("v_new", op.dtype, (tokens, heads, dv)),
                ("ht", state_dtype, chunk_state_shape),
            )
        )
        motif = "chunk_fwd_h"
    elif node.semantic_kind == "recurrent_output" and op.execution.recurrent.recurrent_attention_kind.text_or("") == "gdn":
        tokens, heads, dk, dv = op.local_shape
        keys = _kernels(op).key_heads.value_or(heads)
        chunk = op.execution.recurrent.chunk.value_or(0)
        inputs = tuple(
            _declared_abi_port(role, dtype, shape)
            for role, dtype, shape in (
                ("q", op.dtype, (tokens, keys, dk)), ("k", op.dtype, (tokens, keys, dk)),
                ("v", op.dtype, (tokens, heads, dv)), ("h", op.dtype, ((tokens + chunk - 1) // chunk, heads, dk, dv)),
                ("g", "fp32", (tokens, heads)),
            )
        )
        outputs = (_declared_abi_port("o", op.dtype, (tokens, heads, dv)),)
        motif = "chunk_fwd_o"
    elif native_kind == "RecurrentKda":
        tokens, heads, dk, dv = op.local_shape
        keys = _kernels(op).key_heads.value_or(0)
        inputs = tuple(
            _declared_abi_port(role, op.dtype, shape)
            for role, shape in (("q", (tokens, keys, dk)), ("k", (tokens, keys, dk)), ("v", (tokens, heads, dv)))
        )
        outputs = (_declared_abi_port("out", op.dtype, (tokens, heads, dv)),)
        motif = "recurrent_kda"
    elif node.semantic_kind == "gdn" and _kernels(op).packed_gdn_prefill_inputs.value_or(False):
        inputs, outputs, motif = _gdn_packed_prefill_abi_ports(op, graph, outputs)
    elif recurrent_call.present and recurrent_call.value.variant == "recover_ssm_verify" and recurrent_call.value.gdn.present:
        inputs, abi_id, motif = gdn_verify_abi_ports(recurrent_call.value), native_kind, "gdn_recoverssm_verify"
    elif _kernels(op).packed_gdn_decode_inputs.value_or(False):
        tokens, heads, dk, dv = op.local_shape
        key_heads = _kernels(op).key_heads.value_or(0)
        inputs = tuple(
            _declared_abi_port(role, op.dtype, shape)
            for role, shape in (
                ("query", (tokens, key_heads, dk)), ("key", (tokens, key_heads, dk)),
                ("value", (tokens, heads, dv)), ("beta", (tokens, heads)),
            )
        )
    elif _kernels(op).indexer_kind.text_or("") == "qsa_lightning_indexer_v2" and len(inputs) == 2:
        inputs, outputs = _qsa_indexer_abi_ports(op, inputs, outputs)
    elif native_kind == _PACK_QSA_INDICES_SYMBOL:
        rows = outputs[0].shape[0]
        inputs = tuple(
            replace(_declared_abi_port(role, dtype, shape), quant_mode="none")
            for role, dtype, shape in (("raw_positions", "int64", (rows,)), ("query_start_loc", "int32", (len(op.requests) + 1,)))
        )
        outputs = (replace(outputs[0], role="group_indices"),)
    elif op.family == "copy" and _kernels(op).state_shape.present:
        output = outputs[0]
        state = _kernels(op).state_shape.value_or(())
        inputs = (_declared_abi_port("self", output.dtype, state), _declared_abi_port("index", "int64", output.shape))
        outputs = (replace(output, role="out"),)
    elif node.semantic_kind == "key_pool" and native_kind == _KEY_POOL_SYMBOL and len(inputs) == 2:
        hidden, _ = inputs
        inputs = (replace(hidden, role="k", quant_mode="dense"),)
        outputs = (replace(outputs[0], role="pooled_k"),)
    elif native_kind == _PREPARE_NONEMPTY_SYMBOL:
        requests = _kernels(op).native_requests.value_or(0)
        inputs = tuple(
            replace(_declared_abi_port(role, "int32", (requests,)), quant_mode="none")
            for role in ("raw_lengths", "raw_positions")
        )
        outputs = (_declared_abi_port("nonempty_indices", "int32", (requests,)),)
    elif native_kind == _POOL_KEY_INDEXER_SYMBOL and len(inputs) == 2:
        inputs, outputs = _pool_key_indexer_abi_ports(op, inputs, outputs)
    elif (
        op.family == "attention_metadata" and op.execution.lowering.metadata_call.present
        and native_kind != cann_symbols.SparseFlashMlaMetadata
        and op.execution.lowering.metadata_call.value.abi_id != Slot.of("SparseFlashMlaMetadata")
        and not op.execution.attention.region_csa.value_or(False)
        and len(inputs) == len(outputs) == 1 and inputs[0].dtype == "int32"
    ):
        inputs, outputs = _gbsa_metadata_abi_ports(op, inputs, outputs)
    elif op.family == "add" and node.role == "draft" and len(inputs) == 1:
        if any(dep in by_id and _is_draft_context_query_ready(by_id[dep]) for dep in op.deps):
            inputs = (inputs[0], _declared_abi_port("x2", outputs[0].dtype, inputs[0].shape))
    elif node.semantic_kind == "tensor_copy" and _kernels(op).interleaved_qkvzba.value_or(False):
        inputs = outputs = (outputs[0],)
    elif node.semantic_kind in {"rmsnorm", "add_rmsnorm"}:
        inputs, outputs = _norm_abi_ports(op, inputs, outputs)
    elif node.semantic_kind == "layernorm" and len(inputs) == len(outputs) == 1:
        inputs = (replace(inputs[0], role="x", layout="ND", quant_mode="dense"),)
        outputs = (replace(outputs[0], role="y", layout="ND"),)
    elif node.semantic_kind == "quantize" and len(inputs) == 1:
        inputs = (replace(inputs[0], role="x", layout="ND", quant_mode="dense"),)
        outputs = tuple(replace(port, role="scale" if port.role in {"activation_scales", "scale", "index_scales", "pertoken_scale", "per_token_scale", "mx_scale"} else "y") for port in outputs)
        if (
            hw.soc_arch == "A5" and len(outputs) == 2 and outputs[1].dtype == "fp8_e8m0"
            and (outputs[0].dtype == "fp4_e2m1" or outputs[1].shape[-1:] == (2,) and len(outputs[1].shape) > len(outputs[0].shape))
        ):
            abi_id = cann_symbols.DynamicMxQuant
        elif (
            abi_id == node.semantic_kind and not native_kind
            and not _is_swiglu_quantize(op)
            and "situ" not in op.execution.fusion.member_recipes
            and (
                "activation_scales" in op.returns
                or op.ports.primary_output == Slot.of(PortName("payload"))
                or op.quant.activation_scale_format.present
            )
            and outputs
            and (
                outputs[0].dtype in _BLOCK_QUANT_OUT_DTYPES
                or (
                    op.quant.activation_group_size.present
                    and bool(outputs[0].shape)
                    and 0 < op.quant.activation_group_size.value < outputs[0].shape[-1]
                )
            )
        ):
            abi_id = cann_symbols.DynamicBlockQuantV2
        if _is_swiglu_quantize(op):
            abi_id, motif = cann_symbols.SwiGluQuant, "swiglu_quant"
    elif node.semantic_kind in {"moe_gating_topk", "moe_gating_topk_hash"} and op.returns == ("weights", "ids"):
        inputs = tuple(
            replace(port, role=role, quant_mode="dense")
            for port, role in zip(inputs, ("x", "bias")[:len(inputs)], strict=True)
        ) if len(inputs) <= _MAX_TOPK_SCORE_OPERANDS else inputs
        weights_port = next((port for port in outputs if port.role == "weights"), None)
        ids = next((port for port in outputs if port.role == "ids"), None)
        if weights_port is not None and ids is not None:
            outputs = (
                replace(weights_port, role="y"), replace(ids, role="expert_idx"),
                _declared_abi_port("out", "fp32", inputs[0].shape),
            )
    elif node.semantic_kind in {"cache_store", "kv_cache_write", "kv_compress", "kv_compress_epilog"}:
        inputs, outputs = _cache_abi_ports(op, inputs, outputs)
    elif _kernels(op).diffusion.present and _kernels(op).diffusion.value.norm_rope.present:
        diffusion = _kernels(op).diffusion.value
        norm = diffusion.norm_rope.value
        head_shape = (norm.num_heads, norm.head_dim)
        image_shape = (norm.batch_size, norm.image_seq_len, *head_shape)
        result_shape = (norm.batch_size, norm.image_seq_len + norm.encoder_seq_len, *head_shape)
        qkv_roles = ("query", "key", "value")
        inputs = tuple(_declared_abi_port(role, diffusion.dtype, image_shape) for role in qkv_roles)
        outputs = tuple(_declared_abi_port(f"{role}_output", diffusion.output_dtype, result_shape) for role in qkv_roles)
        abi_id, motif = "RmsNormRopeConcatFused", "norm_rope_concat"
    elif (
        node.semantic_kind in {"rotary", "inplace_partial_rotary_mul"}
        or (op.family == "elementwise" and op.execution.attention.rotary_dim.present and not native_kind)
    ) and not _is_split_qkv_rope(op):
        inputs, outputs = _rotary_abi_ports(op, inputs, outputs, node.semantic_kind)
    elif op.execution.recurrent.state_contract == Slot.of("commit_plan"):
        batch = op.local_shape[0]
        inputs = tuple(
            replace(_declared_abi_port(role, "int32", (batch,)), quant_mode="none")
            for role in ("num_accepted", "request_indices", "state_indices")
        ) + (replace(_declared_abi_port("query_start_loc", "int32", (batch + 1,)), quant_mode="none"),)
        outputs = tuple(_declared_abi_port(role, "int32", (batch,)) for role in ("commit_lens", "final_state_indices"))
        motif = "prepare_commit_plan"
    elif recurrent_call.present and recurrent_call.value.variant == "recover_ssm_commit" and recurrent_call.value.gdn.present:
        state_shape = (*outputs[0].shape, op.execution.recurrent.dk.value_or(0))
        state_port = _declared_abi_port("state", _text(op.quant.state_dtype), state_shape)
        replay = _declared_abi_port("replay", "fp32", state_shape)
        indices = replace(
            _declared_abi_port("state_indices", "int32", (_kernels(op).active_sequences.value_or(0),)), quant_mode="none",
        )
        abi_id = native_kind
        inputs, outputs = (state_port, replay, indices), (replace(state_port, role="state_out"),)
    elif (
        node.semantic_kind == "topk"
        and op.execution.moe.router_topk_mode == Slot.of("group_score")
        and len(inputs) == 1 and len(outputs) == 1
        and len(inputs[0].shape) == _MIN_ROW_TENSOR_RANK
        and len(outputs[0].shape) == _MIN_ROW_TENSOR_RANK
    ):
        rows, experts = inputs[0].shape
        _, group_count = outputs[0].shape
        if group_count and experts % group_count == 0:
            grouped = replace(inputs[0], shape=(rows * group_count, experts // group_count))
            values = replace(outputs[0], shape=(rows * group_count, _ROUTER_GROUP_TOP2))
            inputs, outputs = (grouped,), (values, replace(values, dtype="int64"))
    elif (
        native_kind == "Mul" and len(inputs) == 1 and len(outputs) == 1
        and len(op.ports.tensor_inputs) == _MIN_ROW_TENSOR_RANK
        and op.ports.tensor_inputs[1].port.value == "x2"
        and op.ports.tensor_inputs[1].shape.present
    ):
        scale_shape = op.ports.tensor_inputs[1].shape.value
        inputs = (
            replace(inputs[0], role="x1", shape=outputs[0].shape, quant_mode="dense"),
            _declared_abi_port("x2", inputs[0].dtype, scale_shape),
        )
    elif op.execution.speculation.draft_vocab_size.present and len(inputs) == len(outputs) == 1:
        rows, vocab = outputs[0].shape
        draft_vocab = op.execution.speculation.draft_vocab_size.value_or(0)
        coordinates = (rows * draft_vocab, len(outputs[0].shape))
        var = _declared_abi_port("var", outputs[0].dtype, (rows, vocab))
        indices = _declared_abi_port("indices", "int64", coordinates)
        updates = _declared_abi_port("updates", var.dtype, (rows * draft_vocab,))
        inputs, outputs = (var, indices, updates), (replace(outputs[0], role="var"),)
    dispatch = "moe_dispatch" in op.execution.fusion.semantic_effects
    inline_scales = dispatch and len(outputs) == 2 and outputs[1].role == "activation_scales"
    if inline_scales and node.semantic_kind in {"alltoall", "alltoallv"}:
        outputs = (outputs[0],)
    alltoall_payload = node.semantic_kind == "alltoall" and len(inputs) > 1 and len(outputs) == 1
    alltoallv_dispatch = node.semantic_kind == "alltoallv" and (dispatch or inline_scales)
    if (alltoall_payload or alltoallv_dispatch) and outputs[0].shape:
        target = outputs[0].shape
        payload = next(
            (port for port in inputs if port.role not in _MATRIX_AUXILIARY_ROLES
             and port.shape and port.shape[-1] == target[-1]
             and (alltoall_payload or len(port.shape) == len(target))),
            None,
        )
        if payload is not None:
            inputs = (payload,)
    if (node.semantic_kind in _COLLECTIVES or node.semantic_kind in _COLLECTIVE_FAMILY_ALIASES) and len(inputs) == len(outputs) == 1:
        inputs = (replace(inputs[0], role="x", quant_mode="dense"),)
        outputs = (replace(outputs[0], role="y"),)
        if node.semantic_kind == "engram_broadcast":
            motif = "catalog_engram_tp_broadcast"
        if (declared_integer := _kernels(op).kv_history_peer_rows).present:
            inputs = (_declared_abi_port("x", outputs[0].dtype, (declared_integer.value, *outputs[0].shape[1:])),)
        elif (op.sharding.sequence_parallel.value.enabled if op.sharding.sequence_parallel.present else op.sharding.sp.value_or(False)):
            in_shape = tuple(op.ports.input_shape.value_or(()))
            out_shape = tuple(op.ports.output_shape.value_or(()))
            if in_shape and out_shape:
                inputs = (replace(inputs[0], shape=in_shape),)
                outputs = (replace(outputs[0], shape=out_shape),)
        if node.semantic_kind == "alltoall" and _axis(op) == "local_tp" and prod(inputs[0].shape) == prod(outputs[0].shape):
            elements = prod(inputs[0].shape)
            inputs = (replace(inputs[0], shape=(elements,), layout="ND"),)
            outputs = (replace(outputs[0], shape=(elements,), layout="ND"),)
    if _is_pcp_index_gather(op, by_id) and len(outputs) == 1:
        output = outputs[0]
        inputs = (_declared_abi_port("x", output.dtype, (op.sharding.pcp_peer_rows.value_or(0), *output.shape[1:])),)
        outputs = (replace(output, role="y"),)
    if _is_dcp_query_allgather(op) and group.present and len(group.value.ranks) > 1:
        rows, heads, head_width = op.local_shape
        ranks = len(group.value.ranks)
        if heads % ranks == 0:
            inputs = (_declared_abi_port("x", op.dtype, (rows * (heads // ranks) * head_width,)),)
            outputs = (_declared_abi_port("y", op.dtype, (rows * heads * head_width,)),)
    activation_kind = "swiglu" if boundary == "shared_dequant" else "none"
    if _is_swiglu_quantize(op):
        activation_kind = "swiglu"
    elif boundary == "grouped_epilogue":
        activation_kind = "swiglu"
        if (
            op.semantics.present and isinstance(algebra := op.semantics.value, NormPointwiseSemantics)
            and algebra.activation.clamp_limit.present
        ):
            params = (("swiglu_limit", algebra.activation.clamp_limit.value),)
    elif boundary != "shared_dequant" and node.semantic_kind in {
        "swiglu", "geglu", "gelu", "silu", "situ", "situglu", "dequant_swiglu_quant", "grouped_matmul_swiglu_quant",
    }:
        activation_kind = attributes.activation_kind.value_or("none")
    if node.semantic_kind == "swiglu" and activation_kind == "swiglustep":
        abi_id, motif = "_swiglustep_kernel", "swiglustep"
        inputs = (replace(inputs[0], role="x", quant_mode="dense"), *inputs[1:])
        outputs = (replace(outputs[0], role="out"), *outputs[1:])
    elif _is_route_pack_op(op) or _is_route_unpack_op(op) or _is_moe_receive_reorder(op) or _is_moe_combine_unorder(op):
        abi_id, motif, inputs, outputs = _routing_abi_ports(op, inputs, outputs)
    width = len(group.value.ranks) if group.present else 1
    placement = "local"
    if width > 1:
        placement = {"RoCE": "roce_flat_cross_node", "URMA": "urma_cross_supernode"}.get(
            group.value.transport, "ub_ccu_intramachine" if hw.soc_arch == "A5" else "hccs_single_node",
        )
    return Slot.of(AbiQueryKey.create(
        soc_arch=hw.soc_arch, sku_id=hw.canonical_sku, abi_id=abi_id,
        graph_motif=motif, model_scope="draft" if node.role == "draft" else "target",
        draft_quant_mode=attributes.draft_quant_mode.value_or("none"), pr_track="shipping",
        operands=inputs, outputs=outputs,
        rank_placement=operator_choice(
            placement,
            ("local", "hccs_single_node", "hccs_supernode_a3", "a2_switched_multinode",
             "ub_ccu_intramachine", "ub_aicpu_supernode", "urma_cross_supernode",
             "layered_ub_roce", "roce_flat_cross_node"),
        ),
        world_size=width, comm_group_id=group.value.group_id if group.present else "none",
        comm_domain_width=width, comm_dtype=attributes.comm_dtype.value.value if attributes.comm_dtype.present else "none",
        reduction_kind=attributes.reduction_kind.value_or("none"),
        activation_kind=activation_kind, activation_params=params,
        has_bias=attributes.has_bias.value_or(False), has_active_mask=attributes.has_active_mask.value_or(False),
        dispatch_quant_mode=attributes.dispatch_quant_mode.value_or(-1),
        shared_experts_per_rank=attributes.shared_experts_per_rank.value_or(0),
        top_k=attributes.top_k.value_or(0), moe_expert_num=attributes.num_experts.value_or(0),
        qk_rope_head_dim=(
            attributes.qk_rope_head_dim.value_or(_MQSMLA_ROPE_WIDTH)
            if abi_id in _MQSMLA_ABIS
            else attributes.qk_rope_head_dim.value_or(0)
        ),
        mla_variant="latent_mla" if attributes.program_kind.text_or("") in {"indexed_attention", "latent_attention"} else "none",
        sfa_dcp_active=attributes.sfa_dcp_active.value_or(False), pcp_size=graph.parallel.pcp,
        kv_cache_dtype=graph.checkpoint_quant.cache_state_abi.main_kv_dtype.value,
        has_kpool_indexer=attributes.has_kpool_indexer.value_or(False), dcp_size=graph.parallel.dcp,
        is_act_and_mul=attributes.is_act_and_mul.value_or(False), enabled_stack_passes=frozenset(),
        stack_or_cann_version=StackReleasePin.IDEAL_TARGET.value if ideal else _release(snapshot).raw_version,
    ))
