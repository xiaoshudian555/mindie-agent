# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed-contract ABI port builders for MoE routing, MLA prolog/sparse, MQSMLA, indexers, GDN, offload, and native vector ops.

[Role] Derive OperandPortSig and ResolvedAbiCapability bindings for specialized native, MLA, indexer,
       GDN/KDA, key-pool, offload, and MoE kernels from typed IR contracts.
[Invariants] Isolates CANN ABI port projection onto typed IR contracts; delegates HC and GDN verify ports to upstream owners.
[Timeouts & Locks] Synchronous in-memory projections with no locks.
[Side-Effect Policy] Read-only against ABI snapshots; returns immutable OperandPortSig/AbiQueryKey records.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE_BF16,
    DISPATCH_FFN_COMBINE_BF16_KERNEL,
)
from mindie_agent.sim.catalog.cache_format import C8_MLA_SCALE_DTYPE, C8_MLA_SCALE_GROUP
from mindie_agent.sim.hub.abi_resolver import (
    _OFFLOAD_EXCHANGE,
    _OFFLOAD_GATHER,
    _OFFLOAD_SPARSE_KV,
    _OFFLOAD_SPARSE_MOE,
    _SWAP_BLOCKS,
    NEG_ABI_ID,
    _release,
    resolve_abi_registry,
)
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import CannAbiSnapshot, LayerQuantBinding
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.op_domain_contracts import MoeTransportGeometry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.sparse_offload_builders import KV_COPY_MIN_ENTRIES
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import GROUPED_SITU_IMPLEMENTATION
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig, resolve_l1_backend_kind
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec

from .geometry import (
    _declared_cache_row_bytes,
    _offload_payload_bytes,
    _typed_attention_geometry_tuple,
    _typed_output_port_shape,
    _typed_output_storage_shape,
)
from .types import (
    _ATTN_3D_RANK,
    _ATTN_4D_RANK,
    _GROUPED_SITU_MX,
    _MAX_ROW_TENSOR_RANK,
    _MIN_ROW_TENSOR_RANK,
    _MX_SCALE_DEFAULT_GROUP,
    _ROUTING_SIDE_ROLES,
    _abi_dtype,
    _AbiPorts,
    _declared_abi_port,
    _is_moe_combine_unorder,
    _is_moe_receive_reorder,
    _is_route_unpack_op,
    _kernels,
    _RankOpsById,
    _request_shapes,
    _tensor_port,
    _text,
)

_SCATTER_ND_COORD_WIDTH: Final[int] = 2
_ROUTING_COPY_PORT_COUNT: Final[int] = 3
_QUANT_INDEXER_BASE_INPUTS: Final[int] = 3
_QUANT_INDEXER_FILTERED_INPUTS: Final[int] = 4
_GDN_PREPARE_PORT_COUNT: Final[int] = 5
_DISPATCH_FFN_BF16_MAX_WORLD_SIZE: Final[int] = 32
_MC2_DISPATCH_QUANT_MX: Final[int] = 4
_MC2_DISPATCH_QUANT_INT: Final[int] = 2
_PROLOG_MX_GROUP_ROUND: Final[int] = 31
_MX_PAIR_PACK_ROUND: Final[int] = 63
_MX_PAIR_PACK_STRIDE: Final[int] = 64
_A5_KV_COMPRESS_MIN_ROW_BYTES: Final[int] = 584
_A3_KV_COMPRESS_MIN_ROW_BYTES: Final[int] = 608

_SCATTER_ND_SK_KINDS: Final[frozenset[str]] = frozenset({"ScatterNdUpdateSk", "_C_ascend.npu_scatter_nd_update_sk"})
_SCATTER_ND_STD_KINDS: Final[frozenset[str]] = frozenset({"ScatterNdUpdate", cann_symbols.ScatterNdUpdate})
_SCATTER_ND_ALL_KINDS: Final[frozenset[str]] = _SCATTER_ND_SK_KINDS | _SCATTER_ND_STD_KINDS

_MQSMLA_DSL_ABI: Final[str] = "tilelang_dsl.mixed_quant_sparse_flash_mla"
_MQSMLA_ABIS: Final[frozenset[str]] = frozenset({_MQSMLA_DSL_ABI, cann_symbols.MixedQuantSparseFlashMla})
_MQSMLA_ROPE_WIDTH: Final[int] = 64
_MQSMLA_DEFAULT_PAGE_SIZE: Final[int] = 128
_MQSMLA_METADATA_ELEMS: Final[int] = 64
_MQSMLA_KV_HEADS: Final[int] = 1
_MQSMLA_DSL_FP8_BYTES: Final[int] = 544
_MQSMLA_DSL_FP4_BYTES: Final[int] = 320
_MQSMLA_DSL_FP8_GROUP: Final[int] = 32
_MQSMLA_DSL_FP4_GROUP: Final[int] = 16
_MQSMLA_PACKED_608_BYTES: Final[int] = 608
_MQSMLA_PACKED_584_BYTES: Final[int] = 584
_MQSMLA_PACKED_GROUP: Final[int] = 64
_MQSMLA_QUANT_FP8: Final[int] = 1
_MQSMLA_QUANT_MXFP8: Final[int] = 2

_VECTOR_NATIVE_PORTS: Final[Mapping[str, tuple[tuple[str, ...], tuple[str, ...], str]]] = MappingProxyType({
    cann_symbols.Clamp: (("self",), ("out",), "clamp"),
    NEG_ABI_ID: (("self",), ("out",), "neg"),
    cann_symbols.Muls: (("self",), ("out",), "situ_gate_scale"),
    cann_symbols.Sigmoid: (("x",), ("y",), "sigmoid"),
    cann_symbols.Mul: (("x1", "x2"), ("y",), "mul"),
    cann_symbols.Adds: (("x",), ("y",), "scalar_add"),
    cann_symbols.NeTensor: (("x1", "x2"), ("out",), "markov_nan_check"),
    cann_symbols.InplaceMaskedFillScalar: (("self", "mask"), ("self",), "router_group_mask"),
    cann_symbols.ArgMax: (("self",), ("out",), "markov_argmax"),
    cann_symbols.InplaceIndexCopy: (("var", "indices", "updates"), ("var",), "state_scatter"),
    "_fused_eh_norm_kernel": (
        ("pos_ptr", "embeds_ptr", "prev_ptr", "enorm_w_ptr", "hnorm_w_ptr"),
        ("out_ptr",),
        "fused_eh_norm",
    ),
    "_indexer_quant_cache_int8_kernel": (
        ("x", "slots", "key_cache", "scale_cache"),
        ("key_cache", "scale_cache"),
        "indexer_quant_cache",
    ),
    "TensorMove": (("x",), ("out",), "tensor_move"),
    "sk_scope_kernel_begin_dav_2201": (("x",), ("out",), "sk_scope_begin"),
    "sk_placeholder_kernel_dav_2201": (("x",), ("out",), "sk_placeholder"),
    "sk_scope_kernel_end_dav_2201": (("x",), ("out",), "sk_scope_end"),
    "sk_scope_kernel_begin_dav_3510": (("x",), ("out",), "sk_scope_begin"),
    "sk_placeholder_kernel_dav_3510": (("x",), ("out",), "sk_placeholder"),
    "sk_scope_kernel_end_dav_3510": (("x",), ("out",), "sk_scope_end"),
})


def _routing_abi_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[str, str, _AbiPorts, _AbiPorts]:
    if _is_moe_receive_reorder(op):
        if len(inputs) == len(outputs) == 2:
            x, expert_ids = inputs
            permuted, inverse = outputs
            return (
                cann_symbols.MoeTokenPermute, "moe_token_permute",
                (replace(x, role="x", quant_mode="dense"), replace(expert_ids, role="idx", quant_mode="none")),
                (replace(permuted, role="permute_tokens"), replace(inverse, role="sorted_indices")),
            )
        if len(inputs) == len(outputs) == _ROUTING_COPY_PORT_COUNT:
            dst = replace(outputs[0], role="self", layout="ND", quant_mode="dense", group_shape=(), scale_dtype="none", scale_shape=())
            src = replace(inputs[0], role="src", layout="ND", quant_mode="dense", group_shape=(), scale_dtype="none", scale_shape=())
            return cann_symbols.InplaceCopy, "tensor_copy", (dst, src), (dst,)
    if _is_moe_combine_unorder(op) and len(inputs) == 2:
        x, inverse_map = inputs
        return (
            cann_symbols.GatherV2, "gather",
            (replace(x, role="self", quant_mode="dense"), replace(inverse_map, role="indices", quant_mode="dense")),
            (replace(outputs[0], role="out"),),
        )
    payload = next((port for port in inputs if port.role not in _ROUTING_SIDE_ROLES), None)
    if _is_route_unpack_op(op):
        indices = next((port for port in inputs if port.role == "inverse_indices"), None)
        if payload is not None and indices is not None:
            inputs = (
                replace(payload, role="x", quant_mode="dense"),
                replace(indices, role="idx", quant_mode="none"),
                *(replace(port, role="probs", quant_mode="dense") for port in inputs if port.role == "weights"),
            )
            outputs = (replace(outputs[0], role="y"),)
        return cann_symbols.MoeTokenUnpermute, "moe_token_unpermute", inputs, outputs
    indices = next((port for port in inputs if port.role == "expert_idx"), None)
    expanded = next(
        (port for port in outputs if port.role not in _ROUTING_SIDE_ROLES and port.role != "expert_tokens_count"),
        None,
    )
    row_idx = next((port for port in outputs if port.role in {"inverse_indices", "expanded_row_idx"}), None)
    count = next((port for port in outputs if port.role == "expert_tokens_count"), None)
    if payload is not None and indices is not None:
        inputs = (replace(payload, role="x", quant_mode="dense"), replace(indices, quant_mode="dense"))
    if expanded is not None and row_idx is not None and count is not None:
        outputs = (replace(expanded, role="expanded_x"), replace(row_idx, role="expanded_row_idx"), count)
    return cann_symbols.MoeInitRoutingV3, "moe_init_routing_v3", inputs, outputs


def _mqsmla_abi_ports(op: OpSpec) -> tuple[str, str, _AbiPorts, _AbiPorts]:
    """Build positional ABI ports for A5 MQSMLA from typed AttentionContract."""
    contract = op.execution.attention.attention_contract.value
    geom = contract.geometry
    paged = geom.paged.value if geom.paged.present else None
    active_q = max(1, geom.query_tokens)
    heads = max(1, geom.num_q_heads)
    head_dim = geom.head_dim
    batch = max(1, geom.batch_size)
    page_size = max(1, paged.page_size if paged is not None else op.execution.attention.page_size.value_or(_MQSMLA_DEFAULT_PAGE_SIZE))
    topk = paged.selected_tokens.value_or(0) if paged is not None else op.execution.attention.sel_topk.value_or(0)
    compressed = (paged.cmp_ratio if paged is not None else op.execution.attention.compress_ratio.value_or(0)) > 0
    max_seq = max((q_len + ctx for q_len, ctx in geom.sequences), default=page_size)
    pages = max(1, (max_seq + page_size - 1) // page_size)
    if contract.abi.value == _MQSMLA_DSL_ABI:
        abi_id, motif = _MQSMLA_DSL_ABI, "mixed_quant_sparse_flash_mla_dsl"
        ori_kv = OperandPortSig.create(
            "ori_kv", "fp8_e4m3fn", "PA_BBND", False,
            (pages, page_size, _MQSMLA_KV_HEADS, _MQSMLA_DSL_FP8_BYTES),
            "per_group_fp8", (_MQSMLA_DSL_FP8_GROUP,), "bf16", (),
        )
        cmp_kv = OperandPortSig.create(
            "cmp_kv", "fp4_e2m1", "PA_BBND", False,
            (pages, page_size, _MQSMLA_KV_HEADS, _MQSMLA_DSL_FP4_BYTES),
            "per_group_fp4", (_MQSMLA_DSL_FP4_GROUP,), "bf16", (),
        )
    else:
        abi_id, motif = cann_symbols.MixedQuantSparseFlashMla, "mixed_quant_sparse_flash_mla"
        is_mxfp8 = contract.quant_mode.value_or(_MQSMLA_QUANT_FP8) == _MQSMLA_QUANT_MXFP8
        row_bytes = _MQSMLA_PACKED_584_BYTES if is_mxfp8 else _MQSMLA_PACKED_608_BYTES
        qmode = "packed_kv_584" if is_mxfp8 else "packed_kv_608"
        scale_dt = "fp8_e8m0" if is_mxfp8 else "bf16"
        ori_kv = OperandPortSig.create(
            "ori_kv", "fp8_e4m3fn", "PA_BBND", False,
            (pages, page_size, _MQSMLA_KV_HEADS, row_bytes),
            qmode, (_MQSMLA_PACKED_GROUP,), scale_dt, (),
        )
        cmp_kv = replace(ori_kv, role="cmp_kv")
    q_port = _declared_abi_port("q", "bf16", (active_q, heads, head_dim))
    ori_bt = replace(_declared_abi_port("ori_block_table", "int32", (batch, pages)), quant_mode="none")
    cu_q = replace(_declared_abi_port("cu_seqlens_q", "int32", (batch + 1,)), quant_mode="none")
    seq_ori = replace(_declared_abi_port("seqused_ori_kv", "int32", (batch,)), quant_mode="none")
    sinks = _declared_abi_port("sinks", "fp32", (heads,))
    meta = replace(_declared_abi_port("metadata", "int32", (_MQSMLA_METADATA_ELEMS,)), quant_mode="none")
    operands: list[OperandPortSig] = [q_port, ori_kv]
    if compressed:
        operands.append(cmp_kv)
        if topk > 0:
            operands.append(replace(
                _declared_abi_port("cmp_sparse_indices", "int32", (active_q, _MQSMLA_KV_HEADS, topk)),
                quant_mode="none",
            ))
        operands.extend((
            ori_bt,
            replace(_declared_abi_port("cmp_block_table", "int32", (batch, pages)), quant_mode="none"),
            cu_q, seq_ori,
            replace(_declared_abi_port("seqused_cmp_kv", "int32", (batch,)), quant_mode="none"),
            sinks, meta,
        ))
    else:
        operands.extend((ori_bt, cu_q, seq_ori, sinks, meta))
    outputs: _AbiPorts = (_declared_abi_port("attn_out", "bf16", (active_q, heads, head_dim)),)
    return abi_id, motif, tuple(operands), outputs


def _kv_compress_abi_ports(
    op: OpSpec, hw: ResolvedHardwareEnv, graph: LogicalModelGraph, source: OperandPortSig,
) -> tuple[_AbiPorts, _AbiPorts]:
    rows = op.local_shape[0]
    cache = graph.checkpoint_quant.cache_state_abi
    block_size = op.execution.attention.kv_block_size.value_or(0) or cache.kv_block_size_tokens
    blocks = _kernels(op).num_blocks.value_or(0) or max(
        1, (max(rows, graph.context_tokens) + block_size - 1) // block_size,
    )
    kv_heads = op.ports.kv_ports[0].heads if op.ports.kv_ports else 1
    native_kind = _text(op.execution.lowering.native_kind)
    if native_kind in _SCATTER_ND_ALL_KINDS:
        width = (
            source.shape[-1]
            if len(source.shape) == _MIN_ROW_TENSOR_RANK
            or (len(source.shape) == _MAX_ROW_TENSOR_RANK and source.shape[1] == 1)
            else int(op.execution.memory.cache_row_bytes.value_or(0) // dtype_bytes(op.dtype))
        )
        index_dtype = "int64" if native_kind in _SCATTER_ND_STD_KINDS else "int32"
        destination = _declared_abi_port("var", op.dtype, (blocks, block_size, kv_heads, width))
        slots = _declared_abi_port("indices", index_dtype, (rows, _SCATTER_ND_COORD_WIDTH))
        return (destination, slots, _declared_abi_port("updates", op.dtype, (rows, width))), (destination,)
    if (
        op.family in {"cache_store", "kv_store", "kv_cache_write", "kv_compress_epilog"}
        and not op.ports.kv_ports
        and not op.execution.attention.direct_cache_write.value_or(False)
        and source.dtype == op.dtype == "bf16"
    ):
        width = int(op.execution.memory.cache_row_bytes.value_or(0) // dtype_bytes(op.dtype))
        destination = _declared_abi_port("key_cache", "bf16", (blocks, block_size, kv_heads, width))
        return (_declared_abi_port("key", "bf16", (rows, width)),), (destination,)
    width = (
        source.shape[-1]
        if len(source.shape) == _MIN_ROW_TENSOR_RANK
        or (len(source.shape) == _MAX_ROW_TENSOR_RANK and source.shape[1] == 1)
        else prod(source.shape[1:]) if len(source.shape) > _MIN_ROW_TENSOR_RANK
        else (
            int(_declared_cache_row_bytes(op) // dtype_bytes(source.dtype))
            if _declared_cache_row_bytes(op)
            else ceil(prod(source.shape) / rows) if source.shape and rows
            else max(1, prod(op.local_shape[1:]))
        )
    )
    min_row_bytes = _A5_KV_COMPRESS_MIN_ROW_BYTES if hw.soc_arch == "A5" else _A3_KV_COMPRESS_MIN_ROW_BYTES
    row_bytes = max(min_row_bytes, int(op.execution.memory.cache_row_bytes.value_or(0)))
    destination = replace(_declared_abi_port("cache", "uint8", (blocks, block_size, kv_heads, row_bytes)), quant_mode="none")
    slots = replace(_declared_abi_port("slot_mapping", "int32", (rows,)), quant_mode="none")
    return (destination, _declared_abi_port("x", source.dtype, (rows, width)), slots), (destination,)


def _mla_prolog_abi_ports(op: OpSpec, geometry: AttentionKernelSpec) -> tuple[_AbiPorts, _AbiPorts]:
    prolog = geometry.prolog.value
    attention = op.execution.attention
    tokens, hidden = geometry.query_tokens, prolog.hidden_size
    heads = attention.prepared_heads.value_or(geometry.num_q_heads)
    query_rank, latent_rank = prolog.q_lora_rank, prolog.kv_lora_rank
    nope, rope = prolog.qk_nope_head_dim, prolog.qk_rope_head_dim
    native = op.execution.lowering.native_call
    if native.present and native.value.inputs and native.value.outputs:
        return (
            tuple(_tensor_port(tensor, tensor.port.value, op.dtype) for tensor in native.value.inputs),
            tuple(_tensor_port(tensor, tensor.port.value, op.dtype) for tensor in native.value.outputs),
        )
    weight_dtype = _text(op.quant.weight_dtype, op.dtype)
    norm, cache = _text(op.quant.norm_parameter_dtype, "bf16"), _text(op.quant.kv_cache_dtype, "bf16")

    def projection(role: str, dtype: str, shape: tuple[int, ...], layout: str = "ND") -> OperandPortSig:
        port = _declared_abi_port(role, dtype, shape, layout)
        if port.dtype == "fp8_e4m3fn":
            rows, channels = shape if role == "token_x" else shape[::-1]
            return replace(
                port, quant_mode="mx_fp8", group_shape=(_MX_SCALE_DEFAULT_GROUP,), scale_dtype="fp8_e8m0",
                scale_shape=(rows, (channels + _PROLOG_MX_GROUP_ROUND) // _MX_SCALE_DEFAULT_GROUP),
            )
        if port.dtype == "int8":
            if role == "token_x":
                return replace(port, quant_mode="per_token_int8", scale_dtype="fp32", scale_shape=(tokens, 1))
            return replace(port, quant_mode="per_channel_int8", scale_dtype="fp32", scale_shape=(1, shape[-1]))
        return port

    inputs: _AbiPorts = (
        projection("token_x", geometry.query_dtype, (tokens, hidden)),
        projection("weight_dq", weight_dtype, (hidden, query_rank), "FRACTAL_NZ"),
        projection("weight_uq_qr", weight_dtype, (query_rank, heads * (nope + rope)), "FRACTAL_NZ"),
        _declared_abi_port("weight_uk", "bf16", (heads, nope, latent_rank)),
        projection("weight_dkv_kr", weight_dtype, (hidden, latent_rank + rope), "FRACTAL_NZ"),
        _declared_abi_port("rmsnorm_gamma_cq", norm, (query_rank,)),
        _declared_abi_port("rmsnorm_gamma_ckv", norm, (latent_rank,)),
    )
    if prolog.do_rope:
        inputs += tuple(_declared_abi_port(role, norm, (tokens, rope)) for role in ("rope_sin", "rope_cos"))
    if prolog.cache_mode == "packed_latent" and _abi_dtype(cache) == "fp8_e4m3fn":
        row_width = latent_rank + int(
            rope * dtype_bytes("bf16") + ceil(latent_rank / C8_MLA_SCALE_GROUP) * dtype_bytes(C8_MLA_SCALE_DTYPE)
        )
        inputs += (
            _declared_abi_port("kv_cache_ref", cache, (tokens, 1, row_width)),
            _declared_abi_port("kr_cache_ref", "bf16", (0,)),
        )
    else:
        inputs += (
            _declared_abi_port("kv_cache_ref", cache, (tokens, 1, latent_rank)),
            _declared_abi_port("kr_cache_ref", cache, (tokens, 1, rope)),
        )
    query_norm = _abi_dtype(_text(op.quant.query_dtype, "bf16"))
    mx = query_norm == "fp8_e4m3fn"
    outputs = (
        _declared_abi_port("query_out", norm, (tokens, heads, latent_rank)),
        _declared_abi_port("query_rope_out", norm, (tokens, heads, rope)),
        _declared_abi_port("query_norm_out", query_norm, (tokens, query_rank)),
        _declared_abi_port(
            "dequant_scale_q_norm_out", "fp8_e8m0" if mx else "fp32",
            (tokens, (query_rank + _PROLOG_MX_GROUP_ROUND) // _MX_SCALE_DEFAULT_GROUP) if mx else (tokens, 1),
        ),
    )
    return inputs, outputs


def _offload_abi_ports(op: OpSpec) -> tuple[str, str, _AbiPorts, _AbiPorts]:
    declaration = op.execution.memory.memfabric_call
    rows = op.local_shape[0] if op.local_shape else 1
    entries = declaration.value.entries.value_or(rows) if declaration.present else rows
    payload = _offload_payload_bytes(op)
    if entries <= 0 or payload <= 0:
        raise ModelingError(f"cache_offload_descriptor_geometry_invalid:{op.op_id}")
    dst = _declared_abi_port("dst", "uint8", (payload,))
    kernel_symbol = _text(op.execution.lowering.kernel)
    operands: tuple[tuple[str, str, tuple[int, ...]], ...]
    if kernel_symbol == _OFFLOAD_GATHER.symbol:
        motif, abi = "memfabric_entry_gather", _OFFLOAD_GATHER
        operands = (("ids", "int64", (entries,)), ("dst", "uint8", (payload,)), ("count", "uint32", (1,)))
    elif op.family == "kv_offload_exchange":
        motif, abi = "memfabric_kv_exchange", _OFFLOAD_EXCHANGE
        operands = (("metadata", "int64", (entries,)),)
    elif kernel_symbol in {_OFFLOAD_SPARSE_KV.symbol, _OFFLOAD_SPARSE_MOE.symbol, "MemFabricSparseCopy"}:
        motif = "memfabric_sparse_copy"
        abi = _OFFLOAD_SPARSE_KV if entries >= KV_COPY_MIN_ENTRIES else _OFFLOAD_SPARSE_MOE
        operands = (
            ("src_ptrs", "uint64", (entries,)), ("dst_ptrs", "uint64", (entries,)),
            ("lengths", "uint32", (entries,)), ("count", "uint32", (1,)),
        )
    else:
        motif, abi = "batch_block_transfer", _SWAP_BLOCKS
        operands = tuple((role, "int64", (entries,)) for role in ("src_ptrs", "dst_ptrs", "sizes"))
    return abi.symbol, motif, tuple(_declared_abi_port(*operand) for operand in operands), (dst,)


def _megamoe_query(
    query: AbiQueryKey, geometry: MoeTransportGeometry, quant: LayerQuantBinding, layer: LayerPlan,
) -> AbiQueryKey:
    if len(query.operands) != 2 or len(query.outputs) != 1:
        return query
    payload, weights = query.operands
    x = replace(payload, role="x", quant_mode="dense")
    top_k = geometry.top_k.value_or(layer.top_k)
    num_experts = layer.num_experts
    local_experts = num_experts // geometry.world_size.value_or(1)
    hidden, intermediate = geometry.width.value_or(x.shape[-1]), layer.moe_intermediate_size
    activation = {"silu": "swiglu", "situ": "situglu", "none": "swiglu"}.get(query.activation_kind, query.activation_kind)
    gate_width = intermediate if activation == "gelu" else 2 * intermediate
    weight_dtype = _abi_dtype(quant.ffn_routed_weight)
    if geometry.effective_enable_fused_mc2.value_or(0) == 1:
        int4 = weight_dtype == "int4"
        weights_and_scales = tuple(
            replace(
                _declared_abi_port(role, weight_dtype, (local_experts, cols, reduction), "FRACTAL_NZ"),
                quant_mode="w4a8_int" if int4 else "per_channel_int8", scale_dtype="fp32",
            )
            for role, cols, reduction in (("weight1", gate_width, hidden), ("weight2", hidden, intermediate))
        )
        scales = tuple(
            _declared_abi_port(role, "fp32", (local_experts, cols))
            for role, cols in (("scale1", gate_width), ("scale2", hidden))
        )
        biases = tuple(replace(port, role=role) for role, port in zip(("bias1", "bias2"), scales, strict=True)) if int4 else ()
        return replace(
            query, graph_motif="moe_mc2_frame", top_k=top_k, moe_expert_num=num_experts,
            activation_kind=activation,
            operands=(
                x, *weights_and_scales,
                replace(_declared_abi_port("expert_idx", "int32", (x.shape[0], top_k)), quant_mode="none"),
                *scales, *biases, replace(weights, role="probs", dtype="fp32", quant_mode="dense"),
            ),
            outputs=(replace(query.outputs[0], role="out"), _declared_abi_port("expert_token_nums", "int64", (local_experts,))),
        )
    mx_mode = {"fp4_e2m1": "mx_fp4", "fp8_e4m3fn": "mx_fp8", "fp8_e5m2": "mx_fp8"}.get(weight_dtype)
    layout = {"fp4_e2m1": "FRACTAL_NZ_C0_32", "fp8_e4m3fn": "FRACTAL_NZ"}.get(weight_dtype, "ND")
    expert_weights = tuple(
        _declared_abi_port(role, weight_dtype, (local_experts, n, k), layout)
        for role, n, k in (("weight1", gate_width, hidden), ("weight2", hidden, intermediate))
    )
    if mx_mode:
        expert_weights = tuple(
            replace(
                port, quant_mode=mx_mode, group_shape=(_MX_SCALE_DEFAULT_GROUP,), scale_dtype="fp8_e8m0",
                scale_shape=(*port.shape[:-1], (port.shape[-1] + _MX_PAIR_PACK_ROUND) // _MX_PAIR_PACK_STRIDE, 2),
            )
            for port in expert_weights
        )
    elif weight_dtype in {"int8", "int4"}:
        expert_weights = tuple(
            replace(
                port, shape=(port.shape[-1], port.shape[-2]), layout="FRACTAL_NZ",
                scale_dtype="fp32", scale_shape=(port.shape[-2],),
                quant_mode="w4a8_int" if weight_dtype == "int4" else "per_channel_int8",
            )
            for port in expert_weights
        )
    return replace(
        query, graph_motif="moe_mc2_frame", top_k=top_k, moe_expert_num=num_experts,
        activation_kind=activation,
        dispatch_quant_mode=_MC2_DISPATCH_QUANT_MX if mx_mode else _MC2_DISPATCH_QUANT_INT if weight_dtype in {"int8", "int4"} else 0,
        operands=(
            replace(_declared_abi_port("context", "int32", (1,)), quant_mode="none"), x,
            replace(_declared_abi_port("topk_ids", "int32", (x.shape[0], top_k)), quant_mode="none"),
            replace(weights, role="topk_weights", dtype="fp32", quant_mode="dense"), *expert_weights,
        ),
        outputs=(replace(query.outputs[0], role="y"), _declared_abi_port("expert_token_nums", "int32", (local_experts,))),
    )


def _bind_dispatch_ffn_bf16(
    op: OpSpec, query: AbiQueryKey | None, quant: LayerQuantBinding,
) -> ResolvedAbiCapability:
    call = op.execution.lowering.native_call.value
    geometry = op.execution.moe.megamoe_geometry.value
    level = op.execution.moe.fused_mc2_level.value_or(0)
    out_shape = (geometry.base.logical_rows.value, geometry.base.width.value)
    in_rows = query.operands[0].shape[0] if query is not None and query.operands and query.operands[0].shape else 0
    if (
        query is None or query.soc_arch != "A3" or query.rank_placement != "hccs_single_node"
        or not 1 < query.world_size <= _DISPATCH_FFN_BF16_MAX_WORLD_SIZE
        or query.world_size != geometry.base.world_size.value_or(0)
        or level != 1 or quant.ffn_routed_weight != "bf16" or quant.activation_dtype != "bf16"
        or len(query.operands) != 2 or len(query.outputs) != 1 or not (0 < in_rows <= out_shape[0])
        or (query.operands[0].dtype, query.operands[0].layout, query.operands[0].shape) != ("bf16", "ND", (in_rows, out_shape[1]))
        or (query.outputs[0].dtype, query.outputs[0].layout, query.outputs[0].shape) != ("bf16", "ND", out_shape)
        or query.operands[1].shape != (in_rows, geometry.base.top_k.value)
        or query.operands[1].dtype not in {"bf16", "fp32"}
        or geometry.shared_intermediate or geometry.base.use_active_mask.value_or(False)
        or not call.source.present
    ):
        raise ModelingError(f"dispatch_ffn_combine_bf16_ineligible_abi:{op.op_id}")
    source = call.source.value
    return ResolvedAbiCapability(
        DISPATCH_FFN_COMBINE_BF16, DISPATCH_FFN_COMBINE_BF16, True, EMPTY_SLOT,
        "ascend_custom_ops", "caller", Slot.of(0), fused_mc2_mode=level,
        abi_id=DISPATCH_FFN_COMBINE_BF16, abi_verification_basis="caller_unverified",
        upstream_source_ref=f"{source.repository}@{source.revision}:{source.path}",
        device_kernel_expansion=(DISPATCH_FFN_COMBINE_BF16_KERNEL,),
        l1_backend=resolve_l1_backend_kind("ascend_custom_ops"),
    )


def _vector_native_launch(backend_kind: str) -> cann_symbols.AbiLaunchPath:
    if backend_kind == cann_symbols.CANN_API_BACKEND:
        return cann_symbols.CANN_CALL_NAMESPACE
    if backend_kind == "triton":
        return "triton"
    if backend_kind == "torch_npu":
        return "torch_npu"
    return "ascend_custom_ops"


def _bind_vector_native_abi(query: AbiQueryKey, snapshot: CannAbiSnapshot, hw: ResolvedHardwareEnv) -> ResolvedAbiCapability:
    registry = resolve_abi_registry()
    admitted = frozenset(row.entry_id for row in snapshot.entries if query.abi_id in {row.abi_id, row.symbol_or_kernel})
    providers = frozenset(hw.runtime_env.value.installed_providers) if hw.runtime_env.present else frozenset()
    verdict = registry.verify(query, entry_ids=admitted, installed_providers=providers)
    row = next(
        (candidate for candidate in registry.lookup(query.abi_id, hw.soc_arch)
         if candidate.entry_id == verdict.matched_entry_id and candidate.entry_id in admitted),
        None,
    )
    if row is None or verdict.status != "admitted_shipping":
        raise ModelingError(f"vector_native_abi_unavailable:{query.abi_id}:{verdict.rejection_reason}")
    source = row.source_ref
    implementation = GROUPED_SITU_IMPLEMENTATION if row.symbol_or_kernel == _GROUPED_SITU_MX else "ssa_vector"
    return ResolvedAbiCapability(
        implementation, row.symbol_or_kernel, True, EMPTY_SLOT, _vector_native_launch(row.backend_kind), "caller", EMPTY_SLOT,
        upstream_source_ref=f"{source.repository}@{source.revision}:{source.relative_path}", abi_id=row.abi_id,
        abi_verification_basis=row.verification_basis(_release(snapshot)).value,
        device_kernel_expansion=row.device_kernel_expansion,
        l1_backend=resolve_l1_backend_kind(row.backend_kind, role=row.role, abi_id=row.abi_id, symbol=row.symbol_or_kernel),
        declared_launch_ports=row.launch_ports if implementation == "ssa_vector" else EMPTY_SLOT,
    )


def _quant_indexer_v2_abi_ports(
    op: OpSpec, graph: LogicalModelGraph, inputs: _AbiPorts, outputs: _AbiPorts, by_id: _RankOpsById,
) -> _AbiPorts:
    source = by_id.get(op.deps[0])
    if source is None:
        return inputs
    query, weights, key = inputs[:_QUANT_INDEXER_BASE_INPUTS]
    scales = source.quant.scale_shape.value_or(())
    cache = graph.checkpoint_quant.cache_state_abi
    # Candidate filtering supplies the optional INT32 block table alongside
    # the five operands in the probed signature.
    block_table_valid = len(inputs) == _QUANT_INDEXER_BASE_INPUTS or (
        op.execution.attention.index_candidate_filter.value_or(False)
        and (candidate := by_id.get(op.deps[-1])) is not None
        and candidate.family == "elementwise"
        and "candidate_lengths" in candidate.returns
        and inputs[-1].dtype == "int32" and len(inputs[-1].shape) == 2
        and inputs[-1].shape[0] == outputs[0].shape[0]
    )
    if (
        block_table_valid and (query.dtype, weights.dtype, key.dtype) == ("int8", "fp16", "int8")
        and cache.index_scale_dtype == Slot.of(DTypeCode.FP16)
        and source.quant.scale_format.text_or("") == "fp16"
        and query.shape and key.shape and scales == (*query.shape[:-1], 1)
    ):
        # CANN receives distinct descale views of the per-token INT8 query and cache.
        return (
            replace(query, role="q", quant_mode="per_token_int8", scale_dtype="fp16"),
            replace(key, role="k", quant_mode="per_token_int8", scale_dtype="fp16"),
            replace(weights, role="w", quant_mode="dense"),
            _declared_abi_port("q_descale", "fp16", query.shape[:-1]),
            _declared_abi_port("k_descale", "fp16", key.shape[:-1]),
        )
    return inputs


def _kv_rmsnorm_rope_cache_abi_ports(inputs: _AbiPorts) -> tuple[str, str, _AbiPorts, _AbiPorts]:
    kv, gamma, cos, sin, index, rope, latent = inputs
    bound_inputs = tuple(
        _declared_abi_port(port.role, port.dtype, port.shape) for port in (kv, gamma, cos, sin)
    ) + (
        replace(index, quant_mode="none"),
        _declared_abi_port(rope.role, rope.dtype, rope.shape),
        _declared_abi_port(latent.role, latent.dtype, latent.shape),
    )
    bound_outputs = (
        bound_inputs[-2], bound_inputs[-1],
        _declared_abi_port("k_rope", rope.dtype, cos.shape),
        _declared_abi_port("c_kv", latent.dtype, (*cos.shape[:-1], latent.shape[-1])),
    )
    return cann_symbols.KvRmsNormRopeCacheV2, "kv_rmsnorm_rope_cache", bound_inputs, bound_outputs


def _sparse_mla_prefill_abi_ports(
    op: OpSpec, snapshot: CannAbiSnapshot, graph: LogicalModelGraph, inputs: _AbiPorts, outputs: _AbiPorts,
) -> tuple[str, str, _AbiPorts, _AbiPorts]:
    # The caller aliases the latent cache as both K and V. Rotary and
    # lengths are optional arguments in the matrix's required-port ABI.
    if _kernels(op).paired_float_sfa.value_or(False):
        storage_dims = _typed_output_storage_shape(op)
        out_dims = _typed_output_port_shape(op) or (outputs[0].shape if outputs else ())
        if len(op.launch_shape) == _ATTN_3D_RANK and not op.ports.tensor_outputs:
            rows, heads, latent_width = op.launch_shape
        elif len(storage_dims) == _ATTN_3D_RANK:
            rows, heads, latent_width = storage_dims
        elif len(op.launch_shape) == _ATTN_3D_RANK:
            rows, heads, latent_width = op.launch_shape
        else:
            idx_geom = op.execution.attention.indexed_attention_geometry
            rows = (idx_geom.value.query_rows.value_or(0) if idx_geom.present else 0) or (out_dims[0] if out_dims else 0)
            heads = (
                (idx_geom.value.physical_heads.value_or(0) if idx_geom.present else 0)
                or op.execution.attention.heads.value_or(out_dims[1] if len(out_dims) >= _ATTN_3D_RANK else 0)
            )
            latent_width = op.execution.attention.kv_lora_rank.value_or(out_dims[-1] if len(out_dims) >= _ATTN_3D_RANK else 0)
        cache_rows = sum(q + history for q, history in _request_shapes(op))
        cache_dtype = graph.checkpoint_quant.cache_state_abi.main_kv_dtype.value
    else:
        rows, cache_rows, heads, _, latent_width = _typed_attention_geometry_tuple(op)
        if not cache_rows:
            cache_rows = sum(q + history for q, history in _request_shapes(op))
        cache_dtype = _text(op.quant.kv_cache_dtype, graph.checkpoint_quant.cache_state_abi.main_kv_dtype.value)
    indices = next((port for port in inputs if port.role == "sparse_indices"), None)
    if indices is None:
        int32 = tuple(port for port in inputs if port.dtype == "int32")
        if len(int32) == 1:
            indices = int32[0]
    if indices is None:
        raise ModelingError(f"sparse_attention_indices_required:{op.op_id}")
    cache_ports = {port.role: port for port in inputs}
    kv_shape = (cache_rows, 1, latent_width)
    bound_inputs = (
        _declared_abi_port("query", op.dtype, (rows, heads, latent_width)),
        _declared_abi_port("key", cache_dtype, cache_ports["key"].shape if "key" in cache_ports else kv_shape),
        _declared_abi_port("value", cache_dtype, cache_ports["value"].shape if "value" in cache_ports else kv_shape),
        replace(indices, role="sparse_indices", quant_mode="none"),
    )
    output = replace(outputs[0], role="attention_out")
    bound_outputs = (
        output,
        *(_declared_abi_port(role, "fp32", (rows, heads)) for role in ("softmax_max", "softmax_sum")),
    )
    motif = "sparse_mla_attention"
    symbols = {
        entry.symbol_or_kernel for entry in snapshot.entries
        if entry.graph_motif == motif and entry.symbol_or_kernel in snapshot.available_symbols
    }
    if len(symbols) != 1:
        raise ModelingError("sparse_prefill_signature_unavailable")
    abi_id, = symbols
    return abi_id, motif, bound_inputs, bound_outputs


def _gdn_prepare_abi_ports(op: OpSpec, inputs: _AbiPorts) -> _AbiPorts:
    # The stage signature uses the caller's Q/K/V views, which can share a producer.
    if views := op.ports.source_views:
        return tuple(_tensor_port(view, view.port.value, op.dtype) for view in views)
    if len(inputs) == _GDN_PREPARE_PORT_COUNT:
        tokens = op.local_shape[-2]
        heads = op.execution.attention.heads.value_or(op.local_shape[-_ATTN_3D_RANK])
        keys = _kernels(op).key_heads.value_or(heads)
        dk, dv = op.execution.recurrent.dk.value_or(0), op.execution.recurrent.dv.value_or(0)
        shapes = (
            (1, tokens, keys, dk), (1, tokens, keys, dk), (1, tokens, heads, dv),
            (1, tokens, heads), (1, tokens, heads),
        )
        return tuple(
            replace(port, role=role, shape=shape)
            for port, role, shape in zip(inputs, ("q", "k", "v", "gate", "beta"), shapes, strict=True)
        )
    return inputs


def _gdn_packed_prefill_abi_ports(
    op: OpSpec, graph: LogicalModelGraph, outputs: _AbiPorts,
) -> tuple[_AbiPorts, _AbiPorts, str]:
    kernels = _kernels(op)
    recurrent = kernels.recurrent.value if kernels.recurrent.present else None
    gdn = recurrent.gdn.value if recurrent is not None and recurrent.gdn.present else None
    if len(op.local_shape) == _ATTN_4D_RANK:
        tokens, heads, dk, dv = op.local_shape
    else:
        out_dims = _typed_output_port_shape(op) or (outputs[0].shape if outputs else ())
        tokens = sum(recurrent.lengths) if recurrent is not None and recurrent.lengths else (out_dims[0] if out_dims else 0)
        heads = gdn.hv if gdn is not None else (out_dims[1] if len(out_dims) >= _ATTN_3D_RANK else 0)
        dk = gdn.dk if gdn is not None else op.execution.recurrent.dk.value_or(0)
        dv = gdn.dv if gdn is not None else op.execution.recurrent.dv.value_or(out_dims[-1] if out_dims else 0)
    keys = kernels.key_heads.value_or(gdn.hk if gdn is not None else heads)
    sequences = len(kernels.lengths.value_or(recurrent.lengths if recurrent is not None else ()))
    gdn_state_shape = (sequences, heads, dv, dk)
    state_dtype = _text(
        op.quant.state_dtype,
        recurrent.state_dtype if recurrent is not None else graph.checkpoint_quant.cache_state_abi.mamba_ssm_state_dtype,
    )
    bound_inputs = (
        _declared_abi_port("query", op.dtype, (tokens, keys, dk)),
        _declared_abi_port("key", op.dtype, (tokens, keys, dk)),
        _declared_abi_port("value", op.dtype, (tokens, heads, dv)),
        _declared_abi_port("beta", _text(op.quant.beta_dtype, "bf16"), (tokens, heads)),
        _declared_abi_port("initial_state", state_dtype, gdn_state_shape),
        replace(_declared_abi_port("actual_seq_lengths", "int32", (sequences,)), quant_mode="none"),
    )
    bound_outputs = (
        _declared_abi_port("out", op.dtype, (tokens, heads, dv)),
        _declared_abi_port("final_state", state_dtype, gdn_state_shape),
    )
    return bound_inputs, bound_outputs, "chunk_gdn"


def _qsa_indexer_abi_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    query, key = inputs
    if len(op.local_shape) == _ATTN_3D_RANK:
        _, heads, head_dim = op.local_shape
    else:
        idx_spec = _kernels(op).sparse_indexer
        heads = idx_spec.value.index_heads if idx_spec.present else op.execution.attention.heads.value_or(0)
        head_dim = idx_spec.value.index_dim if idx_spec.present else op.execution.attention.head_dim.value_or(0)
    rows = query.shape[0]
    if prod(query.shape) == rows * heads * head_dim:
        # lightning_indexer_def.cpp:20-64 declares separate query,
        # key and head weights, followed by index and value outputs.
        bound_inputs = (
            _declared_abi_port("query", query.dtype, (rows, heads, head_dim)),
            replace(key, role="key", layout="ND", quant_mode="dense"),
            _declared_abi_port("weights", query.dtype, (rows, heads)),
        )
        shape = (rows, op.execution.attention.sel_topk.value_or(0))
        bound_outputs = (
            _declared_abi_port("sparse_indices", "int32", shape),
            _declared_abi_port("sparse_values", "fp32", shape),
        )
        return bound_inputs, bound_outputs
    return inputs, outputs


def _gbsa_metadata_abi_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    # The declaration call receives the block IDs and valid counts from
    # the caller's packed selection.
    call = op.execution.lowering.metadata_call
    if len(inputs[0].shape) == _ATTN_3D_RANK and call.present and (
        counts := next((view for view in call.value.inputs if view.port.value == "select_num_idx"), None)
    ) is not None:
        # MSA passes the per-head block IDs and the declared valid-count tensor.
        bound_inputs = (
            replace(inputs[0], role="sparse_block_idx", quant_mode="none"),
            replace(_tensor_port(counts, "sparse_block_count", "int32"), quant_mode="none"),
        )
    elif call.present and call.value.inputs:
        bound_inputs = tuple(replace(_tensor_port(view, view.port.value, "int32"), quant_mode="none") for view in call.value.inputs)
    elif call.present:
        rows = call.value.query_rows.value_or(inputs[0].shape[0])
        top_k = op.execution.attention.sel_topk.value_or(inputs[0].shape[-1])
        heads = op.ports.kv_ports[0].heads if op.ports.kv_ports else 1
        bound_inputs = tuple(
            replace(_declared_abi_port(role, "int32", shape), quant_mode="none")
            for role, shape in (("sparse_block_idx", (rows, top_k)), ("sparse_block_count", (heads, rows)))
        )
    else:
        bound_inputs = inputs
    return bound_inputs, (replace(outputs[0], role="metadata"),)


def _pool_key_indexer_abi_ports(op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts) -> tuple[_AbiPorts, _AbiPorts]:
    prepared, port_sig = inputs
    rows, heads, _ = prepared.shape
    query = replace(prepared, role="query", dtype=_abi_dtype(_kernels(op).score_dtype.text_or("")), quant_mode="dense")
    key = replace(port_sig, role="key", quant_mode="dense")
    weights = _declared_abi_port("weights", prepared.dtype, (rows, heads))
    return (query, key, weights), (replace(outputs[0], role="sparse_indices", dtype="int32"), *outputs[1:])
