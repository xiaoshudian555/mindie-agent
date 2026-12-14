# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared type aliases, domain constants, and typed contract accessors for hub lowering.

[Role] Provide Layer-5 lowering protocols, immutable constant tables, and typed IR unwrap helpers.
[Invariants] Pure read-only helpers with zero side effects and zero sibling lowering imports.
[Timeouts & Locks] Synchronous in-memory lookups with no locks.
[Side-Effect Policy] Read-only accessors over immutable IR records.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeGuard, TypeVar

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.hub.graph_rewrite import HC_NATIVE_ROLES
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.conservation import NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.hub_contracts import (
    AbiCapabilityResolver,
    CannAbiSnapshot,
    LayerQuantBinding,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.leaf_linkage import StorageFormat
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    FusedExpertTransportGeometry,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    MoeTransportGeometry,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.gqa_sparse_attention import (
    QSA_FIA_MASK_COPY_NATIVE_KIND,
    QSA_FIA_MASK_PREP_NATIVE_KIND,
    QSA_FIA_MASK_SCATTER_NATIVE_KIND,
)
from mindie_agent.sim.prediction.frontend.native_index_pool_semantics import (
    KEY_POOL_SYMBOL,
    POOL_KEY_INDEXER_SYMBOL,
    PREPARE_NONEMPTY_SYMBOL,
)
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import ABI_V3_NZ, ABI_V4_NZ
from mindie_agent.sim.prediction.operators.mla_prolog.prolog_physics import SCATTER_CACHE_ABI
from mindie_agent.sim.prediction.operators.triton import VECTOR_TRITON_KERNELS
from mindie_agent.sim.prediction.values.typed import LoweringValue
from mindie_agent.sim.schema.abi import (
    OPERAND_LAYOUTS,
    AbiQueryKey,
    OperandLayout,
    OperandPortSig,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.json_wire import literal_names
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.stack import ManifestBinding

_Edges = tuple[tuple[str, ...], tuple[str, ...]]
_Values = tuple[LoweringValue, ...]
_AbiPorts = tuple[OperandPortSig, ...]
_RankOpsById = Mapping[str, OpSpec]
_ValuesById = Mapping[str, _Values]
_RankValue = TypeVar("_RankValue")


class PlanAbiResolver(AbiCapabilityResolver, Protocol):
    def resolve_abi(
        self, *, logical_op: LogicalOpNode, hw: ResolvedHardwareEnv, cann_abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy, quant_binding: LayerQuantBinding, requested_layout: str,
        feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT, abi_query: Slot[AbiQueryKey] = EMPTY_SLOT,
        manifest_bindings: tuple[ManifestBinding, ...] = (),
    ) -> ResolvedAbiCapability: ...


_AGMM_KINDS: Final[frozenset[str]] = frozenset({"all_gather_matmul", "mc2_all_gather_matmul"})
_MC2_MATRIX_KINDS: Final[frozenset[str]] = _AGMM_KINDS | {"matmul_reduce_scatter", "mc2_matmul_reduce_scatter"}
_FLOPS_PER_MAC: Final[int] = 2
_MATRIX_SHAPE_RANK: Final[int] = 3
_MSD_W4A8_FLOP_MULTIPLIER: Final[int] = 2
_MIN_ROW_TENSOR_RANK: Final[int] = 2
_MAX_ROW_TENSOR_RANK: Final[int] = 3
_ATTN_3D_RANK: Final[int] = 3
_ATTN_4D_RANK: Final[int] = 4
_ATTN_5D_RANK: Final[int] = 5
_BITS_PER_BYTE: Final[int] = 8
_PURE_COPY_FAMILIES: Final[frozenset[str]] = frozenset({
    "copy", "slice", "tensor_copy", "contiguous_tensor_move",
    "tensor_materialization", "engram_rh2d", "transpose",
})

_EMPTY_KERNELS: Final[KernelExecutionDeclarations] = KernelExecutionDeclarations()
_EMPTY_OPERANDS: Final[OperandExecutionDeclaration] = OperandExecutionDeclaration()
_EMPTY_MATRIX: Final[MatrixExecutionDeclaration] = MatrixExecutionDeclaration()
_EMPTY_TRANSPORT: Final[TransportExecutionDeclaration] = TransportExecutionDeclaration()
_EMPTY_COLLECTIVE: Final[CollectiveExecutionDeclaration] = CollectiveExecutionDeclaration()
_EMPTY_VIEW: Final[AttentionTensorView] = AttentionTensorView()
_EMPTY_INDEX: Final[AttentionIndexGeometry] = AttentionIndexGeometry()
_EMPTY_MOE_GEOMETRY: Final[MoeTransportGeometry] = MoeTransportGeometry()
_EMPTY_FUSED_EXPERT_GEOMETRY: Final[FusedExpertTransportGeometry] = FusedExpertTransportGeometry()

_STORAGE_FORMATS: Final[frozenset[str]] = frozenset(literal_names(StorageFormat))
_COLLECTIVES: Final[frozenset[str]] = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv",
})
_COLLECTIVE_FAMILY_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "engram_broadcast": "broadcast",
    "tp_allreduce": "allreduce",
})
_VECTOR_FAMILY_ALIASES: Final[Mapping[str, str]] = MappingProxyType({
    "engram_ids": "elementwise",
    "engram_gather": "index_select",
    "engram_rh2d": "tensor_copy",
    "engram_apply": "activation",
    "transpose": "tensor_materialization",
})
_MOE_ROUTING_FAMILIES: Final[frozenset[str]] = frozenset({
    "routing", "moe_routing", "moe_gating_topk", "moe_gating_topk_hash",
    "moe_init_routing", "moe_group_list", "moe_unpermute_finalize",
})
_STANDALONE_ABI_DISPATCH_FAMILIES: Final[frozenset[str]] = _MOE_ROUTING_FAMILIES | {
    "attention_metadata", "reduce", "triangular_solve", "indexer_quant_cache",
    "gated_rmsnorm", "norm_gate", "rotary", "index_pool", *_COLLECTIVE_FAMILY_ALIASES,
}
_CONVOLUTIONS: Final[frozenset[str]] = frozenset({
    "causal_conv", "causal_conv1d", "causal_conv1d_fn", "causal_conv1d_update", "short_convolution", "conv1d",
})
_RECURRENT_FAMILIES: Final[frozenset[str]] = _CONVOLUTIONS | {
    "gdn", "linear_attention", "gdn_state", "gdn_output", "gdn_prepare", "kda", "recover_ssm",
    "recurrent", "recurrent_scan", "recurrent_local", "recurrent_output", "recurrent_vector",
}
_CACHE_VARIANTS: Final[Mapping[str, tuple[str, str]]] = MappingProxyType({
    "cache_store": ("scatter_pa_kv_cache", "gqa_kv"),
    "kv_store": ("scatter_pa_kv_cache", "gqa_kv"),
    "scatter_pa_kv_cache": ("scatter_pa_kv_cache", "gqa_kv"),
    "kv_cache_write": ("scatter_pa_kv_cache", "gqa_kv"),
    "kv_compress": ("scatter_pa_kv_cache", "gqa_kv"),
    "kv_compress_epilog": ("scatter_pa_kv_cache", "gqa_kv"),
    "token_commit": ("scatter_pa_kv_cache", "gqa_kv"),
    "conv_state_copy": ("conv_state_commit", "conv_state"),
    "indexer_slot_manage": ("index_cache_writer", "index_k"),
    "indexer_quant_cache": ("index_cache_writer", "index_k"),
    "kv_offload_d2h": ("sparse_kv_offload", "gqa_kv"),
    "kv_offload_h2d": ("sparse_kv_offload", "gqa_kv"),
    "kv_offload_exchange": ("sparse_kv_offload", "gqa_kv"),
    "cache_transfer": ("pd_kv_handoff_cast", "gqa_kv"),
})
_TRIANGULAR_SOLVE_ABIS: Final[frozenset[str]] = frozenset({
    "merge_16x16_to_64x64_inverse_kernel_kda", "merge_16x16_to_64x64_inverse_kernel",
    cann_symbols.TriangularSolve,
})
_INDEX_CACHE_DEFAULT_PAGE_SIZE: Final[int] = 128
_OFFLOAD_DIRECTIONS: Final[Mapping[str, Literal["d2h", "h2d"]]] = MappingProxyType({
    "kv_offload_d2h": "d2h",
    "kv_offload_h2d": "h2d",
    "kv_offload_exchange": "d2h",
})

_SCALE_OUTPUTS: Final[frozenset[str]] = frozenset({
    "activation_scales", "scale", "index_scales", "pertoken_scale", "per_token_scale", "mx_scale",
})
_MX_SCALE_DEFAULT_GROUP: Final[int] = 32
_MX_SCALE_PACK: Final[int] = 2
_MATRIX_KINDS: Final[frozenset[str]] = frozenset({
    "gemm", "matrix", "matmul", "grouped_gemm", "grouped_moe", "mx_quant_matrix",
})
_MLA_FAMILIES: Final[frozenset[str]] = frozenset({
    "mla", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla", "sharedkv",
})
_INDEXER_FAMILIES: Final[frozenset[str]] = frozenset({
    "sparse_indexer", "indexer", "lightning_indexer", "pooled_indexer",
})
_ROUTING_FAMILIES: Final[frozenset[str]] = frozenset({
    "routing", "moe_routing", "moe_gating_topk", "moe_gating_topk_hash", "moe_init_routing",
    "moe_group_list", "moe_unpermute_finalize", "mc2", "mc2_protocol", "moe_transport",
})
_OTHER_COLLECTIVES: Final[frozenset[str]] = frozenset({
    "collective", "collectives", "pp_p2p", "hccl_boundary", "hccl_local", "hccl_signal",
    *_COLLECTIVE_FAMILY_ALIASES,
})
_MESH_AXES: Final[frozenset[str]] = frozenset(literal_names(MeshAxisName))
_ROUTING_SIDE_ROLES: Final[frozenset[str]] = frozenset({
    "weights", "probs", "ids", "indices", "expert_idx", "inverse_indices", "expanded_row_idx",
})
_MATRIX_AUXILIARY_ROLES: Final[frozenset[str]] = _ROUTING_SIDE_ROLES | _SCALE_OUTPUTS | {"group_list", "bias"}
_NON_VECTOR_ROW_WIDTH_FAMILIES: Final[frozenset[str]] = frozenset({
    "attention", "mla", "mla_prolog", "paged_mla", "flash_mla", "mqsmla", "dsa_sparse_mla", "sharedkv",
    "indexer", "lightning_indexer", "sparse_indexer", "pooled_indexer", "key_pool",
    "recurrent_scan", "gdn", "kda",
})
_SPLIT_QKV_ROPE_SIMT: Final[str] = "split_qkv_rmsnorm_rope_simt_kernel"
_SPLIT_QKV_SHARED_ABI: Final[str] = "split_qkv_rmsnorm_mrope_kernel"
_SPLIT_QKV_SYMBOLS: Final[frozenset[str]] = frozenset({
    _SPLIT_QKV_SHARED_ABI, "split_qkv_rmsnorm_rope_kernel", _SPLIT_QKV_ROPE_SIMT,
})
_TRITON_ROTARY_ABIS: Final[frozenset[str]] = frozenset({
    "_triton_rope", "split_qkv_rmsnorm_rope_kernel", _SPLIT_QKV_ROPE_SIMT,
})
_SITU_MX: Final[str] = "_C_ascend.situ_mx_quant"
_GROUPED_SITU_MX: Final[str] = "_C_ascend.grouped_matmul_situ_quant_weight_nz"
_ATTN_RES_INPUTS: Final[tuple[str, ...]] = (
    "prefix_sum", "addend", "block_residual", "proj_weight", "norm_weight", "output_norm_weight",
)
_QSA_MASK_PREP_NATIVE_KIND: Final[str] = QSA_FIA_MASK_PREP_NATIVE_KIND
_QSA_MASK_SCATTER_NATIVE_KIND: Final[str] = QSA_FIA_MASK_SCATTER_NATIVE_KIND
_QSA_MASK_COPY_NATIVE_KIND: Final[str] = QSA_FIA_MASK_COPY_NATIVE_KIND
_POOL_KEY_INDEXER_SYMBOL: Final[str] = POOL_KEY_INDEXER_SYMBOL
_KEY_POOL_SYMBOL: Final[str] = KEY_POOL_SYMBOL
_PREPARE_NONEMPTY_SYMBOL: Final[str] = PREPARE_NONEMPTY_SYMBOL
_FOLD_INDEXER_CACHE_SYMBOL: Final[str] = "fold_indexer_cache_rows"
_SCATTER_CACHE_NATIVE_KIND: Final[str] = SCATTER_CACHE_ABI
_MLA_PROLOG_NATIVE_KINDS: Final[frozenset[str]] = frozenset({
    "MlaPrologV2", cann_symbols.MlaPrologV3,
    ABI_V3_NZ, ABI_V4_NZ, "MlaPrologV3", "MlaPrologV4",
})
_VECTOR_TRITON_IDS: Final[frozenset[str]] = frozenset(kernel.value for kernel in VECTOR_TRITON_KERNELS)
ROPE_PRECOMPUTE_SYMBOL: Final[str] = "precompute_rope_cos_sin_kernel"
_PAIRED_MLA_BUFFER_PREFIX: Final[str] = "paired_mla_pool:"
_WEIGHTED_NORMS: Final[frozenset[str]] = frozenset({"rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant"})
_PAIR_SHAPE_RANK: Final[int] = 2
_RECURRENT_ABIS_FAMILIES: Final[frozenset[str]] = frozenset({
    "recurrent_local", "triangular_solve", "recurrent_scan", "recurrent_output",
})
_SPLIT_QKV_ROPE_RECIPES: Final[frozenset[str]] = frozenset({
    "split_qkv_rmsnorm_mrope_fused", "split_qkv_rmsnorm_rope_fused",
})


def _kernels(op: OpSpec) -> KernelExecutionDeclarations:
    return op.execution.kernels.value_or(_EMPTY_KERNELS)


def _operands(op: OpSpec) -> OperandExecutionDeclaration:
    return op.execution.operands.value_or(_EMPTY_OPERANDS)


def _matrix_execution(op: OpSpec) -> MatrixExecutionDeclaration:
    return op.execution.matrix.value_or(_EMPTY_MATRIX)


def _transport(op: OpSpec) -> TransportExecutionDeclaration:
    return op.execution.transport.value_or(_EMPTY_TRANSPORT)


def _collective(op: OpSpec) -> CollectiveExecutionDeclaration:
    return _transport(op).collective.value_or(_EMPTY_COLLECTIVE)


def _axis(op: OpSpec) -> str:
    axis = op.sharding.group_axis if op.sharding.group_axis.present else op.sharding.comm_axis
    return axis.value.value if axis.present else ""


def _text(slot: Slot[str | DTypeCode | AxisName | SymbolName | PortName | NodeId], default: str = "") -> str:
    if not slot.present:
        return default
    value = slot.value
    return value if isinstance(value, str) else value.value


def _native_view_kind(op: OpSpec) -> str:
    native = op.execution.lowering.native_implementation
    if native.present and (
        native.value.implementation.value_or("") == "TransposeBatchMatMul"
        or "TransposeBatchMatMul" in native.value.native_kinds
    ):
        return "transpose_batchmatmul"
    return op.ports.native_tensor_view.value.port.value if op.ports.native_tensor_view.present else ""


def _attention_geometry(op: OpSpec) -> Slot[AttentionKernelSpec]:
    contract = op.execution.attention.attention_contract
    return Slot.of(contract.value.geometry) if contract.present else EMPTY_SLOT


def _is_storage_format(value: str) -> TypeGuard[StorageFormat]:
    return value in _STORAGE_FORMATS


def _is_operand_layout(value: str) -> TypeGuard[OperandLayout]:
    return value in OPERAND_LAYOUTS


def _is_mesh_axis(value: str) -> TypeGuard[MeshAxisName]:
    return value in _MESH_AXES


def _storage_format(name: str) -> StorageFormat:
    normalized = name.upper()
    if normalized.startswith("FRACTAL_NZ"):
        return "NZ"
    return normalized if _is_storage_format(normalized) else "ND"


def _is_matrix(kind: str, op: OpSpec) -> bool:
    return (
        op.execution.lowering.program_kind.text_or("") == "matmul"
        or kind in _MATRIX_KINDS | _MC2_MATRIX_KINDS
        or kind.endswith("_projection")
    )


def _is_vision_op(op: OpSpec) -> bool:
    return op.op_id.rsplit(":", 1)[-1].startswith("vision.")


def _is_vision_attention(op: OpSpec) -> bool:
    return op.family == "attention_qk" and bool(op.execution.attention.attention_seq_lens)


def _is_attn_res(op: OpSpec) -> bool:
    hc = _kernels(op).hyper_connection
    return (
        (hc.present and hc.value.attn_res.present)
        or _text(op.execution.lowering.native_kind) == "AttnResFwd"
    )


def _is_paired_mla_pool_anchor(op: OpSpec) -> bool:
    return (
        op.family == "barrier"
        and op.ports.alias_of.present
        and bool(op.ports.tensor_outputs)
        and op.ports.tensor_outputs[0].port.value == "pool"
    )


def _is_route_pack_op(op: OpSpec) -> bool:
    return op.family == "routing" and (
        op.ports.topk_ids_producer.present
        and not _is_router_weight_gather(op)
        or op.execution.moe.moe_init_routing.present
        or op.quant.packed_layout.text_or("") == "expert_grouped"
    )


def _is_router_weight_gather(op: OpSpec) -> bool:
    return (
        op.family == "routing"
        and op.ports.topk_ids_producer.present
        and not op.ports.payload_producer.present
        and not op.execution.moe.moe_init_routing.present
        and op.returns == ("weights", "ids")
    )


def _is_route_unpack_op(op: OpSpec) -> bool:
    return (
        op.family == "routing"
        and (
            "moe_weighted_unpermute" in op.execution.fusion.semantic_effects
            or (_operands(op).inverse_index_producer.present and not _is_moe_combine_unorder(op))
        )
    )


def _is_moe_receive_reorder(op: OpSpec) -> bool:
    return (
        op.family == "routing"
        and len(op.ports.tensor_inputs) == 1
        and op.ports.tensor_inputs[0].port.value == "expert_ids"
    )


def _is_moe_combine_unorder(op: OpSpec) -> bool:
    if op.family != "routing":
        return False
    if any(binding.port.value == "inverse_reorder_map" for binding in op.ports.input_bindings.value_or(())):
        return True
    return (
        op.ports.payload_producer.present
        and not op.ports.topk_ids_producer.present
        and not _is_moe_receive_reorder(op)
        and "moe_weighted_unpermute" not in op.execution.fusion.semantic_effects
        and _operands(op).inverse_index_dtype.present
    )


def _is_swiglu_quantize(op: OpSpec) -> bool:
    return op.family == "quantize" and "swiglu" in op.execution.fusion.member_recipes


def _is_dynamic_quantize(op: OpSpec) -> bool:
    if op.family in {"rmsnorm_quant", "add_rmsnorm_quant"}:
        return True
    if op.family != "quantize":
        return False
    if _is_swiglu_quantize(op) or "situ" in op.execution.fusion.member_recipes:
        return False
    return (
        "activation_scales" in op.returns
        or op.ports.primary_output == Slot.of(PortName("payload"))
        or op.quant.activation_scale_format.present
    )


def _is_draft_context_query_ready(op: OpSpec) -> bool:
    return (
        op.family == "barrier"
        and op.phase.startswith("draft")
        and len(op.local_shape) == _PAIR_SHAPE_RANK
        and op.local_shape[1] == 0
    )


def _is_short_convolution(op: OpSpec) -> bool:
    if op.family in _CONVOLUTIONS:
        return True
    if op.execution.recurrent.state_contract.present:
        return False
    recurrent_kernel = _kernels(op).recurrent
    return (
        recurrent_kernel.present
        and recurrent_kernel.value.causal_conv.present
    )


def _is_split_qkv_rope(op: OpSpec) -> bool:
    native_kind = _text(op.execution.lowering.native_kind)
    if native_kind in _SPLIT_QKV_SYMBOLS:
        return True
    native_impl = op.execution.lowering.native_implementation
    if native_impl.present and native_impl.value.abi_id.value_or("") in _SPLIT_QKV_SYMBOLS:
        return True
    boundary = op.execution.fusion.fusion_boundary
    if boundary.present and boundary.value.implementation.text_or("") in _SPLIT_QKV_ROPE_RECIPES:
        return True
    return any(kind.value in _SPLIT_QKV_SYMBOLS for kind in op.execution.lowering.native_kinds)


def _is_draft_context_rope(op: OpSpec) -> bool:
    return op.phase.startswith("draft") and op.family == "rotary" and len(op.local_shape) == 1


def _is_sparse_index_remap(op: OpSpec) -> bool:
    return op.execution.lowering.kernel == Slot.of(SymbolName("_remap_sort"))


def _is_sp_right_pad(op: OpSpec) -> bool:
    return op.family == "pad" and op.ports.materialization_reason.text_or("") == "right_padding_then_shard_view"


def _is_pcp_index_gather(op: OpSpec, by_id: _RankOpsById) -> bool:
    if op.family != "allgather" or op.sharding.group_axis != Slot.of(AxisName("pcp")):
        return False
    if not op.deps:
        return False
    producer = by_id.get(op.deps[0])
    if producer is None:
        return False
    return (
        producer.family == "indexer_quant_cache"
        or producer.execution.attention.cache_kind.text_or("") in {"index_store", "index_scale_store"}
        or (producer.family == "kv_cache_write" and not producer.ports.kv_ports)
    )


def _is_dcp_query_allgather(op: OpSpec) -> bool:
    return (
        op.family == "allgather"
        and op.sharding.group_axis == Slot.of(AxisName("dcp_tp"))
        and op.sharding.comm_axis == Slot.of(AxisName("dcp"))
    )


def _is_router_topk_stage(op: OpSpec) -> bool:
    return (
        op.family == "topk"
        and op.execution.lowering.semantic_family.text_or("") == "topk"
    )


def _is_ep_combine_op(op: OpSpec) -> bool:
    if op.quant.combine_dtype.present:
        return True
    if op.sharding.peer_traffic.present and op.sharding.peer_traffic.value.direction == "transpose":
        return True
    phase = _transport(op).mc2_phase
    return phase.present and phase.value.kind.text_or("") == "combine"


def _is_hc_native_op(op: OpSpec) -> bool:
    return op.execution.pointwise.hc_role.text_or("") in HC_NATIVE_ROLES


def _abi_dtype(dtype: str) -> str:
    dtype = canonical_format(dtype.lower())
    return {
        "fp8_e4m3": "fp8_e4m3fn", "mxfp8": "fp8_e4m3fn",
        "mxfp8_e4m3": "fp8_e4m3fn", "mxfp4": "fp4_e2m1", "fp4": "fp4_e2m1",
        "e8m0": "fp8_e8m0",
    }.get(dtype, dtype)


def _declared_abi_layout(layout: str) -> OperandLayout:
    if not _is_operand_layout(layout):
        raise ModelingError(f"operand_layout_unknown:{layout}")
    return layout


def _declared_abi_port(role: str, dtype: str, shape: tuple[int, ...], layout: str = "ND") -> OperandPortSig:
    return OperandPortSig.create(role, _abi_dtype(dtype), _declared_abi_layout(layout), False, shape, "dense", (), "none", ())


def _layout_shape(layout: Slot[TensorLayoutDeclaration]) -> tuple[int, ...]:
    return layout.value.shape.value_or(()) if layout.present else ()


def _request_shapes(op: OpSpec) -> tuple[tuple[int, int], ...]:
    return tuple((request.shape[0], request.shape[1]) for request in op.ports.request_shapes if len(request.shape) >= 2)


def _tensor_port(tensor: TensorGeometry, role: str, dtype: str) -> OperandPortSig:
    layout = tensor.layout.value.format if tensor.layout.present else ""
    return _declared_abi_port(role, _text(tensor.dtype, dtype), tensor.shape.value_or(()), layout or "ND")


def _native_tensor_port(tensor: TensorGeometry, dtype: str) -> OperandPortSig:
    port = _tensor_port(tensor, tensor.port.value, dtype)
    if port.dtype in {"int32", "int64"} and port.role in {"slots", "slot_mapping", "query_ends"}:
        return replace(port, quant_mode="none")
    return port


def _same_rank_value(left: _RankValue, right: _RankValue) -> bool:
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and isinstance(right, float):
        return left.hex() == right.hex()
    return left == right


def _same_rank_operator(left: OpSpec, right: OpSpec) -> bool:
    if left is right:
        return True
    # Structural identity check for replica template dedup over typed IR contracts.
    return (
        left.op_id == right.op_id and left.family == right.family and left.phase == right.phase
        and left.stage == right.stage and left.layer == right.layer and left.semantic_shape == right.semantic_shape
        and left.local_shape == right.local_shape and left.padded_shape == right.padded_shape
        and left.launch_shape == right.launch_shape
        and _same_rank_value(left.link_bytes, right.link_bytes) and left.link_scope == right.link_scope
        and left.deps == right.deps and left.coverage == right.coverage
        and left.notes == right.notes and left.dtype == right.dtype and left.layout == right.layout
        and left.returns == right.returns and left.stream == right.stream and left.matrix_flops == right.matrix_flops
        and left.matrix_flops_typed == right.matrix_flops_typed
        and left.source_boundary == right.source_boundary and left.port_precision_reqs == right.port_precision_reqs
        and left.precision_abi == right.precision_abi and left.kernel_binding == right.kernel_binding
        and left.kv_pointwise_kind == right.kv_pointwise_kind and left.speculative_role == right.speculative_role
        and left.semantics == right.semantics and left.capture == right.capture
        and left.ports == right.ports and left.quant == right.quant
        and left.sharding == right.sharding and left.execution == right.execution
    )
