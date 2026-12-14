# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Leaf kernel spec projection and Triton profile binding for hub lowering.

[Role] Project lowered OpSpec and resolved ABI capabilities onto LeafKernelSpec variants and Triton profiles.
[Invariants] Routes leaf kernel specs via typed IR contracts and resolved ABI symbols, keeping legacy vector-norm recipe hooks isolated.
[Timeouts & Locks] Synchronous in-memory projections with no locks.
[Side-Effect Policy] Returns immutable LeafKernelSpec and PhysicalKernelOp records.
"""
from __future__ import annotations

from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.bindings import (
    ResolvedAbiCapability,
    RuntimeEnvSemantics,
    parse_dtype_code,
    parse_optional_dtype_code,
)
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract
from mindie_agent.sim.ir.leaf_specs import (
    ROTARY_PARTIAL_ABI,
    ROTARY_PRECOMPUTE_ABI,
    AttentionKernelSpec,
    CacheCommitKernelSpec,
    LeafKernelSpec,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    RecurrentKernelSpec,
    SparseIndexerKernelSpec,
    SpecializedVectorAbi,
    VectorNormKernelSpec,
    VectorNormVariant,
    resolve_vector_norm_variant,
)
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.op_extended_contracts import Mc2MatrixDeclaration, TritonLaunchDeclaration
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import (
    FUSED_MOE_IMPLEMENTATIONS,
    HcclCommGroup,
    PhysicalKernelOp,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.shared_expert_builders import swiglu_boundary
from mindie_agent.sim.prediction.operators.grouped_moe.leaf import (
    DEQUANT_SWIGLU_IMPLEMENTATIONS,
    GROUPED_SITU_IMPLEMENTATION,
    GROUPED_SWIGLU_IMPLEMENTATIONS,
)
from mindie_agent.sim.prediction.operators.mla.leaf import PCP_SPARSE_PREFILL
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import (
    FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS,
)
from mindie_agent.sim.prediction.operators.rotary.common import ROTARY_MUL_ABI
from mindie_agent.sim.prediction.operators.triton import ALL_TRITON_IMPLEMENTATION_IDS
from mindie_agent.sim.prediction.operators.triton.profiles import (
    TritonLaunchGeometry,
    triton_program_for_op,
)
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec, operator_choice
from mindie_agent.sim.schema.workload import RequestView

from .geometry import (
    _declared_cache_write_bytes,
    _rotary_params,
    _scale_kind,
    _typed_input_port_shape,
    _typed_output_storage_shape,
    _typed_rows_width,
)
from .semantics import _semantic_kind
from .specs_domain import (
    _DIFFUSION_FAMILIES,
    _HYPER_FAMILY_VARIANTS,
    _collective_spec,
    _diffusion_spec,
    _hyper_conn_spec,
    _moe_dispatch_spec,
    _moe_routing_spec,
    _recurrent_spec,
    _uniform_moe_routing,
)
from .specs_matrix_attn import (
    _attention_spec,
    _index_quant_cache_spec,
    _matrix_spec,
    _routing_link,
    _sparse_indexer_spec,
    _speculative_link,
)
from .types import (
    _AGMM_KINDS,
    _CACHE_VARIANTS,
    _COLLECTIVE_FAMILY_ALIASES,
    _COLLECTIVES,
    _MC2_MATRIX_KINDS,
    _MOE_ROUTING_FAMILIES,
    _OTHER_COLLECTIVES,
    _QSA_MASK_PREP_NATIVE_KIND,
    _QSA_MASK_SCATTER_NATIVE_KIND,
    _RECURRENT_FAMILIES,
    _SCALE_OUTPUTS,
    _SPLIT_QKV_SYMBOLS,
    _STANDALONE_ABI_DISPATCH_FAMILIES,
    _TRIANGULAR_SOLVE_ABIS,
    _TRITON_ROTARY_ABIS,
    _VECTOR_FAMILY_ALIASES,
    _VECTOR_TRITON_IDS,
    _axis,
    _is_draft_context_rope,
    _is_dynamic_quantize,
    _is_matrix,
    _is_moe_combine_unorder,
    _is_moe_receive_reorder,
    _is_router_topk_stage,
    _is_router_weight_gather,
    _is_short_convolution,
    _is_sp_right_pad,
    _is_sparse_index_remap,
    _is_split_qkv_rope,
    _is_swiglu_quantize,
    _is_vision_attention,
    _kernels,
    _RankOpsById,
    _text,
    _transport,
    _Values,
    _ValuesById,
)

_MIN_ROTARY_3D_RANK: Final[int] = 3
_ENGRAM_REQ_INDEX_KERNEL: Final[str] = "_engram_req_index_kernel"
_PLE_NGRAM_IDS_KERNEL: Final[str] = "_ple_ngram_ids_kernel"
_PLE_GATE_KERNEL: Final[str] = "_ple_gate_kernel"
_QK_GLOBAL_NORM_ROPE_KERNEL: Final[str] = "_apply_global_rmsnorm_kernel"
_GDN_PREPARE_NATIVE_KINDS: Final[frozenset[str]] = frozenset({
    "fused_qkvzba_split_reshape_cat", "fused_gdn_prepare_kernel",
})


def _kernel_spec(
    op: OpSpec, graph: LogicalModelGraph,
    binding: ResolvedAbiCapability, outputs: _Values,
    case: Slot[Case] = EMPTY_SLOT, requests: tuple[RequestView, ...] = (), *,
    feature_plan: Slot[ResolvedFeaturePlan] = EMPTY_SLOT,
    comm_group: Slot[HcclCommGroup] = EMPTY_SLOT, runtime_env: Slot[RuntimeEnvSemantics] = EMPTY_SLOT,
    layer: Slot[LayerPlan] = EMPTY_SLOT, inputs: _Values = (),
    rotary_coefficient_dtype: str = "fp32",
    values: _ValuesById = MappingProxyType({}),
    vector: Slot[VectorSemantics] = EMPTY_SLOT,
    by_id: _RankOpsById = MappingProxyType({}),
) -> LeafKernelSpec:
    """[Cohesive-Pipeline] Select and bind the kernel-specific physical geometry."""
    family = "sparse_index_remap" if _is_sparse_index_remap(op) else _semantic_kind(op)
    if (
        family == "megamoe"
        and binding.implementation_id.removeprefix(cann_symbols.CANN_ENTRY_PREFIX) not in FUSED_MOE_IMPLEMENTATIONS
    ):
        raise ModelingError(f"megamoe_compute_abi_required:{op.op_id}:{binding.implementation_id}")
    if (
        swiglu_boundary(op).text_or() == "grouped_epilogue"
        and binding.implementation_id not in GROUPED_SWIGLU_IMPLEMENTATIONS | {GROUPED_SITU_IMPLEMENTATION}
    ):
        raise ModelingError(f"grouped_swiglu_epilogue_abi_required:{op.op_id}:{binding.implementation_id}")
    if _is_router_weight_gather(op):
        family = "gather_d"
    elif _is_router_topk_stage(op):
        family = "topk"
    cache = graph.checkpoint_quant.cache_state_abi
    spec = _speculative_link(op, graph, family, feature_plan)
    routing = _routing_link(
        op, graph.parallel, spec,
        grouped_matrix=family in {"grouped_gemm", "grouped_moe", "dequant_swiglu_quant"},
    )
    if family == "megamoe" and not routing.present:
        routing = next(
            (realized for member in op.contraction_members
             if (realized := _routing_link(member, graph.parallel, spec, grouped_matrix=True)).present),
            EMPTY_SLOT,
        )
    if family == "megamoe" and not routing.present:
        geometry = op.execution.moe.megamoe_geometry.value
        counts = op.sharding.group_rows
        peers = geometry.base.world_size.value
        tokens, top_k = geometry.base.logical_rows.value, geometry.base.top_k.value
        if not counts:
            counts = next(
                (expert_rows for member in op.contraction_members
                 if member.execution.moe.expert_slot_weight_kind == Slot.of("gate_up")
                 and (expert_rows := member.execution.lowering.matrix_group_rows or member.sharding.group_rows)),
                (),
            )
        if not counts and layer.present:
            banks = layer.value.num_experts // peers
            per_bank, extra_banks = divmod(round(geometry.routed_rows), banks)
            counts = tuple(per_bank + (index < extra_banks) for index in range(banks))
        received = sum(counts)
        mean = tokens * top_k
        maximum = max(mean, received)
        # Probability routing already prices the fused frame on a representative
        # rank. Reuse its rounded expert counts and declared peer traffic.
        routing = Slot.of(RoutingRealizationContract(
            contract_id=f"{op.op_id}:probability_moments",
            routing_policy="balanced" if maximum == mean else "skewed",
            ep_world_size=peers, num_logical_experts=len(counts) * peers,
            num_physical_experts=len(counts) * peers, redundant_slots=0, top_k=top_k,
            global_routed_tokens=mean * peers, local_input_tokens=tokens, local_received_tokens=received,
            per_expert_token_counts=counts, active_experts_per_rank=sum(count > 0 for count in counts),
            mean_rank_received_tokens=mean, max_rank_received_tokens=maximum,
            straggler_skew_ratio=maximum / mean if mean else 1.0,
            straggler_rank_token_counts=counts if received == maximum else (),
            valid_tokens=tokens * peers, is_draft_layer=op.phase.startswith("draft"),
            verify_width=spec.value.verify_width if spec.present else 1, speculative=spec,
        ))
    dtype = op.dtype or _text(op.quant.comm_dtype) or (outputs[0]["dtype"] if outputs else "")
    if not dtype:
        raise ModelingError(f"kernel_tensor_dtype_required:{op.op_id}")
    rows, width = _typed_rows_width(op, family, outputs)
    output_dtype = outputs[0]["dtype"] if outputs else op.quant.output_format.text_or(dtype)
    diffusion = feature_plan.value.diffusion if feature_plan.present else EMPTY_SLOT
    implementation = binding.implementation_id
    declarations = _kernels(op)
    if (
        vector.present
        and not declarations.hyper_connection.present
        and not declarations.compression_pool.present
        and not declarations.candidate_merge.present
        and not declarations.dcp_lse_merge.present
        and not _is_matrix(family, op)
        and family not in _MOE_ROUTING_FAMILIES
        and implementation not in _VECTOR_TRITON_IDS
    ):
        return VectorNormKernelSpec(
            variant="ssa", rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype), vector_terms=vector,
        )
    if family in {"attention_metadata", "reduce"}:
        return _metadata_or_reduction_spec(op, family, binding, inputs, outputs)
    if declarations.compression_pool.present:
        pool = declarations.compression_pool.value
        if family == "index_pool" and outputs and len(outputs[0]["logical_shape"]) == 2:
            output_rows, columns = outputs[0]["logical_shape"]
            pool = replace(pool, completed_rows=output_rows, width=columns)
        return VectorNormKernelSpec(
            variant="index_pool" if family == "index_pool" else "compression_pool",
            rows=pool.completed_rows, width=pool.width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
            compression_pool=Slot.of(pool),
        )
    if declarations.candidate_merge.present:
        merge = declarations.candidate_merge.value
        candidate_input = next((value["logical_shape"] for value in inputs if len(value["logical_shape"]) == 4), ())
        if candidate_input:
            peers, tile_rows, top_k, _ = candidate_input
            merge = replace(merge, peers=peers, tile_rows=tile_rows, top_k=top_k)
        if binding.aclnn_symbol == "_merge_candidates":
            merge = replace(merge, route="presorted_merge")
        elif binding.aclnn_symbol == "_unpack_candidates":
            merge = replace(
                merge, route="full_sort",
                sort_casts=any(kind.value == "Cast" for kind in op.execution.lowering.native_kinds),
            )
        return VectorNormKernelSpec(
            variant="topk_sort", rows=merge.tile_rows, width=merge.top_k,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
            candidate_merge=Slot.of(merge),
        )
    if implementation in _VECTOR_TRITON_IDS:
        return VectorNormKernelSpec(
            variant="triton", rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
            speculative=spec,
        )
    if _is_moe_receive_reorder(op) or _is_moe_combine_unorder(op):
        return VectorNormKernelSpec(
            variant="token_permute" if _is_moe_receive_reorder(op) else "token_unpermute",
            rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if implementation in DEQUANT_SWIGLU_IMPLEMENTATIONS:
        return _matrix_spec(op, dtype, routing, "dequant_swiglu_quant")
    if implementation in GROUPED_SWIGLU_IMPLEMENTATIONS or implementation == GROUPED_SITU_IMPLEMENTATION:
        return _matrix_spec(op, dtype, routing, "grouped_moe")
    if implementation in FLOAT_SPARSE_ATTENTION_IMPLEMENTATIONS:
        family = "dsa_sparse_mla"
    elif implementation == "ScatterPaCache" and family not in _CACHE_VARIANTS:
        family = "cache_store"
    if _is_vision_attention(op):
        tokens, _, heads, head_dim = op.local_shape
        sequences = tuple((length, length) for length in op.execution.attention.attention_seq_lens)
        return AttentionKernelSpec(
            variant="gqa_prefill", phase="prefill", batch_size=len(sequences),
            query_tokens=tokens, num_q_heads=heads, num_kv_heads=heads,
            head_dim=head_dim, v_head_dim=head_dim, sequences=sequences,
            causal=False, kv_layout="ND", kv_dtype=parse_dtype_code(dtype),
            query_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if family == "megamoe":
        return _moe_dispatch_spec(op, binding, family, routing, dtype, output_dtype, rows, width, layer)
    if family in _MC2_MATRIX_KINDS:
        m, n, k = op.local_shape
        contract = _transport(op).mc2_contract.value_or(Mc2MatrixDeclaration())
        gather = family in _AGMM_KINDS
        return MoeDispatchKernelSpec(
            variant="mc2_all_gather_matmul" if gather else "mc2_matmul_reduce_scatter",
            stage="mc2_gemm", tokens=contract.tokens_local.value_or(m) if gather else m,
            hidden_size=k if gather else n, dtype=parse_dtype_code(dtype),
            dispatch_dtype=parse_dtype_code(op.quant.input_format.text_or(dtype)),
            combine_dtype=parse_dtype_code(output_dtype),
            internal_chunks=contract.internal_chunks.value_or(1),
            independent_buffers=contract.independent_buffers.value_or(False),
        )
    if op.execution.lowering.program_kind.text_or("") == "matmul" or family in {
        "matrix", "grouped_gemm", "grouped_moe", "mx_quant_matrix", "dequant_swiglu_quant",
    }:
        return _matrix_spec(op, dtype, routing, family)
    if family in {"native_fusion", "mla", "mla_prolog"} and (
        "mla_prolog" in binding.implementation_id or "mlaprolog" in binding.aclnn_symbol.lower()
    ):
        family = "mla_prolog"
    if (
        binding.aclnn_symbol in {"RmsNormRopeConcatFused", cann_symbols.NormRopeConcat}
        or binding.abi_id == "RmsNormRopeConcatFused" or implementation == "mindie_sd_norm_rope_concat"
    ):
        return _diffusion_spec(op, "norm_rope_concat", dtype, output_dtype, rows, width, diffusion)
    if family in _DIFFUSION_FAMILIES or (op.phase == "denoise_step" and declarations.sparse_keep_blocks.present):
        return _diffusion_spec(op, family, dtype, output_dtype, rows, width, diffusion)
    if family in {"attention", "qf", "mla", "mla_prolog", "paged_mla", "sharedkv", "flash_mla", "mqsmla", "dsa_sparse_mla"}:
        if binding.implementation_id == PCP_SPARSE_PREFILL and not declarations.pcp_sparse_prefill.value_or(False):
            family = "dsa_sparse_mla"
        return _attention_spec(op, cache, graph.parallel, spec, family, layer, binding.implementation_id)
    if family in _CACHE_VARIANTS:
        variant, plane = _CACHE_VARIANTS[family]
        cache_dtype = (
            (cache.prefill_kv_handoff_dtype.value if cache.prefill_kv_handoff_dtype.present else None)
            if graph.role == "pd_prefill" else None
        )
        if (
            family == "indexer_quant_cache"
            or (op.execution.attention.packed_cache.present and op.execution.attention.kv_plane_count == Slot.of(1))
            or binding.aclnn_symbol == "_write_mxfp4_indexer_cache_kernel"
        ):
            return _index_quant_cache_spec(op, binding, inputs, outputs, spec)
        if implementation == "ScatterPaCache":
            dtype = op.quant.input_format.text_or(dtype)
            output_dtype = _text(op.quant.kv_cache_dtype, output_dtype)
            shape = next(
                (tuple(value["logical_shape"]) for value in inputs
                 if value.get("consumer_field", value["output"]) in {"x", "key", "updates"}),
                op.local_shape,
            )
            rows = declarations.write_rows.value_or(shape[0] if len(shape) > 1 else int(bool(shape)))
            cache_size_dtype = "fp8_e4m3" if output_dtype == "fp8_e4m3fn" else output_dtype
            declared_row_bytes = op.execution.memory.cache_row_bytes
            row_shape = shape[1:] if len(shape) > 1 else shape
            row_bytes = (
                round(declared_row_bytes.value) if declared_row_bytes.present
                else ceil(prod(row_shape) * dtype_bytes(cache_size_dtype)) if shape else 0
            )
        else:
            if not rows:
                row_bytes = 0
            elif (write_bytes := _declared_cache_write_bytes(op, by_id=by_id, output_dtype=output_dtype)) is not None:
                row_bytes = round(write_bytes / rows)
            elif outputs:
                row_bytes = round(sum(value["bytes"] for value in outputs) / rows)
            elif len(op.local_shape) >= 2:
                row_bytes = ceil(prod(op.local_shape[1:]) * dtype_bytes(output_dtype))
            else:
                row_bytes = 0
        representation = op.execution.attention.cache_format
        group_size, conversion_width = 0, 0
        native_quantization = op.execution.attention.direct_cache_write.value_or(False)
        if representation.present and representation.value.dtype.value != dtype:
            group_size = representation.value.group_size.value_or(0)
            conversion_width = width if native_quantization else width - representation.value.suffix_elements.value_or(0)
        return CacheCommitKernelSpec(
            variant=operator_choice(
                variant,
                ("scatter_pa_kv_cache", "mla_latent_cache_store", "index_cache_writer",
                 "sparse_kv_offload", "ssm_state_commit", "conv_state_commit", "pd_kv_handoff_cast"),
            ),
            state_plane=operator_choice(plane, ("gqa_kv", "mla_latent", "index_k", "ssm_state", "conv_state", "engram")),
            tokens=rows, row_bytes=row_bytes, source_dtype=parse_dtype_code(dtype),
            cache_dtype=parse_dtype_code(cache_dtype or output_dtype), cache_layout=cache.kv_layout, speculative=spec,
            cache_quant_group_size=group_size, cache_quant_width=conversion_width,
            native_cache_quantization=native_quantization and bool(group_size),
        )
    short_conv = _is_short_convolution(op)
    if (
        family in _RECURRENT_FAMILIES or short_conv
        or (family == "triangular_solve" and binding.aclnn_symbol in _TRIANGULAR_SOLVE_ABIS)
    ):
        return _recurrent_spec(
            op, graph, Slot.of(case.value.runtime) if case.present else EMPTY_SLOT,
            requests, "short_convolution" if short_conv else family,
            rows, width, dtype, spec, binding,
        )
    if family in {"sparse_indexer", "indexer", "lightning_indexer", "pooled_indexer"}:
        indexer = _sparse_indexer_spec(op, dtype, width, rows, cache)
        if indexer.pool_indexer.present:
            if not {cann_symbols.PoolKeyIndexer, "PoolKeyIndexer"} & {binding.abi_id, binding.aclnn_symbol, implementation}:
                raise ModelingError(f"pool_key_indexer_requires_selected_abi:{op.op_id}")
            index_output = next((value for value in outputs if value["dtype"] == "int32"), None)
            if index_output is None:
                raise ModelingError(f"pool_key_indexer_requires_index_output:{op.op_id}")
            physical_rows, index_columns = index_output["logical_shape"]
            returns_values = any(value["output"] == "sparse_values" for value in outputs)
            indexer = replace(
                indexer, query_tokens=physical_rows, return_values=returns_values,
                pool_indexer=Slot.of(replace(
                    indexer.pool_indexer.value, physical_rows=physical_rows, index_columns=index_columns,
                    return_values=returns_values,
                )),
            )
        return indexer
    if family == "key_pool" and binding.abi_id == "KeyPool":
        queries, index_width, hidden = op.local_shape
        return SparseIndexerKernelSpec(
            variant="dsa_indexer_prolog", query_tokens=queries, index_dim=index_width, scanned_rows=hidden,
            compress_ratio=op.execution.attention.compress_ratio.value_or(1), query_dtype=parse_dtype_code(dtype),
        )
    if family in _MOE_ROUTING_FAMILIES:
        return _moe_routing_spec(op, family, routing, dtype, output_dtype, rows, width)
    axis = _axis(op)
    if family in {"mc2", "mc2_protocol", "moe_transport"} or (
        axis == "ep" and family in {"alltoall", "alltoallv", "allgather", "reduce_scatter"}
        and (routing.present or op.execution.moe.moe_transport_kind.text_or("") or _transport(op).moe_dispatch.present)
    ):
        if not routing.present and family == "alltoall":
            routing = _uniform_moe_routing(op, dtype, rows, width, layer, graph.parallel, spec)
        return _moe_dispatch_spec(op, binding, family, routing, dtype, output_dtype, rows, width, layer)
    if family in _COLLECTIVES | _OTHER_COLLECTIVES:
        collective_family = _COLLECTIVE_FAMILY_ALIASES.get(family) or family
        return _collective_spec(
            op, collective_family, axis, dtype, comm_group, runtime_env,
            inputs=inputs, outputs=outputs, values=values,
        )
    if binding.implementation_id == "hc_inv_rms" or op.execution.pointwise.hc_role == Slot.of("inverse_rms"):
        in_shape = tuple(inputs[0]["logical_shape"]) if inputs and inputs[0]["logical_shape"] else ()
        hc_width = prod(in_shape) if in_shape else rows * width
        return VectorNormKernelSpec(
            variant="hc_inv_rms", rows=1, width=hc_width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if binding.implementation_id == "hc_affine" or op.execution.pointwise.hc_role == Slot.of("affine"):
        return VectorNormKernelSpec(
            variant="hc_affine", rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if family in {"mhc", "hyper_connections"} or family in _HYPER_FAMILY_VARIANTS:
        return _hyper_conn_spec(op, family, dtype, rows, width)
    if (
        family in {"gated_rmsnorm", "norm_gate"}
        and (implementation == "_layer_norm_fwd_1pass_kernel_npu" or op.execution.pointwise.gate_present.value_or(False))
    ) or (
        op.execution.pointwise.gate_present.value_or(False)
        and op.execution.pointwise.norm_type == Slot.of("rmsnorm")
    ):
        return VectorNormKernelSpec(
            variant="gated_rmsnorm", rows=rows, width=width,
            input_dtype=parse_dtype_code(dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    prefill_rotary_shape = op.execution.attention.prefill_rotary_shape.value_or(())
    split_qkv = _is_split_qkv_rope(op) or binding.aclnn_symbol in _SPLIT_QKV_SYMBOLS
    partial_rope = implementation in {ROTARY_PARTIAL_ABI, "v41_partial_rotary"} or binding.abi_id == "InplacePartialRotaryMul"
    is_rotary = (
        implementation in {ROTARY_MUL_ABI, ROTARY_PRECOMPUTE_ABI} | _TRITON_ROTARY_ABIS or prefill_rotary_shape
        or family in {"rotary", "rotary_embedding", "inplace_partial_rotary_mul"}
    )
    heads = op.local_shape[-2] if is_rotary and len(op.local_shape) >= _MIN_ROTARY_3D_RANK else 1
    if prefill_rotary_shape:
        tokens, heads, width = prefill_rotary_shape
        rows = tokens * heads
    rotary = _rotary_params(op, family, heads, width, coefficient_dtype=rotary_coefficient_dtype) if is_rotary else None
    if partial_rope and rotary is not None:
        rotary = replace(rotary, partial_inplace=True, interleaved=True)
    if prefill_rotary_shape and rotary is not None:
        rotary = replace(rotary, coefficient_dtype=parse_dtype_code(dtype))
    if rotary and _is_draft_context_rope(op):
        width = rotary.rotary_dim
        rows = op.local_shape[0] // width
        rotary = replace(rotary, head_dim=width, coefficient_dtype=parse_dtype_code(dtype))
    native_kind = _text(op.execution.lowering.native_kind)
    vector_variant: VectorNormVariant
    if split_qkv:
        if rotary is not None:
            rotary = replace(rotary, split_qkv_fused=True)
        vector_variant = "triton" if implementation in _TRITON_ROTARY_ABIS else "split_qkv_rmsnorm_rope"
    elif rotary:
        vector_variant = "inplace_partial_rotary_mul" if rotary.partial_inplace else "rotary_embedding"
    elif implementation in ALL_TRITON_IMPLEMENTATION_IDS:
        vector_variant = "triton"
    elif family == "tensor_copy" and (
        declarations.interleaved_qkvzba.value_or(False) or native_kind in _GDN_PREPARE_NATIVE_KINDS
    ):
        vector_variant = "gdn_projection_split"
    elif op.execution.lowering.tensor_copy_kind == Slot.of("contiguous_copy"):
        vector_variant = "tensor_copy_alu"
    elif op.execution.recurrent.state_contract == Slot.of("commit_plan"):
        vector_variant = "kda_commit_plan"
    elif native_kind == _QK_GLOBAL_NORM_ROPE_KERNEL:
        vector_variant = "qk_rmsnorm_rotary"
    elif native_kind == _QSA_MASK_PREP_NATIVE_KIND:
        vector_variant = "qsa_mask_prep"
    elif native_kind == _QSA_MASK_SCATTER_NATIVE_KIND:
        vector_variant = "qsa_mask_scatter"
    elif native_kind == _ENGRAM_REQ_INDEX_KERNEL:
        vector_variant = "engram_request_index"
    elif family == "engram_query" and native_kind == _PLE_NGRAM_IDS_KERNEL:
        vector_variant = "ple_ngram_ids"
    elif family == "engram_apply":
        vector_variant = "ple_gate" if native_kind == _PLE_GATE_KERNEL else "engram_gate_apply"
    elif op.execution.moe.ffn_role == Slot.of("route_normalize"):
        vector_variant = "route_normalize"
    else:
        vector_family = _VECTOR_FAMILY_ALIASES.get(family, family)
        vector_variant = resolve_vector_norm_variant(
            op.op_id, vector_family,
            implementation_id=binding.implementation_id, aclnn_symbol=binding.aclnn_symbol,
        )
    pointwise = op.execution.pointwise
    if vector_variant in {"rmsnorm", "layernorm", "add_rmsnorm", "add_rmsnorm_quant", SpecializedVectorAbi.UNIT_OFFSET_RMS}:
        reduction_width = pointwise.reduction_width.value_or(pointwise.hidden_size.value_or(width))
        if reduction_width and (rows * width) % reduction_width == 0:
            rows, width = rows * width // reduction_width, reduction_width
    input_dtype = op.quant.input_dtype.text_or(op.quant.input_format.text_or(inputs[0]["dtype"] if inputs else dtype))
    activation = pointwise.activation.value_or("none")
    gelu: Slot[Literal["gelu", "gelu_tanh"]] = EMPTY_SLOT
    if family in {"gelu", "activation"} and (activation == "gelu" or activation == "gelu_tanh"):
        gelu = Slot.of(activation)
    group_size = op.quant.activation_group_size.value_or(op.quant.group_size.value_or(0))
    scales = next((value for value in outputs if str(value["output"]) in _SCALE_OUTPUTS), None)
    scale_plane = _scale_kind(
        output_dtype, "group" if scales is not None and scales["dtype"] == "fp16" and group_size else "",
        Slot.of(scales) if scales is not None else EMPTY_SLOT,
    )
    active_rows: Slot[float] = EMPTY_SLOT
    if _is_dynamic_quantize(op):
        active_rows = Slot.of(op.execution.token_work.expected_rows.value_or(float(rows)))
    pad_geometry: Slot[tuple[int, int]] = EMPTY_SLOT
    if _is_sp_right_pad(op):
        pad_in = op.ports.input_shape.value if op.ports.input_shape.present else (
            _typed_input_port_shape(op) or (tuple(inputs[0]["logical_shape"]) if inputs else op.local_shape)
        )
        pad_out = (
            op.ports.target_layout.value.storage_shape.value
            if op.ports.target_layout.present and op.ports.target_layout.value.storage_shape.present
            else (_typed_output_storage_shape(op) or op.padded_shape)
        )
        pad_geometry = Slot.of((pad_in[0], pad_out[0]))
    kda_gate_width = 0
    if op.family == "elementwise" and op.execution.recurrent.dk.present and len(op.local_shape) == _MIN_ROTARY_3D_RANK:
        rows, width, kda_gate_width = op.local_shape

    def port_dtype(port_values: _Values, names: frozenset[str]) -> str:
        return next(
            (value["dtype"] for value in port_values
             if str(value.get("consumer_field") or value["output"]) in names),
            dtype,
        )

    return VectorNormKernelSpec(
        variant=vector_variant, rows=rows, width=width,
        input_dtype=parse_dtype_code(
            input_dtype if vector_variant in {"cast", "quantize"} else op.quant.input_format.text_or(dtype)
        ),
        output_dtype=parse_dtype_code(op.quant.output_dtype.text_or(output_dtype)),
        num_heads=rotary.num_heads if rotary else 1, head_dim=rotary.head_dim if rotary else 0,
        has_residual_add=family.startswith("add_rmsnorm"), has_bias=pointwise.norm_has_bias.value_or(False),
        has_norm_weight=pointwise.norm_has_weight.value_or(True),
        has_norm_weight_offset=bool(pointwise.norm_weight_offset.value_or(0.0)), gelu=gelu,
        quant_group_size=group_size, quant_scale_plane=scale_plane, active_rows=active_rows,
        dcp_lse_merge=declarations.dcp_lse_merge, pad_geometry=pad_geometry, kda_gate_width=kda_gate_width,
        reduction_extent=pointwise.reduction_width.value_or(0) if vector_variant == "topk_sort" else 0,
        decay_input_dtype=parse_optional_dtype_code(port_dtype(inputs, frozenset({"alpha", "a"})))
        if vector_variant == "gdn_gating" else "",
        beta_input_dtype=parse_optional_dtype_code(port_dtype(inputs, frozenset({"beta", "b"})))
        if vector_variant == "gdn_gating" else "",
        beta_output_dtype=parse_optional_dtype_code(
            port_dtype(outputs, frozenset({"bf16_beta", "activation_beta", "beta_output"}))
        ) if vector_variant == "gdn_gating" else "",
        speculative=spec, rotary=Slot.of(rotary) if rotary is not None else Slot(), kv_pointwise_kind=op.kv_pointwise_kind,
        router_topk_mode=op.execution.moe.router_topk_mode,
        clipped_swiglu_stage=pointwise.clipped_swiglu_stage,
        embedding_role=op.execution.token_work.embedding_role,
        fused_swiglu_quant=_is_swiglu_quantize(op),
        cast_arithmetic_in_output_dtype=pointwise.hc_role == Slot.of("values_fp32"),
    )


def validate_standalone_leaf_family(op: OpSpec) -> None:
    if op.family not in _STANDALONE_ABI_DISPATCH_FAMILIES | _DIFFUSION_FAMILIES:
        resolve_vector_norm_variant(op.op_id, op.family)


def _metadata_or_reduction_spec(
    op: OpSpec, family: str, binding: ResolvedAbiCapability, inputs: _Values, outputs: _Values,
) -> VectorNormKernelSpec:
    shape = tuple(outputs[0]["logical_shape"]) if outputs else op.local_shape
    output_dtype = outputs[0]["dtype"] if outputs else op.quant.output_format.text_or(op.dtype)
    input_dtype = inputs[0]["dtype"] if inputs else op.quant.input_format.text_or(op.dtype)
    if family == "attention_metadata" and (
        binding.implementation_id == "gbsa_metadata" or binding.aclnn_symbol == cann_symbols.SparseFlashMlaMetadata
    ):
        return VectorNormKernelSpec(
            variant="attention_metadata",
            input_dtype=parse_dtype_code(input_dtype), output_dtype=parse_dtype_code(output_dtype),
        )
    if family == "reduce" and binding.aclnn_symbol in {"ReduceSum", cann_symbols.ReduceSum}:
        elements = prod(shape)
        axis_extent = op.execution.pointwise.reduction_width.value_or(0)
        if inputs and elements:
            axis_extent, remainder = divmod(prod(inputs[0]["logical_shape"]), elements)
            if remainder:
                raise ModelingError(f"reduce_sum_input_shape_mismatch:{op.op_id}")
        if axis_extent > 0:
            return VectorNormKernelSpec(
                variant="reduce_sum", rows=elements, width=1, reduction_extent=axis_extent,
                input_dtype=parse_dtype_code(input_dtype), output_dtype=parse_dtype_code(output_dtype),
            )
    raise ModelingError(f"unmatched_lowering_op_family:{op.op_id}:{family}")


def _bind_triton_profile(op: PhysicalKernelOp, source: OpSpec) -> PhysicalKernelOp:
    spec = op.spec
    if not isinstance(spec, (VectorNormKernelSpec, MoeRoutingKernelSpec, AttentionKernelSpec, RecurrentKernelSpec)):
        raise ModelingError(f"triton_invalid_profile_spec:{op.occurrence_key}:{spec.kind}")
    launch = _kernels(source).triton.value_or(TritonLaunchDeclaration())
    program = triton_program_for_op(op, TritonLaunchGeometry(
        atomic_contention=launch.atomic_contention.value_or(1),
        ngram_scan_tile=launch.ngram_scan_tile.value_or(TritonLaunchGeometry().ngram_scan_tile),
        rows_per_program=launch.rows_per_program.value_or(1),
        rotary_dim=source.execution.attention.rotary_dim,
        q_width=launch.q_width, k_width=launch.k_width, v_width=launch.v_width,
    ))
    bound_spec: LeafKernelSpec
    match spec:
        case VectorNormKernelSpec():
            bound_spec = replace(spec, triton_program=Slot.of(program))
        case MoeRoutingKernelSpec():
            bound_spec = replace(spec, triton_program=Slot.of(program))
        case AttentionKernelSpec():
            bound_spec = replace(spec, triton_program=Slot.of(program))
        case RecurrentKernelSpec():
            bound_spec = replace(spec, triton_program=Slot.of(program))
    return replace(op, spec=bound_spec)
