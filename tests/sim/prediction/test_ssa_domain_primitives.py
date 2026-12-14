# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit and lowering tests for Wave II-A3 SSA domain primitives and consumer retirements."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.subgraph_obligations import _attention_work, _source_vector_arithmetic
from mindie_agent.sim.hub.graph_rewrite import _hc_down_logical_shape
from mindie_agent.sim.hub.lowering import (
    _attention_spec,
    _kernel_spec,
    _logical_attributes,
    _matrix_spec,
    _sparse_indexer_spec,
    _typed_attention_geometry_tuple,
    _typed_rows_width,
)
from mindie_agent.sim.ir.bindings import (
    CacheStorageBinding,
    DTypeCode,
    LayerQuantBinding,
    ModelingError,
    NodeId,
    PortName,
    ResolvedAbiCapability,
    ResolvedCheckpointQuant,
)
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CausalConvParams,
    GdnParams,
    MlaPrologParams,
    MoeRoutingKernelSpec,
    RecurrentKernelSpec,
    SparseIndexerKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    ParallelTopology,
    SpeculativeContract,
)
from mindie_agent.sim.ir.op_contracts import (
    CacheRepresentation,
    FusedExpertTransportGeometry,
    OpPortContract,
    OpQuantContract,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    MatrixEpilogueContract,
    MoeTransportGeometry,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import (
    AttentionSemantics,
    CollectiveSemantics,
    LinearSemantics,
    QuantPlaneSpec,
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    SparseIndexerSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.grouped_int32_builders import (
    _rewrite as rewrite_grouped_int32,
)
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import MatrixEpilogue
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    NativeVectorParams,
    SsaShardingFactor,
    emit_op_spec_bridge,
)
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.tensors import TensorLayout


def _dummy_cache() -> CacheStorageBinding:
    return CacheStorageBinding(
        main_kv_dtype=DTypeCode.BF16, prefill_kv_handoff_dtype=EMPTY_SLOT, index_cache_dtype=EMPTY_SLOT,
        mamba_ssm_state_dtype=DTypeCode.FP32, mamba_conv_state_dtype=DTypeCode.BF16,
        gdn_prefill_checkpoint_enabled=False, kv_layout="ND", fa_quant_mode="none",
    )


def _dummy_graph() -> LogicalModelGraph:
    cache = _dummy_cache()
    quant = ResolvedCheckpointQuant(
        model_id="ssa-primitives-unit", curated_checkpoint_id=EMPTY_SLOT,
        layer_bindings=(LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default"),),
        cache_state_abi=cache,
    )
    return LogicalModelGraph(
        model_id="ssa-primitives-unit", checkpoint_quant=quant,
        parallel=ParallelTopology(tp=1, dp=4, ep=4, pp=1, sp=False),
        phase="decode", role="colocated", batch_size=4, prompt_tokens=0, context_tokens=64,
        speculative=SpeculativeContract("none", 0, 0.0), nodes_by_rank=(),
        state_effects=(), published_outputs=(),
    )


@pytest.mark.tier0
def test_ssa_attention_mla_prolog_and_consumer_retirements() -> None:
    g = LogicalGraphBuilder(prefix="l0", layer_idx=0, role="decode", stage=0, requests=("r0",))
    q = g.input("q", (4, 16, 192), DTypeCode.BF16, producer=NodeId("l0.q_proj"))
    k = g.input("k", (128, 1, 192), DTypeCode.BF16, producer=NodeId("l0.kv_cache"))
    v = g.input("v", (128, 1, 128), DTypeCode.BF16, producer=NodeId("l0.kv_cache"))
    plane = QuantPlaneSpec("unquantized", DTypeCode.BF16)
    sem = AttentionSemantics(
        "mla_absorbed_decode", 16, 1, 128, 64, 128, Slot.of(128), 0.125,
        ReductionTreeSpec((-1,), ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW),
        "causal", EMPTY_SLOT, False, "paged_slot_index", plane, plane, 0, EMPTY_SLOT,
    )
    out, lse = g.attention(
        q, k, v, kind="mla", return_lse=True, semantics=Slot.of(sem),
        global_kv_rows=Slot.of(256), physical_query_rows=Slot.of(8), physical_heads=Slot.of(32),
        physical_kv_rows=Slot.of(192), name="mla_dec",
    )
    assert out.layout.shape == (4, 16, 128)
    assert out.layout.storage_shape == (8, 32, 128)
    assert lse.layout.shape == (4, 16) and lse.dtype is DTypeCode.FP32

    # Omitting global_kv_rows falls back to k.layout.shape[0]; physical_kv_rows < k_rows fails closed
    g.attention(q, k, v, kind="mla", semantics=Slot.of(sem), name="mla_local_kv")
    with pytest.raises(ModelingError, match="ssa_attention_physical_kv_rows_below_logical"):
        g.attention(q, k, v, kind="mla", physical_kv_rows=Slot.of(64), name="mla_bad_kv")

    h = g.input("h", (4, 4096), DTypeCode.BF16, producer=NodeId("l0.norm"))
    prolog_geom = AttentionKernelSpec(
        variant="mla_prolog", phase="prefill", query_tokens=4, num_q_heads=16,
        head_dim=192, v_head_dim=512, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
        prolog=Slot.of(MlaPrologParams(4096, 1536, 512, 128, 64, weight_quant_mode="bf16", do_rope=True)),
    )
    prolog_out = g.attention(
        h, kind="mla_prolog",
        attention_contract=Slot.of(NativeAttentionContract(SymbolName("MlaPrologV3WeightNz"), prolog_geom)),
        name="prolog",
    )
    assert prolog_out.layout.shape == (4, 1536 + 512 + 64)

    specs = emit_op_spec_bridge(g, stage=0, requests=("r0",), phase="draft_prefill")
    by_id = {op.op_id: op for op in specs}
    mla_op = by_id["l0.mla_dec"]
    assert mla_op.phase == "draft_prefill"
    assert mla_op.local_shape == (4, 16, 128)
    assert mla_op.padded_shape == (8, 32, 128)
    assert mla_op.launch_shape == (8, 32, 128)
    assert mla_op.ports.output_layout.present
    assert mla_op.ports.output_layout.value.storage_shape == Slot.of((8, 32, 128))
    assert mla_op.execution.attention.context_rows == Slot.of(256)
    k_geom = next(p for p in mla_op.ports.tensor_inputs if p.port.value == "k")
    assert k_geom.layout.present and k_geom.layout.value.storage_shape == Slot.of((192, 1, 192))
    assert by_id["l0.mla_local_kv"].execution.attention.context_rows == Slot.of(128)
    assert _typed_attention_geometry_tuple(mla_op) == (4, 128, 16, 192, 128)

    # Real hub/lowering.py & typed.py & subgraph_obligations.py consume SSA 3-tuple attention cleanly
    attn_spec = _attention_spec(mla_op, _dummy_cache(), ParallelTopology(1, 1, 1, 1, False), EMPTY_SLOT, "mla", EMPTY_SLOT, "mla_decode")
    assert (attn_spec.query_tokens, attn_spec.num_q_heads, attn_spec.head_dim, attn_spec.v_head_dim) == (4, 16, 192, 128)
    attrs = _logical_attributes(replace(mla_op, family="attention"), _dummy_cache())
    assert attrs.num_tokens == Slot.of(4) and attrs.local_q_heads == Slot.of(16) and attrs.head_dim == Slot.of(192)
    vals = produced_values(mla_op)
    assert tuple(vals[0]["logical_shape"]) == (4, 16, 128) and tuple(vals[0]["storage_shape"]) == (8, 32, 128)
    _, heads_w, qk_w, pv_w = _attention_work(mla_op)
    assert (heads_w, qk_w, pv_w) == (16, 192, 128)


@pytest.mark.tier0
def test_ssa_sparse_indexer_metadata_and_cache_store() -> None:
    g = LogicalGraphBuilder(prefix="idx", layer_idx=1, role="decode", stage=0, requests=("r0",))
    q = g.input("q", (4, 8, 64), DTypeCode.BF16, producer=NodeId("idx.q"))
    k = g.input("k", (33, 1, 64), DTypeCode.BF16, producer=NodeId("idx.k"))
    msa_spec = SparseIndexerKernelSpec(
        variant="minimax_indexer", batch_size=1, query_tokens=4, scanned_rows=33,
        index_heads=8, index_dim=64, block_size=1, topk_items=16, fused_topk=False,
        query_dtype=DTypeCode.BF16, cache_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP32,
    )
    msa_layout = replace(TensorLayout.contiguous((8, 4, 33)), storage_shape=(8, 4, 48))
    scores = g.sparse_indexer(q, k, kind="indexer", spec=msa_spec, output_layout=Slot.of(msa_layout), msa_head_major=True, name="msa_scores")
    assert scores.layout.shape == (8, 4, 33) and scores.layout.storage_shape == (8, 4, 48)

    # Reject unvalidated shape passthrough on output_layout
    with pytest.raises(ModelingError, match="ssa_sparse_indexer_output_layout_shape_mismatch"):
        g.sparse_indexer(q, k, kind="indexer", spec=msa_spec, output_layout=Slot.of(TensorLayout.contiguous((8, 4, 99))), name="bad_msa")

    meta_out = TensorGeometry(PortName("metadata"), Slot.of(DTypeCode.INT32), Slot.of((1024,)), storage_bytes=Slot.of(4096))
    meta_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.SparseFlashMlaMetadata), implementation=Slot.of("sparse_mla_meta"),
        batch=Slot.of(2), query_rows=Slot.of(4),
        inputs=(TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode.INT32), Slot.of((3,))),),
        outputs=(meta_out,),
    )
    (meta_val,) = g.attention_metadata(
        (), metadata_call=meta_call, heads=16, head_dim=512, sel_topk=2048,
        sequences=(SequenceLengthPair(2, 64), SequenceLengthPair(2, 64)),
        batch_query_grid=True, extra_deps=(NodeId("idx.msa_scores"),), name="meta",
    )
    assert meta_val.layout.shape == (1024,)

    latent = g.input("latent", (4, 576), DTypeCode.BF16, producer=NodeId("idx.kv_a"))
    cached = g.cache_store(
        latent, kind="cache_store",
        cache_format=Slot.of(CacheRepresentation("mla_latent", DTypeCode.FP8_E4M3, group_size=Slot.of(32), suffix_elements=Slot.of(64))),
        direct_cache_write=False, kv_plane_count=Slot.of(1), row_bytes=Slot.of(640), name="kv_write",
    )
    assert cached.layout.shape == (4, 576) and cached.dtype is DTypeCode.FP8_E4M3

    specs = {op.op_id: op for op in emit_op_spec_bridge(g)}
    msa_op = specs["idx.msa_scores"]
    assert isinstance(msa_op.semantics.value, SparseIndexerSemantics)
    idx_spec = _sparse_indexer_spec(msa_op, msa_op.dtype, 64, 4, _dummy_cache())
    assert idx_spec.index_heads == 8
    assert msa_op.local_shape == (8, 4, 33) and msa_op.padded_shape == (8, 4, 48) and msa_op.launch_shape == (8, 4, 48)
    assert not msa_op.ports.output_shape.present

    meta_op = specs["idx.meta"]
    assert meta_op.local_shape == (2, 4)
    assert meta_op.deps == ("idx.msa_scores",)
    assert not meta_op.ports.output_shape.present and not meta_op.ports.input_shape.present
    assert meta_op.ports.tensor_outputs == (meta_out,)
    assert meta_op.mte3_bytes == 4096.0
    assert meta_op.execution.lowering.invocation_class == Slot.of("aicpu")


@pytest.mark.tier0
def test_ssa_grouped_matmul_split_matrix_and_dense_leaf_epilogue() -> None:
    g = LogicalGraphBuilder(prefix="moe", layer_idx=2, role="decode")
    x = g.input("x", (12, 128), DTypeCode.INT8, producer=NodeId("moe.dispatch"))
    epilogue_contract = MatrixEpilogueContract(row_scale_bytes=48.0, column_scale_bytes=512.0, operations_per_output=4.0)
    out = g.grouped_matmul(
        x, weight_shape=(4, 128, 64), group_rows=(3, 3, 3, 3), transpose_b=False,
        capacity_rows=Slot.of(32), weight_storage_shape=Slot.of((4, 8, 16, 64)),
        weight_dtype=Slot.of(DTypeCode.INT8), output_dtype=Slot.of(DTypeCode.BF16),
        accum_dtype=DTypeCode.INT32, epilogue=Slot.of(epilogue_contract), name="gmm",
    )
    assert out.layout.shape == (12, 64) and out.layout.storage_shape == (32, 64)

    # Row split + col split derive exact aligned padded shapes without legacy kwargs
    h = g.input("h", (20, 64), DTypeCode.BF16, producer=NodeId("moe.norm"))
    r0, r1 = g.split_matrix(h, weight_shape=(2, 64, 128), axis="row", cut=8, group_rows_parts=((4, 4), (6, 6)), transpose_b=False, name="up")
    assert r0.layout.shape == (8, 128) and r1.layout.shape == (12, 128)
    c0, c1 = g.split_matrix(h, weight_shape=(128, 64), axis="col", cut=48, transpose_b=True, name="down")
    assert c0.layout.shape == (20, 48) and c1.layout.shape == (20, 80)

    # Dense matmul with semantic_n (body_spec hc_down_inject)
    hc_in = g.input("hc", (8, 256), DTypeCode.BF16, producer=NodeId("moe.hc_norm"))
    hc_down = g.matmul(hc_in, weight_shape=(64, 256), semantic_n=Slot.of(36), name="hc_down")
    assert hc_down.layout.shape == (8, 36) and hc_down.layout.storage_shape == (8, 64)

    specs = {op.op_id: op for op in emit_op_spec_bridge(g)}
    gmm_op = specs["moe.gmm"]
    assert isinstance(gmm_op.semantics.value, LinearSemantics) and gmm_op.semantics.value.group_mode == "grouped"
    assert gmm_op.local_shape == (12, 64, 128) and gmm_op.padded_shape == (32, 64, 128)
    mat_spec = _matrix_spec(replace(gmm_op, padded_shape=(12, 64, 128)), gmm_op.dtype, EMPTY_SLOT, gmm_op.family)
    assert mat_spec.padded_m == 32  # lowering.py:1505 honors matrix_capacity_rows

    # MatrixEpilogue resolves dims from typed ports even if local_shape is 2D
    gmm_2d = replace(gmm_op, local_shape=(12, 64))
    epi = MatrixEpilogue.from_op(gmm_2d)
    assert epi.row_scale_bytes == 48.0 and epi.column_scale_bytes == 512.0
    act_b, w_b = epi.operands(gmm_2d)
    assert act_b == 12 * 128 and w_b > 0

    up0, up1 = specs["moe.up"], specs["moe.up_overlap"]
    assert up0.local_shape == (8, 128, 64) and up0.padded_shape == (16, 128, 64) and up0.launch_shape == (8, 128, 64)
    assert up1.local_shape == (12, 128, 64) and up1.padded_shape == (16, 128, 64)

    hc_op = specs["moe.hc_down"]
    assert hc_op.semantic_shape == (8, 36, 256) and hc_op.local_shape == (8, 64, 256)
    assert hc_op.ports.tensor_outputs[0].shape == Slot.of((8, 36))
    assert hc_op.ports.tensor_outputs[0].layout.present
    assert hc_op.ports.tensor_outputs[0].layout.value.storage_shape == Slot.of((8, 64))
    assert hc_op.mte3_bytes == float(8 * 64 * 2)
    assert _hc_down_logical_shape(hc_op) == (8, 36, 256)
    assert _hc_down_logical_shape(replace(hc_op, semantic_shape=(8, 64, 256))) == (8, 36, 256)


@pytest.mark.tier0
def test_ssa_collective_alltoallv_moe_transport_routing_recurrent_and_native_vector() -> None:
    g = LogicalGraphBuilder(prefix="cp", layer_idx=-1, role="decode", stage=0, requests=("r0",))
    x = g.input("x", (8, 128), DTypeCode.BF16, producer=NodeId("cp.in"))
    a2a = g.collective(x, kind="alltoallv", axis="ep", group_size=4, dim=0, received_extent=Slot.of(12), padded_extent=Slot.of(16), name="a2av")
    assert a2a.layout.shape == (12, 128) and a2a.layout.storage_shape == (16, 128)

    mega_geom = FusedExpertTransportGeometry(
        base=MoeTransportGeometry(kind=Slot.of("fused_dispatch_ffn_combine"), logical_rows=Slot.of(8), width=Slot.of(128), top_k=Slot.of(2), world_size=Slot.of(1)),
        intermediate=64, shared_intermediate=64, routed_rows=16.0, dispatch_link_bytes=0.0, combine_link_bytes=0.0,
    )
    (mega_out,) = g.moe_transport(x, kind="megamoe", world_size=1, stage="fused_dispatch_ffn_combine", megamoe_geometry=Slot.of(mega_geom), name="mega")
    assert mega_out.layout.shape == (8, 128)
    g.moe_transport(
        x, kind="megamoe", world_size=1, stage="fused_dispatch_ffn_combine",
        megamoe_geometry=Slot.of(mega_geom), ungated=True, mode_one=True, name="mega_m1", recipe="custom_recipe",
    )
    g.moe_transport(
        x, kind="megamoe", world_size=1, stage="fused_dispatch_ffn_combine",
        megamoe_geometry=Slot.of(mega_geom), ungated=True, mode_one=False, name="mega_m2", recipe="mega_moe",
    )

    counts = g.input("counts", (32,), DTypeCode.INT64, producer=NodeId("cp.pack"))
    (prefix_out,) = g.moe_routing(counts, kind="prefix_sum", name="glist_prefix")
    assert prefix_out.layout.shape == (32,)
    (eplb_out,) = g.moe_routing(counts, kind="routing", output_dtype=Slot.of(DTypeCode.INT32), name="eplb_map")
    assert eplb_out.layout.shape == (32,) and eplb_out.dtype is DTypeCode.INT32

    gate_in = g.input("gate", (4, 16), DTypeCode.FP32, producer=NodeId("cp.proj"))
    g_out, beta_out = g.recurrent(gate_in, kind="gdn_gating", name="gdn_gate")
    assert g_out.output == "g" and beta_out.output == "beta" and g_out.layout.shape == (4, 16)

    qkv = g.input("qkv", (8, 16, 128), DTypeCode.BF16, producer=NodeId("cp.conv"))
    scan_spec = RecurrentKernelSpec(variant="gdn_prefill_chunk64", lengths=(8,), gdn=Slot.of(GdnParams(4, 4, 16, 128, 128, chunk_size=64)))
    scan_layout = replace(TensorLayout.contiguous((8, 16, 128)), storage_shape=(16, 16, 128))
    (scan_out,) = g.recurrent(qkv, kind="recurrent_scan", recurrent_spec=Slot.of(scan_spec), output_layout=Slot.of(scan_layout), name="gdn_scan")
    assert scan_out.layout.shape == (8, 16, 128) and scan_out.layout.storage_shape == (16, 16, 128)

    conv_in = g.input("conv_in", (8, 256), DTypeCode.BF16, producer=NodeId("cp.in"))
    conv_spec = RecurrentKernelSpec(variant="causal_conv_prefill", lengths=(8,), causal_conv=Slot.of(CausalConvParams(256, 4)))
    (conv_out,) = g.recurrent(conv_in, kind="conv1d", recurrent_spec=Slot.of(conv_spec), name="conv1d")
    assert conv_out.layout.shape == (8, 256)

    # Native vector fails closed on VectorSemantics and supports reduce_axes + TensorShardingSpec
    bad_vec = VectorSemantics((), (VectorTermBinding("y", "fill", "constant", (0,), (4,), DTypeCode.FP32),), ())
    with pytest.raises(ModelingError, match="ssa_native_vector_disallows_vector_semantics"):
        NativeVectorParams(OpFamilyId("vector"), semantics=Slot.of(bad_vec))

    (amax_out,) = g.native_vector(
        {PortName("x"): x}, family=OpFamilyId("vector"), output_dtype=Slot.of(DTypeCode.FP32),
        reduce_axes=(0,), sharding_spec=Slot.of(SsaShardingFactor(axis=0, factor=4)), name="amax",
    )
    assert amax_out.layout.shape == (128,) and amax_out.dtype is DTypeCode.FP32

    # 0-input Fill preserves extra_deps
    fill_val = g.vector_ssa(
        (VectorTermBinding("y", "fill", "constant", (8,), (1,), DTypeCode.INT64),), (),
        family=OpFamilyId("tensor_fill"), extra_deps=(NodeId("cp.in"),), name="glist_fill",
    )
    assert fill_val.layout.shape == (1,)

    specs = {op.op_id: op for op in emit_op_spec_bridge(g)}
    assert specs["cp.a2av"].local_shape == (12, 128) and specs["cp.a2av"].padded_shape == (16, 128)
    assert isinstance(specs["cp.a2av"].semantics.value, CollectiveSemantics)
    assert specs["cp.mega"].family == "grouped_gemm" and specs["cp.mega"].link_bytes == 0.0 and not specs["cp.mega"].sharding.comm_axis.present
    assert specs["cp.mega_m1"].flops == float(mega_geom.projection_flops(128, ungated=True, mode_one=True))
    assert specs["cp.mega_m2"].flops == float(mega_geom.projection_flops(128, ungated=True, mode_one=False))
    assert specs["cp.mega_m1"].flops != specs["cp.mega_m2"].flops
    assert specs["cp.glist_prefix"].launch_shape == (1,) and not specs["cp.glist_prefix"].semantics.present
    assert specs["cp.eplb_map"].family == "routing" and not specs["cp.eplb_map"].semantics.present
    assert specs["cp.gdn_scan"].padded_shape == (16, 16, 128) and specs["cp.gdn_scan"].layer == -1
    assert specs["cp.amax"].local_shape == (128,) and specs["cp.amax"].semantic_shape == (512,) and not specs["cp.amax"].semantics.present
    assert specs["cp.glist_fill"].deps == ("cp.in",) and specs["cp.glist_fill"].mte2_bytes == 0.0


@pytest.mark.tier0
def test_consumer_retirements_triton_guard_subgraph_obligations_and_grouped_int32() -> None:
    # 1. lowering.py:3075 does NOT hijack Triton or MoE routing ops into variant="ssa"
    graph = _dummy_graph()
    g = LogicalGraphBuilder(prefix="t0", layer_idx=0, role="decode")
    x = g.input("x", (8, 64), DTypeCode.BF16, producer=NodeId("t0.in"))
    g.moe_routing(x, kind="routing", routing_spec=Slot.of(MoeRoutingKernelSpec(variant="moe_gating_topk", tokens=8, hidden_size=64, num_experts=8, top_k=2)), name="rt")
    (rt_op,) = emit_op_spec_bridge(g)
    triton_abi = ResolvedAbiCapability("_map_to_physical_kernel", "_map_to_physical_kernel", True, EMPTY_SLOT, "triton", "caller", EMPTY_SLOT)
    fake_vec = Slot.of(VectorSemantics((), (VectorTermBinding("y", "fill", "constant", (0,), (8, 64), DTypeCode.BF16),), ()))
    rt_spec = _kernel_spec(rt_op, graph, triton_abi, produced_values(rt_op), vector=fake_vec)
    assert rt_spec.kind == "moe_routing"

    # 2. _typed_rows_width derives rows/width from ports.tensor_outputs when local_shape is absent
    resized = replace(
        rt_op, family="swiglu", recipe="swiglu", local_shape=(),
        ports=replace(rt_op.ports, tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((12, 64))),)),
    )
    assert _typed_rows_width(resized, "swiglu", produced_values(resized)) == (12, 64)

    # 3. subgraph_obligations.py:378 reads ports.tensor_inputs[0] without ports.input_shape
    router_op = OpSpec(
        op_id="r.topk", family="topk", phase="decode", stage=0, layer=0, requests=(),
        semantic_shape=(4, 8), local_shape=(4, 8), padded_shape=(4, 8), launch_shape=(4, 8),
        dtype="fp32", recipe="router_expert_topk",
        ports=OpPortContract(tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.FP32), Slot.of((4, 64))),)),
    )
    work = _source_vector_arithmetic(router_op, "fp32")
    assert work is not None and work[3] > 0

    # 4. grouped_int32_builders.py:167 reads activation.ports.tensor_outputs[0] even if local_shape differs
    scale_op = OpSpec(
        op_id="q0", family="quantize", phase="decode", stage=0, layer=0, requests=(),
        semantic_shape=(4, 16), local_shape=(4, 16), padded_shape=(4, 16), launch_shape=(4, 16),
        dtype="bf16", returns=("activation_scales",),
        quant=OpQuantContract(output_format=Slot.of("int8"), activation_scale_format=Slot.of("fp32"), activation_scale_shape=Slot.of((4,))),
    )
    gate_op = OpSpec(
        op_id="gate", family="grouped_gemm", phase="decode", stage=0, layer=0, requests=(),
        semantic_shape=(4, 16, 16), local_shape=(4, 16, 16), padded_shape=(4, 16, 16), launch_shape=(4, 16, 16),
        dtype="int8", deps=("q0",),
        quant=OpQuantContract(
            activation_format=Slot.of(DTypeCode.INT8), weight_format=Slot.of("int8"),
            activation_scale_format=Slot.of("fp32"), activation_scale_shape=Slot.of((4,)),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(matrix_group_rows=(2, 2)),
            matrix=Slot.of(MatrixExecutionDeclaration(expert_rows=Slot.of((2, 2)))),
        ),
    )
    act_op = OpSpec(
        op_id="act", family="swiglu", phase="decode", stage=0, layer=0, requests=(),
        semantic_shape=(8, 8), local_shape=(8, 8), padded_shape=(8, 8), launch_shape=(8, 8),
        dtype="bf16", deps=("gate",),
        ports=OpPortContract(tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((4, 8))),)),
    )
    q_mid = OpSpec(
        op_id="q1", family="quantize", phase="decode", stage=0, layer=0, requests=(),
        semantic_shape=(4, 8), local_shape=(4, 8), padded_shape=(4, 8), launch_shape=(4, 8),
        dtype="bf16", deps=("act",),
        quant=OpQuantContract(output_format=Slot.of("int8"), activation_scale_format=Slot.of("fp32"), activation_scale_shape=Slot.of((4,))),
    )
    down_op = OpSpec(
        op_id="down", family="grouped_gemm", phase="decode", stage=0, layer=0, requests=(),
        semantic_shape=(4, 16, 8), local_shape=(4, 16, 8), padded_shape=(4, 16, 8), launch_shape=(4, 16, 8),
        dtype="int8", deps=("q1",),
        quant=OpQuantContract(
            activation_format=Slot.of(DTypeCode.INT8), weight_format=Slot.of("int8"),
            activation_scale_format=Slot.of("fp32"), activation_scale_shape=Slot.of((4,)),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(matrix_group_rows=(2, 2)),
            matrix=Slot.of(MatrixExecutionDeclaration(expert_rows=Slot.of((2, 2)))),
        ),
    )
    rewritten = rewrite_grouped_int32((scale_op, gate_op, act_op, q_mid, down_op), gate_op, capacity="valid_rows")
    assert any(op.recipe == "grouped_int32_dequant_swiglu" for op in rewritten)
