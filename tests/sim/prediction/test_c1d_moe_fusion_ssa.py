# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock SSA/Affine migration regressions for the 5 MoE fusion/router/overlap modules."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.ops import comm_op, gemm_op, vector_op
from mindie_agent.sim.hub.lowering import _matrix_spec
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.leaf_specs import MxQuantEpilogueParams, router_topk_work
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.expert_overlap import (
    declare_received_value,
    received_value_contract,
    split_ep_alltoall_combine_overlap,
)
from mindie_agent.sim.prediction.frontend.moe_builders import (
    NORM_TYPE_SIGMOID_OPTIONAL_RENORM,
    _native_gating_arch,
    _resolve_all2all_backend,
    absorb_init_routing,
    build_selection,
    eplb_overhead_ops,
)
from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
    grouped_swiglu_candidate,
    routed_expert_work,
)
from mindie_agent.sim.prediction.frontend.moe_fusion import (
    FUSED_MC2_ROUTED_MODE,
    FUSED_MC2_SHARED_MODE,
    make_op,
)
from mindie_agent.sim.prediction.frontend.moe_router_builders import _noaux_tc_chain
from mindie_agent.sim.prediction.values.typed import produced_values, typed_value
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"


def test_eplb_overhead_ops_preserves_native_triton_lowering() -> None:
    packing = vector_op(
        op_id="s0.l0.pack", deps=("s0.l0.moe_gating_topk",), stage=0, layer=0,
        requests=("req",), elements=32, ops_per_element=1, dtype="bf16",
        family="routing", phase="decode", recipe="route_pack", shape=Slot.of((32, 64)),
        ports=OpPortContract(topk_ids_producer=Slot.of(NodeId("s0.l0.moe_gating_topk"))),
    )
    remap, record = eplb_overhead_ops(packing, assignments=32, slot_count=16, local_slots=4)

    assert remap.op_id == "s0.l0.pack.physical_ids"
    assert remap.deps == ("s0.l0.moe_gating_topk",)
    assert remap.local_shape == remap.semantic_shape == remap.padded_shape == remap.launch_shape == (32,)
    assert remap.dtype == "int32"
    assert remap.mte2_bytes == (32 + 16) * 4
    assert remap.mte3_bytes == 32 * 4
    assert remap.hbm_bytes == (32 + 16 + 32) * 4
    assert remap.vector_ops == 4 * 32
    assert not remap.semantics.present
    assert remap.execution.lowering.native_kind.value.value == "_map_to_physical_kernel"

    assert record.op_id == "s0.l0.pack.expert_load"
    assert record.deps == ("s0.l0.pack",)
    assert record.local_shape == record.semantic_shape == record.padded_shape == record.launch_shape == (4,)
    assert record.mte2_bytes == 2 * 4 * 4
    assert record.mte3_bytes == 4 * 4
    assert record.hbm_bytes == 3 * 4 * 4
    assert record.vector_ops == 4.0
    assert not record.semantics.present
    assert record.execution.lowering.native_kind.value.value == "_record_expert_tokens_kernel"

    missing_producer = vector_op(
        op_id="s0.l0.pack", deps=(), stage=0, layer=0, requests=("req",),
        elements=8, ops_per_element=1, dtype="bf16", family="routing", phase="decode", recipe="route_pack",
    )
    with pytest.raises(ModelingError, match="eplb_local_expert_reduce_missing_topk_ids_producer"):
        eplb_overhead_ops(missing_producer, assignments=8, slot_count=4, local_slots=2)


def test_moe_builders_typed_arch_and_all2all_backend_short_circuits() -> None:
    gating_runtime = Software(kernels={"moe_gating": "ascend_cann_gating"})
    assert _native_gating_arch(gating_runtime, arch_family="a5") == "A5"
    assert _native_gating_arch(
        Software(kernels={"moe_gating": "ascend_cann_gating"}, metadata=(("raw_eager", True),)),
        arch_family="A5",
    ) is None
    assert _native_gating_arch(
        Software(kernels={"moe_gating": "ascend_cann_gating"}, metadata=(("single_spine", {"stack_track": "eager"}),)),
        arch_family="A5",
    ) is None

    plan = LayerPlan(
        index=0, attention="mla", ffn="moe", num_experts=64, top_k=8,
        router_mode="sigmoid", router_noaux_tc=True, router_norm_topk=False,
        router_groups=8, router_group_topk=4,
    )
    selection = build_selection(
        prefix="s0.l0", plan=plan, logits_input="s0.l0.router", weight_dtype="fp32",
        weight_bytes=4.0, stage=0, requests=("req",), tokens=4, vocab_size=1024,
        mode="decode", runtime=gating_runtime, arch_family="A5",
    )
    assert selection.fused
    gating = next(op for op in selection.ops if op.recipe == "moe_gating_topk")
    assert gating.execution.pointwise.norm_type.value == str(NORM_TYPE_SIGMOID_OPTIONAL_RENORM)

    assert _resolve_all2all_backend(Software(moe_recipe="mc2", metadata=(("all2all_backend", "alltoall"),))) == ""
    assert _resolve_all2all_backend(
        Software(moe_recipe="alltoall", ep_alltoall_high_throughput=True, metadata=(("all2all_backend", "alltoall"),)),
    ) == ""
    assert _resolve_all2all_backend(Software(moe_recipe="alltoall", metadata=(("all2all_backend", "alltoallv"),))) == "alltoallv"

    pack = vector_op(
        op_id="s0.l0.pack", deps=("s0.l0.router",), stage=0, layer=0, requests=("req",),
        elements=16 * 64, ops_per_element=1, dtype="bf16", family="routing", phase="decode",
        recipe="route_pack", shape=Slot.of((16, 64)),
    )
    quant = vector_op(
        op_id="s0.l0.pack.quantize", deps=("s0.l0.pack",), stage=0, layer=0, requests=("req",),
        elements=16 * 64, ops_per_element=4, dtype="bf16", family="quantize", phase="decode",
        recipe="dynamic_quantize", shape=Slot.of((16, 64)),
        quant_contract=OpQuantContract(
            input_format=Slot.of("bf16"), output_format=Slot.of("int8"),
            activation_group_size=Slot.of(64), activation_scale_format=Slot.of("fp32"),
            activation_scale_shape=Slot.of((16,)), quantization_scope=Slot.of("moe_dispatch_expert_input"),
        ),
    )
    unchanged, dropped = absorb_init_routing(
        pack=pack, quantizer=quant, ep=4, runtime=Software(metadata=(("all2all_backend", "alltoall"),)),
    )
    assert unchanged == pack and dropped is None
    absorbed, dropped_id = absorb_init_routing(
        pack=pack, quantizer=quant, ep=4, runtime=Software(moe_recipe="alltoall", ep_alltoall_high_throughput=True),
    )
    assert absorbed is not None and absorbed.recipe == "moe_init_routing_v3" and dropped_id == quant.op_id


def test_moe_fusion_make_op_preserves_megamoe_geometry_and_shared_contract() -> None:
    routed = make_op(
        op_id="s0.l0.unpack", deps=("s0.l0.norm2",), stage=0, layer=1, requests=("r0",),
        phase="decode", tokens=4, hidden=128, moe_inter=64, top_k=2, routed_rows=8.0,
        w13_bytes=4096.0, w2_bytes=2048.0, enable_fused_mc2=FUSED_MC2_ROUTED_MODE, ep=4,
        dispatch_link_bytes=512.0, combine_link_bytes=1024.0,
    )
    assert routed.semantic_shape == routed.local_shape == routed.padded_shape == routed.launch_shape == (4, 128)
    assert routed.family == "grouped_gemm"
    assert routed.source_boundary == "kernel"
    assert routed.link_bytes == 1536.0
    assert routed.sharding.comm_axis.value == AxisName("ep")
    assert routed.sharding.comm_group_size.value == 4
    assert routed.sharding.collective.value == "alltoall"
    assert routed.flops == 2.0 * 8.0 * 128 * 128 + 2.0 * 8.0 * 64 * 128

    shared = make_op(
        op_id="s0.l0.join", deps=("s0.l0.norm2",), stage=0, layer=1, requests=("r0",),
        phase="decode", tokens=4, hidden=128, moe_inter=64, top_k=2, routed_rows=8.0,
        w13_bytes=4096.0, w2_bytes=2048.0, enable_fused_mc2=FUSED_MC2_SHARED_MODE, ep=1,
        shared_inter=64, shared_w13_bytes=1024.0, shared_w2_bytes=512.0,
    )
    assert shared.local_shape == (4, 128)
    assert shared.link_bytes == 0.0
    assert not shared.sharding.comm_axis.present
    assert shared.execution.moe.megamoe_geometry.value.shared_intermediate == 64


def test_routed_expert_work_and_grouped_swiglu_candidate_preserve_capacity_and_ports() -> None:
    quant = QuantSpec(
        name="mxfp8", weight_format="fp8_e4m3", activation_format="fp8_e4m3",
        scale_format="fp8_e8m0", weight_block=(1, 32), activation_group_size=32,
        activation_scale_format="fp8_e8m0", activation_scale_pack=2,
    )
    gate = gemm_op(
        op_id="s0.l0.expert_up", deps=("s0.l0.dispatch",), stage=0, layer=0, requests=("req",),
        m=16, n=128, k=64, quant=quant, category="routed_expert", phase="decode",
        family="grouped_gemm", recipe="grouped_gate_up",
    )
    routed = routed_expert_work(
        gate, n=128, k=64, weights=4096.0, weight_kind="gate_up", local_rows=16.0,
        active_experts=4.0, local_experts=8, local_ep_rank=0, routing_realization=None,
        routing_metadata=(), balanced=False, routing_valid_tokens=4, matrix_capacity_rows=64,
    )
    matrix = routed.execution.matrix.value
    assert routed.padded_shape == (16, 128, 64)
    assert matrix.matrix_capacity_rows.value == 64
    assert matrix.matrix_input_capacity_shape.value == (64, 64)
    assert matrix.matrix_output_capacity_shape.value == (64, 128)
    spec = _matrix_spec(routed, routed.dtype, EMPTY_SLOT, routed.family)
    assert spec.padded_m == 64
    assert spec.grouped.present and spec.grouped.value.allocated_rows == 64

    gate_with_legacy_out = replace(gate, ports=replace(gate.ports, output_shape=Slot.of((16, 128))))
    tail = vector_op(
        op_id="s0.l0.expert_down.quantize", deps=("s0.l0.expert_up",), stage=0, layer=0,
        requests=("req",), elements=16 * 64, ops_per_element=4, dtype="bf16",
        family="quantize", phase="decode", recipe="dynamic_quantize", shape=Slot.of((16, 64)),
        returns=("activation_scales",),
        ports=OpPortContract(primary_output=Slot.of(PortName("payload"))),
        quant_contract=OpQuantContract(output_format=Slot.of("fp8_e4m3"), output_dtype=Slot.of(DTypeCode.FP8_E4M3)),
    )
    outputs = (
        typed_value(producer=tail.op_id, dtype="fp8_e4m3", shape=(16, 64), output="payload", role="output", source="test"),
        typed_value(producer=tail.op_id, dtype="fp8_e8m0", shape=(16, 1, 2), output="activation_scales", role="scale", source="test"),
    )
    fused = grouped_swiglu_candidate(
        gate_with_legacy_out, tail, (gate_with_legacy_out, tail), outputs, MatrixExecutionDeclaration(),
        MxQuantEpilogueParams(act_mx_scaled=True, weight_mx_scaled=True),
        "e8m0_block1x32", clipped_activation=EMPTY_SLOT,
    )
    assert not fused.ports.output_shape.present
    assert fused.ports.output_layout.value.shape.value == (16, 64)
    assert fused.ports.output_layout.value.storage_shape.value == (16, 64)
    assert tuple(v["logical_shape"] for v in produced_values(fused)) == ([16, 64], [16, 1, 2])


@pytest.mark.parametrize("tokens", [0, 4])
def test_noaux_tc_chain_preserves_group_and_topk_input_shapes(tokens: int) -> None:
    plan = LayerPlan(
        index=2, attention="mla", ffn="moe", num_experts=64, top_k=8,
        router_mode="sigmoid", router_noaux_tc=True, router_norm_topk=True,
        router_groups=8, router_group_topk=4,
    )
    ops = _noaux_tc_chain(
        prefix="s0.l2", logits_input="s0.l2.router", weight_dtype="bf16", weight_bytes=2.0,
        stage=0, layer=2, requests=("req",), plan=plan, tokens=tokens, mode="decode",
    )
    assert len(ops) == 7
    by_recipe = {op.recipe: op for op in ops}
    group_score = by_recipe["router_group_score_top2"]
    group_topk = by_recipe["router_group_topk"]
    expert_topk = by_recipe["router_expert_topk"]
    weight_gather = by_recipe["router_weight_gather"]

    assert group_score.ports.input_shape.value == (tokens, 8, 8)
    assert group_score.ports.affine_realizations == ()
    assert group_score.local_shape == (tokens, 8)
    assert group_score.vector_ops == float(router_topk_work(tokens, 64, 8, "group_score"))
    assert group_topk.ports.input_shape.value == (tokens, 8)
    assert group_topk.local_shape == (tokens, 4)
    assert expert_topk.ports.input_shape.value == (tokens, 64)
    assert expert_topk.local_shape == (tokens, 8)
    assert produced_values(expert_topk)[0]["dtype"] == "int32"
    assert weight_gather.returns == ("weights", "ids")
    assert weight_gather.ports.topk_ids_producer.value == NodeId(expert_topk.op_id)
    assert tuple(v["output"] for v in produced_values(weight_gather)) == ("output", "weights", "ids")


def test_expert_overlap_received_value_and_column_split_combine_layout() -> None:
    dispatch = comm_op(
        op_id="s0.l0.dispatch", deps=("s0.l0.pack",), stage=0, layer=0, requests=("req",),
        family="alltoall", phase="decode", recipe="expert_dispatch",
        link_bytes=4096.0, shape=(8, 256), dtype="bf16",
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(4)),
    )
    dispatch_with_legacy = replace(
        dispatch, ports=replace(dispatch.ports, output_shape=Slot.of((8, 256))),
    )
    rx = declare_received_value(
        dispatch_with_legacy, dtype="fp8_e4m3", shape=(12, 128), row_bytes=128.0,
        storage="moe.rx:s0.l0.dispatch",
    )
    assert not rx.ports.output_shape.present
    assert rx.ports.output_layout.value.shape.value == (12, 128)
    assert rx.ports.output_layout.value.storage_shape.value == (12, 128)
    assert rx.ports.native_tensor_view.value.shape.value == (12, 128)
    assert rx.ports.native_tensor_view.value.layout.value.storage_shape.value == (12, 128)
    assert received_value_contract(rx)["shape"] == (12, 128)
    rx_val = produced_values(rx)[0]
    assert rx_val["logical_shape"] == [12, 128]
    assert rx_val["storage_shape"] == [12, 128]
    assert rx_val["write_bytes"] == 12 * 128 * 1.0

    # Probe 1b: SSA-style op with pre-existing tensor_outputs + legacy output_shape.
    ssa_layout = TensorLayoutDeclaration(
        shape=Slot.of((8, 256)), storage_shape=Slot.of((8, 256)), strides=(256, 1),
    )
    ssa_geom = TensorGeometry(
        PortName("output"), dtype=Slot.of(DTypeCode.BF16),
        shape=Slot.of((8, 256)), layout=Slot.of(ssa_layout),
    )
    dispatch_ssa = replace(
        dispatch, ports=OpPortContract(output_shape=Slot.of((8, 256)), tensor_outputs=(ssa_geom,)),
    )
    rx_ssa = declare_received_value(
        dispatch_ssa, dtype="fp8_e4m3", shape=(12, 128), row_bytes=128.0,
        storage="moe.rx:s0.l0.dispatch",
    )
    assert not rx_ssa.ports.output_shape.present
    assert rx_ssa.ports.tensor_outputs[0].shape.value == (12, 128)
    assert rx_ssa.ports.tensor_outputs[0].layout.value.storage_shape.value == (12, 128)
    rx_ssa_val = produced_values(rx_ssa)[0]
    assert rx_ssa_val["logical_shape"] == [12, 128]
    assert rx_ssa_val["storage_shape"] == [12, 128]
    assert rx_ssa_val["write_bytes"] == 12 * 128 * 1.0

    # Probe 2: combine with declare_received_value + strided native_tensor_view.layout.
    combine = comm_op(
        op_id="s0.l0.combine", deps=("s0.l0.expert_down",), stage=0, layer=0, requests=("req",),
        family="alltoall", phase="decode", recipe="expert_combine",
        link_bytes=8192.0, shape=(8, 256), dtype="bf16",
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(4)),
    )
    combine = declare_received_value(
        combine, dtype="bf16", shape=(8, 256), row_bytes=512.0, storage="moe.rx:s0.l0.combine",
    )
    combine = replace(
        combine, ports=replace(
            combine.ports,
            native_tensor_view=Slot.of(replace(
                combine.ports.native_tensor_view.value,
                layout=Slot.of(replace(combine.ports.native_tensor_view.value.layout.value, strides=(256, 1))),
            )),
        ),
    )
    parts, last_id = split_ep_alltoall_combine_overlap(
        combine, {"ep_alltoall": 1.0, "overlap": 0.5, "ep": 4.0},
        overlap_deps=("s0.l0.expert_down",), main_deps=("s0.l0.expert_down_overlap",),
    )
    assert len(parts) == 2 and last_id == "s0.l0.combine"
    for part in parts:
        assert part.local_shape == (8, 128) and part.padded_shape == (8, 128)
        assert not part.ports.output_shape.present
        assert part.ports.output_layout.value.shape.value == (8, 128)
        assert part.ports.output_layout.value.storage_shape.value == (8, 128)
        assert part.ports.native_tensor_view.value.shape.value == (8, 128)
        assert part.ports.native_tensor_view.value.layout.value.shape.value == (8, 128)
        assert part.ports.native_tensor_view.value.layout.value.storage_shape.value == (8, 128)
        assert part.ports.native_tensor_view.value.layout.value.strides == ()
        assert part.link_bytes == 4096.0
        assert part.execution.memory.payload_row_bytes.value == 256.0
        pv = produced_values(part)[0]
        assert pv["logical_shape"] == [8, 128]
        assert pv["storage_shape"] == [8, 128]
        assert pv["write_bytes"] == 2048.0

    # Probe 3: combine carrying legacy output_shape (no output_layout) must not double write_bytes.
    legacy_combine = replace(
        comm_op(
            op_id="s0.l0.combine_legacy", deps=("s0.l0.expert_down",), stage=0, layer=0,
            requests=("req",), family="alltoall", phase="decode", recipe="expert_combine",
            link_bytes=8192.0, shape=(8, 256), dtype="bf16",
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(4)),
        ),
        ports=OpPortContract(output_shape=Slot.of((8, 256))),
    )
    legacy_parts, _ = split_ep_alltoall_combine_overlap(
        legacy_combine, {"ep_alltoall": 1.0, "overlap": 0.5, "ep": 4.0},
        overlap_deps=("s0.l0.expert_down",), main_deps=("s0.l0.expert_down_overlap",),
    )
    for part in legacy_parts:
        assert not part.ports.output_shape.present
        assert part.ports.output_layout.value.shape.value == (8, 128)
        assert part.ports.output_layout.value.storage_shape.value == (8, 128)
        pv = produced_values(part)[0]
        assert pv["logical_shape"] == [8, 128]
        assert pv["storage_shape"] == [8, 128]
        assert pv["write_bytes"] == 2048.0

    # Probe 4: combine carrying tensor_outputs with embedded layout (and legacy output_shape).
    ssa_combine = replace(
        comm_op(
            op_id="s0.l0.combine_ssa", deps=("s0.l0.expert_down",), stage=0, layer=0,
            requests=("req",), family="alltoall", phase="decode", recipe="expert_combine",
            link_bytes=8192.0, shape=(8, 256), dtype="bf16",
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(4)),
        ),
        ports=OpPortContract(output_shape=Slot.of((8, 256)), tensor_outputs=(ssa_geom,)),
    )
    ssa_parts, _ = split_ep_alltoall_combine_overlap(
        ssa_combine, {"ep_alltoall": 1.0, "overlap": 0.5, "ep": 4.0},
        overlap_deps=("s0.l0.expert_down",), main_deps=("s0.l0.expert_down_overlap",),
    )
    for part in ssa_parts:
        assert not part.ports.output_shape.present
        assert part.ports.tensor_outputs[0].shape.value == (8, 128)
        assert part.ports.tensor_outputs[0].layout.value.shape.value == (8, 128)
        assert part.ports.tensor_outputs[0].layout.value.storage_shape.value == (8, 128)
        assert part.ports.tensor_outputs[0].layout.value.strides == ()
        pv = produced_values(part)[0]
        assert pv["logical_shape"] == [8, 128]
        assert pv["storage_shape"] == [8, 128]
        assert pv["write_bytes"] == 2048.0


@pytest.mark.parametrize(
    ("model", "quant", "dp", "tp", "ep", "enable_fused_mc2"),
    [
        ("glm-5.3-flash", "w8a8_mxfp8", 1, 4, 4, 3),
        ("kimi-k3.1-pro-w4a8-mxfp", None, 2, 2, 4, 2),
    ],
)
def test_live_glm53_and_kimi_k31_compile_and_conserve_work(
    model: str, quant: str | None, dp: int, tp: int, ep: int, enable_fused_mc2: int,
) -> None:
    case = (
        compose_case(model, _A5, options={
            "admission_mode": _PROBE, "layers": 4, "quant": quant,
            "dp": dp, "tp": tp, "ep": ep, "enable_fused_mc2": enable_fused_mc2,
            "installed_providers": ["cann_ops_transformer"],
        })
        if quant is not None
        else compose_case(model, _A5, options={
            "admission_mode": _PROBE, "layers": 4,
            "dp": dp, "tp": tp, "ep": ep, "enable_fused_mc2": enable_fused_mc2,
            "installed_providers": ["cann_ops_transformer"],
        })
    )
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(
        StepRequest("decode", 1, 512, 4, scope="model", admission_mode=_PROBE),
    )
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    work_check = plan.verify_work_conservation()
    assert work_check.present and work_check.value.is_clean
    assert spine.evaluate(plan).summary.step_span_ns > 0


def test_native_logical_moe_rewrites_and_subgraph_conservation() -> None:
    from mindie_agent.sim.ir.domain_types import SymbolName
    from mindie_agent.sim.ir.graph_rewriter import build_def_use_index
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import PortBindingRecord
    from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry, LogicalOpAttributes
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpExecutionContract,
        OpLoweringContract,
        OpMoeContract,
    )
    from mindie_agent.sim.prediction.frontend.expert_overlap import (
        declare_received_value_logical,
        split_ep_alltoall_combine_overlap_logical,
    )
    from mindie_agent.sim.prediction.frontend.moe_ffn_rewrite import (
        activation_quant_fusion_logical,
        gmm_swiglu_quant_fusion_logical,
        moe_tail_residual_fusion_logical,
        routed_expert_work_logical,
    )
    from mindie_agent.sim.prediction.frontend.moe_fusion import make_op_logical
    from mindie_agent.sim.prediction.frontend.moe_fusion_declarations import (
        declare_gate_up_fusion_group_logical,
    )
    from mindie_agent.sim.prediction.fusion_regions import (
        resolve_subgraph_groups_logical,
        retarget_layer_node,
    )

    # 1. Native SSA make_op_logical (routed + shared megamoe)
    routed_node = make_op_logical(
        op_id="s0.l0.unpack", deps=("s0.l0.norm2",), stage=0, layer=1, requests=("r0",),
        phase="decode", tokens=4, hidden=128, moe_inter=64, top_k=2, routed_rows=8.0,
        enable_fused_mc2=FUSED_MC2_ROUTED_MODE, ep=4,
        dispatch_link_bytes=512.0, combine_link_bytes=1024.0,
    )
    assert routed_node.semantic_kind == "grouped_gemm"
    assert routed_node.logical_outputs[0].shape == (4, 128)
    assert routed_node.sharding.comm_axis == Slot.of(AxisName("ep"))

    # 2. Native SSA routed_expert_work_logical + declare_gate_up_fusion_group_logical
    disp = LogicalOpNode(
        op_id="s0.l0.dispatch", semantic_kind="alltoall", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (16, 64), DTypeCode.INT8, 1024),),
        data_deps=(), control_deps=(), quant_role="alltoall",
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(4)),
    )
    gate = LogicalOpNode(
        op_id="s0.l0.expert_up", semantic_kind="grouped_gemm", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (16, 64), DTypeCode.INT8, 1024),),
        logical_outputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 4096),),
        data_deps=("s0.l0.dispatch",), control_deps=(), quant_role="grouped_gemm",
        input_producers=((0, "s0.l0.dispatch", "output"),),
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(16, 128, 64))),
        quant=OpQuantContract(
            input_format=Slot.of("int8"), weight_format=Slot.of("int8"),
            output_format=Slot.of("bf16"), activation_format=Slot.of(DTypeCode.INT8),
            activation_scale_format=Slot.of("fp32"),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(program_kind=Slot.of("matmul")),
            matrix=Slot.of(MatrixExecutionDeclaration(matrix_shape=Slot.of((16, 128, 64)))),
        ),
    )
    routed_gate = routed_expert_work_logical(
        gate, n=128, k=64, weights=4096.0, weight_kind="gate_up", local_rows=16.0,
        active_experts=4.0, local_experts=8, local_ep_rank=0, routing_realization=None,
        routing_metadata=(), routing_valid_tokens=4, matrix_capacity_rows=64,
    )
    assert routed_gate.execution.matrix.value.matrix_capacity_rows == Slot.of(64)
    assert routed_gate.execution.moe.expert_slot_weight_kind == Slot.of("gate_up")

    act = LogicalOpNode(
        op_id="s0.l0.expert_act", semantic_kind="swiglu", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 4096),),
        logical_outputs=(TensorSpec("output", (16, 64), DTypeCode.BF16, 2048),),
        data_deps=("s0.l0.expert_up",), control_deps=(), quant_role="swiglu",
        input_producers=((0, "s0.l0.expert_up", "output"),),
    )
    quant_n = LogicalOpNode(
        op_id="s0.l0.expert_down.quantize", semantic_kind="quantize", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (16, 64), DTypeCode.BF16, 2048),),
        logical_outputs=(
            TensorSpec("payload", (16, 64), DTypeCode.INT8, 1024),
            TensorSpec("activation_scales", (16,), DTypeCode.FP32, 64),
        ),
        data_deps=("s0.l0.expert_act",), control_deps=(), quant_role="quantize",
        input_producers=((0, "s0.l0.expert_act", "output"),),
        ports=OpPortContract(primary_output=Slot.of(PortName("payload"))),
        quant=OpQuantContract(
            input_format=Slot.of("bf16"), output_format=Slot.of("int8"),
            activation_group_size=Slot.of(64), activation_scale_format=Slot.of("fp32"),
            activation_scale_shape=Slot.of((16,)), activation_scale_bytes=Slot.of(64.0),
        ),
    )
    down = LogicalOpNode(
        op_id="s0.l0.expert_down", semantic_kind="grouped_gemm", layer_idx=0, role="decode",
        logical_inputs=(
            TensorSpec("payload", (16, 64), DTypeCode.INT8, 1024),
            TensorSpec("activation_scales", (16,), DTypeCode.FP32, 64),
        ),
        logical_outputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 4096),),
        data_deps=("s0.l0.expert_down.quantize",), control_deps=(), quant_role="grouped_gemm",
        input_producers=((0, "s0.l0.expert_down.quantize", "payload"), (1, "s0.l0.expert_down.quantize", "activation_scales")),
        ports=OpPortContract(input_bindings=Slot.of((
            PortBindingRecord(NodeId("s0.l0.expert_down.quantize"), PortName("payload")),
            PortBindingRecord(NodeId("s0.l0.expert_down.quantize"), PortName("activation_scales")),
        ))),
        quant=OpQuantContract(
            input_format=Slot.of("int8"), weight_format=Slot.of("int8"),
            output_format=Slot.of("bf16"), activation_format=Slot.of(DTypeCode.INT8),
            activation_scale_format=Slot.of("fp32"), activation_scale_bytes=Slot.of(64.0),
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(program_kind=Slot.of("matmul"))),
    )
    case = compose_case("deepseek-v3.2", "Ascend910_9362", options={"admission_mode": _PROBE, "layers": 1, "quant": "w8a8"})
    declared, _, _ = declare_gate_up_fusion_group_logical(
        nodes=(disp, routed_gate, act, quant_n, down), runtime=case.runtime, prefix="s0.l0",
        activation=act, gate_nodes=(routed_gate,), gate=routed_gate, down=down,
        local_experts=8, latent=64, expert_width=64, routing_metadata=(), model=case.model,
    )
    assert any(g.role == Slot.of("grouped_gate_up_activation_quant") for g, _, _ in resolve_subgraph_groups_logical(declared))

    # 3. Native SSA activation_quant_fusion_logical + gmm_swiglu_quant_fusion_logical via ir.graph_rewriter
    aq_fused = activation_quant_fusion_logical(declared, "bf16")
    aq_by_id = {n.op_id: n for n in aq_fused}
    assert "s0.l0.expert_act" not in aq_by_id
    assert aq_by_id["s0.l0.expert_down.quantize"].data_deps == ("s0.l0.expert_up",)
    assert NodeId("s0.l0.expert_down") in build_def_use_index(aq_fused)[NodeId("s0.l0.expert_down.quantize")]

    gmm_fused = gmm_swiglu_quant_fusion_logical(aq_fused, "bf16")
    gmm_by_id = {n.op_id: n for n in gmm_fused}
    assert gmm_by_id["s0.l0.expert_up"].execution.fusion.activation_fusion_mode == Slot.of("declared_onchip_handoff")
    assert gmm_by_id["s0.l0.expert_down.quantize"].execution.fusion.activation_fusion_mode == Slot.of("declared_onchip_handoff")

    # 3b. Cross-stream MSO control edge on expert_act must NOT block activation_quant + gmm_swiglu_quant fusion
    #     and must rewrite shared.swiglu's control edge with rewritten_from='s0.l0.expert_act'.
    from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord
    shared_swiglu = LogicalOpNode(
        op_id="s0.l0.shared.swiglu", semantic_kind="swiglu", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 4096),),
        logical_outputs=(TensorSpec("output", (16, 64), DTypeCode.BF16, 2048),),
        data_deps=("s0.l0.dispatch",), control_deps=("s0.l0.expert_act",), quant_role="swiglu",
        input_producers=((0, "s0.l0.dispatch", "output"),), stream="shared_expert",
        ports=OpPortContract(control_edges=Slot.of((ControlEdgeRecord(NodeId("s0.l0.expert_act")),))),
    )
    mso_fused = gmm_swiglu_quant_fusion_logical((*declared, shared_swiglu), "bf16")
    mso_by_id = {n.op_id: n for n in mso_fused}
    assert "s0.l0.expert_act" not in mso_by_id
    assert mso_by_id["s0.l0.expert_up"].execution.fusion.activation_fusion_mode == Slot.of("declared_onchip_handoff")
    assert mso_by_id["s0.l0.expert_down.quantize"].execution.fusion.activation_fusion_mode == Slot.of("declared_onchip_handoff")
    assert mso_by_id["s0.l0.expert_down.quantize"].execution.lowering.kernel == Slot.of(SymbolName("aclnnSwiGluQuant"))
    rewired_shared = mso_by_id["s0.l0.shared.swiglu"]
    assert rewired_shared.control_deps == ("s0.l0.expert_down.quantize",)
    assert rewired_shared.ports.control_edges.value == (
        ControlEdgeRecord(NodeId("s0.l0.expert_down.quantize"), rewritten_from=Slot.of(NodeId("s0.l0.expert_act"))),
    )

    # 4. Native SSA moe_tail_residual_fusion_logical
    shared_add = LogicalOpNode(
        op_id="s0.l0.shared_join", semantic_kind="add", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 4096), TensorSpec("output", (16, 128), DTypeCode.BF16, 4096)),
        logical_outputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 4096),),
        data_deps=("s0.l0.expert_down", "s0.l0.dispatch"), control_deps=(), quant_role="add",
        input_producers=((0, "s0.l0.expert_down", "output"), (1, "s0.l0.dispatch", "output")),
        execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("shared_join"))),
    )
    tail_res = LogicalOpNode(
        op_id="s0.l0.ffn_res", semantic_kind="elementwise", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 4096), TensorSpec("output", (16, 128), DTypeCode.BF16, 4096)),
        logical_outputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 4096),),
        data_deps=("s0.l0.shared_join", "s0.l0.dispatch"), control_deps=(), quant_role="residual",
        input_producers=((0, "s0.l0.shared_join", "output"), (1, "s0.l0.dispatch", "output")),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Add")), structure_role=Slot.of("residual"))),
    )
    tail_fused = moe_tail_residual_fusion_logical((disp, down, shared_add, tail_res), "bf16")
    tail_by_id = {n.op_id: n for n in tail_fused}
    assert "s0.l0.shared_join" not in tail_by_id and "s0.l0.ffn_res" in tail_by_id

    # 5. Native SSA expert_overlap + retarget_layer_node
    rx_node = declare_received_value_logical(
        disp, dtype="bf16", shape=(8, 256), row_bytes=512.0, storage="moe.rx:s0.l0.dispatch",
    )
    parts_l, last_l = split_ep_alltoall_combine_overlap_logical(
        rx_node, {"ep_alltoall": 1.0, "overlap": 0.5, "ep": 4.0},
        overlap_deps=("s0.l0.expert_down",), main_deps=("s0.l0.expert_down_overlap",),
    )
    assert len(parts_l) == 2 and last_l == "s0.l0.dispatch"
    assert all(p.logical_outputs[0].shape == (8, 128) for p in parts_l)
    retargeted = retarget_layer_node(
        down, src_pfx="s0.l0", src_layer=0, src_prev="s0.l0.dispatch",
        dst_pfx="s0.l1", dst_layer=1, dst_prev="s0.l0.ffn_res",
    )
    assert retargeted.op_id == "s0.l1.expert_down" and retargeted.layer_idx == 1
    assert retargeted.data_deps == ("s0.l1.expert_down.quantize",)
