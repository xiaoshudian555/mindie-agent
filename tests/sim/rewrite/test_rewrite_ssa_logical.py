# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests and permanent hygiene ratchets for pure SSA rewrite/."""
from __future__ import annotations

import ast
import re
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.graph_rewriter import build_def_use_index
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import RewriteExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    CollectiveSemantics,
    LinearSemantics,
    NormPointwiseSemantics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.rewrite import (
    Edit,
    FuseRegion,
    HoistOrDeduplicate,
    KernelBoundary,
    OpRef,
    RewritePlan,
    ScenarioRequest,
    apply_plan_logical,
    build_dual_inputs_logical,
    compile_step_logical,
    empty_plan,
    evaluate_rewrites_logical,
    finalize_plan_logical,
    intern_step_archetypes_logical,
    prepare_scenario,
    resolve_scenario,
    verify_plan_logical,
)
from mindie_agent.sim.rewrite.catalog_replay import bind_catalog_recipe_logical
from mindie_agent.sim.rewrite.dual_cert import semantic_vector_operations_logical
from mindie_agent.sim.rewrite.oracle import _as_bound_programs
from mindie_agent.sim.rewrite.step_compiler import (
    logical_node_to_opspec,
    with_node_implementation,
)
from mindie_agent.sim.rewrite.verify import AlgebraicTrait, classify_node_traits_logical
from mindie_agent.sim.schema.stack import SimulationAdmissionMode
from mindie_agent.sim.schema.step import LoweringRequest, StepRequest
from mindie_agent.sim.templates.contracts import CatlassKernelSpec

pytestmark = pytest.mark.tier0

_REWRITE_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "rewrite"
_FORBIDDEN_RECIPE_PATTERN = re.compile(r"\.recipe\b|\bsource_recipe\b|\brecipe=")
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_STEP = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=16, scope="model")


def _norm_sem(kind: str) -> NormPointwiseSemantics:
    return NormPointwiseSemantics(
        op_kind="rmsnorm" if kind == "rmsnorm" else "pointwise",
        eps=Slot.of(1e-6) if kind == "rmsnorm" else EMPTY_SLOT,
        gamma_offset=0.0,
        has_weight=kind == "rmsnorm",
        has_norm_bias=False,
        residual_order="none",
        gated_norm_order="none",
        variance_reduction=Slot.of(LinearSemantics().reduction) if kind == "rmsnorm" else EMPTY_SLOT,
        activation=ActivationScalarSpec("silu" if kind == "silu" else "none"),
        cast_spec=EMPTY_SLOT,
    )


@pytest.fixture(scope="module")
def qwen_case():
    case = compose_case(
        "qwen3-32b", "A5",
        options={"admission_mode": _PROBE, "tp": 2, "layers": 1, "quant": "bf16", "runtime_stack": "vllm_ascend"},
    )
    return replace(case, runtime=replace(case.runtime, gpu_memory_utilization=0.9))


@pytest.fixture(scope="module")
def qwen_scenario(qwen_case):
    return resolve_scenario(qwen_case, _STEP)


def test_rewrite_package_zero_recipe_string_dispatch_ratchet() -> None:
    """Permanent ratchet: zero `.recipe`, `source_recipe`, or `recipe=` in rewrite/."""
    py_files = sorted(_REWRITE_DIR.glob("*.py"))
    assert len(py_files) == 11
    regex_hits: list[str] = []
    ast_hits: list[str] = []
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _FORBIDDEN_RECIPE_PATTERN.search(line):
                regex_hits.append(f"{path.name}:{lineno}: {line.strip()}")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "recipe":
                ast_hits.append(f"{path.name}:{node.lineno}: attr=.recipe")
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "recipe":
                        ast_hits.append(f"{path.name}:{node.lineno}: kw=recipe")
    assert regex_hits == []
    assert ast_hits == []


def test_compile_step_logical_and_apply_plan_logical_identity(qwen_case, qwen_scenario) -> None:
    _, compiled_ranks = compile_step_logical(qwen_case, LoweringRequest(step=Slot.of(_STEP)))
    assert compiled_ranks
    assert qwen_scenario.logical_nodes
    rank0, nodes0 = qwen_scenario.logical_nodes[0]
    assert rank0 == 0
    assert len(nodes0) > 0
    assert all(isinstance(node, LogicalOpNode) for node in nodes0)

    plan = empty_plan(qwen_scenario.base_graph_sha256, qwen_scenario.framing_sha256)
    applied = apply_plan_logical(plan, qwen_scenario)
    assert len(applied.logical_nodes) == len(qwen_scenario.logical_nodes)
    assert [n.op_id for n in applied.logical_nodes[0][1]] == [n.op_id for n in nodes0]

    users = build_def_use_index(applied.logical_nodes[0][1])
    assert len(users) > 0

    receipt = verify_plan_logical(qwen_scenario, applied, scope="archetype")
    assert all(gate.passed for gate in receipt.gates)


def test_apply_plan_logical_fuse_region_rewires_ssa_ports(qwen_scenario) -> None:
    shape = (1, 128)
    tspec = TensorSpec("output", shape, DTypeCode.BF16, 256)
    n0 = LogicalOpNode(
        op_id="stage0.in",
        semantic_kind="add",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(tspec,),
        data_deps=(),
        control_deps=(),
        quant_role="add",
        semantics=Slot.of(_norm_sem("add")),
        execution=OpExecutionContract(lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(aiv_ops=128.0)))),
        stage=0,
    )
    n1 = LogicalOpNode(
        op_id="stage0.norm",
        semantic_kind="rmsnorm",
        layer_idx=0,
        role="decode",
        logical_inputs=(TensorSpec("x", shape, DTypeCode.BF16, 256),),
        logical_outputs=(tspec,),
        data_deps=("stage0.in",),
        control_deps=(),
        quant_role="rmsnorm",
        semantics=Slot.of(_norm_sem("rmsnorm")),
        input_producers=((0, "stage0.in", "output"),),
        execution=OpExecutionContract(lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(aiv_ops=256.0)))),
        stage=0,
    )
    n2 = LogicalOpNode(
        op_id="stage0.tail",
        semantic_kind="silu",
        layer_idx=0,
        role="decode",
        logical_inputs=(TensorSpec("x", shape, DTypeCode.BF16, 256),),
        logical_outputs=(tspec,),
        data_deps=("stage0.norm",),
        control_deps=(),
        quant_role="silu",
        semantics=Slot.of(_norm_sem("silu")),
        input_producers=((0, "stage0.norm", "output"),),
        execution=OpExecutionContract(lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(aiv_ops=128.0)))),
        stage=0,
    )
    fuse = FuseRegion(
        members=(OpRef("atom", "stage0.in"), OpRef("atom", "stage0.norm")),
        preserve_ports=(),
        kernel_boundaries=(
            KernelBoundary("add_rmsnorm", (OpRef("atom", "stage0.in"), OpRef("atom", "stage0.norm"))),
        ),
        fusion_tier="K1",
    )
    plan = RewritePlan(
        base_graph_sha256=qwen_scenario.base_graph_sha256,
        framing_sha256=qwen_scenario.framing_sha256,
        edits=(Edit("fuse_norm", operation=fuse),),
    )
    applied = apply_plan_logical(plan, qwen_scenario, logical_ranks=((0, (n0, n1, n2)),), project_executable=False)
    rank_nodes = applied.logical_nodes[0][1]
    assert [n.op_id for n in rank_nodes] == ["rewrite:fuse_norm", "stage0.tail"]
    fused_node, tail_node = rank_nodes
    assert fused_node.semantic_kind == "rewrite_fused"
    assert fused_node.execution.lowering.abi_id == Slot.of("add_rmsnorm")
    assert fused_node.execution.lowering.implementation == Slot.of("add_rmsnorm")
    assert "rewrite:fuse_norm" in tail_node.data_deps
    assert applied.absorbed_by_region() == {"rewrite:fuse_norm": ("stage0.in", "stage0.norm")}


def test_apply_plan_logical_hoist_cse_deduplicates_ssa_nodes(qwen_scenario) -> None:
    shape = (1, 128)
    tspec = TensorSpec("output", shape, DTypeCode.BF16, 256)
    src = LogicalOpNode(
        op_id="src",
        semantic_kind="rmsnorm",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(tspec,),
        data_deps=(),
        control_deps=(),
        quant_role="rmsnorm",
        semantics=Slot.of(_norm_sem("rmsnorm")),
        stage=0,
    )
    pure_exec = OpExecutionContract(rewrite=Slot.of(RewriteExecutionDeclaration(pure=Slot.of(True))))
    dup_a = LogicalOpNode(
        op_id="cast_a",
        semantic_kind="silu",
        layer_idx=0,
        role="decode",
        logical_inputs=(TensorSpec("x", shape, DTypeCode.BF16, 256),),
        logical_outputs=(tspec,),
        data_deps=("src",),
        control_deps=(),
        quant_role="silu",
        semantics=Slot.of(_norm_sem("silu")),
        input_producers=((0, "src", "output"),),
        execution=pure_exec,
        stage=0,
    )
    dup_b = replace(dup_a, op_id="cast_b")
    consumer = LogicalOpNode(
        op_id="sink",
        semantic_kind="add",
        layer_idx=0,
        role="decode",
        logical_inputs=(TensorSpec("a", shape, DTypeCode.BF16, 256), TensorSpec("b", shape, DTypeCode.BF16, 256)),
        logical_outputs=(tspec,),
        data_deps=("cast_a", "cast_b"),
        control_deps=(),
        quant_role="add",
        semantics=Slot.of(_norm_sem("add")),
        input_producers=((0, "cast_a", "output"), (1, "cast_b", "output")),
        stage=0,
    )
    hoist = HoistOrDeduplicate(
        targets=(OpRef("atom", "cast_a"), OpRef("atom", "cast_b")),
        scope="intra_step",
    )
    plan = RewritePlan(
        base_graph_sha256=qwen_scenario.base_graph_sha256,
        framing_sha256=qwen_scenario.framing_sha256,
        edits=(Edit("cse_silu", operation=hoist),),
    )
    applied = apply_plan_logical(
        plan, qwen_scenario, logical_ranks=((0, (src, dup_a, dup_b, consumer)),), project_executable=False,
    )
    ids = [n.op_id for n in applied.logical_nodes[0][1]]
    assert ids == ["src", "cast_a", "sink"]
    sink_node = applied.logical_nodes[0][1][-1]
    assert sink_node.data_deps == ("cast_a",)
    assert all(prod_id == "cast_a" for _, prod_id, _ in sink_node.input_producers)


def test_classify_node_traits_and_semantic_vector_ops_logical() -> None:
    mat_node = LogicalOpNode(
        op_id="proj",
        semantic_kind="gemm",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (16, 64, 128), DTypeCode.BF16, 16 * 64 * 2),),
        data_deps=(),
        control_deps=(),
        quant_role="gemm",
        semantics=Slot.of(LinearSemantics()),
        stage=0,
    )
    norm_node = LogicalOpNode(
        op_id="norm",
        semantic_kind="rmsnorm",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 16 * 128 * 2),),
        data_deps=("proj",),
        control_deps=(),
        quant_role="rmsnorm",
        semantics=Slot.of(_norm_sem("rmsnorm")),
        stage=0,
    )
    comm_node = LogicalOpNode(
        op_id="ar",
        semantic_kind="allreduce",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (16, 128), DTypeCode.BF16, 16 * 128 * 2),),
        data_deps=("norm",),
        control_deps=(),
        quant_role="allreduce",
        semantics=Slot.of(CollectiveSemantics(collective_kind="allreduce", comm_domain="tp", ordered_group_ranks=(0, 1))),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp"))),
        stage=0,
    )
    assert classify_node_traits_logical(mat_node).trait == AlgebraicTrait.BILINEAR_MATMUL
    assert classify_node_traits_logical(norm_node).trait == AlgebraicTrait.ROW_REDUCTION
    comm_trait = classify_node_traits_logical(comm_node)
    assert comm_trait.trait == AlgebraicTrait.ASSOCIATIVE_COLLECTIVE
    assert comm_trait.collective_op == "SUM"
    assert semantic_vector_operations_logical(norm_node) > 0


def test_bind_catalog_recipe_logical_catlass_k2(qwen_scenario) -> None:
    shape = (128, 128, 128)
    flops = float(2 * 128**3)
    node = LogicalOpNode(
        op_id="gemm_ssa",
        semantic_kind="gemm",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", shape, DTypeCode.BF16, 128 * 128 * 2),),
        data_deps=(),
        control_deps=(),
        quant_role="gemm",
        semantics=Slot.of(LinearSemantics()),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(resource_work=Slot.of(ResourceWorkTerms(aic_flops=(("bf16", flops),)))),
        ),
        stage=0,
    )
    dp = qwen_scenario.datapath
    _, summary = bind_catalog_recipe_logical(
        node, (node,), dp, tier="K2", identifier="catlass.basic_pingpong",
        params=(), limits=(dp.aic_count, dp.aiv_count), die=0, replica=0,
    )
    assert summary.tier == "K2"
    assert isinstance(summary.spec.value, CatlassKernelSpec)
    assert summary.issued_cube_flops_by_dtype == (("bf16", flops),)


def test_oracle_logical_ssa_end_to_end_and_typed_replay_programs(qwen_case) -> None:
    req = ScenarioRequest(qwen_case, _STEP)
    dossier = prepare_scenario(req)
    assert dossier.archetypes
    assert all(arch.nodes for arch in dossier.archetypes)

    nodes0 = dossier.handle.scenario.logical_nodes[0][1]
    interned = intern_step_archetypes_logical(nodes0)
    assert interned
    assert all(arch.nodes for arch in interned)

    empty = dossier.unmerge_plan
    batch = evaluate_rewrites_logical(dossier.handle, (empty,))
    assert len(batch.results) == 1
    assert batch.results[0].status == "ok"

    full = finalize_plan_logical(dossier.handle, empty)
    assert full.wall_ns > 0
    assert all(gate.passed for gate in full.verification.gates)

    program, dag, _names = build_dual_inputs_logical(dossier.handle.scenario, applied=full.applied)
    assert program.num_resources > 0
    assert len(dag.node_quantum_ns) > 0

    # Verify _BoundPrograms dispatches purely via lowering.implementation (zero legacy recipe field).
    base_book = CanonicalOriginSpine.leaf_replay_recipes(qwen_case, Slot.of(qwen_case.runtime.kernels))
    sentinel = CanonicalOriginSpine.RingCollective()
    bound = _as_bound_programs(base_book).with_bindings({"ssa_custom_ring": sentinel})
    tagged_node = with_node_implementation(nodes0[0], "ssa_custom_ring")
    bridged_op = logical_node_to_opspec(tagged_node)
    assert bound.select(bridged_op) is sentinel
    # Confirm clean typed port reference construction works on SSA output ports.
    assert PortName(tagged_node.logical_outputs[0].name).value != ""
    assert NodeId(tagged_node.op_id).value == tagged_node.op_id
