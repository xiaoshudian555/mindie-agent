# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Transactional interpretation of declarative graph edits over SSA LogicalOpNodes.

[Role] Bind a rewrite plan to its frozen scenario and transform rank-local SSA
  ``LogicalOpNode`` DAGs via ``mindie_agent.sim.ir.graph_rewriter``.
[Invariants] Edits run in stable dependency order. Failed edits publish no graph.
  All core rewrites run on one pure SSA ``LogicalOpNode`` implementation with thin
  ``# TEMP_B2_TO_B4_BRIDGE`` adapters at unmigrated ``OpSpec`` boundaries.
[Timeouts & Locks] Per-call scratch state, with no shared mutation or locks.
[Side-Effect Policy] Read-only lowering and immutable replacement records.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from copy import copy
from dataclasses import asdict, dataclass, replace
from graphlib import CycleError, TopologicalSorter
from heapq import heappop, heappush
from math import isfinite
from types import EllipsisType, MappingProxyType, SimpleNamespace
from typing import Literal, Protocol, TypeVar

from mindie_agent.core.memo_scope import memoized_operation
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import NodeId, PortName, domain_id_text
from mindie_agent.sim.ir.domain_types import KernelId, dtype_flop_entries
from mindie_agent.sim.ir.graph_rewriter import (
    PortRef as GraphPortRef,
)
from mindie_agent.sim.ir.graph_rewriter import (
    build_def_use_index,
    replace_subgraph,
    replace_subgraph_nodes,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    RewriteExecutionDeclaration,
    TilePipelineDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.runtime.tile_solver import (
    AIC_POOLS,
    AIV_POOLS,
    ALGORITHM_LADDER_RANK,
    DEFAULT_INST_BLOCK_DIM,
    DEFAULT_POOL_GRANULE_BYTES,
    AlgorithmKind,
    LiveBufferSpec,
    OwnerPoolPeak,
    TileCandidate,
    TileInfeasibleError,
    TilePipelineSpec,
    TileShape,
    TileSolution,
    _pool_peak_bytes,
    solve,
)
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import (
    DatapathCapabilitySpec,
    datapath_for_die,
    ub_peer_edges_for_rank,
)
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.physical_mechanisms import MAIN_STREAM, StreamLane, StreamPlan
from mindie_agent.sim.schema.scenario import ScenarioContract
from mindie_agent.sim.schema.stack import RuntimeQuantPlan
from mindie_agent.sim.schema.step import LoweringRequest, PrimitiveTableLike, RankOps, StepRequest
from mindie_agent.sim.schema.subgraphs import SemanticRegion
from mindie_agent.sim.templates.contracts import BilinearContractionSpec

from .raw_eager import raw_eager_case
from .schema import (
    CollectiveTransform,
    Edit,
    FuseRegion,
    FusionTier,
    HoistOrDeduplicate,
    OpRef,
    PipelineTiles,
    PortRef,
    QuantizeContract,
    RewritePlan,
    SelectTemplate,
    StreamSchedule,
    TemplateParameter,
    TemplateTier,
    VariantRef,
    WeightPrefetch,
    _edit_dependencies,
    _edit_transactions,
    _json_digest,
    _validate_port_ref,
    plan_sha256,
)
from .schema import (
    _digest_default as _schema_digest_default,
)
from .schema import (
    _references as _schema_references,
)
from .step_compiler import (
    LogicalRankNodes,
    PreparedStep,
    StepCompiler,
    _BridgeWork,
    _extract_logical_ranks,
    _node_family_label,
    _PrimitiveTrainingStore,
    _resolve_dtype_code,
    _step_phase_default,
    _tensor_logical_bytes,
    compile_step_logical,
    logical_control_deps,
    logical_input_port_entries,
    logical_node_to_opspec,
    logical_operand_ports,
    logical_ranks_to_rank_ops,
    node_deps,
    node_dtype,
    node_flops,
    node_hbm_bytes,
    node_link_bytes,
    node_link_scope,
    node_matrix_flops,
    node_mte2_bytes,
    node_mte3_bytes,
    node_precision_abi,
    node_returns,
    node_shape,
    node_vector_ops,
    opspecs_to_logical_nodes,
)
from .step_compiler import compile_step as _compile_step

_Collected = TypeVar("_Collected")
_Key = TypeVar("_Key")
_PortKey = tuple[str, str, int]
_PortNames = dict[_PortKey, str]
_EditOutcome = tuple[tuple[str, ...], tuple[str, ...]]
_SiblingKey = tuple[
    tuple[tuple[str, str, int], ...], int, int, str, int | None, str, str,
    tuple[str, str], tuple[str, str, str, str], str,
]


class _CanonicalPrimitiveTable(PrimitiveTableLike, Protocol):
    @property
    def canonical_envelope_sha256(self) -> Callable[[], str] | str | None: ...


_PrimitiveTableInput = _CanonicalPrimitiveTable | Literal[False] | None


class _StepCompile(Protocol):
    def __call__(
        self, case: Case, request: LoweringRequest, *, spine: StepCompiler | None = None,
    ) -> PreparedStep: ...


compile_step: _StepCompile = _compile_step
_step_request_dict: Callable[[StepRequest], dict[str, JsonValue]] = asdict


def _unique_keys(values: Iterable[_Key]) -> dict[_Key, None]:
    return {key: None for key in values}


bind_stream_owners = CanonicalOriginSpine.bind_stream_owners
lower_stream_edges = CanonicalOriginSpine.lower_stream_edges

_LOGGER = logging.getLogger(__name__)

DEFAULT_STACK_ID = ""
DISABLED_PRIMITIVE_TABLE_TOKEN = "__primitive_table_disabled__"
_EMPTY_BACKING = MatrixBackingDeclaration()
_EMPTY_MATRIX = MatrixExecutionDeclaration()
_EMPTY_OPERANDS = OperandExecutionDeclaration()
_EMPTY_REWRITE = RewriteExecutionDeclaration()
_EMPTY_TRANSPORT = TransportExecutionDeclaration()
_EMPTY_COLLECTIVE = CollectiveExecutionDeclaration()
_SIMT_BACKENDS = frozenset({"tilelang_simt", "tla_simt"})
_FP32_UPCAST_BYTES = 4
_POINTWISE_TILE_ELEMS = 128
_BLOCK_QUANT_TILE_ELEMS = 256
_L1_TILE_K_ELEMS = 64
_L0C_TILE_ELEMS = 128
_GEMM_SHAPE_RANK = 3
_ROW_REDUCTION_FAMILIES = frozenset({
    "rmsnorm", "layernorm", "add_rmsnorm", "add_rmsnorm_quant", "rmsnorm_quant",
    "softmax", "quantize", "dequant_swiglu_quant", "swiglu_quantize", "situ_quantize",
    "norm_gate", "reduce", "reducemean", "attention_residual", "mhc", "norm", "l2norm",
})
_DBO_FAMILIES = frozenset({
    "grouped_moe", "grouped_gemm", "moe_gemm", "routed_moe",
    "mc2", "mc2_protocol", "moe", "alltoall", "dispatch", "combine",
})
_COLLECTIVE_FAMILIES = _DBO_FAMILIES | {
    "collective", "allreduce", "all_reduce", "allgather", "all_gather",
    "reduce_scatter", "alltoallv", "p2p", "send", "recv",
}
_HOST_SYNC_FAMILIES = frozenset({"eager_split_barrier", "d2h_sync", "host_d2h_sync"})
_NON_DATA_PRODUCER_FAMILIES = _HOST_SYNC_FAMILIES | frozenset({
    "barrier", "event", "sync", "control", "acceptance",
})
_NON_ACTIVATION_ROLES = frozenset({"weight", "control", "barrier", "event"})
_GROUPED_MATMUL_FAMILIES = frozenset({"grouped_gemm", "grouped_matmul", "grouped_moe", "moe_gemm", "routed_moe"})
_FLOAT_PRECISION_DTYPES = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_QUANT_PRECISION_DTYPES = frozenset({
    "int8", "int4", "w8a8", "w4a8", "fp8", "fp8_e4m3", "fp8_e5m2",
    "mxfp8", "mxfp4", "fp4", "fp4_e2m1",
})


@dataclass(frozen=True, slots=True)
class ResolvedScenario:
    case: Case
    step: StepRequest
    stack_id: str
    base_graph_sha256: str
    framing_sha256: str
    scenario_sha256: str
    atomic_step: PreparedStep
    mainline_step: PreparedStep
    atomic_ops: tuple[RankOps, ...]
    datapath: DatapathCapabilitySpec
    scenario_contract: ScenarioContract
    runtime_quant_plan: RuntimeQuantPlan
    stream_plans: tuple[StreamPlan, ...] = ()
    die_placements: tuple[tuple[int, tuple[int, int]], ...] = ()
    bilinear_contractions: tuple[BilinearContractionSpec, ...] = ()
    primitive_table: _PrimitiveTableInput = None
    semantic_regions: tuple[SemanticRegion, ...] = ()
    logical_nodes: tuple[LogicalRankNodes, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_contract, ScenarioContract):
            raise ModelingError("resolved_scenario_missing_scenario_contract")
        if not isinstance(self.runtime_quant_plan, RuntimeQuantPlan):
            raise ModelingError("resolved_scenario_missing_runtime_quant_plan")


@dataclass(frozen=True, slots=True)
class EditReceipt:
    edit_id: str
    opcode: str
    status: Literal["applied", "noop", "rejected"]
    affected_ops: tuple[str, ...]
    detail: str = ""


@dataclass(frozen=True, slots=True)
class PrefetchLease:
    edit_id: str
    target_op: str
    port_name: str
    window_anchor_op: str
    pool: Literal["l1"]
    max_bytes: int
    replica: int = 0
    physical_units: int = 0
    physical_unit_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class TemplateBinding:
    edit_id: str
    target_op: str
    tier: TemplateTier
    template_id: str
    params: tuple[TemplateParameter, ...]
    replica: int = 0


@dataclass(frozen=True, slots=True)
class TileBinding:
    edit_id: str
    target_op: str
    cohort_split: Literal["none", "dbo_2cohort"]
    tile_spec: TilePipelineSpec | VariantRef | None
    replica: int = 0


@dataclass(frozen=True, slots=True)
class CollectiveRewriteRecord:
    edit_id: str
    target_op: str
    mode: str
    topology_route: str
    replica: int = 0


@dataclass(frozen=True, slots=True)
class EditHandle:
    edit_id: str
    op_ids: tuple[str, ...]

    def __iter__(self) -> Iterator[str | tuple[str, ...]]:
        return iter((self.edit_id, self.op_ids))


@dataclass(frozen=True, slots=True)
class AbsorbedRegion:
    region_id: str
    atom_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RegionTier:
    region_id: str
    tier: FusionTier


@dataclass(frozen=True, slots=True)
class InPlaceAlias:
    source_id: str
    writer_id: str


@dataclass(frozen=True, slots=True)
class AppliedPlan:
    plan: RewritePlan
    plan_sha256: str
    scenario_sha256: str
    executable: tuple[RankOps, ...]
    streams: tuple[StreamPlan, ...]
    handles: tuple[EditHandle, ...]
    edit_receipts: tuple[EditReceipt, ...]
    absorbed_atoms: tuple[AbsorbedRegion, ...]
    prefetch_leases: tuple[PrefetchLease, ...]
    template_bindings: tuple[TemplateBinding, ...]
    tile_bindings: tuple[TileBinding, ...]
    hoisted_load_time: tuple[str, ...]
    elided_d2h_ops: tuple[str, ...]
    quant_contracts: tuple[QuantizeContract, ...]
    collective_rewrites: tuple[CollectiveRewriteRecord, ...]
    region_tiers: tuple[RegionTier, ...] = ()
    in_place_aliases: tuple[InPlaceAlias, ...] = ()
    credit_edges: tuple[tuple[str, str, int], ...] = ()
    hoisted_load_time_sites: tuple[tuple[int, str], ...] = ()
    elided_d2h_sites: tuple[tuple[int, str], ...] = ()
    logical_nodes: tuple[LogicalRankNodes, ...] = ()

    def absorbed_by_region(self) -> dict[str, tuple[str, ...]]:
        return {entry.region_id: entry.atom_ids for entry in self.absorbed_atoms}


def die_placements_for_case(case: Case) -> tuple[tuple[int, tuple[int, int]], ...]:
    """Return canonical ``(die_rank, (replica, pp_stage))`` tuples for a case."""
    parallel = case.runtime.parallel
    width = int(parallel.tp) * int(parallel.pcp)
    pp = int(parallel.pp)
    limit = int(parallel.dp) * pp * width
    return tuple(
        (int(die.rank), (idx // (pp * width), (idx // width) % pp))
        for idx, die in enumerate(case.machine.dies)
        if idx < limit
    )


def primitive_table_digest_token(primitive_table: _PrimitiveTableInput) -> str | None:
    """Return a deterministic content digest token for canonical ``PrimitiveTable``."""
    if primitive_table is False:
        return DISABLED_PRIMITIVE_TABLE_TOKEN
    if primitive_table is None:
        return None
    canonical: Callable[[], str] | str | None = None
    with suppress(AttributeError):
        canonical = primitive_table.canonical_envelope_sha256
    if callable(canonical):
        return canonical()
    with suppress(AttributeError):
        return primitive_table.envelope_sha256
    return None


def resolve_scenario(
    case: Case | Mapping[str, JsonValue],
    request: StepRequest,
    *,
    spine: StepCompiler | None = None,
    stack_id: str | None = DEFAULT_STACK_ID,
    primitives: _PrimitiveTrainingStore | None = None,
    primitive_table: _PrimitiveTableInput = None,
) -> ResolvedScenario:
    """Lower atomic and shipping graphs against a shared declared scenario."""
    parse_case = CanonicalOriginSpine.parse_case
    case = parse_case(case)
    stored = declared_field(case.runtime.metadata, "single_spine")
    stored_stack = stored.value.get("stack_id") if stored.present and isinstance(stored.value, Mapping) else None
    runtime_stack = declared_field(case.runtime.metadata, "stack_id")
    selected_stack = stack_id or stored_stack
    if not selected_stack:
        selected_stack = runtime_stack.value_or("")
    requested_stack = str(selected_stack).strip() if selected_stack else None
    requested_stack = requested_stack or None
    if requested_stack == "raw-eager":
        case = raw_eager_case(case)
    mainline = compile_step(
        case,
        LoweringRequest(
            step=EMPTY_SLOT if request is None else Slot.of(request),
            stack=EMPTY_SLOT if requested_stack is None else Slot.of(requested_stack),
        ),
        spine=spine,
    )
    if mainline.scenario_contract is None:
        raise ModelingError("resolved_scenario_missing_contracts")
    resolved_stack_id = mainline.scenario_contract.stack_id
    if resolved_stack_id == "raw-eager" and requested_stack != resolved_stack_id:
        case = raw_eager_case(case)
        mainline = compile_step(
            case,
            LoweringRequest(
                step=EMPTY_SLOT if request is None else Slot.of(request),
                stack=EMPTY_SLOT if resolved_stack_id is None else Slot.of(resolved_stack_id),
            ),
            spine=spine,
        )
    atomic, atomic_logical = compile_step_logical(
        case,
        LoweringRequest(
            step=EMPTY_SLOT if request is None else Slot.of(request),
            tier="unmerge",
            apply_body_defaults=False,
            stack=EMPTY_SLOT if resolved_stack_id is None else Slot.of(resolved_stack_id),
        ),
        spine=spine,
    )
    graph = atomic.graph
    base = _json_digest(graph.executable, default=_schema_digest_default)
    framing = _json_digest(
        (case.to_dict(), atomic.case.runtime.to_dict(), _step_request_dict(request), resolved_stack_id,
         graph.base.sources, graph.streams, primitives),
        default=_schema_digest_default,
    )
    digest = _json_digest(
        (atomic.graph_id, framing, mainline.graph_id, primitive_table_digest_token(primitive_table)),
        default=_schema_digest_default,
    )
    datapath = _die_path(atomic.case.machine, atomic.case.machine.dies[0])
    if atomic.scenario_contract is None or atomic.runtime_quant_plan is None:
        raise ModelingError("resolved_scenario_missing_contracts")
    return ResolvedScenario(
        case, request, resolved_stack_id, base, framing, digest, atomic, mainline,
        graph.executable, datapath, atomic.scenario_contract, atomic.runtime_quant_plan,
        graph.streams, die_placements_for_case(atomic.case), (), primitive_table,
        semantic_regions=atomic.semantic_regions,
        logical_nodes=atomic_logical,
    )


def _die(scenario: ResolvedScenario, replica: int, stage: int) -> Device:
    parallel = scenario.case.runtime.parallel
    return scenario.case.machine.dies[(replica * parallel.pp + stage) * parallel.tp * parallel.pcp]


def _die_path(machine: Hardware, die: Device) -> DatapathCapabilitySpec:
    return datapath_for_die(die, ub_peer_edges=ub_peer_edges_for_rank(
        die.rank, machine.links, machine.transfer_channels))


def _path(scenario: ResolvedScenario, replica: int, stage: int) -> DatapathCapabilitySpec:
    return _die_path(scenario.case.machine, _die(scenario, replica, stage))


def _tile_algorithm_rank(candidate: TileCandidate) -> int:
    return ALGORITHM_LADDER_RANK[candidate.algorithm]


def _tile_pipeline(declaration: TilePipelineDeclaration) -> TilePipelineSpec:
    candidates: list[TileCandidate] = []
    algorithms: tuple[AlgorithmKind, ...] = ("resident_1pass", "online_reduce", "chunk_recurrence", "row_split_2pass")
    for item in declaration.candidates:
        algorithm = next((value for value in algorithms if value == item.algorithm), None)
        if algorithm is None:
            raise ModelingError(f"tile_candidate_algorithm_invalid:{item.algorithm}")
        block = item.instruction_block.value_or((DEFAULT_INST_BLOCK_DIM,) * 3)
        if len(block) != 3:
            raise ModelingError("tile_candidate_instruction_block_invalid")
        candidates.append(TileCandidate(
            algorithm, TileShape(*item.shape), item.depth.value_or(1), (0, 0),
            item.work_items.value_or(1), item.tiles_per_owner.value_or(1), (),
            instruction_block=(block[0], block[1], block[2]), uses_simt=item.uses_simt.value_or(False),
            fused=declaration.fused.value_or(False), kernel_abi=domain_id_text(item.kernel_abi, domain_id_text(declaration.kernel_abi)),
            problem_shape=TileShape(*item.problem_shape.value) if item.problem_shape.present else False,
            problem_groups=item.problem_groups.value_or(()), problem_group_axis=domain_id_text(item.problem_group_axis, "m"),
        ))
    return TilePipelineSpec(
        declaration.family, tuple(candidates),
        simt_ub_carveout_bytes=declaration.simt_ub_carveout_bytes.value_or(0),
        pool_granules={item.resource: item.units for item in declaration.pool_granules},
        active_l2_streams=declaration.active_l2_streams.value_or(1),
        l2_reserved_bytes=declaration.l2_reserved_bytes.value_or(0),
        l2_granule_bytes=declaration.l2_granule_bytes.value if declaration.l2_granule_bytes.present else False,
        fused=declaration.fused.value_or(False), kernel_abi=domain_id_text(declaration.kernel_abi),
    )


def _solve_tiles_logical(
    scenario: ResolvedScenario,
    replica: int,
    node: LogicalOpNode,
    spec: TilePipelineSpec,
    stream: StreamPlan | None = None,
    *,
    work: _BridgeWork | None = None,
    original: OpSpec | None = None,
) -> tuple[TileSolution, TileCandidate]:
    die = _die(scenario, replica, node.stage)
    path = _die_path(scenario.case.machine, die)
    pool_owners: dict[str, set[str]] = {
        **dict.fromkeys(AIC_POOLS, {"aic"}),
        **dict.fromkeys(AIV_POOLS, {"aiv"}),
        "hbm": {"die"},
        "l2": {"aic", "aiv", "die"},
    }
    owners = None
    if stream is not None:
        owner_bindings = bind_stream_owners(stream, path)
        assignments = dict(stream.assignments)
        lane_name = assignments.get(node.op_id)
        owners = owner_bindings[MAIN_STREAM if lane_name is None else lane_name]
    hw = SimpleNamespace(datapath=path, buffers=die.buffers, buffer_units=die.buffer_units, stream_owners=owners)
    carveout = max(spec.simt_ub_carveout_bytes, path.simt_ub_carveout_bytes)
    # TEMP_B2_TO_B4_BRIDGE: tile_solver.solve still types its op argument as Slot[OpSpec].
    solver_op = logical_node_to_opspec(node, original=original, work=work)
    rejected = []
    for candidate in sorted(spec.candidates, key=_tile_algorithm_rank):
        invalid = next(
            (buf.pool for buf in candidate.buffers if buf.owner_kind not in (pool_owners.get(buf.pool) or ())),
            None,
        )
        if invalid is not None:
            rejected.append(f"{invalid}:owner")
            continue
        hbm_granule = spec.pool_granules.get("hbm")
        granule = DEFAULT_POOL_GRANULE_BYTES if hbm_granule is None else hbm_granule
        peak = _pool_peak_bytes(candidate.buffers, "die", "hbm", granule)
        if peak > die.memory_bytes:
            rejected.append(f"hbm:bytes:{peak}>{die.memory_bytes}")
            continue
        try:
            solved = solve(replace(spec, candidates=(candidate,), simt_ub_carveout_bytes=carveout), Slot.of(solver_op), hw)
        except TileInfeasibleError as error:
            rejected.append(str(error))
            continue
        hbm = (OwnerPoolPeak("die", "hbm", peak, die.memory_bytes),) if peak else ()
        return replace(solved, pool_peaks=(*solved.pool_peaks, *hbm)), candidate
    raise ModelingError(f"MULTI_POOL_CAPACITY:{node.op_id}:{','.join(rejected) or 'no_candidate'}")


def _solve_tiles(
    scenario: ResolvedScenario, replica: int, op: OpSpec | LogicalOpNode, spec: TilePipelineSpec,
    stream: StreamPlan | None = None,
) -> tuple[TileSolution, TileCandidate]:
    """# TEMP_B2_TO_B4_BRIDGE: forward OpSpec or LogicalOpNode tile solves to SSA core."""
    if isinstance(op, LogicalOpNode):
        return _solve_tiles_logical(scenario, replica, op, spec, stream)
    nodes, works, origs = opspecs_to_logical_nodes((op,))
    return _solve_tiles_logical(scenario, replica, nodes[0], spec, stream, work=works[op.op_id], original=origs[op.op_id])


def _tensor_source_key(tensor: TensorGeometry) -> _PortKey:
    producer = tensor.producer.value.value
    name = tensor.producer_port.value_or(tensor.port).value
    version = tensor.data_version.value_or(0)
    return producer, "output" if name == "out" else name, version if isinstance(version, int) else 0


def _positional_name(dep: str, port: str) -> str:
    name = port.removeprefix(dep + ":")
    return "output" if name == "out" else name


def _named_inputs(node: LogicalOpNode) -> dict[str, str]:
    ports, execution = node.ports, node.execution
    fields: tuple[tuple[str, Slot[NodeId]], ...] = (
        ("activation_producer", ports.activation_producer),
        ("payload_producer", ports.payload_producer),
        ("topk_ids_producer", ports.topk_ids_producer),
        ("mc2_active_mask_producer", execution.moe.mc2_active_mask_producer),
    )
    if execution.operands.present:
        operands = execution.operands.value
        fields += (
            ("activation_scale_producer", operands.activation_scale_producer),
            ("group_list_producer", operands.group_list_producer),
            ("inverse_index_producer", operands.inverse_index_producer),
        )
    if execution.matrix.present and execution.matrix.value.backing.present:
        fields += (("weight_scale_producer", execution.matrix.value.backing.value.weight_scale_producer),)
    return {name: entry.value.value for name, entry in fields if entry.present}


def _execution_predecessors(node: LogicalOpNode) -> tuple[str, ...]:
    return tuple(_unique_keys(_named_inputs(node).values()))


def _node_dependencies(
    nodes: Sequence[LogicalOpNode], stream: StreamPlan | None = None,
) -> dict[str, set[str]]:
    """Build producer adjacency directly from SSA def-use edges plus execution producer slots."""
    known = {node.op_id for node in nodes}
    users = build_def_use_index(nodes)
    deps: dict[str, set[str]] = {node.op_id: set() for node in nodes}
    for producer_id, consumer_ids in users.items():
        pid = producer_id.value
        for cid in consumer_ids:
            if cid.value != pid:
                deps[cid.value].add(pid)
    for node in nodes:
        for pred in _execution_predecessors(node):
            if pred in known and pred != node.op_id:
                deps[node.op_id].add(pred)
    if stream is not None:
        for event in stream.events:
            if event.record_after in deps:
                for target in event.wait_before:
                    if target in deps and target != event.record_after:
                        deps[target].add(event.record_after)
    return deps


def _node_successors(
    nodes: Sequence[LogicalOpNode], stream: StreamPlan | None = None,
) -> dict[str, list[str]]:
    deps = _node_dependencies(nodes, stream)
    succs: dict[str, list[str]] = {node.op_id: [] for node in nodes}
    for key, preds in deps.items():
        for pred in preds:
            succs[pred].append(key)
    return succs


def _nodes_convex(
    nodes: Sequence[LogicalOpNode], members: set[str], stream: StreamPlan | None = None,
) -> bool:
    """Return True iff no path leaves ``members`` and re-enters ``members``."""
    if not members:
        return True
    successors = _node_successors(nodes, stream)
    pending = [user for m in members for user in successors.get(m, ()) if user not in members]
    visited: set[str] = set()
    while pending:
        cur = pending.pop()
        if cur in members:
            return False
        if cur not in visited:
            visited.add(cur)
            for nxt in successors.get(cur, ()):
                if nxt in members:
                    return False
                pending.append(nxt)
    return True


def _topological_nodes(
    nodes: Mapping[str, LogicalOpNode],
    *,
    stream: StreamPlan | None = None,
) -> tuple[LogicalOpNode, ...]:
    ordered_input = tuple(nodes.values())
    positions = {node.op_id: idx for idx, node in enumerate(ordered_input)}
    deps = _node_dependencies(ordered_input, stream)
    if any(key in node_deps(node) for key, node in nodes.items()):
        raise ModelingError("rewrite_execution_dag_cycle")
    if all(positions[dep] < positions[key] for key, preds in deps.items() for dep in preds):
        return ordered_input
    sorter: TopologicalSorter[str] = TopologicalSorter(deps)
    try:
        sorter.prepare()
    except CycleError as error:
        raise ModelingError("rewrite_execution_dag_cycle") from error
    pending: list[tuple[int, str]] = []
    ordered: list[LogicalOpNode] = []
    while sorter.is_active():
        for key in sorter.get_ready():
            heappush(pending, (positions[key], key))
        _, key = heappop(pending)
        ordered.append(nodes[key])
        sorter.done(key)
    return tuple(ordered)


def _check_stream_logical(
    nodes: tuple[LogicalOpNode, ...],
    plan: StreamPlan,
    *,
    work_map: Mapping[str, _BridgeWork] = MappingProxyType({}),
    orig_map: Mapping[str, OpSpec] = MappingProxyType({}),
) -> tuple[LogicalOpNode, ...]:
    """Validate stream event coverage and acyclicity on SSA nodes via canonical stream lowerer."""
    # TEMP_B2_TO_B4_BRIDGE: lower_stream_edges still expects tuple[OpSpec, ...].
    ops = tuple(
        logical_node_to_opspec(node, original=orig_map.get(node.op_id), work=work_map.get(node.op_id))
        for node in nodes
    )
    try:
        lowered = lower_stream_edges(ops, plan)
    except ModelingError as error:
        message = str(error)
        for prefix, code in (
            ("stream_cross_dependency_missing_event", "STREAM_EVENT_UNCOVERED"),
            ("stream_event_cycle", "STREAM_DAG_CYCLE"),
        ):
            if message.startswith(prefix):
                raise ModelingError(f"{code}:{message}") from error
        raise
    by_id = {node.op_id: node for node in nodes}
    out: list[LogicalOpNode] = []
    for op in lowered:
        base = by_id[op.op_id]
        ctrl = set(base.control_deps)
        if op.ports.control_edges.present:
            ctrl.update(edge.predecessor.value for edge in op.ports.control_edges.value)
        new_data = tuple(dict.fromkeys(d for d in op.deps if d not in ctrl))
        new_ctrl = tuple(dict.fromkeys((*base.control_deps, *(d for d in op.deps if d in ctrl))))
        out.append(replace(base, stream=op.stream, data_deps=new_data, control_deps=new_ctrl, ports=op.ports))
    return tuple(out)


def _static_weight_value(node: LogicalOpNode) -> Slot[float]:
    if node.quant.packed_weight_bytes.present:
        return Slot.of(float(node.quant.packed_weight_bytes.value))
    return node.execution.operands.value_or(_EMPTY_OPERANDS).weight_bytes


def _has_dynamic_weight(node: LogicalOpNode) -> bool:
    matrix = node.execution.matrix.value_or(_EMPTY_MATRIX)
    return matrix.backing.value_or(_EMPTY_BACKING).weight_is_dynamic.value_or(False)


def _with_device_group_list(node: LogicalOpNode, *, elide_d2h: bool = False) -> LogicalOpNode:
    transport = node.execution.transport.value_or(_EMPTY_TRANSPORT)
    transport = replace(
        transport,
        device_group_list=Slot.of(True),
        device_group_list_elide_d2h=Slot.of(True) if elide_d2h else transport.device_group_list_elide_d2h,
    )
    return replace(node, execution=replace(node.execution, transport=Slot.of(transport)))


def _materialize_control_deps_logical(nodes: Sequence[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    """Ensure in-graph control prerequisites are materialized in ``control_deps`` without altering ports."""
    if not nodes:
        return ()
    by_id = {node.op_id: node for node in nodes}
    out: list[LogicalOpNode] = []
    for node in nodes:
        ctrl = logical_control_deps(node, by_id) & (set(by_id) - {node.op_id})
        existing = set(node.data_deps) | set(node.control_deps)
        missing = [dep for dep in sorted(ctrl) if dep not in existing]
        if not missing:
            out.append(node)
            continue
        bindings = logical_operand_ports(node, by_id)
        ports = node.ports
        if bindings and not ports.input_bindings.present:
            ports = replace(
                ports,
                input_bindings=Slot.of(tuple(PortBindingRecord(NodeId(dep), PortName(p)) for dep, p in bindings)),
            )
        out.append(replace(node, control_deps=(*node.control_deps, *missing), ports=ports))
    return tuple(out)


def _materialize_control_deps(ops: Sequence[OpSpec]) -> tuple[OpSpec, ...]:
    """# TEMP_B2_TO_B4_BRIDGE: materialize control deps via single SSA core."""
    if not ops:
        return ()
    nodes, works, origs = opspecs_to_logical_nodes(ops)
    materialized = _materialize_control_deps_logical(nodes)
    return tuple(
        logical_node_to_opspec(node, original=origs.get(node.op_id), work=works.get(node.op_id))
        for node in materialized
    )


def _geometry_port(identity: OpRef, tensor: TensorGeometry) -> PortRef:
    version = tensor.data_version.value_or(0)
    layout = tensor.layout
    return PortRef(
        identity, tensor.port.value, version if isinstance(version, int) else 0,
        strides=layout.value.strides if layout.present else (),
        slice_extent=tensor.shape.value_or(()),
    )


def _ports(node: LogicalOpNode, *, include_inputs: bool = False) -> tuple[PortRef, ...]:
    names = {"op", "output", *node_returns(node)}
    if include_inputs and _static_weight_value(node).present:
        names.add("weight")
    if node.ports.primary_output.present:
        names.add(node.ports.primary_output.value.value)
    identity = OpRef("atom", node.op_id)
    tensors = (*node.ports.tensor_outputs, *node.ports.tensor_inputs) if include_inputs else node.ports.tensor_outputs
    declared = [_geometry_port(identity, tensor) for tensor in tensors]
    names.difference_update(port.name for port in declared)
    return (*declared, *(PortRef(identity, name) for name in sorted(names)))


def _handoff_row_width(
    source: LogicalOpNode, target: LogicalOpNode, *, is_row: bool,
    src_work: _BridgeWork | None = None, tgt_work: _BridgeWork | None = None,
) -> int:
    """Return physical intermediate row width (output ``N`` for rank-3 GEMM ``(M, N, K)``)."""
    src_is_mat = bool(node_flops(source, src_work) or node_matrix_flops(source, src_work))
    tgt_is_mat = bool(node_flops(target, tgt_work) or node_matrix_flops(target, tgt_work))
    raw_src = node_shape(source, src_work)
    raw_tgt = node_shape(target, tgt_work)
    src_shape = (int(raw_src[0]), int(raw_src[1])) if src_is_mat and len(raw_src) == _GEMM_SHAPE_RANK else tuple(int(d) for d in raw_src)
    tgt_shape = (int(raw_tgt[0]), int(raw_tgt[2])) if tgt_is_mat and len(raw_tgt) == _GEMM_SHAPE_RANK else tuple(int(d) for d in raw_tgt)
    shape = src_shape or tgt_shape
    inner = max(1, int(shape[-1])) if shape else _POINTWISE_TILE_ELEMS
    if is_row and tgt_shape and not tgt_is_mat:
        inner = max(inner, int(tgt_shape[-1]))
    return inner


def _tile_fits_resident_pool(
    source: LogicalOpNode, target: LogicalOpNode, pool: str, path: DatapathCapabilitySpec,
    *, src_work: _BridgeWork | None = None, tgt_work: _BridgeWork | None = None,
    src_orig: OpSpec | None = None,
) -> bool:
    """Verify per-tile SRAM fit via TileSolver (Ascend FP32 4B/elem UB upcast)."""
    sfam = _node_family_label(source).lower()
    tfam = _node_family_label(target).lower()
    is_row = sfam in _ROW_REDUCTION_FAMILIES or tfam in _ROW_REDUCTION_FAMILIES
    inner = _handoff_row_width(source, target, is_row=is_row, src_work=src_work, tgt_work=tgt_work)
    group_sz = target.quant.activation_group_size.value_or(target.quant.group_size.value_or(0))
    is_block_quant = tfam == "quantize" and group_sz > 0 and group_sz < inner and sfam not in _ROW_REDUCTION_FAMILIES
    if is_block_quant:
        tile_elems = min(inner, max(group_sz, _BLOCK_QUANT_TILE_ELEMS))
    elif is_row:
        tile_elems = inner
    else:
        tile_elems = min(inner, _POINTWISE_TILE_ELEMS)

    src_dtype = (source.quant.output_format.text_or("") or node_dtype(source, src_work)).strip().lower()
    dst_dtype = (target.quant.output_format.text_or("") or node_dtype(target, tgt_work)).strip().lower()
    if not src_dtype or not dst_dtype:
        raise ModelingError(f"rewrite_tile_missing_dtype:{source.op_id}:{target.op_id}")
    uses_simt = any(
        rewrite.uses_simt.value_or(False) or rewrite.tile_uses_simt.value_or(False)
        or rewrite.template_param_uses_simt.value_or(False)
        or rewrite.backend_target.text_or("").strip().lower() in _SIMT_BACKENDS
        for node in (source, target)
        for rewrite in (node.execution.rewrite.value_or(_EMPTY_REWRITE),)
    )
    carveout = int(path.simt_ub_carveout_bytes)
    candidates: list[TileCandidate] = []
    if pool == "ub":
        in_b = tile_elems * max(1, int(round(float(dtype_bytes(src_dtype)))))
        out_b = tile_elems * max(1, int(round(float(dtype_bytes(dst_dtype)))))
        fp32_b = tile_elems * _FP32_UPCAST_BYTES
        native_fp32 = src_dtype in {"fp32", "float32"}
        for depth in (2, 1):
            live_bufs = [
                LiveBufferSpec("tile_in", "ub", in_b, 0, 1, owner_kind="aiv", slots=depth),
                LiveBufferSpec("tile_fp32_a", "ub", fp32_b, 0, 2, owner_kind="aiv", slots=1),
            ]
            if not native_fp32:
                live_bufs.append(LiveBufferSpec("tile_fp32_b", "ub", fp32_b, 1, 2, owner_kind="aiv", slots=1))
            live_bufs.append(LiveBufferSpec("tile_out", "ub", out_b, 1, 2, owner_kind="aiv", slots=depth))
            candidates.append(TileCandidate(
                "resident_1pass", TileShape(1, tile_elems, 1),
                depth, (1, 1), 1, 1, tuple(live_bufs), uses_simt=uses_simt, owner_axis="aiv",
            ))
    elif pool == "l1":
        tw = min(inner, _POINTWISE_TILE_ELEMS)
        buf_b = tw * _L1_TILE_K_ELEMS * max(1, int(round(float(dtype_bytes(src_dtype)))))
        buffers: tuple[LiveBufferSpec, ...] = (
            LiveBufferSpec("tile_a", "l1", buf_b, 0, 1, owner_kind="aic", slots=2),
            LiveBufferSpec("tile_b", "l1", buf_b, 0, 1, owner_kind="aic", slots=2),
        )
        candidates.append(TileCandidate(
            "resident_1pass", TileShape(tw, tw, _L1_TILE_K_ELEMS), 2, (1, 1), 1, 1, buffers, owner_axis="aic",
        ))
    else:
        buf_b = _L0C_TILE_ELEMS * _L0C_TILE_ELEMS * _FP32_UPCAST_BYTES
        buffers = (LiveBufferSpec("tile_acc", "l0c", buf_b, 0, 1, owner_kind="aic", slots=1),)
        candidates.append(TileCandidate(
            "resident_1pass", TileShape(_L0C_TILE_ELEMS, _L0C_TILE_ELEMS, _L1_TILE_K_ELEMS),
            1, (1, 1), 1, 1, buffers, owner_axis="aic",
        ))
    hw = SimpleNamespace(datapath=path, buffers=dict(path.buffers), buffer_units={"l2": 1}, stream_owners=None)
    spec = TilePipelineSpec(source.semantic_kind, tuple(candidates), simt_ub_carveout_bytes=carveout)
    solver_op = logical_node_to_opspec(source, original=src_orig, work=src_work)
    try:
        solve(spec, Slot.of(solver_op), hw)
    except TileInfeasibleError as exc:
        _LOGGER.debug("Resident handoff %s -> %s rejected: %s", source.op_id, target.op_id, exc)
        return False
    return True


def _activation_quant_key(node: LogicalOpNode, work: _BridgeWork | None = None) -> tuple[str, int | None, str]:
    """Return canonical ``(a_dtype, group_size, scale_format)`` activation contract."""
    quant = node.quant
    activation_format = quant.activation_format.value.value if quant.activation_format.present else ""
    dtype_a = quant.dtype_a.value.value if quant.dtype_a.present else ""
    a_dt = (activation_format or quant.input_format.text_or("") or dtype_a or node_dtype(node, work)).strip().lower()
    if not a_dt:
        raise ModelingError(f"rewrite_missing_activation_dtype:{node.op_id}")
    declared_group = quant.activation_group_size.value_or(quant.group_size.value_or(0))
    scale_fmt = quant.activation_scale_format.text_or("").strip().lower()
    return a_dt, declared_group if declared_group > 0 else None, scale_fmt


def has_illegal_cross_precision_merge_logical(
    nodes: Sequence[LogicalOpNode],
    *,
    work_map: Mapping[str, _BridgeWork] = MappingProxyType({}),
) -> bool:
    """Return True if matrix SSA nodes mix FLOAT and quantized precisions or incompatible ABIs."""
    matrix_nodes = [
        node for node in nodes
        if float(node_flops(node, work_map.get(node.op_id))) > 0.0
        or bool(node_matrix_flops(node, work_map.get(node.op_id)))
    ]
    if len(matrix_nodes) < 2:
        return False
    classes: set[str] = set()
    abis = []
    for node in matrix_nodes:
        work = work_map.get(node.op_id)
        p_abi = node_precision_abi(node, work)
        if p_abi.present:
            abi = p_abi.value
            has_cast = bool(abi.explicit_cast_on_entry or abi.explicit_cast_on_exit)
            dts = {
                str(abi.input_dtype).strip().lower(),
                str(abi.weight_dtype).strip().lower(),
                str(abi.compute_dtype).strip().lower(),
            }
            abis.append(abi)
        else:
            quant = node.quant
            has_cast = False
            dts = {
                dtype.strip().lower()
                for dtype in (
                    *(value.value for value in quant.activation_format.entries),
                    *quant.weight_format.entries,
                    *quant.compute_format.entries,
                )
                if dtype
            }
            if not dts:
                raw_dt = node_dtype(node, work).strip().lower()
                if not raw_dt:
                    raise ModelingError(f"rewrite_missing_precision_dtype:{node.op_id}")
                dts.add(raw_dt)
        if not has_cast:
            if dts & _QUANT_PRECISION_DTYPES:
                classes.add("quant")
            elif dts & _FLOAT_PRECISION_DTYPES:
                classes.add("float")
    if "float" in classes and "quant" in classes:
        return True
    return len(abis) >= 2 and any(not abis[0].is_fusion_compatible(other) for other in abis[1:])


def has_illegal_cross_precision_merge(ops: Sequence[OpSpec]) -> bool:
    """# TEMP_B2_TO_B4_BRIDGE: delegate cross-precision merge guard to pure SSA core."""
    nodes, works, _ = opspecs_to_logical_nodes(ops)
    return has_illegal_cross_precision_merge_logical(nodes, work_map=works)


def _law2_sibling_key(
    node: LogicalOpNode,
    all_nodes: Mapping[str, LogicalOpNode] | None = None,
    *,
    work_map: Mapping[str, _BridgeWork] = MappingProxyType({}),
) -> _SiblingKey | None:
    """Return canonical shared-activation key over explicit ports, ``(M, K)``, ABI, and sharding."""
    work = work_map.get(node.op_id)
    if _node_family_label(node).lower() in _GROUPED_MATMUL_FAMILIES or bool(node.sharding.group_rows):
        return None
    shape = node_shape(node, work)
    if not (node_flops(node, work) > 0 and not node_link_bytes(node, work) and len(shape) == _GEMM_SHAPE_RANK):
        return None
    controls = logical_control_deps(node, all_nodes or MappingProxyType({}))

    def _is_data(pid: str) -> bool:
        return bool(pid) and not pid.startswith("control:") and pid not in controls and (
            all_nodes is None or pid not in all_nodes
            or _node_family_label(all_nodes[pid]).lower() not in _NON_DATA_PRODUCER_FAMILIES
        )

    typed = tuple(tensor for tensor in node.ports.tensor_inputs if tensor.producer.present)
    if typed:
        act_ports = tuple(
            _tensor_source_key(tensor) for tensor in typed
            if tensor.port.value.lower() not in _NON_ACTIVATION_ROLES and _is_data(tensor.producer.value.value)
        )
    elif (explicit := logical_input_port_entries(node)):
        act_ports = tuple(
            (dep, _positional_name(dep, port), 0)
            for dep, port in explicit
            if _positional_name(dep, port) != "weight" and _is_data(dep)
        )
    elif (named := {k: v for k, v in _named_inputs(node).items() if "weight" not in k.lower()}):
        act_ports = tuple((dep, key, 0) for key, dep in sorted(named.items()) if _is_data(dep))
    else:
        data_deps = tuple(d for d in node_deps(node) if _is_data(d))
        if len(data_deps) != 1 or all_nodes is None or (prod_node := all_nodes.get(data_deps[0])) is None or len(set(node_returns(prod_node))) > 1:
            return None
        act_ports = ((data_deps[0], "output", 0),)
    if not act_ports:
        return None
    a_dt, group_size, scale_fmt = _activation_quant_key(node, work)
    p_abi = node_precision_abi(node, work)
    abi = p_abi.value if p_abi.present else None
    quant = node.quant
    base_dt = node_dtype(node, work)
    weight = quant.weight_dtype.value.value if quant.weight_dtype.present else ""
    w_dt = (quant.weight_format.text_or("") or weight or (abi.weight_dtype if abi else "") or base_dt).strip().lower()
    out_dt = (quant.output_format.text_or("") or (abi.output_dtype if abi else "") or base_dt).strip().lower()
    comp_dt = (quant.compute_format.text_or("") or (abi.compute_dtype if abi else "") or base_dt).strip().lower()
    if not out_dt or not comp_dt:
        raise ModelingError(f"rewrite_missing_precision_dtype:{node.op_id}")
    abi_sig = (
        abi.abi_signature if abi is not None else quant.precision_abi_signature.value_or(""),
        (quant.linear_method.value if quant.linear_method.present else abi.linear_method if abi else "").strip().lower(),
        out_dt,
        comp_dt,
    )
    rewrite = node.execution.rewrite.value_or(_EMPTY_REWRITE)
    axis = node.sharding.group_axis.value.value if node.sharding.group_axis.present else ""
    shard = (
        rewrite.sharding.text_or("") or rewrite.shard_rule.text_or("") or domain_id_text(rewrite.parallel_axis),
        axis or domain_id_text(rewrite.output_collective_group),
    )
    model_scope = rewrite.model_scope.value_or("target").strip().lower()
    return (act_ports, int(shape[0]), int(shape[2]), a_dt, group_size, scale_fmt, w_dt, shard, abi_sig, model_scope)


def _resident_savings_detail(
    members: Sequence[LogicalOpNode], kernel_for: Mapping[str, int], preserved: set[str], external_reads: set[str],
    path: DatapathCapabilitySpec, all_nodes: Mapping[str, LogicalOpNode] | None = None,
    *, work_map: Mapping[str, _BridgeWork] = MappingProxyType({}),
    orig_map: Mapping[str, OpSpec] = MappingProxyType({}),
) -> tuple[float, float, float, float, float]:
    """Return ``(saved_read, saved_write, saved_aic_read, saved_aiv_read, fixpipe_bytes)``."""
    scope_nodes = all_nodes if all_nodes is not None else {node.op_id: node for node in members}
    saved_read = saved_write = saved_aic = saved_aiv = fixpipe_b = 0.0
    for source in members:
        if source.op_id in preserved or source.op_id in external_reads:
            continue
        src_w = work_map.get(source.op_id)
        src_hbm = node_hbm_bytes(source, src_w)
        src_mte3 = node_mte3_bytes(source, src_w)
        write_bytes = source.execution.operands.value_or(_EMPTY_OPERANDS).primary_write_bytes
        writes = write_bytes.value_or(min(src_hbm, src_mte3))
        if not 0.0 < writes <= min(float(src_hbm), float(src_mte3)):
            continue
        consumers: list[LogicalOpNode] = []
        for node in members:
            ports = logical_operand_ports(node, scope_nodes)
            if (
                any(dep == source.op_id for dep, _ in ports)
                or any(
                    port.producer.present and port.producer.value.value == source.op_id
                    and port.port.value.lower() not in _NON_ACTIVATION_ROLES
                    for port in node.ports.tensor_inputs
                )
                or source.op_id in _named_inputs(node).values()
                or (source.op_id in node_deps(node) and source.op_id not in logical_control_deps(node, scope_nodes) and not ports)
            ):
                consumers.append(node)
        if len(consumers) != 1 or kernel_for[source.op_id] != kernel_for[(target := consumers[0]).op_id]:
            continue
        tgt_w = work_map.get(target.op_id)
        s_owner = domain_id_text(source.execution.rewrite.value_or(_EMPTY_REWRITE).owner_id)
        t_owner = domain_id_text(target.execution.rewrite.value_or(_EMPTY_REWRITE).owner_id)
        src_is_mat = bool(node_flops(source, src_w) or node_matrix_flops(source, src_w))
        tgt_is_mat = bool(node_flops(target, tgt_w) or node_matrix_flops(target, tgt_w))
        if src_is_mat and not tgt_is_mat:
            route = bool(path.has_l0c_to_ub) and _tile_fits_resident_pool(
                source, target, "ub", path, src_work=src_w, tgt_work=tgt_w, src_orig=orig_map.get(source.op_id),
            )
        elif not src_is_mat and tgt_is_mat:
            route = bool(path.has_ub_to_l1) and _tile_fits_resident_pool(
                source, target, "l1", path, src_work=src_w, tgt_work=tgt_w, src_orig=orig_map.get(source.op_id),
            )
        elif not src_is_mat and not tgt_is_mat:
            route = (not s_owner or not t_owner or s_owner == t_owner) and _tile_fits_resident_pool(
                source, target, "ub", path, src_work=src_w, tgt_work=tgt_w, src_orig=orig_map.get(source.op_id),
            )
        else:
            route = bool(s_owner) and s_owner == t_owner and _tile_fits_resident_pool(
                source, target, "l0c", path, src_work=src_w, tgt_work=tgt_w, src_orig=orig_map.get(source.op_id),
            )
        inputs = tuple(
            port for port in target.ports.tensor_inputs
            if port.producer.present and port.producer.value.value == source.op_id
        )
        explicit_read = inputs[0].storage_bytes if len(inputs) == 1 else EMPTY_SLOT
        if write_bytes.present and explicit_read.present and explicit_read.value != writes:
            continue
        tgt_hbm = node_hbm_bytes(target, tgt_w)
        tgt_mte2 = node_mte2_bytes(target, tgt_w)
        handoff = min(writes, explicit_read.value if explicit_read.present else min(tgt_hbm, tgt_mte2))
        if route and 0.0 < handoff <= min(float(tgt_hbm), float(tgt_mte2)):
            saved_read += handoff
            saved_write += handoff
            if tgt_is_mat:
                saved_aic += handoff
            else:
                saved_aiv += handoff
                if src_is_mat and path.has_l0c_to_ub:
                    fixpipe_b += handoff
    raw_saved_read = saved_read
    saved_read = min(saved_read, sum(float(node_mte2_bytes(n, work_map.get(n.op_id))) for n in members))
    saved_write = min(saved_write, sum(float(node_mte3_bytes(n, work_map.get(n.op_id))) for n in members))
    max_hbm = sum(float(node_hbm_bytes(n, work_map.get(n.op_id))) for n in members)
    if saved_read + saved_write > max_hbm:
        excess = saved_read + saved_write - max_hbm
        trim_r = min(saved_read, excess)
        saved_read -= trim_r
        saved_write = max(0.0, saved_write - (excess - trim_r))
    if raw_saved_read > 0.0 and saved_read < raw_saved_read:
        scale = saved_read / raw_saved_read
        saved_aic *= scale
        saved_aiv *= scale
        fixpipe_b *= scale
    return saved_read, saved_write, saved_aic, saved_aiv, fixpipe_b


def _fused_owner_execution(
    ordered: Sequence[LogicalOpNode], execution: OpExecutionContract,
    fused_mte2: float, saved_aic: float, saved_aiv: float,
    *, work_map: Mapping[str, _BridgeWork] = MappingProxyType({}),
) -> OpExecutionContract:
    """Resolve the per-owner MTE2 split and SIMT mode of a fused SSA node."""
    cube = tuple(n for n in ordered if node_flops(n, work_map.get(n.op_id)) > 0 or node_matrix_flops(n, work_map.get(n.op_id)))
    other = tuple(n for n in ordered if not (node_flops(n, work_map.get(n.op_id)) > 0 or node_matrix_flops(n, work_map.get(n.op_id))))
    read_pipe: Slot[op_enums.MemoryPipe] = EMPTY_SLOT
    aic_bytes: Slot[float] = EMPTY_SLOT
    aiv_bytes: Slot[float] = EMPTY_SLOT
    if cube and any(node_vector_ops(n, work_map.get(n.op_id)) > 0 for n in other) and fused_mte2 > 0.0:
        res_aic = max(0.0, sum(node_mte2_bytes(n, work_map.get(n.op_id)) for n in cube) - saved_aic)
        res_aiv = max(0.0, sum(node_mte2_bytes(n, work_map.get(n.op_id)) for n in other) - saved_aiv)
        if (total := res_aic + res_aiv) > 0.0 and total != fused_mte2:
            ratio = fused_mte2 / total
            res_aic, res_aiv = res_aic * ratio, res_aiv * ratio
        if res_aic > 0.0 and res_aiv > 0.0:
            aic_bytes, aiv_bytes = Slot.of(res_aic), Slot.of(res_aiv)
        elif res_aiv > 0.0:
            read_pipe = Slot.of("aiv")
        elif res_aic > 0.0:
            read_pipe = Slot.of("aic")
    uses_simt = any(
        rewrite.uses_simt.value_or(False) or rewrite.tile_uses_simt.value_or(False)
        or rewrite.template_param_uses_simt.value_or(False)
        or rewrite.backend_target.text_or("").strip().lower() in _SIMT_BACKENDS
        for node in ordered for rewrite in (node.execution.rewrite.value_or(_EMPTY_REWRITE),)
    )
    rewrite = replace(
        execution.rewrite.value_or(_EMPTY_REWRITE),
        fused_mte2_aic_bytes=aic_bytes,
        fused_mte2_aiv_bytes=aiv_bytes,
        uses_simt=Slot.of(uses_simt),
    )
    return replace(execution, rewrite=Slot.of(rewrite), memory=replace(execution.memory, read_pipe=read_pipe))


def _apply_incoming_controls_logical(
    fused: LogicalOpNode,
    members: tuple[LogicalOpNode, ...],
    member_ids: set[str],
    boundary: tuple[tuple[str, str], ...],
    all_nodes: Mapping[str, LogicalOpNode],
) -> LogicalOpNode:
    """Carry a region's external control classification onto the fused SSA node."""
    ext_ctrl: list[str] = []
    declared_ctrl: list[str] = []
    for member in members:
        m_ctrl = logical_control_deps(member, all_nodes)
        for dep in (*member.control_deps, *(d for d in member.data_deps if d in m_ctrl)):
            if dep not in member_ids and dep not in ext_ctrl:
                ext_ctrl.append(dep)
        if member.ports.control_edges.present:
            for edge in member.ports.control_edges.value:
                pred = edge.predecessor.value
                if pred not in member_ids:
                    if pred not in ext_ctrl:
                        ext_ctrl.append(pred)
                    if pred not in declared_ctrl:
                        declared_ctrl.append(pred)
        for dep in member.control_deps:
            if dep not in member_ids and dep not in declared_ctrl:
                declared_ctrl.append(dep)
    data_set = {dep for dep, _ in boundary}
    pure = tuple(name for name in declared_ctrl if name not in data_set)
    scheduled_ctrl = tuple(
        name for name in ext_ctrl
        if name not in data_set and (name in all_nodes or any(name in node_deps(m) for m in members))
    )
    ports = fused.ports
    if pure:
        controls = tuple(edge for edge in ports.control_edges.value_or(()) if edge.kind != "control_deps")
        controls += tuple(ControlEdgeRecord(NodeId(name)) for name in pure)
        ports = replace(ports, control_edges=Slot.of(controls))
    return replace(
        fused,
        data_deps=tuple(_unique_keys(dep for dep, _ in boundary)),
        control_deps=tuple(_unique_keys((*fused.control_deps, *scheduled_ctrl))),
        ports=ports,
    )


def _rewire_execution_producers(
    node: LogicalOpNode, removed: set[str], replacement: str | None,
) -> LogicalOpNode:
    """Redirect execution-contract producer slots not covered by ``ir/graph_rewriter.py``."""
    def endpoint(binding: Slot[NodeId]) -> Slot[NodeId]:
        if binding.present and binding.value.value in removed:
            return Slot.of(NodeId(replacement)) if replacement is not None else EMPTY_SLOT
        return binding

    execution = node.execution
    changed = False
    if execution.operands.present:
        operands = execution.operands.value
        updated_op = replace(
            operands,
            activation_scale_producer=endpoint(operands.activation_scale_producer),
            group_list_producer=endpoint(operands.group_list_producer),
            inverse_index_producer=endpoint(operands.inverse_index_producer),
        )
        if updated_op != operands:
            execution = replace(execution, operands=Slot.of(updated_op))
            changed = True
    if execution.matrix.present and execution.matrix.value.backing.present:
        matrix = execution.matrix.value
        backing = matrix.backing.value
        updated_backing = replace(backing, weight_scale_producer=endpoint(backing.weight_scale_producer))
        if updated_backing != backing:
            execution = replace(execution, matrix=Slot.of(replace(matrix, backing=Slot.of(updated_backing))))
            changed = True
    updated_moe = replace(execution.moe, mc2_active_mask_producer=endpoint(execution.moe.mc2_active_mask_producer))
    if updated_moe != execution.moe:
        execution = replace(execution, moe=updated_moe)
        changed = True
    return replace(node, execution=execution) if changed else node


def _strip_removed_references(node: LogicalOpNode, removed: set[str]) -> LogicalOpNode:
    """Drop references to hoisted load-time constants from a surviving consumer node."""
    new_data = tuple(d for d in node.data_deps if d not in removed)
    new_ctrl = tuple(d for d in node.control_deps if d not in removed)
    new_producers = tuple(
        (idx, prod, port) for idx, prod, port in node.input_producers if prod not in removed
    )
    ports = node.ports
    if ports.input_bindings.present:
        filtered = tuple(rec for rec in ports.input_bindings.value if rec.producer.value not in removed)
        ports = replace(ports, input_bindings=Slot.of(filtered))
    if ports.control_edges.present:
        filtered_ctrl = tuple(e for e in ports.control_edges.value if e.predecessor.value not in removed)
        ports = replace(ports, control_edges=Slot.of(filtered_ctrl))
    if ports.tensor_inputs:
        filtered_ti = tuple(
            t for t in ports.tensor_inputs if not t.producer.present or t.producer.value.value not in removed
        )
        ports = replace(ports, tensor_inputs=filtered_ti)

    def clear_slot(slot: Slot[NodeId]) -> Slot[NodeId]:
        return EMPTY_SLOT if slot.present and slot.value.value in removed else slot

    link = ports.producer_link
    if link.present and link.value.producer.value in removed:
        link = EMPTY_SLOT
    ports = replace(
        ports,
        activation_producer=clear_slot(ports.activation_producer),
        payload_producer=clear_slot(ports.payload_producer),
        topk_ids_producer=clear_slot(ports.topk_ids_producer),
        alias_of=clear_slot(ports.alias_of),
        producer_link=link,
    )
    updated = replace(node, data_deps=new_data, control_deps=new_ctrl, input_producers=new_producers, ports=ports)
    return _rewire_execution_producers(updated, removed, None)


def _normalize_colon_bindings_for_rewrite(
    nodes: Sequence[LogicalOpNode], removed: set[str],
) -> tuple[tuple[LogicalOpNode, ...], dict[str, dict[tuple[str, str], str]]]:
    """Normalize legacy ``dep:port`` input_bindings on consumers of ``removed`` before SSA rewrite."""
    colon_map: dict[str, dict[tuple[str, str], str]] = {}
    out: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id in removed:
            out.append(node)
            continue
        ports = node.ports
        ports_changed = False
        if ports.input_bindings.present:
            changed = False
            new_bindings: list[PortBindingRecord] = []
            rec_map: dict[tuple[str, str], str] = {}
            for rec in ports.input_bindings.value:
                dep = rec.producer.value
                port_s = rec.port.value
                prefix = f"{dep}:"
                if dep in removed and port_s.startswith(prefix):
                    short = port_s[len(prefix):]
                    canon = "output" if short == "out" else short
                    rec_map[dep, canon] = short
                    new_bindings.append(PortBindingRecord(rec.producer, PortName(canon)))
                    changed = True
                else:
                    new_bindings.append(rec)
            if changed:
                colon_map[node.op_id] = rec_map
                ports = replace(ports, input_bindings=Slot.of(tuple(new_bindings)))
                ports_changed = True
        if ports.tensor_inputs and any(
            t.producer.present and t.producer.value.value in removed and not t.producer_port.present
            for t in ports.tensor_inputs
        ):
            ports = replace(
                ports,
                tensor_inputs=tuple(
                    replace(t, producer_port=Slot.of(t.port))
                    if t.producer.present and t.producer.value.value in removed and not t.producer_port.present
                    else t
                    for t in ports.tensor_inputs
                ),
            )
            ports_changed = True
        out.append(replace(node, ports=ports) if ports_changed else node)
    return tuple(out), colon_map


def _restore_colon_bindings_after_rewrite(
    nodes: Sequence[LogicalOpNode],
    replacement: str,
    colon_map: Mapping[str, Mapping[tuple[str, str], str]],
    outputs: _PortNames | None,
) -> tuple[LogicalOpNode, ...]:
    if not colon_map:
        return tuple(nodes)
    reverse_out: dict[str, set[str]] = {}
    if outputs:
        for (old_dep, _old_name, _), new_name in outputs.items():
            reverse_out.setdefault(new_name, set()).add(old_dep)
    out: list[LogicalOpNode] = []
    for node in nodes:
        rec_map = colon_map.get(node.op_id)
        if rec_map is None or not node.ports.input_bindings.present:
            out.append(node)
            continue
        rebuilt: list[PortBindingRecord] = []
        for rec in node.ports.input_bindings.value:
            if rec.producer.value == replacement and ":" not in rec.port.value:
                pname = rec.port.value
                rev_deps = reverse_out.get(pname) or ()
                was_out = any(
                    orig_short == "out" for (old_dep, old_canon), orig_short in rec_map.items()
                    if old_canon == pname or old_dep in rev_deps
                )
                fmt = "out" if pname == "output" and was_out else pname
                rebuilt.append(PortBindingRecord(rec.producer, PortName(f"{replacement}:{fmt}")))
            else:
                rebuilt.append(rec)
        out.append(replace(node, ports=replace(node.ports, input_bindings=Slot.of(tuple(rebuilt)))))
    return tuple(out)


class _RankDraft:
    def __init__(
        self,
        replica: int,
        nodes: Sequence[LogicalOpNode],
        stream: StreamPlan | None,
        *,
        work_map: Mapping[str, _BridgeWork] = MappingProxyType({}),
        orig_map: Mapping[str, OpSpec] = MappingProxyType({}),
    ) -> None:
        self.replica = replica
        self.nodes: dict[str, LogicalOpNode] = {node.op_id: node for node in nodes}
        if len(self.nodes) != len(nodes):
            raise ModelingError(f"rewrite_duplicate_atom:{replica}")
        self.work: dict[str, _BridgeWork] = dict(work_map)
        self.originals: dict[str, OpSpec] = dict(orig_map)
        self.handles: dict[str, tuple[str, ...]] = {}
        self.stream = stream
        self.absorbed: dict[str, tuple[str, ...]] = {}
        self.tiers: dict[str, FusionTier] = {}
        self.leases: list[PrefetchLease] = []
        self.templates: list[TemplateBinding] = []
        self.tiles: list[TileBinding] = []
        self.collectives: list[CollectiveRewriteRecord] = []
        self.hoisted: list[str] = []
        self.elided: list[str] = []

    def fork(self) -> _RankDraft:
        draft = copy(self)
        draft.nodes = self.nodes.copy()
        draft.work = self.work.copy()
        draft.originals = self.originals.copy()
        draft.handles = self.handles.copy()
        draft.absorbed = self.absorbed.copy()
        draft.tiers = self.tiers.copy()
        draft.leases = self.leases.copy()
        draft.templates = self.templates.copy()
        draft.tiles = self.tiles.copy()
        draft.collectives = self.collectives.copy()
        draft.hoisted = self.hoisted.copy()
        draft.elided = self.elided.copy()
        return draft

    def logical_nodes(self, *, edited: bool) -> tuple[LogicalOpNode, ...]:
        ordered = _topological_nodes(self.nodes) if edited else tuple(self.nodes.values())
        ordered = _materialize_control_deps_logical(ordered)
        return (
            _check_stream_logical(ordered, self.stream, work_map=self.work, orig_map=self.originals)
            if self.stream is not None else ordered
        )

    def resolve(self, ref: OpRef) -> LogicalOpNode:
        ids = (ref.id,) if ref.kind == "atom" else (self.handles.get(ref.id) or ())
        if len(ids) != 1 or ids[0] not in self.nodes:
            raise ModelingError(f"rewrite_unresolved_op:{ref.kind}:{ref.id}")
        node = self.nodes[ids[0]]
        if ref.output != "op" and not any(port.name == ref.output for port in _ports(node)):
            raise ModelingError(f"rewrite_unknown_output:{node.op_id}:{ref.output}")
        return node

    def port(self, ref: PortRef, *, include_inputs: bool = False) -> LogicalOpNode:
        _validate_port_ref(ref)
        node = self.resolve(ref.op)
        identity = replace(ref, op=OpRef("atom", node.op_id))
        if ref.op.output not in {"op", ref.name} or identity not in _ports(node, include_inputs=include_inputs):
            raise ModelingError(f"rewrite_unknown_port:{node.op_id}:{ref.name}:{ref.version}")
        return node

    def _rebind_leases_after_replace(self, removed: set[str], replacement: str | None) -> None:
        if not self.leases:
            return
        updated: list[PrefetchLease] = []
        seen_targets: set[str] = set()
        rebound_any = False
        for lease in self.leases:
            target_hit = lease.target_op in removed
            anchor_hit = lease.window_anchor_op in removed
            if not target_hit and not anchor_hit:
                if lease.target_op in seen_targets:
                    raise ModelingError(f"rewrite_prefetch_duplicate_target:{lease.target_op}")
                seen_targets.add(lease.target_op)
                updated.append(lease)
                continue
            rebound_any = True
            new_target = replacement if target_hit else lease.target_op
            new_anchor = replacement if anchor_hit else lease.window_anchor_op
            if (
                new_target is None or new_anchor is None
                or new_target not in self.nodes or new_anchor not in self.nodes
                or new_target == new_anchor
            ):
                raise ModelingError(f"rewrite_prefetch_composition_invalid:{lease.edit_id}")
            if new_target in seen_targets:
                raise ModelingError(f"rewrite_prefetch_duplicate_target:{new_target}")
            seen_targets.add(new_target)
            target_node = self.nodes[new_target]
            if target_hit:
                weight = _static_weight_value(target_node).value_or(0)
                if (
                    not isfinite(weight) or weight < lease.max_bytes
                    or node_hbm_bytes(target_node, self.work.get(new_target)) < lease.max_bytes
                    or _has_dynamic_weight(target_node)
                ):
                    raise ModelingError(f"rewrite_prefetch_composition_invalid:{lease.edit_id}")
            updated.append(replace(lease, target_op=new_target, window_anchor_op=new_anchor))
        if rebound_any:
            topo = {node.op_id: index for index, node in enumerate(_topological_nodes(self.nodes))}
            for lease in updated:
                if topo[lease.window_anchor_op] >= topo[lease.target_op]:
                    raise ModelingError(f"rewrite_prefetch_anchor_not_ready:{lease.edit_id}")
        self.leases = updated

    def _update_stream_after_replace(self, removed: set[str], replacement: str | None) -> None:
        if self.stream is None:
            return
        assign = dict(self.stream.assignments)
        if replacement is not None:
            lanes = {assign.get(key) or MAIN_STREAM for key in removed}
            if replacement in assign:
                lanes.add(assign[replacement])
            if len(lanes) > 1:
                raise ModelingError("rewrite_cross_stream_contraction")
            if lanes:
                assign[replacement] = lanes.pop()

        def stream_endpoint(key: str) -> str | None:
            return replacement if key in removed else key

        events = []
        for event in self.stream.events:
            rec = stream_endpoint(event.record_after)
            waits = tuple(_unique_keys(t for item in event.wait_before if (t := stream_endpoint(item)) and t != rec))
            if rec and waits:
                events.append(replace(event, record_after=rec, wait_before=waits))
        self.stream = replace(
            self.stream,
            assignments=tuple((key, value) for key, value in assign.items() if key not in removed),
            events=tuple(events),
        )

    def _replace_nodes_ssa(
        self,
        matched: tuple[LogicalOpNode, ...],
        replacement_node: LogicalOpNode | None,
        replacement_id: str | None,
        outputs: _PortNames | None = None,
        *,
        non_convex_edit_id: str = "",
    ) -> None:
        """Replace ``matched`` via ``ir/graph_rewriter.replace_subgraph_nodes`` + execution slots."""
        removed = {node.op_id for node in matched} - ({replacement_id} if replacement_id else set())
        cur_nodes = tuple(self.nodes.values())
        if replacement_id is None:
            stripped = tuple(
                node if node.op_id in removed else _strip_removed_references(node, removed)
                for node in cur_nodes
            )
            rewritten, _ = replace_subgraph_nodes(
                stripped, matched, (), {}, rank=self.replica, preserve_shape=False, preserve_dtype=False,
            )
            self.nodes = {node.op_id: node for node in rewritten}
            for key in removed:
                self.work.pop(key, None)
                self.originals.pop(key, None)
            self._update_stream_after_replace(removed, None)
            self._rebind_leases_after_replace(removed, None)
            return

        target_node = replacement_node if replacement_node is not None else self.nodes[replacement_id]
        target_out_names = {spec.name for spec in target_node.logical_outputs}
        default_target_port = target_node.logical_outputs[0].name if target_node.logical_outputs else "output"
        output_map: list[tuple[GraphPortRef, GraphPortRef] | tuple[NodeId, NodeId]] = []
        for old_node in matched:
            if old_node.op_id == replacement_id:
                continue
            if all(spec.name in target_out_names for spec in old_node.logical_outputs):
                output_map.append((NodeId(old_node.op_id), NodeId(replacement_id)))
            for spec in old_node.logical_outputs:
                canon_name = "output" if spec.name == "out" else spec.name
                mapped_name = (outputs or {}).get((old_node.op_id, canon_name, 0))
                if mapped_name is None:
                    mapped_name = spec.name if spec.name in target_out_names else default_target_port
                if mapped_name not in target_out_names:
                    mapped_name = default_target_port
                output_map.append((
                    GraphPortRef(NodeId(old_node.op_id), PortName(spec.name)),
                    GraphPortRef(NodeId(replacement_id), PortName(mapped_name)),
                ))

        norm_nodes, colon_map = _normalize_colon_bindings_for_rewrite(cur_nodes, removed)
        replacements: tuple[LogicalOpNode, ...] = (replacement_node,) if replacement_node is not None else ()
        try:
            rewritten, _ = replace_subgraph_nodes(
                norm_nodes, matched, replacements, output_map,
                rank=self.replica, preserve_shape=False, preserve_dtype=False,
            )
        except ModelingError as error:
            if str(error) == "non_convex_subgraph_rewrite" and non_convex_edit_id:
                raise ModelingError(f"NON_CONVEX_REGION:{non_convex_edit_id}") from error
            raise
        rewritten = _restore_colon_bindings_after_rewrite(rewritten, replacement_id, colon_map, outputs)
        rewritten = tuple(
            node if node.op_id == replacement_id else _rewire_execution_producers(node, removed, replacement_id)
            for node in rewritten
        )
        self.nodes = {node.op_id: node for node in rewritten}
        for key in removed:
            self.work.pop(key, None)
            self.originals.pop(key, None)
        self._update_stream_after_replace(removed, replacement_id)
        self._rebind_leases_after_replace(removed, replacement_id)

    def _assemble_fused_node(
        self, *, fused_id: str, spec: FuseRegion, ordered: tuple[LogicalOpNode, ...], keys: set[str],
        kernel_for: Mapping[str, int], dependencies: Mapping[str, set[str]],
        boundary: tuple[tuple[str, str], ...], typed: tuple[TensorGeometry, ...],
        named: Mapping[str, str], cut: set[str], live: set[_PortKey],
        read: float, write: float, saved_aic: float = 0.0, saved_aiv: float = 0.0,
        fixpipe_bytes: float = 0.0,
    ) -> tuple[LogicalOpNode, _BridgeWork, _PortNames]:
        """[Cohesive-Pipeline] Assemble one fused SSA LogicalOpNode and its conserved port/traffic contracts."""
        tail = ordered[-1]
        tail_work = self.work.get(tail.op_id)
        matrix: dict[str, float] = {}
        for node in ordered:
            nw = self.work.get(node.op_id)
            for dtype, amount in node_matrix_flops(node, nw):
                matrix[dtype] = matrix.get(dtype, 0.0) + amount
        link_scope = next(
            (node_link_scope(item, self.work.get(item.op_id)) for item in ordered if node_link_bytes(item, self.work.get(item.op_id))),
            node_link_scope(tail, tail_work),
        )
        boundary_abis = tuple(b.abi_id for b in spec.kernel_boundaries)
        abi = boundary_abis[0] if len(boundary_abis) == 1 else "+".join(boundary_abis)
        reserved = {name for _, name, _ in live} | set(node_returns(tail)) | {"op", "out"}
        outputs: _PortNames = {}
        used: set[tuple[str, int]] = set()

        def output_order(item: _PortKey) -> tuple[bool, _PortKey]:
            return item[0] != tail.op_id, item

        for dep, name, version in sorted(live, key=output_order):
            port = name
            while (port, version) in used or (port != name and port in reserved):
                port = f"{port}__{dep}"
            outputs[dep, name, version] = port
            used.add((port, version))
        fused_outputs: list[TensorGeometry] = []
        for node in ordered:
            for tensor in node.ports.tensor_outputs:
                identity = _geometry_port(OpRef("atom", node.op_id), tensor)
                tensor_key = (node.op_id, identity.name, identity.version)
                if tensor_key in outputs:
                    fused_outputs.append(replace(
                        tensor, port=PortName(outputs[tensor_key]), producer=Slot.of(NodeId(fused_id)),
                    ))
        represented = {(port.port.value, port.data_version.value_or(0)) for port in fused_outputs}
        fused_outputs.extend(
            TensorGeometry(PortName(name), producer=Slot.of(NodeId(fused_id)), data_version=Slot.of(version))
            for (_, _, version), name in outputs.items() if (name, version) not in represented
        )
        law2_keys = [_law2_sibling_key(node, all_nodes=self.nodes, work_map=self.work) for node in ordered]
        is_law2_sibling_gemm = (
            len(ordered) >= 2 and len(set(kernel_for.values())) == 1
            and all(not (dependencies[node.op_id] & keys) for node in ordered)
            and all(k is not None for k in law2_keys) and len(set(law2_keys)) == 1
            and all(not any(prod_id in keys for prod_id, _, _ in k[0]) for k in law2_keys if k is not None)
        )
        first_shape = node_shape(ordered[0], self.work.get(ordered[0].op_id))
        tail_shape = node_shape(tail, tail_work)
        fused_shape = (
            (int(first_shape[0]), sum(int(node_shape(n, self.work.get(n.op_id))[1]) for n in ordered), int(first_shape[2]))
            if is_law2_sibling_gemm else tail_shape
        )
        fused_mte2 = sum(node_mte2_bytes(n, self.work.get(n.op_id)) for n in ordered) - read
        fused_mte3 = sum(node_mte3_bytes(n, self.work.get(n.op_id)) for n in ordered) - write
        fused_hbm = sum(node_hbm_bytes(n, self.work.get(n.op_id)) for n in ordered) - read - write
        provenance = tail.provenance
        for key, val in (
            ("abi_query_digest", spec.abi_query_digest),
            ("lowering_id", spec.lowering_id), ("lowering_sha256", spec.lowering_sha256),
        ):
            if val:
                provenance = provenance.with_entry(key, val)
        if spec.abi_verdict is not None:
            provenance = provenance.with_entry("abi_verdict_status", spec.abi_verdict.status)
            provenance = provenance.with_entry("abi_verdict_entry_id", spec.abi_verdict.matched_entry_id)
            provenance = provenance.with_entry("abi_verdict_manifest_sha256", spec.abi_verdict.probe_manifest_sha256)
        lowering = replace(
            tail.execution.lowering,
            abi_id=Slot.of(abi),
            implementation=Slot.of(abi),
            law2_block_gemm=Slot.of(is_law2_sibling_gemm),
        )
        execution = _fused_owner_execution(
            ordered, tail.execution, fused_mte2, saved_aic, saved_aiv, work_map=self.work,
        )
        rewrite = replace(
            execution.rewrite.value,
            fusion_tier=Slot.of(op_enums.parse_fusion_tier(spec.fusion_tier)),
            backend_target=Slot.of(op_enums.parse_transport_backend(spec.backend_target)) if spec.backend_target else EMPTY_SLOT,
        )
        memory = replace(
            execution.memory,
            ub_peak_bytes=Slot.of(float(spec.ub_peak_bytes)) if spec.ub_peak_bytes > 0 else EMPTY_SLOT,
            ub_wall_bytes=Slot.of(float(spec.ub_wall_bytes)) if spec.ub_wall_bytes > 0 else EMPTY_SLOT,
        )
        execution = replace(execution, lowering=lowering, memory=memory, rewrite=Slot.of(rewrite))
        quant = replace(tail.quant, fixpipe_bytes=Slot.of(fixpipe_bytes) if fixpipe_bytes > 0 else EMPTY_SLOT)
        if is_law2_sibling_gemm:
            packed = [member.quant.packed_weight_bytes for member in ordered]
            weight_scales = [member.quant.weight_scale_bytes for member in ordered]
            act_scales = [member.quant.activation_scale_bytes for member in ordered]
            quant = replace(
                quant,
                packed_weight_bytes=Slot.of(sum(slot.value for slot in packed)) if all(slot.present for slot in packed) else EMPTY_SLOT,
                weight_scale_bytes=Slot.of(sum(slot.value for slot in weight_scales)) if all(slot.present for slot in weight_scales) else EMPTY_SLOT,
                activation_scale_bytes=Slot.of(max(slot.value for slot in act_scales)) if all(slot.present for slot in act_scales) else EMPTY_SLOT,
            )
            weights = [member.execution.operands.value_or(_EMPTY_OPERANDS).weight_bytes for member in ordered]
            weight_bytes = Slot.of(sum(slot.value for slot in weights)) if all(slot.present for slot in weights) else EMPTY_SLOT
            execution = replace(execution, operands=Slot.of(replace(
                execution.operands.value_or(_EMPTY_OPERANDS), weight_bytes=weight_bytes,
            )))
        group_axis = next((node.sharding.group_axis for node in ordered if node.sharding.group_axis.present), EMPTY_SLOT)

        def named_producer(key: str) -> Slot[NodeId]:
            return Slot.of(NodeId(named[key])) if key in named else EMPTY_SLOT

        explicit = {port for node in ordered for port in logical_input_port_entries(node)}
        kept_bindings = tuple(
            PortBindingRecord(NodeId(dep), PortName(p)) for dep, p in boundary if (dep, p) in explicit
        )
        ports = replace(
            tail.ports,
            tensor_inputs=typed,
            tensor_outputs=tuple(fused_outputs),
            input_bindings=Slot.of(kept_bindings) if kept_bindings else EMPTY_SLOT,
            activation_producer=named_producer("activation_producer"),
            payload_producer=named_producer("payload_producer"),
            topk_ids_producer=named_producer("topk_ids_producer"),
        )
        operands = execution.operands.value_or(_EMPTY_OPERANDS)
        operands = replace(
            operands,
            activation_scale_producer=named_producer("activation_scale_producer"),
            group_list_producer=named_producer("group_list_producer"),
            inverse_index_producer=named_producer("inverse_index_producer"),
        )
        matrix_contract = execution.matrix.value_or(_EMPTY_MATRIX)
        backing = matrix_contract.backing.value_or(_EMPTY_BACKING)
        backing = replace(backing, weight_scale_producer=named_producer("weight_scale_producer"))
        if backing != _EMPTY_BACKING or matrix_contract.backing.present:
            matrix_contract = replace(matrix_contract, backing=Slot.of(backing))
        if is_law2_sibling_gemm:
            matrix_contract = replace(matrix_contract, matrix_shape=Slot.of(fused_shape))
        execution = replace(
            execution,
            operands=Slot.of(operands) if operands != _EMPTY_OPERANDS or execution.operands.present else EMPTY_SLOT,
            matrix=Slot.of(matrix_contract) if matrix_contract != _EMPTY_MATRIX or execution.matrix.present else EMPTY_SLOT,
            moe=replace(execution.moe, mc2_active_mask_producer=named_producer("mc2_active_mask_producer")),
        )
        tail_dtype = node_dtype(tail, tail_work)
        dt_code = _resolve_dtype_code(tail_dtype)
        out_specs: list[TensorSpec] = []
        seen_specs: set[str] = set()
        for out_name in _unique_keys(("output", *node_returns(tail), *(ref.name for ref in spec.preserve_ports), *outputs.values())):
            if out_name not in seen_specs:
                out_specs.append(TensorSpec(out_name, fused_shape, dt_code, _tensor_logical_bytes(fused_shape, dt_code)))
                seen_specs.add(out_name)
        in_specs: list[TensorSpec] = []
        in_producers: list[tuple[int, str, str]] = []
        for idx, (dep, port_s) in enumerate(boundary):
            short = _positional_name(dep, port_s)
            in_specs.append(TensorSpec(port_s, fused_shape, dt_code, 0))
            if dep in self.nodes:
                in_producers.append((idx, dep, short))
        fused = replace(
            tail,
            op_id=fused_id,
            semantic_kind="rewrite_fused",
            source_boundary="",
            logical_inputs=tuple(in_specs),
            logical_outputs=tuple(out_specs),
            input_producers=tuple(in_producers),
            ports=ports,
            quant=quant,
            execution=execution,
            provenance=provenance,
            sharding=replace(tail.sharding, group_axis=group_axis),
        )
        fused = _apply_incoming_controls_logical(fused, ordered, keys, boundary, self.nodes)
        extra_data = tuple(d for d in sorted(cut) if d not in set(fused.control_deps))
        fused = replace(fused, data_deps=tuple(_unique_keys((*fused.data_deps, *extra_data))))
        fused_work = _BridgeWork(
            flops=sum(node_flops(n, self.work.get(n.op_id)) for n in ordered),
            matrix_flops_typed=dtype_flop_entries(tuple(sorted((dt, val) for dt, val in matrix.items() if val))),
            hbm_bytes=fused_hbm,
            mte2_bytes=fused_mte2,
            mte3_bytes=fused_mte3,
            vector_ops=sum(node_vector_ops(n, self.work.get(n.op_id)) for n in ordered),
            link_bytes=sum(node_link_bytes(n, self.work.get(n.op_id)) for n in ordered),
            link_scope=link_scope,
            dtype=tail_dtype,
            layout=tail_work.layout if tail_work is not None else "contiguous",
            shape_dims=fused_shape,
            semantic_dims=fused_shape if is_law2_sibling_gemm else (tail_work.semantic_dims if tail_work else fused_shape),
            padded_dims=fused_shape if is_law2_sibling_gemm else (tail_work.padded_dims if tail_work else fused_shape),
            launch_dims=fused_shape if is_law2_sibling_gemm else (tail_work.launch_dims if tail_work else fused_shape),
            precision_abi=node_precision_abi(tail, tail_work),
        )
        return fused, fused_work, outputs

    def fuse(self, edit: Edit, scenario: ResolvedScenario, spec: FuseRegion) -> _EditOutcome:
        members = tuple(self.resolve(ref) for ref in spec.members)
        keys = {node.op_id for node in members}
        if not members or len(members) != len(keys) or not spec.kernel_boundaries:
            raise ModelingError("rewrite_fusion_members_invalid")
        kernel_for: dict[str, int] = {}
        for index, kernel in enumerate(spec.kernel_boundaries):
            if not kernel.abi_id or not kernel.members:
                raise ModelingError("rewrite_empty_kernel_boundary")
            for ref in kernel.members:
                op_id = self.resolve(ref).op_id
                if op_id in kernel_for:
                    raise ModelingError("rewrite_duplicate_kernel_member")
                kernel_for[op_id] = index
        if keys != kernel_for.keys():
            raise ModelingError("rewrite_kernel_boundary_membership")
        assignments = dict(self.stream.assignments) if self.stream is not None else {}
        if len({
            (node.stage, node.role, assignments.get(node.op_id) or node.stream or MAIN_STREAM)
            for node in members
        }) != 1:
            raise ModelingError("rewrite_fusion_cross_execution_domain")
        cur_nodes = tuple(self.nodes.values())
        if not _nodes_convex(cur_nodes, keys, self.stream):
            raise ModelingError(f"NON_CONVEX_REGION:{edit.edit_id}")
        ordered = tuple(node for node in _topological_nodes(self.nodes) if node.op_id in keys)
        all_deps = _node_dependencies(cur_nodes, self.stream)
        dependencies = {k: all_deps[k] for k in keys}
        if any(kernel_for[dep] > kernel_for[node.op_id] for node in ordered for dep in dependencies[node.op_id] if dep in keys):
            raise ModelingError("rewrite_kernel_boundary_dependency_order")
        boundary = tuple(_unique_keys(
            port for node in ordered
            for port in (*logical_operand_ports(node, self.nodes), *logical_input_port_entries(node))
            if port[0] not in keys
        ))
        typed = tuple(
            port for node in ordered for port in node.ports.tensor_inputs
            if not port.producer.present or port.producer.value.value not in keys
        )
        named = {
            key: dep for node in ordered for key, dep in _named_inputs(node).items()
            if dep not in keys and dep in self.nodes
        }
        cut = {dep for node in ordered for dep in (*node_deps(node), *dependencies[node.op_id]) if dep not in keys}
        successors = _node_successors(cur_nodes)
        consumer_ids = {cid for k in keys for cid in successors.get(k, ()) if cid not in keys and cid in self.nodes}
        users = tuple(self.nodes[cid] for cid in consumer_ids)
        declared_ports = {
            replace(_geometry_port(OpRef("atom", producer), port), name=name, version=version)
            for node in users for port in node.ports.tensor_inputs
            if port.producer.present and port.producer.value.value in keys
            for producer, name, version in (_tensor_source_key(port),)
        }
        declared = {(port.op.id, port.name, port.version) for port in declared_ports}
        retained_ports = {replace(ref, op=OpRef("atom", self.port(ref).op_id)) for ref in spec.preserve_ports}
        retained = {(port.op.id, port.name, port.version) for port in retained_ports}
        typed_edges = {
            (node.op_id, port.producer.value.value) for node in users
            for port in node.ports.tensor_inputs if port.producer.present and port.producer.value.value in keys
        }
        consumed = {
            (dep, _positional_name(dep, port), 0) for node in users
            for dep, port in logical_operand_ports(node, self.nodes) if dep in keys
            and ((node.op_id, dep) not in typed_edges or (dep, port) in logical_input_port_entries(node))
        }
        named_outputs = {
            (dep, "output", 0) for node in users for dep in _named_inputs(node).values()
            if dep in keys and (node.op_id, dep) not in typed_edges
        }
        live_out = consumed | declared | named_outputs
        readers = {dep for dep, _, _ in live_out}
        preserved = {dep for dep, _, _ in retained}
        if preserved - (keys | cut):
            raise ModelingError("rewrite_fusion_port_outside_cut")
        tail_id = ordered[-1].op_id
        if any(key[0] != tail_id for key in live_out - retained) or any(
            port.op.id != tail_id for port in declared_ports - retained_ports
        ):
            raise ModelingError("rewrite_fusion_live_out_unpreserved")
        if (
            any(node_link_bytes(n, self.work.get(n.op_id)) for n in ordered)
            and len({node_link_scope(n, self.work.get(n.op_id)) for n in ordered if node_link_bytes(n, self.work.get(n.op_id))}) > 1
        ):
            raise ModelingError("rewrite_fusion_mixed_link_scopes")
        if (
            len(ordered) >= 2 and len(set(kernel_for.values())) == 1
            and not any(dependencies[node.op_id] & keys for node in ordered)
            and has_illegal_cross_precision_merge_logical(ordered, work_map=self.work)
        ):
            raise ModelingError("rewrite_fusion_precision_abi_mismatch")
        fused_id = f"rewrite:{edit.edit_id}"
        if fused_id in self.nodes:
            raise ModelingError(f"rewrite_duplicate_fused_id:{fused_id}")
        path = _path(scenario, self.replica, ordered[-1].stage)
        read, write, saved_aic, saved_aiv, fixpipe_b = _resident_savings_detail(
            ordered, kernel_for, preserved, readers, path, all_nodes=self.nodes,
            work_map=self.work, orig_map=self.originals,
        )
        live = live_out | {key for key in retained if key[0] in keys}
        fused, fused_work, outputs = self._assemble_fused_node(
            fused_id=fused_id, spec=spec, ordered=ordered, keys=keys,
            kernel_for=kernel_for, dependencies=dependencies, boundary=boundary,
            typed=typed, named=named, cut=cut, live=live,
            read=read, write=write, saved_aic=saved_aic, saved_aiv=saved_aiv, fixpipe_bytes=fixpipe_b,
        )
        self.work[fused_id] = fused_work
        self._replace_nodes_ssa(ordered, fused, fused_id, outputs, non_convex_edit_id=edit.edit_id)
        self.absorbed[fused_id] = tuple(
            atom for node in ordered for atom in self.absorbed.pop(node.op_id, (node.op_id,))
        )
        self.tiers[fused_id] = spec.fusion_tier
        for key in keys:
            self.tiers.pop(key, None)
        return tuple(node.op_id for node in ordered), (fused_id,)

    def hoist(self, spec: HoistOrDeduplicate) -> _EditOutcome:
        members = tuple(self.resolve(ref) for ref in spec.targets)
        if not members or len({node.op_id for node in members}) != len(members):
            raise ModelingError("rewrite_hoist_targets_invalid")
        ids = tuple(node.op_id for node in members)
        if spec.scope == "device_group_list_elide_d2h":
            for node in members:
                transport = node.execution.transport.value_or(_EMPTY_TRANSPORT)
                fam = _node_family_label(node)
                if not (transport.device_group_list_elide_d2h.value_or(False)
                        or fam in {"split", "routing", "router"} | _HOST_SYNC_FAMILIES):
                    raise ModelingError(f"rewrite_d2h_ineligible:{node.op_id}")
                if fam in _HOST_SYNC_FAMILIES:
                    deps = node_deps(node)
                    nw = self.work.get(node.op_id)
                    if (len(deps) != 1 or deps[0] not in self.nodes or node_flops(node, nw)
                            or node_matrix_flops(node, nw) or node_vector_ops(node, nw) or node_link_bytes(node, nw)):
                        raise ModelingError(f"rewrite_d2h_dependency_unbound:{node.op_id}")
                    source, = deps
                    self.nodes[source] = _with_device_group_list(self.nodes[source])
                    self._replace_nodes_ssa((self.nodes[node.op_id],), None, source)
                    continue
                self.nodes[node.op_id] = _with_device_group_list(self.nodes[node.op_id], elide_d2h=True)
            self.elided.extend(ids)
            return ids, tuple(key for key in ids if key in self.nodes)
        if any(
            node_link_bytes(node, self.work.get(node.op_id))
            or node.execution.rewrite.value_or(_EMPTY_REWRITE).state_effect.value_or(False)
            or node.op_id in self.absorbed
            for node in members
        ):
            raise ModelingError("rewrite_hoist_effectful")
        if spec.scope == "load_time":
            initialized = set(self.hoisted)
            deps_map = _node_dependencies(tuple(self.nodes.values()))
            for node in _topological_nodes(self.nodes):
                if _immutable(node, self.work.get(node.op_id)) and deps_map[node.op_id] <= initialized:
                    initialized.add(node.op_id)
            if set(ids) - initialized:
                raise ModelingError("rewrite_load_time_dynamic_input")
            self._replace_nodes_ssa(tuple(self.nodes[oid] for oid in ids), None, None)
            self.hoisted.extend(ids)
            return ids, ()

        def signature(node: LogicalOpNode) -> str:
            return _json_digest(
                (replace(node, op_id="").semantic_projection(), self.work.get(node.op_id)),
                default=_schema_digest_default,
            )

        expected = signature(members[0])
        if any(
            not node.execution.rewrite.value_or(_EMPTY_REWRITE).pure.value_or(False) or signature(node) != expected
            for node in members
        ):
            raise ModelingError("rewrite_cse_signature_mismatch")
        canonical = next(key for key in self.nodes if key in ids)
        deleted = tuple(key for key in ids if key != canonical)
        for dup_id in deleted:
            self._replace_nodes_ssa((self.nodes[dup_id],), None, canonical)
        return deleted, (canonical,)


def replay_nodes_logical(nodes: Sequence[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    """Strip candidate ``fuse_regions`` declarations from SSA nodes prior to replay."""
    replay: list[LogicalOpNode] = []
    for node in nodes:
        rewrite = node.execution.rewrite
        if rewrite.present and rewrite.value.fuse_regions:
            node = replace(
                node,
                execution=replace(node.execution, rewrite=Slot.of(replace(rewrite.value, fuse_regions=()))),
            )
        replay.append(node)
    return tuple(replay)


def replay_ops(ops: Sequence[OpSpec]) -> tuple[OpSpec, ...]:
    """# TEMP_B2_TO_B4_BRIDGE: delegate ``replay_ops`` to ``replay_nodes_logical``."""
    if not ops:
        return ()
    nodes, works, origs = opspecs_to_logical_nodes(ops)
    cleaned = replay_nodes_logical(nodes)
    return tuple(
        logical_node_to_opspec(node, original=origs.get(node.op_id), work=works.get(node.op_id))
        for node in cleaned
    )


def _immutable(node: LogicalOpNode, work: _BridgeWork | None = None) -> bool:
    rewrite = node.execution.rewrite.value_or(_EMPTY_REWRITE)
    return (
        rewrite.constant.value_or(False) or rewrite.immutable.value_or(False)
        or rewrite.load_time.value_or(False) or node.semantic_kind == "constant"
    ) and not (node_link_bytes(node, work) or rewrite.state_effect.value_or(False))


class _LanePoolOwners(Protocol):
    @property
    def isolation(self) -> str: ...

    @property
    def aic(self) -> tuple[int, ...]: ...

    @property
    def aiv(self) -> tuple[int, ...]: ...

    @property
    def pool_aic(self) -> tuple[int, ...]: ...

    @property
    def pool_aiv(self) -> tuple[int, ...]: ...

    @property
    def aic_limit(self) -> int: ...

    @property
    def aiv_limit(self) -> int: ...


def _lane_pool_unit_ids(lane_owners: _LanePoolOwners | None, pool: str, total_units: int) -> tuple[int, ...]:
    """Resolve physical pool unit IDs owned by ``lane_owners`` for ``pool``."""
    count = max(1, int(total_units))
    if lane_owners is None:
        return tuple(range(count))
    if pool in {"l1", "l0a", "l0b", "l0c"}:
        if lane_owners.isolation == "disjoint" and lane_owners.aic:
            return tuple(int(u) for u in lane_owners.aic)
        pool_ids = tuple(int(u) for u in lane_owners.pool_aic) if lane_owners.pool_aic else tuple(range(count))
        lim = int(lane_owners.aic_limit) if lane_owners.aic_limit else len(pool_ids)
        return pool_ids[:max(1, min(lim, len(pool_ids)))]
    if pool == "ub":
        if lane_owners.isolation == "disjoint" and lane_owners.aiv:
            return tuple(int(u) for u in lane_owners.aiv)
        pool_ids = tuple(int(u) for u in lane_owners.pool_aiv) if lane_owners.pool_aiv else tuple(range(count))
        lim = int(lane_owners.aiv_limit) if lane_owners.aiv_limit else len(pool_ids)
        return pool_ids[:max(1, min(lim, len(pool_ids)))]
    return tuple(range(count))


def _prefetch(draft: _RankDraft, edit: Edit, scenario: ResolvedScenario, spec: WeightPrefetch) -> _EditOutcome:
    target = draft.port(spec.target_port, include_inputs=True)
    anchor = draft.port(spec.window_anchor)
    if spec.target_port.name != "weight":
        raise ModelingError("rewrite_prefetch_static_weight_required")
    if target.stage != anchor.stage or target.op_id == anchor.op_id:
        raise ModelingError("rewrite_prefetch_window_invalid")
    ordered = {node.op_id: i for i, node in enumerate(_topological_nodes(draft.nodes))}
    if ordered[anchor.op_id] >= ordered[target.op_id]:
        raise ModelingError("rewrite_prefetch_anchor_not_ready")
    weight = _static_weight_value(target).value_or(0)
    if not isfinite(weight) or weight <= 0 or _has_dynamic_weight(target) or spec.target_port.version != 0:
        raise ModelingError("rewrite_prefetch_static_weight_required")
    if spec.max_bytes is not None and (type(spec.max_bytes) is not int or spec.max_bytes < 0):
        raise ModelingError("rewrite_prefetch_max_bytes_invalid")
    if any(lease.target_op == target.op_id for lease in draft.leases):
        raise ModelingError("rewrite_prefetch_duplicate_target")
    die = _die(scenario, draft.replica, target.stage)
    path = _path(scenario, draft.replica, target.stage)
    if draft.stream is not None:
        assignments = dict(draft.stream.assignments)
        lane = assignments.get(target.op_id, target.stream or MAIN_STREAM)
    else:
        lane = target.stream or MAIN_STREAM
    lane_owners = bind_stream_owners(draft.stream, path).get(lane) if draft.stream is not None else None
    unit_ids = _lane_pool_unit_ids(lane_owners, spec.pool, max(1, int(die.pool_units(spec.pool))))
    units = len(unit_ids)
    cap = path.usable_bytes(spec.pool) * units
    limit = cap if spec.max_bytes is None else min(cap, spec.max_bytes)
    amount = min(int(weight), int(node_hbm_bytes(target, draft.work.get(target.op_id))), limit)
    if amount:
        draft.leases.append(PrefetchLease(
            edit.edit_id, target.op_id, spec.target_port.name,
            anchor.op_id, spec.pool, amount, replica=draft.replica,
            physical_units=units, physical_unit_ids=unit_ids,
        ))
    return ((target.op_id,) if amount else ()), (target.op_id,)


def _quantize(draft: _RankDraft, spec: QuantizeContract, scenario: ResolvedScenario) -> _EditOutcome:
    if spec.group_size is not None and spec.group_size < 0:
        raise ModelingError("rewrite_quant_group_invalid")
    for dtype in (spec.w_dtype, spec.a_dtype, spec.kv_dtype):
        if dtype is not None:
            dtype_bytes(dtype)
    if spec.scale_dtype is not None and spec.scale_dtype != "":
        dtype_bytes(spec.scale_dtype)
    model_quant = scenario.case.model.quant
    contract = model_quant.value if model_quant.present else None
    if contract is not None:
        declared = (contract.weight_format, contract.activation_format, contract.kv_dtype)
        if (
            declared != (spec.w_dtype, spec.a_dtype, spec.kv_dtype)
            or (spec.group_size is not None and spec.group_size != contract.activation_group_size)
            or (spec.scale_dtype is not None and spec.scale_dtype != contract.activation_scale_format)
        ):
            raise ModelingError("rewrite_quant_precision_mismatch")
    active = set(spec.scope) - set(spec.exclusions)
    found = []
    for node in draft.nodes.values():
        rewrite = node.execution.rewrite.value_or(_EMPTY_REWRITE)
        scopes = {node.op_id, _node_family_label(node), *rewrite.model_scope.entries, *rewrite.quant_scope.entries}
        if not (scopes & active) or scopes.intersection(spec.exclusions):
            continue
        quant = node.quant
        declared_formats = (
            (quant.weight_format.text_or(""), spec.w_dtype),
            (quant.weight_dtype.value.value if quant.weight_dtype.present else "", spec.w_dtype),
            (quant.activation_format.value.value if quant.activation_format.present else "", spec.a_dtype),
            (quant.kv_cache_dtype.value.value if quant.kv_cache_dtype.present else "", spec.kv_dtype),
        )
        if any(actual and actual != expected for actual, expected in declared_formats):
            raise ModelingError(f"rewrite_quant_precision_mismatch:{node.op_id}")
        nw = draft.work.get(node.op_id)
        if contract is None and node_flops(node, nw) and node_dtype(node, nw) not in {spec.w_dtype, spec.a_dtype}:
            raise ModelingError(f"rewrite_quant_precision_mismatch:{node.op_id}")
        found.append(node.op_id)
    return tuple(found), tuple(found)


def _schedule(
    draft: _RankDraft, spec: StreamSchedule, scenario: ResolvedScenario, all_ids: set[str],
) -> _EditOutcome:
    def present(ref: OpRef) -> bool:
        return ref.id in (draft.nodes if ref.kind == "atom" else draft.handles)

    assignments = tuple((draft.resolve(ref).op_id, lane) for ref, lane in spec.assignments if present(ref))
    events = []
    for event in spec.events:
        endpoints = {event.record_after, *event.wait_before}
        if endpoints <= draft.nodes.keys():
            events.append(event)
        elif endpoints & draft.nodes.keys() or endpoints - all_ids:
            raise ModelingError(f"rewrite_stream_event_endpoint_missing:{event.event_id}")
    plan = StreamPlan(draft.replica, spec.lanes, assignments, tuple(events))
    for stage in {node.stage for node in draft.nodes.values()}:
        bind_stream_owners(plan, _path(scenario, draft.replica, stage))
    _check_stream_logical(
        _topological_nodes(draft.nodes), plan, work_map=draft.work, orig_map=draft.originals,
    )
    draft.stream = plan
    return tuple(key for key, _ in assignments), ()


def _target_edit(
    draft: _RankDraft, edit: Edit, scenario: ResolvedScenario,
    spec: SelectTemplate | PipelineTiles | CollectiveTransform,
) -> _EditOutcome:
    target = draft.resolve(spec.target)
    key = target.op_id
    rewrite = target.execution.rewrite.value_or(_EMPTY_REWRITE)
    if isinstance(spec, SelectTemplate):
        params = {param.name: param.value for param in spec.params}
        if (
            not spec.template_id or len(params) != len(spec.params)
            or any(type(k) is not str or type(v) not in {str, int, bool} for k, v in params.items())
        ):
            raise ModelingError("rewrite_template_params_invalid")
        uses_simt = params.get("uses_simt")
        rewrite = replace(
            rewrite,
            template_id=Slot.of(KernelId(spec.template_id)),
            template_param_uses_simt=Slot.of(uses_simt) if isinstance(uses_simt, bool) else EMPTY_SLOT,
        )
        draft.nodes[key] = replace(target, execution=replace(target.execution, rewrite=Slot.of(rewrite)))
        draft.templates.append(TemplateBinding(
            edit.edit_id, key, spec.tier, spec.template_id, spec.params, replica=draft.replica,
        ))
    elif isinstance(spec, PipelineTiles):
        tile = spec.tile_spec
        if isinstance(tile, VariantRef):
            variant = next((item for item in rewrite.tile_variants if item.variant_id == tile.variant_id), None)
            if variant is None:
                raise ModelingError(f"rewrite_tile_variant_unknown:{tile.variant_id}")
            tile = _tile_pipeline(variant)
        if tile is None and spec.cohort_split == "none":
            return (), (key,)
        if spec.cohort_split == "dbo_2cohort":
            fam = _node_family_label(target)
            if fam not in _DBO_FAMILIES:
                raise ModelingError(f"rewrite_dbo_family_unsupported:{fam}")
            matrix = target.execution.matrix.value_or(_EMPTY_MATRIX)
            shape = node_shape(target, draft.work.get(key))
            rows = matrix.routed_rows.value_or(shape[0] if shape else 0)
            if target.execution.lowering.matrix_group_rows:
                rows = sum(target.execution.lowering.matrix_group_rows)
            if rows // 2 <= 0:
                raise ModelingError(f"rewrite_dbo_empty_cohort:{key}")
        if tile is not None:
            _, candidate = _solve_tiles_logical(
                scenario, draft.replica, target, tile, draft.stream,
                work=draft.work.get(key), original=draft.originals.get(key),
            )
            rewrite = replace(rewrite, tile_uses_simt=Slot.of(candidate.uses_simt))
            draft.nodes[key] = replace(target, execution=replace(target.execution, rewrite=Slot.of(rewrite)))
        draft.tiles.append(TileBinding(edit.edit_id, key, spec.cohort_split, tile, replica=draft.replica))
    elif isinstance(spec, CollectiveTransform):
        fam = _node_family_label(target)
        if not (node_link_bytes(target, draft.work.get(key)) > 0 or fam in _COLLECTIVE_FAMILIES):
            raise ModelingError(f"rewrite_collective_target_invalid:{key}")
        if not spec.mode or not any(link.name == spec.topology_route for link in scenario.case.machine.links):
            raise ModelingError(f"rewrite_collective_route_unknown:{spec.topology_route}")
        transport = target.execution.transport.value_or(_EMPTY_TRANSPORT)
        collective = replace(
            transport.collective.value_or(_EMPTY_COLLECTIVE), topology_route=Slot.of(spec.topology_route),
        )
        draft.nodes[key] = replace(
            target,
            execution=replace(target.execution, transport=Slot.of(replace(transport, collective=Slot.of(collective)))),
        )
        draft.collectives.append(CollectiveRewriteRecord(
            edit.edit_id, key, spec.mode, spec.topology_route, replica=draft.replica,
        ))
    return (key,), (key,)


def _execute(draft: _RankDraft, edit: Edit, scenario: ResolvedScenario, all_ids: set[str]) -> _EditOutcome:
    match edit.operation:
        case EllipsisType():
            raise ModelingError(f"rewrite_edit_operation_invalid:{edit.edit_id}")
        case FuseRegion() as spec:
            return draft.fuse(edit, scenario, spec)
        case HoistOrDeduplicate() as spec:
            return draft.hoist(spec)
        case WeightPrefetch() as spec:
            return _prefetch(draft, edit, scenario, spec)
        case StreamSchedule() as spec:
            return _schedule(draft, spec, scenario, all_ids)
        case QuantizeContract() as spec:
            return _quantize(draft, spec, scenario)
        case spec:
            return _target_edit(draft, edit, scenario, spec)


def _apply_edit(edit: Edit, drafts: list[_RankDraft], scenario: ResolvedScenario) -> tuple[EditReceipt, tuple[str, ...]]:
    refs = tuple(_schema_references(edit.operation))
    if any(ref.kind == "atom" and not any(ref.id in d.nodes for d in drafts) for ref in refs):
        raise ModelingError(f"rewrite_unresolved_atom:{edit.edit_id}")
    all_ids = {key for draft in drafts for key in draft.nodes} if isinstance(edit.operation, StreamSchedule) else set()
    affected: dict[str, None] = {}
    results: dict[str, None] = {}
    eligible = 0
    for draft in drafts:
        if refs and not isinstance(edit.operation, StreamSchedule) and not all(
            ref.id in (draft.nodes if ref.kind == "atom" else draft.handles) for ref in refs
        ):
            continue
        eligible += 1
        touched, output = _execute(draft, edit, scenario, all_ids)
        draft.handles[edit.edit_id] = output
        affected.update(_unique_keys(touched))
        results.update(_unique_keys(output))
    if not eligible:
        raise ModelingError(f"rewrite_no_matching_rank:{edit.edit_id}")
    operation = edit.operation
    changes_streams = isinstance(operation, StreamSchedule) and (
        operation.events or operation.lanes != (StreamLane(MAIN_STREAM),)
        or scenario.stream_plans
        or any(node.stream not in {"", MAIN_STREAM} for draft in drafts for node in draft.nodes.values())
    )
    status: Literal["applied", "noop"] = "applied" if affected or changes_streams else "noop"
    return EditReceipt(edit.edit_id, type(edit.operation).__name__, status, tuple(affected)), tuple(results)


def apply_plan_logical(
    plan: RewritePlan,
    scenario: ResolvedScenario,
    *,
    logical_ranks: Sequence[LogicalRankNodes] | None = None,
    logical_graph: LogicalModelGraph | None = None,
    work_by_site: Mapping[tuple[int, str], _BridgeWork] = MappingProxyType({}),
    orig_by_site: Mapping[tuple[int, str], OpSpec] = MappingProxyType({}),
    project_executable: bool = True,
) -> AppliedPlan:
    """Single pure SSA ``LogicalOpNode`` rewrite engine backed by ``ir/graph_rewriter.py``."""
    if plan.edits:
        if plan.base_graph_sha256 != scenario.base_graph_sha256:
            raise ModelingError("rewrite_digest_mismatch:base_graph_sha256")
        if plan.framing_sha256 != scenario.framing_sha256:
            raise ModelingError("rewrite_digest_mismatch:framing_sha256")
    if logical_graph is not None:
        base_ranks: tuple[LogicalRankNodes, ...] = logical_graph.nodes_by_rank
    elif logical_ranks is not None:
        base_ranks = tuple(logical_ranks)
    else:
        base_ranks, extracted_work, extracted_orig = _extract_logical_ranks(
            scenario.logical_nodes, scenario.atomic_ops,
        )
        if not work_by_site:
            work_by_site = extracted_work
        if not orig_by_site:
            orig_by_site = extracted_orig

    streams = {stream.rank: stream for stream in scenario.stream_plans}
    drafts = [
        _RankDraft(
            replica,
            nodes,
            streams.get(replica),
            work_map={oid: w for (rep, oid), w in work_by_site.items() if rep == replica},
            orig_map={oid: op for (rep, oid), op in orig_by_site.items() if rep == replica},
        )
        for replica, nodes in base_ranks
    ]
    receipts: list[EditReceipt] = []
    handles: list[EditHandle] = []
    quantized: list[QuantizeContract] = []
    rejected: set[str] = set()
    for transaction in _edit_transactions(plan.edits):
        bundle = transaction[0].bundle_id
        candidate = [draft.fork() for draft in drafts] if bundle is not None else drafts
        results: list[tuple[EditReceipt, tuple[str, ...]]] = []
        try:
            for edit in transaction:
                if _edit_dependencies(edit) & rejected:
                    raise ModelingError(f"rewrite_rejected_dependency:{edit.edit_id}")
                results.append(_apply_edit(edit, candidate, scenario))
            if bundle is not None:
                for draft in candidate:
                    draft.logical_nodes(edited=True)
        except ModelingError as error:
            if bundle is None and not (_edit_dependencies(transaction[0]) & rejected):
                raise
            for edit in transaction:
                rejected.add(edit.edit_id)
                receipts.append(EditReceipt(edit.edit_id, type(edit.operation).__name__, "rejected", (), str(error)))
            continue
        drafts = candidate
        for edit, (receipt, output) in zip(transaction, results, strict=True):
            receipts.append(receipt)
            handles.append(EditHandle(edit.edit_id, output))
            if isinstance(edit.operation, QuantizeContract) and receipt.affected_ops:
                quantized.append(edit.operation)

    final_logical = tuple((draft.replica, draft.logical_nodes(edited=bool(plan.edits))) for draft in drafts)
    if logical_graph is not None and plan.edits:
        # Exercise ``replace_subgraph`` to validate full LogicalModelGraph boundary metadata.
        updated_graph = logical_graph
        orig_by_rank = dict(logical_graph.nodes_by_rank)
        for _draft, (replica, final_nodes) in zip(drafts, final_logical, strict=True):
            orig_rank_nodes = orig_by_rank.get(replica) or ()
            if orig_rank_nodes and orig_rank_nodes != final_nodes:
                final_ids = {n.op_id for n in final_nodes}
                orig_ids = {n.op_id for n in orig_rank_nodes}
                if final_ids == orig_ids:
                    updated_graph = replace_subgraph(
                        updated_graph, orig_rank_nodes, final_nodes,
                        {NodeId(n.op_id): NodeId(n.op_id) for n in final_nodes},
                        rank=replica, preserve_shape=False, preserve_dtype=False,
                    )
        final_logical = updated_graph.nodes_by_rank

    if project_executable:
        final_work = {(draft.replica, oid): w for draft in drafts for oid, w in draft.work.items()}
        final_orig = {(draft.replica, oid): op for draft in drafts for oid, op in draft.originals.items()}
        executable = logical_ranks_to_rank_ops(
            final_logical,
            default_phase=_step_phase_default(final_logical),
            work_by_site=final_work,
            orig_by_site=final_orig,
        )
    else:
        executable = ()

    def collect(read: Callable[[_RankDraft], Iterable[_Collected]]) -> tuple[_Collected, ...]:
        seen_vals: list[_Collected] = []
        for draft in drafts:
            seen_vals.extend(v for v in read(draft) if v not in seen_vals)
        return tuple(seen_vals)

    hoisted_sites = tuple(_unique_keys((draft.replica, oid) for draft in drafts for oid in draft.hoisted))
    elided_sites = tuple(_unique_keys((draft.replica, oid) for draft in drafts for oid in draft.elided))
    return AppliedPlan(
        plan, plan_sha256(plan), scenario.scenario_sha256, executable,
        tuple(draft.stream for draft in drafts if draft.stream is not None),
        tuple(handles), tuple(receipts),
        tuple(_unique_keys(AbsorbedRegion(region, atoms) for draft in drafts for region, atoms in draft.absorbed.items())),
        collect(lambda draft: draft.leases), collect(lambda draft: draft.templates),
        collect(lambda draft: draft.tiles), collect(lambda draft: draft.hoisted),
        collect(lambda draft: draft.elided), tuple(quantized), collect(lambda draft: draft.collectives),
        tuple(_unique_keys(RegionTier(region, tier) for draft in drafts for region, tier in draft.tiers.items())),
        hoisted_load_time_sites=hoisted_sites,
        elided_d2h_sites=elided_sites,
        logical_nodes=final_logical,
    )


@memoized_operation
def apply_plan(plan: RewritePlan, scenario: ResolvedScenario) -> AppliedPlan:
    """# TEMP_B2_TO_B4_BRIDGE: apply dependency-ordered edits via single SSA ``apply_plan_logical``."""
    ranks, work_by_site, orig_by_site = _extract_logical_ranks(
        scenario.logical_nodes, scenario.atomic_ops,
    )
    return apply_plan_logical(
        plan, scenario, logical_ranks=ranks, work_by_site=work_by_site, orig_by_site=orig_by_site,
    )


apply = apply_plan

__all__ = (
    "ResolvedScenario", "EditReceipt", "PrefetchLease", "TemplateBinding", "TileBinding",
    "CollectiveRewriteRecord", "EditHandle", "AbsorbedRegion", "RegionTier", "InPlaceAlias",
    "AppliedPlan", "resolve_scenario", "apply_plan_logical", "apply_plan", "apply",
    "has_illegal_cross_precision_merge_logical", "replay_nodes_logical",
)
