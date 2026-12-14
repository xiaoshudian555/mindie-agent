# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Mechanical verification of rewrite plans and replay evidence over SSA LogicalOpNodes.

[Role] Report structural legality, capacity, overlap, conservation and bounds over
  one pure SSA ``LogicalOpNode`` core backed by ``ir/graph_rewriter.py``.
[Invariants] Virtual intervals and memory peaks are measured per placement.
  A certified lower bound above replay wall time is a soundness failure.
[Timeouts & Locks] Bounded by the graph and supplied evidence, with no locks.
[Side-Effect Policy] Checks only. No input, device or runtime state is mutated.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from itertools import combinations, pairwise
from math import fsum, isclose, isfinite, ulp
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    NotRequired,
    ParamSpec,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    overload,
    runtime_checkable,
)

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import domain_id_text
from mindie_agent.sim.ir.ceiling_ir import DualBoundCertificate, EventDagSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_extended_contracts import RewriteExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import (
    AttentionSemantics,
    CollectiveSemantics,
    LinearSemantics,
    NormPointwiseSemantics,
    RecurrentSemantics,
    RotaryPositionalSemantics,
    SparseIndexerSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonNull,
    JsonObject,
    JsonValue,
    Metric,
    Slot,
)
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import MatrixEpilogue
from mindie_agent.sim.prediction.runtime.accel_tables import (
    MAX_L as ACCEL_MAX_L,
)
from mindie_agent.sim.prediction.runtime.accel_tables import (
    MAX_R as ACCEL_MAX_R,
)
from mindie_agent.sim.prediction.runtime.accel_tables import (
    MAX_T as ACCEL_MAX_T,
)
from mindie_agent.sim.prediction.runtime.accel_tables import (
    MAX_U as ACCEL_MAX_U,
)
from mindie_agent.sim.prediction.runtime.engine import ACTIVE_DEADLINE_MONO
from mindie_agent.sim.prediction.runtime.tile_solver import TilePipelineSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.json_codec import FrozenJsonValue
from mindie_agent.sim.schema.json_wire import WireEncoder, project_json
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.physical_mechanisms import MAIN_STREAM, StreamPlan
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary
from mindie_agent.sim.schema.step import (
    C11_ULP_GUARD_FACTOR,
    FrozenJsonMapping,
    FusedPipelineDescriptor,
    OperatorSequenceRow,
    OpOccurrence,
    RankOps,
    StepEvaluation,
    Tier,
    freeze_json,
    resolve_arch_family_tag,
    validate_dual_track_bound_chains,
)

from .apply import (
    AppliedPlan,
    PrefetchLease,
    ResolvedScenario,
    TemplateBinding,
    _check_stream_logical,
    _die,
    _lane_pool_unit_ids,
    _node_dependencies,
    _node_successors,
    _nodes_convex,
    _path,
    _solve_tiles_logical,
    _topological_nodes,
    replay_nodes_logical,
)
from .catalog_replay import (
    _CatalogMemo as CatalogReplayMemo,
)
from .catalog_replay import (
    _memoized_catalog_lowering_logical,
    bind_memoized_catalog_recipe,
    bind_memoized_catalog_recipe_logical,
)
from .dual_cert import (
    ResourceChoiceProgram,
    build_dual_inputs_logical,
    check_optimality_certificate,
    summary_matches_canonical,
)
from .reload_bounds import compute_compulsory_hbm_cut, measure_logical_bytes
from .schema import FuseRegion, HoistOrDeduplicate, QuantizeContract, SelectTemplate
from .step_compiler import (
    LogicalRankNodes,
    PreparedStep,
    _BridgeWork,
    _extract_logical_ranks,
    _node_family_label,
    _PrimitiveTrainingStore,
    ensure_logical_node,
    logical_node_to_opspec,
    node_deps,
    node_dtype,
    node_flops,
    node_hbm_bytes,
    node_implementation_id,
    node_link_bytes,
    node_link_scope,
    node_matrix_flops,
    node_mte2_bytes,
    node_mte3_bytes,
    node_precision_abi,
    node_shape,
    node_vector_ops,
    opspecs_to_logical_nodes,
)

if TYPE_CHECKING:
    from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
    from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
    from mindie_agent.sim.prediction.runtime.state import _TaskTraceRecord
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.templates.contracts import FusedRegionSummary

occurrence_transport_bound_ms = CanonicalOriginSpine.occurrence_transport_bound_ms
step_transport_bound_ms = CanonicalOriginSpine.step_transport_bound_ms
residency_peak = CanonicalOriginSpine.residency_peak
resolve_operator_kernel_binding = CanonicalOriginSpine.resolve_operator_kernel_binding
_wave_breakdown_from_report = CanonicalOriginSpine.wave_breakdown_from_report
_work_items = CanonicalOriginSpine.operator_work_items
pack_step_transport_obligations = CanonicalOriginSpine.pack_step_transport_obligations
resolve_step_transport_obligations = CanonicalOriginSpine.resolve_step_transport_obligations
bind_stream_owners = CanonicalOriginSpine.bind_stream_owners
proportional_coupled_placement = CanonicalOriginSpine.proportional_coupled_placement
_ReplayContext: TypeAlias = CanonicalOriginSpine.ReplayContext

_EMPTY_REWRITE = RewriteExecutionDeclaration()

FAKE_OVERLAP_THRESHOLD_PCT = 5.0
SHIPPING_REGRESSION_TOLERANCE_NS = 1000
NS_PER_MS = 1_000_000
SERVICE_CONSERVATION_REL_TOL = 1e-12
SERVICE_CONSERVATION_ABS_TOL = 1e-6
_CAPACITY_POOLS = frozenset({"ub", "l1", "l0a", "l0b", "l0c", "l2", "hbm"})
_NON_MATRIX_IMPLEMENTATIONS = frozenset({
    "TiledPointwise", "RingCollective", "PairwiseCollective", "OneShotCollective",
})
_MATRIX_SERVICE_PREFIXES = ("matrix@", "cube@", "simt@")
_TRANSFER_SERVICE = MappingProxyType({"mte2": ("mte2@", "mte2_aic@", "mte2_aiv@"), "hbm": ("memory@",)})
_TEMPLATE_SERVICE = MappingProxyType({
    **_TRANSFER_SERVICE, "cube": _MATRIX_SERVICE_PREFIXES,
    "vector": ("vector@",), "mte3": ("mte3@",), "link": ("link:", "port:"),
})
_COHORT_PREFIX = "rewrite_cohort"


_Site = tuple[int, str]
_Interval = tuple[float, float]
_WorkTotals = dict[tuple[str, str], float]
_Service = dict[str, float]
_StagePhysicalKey = tuple[int, tuple[Hashable, ...]]
_IsolatedRecipeKey = tuple[int, str, str, str]
_ResourceMetrics = tuple[dict[str, float], dict[str, float]]


class _ReplayTopology(Protocol):
    @property
    def links(self) -> Collection[str]: ...

    def ranks(self, replica: int, stage: int, /) -> Sequence[int]: ...

    def groups(
        self, axis: str, replica: int, stage: int, /, *, sharding: OpShardingContract,
    ) -> Iterable[tuple[int, ...]]: ...

    def route(self, src: int, dst: int, /) -> Sequence[tuple[str, int, int]]: ...


class _ReplayPricing(Protocol):
    @property
    def primitives(self) -> _PrimitiveTrainingStore | None: ...


class _ReplayStageProfile(Protocol):
    @property
    def replica(self) -> int: ...

    @property
    def stage(self) -> int: ...

    @property
    def names(self) -> Mapping[str, str]: ...

    @property
    def rates(self) -> Mapping[str, tuple[float, str]]: ...

    @property
    def datapath(self) -> DatapathCapabilitySpec | None: ...


_SiteServicePricer: TypeAlias = Callable[
    [Mapping[str, Mapping[int, Sequence[OpSpec]]], Sequence[StreamPlan] | None],
    dict[_Site, _Service],
]
_ServiceReplay = tuple[
    Mapping[int, Sequence[OpSpec]], _SiteServicePricer, _SiteServicePricer, _ReplayContext, float | None,
]
_Scope = Literal["archetype", "full"]
_EvaluationInput = TypeVar("_EvaluationInput")

_scenario_die: Callable[[ResolvedScenario, int, int], Device] = _die
_scenario_path: Callable[[ResolvedScenario, int, int], DatapathCapabilitySpec] = _path


def _scenario_ssa_ranks(
    scenario: ResolvedScenario,
) -> tuple[tuple[LogicalRankNodes, ...], dict[_Site, _BridgeWork], dict[_Site, OpSpec]]:
    return _extract_logical_ranks(scenario.logical_nodes, scenario.atomic_ops)


def _applied_ssa_ranks(
    applied: AppliedPlan,
) -> tuple[tuple[LogicalRankNodes, ...], dict[_Site, _BridgeWork], dict[_Site, OpSpec]]:
    return _extract_logical_ranks(applied.logical_nodes, applied.executable)


def resolve_catalog_recipe_logical(
    scenario: ResolvedScenario,
    replica: int,
    atomic_nodes: Sequence[LogicalOpNode],
    node: LogicalOpNode,
    template: TemplateBinding | None,
    applied: AppliedPlan,
    stream: StreamPlan | None,
    memo: CatalogReplayMemo,
    *,
    atomic_work_map: Mapping[str, _BridgeWork] = MappingProxyType({}),
    node_work: _BridgeWork | None = None,
) -> tuple[CanonicalOriginSpine.ReplayRecipe, FusedRegionSummary] | None:
    """Bind the SSA replay recipe and canonical region summary used by verification."""
    return bind_memoized_catalog_recipe_logical(
        scenario, replica, atomic_nodes, node, template, applied, stream, memo,
        atomic_work_map=atomic_work_map, node_work=node_work,
    )


def resolve_catalog_recipe(
    scenario: ResolvedScenario, atomic_entry: RankOps, op: OpSpec, template: TemplateBinding | None,
    applied: AppliedPlan, stream: StreamPlan | None, memo: CatalogReplayMemo,
) -> tuple[CanonicalOriginSpine.ReplayRecipe, FusedRegionSummary] | None:
    """# TEMP_B2_TO_B4_BRIDGE: bind replay recipe and summary via pure SSA catalog replay."""
    return bind_memoized_catalog_recipe(scenario, atomic_entry, op, template, applied, stream, memo)


def _verify_region_summary_bindings(
    scenario: ResolvedScenario,
    applied: AppliedPlan,
    summaries: tuple[FusedRegionSummary, ...],
    *,
    require_catalog: bool = False,
    catalog_memo: CatalogReplayMemo | None = None,
) -> None:
    """Verify region summaries against canonical K2/K3 lowerings with cross-layer/replica memo."""
    if not summaries:
        return
    fusions = {f"rewrite:{edit.edit_id}" for edit in applied.plan.edits if isinstance(edit.operation, FuseRegion)}
    members = {region: atoms for region, atoms in applied.absorbed_by_region().items() if region in fusions}
    members.update(
        (binding.target_op, (binding.target_op,))
        for binding in applied.template_bindings
        if binding.target_op not in members
    )
    applied_ranks, applied_work, _ = _applied_ssa_ranks(applied)
    atomic_ranks, atomic_work, _ = _scenario_ssa_ranks(scenario)
    bound: dict[tuple[str, tuple[str, ...]], set[tuple[int, int, int]]] = defaultdict(set)
    for replica, nodes in applied_ranks:
        for node in nodes:
            if node.op_id in members and (node.op_id not in fusions or node.semantic_kind == "rewrite_fused"):
                die = _scenario_die(scenario, replica, node.stage).rank
                bound[node.op_id, members[node.op_id]].add((replica, node.stage, die))
    memo = {} if catalog_memo is None else catalog_memo
    templates = {(binding.replica, binding.target_op): binding for binding in applied.template_bindings}
    atomic_by_rank = dict(atomic_ranks)
    streams = {stream.rank: stream for stream in applied.streams}
    needed_ids = {s.region_id for s in summaries}
    canonical: dict[tuple[int, int, str], FusedRegionSummary] = {}
    for replica, nodes in applied_ranks:
        rank_atomic = atomic_by_rank.get(replica)
        if rank_atomic is None:
            continue
        stream = streams.get(replica)
        rank_atomic_work = {oid: w for (rep, oid), w in atomic_work.items() if rep == replica}
        for node in nodes:
            if node.op_id not in needed_ids:
                continue
            resolved = _memoized_catalog_lowering_logical(
                scenario, replica, rank_atomic, node, templates.get((replica, node.op_id)),
                applied, stream, memo, need_program=False,
                atomic_work_map=rank_atomic_work, node_work=applied_work.get((replica, node.op_id)),
            )
            if resolved is not None:
                canonical[replica, node.stage, node.op_id] = resolved[2]
    for summary in summaries:
        work_sites = {(item.replica, item.pp_stage, item.die) for item in summary.semantic_work}
        dies = {item.die for group in (summary.read_obligations, summary.write_obligations) for item in group}
        key = summary.region_id, tuple(summary.op_ids)
        matches = sorted(
            site for site in bound.get(key, ())
            if (not work_sites or work_sites == {site}) and (not dies or dies == {site[-1]})
        )
        chosen = next((
            site for site in matches
            if (
                (expected := canonical.get((site[0], site[1], summary.region_id))) is not None
                and summary_matches_canonical(summary, expected)
            )
            or (expected is None and not require_catalog)
        ), None)
        if chosen is None:
            raise ModelingError(f"LEDGER_RECONCILIATION_ERROR:unbound_region_summary:{summary.region_id}")
        bound[key].remove(chosen)


class SoundnessInversionError(ModelingError):
    """A verified physical lower bound exceeds observed candidate wall time."""


@dataclass(frozen=True, slots=True)
class GateReceipt:
    name: str
    passed: bool
    reason: str = ""
    detail: str = ""

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "name": encode(self.name),
            "passed": encode(self.passed),
            "reason": encode(self.reason),
            "detail": encode(self.detail),
        }


@dataclass(frozen=True, slots=True)
class RegressionCulprit:
    edit_id: str
    impact_ns: int


@dataclass(frozen=True, slots=True)
class _ShippingRegressionFields:
    delta_ns: int
    loo_culprits: tuple[RegressionCulprit, ...] = ()
    baseline_u_ns: int | None = None
    baseline_m_ns: int | None = None


class ShippingRegression(_ShippingRegressionFields):
    """Record a shipping regression and its leave-one-out evidence."""

    __slots__ = ()

    def __init__(
        self,
        delta_ns: int,
        loo_culprits: tuple[RegressionCulprit | tuple[str, int], ...] = (),
        baseline_u_ns: int | None = None,
        baseline_m_ns: int | None = None,
    ) -> None:
        culprits = tuple(
            RegressionCulprit(*entry) if isinstance(entry, tuple) else entry for entry in loo_culprits
        )
        super().__init__(delta_ns, culprits, baseline_u_ns, baseline_m_ns)

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "delta_ns": encode(self.delta_ns),
            "loo_culprits": encode(tuple((entry.edit_id, entry.impact_ns) for entry in self.loo_culprits)),
            "baseline_u_ns": encode(self.baseline_u_ns),
            "baseline_m_ns": encode(self.baseline_m_ns),
        }


@dataclass(frozen=True, slots=True)
class VerificationReceipt:
    plan_sha256: str
    scenario_sha256: str
    scope: Literal["archetype", "full"]
    gates: tuple[GateReceipt, ...]
    wall_ns: int | None = None
    l_star_ns: int | None = None
    overlap_pct: float | None = None
    native_coverage_pct: float = 0.0
    native_fallback_reasons: tuple[str, ...] = ()
    shipping_regression: ShippingRegression | None = None

    @property
    def passed(self) -> bool:
        return all(gate.passed for gate in self.gates)

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "plan_sha256": encode(self.plan_sha256),
            "scenario_sha256": encode(self.scenario_sha256),
            "scope": encode(self.scope),
            "gates": encode(self.gates),
            "wall_ns": encode(self.wall_ns),
            "l_star_ns": encode(self.l_star_ns),
            "overlap_pct": encode(self.overlap_pct),
            "native_coverage_pct": encode(self.native_coverage_pct),
            "native_fallback_reasons": encode(self.native_fallback_reasons),
            "shipping_regression": encode(self.shipping_regression),
        }


def _interval_union(intervals: Iterable[_Interval]) -> list[_Interval]:
    spans = []
    for start, end in intervals:
        if not isfinite(start) or not isfinite(end) or end < start:
            raise ModelingError("rewrite_overlap_interval_invalid")
        if end > start:
            spans.append((start, end))
    merged: list[_Interval] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def compute_overlap_pct(intervals_x: Iterable[_Interval], intervals_y: Iterable[_Interval]) -> float | None:
    """Compute intersection length divided by the smaller busy-union length."""
    x, y = _interval_union(intervals_x), _interval_union(intervals_y)
    denominator = min(fsum(end - start for start, end in x), fsum(end - start for start, end in y))
    if not denominator:
        return None
    i = j = 0
    intersections = []
    while i < len(x) and j < len(y):
        start_x, end_x = x[i]
        start_y, end_y = y[j]
        intersections.append(max(0, min(end_x, end_y) - max(start_x, start_y)))
        if end_x <= end_y:
            i += 1
        if end_y <= end_x:
            j += 1
    return 100 * fsum(intersections) / denominator


def _ancestor_graph_logical(
    nodes: Sequence[LogicalOpNode], stream: StreamPlan | None = None,
) -> tuple[tuple[LogicalOpNode, ...], dict[str, set[str]], dict[str, int], dict[str, int]]:
    """Compute topological order, deps, and transitive ancestor bitmasks over SSA nodes."""
    by_id = {node.op_id: node for node in nodes}
    ordered = _topological_nodes(by_id)
    dependencies = _node_dependencies(ordered, stream)
    bit = {node.op_id: 1 << idx for idx, node in enumerate(ordered)}
    anc: defaultdict[str, int] = defaultdict(int)
    for node in ordered:
        mask = 0
        for dep in dependencies.get(node.op_id, ()):
            if dep in bit:
                mask |= bit[dep] | anc[dep]
        anc[node.op_id] = mask
    return ordered, dependencies, bit, dict(anc)


def _boundary_order_by_region(applied: AppliedPlan) -> dict[str, dict[str, int]]:
    """Map each ``FuseRegion`` id to atom -> kernel_boundary index."""
    handles = {entry.edit_id: entry.op_ids for entry in applied.handles}
    absorbed = applied.absorbed_by_region()
    order: dict[str, dict[str, int]] = {}
    for edit in applied.plan.edits:
        op = edit.operation
        if not isinstance(op, FuseRegion):
            continue
        rid = f"rewrite:{edit.edit_id}"
        pos: dict[str, int] = {}
        for b_idx, boundary in enumerate(op.kernel_boundaries):
            for ref in boundary.members:
                if ref.kind == "atom":
                    pos.setdefault(ref.id, b_idx)
                    continue
                for resolved_id in handles.get(ref.id, ()):
                    for atom_id in absorbed.get(resolved_id, (resolved_id,)):
                        pos.setdefault(atom_id, b_idx)
        if pos:
            order[rid] = pos
    return order


class AlgebraicTrait(StrEnum):
    """Typed structural operator classification for commutativity verification."""

    POINTWISE = "POINTWISE"
    ROW_REDUCTION = "ROW_REDUCTION"
    BILINEAR_MATMUL = "BILINEAR_MATMUL"
    ASSOCIATIVE_COLLECTIVE = "ASSOCIATIVE_COLLECTIVE"
    VIEW_METADATA = "VIEW_METADATA"
    STATEFUL_RECURRENT = "STATEFUL_RECURRENT"
    ATTENTION_CORE = "ATTENTION_CORE"
    CONTROL_BARRIER = "CONTROL_BARRIER"


@dataclass(frozen=True, slots=True)
class OpTraitInfo:
    """Minimal structural commutativity traits derived purely from typed SSA fields."""

    trait: AlgebraicTrait
    collective_op: Literal["", "SUM", "CONCAT", "PERMUTE"] = ""
    is_nonlinear: bool = False
    is_precision_sensitive: bool = False


_COLLECTIVE_ALGEBRA: Mapping[str, Literal["SUM", "CONCAT", "PERMUTE"]] = MappingProxyType({
    "allreduce": "SUM", "reduce_scatter": "SUM", "allgather": "CONCAT",
    "alltoall": "PERMUTE", "alltoallv": "PERMUTE", "broadcast": "PERMUTE",
    "send": "PERMUTE", "recv": "PERMUTE", "direct_peer": "PERMUTE",
})


def classify_node_traits_logical(
    node: LogicalOpNode, *, work: _BridgeWork | None = None,
) -> OpTraitInfo:
    """Classify declared algebra of one SSA ``LogicalOpNode``; keep opaque nodes behind a barrier."""
    declaration = node.execution.rewrite.value_or(_EMPTY_REWRITE)
    precision = node_precision_abi(node, work)
    is_prec_sens = precision.present and bool(
        precision.value.explicit_cast_on_entry or precision.value.explicit_cast_on_exit
    )
    semantics = node.semantics.value if node.semantics.present else None
    if declaration.state_effect.value_or(False) or node.execution.attention.cache_visible.value_or(False):
        return OpTraitInfo(AlgebraicTrait.STATEFUL_RECURRENT, is_precision_sensitive=is_prec_sens)
    match semantics:
        case RecurrentSemantics():
            return OpTraitInfo(AlgebraicTrait.STATEFUL_RECURRENT, is_precision_sensitive=is_prec_sens)
        case CollectiveSemantics():
            return OpTraitInfo(
                AlgebraicTrait.ASSOCIATIVE_COLLECTIVE,
                collective_op=_COLLECTIVE_ALGEBRA[semantics.collective_kind],
                is_precision_sensitive=is_prec_sens or semantics.reduction.present,
            )
        case AttentionSemantics() | SparseIndexerSemantics():
            return OpTraitInfo(AlgebraicTrait.ATTENTION_CORE, is_nonlinear=True, is_precision_sensitive=is_prec_sens)
        case LinearSemantics():
            return OpTraitInfo(AlgebraicTrait.BILINEAR_MATMUL, is_precision_sensitive=is_prec_sens)
        case VectorSemantics():
            if any(term.kind == "indexed_move" for term in semantics.terms):
                return OpTraitInfo(AlgebraicTrait.CONTROL_BARRIER, is_precision_sensitive=True)
            if any(term.reduction.present for term in semantics.terms):
                return OpTraitInfo(AlgebraicTrait.ROW_REDUCTION, is_nonlinear=True, is_precision_sensitive=True)
            nonlinear = any(
                term.kind in {"compare", "select"} or term.operation not in {"add", "sub", "neg", "expand", "constant"}
                for term in semantics.terms
            )
            return OpTraitInfo(
                AlgebraicTrait.POINTWISE,
                is_nonlinear=nonlinear,
                is_precision_sensitive=is_prec_sens or any(term.conversion.present for term in semantics.terms),
            )
        case NormPointwiseSemantics():
            trait = AlgebraicTrait.ROW_REDUCTION if semantics.variance_reduction.present else AlgebraicTrait.POINTWISE
            return OpTraitInfo(trait, is_nonlinear=True, is_precision_sensitive=is_prec_sens or semantics.cast_spec.present)
        case RotaryPositionalSemantics():
            return OpTraitInfo(AlgebraicTrait.POINTWISE, is_precision_sensitive=True)
        case _:
            return OpTraitInfo(AlgebraicTrait.CONTROL_BARRIER, is_precision_sensitive=is_prec_sens)


def classify_op_traits(op: LogicalOpNode | OpSpec) -> OpTraitInfo:
    """# TEMP_B2_TO_B4_BRIDGE: delegate trait classification to ``classify_node_traits_logical``."""
    node, work = ensure_logical_node(op)
    return classify_node_traits_logical(node, work=work)


def _is_non_commuting_pair(tr_a: OpTraitInfo, tr_b: OpTraitInfo) -> bool:
    red_or_nl_a = tr_a.trait in {AlgebraicTrait.ROW_REDUCTION, AlgebraicTrait.ATTENTION_CORE} or tr_a.is_nonlinear
    red_or_nl_b = tr_b.trait in {AlgebraicTrait.ROW_REDUCTION, AlgebraicTrait.ATTENTION_CORE} or tr_b.is_nonlinear
    if red_or_nl_a and red_or_nl_b:
        return True
    strict_red_a = tr_a.trait in {AlgebraicTrait.ROW_REDUCTION, AlgebraicTrait.ATTENTION_CORE} or tr_a.is_precision_sensitive
    strict_red_b = tr_b.trait in {AlgebraicTrait.ROW_REDUCTION, AlgebraicTrait.ATTENTION_CORE} or tr_b.is_precision_sensitive
    cube_a = tr_a.trait == AlgebraicTrait.BILINEAR_MATMUL
    cube_b = tr_b.trait == AlgebraicTrait.BILINEAR_MATMUL
    return (strict_red_a and cube_b) or (cube_a and strict_red_b) or (cube_a and cube_b)


def _propagate_curr_trait_masks_logical(
    orig_ordered: Sequence[LogicalOpNode], dependencies: Mapping[str, set[str]],
    traits: Mapping[str, OpTraitInfo], replacements: Mapping[str, str],
    curr_bit: Mapping[str, int],
) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    """Propagate surviving current-graph trait masks along original SSA DAG edges in O(V + E)."""
    own_r: dict[str, int] = {}
    own_s: dict[str, int] = {}
    own_c: dict[str, int] = {}
    own_sum: dict[str, int] = {}
    for node in orig_ordered:
        oid = node.op_id
        tr = traits[oid]
        r_oid = replacements.get(oid) or oid
        c_bit = curr_bit.get(r_oid) or 0
        own_r[oid] = c_bit if (
            tr.trait in {AlgebraicTrait.ROW_REDUCTION, AlgebraicTrait.ATTENTION_CORE} or tr.is_nonlinear
        ) else 0
        own_s[oid] = c_bit if (
            tr.trait in {AlgebraicTrait.ROW_REDUCTION, AlgebraicTrait.ATTENTION_CORE} or tr.is_precision_sensitive
        ) else 0
        own_c[oid] = c_bit if tr.trait == AlgebraicTrait.BILINEAR_MATMUL else 0
        own_sum[oid] = c_bit if (
            tr.trait == AlgebraicTrait.ASSOCIATIVE_COLLECTIVE and tr.collective_op == "SUM"
        ) else 0

    anc_r: defaultdict[str, int] = defaultdict(int)
    anc_s: defaultdict[str, int] = defaultdict(int)
    anc_c: defaultdict[str, int] = defaultdict(int)
    anc_sum: defaultdict[str, int] = defaultdict(int)
    for node in orig_ordered:
        oid = node.op_id
        mr = ms = mc = msum = 0
        for dep in dependencies.get(oid, ()):
            if dep in own_r:
                mr |= own_r[dep] | anc_r[dep]
                ms |= own_s[dep] | anc_s[dep]
                mc |= own_c[dep] | anc_c[dep]
                msum |= own_sum[dep] | anc_sum[dep]
        anc_r[oid] = mr
        anc_s[oid] = ms
        anc_c[oid] = mc
        anc_sum[oid] = msum
    return dict(anc_r), dict(anc_s), dict(anc_c), dict(anc_sum)


def _check_algebraic_commutativity_logical(
    originals: Sequence[LogicalOpNode],
    current_nodes: Sequence[LogicalOpNode],
    regions: Mapping[str, tuple[str, ...]],
    applied: AppliedPlan,
    *,
    orig_stream: StreamPlan | None = None,
    curr_stream: StreamPlan | None = None,
    orig_work: Mapping[str, _BridgeWork] = MappingProxyType({}),
    curr_work: Mapping[str, _BridgeWork] = MappingProxyType({}),
) -> None:
    """[Cohesive-Pipeline] Preserve typed SSA operand and ordering contracts through rewrite."""
    if not originals:
        return
    if not regions and orig_stream == curr_stream and len(originals) == len(current_nodes) and all(
        a.op_id == b.op_id and node_deps(a) == node_deps(b)
        and _node_family_label(a, orig_work.get(a.op_id)) == _node_family_label(b, curr_work.get(b.op_id))
        and a.ports == b.ports and a.execution.operands == b.execution.operands
        and a.execution.matrix == b.execution.matrix and a.semantics == b.semantics
        and node_precision_abi(a, orig_work.get(a.op_id)) == node_precision_abi(b, curr_work.get(b.op_id))
        for a, b in zip(originals, current_nodes, strict=True)
    ):
        return
    by_id = {node.op_id: node for node in current_nodes}
    replacements = {
        atom: region for region, atoms in regions.items()
        if region in by_id for atom in atoms
    }
    traits = {node.op_id: classify_node_traits_logical(node, work=orig_work.get(node.op_id)) for node in originals}
    orig_ordered, orig_deps, orig_bit, orig_anc = _ancestor_graph_logical(originals, orig_stream)
    _, _, curr_bit, curr_anc = _ancestor_graph_logical(current_nodes, curr_stream)
    for original in originals:
        surviving = by_id.get(original.op_id)
        if surviving is not None and original.op_id not in regions:
            if (
                original.semantics != surviving.semantics
                or node_precision_abi(original, orig_work.get(original.op_id))
                != node_precision_abi(surviving, curr_work.get(surviving.op_id))
            ):
                raise ModelingError(f"NON_COMMUTATIVE_REWRITE:semantic_contract_changed:{original.op_id}")
            if (
                original.ports.input_port_versions != surviving.ports.input_port_versions
                or original.ports.output_port_aliases != surviving.ports.output_port_aliases
            ):
                raise ModelingError(f"NON_COMMUTATIVE_REWRITE:port_version_changed:{original.op_id}")
        if (
            original.op_id not in replacements
            or traits[original.op_id].trait not in {AlgebraicTrait.CONTROL_BARRIER, AlgebraicTrait.STATEFUL_RECURRENT}
        ):
            continue
        if not original.semantics.present:
            raise ModelingError(f"NON_COMMUTATIVE_REWRITE:opaque_region_member:{original.op_id}")
    ordered_sites = {AlgebraicTrait.CONTROL_BARRIER, AlgebraicTrait.STATEFUL_RECURRENT}
    realized_ids = {node.op_id: node.op_id for node in originals} | replacements
    for original in originals:
        destination = realized_ids[original.op_id]
        if destination not in curr_anc:
            continue
        for dep in node_deps(original):
            if dep not in realized_ids:
                continue
            source = realized_ids[dep]
            if (
                source in curr_bit and source != destination
                and (traits[dep].trait in ordered_sites or traits[original.op_id].trait in ordered_sites)
                and not (curr_anc[destination] & curr_bit[source])
            ):
                raise ModelingError(f"NON_COMMUTATIVE_REWRITE:opaque_or_stateful_dependency:{dep}:{original.op_id}")
    boundary_pos = _boundary_order_by_region(applied)
    anc_r, anc_s, anc_c, anc_sum = _propagate_curr_trait_masks_logical(
        orig_ordered, orig_deps, traits, replacements, curr_bit,
    )

    sum_collectives = [
        node.op_id for node in originals
        if traits[node.op_id].trait == AlgebraicTrait.ASSOCIATIVE_COLLECTIVE
        and traits[node.op_id].collective_op == "SUM"
    ]
    nonlinear_or_red = [
        node.op_id for node in originals
        if traits[node.op_id].trait in {AlgebraicTrait.ROW_REDUCTION, AlgebraicTrait.ATTENTION_CORE}
        or traits[node.op_id].is_nonlinear
    ]
    nonlinear_or_red_set = set(nonlinear_or_red)

    for n_id in nonlinear_or_red:
        rn = replacements.get(n_id) or n_id
        if rn not in curr_bit:
            continue
        rn_bit = curr_bit[rn]
        if anc_sum[n_id] & rn_bit:
            for c_id in sum_collectives:
                rc_same = replacements.get(c_id) or c_id
                if c_id != n_id and rc_same == rn and (orig_anc[n_id] & orig_bit[c_id]):
                    raise ModelingError(f"NON_COMMUTATIVE_REWRITE:collective_sum_fusion:{c_id}:{n_id}")
        if (anc_sum[n_id] & ~rn_bit) & ~curr_anc[rn]:
            for c_id in sum_collectives:
                rc = replacements.get(c_id) or c_id
                rn_anc = curr_anc.get(rn) or 0
                if (
                    c_id != n_id and rc != rn and rc in curr_bit
                    and (orig_anc[n_id] & orig_bit[c_id])
                    and not (rn_anc & curr_bit[rc])
                ):
                    raise ModelingError(f"NON_COMMUTATIVE_REWRITE:collective_sum_reorder:{n_id}_before_{c_id}")

    for c_id in sum_collectives:
        rc = replacements.get(c_id) or c_id
        if rc not in curr_bit:
            continue
        rc_bit = curr_bit[rc]
        if rc in boundary_pos and (anc_r[c_id] & rc_bit):
            pos = boundary_pos[rc]
            rc_members = regions.get(rc) or ()
            for n_id in rc_members:
                if (
                    n_id != c_id and n_id in nonlinear_or_red_set
                    and (orig_anc[c_id] & orig_bit[n_id])
                    and c_id in pos and n_id in pos and pos[c_id] < pos[n_id]
                ):
                    raise ModelingError(f"NON_COMMUTATIVE_REWRITE:collective_sum_reorder:{c_id}_before_{n_id}")
        if (anc_r[c_id] & ~rc_bit) & ~curr_anc[rc]:
            for n_id in nonlinear_or_red:
                rn = replacements.get(n_id) or n_id
                rc_anc = curr_anc.get(rc) or 0
                if (
                    c_id != n_id and rc != rn and rn in curr_bit
                    and (orig_anc[c_id] & orig_bit[n_id])
                    and not (rc_anc & curr_bit[rn])
                ):
                    raise ModelingError(f"NON_COMMUTATIVE_REWRITE:collective_sum_reorder:{c_id}_before_{n_id}")

    guarded = [
        node.op_id for node in originals
        if traits[node.op_id].trait in {
            AlgebraicTrait.ROW_REDUCTION,
            AlgebraicTrait.ATTENTION_CORE,
            AlgebraicTrait.BILINEAR_MATMUL,
        }
        or traits[node.op_id].is_nonlinear
        or traits[node.op_id].is_precision_sensitive
    ]
    guarded_set = set(guarded)
    for b_id in guarded:
        rb = replacements.get(b_id) or b_id
        if rb not in curr_bit:
            continue
        tr_b = traits[b_id]
        req = 0
        if tr_b.trait in {AlgebraicTrait.ROW_REDUCTION, AlgebraicTrait.ATTENTION_CORE} or tr_b.is_nonlinear:
            req |= anc_r[b_id]
        if tr_b.trait in {AlgebraicTrait.ROW_REDUCTION, AlgebraicTrait.ATTENTION_CORE} or tr_b.is_precision_sensitive:
            req |= anc_c[b_id]
        if tr_b.trait == AlgebraicTrait.BILINEAR_MATMUL:
            req |= anc_s[b_id] | anc_c[b_id]
        if (req & ~curr_bit[rb]) & ~curr_anc[rb]:
            for a_id in guarded:
                ra = replacements.get(a_id) or a_id
                rb_anc = curr_anc.get(rb) or 0
                if (
                    a_id != b_id and ra != rb and ra in curr_bit
                    and (orig_anc[b_id] & orig_bit[a_id])
                    and _is_non_commuting_pair(traits[a_id], tr_b)
                    and not (rb_anc & curr_bit[ra])
                ):
                    raise ModelingError(f"NON_COMMUTATIVE_REWRITE:non_commuting_reorder:{b_id}_before_{a_id}")

    for rid, pos in boundary_pos.items():
        if rid not in by_id:
            continue
        r_atoms = [aid for aid in (regions.get(rid) or ()) if aid in guarded_set and aid in pos]
        for a_id in r_atoms:
            tr_a = traits[a_id]
            for b_id in r_atoms:
                if (
                    a_id != b_id and pos[b_id] < pos[a_id]
                    and (orig_anc[b_id] & orig_bit[a_id])
                    and _is_non_commuting_pair(tr_a, traits[b_id])
                ):
                    raise ModelingError(f"NON_COMMUTATIVE_REWRITE:non_commuting_boundary_swap:{b_id}_before_{a_id}")


def _structure(scenario: ResolvedScenario, applied: AppliedPlan) -> None:
    rejected = next((receipt for receipt in applied.edit_receipts if receipt.status == "rejected"), None)
    if rejected is not None:
        raise ModelingError(f"rewrite_bundle_rejected:{rejected.edit_id}:{rejected.detail}")
    sorter: TopologicalSorter[str] = TopologicalSorter()
    for source, target, credits in applied.credit_edges:
        if type(credits) is not int or credits < 0:
            raise ModelingError("CREDIT_CYCLE:invalid_credit_count")
        if credits == 0:
            sorter.add(target, source)
    try:
        tuple(sorter.static_order())
    except CycleError as error:
        raise ModelingError("CREDIT_CYCLE:zero_credit_wait") from error

    atomic_ranks, atomic_work, _ = _scenario_ssa_ranks(scenario)
    applied_ranks, applied_work, applied_orig = _applied_ssa_ranks(applied)
    original = dict(atomic_ranks)
    orig_streams = {stream.rank: stream for stream in scenario.stream_plans}
    streams = {stream.rank: stream for stream in applied.streams}
    regions = applied.absorbed_by_region()
    seen: set[str] = set()
    for replica, nodes in applied_ranks:
        by_id = {node.op_id: node for node in nodes}
        if len(by_id) != len(nodes):
            raise ModelingError("rewrite_duplicate_operator")
        _topological_nodes(by_id)
        originals = original.get(replica) or ()
        atom_ids = {node.op_id for node in originals}
        claimed: set[str] = set()
        for region in regions.keys() & by_id.keys():
            atoms = set(regions[region])
            if not atoms or atoms - atom_ids or claimed & atoms or not _nodes_convex(originals, atoms):
                raise ModelingError(f"NON_CONVEX_REGION:{region}")
            claimed.update(atoms)
            seen.add(region)
        rank_orig_work = {oid: w for (rep, oid), w in atomic_work.items() if rep == replica}
        rank_curr_work = {oid: w for (rep, oid), w in applied_work.items() if rep == replica}
        _check_algebraic_commutativity_logical(
            originals, nodes, regions, applied,
            orig_stream=orig_streams.get(replica),
            curr_stream=streams.get(replica),
            orig_work=rank_orig_work,
            curr_work=rank_curr_work,
        )
        original_users = _node_successors(originals) if applied.in_place_aliases else {}
        replacements = {
            atom: region for region, atoms in regions.items()
            if region in by_id for atom in atoms
        }
        for alias in applied.in_place_aliases:
            source, writer = alias.source_id, alias.writer_id
            if writer not in by_id:
                continue
            pending = list(node_deps(by_id[writer]))
            predecessors: set[str] = set()
            while pending:
                key = pending.pop()
                if key in by_id and key not in predecessors:
                    predecessors.add(key)
                    pending.extend(node_deps(by_id[key]))
            for reader in original_users.get(source, ()):
                surviving = replacements.get(reader, reader)
                if surviving in by_id and surviving != writer and surviving not in predecessors:
                    raise ModelingError(f"ALIAS_CONFLICT:{source}:{writer}:{reader}")
        if replica in streams:
            rank_orig_ops = {oid: op for (rep, oid), op in applied_orig.items() if rep == replica}
            _check_stream_logical(nodes, streams[replica], work_map=rank_curr_work, orig_map=rank_orig_ops)
    if seen != regions.keys():
        raise ModelingError("NON_CONVEX_REGION:missing_executable_region")
    if len(streams) != len(applied.streams) or streams.keys() - original.keys():
        raise ModelingError("STREAM_DAG_CYCLE:invalid_rank_stream_binding")


def _capacity(die: Device, pool: str, simt: bool, path: DatapathCapabilitySpec) -> int:
    if pool == "hbm":
        return die.memory_bytes
    buffers = dict(die.buffers)
    raw = buffers.get(pool, 0)
    if pool == "ub" and simt:
        return max(0, raw - int(path.simt_ub_carveout_bytes))
    return raw


class _ExecutionEvidence(TypedDict, total=False):
    serviced: _Service
    peak_allocated_per_unit: dict[str, float]
    resource_units: Sequence[int]
    peak_live_tasks: int
    fallback_reason: str | JsonNull | None
    advance_steps: int
    native_steps: int


class _TimelineRow(TypedDict):
    id: str
    replica: int
    op_id: str
    stage: int
    layer: int
    family: str
    stream: str
    recipe: str
    program: str
    predecessors: list[str]
    ready_ms: float
    complete_ms: float
    elapsed_ms: float
    rank: NotRequired[int | None]
    isolated_ms: NotRequired[float]


_ExecutionValue: TypeAlias = "JsonValue | None | Sequence[_ExecutionValue] | Mapping[str, _ExecutionValue]"
_ExecutionSummary = dict[str, _ExecutionValue]


class _ReplayReport(TypedDict, total=False):
    duration_ms: float
    complete_ms: float
    timeline: list[_TimelineRow]
    execution: _ExecutionSummary
    events: list[_TaskTraceRecord]
    evicted_service_spans: dict[str, Sequence[_Interval]]
    operator_occurrences: int
    prepared_ops: Mapping[_Site, OpSpec]
    engine_backend: str
    wave_breakdown: dict[str, float | int]


def _is_execution_evidence(value: _ExecutionSummary) -> TypeGuard[_ExecutionEvidence]:
    for key in ("serviced", "peak_allocated_per_unit"):
        if key in value:
            amounts = value[key]
            if not isinstance(amounts, dict) or not all(
                isinstance(amount, (int, float)) for amount in amounts.values()
            ):
                return False
    for key in ("peak_live_tasks", "advance_steps", "native_steps"):
        if key in value and not isinstance(value[key], int):
            return False
    if "resource_units" in value:
        units = value["resource_units"]
        if not isinstance(units, (list, tuple)) or not all(isinstance(unit, int) for unit in units):
            return False
    fallback = value.get("fallback_reason")
    return fallback is None or isinstance(fallback, (str, JsonNull))


_CohortSpans = dict[int, tuple[_Interval, ...]]


@runtime_checkable
class _ExecutionEvidenceSource(Protocol):
    @property
    def execution_evidence(self) -> _ExecutionEvidence: ...


@runtime_checkable
class _ServiceIntervalSource(Protocol):
    @property
    def service_intervals(self) -> Mapping[_Site, Sequence[_Interval]] | None: ...


@runtime_checkable
class _CohortIntervalSource(Protocol):
    @property
    def cohort_intervals(self) -> Mapping[str, _CohortSpans]: ...


@runtime_checkable
class _CohortReplicaSource(Protocol):
    @property
    def cohort_replicas(self) -> Mapping[_Site, _CohortSpans] | None: ...


@runtime_checkable
class _ScenarioDigestSource(Protocol):
    @property
    def scenario_sha256(self) -> str: ...


@runtime_checkable
class _PlanDigestSource(Protocol):
    @property
    def plan_sha256(self) -> str: ...


@dataclass(frozen=True, slots=True)
class _ReplayEvaluation(StepEvaluation):
    execution_evidence: _ExecutionEvidence = field(default_factory=_ExecutionEvidence, repr=False)
    service_intervals: dict[_Site, Sequence[_Interval]] = field(default_factory=dict, repr=False)
    cohort_intervals: dict[str, _CohortSpans] = field(default_factory=dict, repr=False)
    cohort_replicas: dict[_Site, _CohortSpans] = field(default_factory=dict, repr=False)
    scenario_sha256: str = field(default="", repr=False)
    plan_sha256: str = field(default="", repr=False)


def _representative_cohorts(cohorts: Mapping[_Site, _CohortSpans]) -> dict[str, _CohortSpans]:
    return {op_id: cohorts[replica, op_id] for replica, op_id in sorted(cohorts, reverse=True)}


def _replay_evaluation_logical(
    scenario: ResolvedScenario,
    graphs: Mapping[int, Sequence[LogicalOpNode]],
    report: _ReplayReport,
    graph_id: str,
    tier: Tier,
    prepared: PreparedStep | None = None,
    *,
    scenario_sha256: str = "",
    plan_sha256: str = "",
    extra_pipelines: tuple[FusedPipelineDescriptor, ...] = (),
    work_by_site: Mapping[_Site, _BridgeWork] = MappingProxyType({}),
    orig_by_site: Mapping[_Site, OpSpec] = MappingProxyType({}),
) -> _ReplayEvaluation:
    """[Cohesive-Pipeline] Assemble typed ``_ReplayEvaluation`` over SSA ``LogicalOpNode`` graphs."""
    del prepared
    node_index: dict[_Site, LogicalOpNode] = {
        (replica, node.op_id): node for replica, nodes in graphs.items() for node in nodes
    }
    work_index: dict[_Site, _BridgeWork] = dict(work_by_site)
    op_index: dict[_Site, OpSpec] = {
        site: logical_node_to_opspec(node, original=orig_by_site.get(site), work=work_index.get(site))
        for site, node in node_index.items()
    }
    prepared_ops: Mapping[_Site, OpSpec] = report.get("prepared_ops") or {}
    for site, op in prepared_ops.items():
        if site in node_index and isinstance(op, OpSpec):
            p_node, p_work = ensure_logical_node(op)
            node_index[site] = p_node
            if p_work is not None:
                work_index[site] = p_work
            op_index[site] = op
    timeline = tuple(row for row in report["timeline"] if (row["replica"], row["op_id"]) in node_index)
    occurrences = {}
    for row in timeline:
        replica, op_id, stage = row["replica"], row["op_id"], row["stage"]
        rank = row.get("rank")
        if rank is None:
            rank = _scenario_die(scenario, replica, stage).rank
        occurrences[row["id"]] = OpOccurrence(replica, stage, EMPTY_SLOT if rank is None else Slot.of(rank), op_id)
    service: dict[_Site, list[_Interval]] = defaultdict(list)
    cohorts: dict[_Site, dict[int, list[_Interval]]] = defaultdict(lambda: defaultdict(list))
    evicted: Mapping[str, Sequence[_Interval]] = report.get("evicted_service_spans") or {}
    for ev_name, spans in evicted.items():
        replica_tag, _, tail = str(ev_name).partition(":")
        if not replica_tag.startswith("r") or not replica_tag[1:].isdigit():
            continue
        _, _, tail = tail.partition(":")
        keys = tail.split(":")
        for count in range(len(keys), 0, -1):
            site_key = (int(replica_tag[1:]), ":".join(keys[:count]))
            if site_key in node_index:
                service[site_key].extend(spans)
                break
    for event in report.get("events") or ():
        if not event.get("serviced"):
            continue
        event_name = str(event.get("task") or "")
        replica_tag, _, tail = event_name.partition(":")
        if not replica_tag.startswith("r"):
            continue
        _, _, tail = tail.partition(":")
        keys = tail.split(":")
        for count in range(len(keys), 0, -1):
            candidate = (int(replica_tag[1:]), ":".join(keys[:count])) if replica_tag[1:].isdigit() else None
            if candidate is not None and candidate in node_index:
                start_ms, end_ms = event["start_ms"], event["end_ms"]
                if not isinstance(start_ms, (int, float)) or not isinstance(end_ms, (int, float)):
                    raise ModelingError("rewrite_replay_service_interval_invalid")
                span = (start_ms, end_ms)
                service[candidate].append(span)
                suffix = keys[count:]
                if suffix and suffix[0] == "body":
                    suffix = suffix[1:]
                prefix, _, cohort = (suffix[0] if suffix else "").rpartition("_")
                if prefix == _COHORT_PREFIX and cohort in {"0", "1"}:
                    cohorts[candidate][int(cohort)].append(span)
                break
    arch_tag = resolve_arch_family_tag(scenario.case)
    op_graphs = {
        rep: tuple(op_index[rep, node.op_id] for node in nodes)
        for rep, nodes in graphs.items()
    }
    obs_by_occ, reshard_by_occ = resolve_step_transport_obligations(
        scenario.case, op_graphs, {"execution": report.get("execution") or {}},
    )
    rows = []
    for ordinal, row in enumerate(timeline):
        occ = occurrences[row["id"]]
        site = (occ.replica, occ.op_id)
        node = node_index[site]
        nw = work_index.get(site)
        op = op_index[site]
        preds = tuple(occurrences[dep] for dep in row["predecessors"] if dep in occurrences)
        spans = service[site]
        ready = row["ready_ms"]
        start = min((span_start for span_start, _ in spans), default=ready)
        end = row["complete_ms"]
        isolated = row.get("isolated_ms")
        row_tag = str(row.get("recipe") or "")
        impl_tag = row_tag or node_implementation_id(node)
        impl_val = str(row.get("program") or impl_tag)
        kb = resolve_operator_kernel_binding(
            op, family=str(row["family"]), implementation=impl_val, arch_family=arch_tag,
        )
        raw_ob = obs_by_occ.get(occ)
        ob_bound = occurrence_transport_bound_ms(raw_ob) if raw_ob is not None else None
        frozen_obligation = freeze_json(project_json(raw_ob)) if raw_ob is not None else None
        rows.append(OperatorSequenceRow(
            occ, ordinal, row["family"], impl_val, preds,
            row["stream"], node_shape(node, nw), node_dtype(node, nw), _work_items(op),
            Metric.unobserved() if ready is None else Metric.present(ready),
            Metric.unobserved() if start is None else Metric.present(start),
            Metric.unobserved() if end is None else Metric.present(end),
            Metric.unobserved() if isolated is None else Metric.present(isolated),
            EMPTY_SLOT,
            EMPTY_SLOT if kb is None else Slot.of(kb),
            node_precision_abi(node, nw),
            impl_tag,
            op_spec=Slot.of(op),
            transport_obligations=(
                Slot.of(frozen_obligation) if isinstance(frozen_obligation, FrozenJsonMapping) else EMPTY_SLOT
            ),
            reshard_action=(
                EMPTY_SLOT if (raw_reshard_action := reshard_by_occ.get(occ)) is None else Slot.of(raw_reshard_action)
            ),
            transport_bound_ms=(
                (Metric.unobserved() if (raw_b := ob_bound[0]) is None else Metric.present(raw_b))
                if ob_bound is not None else Metric.unobserved()
            ),
        ))
    evidence = report.get("execution") or {}
    if not _is_execution_evidence(evidence):
        raise ModelingError("rewrite_replay_execution_evidence_invalid")
    cohort_replicas = {
        site_key: {cohort: tuple(spans) for cohort, spans in groups.items()}
        for site_key, groups in cohorts.items()
    }
    step_transport_obs = pack_step_transport_obligations(obs_by_occ)
    raw_wave = _wave_breakdown_from_report({"wave_breakdown": report.get("wave_breakdown")})
    native_steps = evidence.get("native_steps")
    return _ReplayEvaluation(
        graph_id, scenario.step, tier, report["duration_ms"], tuple(rows), extra_pipelines,
        EMPTY_SLOT if raw_wave is None else Slot.of(raw_wave),
        report.get("engine_backend") or "",
        int(0 if native_steps is None else native_steps),
        effective_case=EMPTY_SLOT if scenario.case is None else Slot.of(scenario.case),
        transport_obligations=step_transport_obs,
        execution_evidence=evidence,
        service_intervals=dict(service),
        cohort_intervals=_representative_cohorts(cohort_replicas),
        cohort_replicas=cohort_replicas,
        scenario_sha256=scenario_sha256 or scenario.scenario_sha256,
        plan_sha256=plan_sha256,
    )


def _replay_evaluation(
    scenario: ResolvedScenario, graphs: Mapping[int, Sequence[OpSpec]], report: _ReplayReport, graph_id: str,
    tier: Tier, prepared: PreparedStep | None = None, *, scenario_sha256: str = "",
    plan_sha256: str = "", extra_pipelines: tuple[FusedPipelineDescriptor, ...] = (),
) -> _ReplayEvaluation:
    """# TEMP_B2_TO_B4_BRIDGE: adapt OpSpec rank map onto pure SSA ``_replay_evaluation_logical``."""
    logical_graphs: dict[int, tuple[LogicalOpNode, ...]] = {}
    work_by_site: dict[_Site, _BridgeWork] = {}
    orig_by_site: dict[_Site, OpSpec] = {}
    for rep, ops in graphs.items():
        nodes, works, origs = opspecs_to_logical_nodes(ops)
        logical_graphs[rep] = nodes
        for oid, w in works.items():
            work_by_site[rep, oid] = w
        for oid, op in origs.items():
            orig_by_site[rep, oid] = op
    return _replay_evaluation_logical(
        scenario, logical_graphs, report, graph_id, tier, prepared,
        scenario_sha256=scenario_sha256, plan_sha256=plan_sha256, extra_pipelines=extra_pipelines,
        work_by_site=work_by_site, orig_by_site=orig_by_site,
    )


def _combine_replays(rows: Sequence[_ReplayEvaluation]) -> _ReplayEvaluation | None:
    if not rows:
        return None
    offset = 0.0
    operators: list[OperatorSequenceRow] = []
    service: dict[_Site, Sequence[_Interval]] = {}
    cohorts: dict[_Site, _CohortSpans] = {}
    serviced: dict[str, float] = defaultdict(float)
    peaks: dict[str, float] = defaultdict(float)
    merged_obs: dict[str, FrozenJsonValue] = {}
    for row in rows:
        operators.extend(
            replace(
                op,
                start_ms=Metric.present(op.start_ms.value + offset) if op.start_ms.status == "present" else op.start_ms,
                end_ms=Metric.present(op.end_ms.value + offset) if op.end_ms.status == "present" else op.end_ms,
            )
            for op in row.operators
        )
        service.update({
            key: tuple((start + offset, end + offset) for start, end in intervals)
            for key, intervals in row.service_intervals.items()
        })
        cohorts.update({
            site_key: {cohort: tuple((start + offset, end + offset) for start, end in spans)
                       for cohort, spans in groups.items()}
            for site_key, groups in row.cohort_replicas.items()
        })
        for key, amount in row.execution_evidence.get("serviced", {}).items():
            serviced[key] += amount
        for key, amount in row.execution_evidence.get("peak_allocated_per_unit", {}).items():
            peaks[key] = max(peaks[key], amount)
        row_obs = row.transport_obligations
        if isinstance(row_obs, Mapping):
            merged_obs.update(row_obs)
        offset += row.span_ms
    evidence: _ExecutionEvidence = {
        **rows[0].execution_evidence, "serviced": dict(serviced), "peak_allocated_per_unit": dict(peaks),
    }
    return replace(
        rows[0], operators=tuple(operators), span_ms=offset, service_intervals=service,
        cohort_intervals=_representative_cohorts(cohorts), cohort_replicas=cohorts,
        execution_evidence=evidence,
        transport_obligations=(FrozenJsonMapping(merged_obs) if merged_obs else FrozenJsonMapping()),
    )


def _execution_evidence(step_eval: StepEvaluation | PreparedStep | None) -> _ExecutionEvidence:
    return (step_eval.execution_evidence or {}) if isinstance(step_eval, (_ReplayEvaluation, _ExecutionEvidenceSource)) else {}


def _capacity_checks(scenario: ResolvedScenario, applied: AppliedPlan, step_eval: StepEvaluation | None) -> None:
    rows = {(row.occurrence.replica, row.occurrence.op_id): row
            for row in (step_eval.operators if step_eval is not None else ())}
    streams = {stream.rank: stream for stream in applied.streams}
    candidates = {
        (binding.replica, binding.target_op): binding.tile_spec
        for binding in applied.tile_bindings
        if isinstance(binding.tile_spec, TilePipelineSpec)
    }
    leases: dict[_Site, list[PrefetchLease]] = defaultdict(list)
    for lease in applied.prefetch_leases:
        leases[(lease.replica, lease.target_op)].append(lease)
    applied_ranks, applied_work, applied_orig = _applied_ssa_ranks(applied)
    scope: dict[tuple[int, int], tuple[Device, DatapathCapabilitySpec, bool]] = {}
    liveness: dict[tuple[tuple[int, int], str, str | tuple[str, str]], list[tuple[float, float, int]]] = defaultdict(list)
    for replica, nodes in applied_ranks:
        all_nodes = {node.op_id: node for node in nodes}
        stages = {node.stage for node in nodes}
        for stage in stages:
            die = _scenario_die(scenario, replica, stage)
            path = _scenario_path(scenario, replica, stage)
            simt = any(
                declaration.uses_simt.value_or(False)
                or declaration.tile_uses_simt.value_or(False)
                or declaration.template_param_uses_simt.value_or(False)
                or "simt" in domain_id_text(declaration.template_id).lower()
                for node in nodes if node.stage == stage
                for declaration in (node.execution.rewrite.value_or(_EMPTY_REWRITE),)
            )
            l2_units = next((units for name, units in die.buffer_units if name == "l2"), None)
            if any(name == "l2" for name, _ in die.buffers) and l2_units is not None and l2_units != 1:
                raise ModelingError("MULTI_POOL_CAPACITY:shared_l2_buffer_requires_one_die_owner")
            scope[replica, stage] = die, path, simt
        for ordinal, node in enumerate(nodes):
            ident = replica, node.stage
            die, path, simt = scope[ident]
            row = rows.get((replica, node.op_id))
            lane = node.stream or MAIN_STREAM
            fallback = (ordinal, ordinal + 1) if replica not in streams else (0, 1)
            start, end = _span(row, default=fallback)
            site = (replica, node.op_id)
            owner: str | tuple[str, str]
            if site in candidates:
                solved, _ = _solve_tiles_logical(
                    scenario, replica, node, candidates[site], streams.get(replica),
                    work=applied_work.get(site), original=applied_orig.get(site),
                )
                owners_by_lane = bind_stream_owners(streams[replica], path) if replica in streams else {}
                lane_owners = owners_by_lane.get(lane)
                for pool_peak in solved.pool_peaks:
                    if pool_peak.owner_kind == "die" or lane_owners is None or lane_owners.isolation == "shared_cap":
                        owner = pool_peak.owner_kind
                    else:
                        owner = (pool_peak.owner_kind, lane)
                    liveness[ident, pool_peak.pool, owner].append((start, end, pool_peak.peak_bytes))
            for lease in leases.get(site, ()):
                if lease.window_anchor_op not in all_nodes:
                    raise ModelingError(f"MULTI_POOL_CAPACITY:missing_prefetch_anchor:{node.op_id}")
                anchor = rows.get((replica, lease.window_anchor_op))
                anchor_end = 0 if anchor is None else _span(anchor, default=(0, 0))[1]
                lane_owners = (
                    bind_stream_owners(streams[replica], path).get(lane) if replica in streams else None
                )
                lease_pool: str = lease.pool
                owner_kind = "aiv" if lease_pool == "ub" else "aic"
                owner = (
                    (owner_kind, lane)
                    if lane_owners is not None and lane_owners.isolation == "disjoint"
                    else owner_kind
                )
                lane_ids = _lane_pool_unit_ids(lane_owners, lease.pool, max(1, int(die.pool_units(lease.pool))))
                declared_ids = tuple(int(u) for u in (lease.physical_unit_ids or ()))
                if declared_ids:
                    if not set(declared_ids) <= set(lane_ids):
                        raise ModelingError(
                            f"MULTI_POOL_CAPACITY:prefetch_unit_outside_lane:{ident}:{lease.pool}:{lane}"
                        )
                    units = len(declared_ids)
                else:
                    declared_units = int(lease.physical_units or 0)
                    lane_cap_units = len(lane_ids)
                    units = min(declared_units, lane_cap_units) if declared_units > 0 else lane_cap_units
                units = max(1, units)
                per_unit_bytes = (int(lease.max_bytes) + units - 1) // units
                liveness[ident, lease.pool, owner].append((anchor_end, end, per_unit_bytes))
    for (ident, pool, owner), intervals in liveness.items():
        die, path, simt = scope[ident]
        peak, _ = residency_peak(tuple(intervals))
        if peak > _capacity(die, pool, simt, path):
            raise ModelingError(f"MULTI_POOL_CAPACITY:{ident}:{pool}:{owner}:{peak}")

    for key, measured_peak in _execution_evidence(step_eval).get("peak_allocated_per_unit", {}).items():
        physical = key.split(":unit", 1)[0]
        pool, _, placement = physical.partition("@")
        if pool not in _CAPACITY_POOLS:
            continue
        for (replica, stage), (die, path, simt) in scope.items():
            if placement and placement not in {f"r{replica}:s{stage}", f"d{die.rank}"}:
                continue
            if measured_peak > _capacity(die, pool, simt, path):
                raise ModelingError(f"MULTI_POOL_CAPACITY:{key}:{measured_peak}")


def _native_preflight(
    scenario: ResolvedScenario, applied: AppliedPlan, step_eval: StepEvaluation | None,
) -> tuple[float, tuple[str, ...]]:
    reasons: set[str] = set()
    tasks = terms = 0
    stages: set[tuple[int, int]] = set()
    applied_ranks, applied_work, _ = _applied_ssa_ranks(applied)
    for replica, nodes in applied_ranks:
        for node in nodes:
            tasks += 1
            stages.add((replica, node.stage))
            nw = applied_work.get((replica, node.op_id))
            terms += sum(
                work > 0 for work in (
                    node_flops(node, nw), node_vector_ops(node, nw), node_hbm_bytes(node, nw),
                    node_mte2_bytes(node, nw), node_mte3_bytes(node, nw), node_link_bytes(node, nw),
                )
            )
    evidence = _execution_evidence(step_eval)
    resources = evidence.get("resource_units", ())
    if not resources:
        resources = tuple(
            count for replica, stage in stages
            for _, count in _scenario_die(scenario, replica, stage).resource_units
        )
    if len(resources) + len(scenario.case.machine.links) > ACCEL_MAX_R:
        reasons.add("resource_capacity_exceeded")
    if max(resources, default=0) > ACCEL_MAX_U:
        reasons.add("owner_capacity_exceeded")
    if max(tasks, evidence.get("peak_live_tasks", 0)) > ACCEL_MAX_T or terms > ACCEL_MAX_L:
        reasons.add("task_or_link_capacity_exceeded")
    if any(len({lane.priority for lane in stream.lanes}) > 1 for stream in applied.streams):
        reasons.add("mixed_priority")
    fallback = evidence.get("fallback_reason")
    if fallback is not JsonNull.NULL and fallback:
        reasons.add(fallback)
    steps = evidence.get("advance_steps", 0)
    if steps:
        coverage = 100 * min(steps, evidence.get("native_steps", 0)) / steps
    elif reasons:
        coverage = 0.0
    else:
        coverage = 100.0
    return coverage, tuple(sorted(reasons))


@overload
def _span(row: OperatorSequenceRow | None, *, default: None = None) -> _Interval | None: ...


@overload
def _span(row: OperatorSequenceRow | None, *, default: _Interval) -> _Interval: ...


def _span(row: OperatorSequenceRow | None, *, default: _Interval | None = None) -> _Interval | None:
    if row is None or row.start_ms.status != "present" or row.end_ms.status != "present":
        return default
    return row.start_ms.value, row.end_ms.value


def _active_overlap(groups: Mapping[str, Sequence[_Interval]], names: Sequence[str]) -> float | None:
    measured: dict[str, list[float]] = defaultdict(list)
    for left, right in combinations(names, 2):
        value = compute_overlap_pct(groups.get(left, ()), groups.get(right, ()))
        if value is not None:
            measured[left].append(value)
            measured[right].append(value)
    if any(not measured[name] for name in names):
        return None
    return min(max(measured[name]) for name in names)


def _measured_service_intervals(
    step_eval: _EvaluationInput,
) -> Mapping[_Site, Sequence[_Interval]] | None:
    return step_eval.service_intervals if isinstance(step_eval, _ServiceIntervalSource) else None


def _core_and_overlap(
    scenario: ResolvedScenario, applied: AppliedPlan, step_eval: StepEvaluation | None,
) -> tuple[float | None, str]:
    applied_ranks, applied_work, _ = _applied_ssa_ranks(applied)
    by_rank = dict(applied_ranks)
    intervals: dict[tuple[int, int], dict[str, list[_Interval]]] = defaultdict(lambda: defaultdict(list))
    measured = _measured_service_intervals(step_eval)
    for row in step_eval.operators if step_eval is not None else ():
        occurrence = row.occurrence
        span = _span(row)
        busy = ((span,) if span is not None else ()) if measured is None else measured.get(
            (occurrence.replica, occurrence.op_id), ()
        )
        intervals[occurrence.replica, occurrence.stage][row.stream].extend(busy)
    percentages: list[float | None] = []
    for stream in applied.streams:
        assignments = dict(stream.assignments)
        by_stage: dict[int, list[LogicalOpNode]] = defaultdict(list)
        for node in by_rank[stream.rank]:
            by_stage[node.stage].append(node)
        stage_results = []
        for stage, nodes in by_stage.items():
            path = _scenario_path(scenario, stream.rank, stage)
            bound = bind_stream_owners(stream, path)
            for node in nodes:
                lane = assignments.get(node.op_id) or MAIN_STREAM
                owners = bound[lane]
                nw = applied_work.get((stream.rank, node.op_id))
                declaration = node.execution.rewrite.value_or(_EMPTY_REWRITE)
                simt = declaration.tile_uses_simt.value_or(False) or declaration.template_param_uses_simt.value_or(False)
                aic = bool((node_flops(node, nw) or node_matrix_flops(node, nw) or declaration.requires_aic.value_or(False)) and not simt)
                aiv = bool(node_vector_ops(node, nw) or declaration.requires_aiv.value_or(False) or simt)
                if aic and owners.aic_limit <= 0:
                    raise ModelingError(f"stream_zero_aic_budget:{lane}:{node.op_id}")
                if aiv and owners.aiv_limit <= 0:
                    raise ModelingError(f"stream_zero_aiv_budget:{lane}:{node.op_id}")
                if aic and aiv:
                    if owners.isolation == "shared_cap":
                        base_aic = owners.pool_aic or tuple(range(path.aic_count))
                        base_aiv = owners.pool_aiv or tuple(range(path.aiv_count))
                        owners = replace(
                            owners, pool_aic=base_aic[:owners.aic_limit], pool_aiv=base_aiv[:owners.aiv_limit],
                        )
                    aic_owners, aiv_owners = proportional_coupled_placement(owners, path, stream_id=lane)
                    if (
                        len(aic_owners) * path.aiv_count != len(aiv_owners) * path.aic_count
                        or min(owners.aic_limit, owners.aiv_limit) <= 0
                    ):
                        raise ModelingError(f"stream_coupled_placement_invalid:{lane}")
            if len(stream.lanes) > 1:
                result = _active_overlap(intervals[stream.rank, stage], stream.lane_ids())
                if result is not None:
                    stage_results.append(result)
        if len(stream.lanes) > 1:
            percentages.append(max(stage_results) if stage_results else None)
    cohort_intervals: Mapping[str, _CohortSpans]
    cohort_replicas: Mapping[_Site, _CohortSpans] | None
    match step_eval:
        case _ReplayEvaluation():
            cohort_intervals = step_eval.cohort_intervals or {}
            cohort_replicas = step_eval.cohort_replicas
        case _:
            cohort_intervals = (step_eval.cohort_intervals or {}) if isinstance(step_eval, _CohortIntervalSource) else {}
            cohort_replicas = step_eval.cohort_replicas if isinstance(step_eval, _CohortReplicaSource) else None
    for tile in applied.tile_bindings:
        if tile.cohort_split == "dbo_2cohort":
            tile_rep = tile.replica
            if cohort_replicas is not None:
                cohort_groups = (
                    [cohort_replicas.get((tile_rep, tile.target_op), {})]
                    if tile_rep in by_rank and any(node.op_id == tile.target_op for node in by_rank[tile_rep])
                    else []
                )
            else:
                cohort_groups = [cohort_intervals.get(tile.target_op, {})]
            percentages.extend(
                compute_overlap_pct(groups.get(0, ()), groups.get(1, ()))
                for groups in cohort_groups or ({},)
            )
    if any(value is None for value in percentages):
        raise ModelingError("UNPROVED_OVERLAP")
    overlap = min(value for value in percentages if value is not None) if percentages else None
    if overlap is not None and overlap <= FAKE_OVERLAP_THRESHOLD_PCT:
        return overlap, f"FAKE_OVERLAP:{overlap:.6g}"
    return overlap, ""


def _work_totals_logical(
    nodes: Iterable[LogicalOpNode],
    *,
    work_map: Mapping[str, _BridgeWork] = MappingProxyType({}),
) -> _WorkTotals:
    work: dict[tuple[str, str], list[float]] = defaultdict(list)
    for node in nodes:
        nw = work_map.get(node.op_id)
        flops = node_flops(node, nw)
        work["flops", ""].append(flops)
        work["vector", ""].append(node_vector_ops(node, nw))
        work["link", node_link_scope(node, nw)].append(node_link_bytes(node, nw))
        mat = node_matrix_flops(node, nw)
        for dtype, amount in mat or (((node_dtype(node, nw), flops),) if flops else ()):
            work["matrix", dtype].append(amount)
    return {key: fsum(values) for key, values in work.items() if any(values)}


def _work_totals(ops: Iterable[OpSpec]) -> _WorkTotals:
    """# TEMP_B2_TO_B4_BRIDGE: delegate work total aggregation to pure SSA core."""
    nodes, works, _ = opspecs_to_logical_nodes(tuple(ops))
    return _work_totals_logical(nodes, work_map=works)


def _dropped(actual: float, expected: float, allowance: float = 0) -> bool:
    return actual + allowance + SERVICE_CONSERVATION_ABS_TOL < expected * (1 - SERVICE_CONSERVATION_REL_TOL)


def _service_amount(service: Mapping[str, float], prefixes: tuple[str, ...]) -> float:
    return fsum(value for key, value in service.items() if key.startswith(prefixes))


def _hbm_service_bytes(service: Mapping[str, float], profile: _ReplayStageProfile) -> float:
    names: Mapping[str, str] = profile.names
    rates = profile.rates
    path = profile.datapath
    if path is None:
        raise ModelingError("rewrite_hbm_profile_datapath_required")
    name = names["hbm"]
    alpha = path.hbm_rw_alpha
    read = service.get(name + ":r", 0)
    write = service.get(name + ":w", 0)
    fallback = rates["hbm"][0]
    read_rate = path.hbm_read_bytes_per_s.value_or(fallback * 1000) / 1000
    write_rate = path.hbm_write_bytes_per_s.value_or(fallback * 1000) / 1000
    if alpha == 1 or read_rate == write_rate:
        return (read + write) / (1 + alpha) * max(read_rate, write_rate)
    return ((read - alpha * write) * read_rate + (write - alpha * read) * write_rate) / (1 - alpha**2)


def _template_service(
    scenario: ResolvedScenario, applied: AppliedPlan, edited: set[_Site], replay: _ServiceReplay,
) -> list[dict[_Site, _Service]]:
    graphs, price_after, price_before, _context, deadline = replay
    targets = {op_id for _, op_id in edited}
    profiles = []
    token = ACTIVE_DEADLINE_MONO.set(Slot.of(deadline) if deadline is not None else EMPTY_SLOT)
    try:
        for ranks, price_sites, streams in (
            ({rank.replica: rank.ops for rank in scenario.atomic_ops}, price_before, scenario.stream_plans),
            (graphs, price_after, applied.streams),
        ):
            site_graphs: dict[str, dict[int, tuple[OpSpec, ...]]] = {
                op_id: dict.fromkeys(ranks, ()) for op_id in targets
            }
            for rank, ops in ranks.items():
                for op in ops:
                    if op.op_id in targets:
                        node, nw = ensure_logical_node(op)
                        cleaned = replay_nodes_logical((node,))[0]
                        site_graphs[op.op_id][rank] = (logical_node_to_opspec(cleaned, original=op, work=nw),)
            profiles.append(price_sites(site_graphs, streams or None))
    finally:
        ACTIVE_DEADLINE_MONO.reset(token)
    return profiles


def _displaced_weight_mte2_logical(
    node: LogicalOpNode,
    amount: int,
    *,
    work: _BridgeWork | None = None,
    original: OpSpec | None = None,
) -> tuple[float, int | None]:
    """Compute MTE2 bytes moved to prefetch DMA and remaining ``packed_weight_bytes``."""
    mte2 = float(node_mte2_bytes(node, work))
    if mte2 <= 0.0 or amount <= 0:
        return 0.0, None
    packed = node.quant.packed_weight_bytes.value_or(0)
    if packed > 0:
        # TEMP_B2_TO_B4_BRIDGE: MatrixEpilogue.from_op lives in prediction/operators (Wave B4).
        ep = MatrixEpilogue.from_op(logical_node_to_opspec(node, original=original, work=work))
        movable = min(packed - ep.column_scale_bytes, mte2 - ep.row_scale_bytes)
        moved = min(float(amount), max(0.0, movable))
        remainder = packed - moved
        if not remainder.is_integer():
            raise ModelingError(f"rewrite_prefetch_fractional_weight_bytes:{node.op_id}")
        return moved, int(remainder)
    return min(mte2, float(amount)), None


def _displaced_weight_mte2(op: LogicalOpNode | OpSpec, amount: int) -> tuple[float, int | None]:
    """# TEMP_B2_TO_B4_BRIDGE: accept LogicalOpNode or legacy OpSpec."""
    node, work = ensure_logical_node(op)
    original = op if isinstance(op, OpSpec) else None
    return _displaced_weight_mte2_logical(node, amount, work=work, original=original)


def _verify_summary_lineage_work_logical(
    summary: FusedRegionSummary,
    atomic_by_site: Mapping[_Site, LogicalOpNode],
    atomic_work: Mapping[_Site, _BridgeWork],
) -> None:
    """Enforce per-``(lineage, multiplicity, dtype, unit)`` useful-work conservation over SSA nodes."""
    replicas = {item.replica for item in summary.semantic_work}
    if len(replicas) != 1:
        raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{summary.region_id}:mixed_replicas")
    replica = next(iter(replicas))
    covered = [node for oid in summary.op_ids if (node := atomic_by_site.get((replica, oid))) is not None]
    if not covered:
        return
    exp_by_unit_dtype: dict[tuple[str, str], float] = defaultdict(float)
    exp_by_unit: dict[str, float] = defaultdict(float)
    exp_by_lineage: dict[tuple[str, str, str], float] = defaultdict(float)
    for node in covered:
        nw = atomic_work.get((replica, node.op_id))
        base_dt = node_dtype(node, nw)
        mat = node_matrix_flops(node, nw)
        flops = node_flops(node, nw)
        if mat:
            for dt, amount in mat:
                val = float(amount)
                key_dt = str(dt or base_dt).strip().lower()
                exp_by_unit_dtype["matrix_mac", key_dt] += val
                exp_by_unit["matrix_mac"] += val
                exp_by_lineage[node.op_id, "matrix_mac", key_dt] += val
        elif flops:
            val = float(flops)
            key_dt = str(base_dt).strip().lower()
            exp_by_unit_dtype["matrix_mac", key_dt] += val
            exp_by_unit["matrix_mac"] += val
            exp_by_lineage[node.op_id, "matrix_mac", key_dt] += val
        vops = node_vector_ops(node, nw)
        if vops:
            val = float(vops)
            key_dt = str(base_dt).strip().lower()
            exp_by_unit_dtype["vector", key_dt] += val
            exp_by_unit["vector"] += val
            exp_by_lineage[node.op_id, "vector", key_dt] += val

    got_by_unit_dtype: dict[tuple[str, str], float] = defaultdict(float)
    got_by_unit: dict[str, float] = defaultdict(float)
    got_by_lineage: dict[tuple[str, str, str], float] = defaultdict(float)
    covered_ids = {node.op_id for node in covered}
    all_lineage_exact = True
    for item in summary.semantic_work:
        val = float(item.logical_ops)
        if val < 0:
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{summary.region_id}:negative_work")
        unit = "matrix_mac" if item.kind == "matrix_mac" else "vector"
        key_dt = str(item.dtype).strip().lower()
        got_by_unit_dtype[unit, key_dt] += val
        got_by_unit[unit] += val
        if item.work_id in covered_ids:
            got_by_lineage[item.work_id, unit, key_dt] += val
        else:
            all_lineage_exact = False

    for unit in ("matrix_mac", "vector"):
        if not isclose(exp_by_unit[unit], got_by_unit[unit], rel_tol=1e-12, abs_tol=1e-9):
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{summary.region_id}:semantic_work")
    if all_lineage_exact and exp_by_lineage:
        for key in exp_by_lineage.keys() | got_by_lineage.keys():
            if not isclose(exp_by_lineage[key], got_by_lineage[key], rel_tol=1e-12, abs_tol=1e-9):
                raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{summary.region_id}:lineage:{key[0]}:{key[1]}:{key[2]}")
    else:
        for unit_dtype in exp_by_unit_dtype.keys() | got_by_unit_dtype.keys():
            if unit_dtype[0] == "matrix_mac" and not isclose(
                exp_by_unit_dtype[unit_dtype], got_by_unit_dtype[unit_dtype], rel_tol=1e-12, abs_tol=1e-9,
            ):
                raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{summary.region_id}:dtype:{unit_dtype[0]}:{unit_dtype[1]}")


_PREFETCH_BYTES_TOL = 1e-6


def _row_resource_amount(row: OperatorSequenceRow, resources: frozenset[str]) -> float:
    return fsum(float(item.amount) for item in row.work if item.resource in resources)


def _verify_applied_prefetch_dmas(
    applied: AppliedPlan, step_eval: StepEvaluation, baseline_eval: StepEvaluation | None = None,
) -> tuple[dict[_Site, float], float, float]:
    """Reconcile every applied ``PrefetchLease`` with its executed DMA, release, and consumer rows."""
    rows_by_site = {(row.occurrence.replica, row.occurrence.op_id): row for row in step_eval.operators}
    base_by_site = (
        {(row.occurrence.replica, row.occurrence.op_id): row for row in baseline_eval.operators}
        if baseline_eval is not None else {}
    )
    applied_ranks, applied_work, applied_orig = _applied_ssa_ranks(applied)
    exec_by_site = {(replica, node.op_id): node for replica, nodes in applied_ranks for node in nodes}
    displaced: dict[_Site, float] = defaultdict(float)
    total_dma_hbm = 0.0
    total_dma_mte2 = 0.0
    mte2_res = frozenset({"mte2", "mte2_aic", "mte2_aiv"})
    hbm_res = frozenset({"hbm"})
    for lease in applied.prefetch_leases:
        if lease.max_bytes <= 0:
            continue
        replica = lease.replica
        prefetch_row = rows_by_site.get((replica, f"prefetch_W_{lease.target_op}"))
        release_row = rows_by_site.get((replica, f"release_W_{lease.target_op}"))
        if prefetch_row is None or prefetch_row.family != "prefetch":
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:missing_prefetch_dma:{replica}:{lease.target_op}")
        if release_row is None or release_row.family != "release":
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:missing_prefetch_release:{replica}:{lease.target_op}")
        executed_bytes = _row_resource_amount(prefetch_row, hbm_res)
        if executed_bytes + _PREFETCH_BYTES_TOL < float(lease.max_bytes):
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:prefetch_dma_underexecuted:{replica}:{lease.target_op}")
        site = (replica, lease.target_op)
        target_node = exec_by_site.get(site)
        expected_mte2 = (
            _displaced_weight_mte2_logical(
                target_node, lease.max_bytes, work=applied_work.get(site), original=applied_orig.get(site),
            )[0]
            if target_node is not None else 0.0
        )
        executed_mte2 = _row_resource_amount(prefetch_row, mte2_res)
        if expected_mte2 > 0.0 and executed_mte2 + _PREFETCH_BYTES_TOL < expected_mte2:
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:prefetch_dma_mte2_underexecuted:{replica}:{lease.target_op}")
        target_row = rows_by_site.get(site)
        base_row = base_by_site.get(site)
        if target_row is not None and base_row is not None:
            if _dropped(executed_bytes + _row_resource_amount(target_row, hbm_res), _row_resource_amount(base_row, hbm_res)):
                raise ModelingError(f"WORK_CONSERVATION_MISMATCH:prefetch_hbm_conservation_dropped:{replica}:{lease.target_op}")
            if _dropped(executed_mte2 + _row_resource_amount(target_row, mte2_res), _row_resource_amount(base_row, mte2_res)):
                raise ModelingError(f"WORK_CONSERVATION_MISMATCH:prefetch_mte2_conservation_dropped:{replica}:{lease.target_op}")
        total_dma_hbm += float(lease.max_bytes)
        total_dma_mte2 += expected_mte2
        displaced[site] += min(float(lease.max_bytes), executed_bytes)
    return displaced, total_dma_hbm, total_dma_mte2


def _executed_service_conservation(
    scenario: ResolvedScenario, applied: AppliedPlan, step_eval: StepEvaluation | None,
    baseline_eval: StepEvaluation | None, service_replay: _ServiceReplay | None,
    summaries: tuple[FusedRegionSummary, ...], *, scope: _Scope = "full",
) -> None:
    edits = applied.plan.edits
    has_rebind = any(isinstance(edit.operation, (FuseRegion, SelectTemplate)) for edit in edits)
    has_prefetch = any(lease.max_bytes > 0 for lease in applied.prefetch_leases)
    if step_eval is None:
        if scope == "full" and (has_rebind or has_prefetch):
            raise ModelingError("WORK_CONSERVATION_MISMATCH:missing_step_eval")
        return
    leases: dict[_Site, float] = defaultdict(float)
    total_dma_hbm = 0.0
    total_dma_mte2 = 0.0
    if has_prefetch and (scope == "full" or has_rebind):
        leases, total_dma_hbm, total_dma_mte2 = _verify_applied_prefetch_dmas(applied, step_eval, baseline_eval)
    if not has_rebind:
        if has_prefetch and scope == "full":
            got_srv = _execution_evidence(step_eval).get("serviced")
            if not isinstance(got_srv, dict):
                raise ModelingError("WORK_CONSERVATION_MISMATCH:missing_executed_service")
            hbm_res, mte2_res = frozenset({"hbm"}), frozenset({"mte2", "mte2_aic", "mte2_aiv"})
            got_ops = step_eval.operators
            got_op_hbm = fsum(_row_resource_amount(row, hbm_res) for row in got_ops)
            got_op_mte2 = fsum(_row_resource_amount(row, mte2_res) for row in got_ops)
            if _dropped(_service_amount(got_srv, _TRANSFER_SERVICE["hbm"]), max(total_dma_hbm, got_op_hbm)):
                raise ModelingError("WORK_CONSERVATION_MISMATCH:executed_memory_service_dropped")
            if _dropped(_service_amount(got_srv, _TRANSFER_SERVICE["mte2"]), max(total_dma_mte2, got_op_mte2)):
                raise ModelingError("WORK_CONSERVATION_MISMATCH:executed_mte2_service_dropped")
            base_ops = baseline_eval.operators if baseline_eval is not None else ()
            if base_ops:
                base_op_hbm = fsum(_row_resource_amount(row, hbm_res) for row in base_ops)
                base_op_mte2 = fsum(_row_resource_amount(row, mte2_res) for row in base_ops)
                if _dropped(got_op_hbm, base_op_hbm):
                    raise ModelingError("WORK_CONSERVATION_MISMATCH:executed_memory_service_dropped")
                if _dropped(got_op_mte2, base_op_mte2):
                    raise ModelingError("WORK_CONSERVATION_MISMATCH:executed_mte2_service_dropped")
        return
    applied_ranks, applied_work, _ = _applied_ssa_ranks(applied)
    exec_by_site = {(replica, node.op_id): node for replica, nodes in applied_ranks for node in nodes}
    for row in step_eval.operators:
        site = (row.occurrence.replica, row.occurrence.op_id)
        node = exec_by_site.get(site)
        if node is None:
            continue
        nw = applied_work.get(site)
        if (node_flops(node, nw) > 0 or node_matrix_flops(node, nw)) and row.implementation in _NON_MATRIX_IMPLEMENTATIONS:
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:recipe_drops_matrix:{node.op_id}:{row.implementation}")
        if node_link_bytes(node, nw) > 0 and row.implementation == "TiledPointwise":
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:recipe_drops_link:{node.op_id}:{row.implementation}")
    got_serviced = _execution_evidence(step_eval).get("serviced")
    base_serviced = _execution_evidence(baseline_eval or scenario.atomic_step).get("serviced")
    if not isinstance(got_serviced, dict) or not isinstance(base_serviced, dict):
        raise ModelingError("WORK_CONSERVATION_MISMATCH:missing_executed_service")
    catalog_sites = {(summary.semantic_work[0].replica, summary.region_id) for summary in summaries if summary.semantic_work}
    catalog = (
        {(summary.semantic_work[0].replica, summary.region_id): summary for summary in summaries if summary.semantic_work}
        if service_replay else {}
    )
    kinds = {type(edit.operation) for edit in edits}
    checks: dict[str, tuple[str, ...]] = {"link": ("link:", "port:")}
    if not kinds & {QuantizeContract, HoistOrDeduplicate}:
        checks["matrix"] = _MATRIX_SERVICE_PREFIXES
    if SelectTemplate in kinds and not catalog_sites:
        checks.update(_TRANSFER_SERVICE)
        if FuseRegion not in kinds:
            checks["vector"] = ("vector@",)
    quantized = {
        op_id for receipt in applied.edit_receipts
        if receipt.opcode == QuantizeContract.__name__ and receipt.status == "applied"
        for op_id in receipt.affected_ops
    }
    rebound = {(binding.replica, binding.target_op) for binding in applied.template_bindings}
    base_rows = {
        (row.occurrence.replica, row.occurrence.op_id): row
        for row in (baseline_eval or scenario.atomic_step).operators
        if isinstance(row, OperatorSequenceRow)
        and (row.occurrence.replica, row.occurrence.op_id) in rebound
        and (row.occurrence.replica, row.occurrence.op_id) in exec_by_site
    }
    actual_rows = {
        (row.occurrence.replica, row.occurrence.op_id): row
        for row in step_eval.operators
        if (row.occurrence.replica, row.occurrence.op_id) in rebound
    }
    if base_rows.keys() - actual_rows.keys():
        raise ModelingError("WORK_CONSERVATION_MISMATCH:missing_template_work")
    targets = base_rows.keys() | catalog.keys()
    audited = _template_service(scenario, applied, targets, service_replay) if service_replay and targets else []
    profiles = (
        {(item.replica, item.stage): item for item in service_replay[3].bindings.stage_profiles}
        if catalog and service_replay is not None else {}
    )
    displaced_matrix: float = 0
    for occurrence, summary in catalog.items():
        replica, op_id = occurrence
        service = audited[1].get(occurrence, {})
        node = exec_by_site[occurrence]
        nw = applied_work.get(occurrence)
        read, write = measure_logical_bytes(summary.read_obligations), measure_logical_bytes(summary.write_obligations)
        if len(summary.op_ids) == 1 and (read < node_mte2_bytes(node, nw) or write < node_mte3_bytes(node, nw)):
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{op_id}:template_operand_bytes")
        vector_ops = dict(summary.vector_ops_by_pipe)
        simt = vector_ops.get("aiv_simt", 0)
        if simt and not summary.issued_cube_flops_by_dtype:
            displaced_matrix += _service_amount(audited[0].get(occurrence, {}), _MATRIX_SERVICE_PREFIXES)
        for role, actual, required in (
            ("hbm", _hbm_service_bytes(service, profiles[replica, node.stage]), float(summary.turnaround_service_bytes)),
            ("mte2", _service_amount(service, _TRANSFER_SERVICE["mte2"]), read),
            ("output", _service_amount(service, ("fixpipe@", "mte3@")), write),
            ("aiv_simt", _service_amount(service, ("aiv_simt@", "simt@", "vector@")), simt),
        ):
            if _dropped(actual, required):
                raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{op_id}:executed_{role}")
    for name, prefixes in checks.items():
        expected, actual = (_service_amount(service, prefixes) for service in (base_serviced, got_serviced))
        allowance = sum(leases.values()) if name in _TRANSFER_SERVICE else displaced_matrix if name == "matrix" else 0
        if _dropped(actual, expected, allowance):
            detail = "memory" if name == "hbm" else name
            raise ModelingError(f"WORK_CONSERVATION_MISMATCH:executed_{detail}_service_dropped")
    for occurrence, row in base_rows.items():
        if occurrence in catalog_sites:
            continue
        replica, op_id = occurrence
        actual_work: _Service = {}
        expected_work: _Service = {}
        for item in actual_rows[occurrence].work:
            actual_work[item.resource] = actual_work.get(item.resource, 0) + item.amount
        for item in row.work:
            expected_work[item.resource] = expected_work.get(item.resource, 0) + item.amount
        for role, prefixes in _TEMPLATE_SERVICE.items():
            allowance = leases.get((replica, op_id), 0.0) if role in _TRANSFER_SERVICE else 0.0
            if op_id in quantized and role in {"hbm", "mte2", "mte3"}:
                continue
            if _dropped(actual_work.get(role, 0), expected_work.get(role, 0), allowance):
                raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{op_id}:{role}")
            if audited:
                before, after = (_service_amount(profile.get(occurrence, {}), prefixes) for profile in audited)
                if _dropped(after, before, allowance):
                    raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{op_id}:executed_{role}")


def _hoisted_sites(scenario: ResolvedScenario, applied: AppliedPlan) -> set[_Site]:
    scoped = applied.hoisted_load_time_sites
    if scoped:
        return {(int(rep), str(oid)) for rep, oid in scoped}
    if not applied.hoisted_load_time:
        return set()
    atomic_ranks, _, _ = _scenario_ssa_ranks(scenario)
    return {(rep, oid) for rep, _ in atomic_ranks for oid in applied.hoisted_load_time}


def _conservation(
    scenario: ResolvedScenario, applied: AppliedPlan, summaries: tuple[FusedRegionSummary, ...],
    step_eval: StepEvaluation | None = None, baseline_eval: StepEvaluation | None = None,
    baseline_work: Mapping[int, _WorkTotals] | None = None,
    service_replay: _ServiceReplay | None = None, *, scope: _Scope = "full",
    catalog_memo: CatalogReplayMemo | None = None,
) -> None:
    _verify_region_summary_bindings(scenario, applied, summaries, catalog_memo=catalog_memo)
    hoist_sites = _hoisted_sites(scenario, applied)
    cse_ids: set[str] = set()
    cse = {
        edit.edit_id for edit in applied.plan.edits
        if isinstance(edit.operation, HoistOrDeduplicate) and edit.operation.scope == "intra_step"
    }
    for receipt in applied.edit_receipts:
        if receipt.edit_id in cse and receipt.status == "applied":
            cse_ids.update(receipt.affected_ops)
    atomic_ranks, atomic_work, _ = _scenario_ssa_ranks(scenario)
    applied_ranks, applied_work, _ = _applied_ssa_ranks(applied)
    retained = dict(applied_ranks)
    if retained.keys() != {rep for rep, _ in atomic_ranks}:
        raise ModelingError("WORK_CONSERVATION_MISMATCH:replica_domain")
    for replica, orig_nodes in atomic_ranks:
        after = retained[replica]
        rank_hoists = {oid for rep, oid in hoist_sites if rep == replica} | cse_ids
        rank_orig_work = {oid: w for (rep, oid), w in atomic_work.items() if rep == replica}
        rank_after_work = {oid: w for (rep, oid), w in applied_work.items() if rep == replica}
        if baseline_work is not None and not rank_hoists:
            expected = baseline_work[replica]
        else:
            retained_ids = {node.op_id for node in after}
            expected = _work_totals_logical(
                (node for node in orig_nodes if node.op_id not in rank_hoists or node.op_id in retained_ids),
                work_map=rank_orig_work,
            )
        actual = _work_totals_logical(after, work_map=rank_after_work)
        for key in expected.keys() | actual.keys():
            if not isclose(expected.get(key, 0), actual.get(key, 0), rel_tol=1e-12, abs_tol=1e-9):
                raise ModelingError(f"WORK_CONSERVATION_MISMATCH:{replica}:{key}")
    atomic_by_site = (
        {(rep, node.op_id): node for rep, nodes in atomic_ranks for node in nodes} if summaries else {}
    )
    for summary in summaries:
        logical, issued, dram, turnaround, hits = (
            summary.logical_transfer_bytes, summary.issued_copy_bytes, summary.dram_sector_bytes,
            summary.turnaround_service_bytes, summary.realized_l2_hit_bytes,
        )
        if (
            any(type(value) is not int or value < 0 for value in (logical, issued, dram, hits))
            or type(turnaround) is not Fraction or turnaround < dram
            or hits > issued or (issued == hits and (dram or turnaround))
        ):
            raise ModelingError(f"LEDGER_RECONCILIATION_ERROR:{summary.region_id}")
        if summary.op_ids and summary.semantic_work:
            _verify_summary_lineage_work_logical(summary, atomic_by_site, atomic_work)
        cut = compute_compulsory_hbm_cut((summary,))
        if sum(item.read_bytes + item.write_bytes for item in cut.values()) > dram:
            raise ModelingError(f"LEDGER_RECONCILIATION_ERROR:{summary.region_id}:dram_sector_bytes")
        required = measure_logical_bytes(summary.read_obligations) + measure_logical_bytes(summary.write_obligations)
        if logical < required:
            raise ModelingError(f"LEDGER_RECONCILIATION_ERROR:{summary.region_id}:logical_bytes")
        if issued < logical:
            raise ModelingError(f"LEDGER_RECONCILIATION_ERROR:{summary.region_id}:issued_copy_bytes")
    _executed_service_conservation(scenario, applied, step_eval, baseline_eval, service_replay, summaries, scope=scope)


_P = ParamSpec("_P")


def _capture(name: str, check: Callable[_P, None], *args: _P.args, **kwargs: _P.kwargs) -> GateReceipt:
    try:
        check(*args, **kwargs)
    except ModelingError as error:
        reason, _, detail = str(error).partition(":")
        return GateReceipt(name, False, reason, detail)
    return GateReceipt(name, True)


def _clock_precision_guard_ms(*values: float) -> float:
    """Producer Engine binary64 clock-rounding guard in milliseconds."""
    scale = max((abs(float(v)) for v in values if v is not None), default=0.0)
    return float(C11_ULP_GUARD_FACTOR) * ulp(scale) if scale > 0.0 else 0.0


def verify_occurrence_transport_bounds(step_eval: StepEvaluation) -> None:
    """Enforce zero ``pred < l*`` breaches at the producer's binary64 clock precision."""
    rows = step_eval.operators or ()
    if not rows:
        return
    step_bound = step_transport_bound_ms(step_eval)
    occ_bounds = step_bound["occurrence_bounds_ms"]
    for row in rows:
        explicit_b = row.transport_bound_ms
        derived_b = occ_bounds.get(row.occurrence)
        bounds: tuple[float, ...] = (explicit_b.value,) if explicit_b.status == "present" else ()
        if derived_b is not None:
            bounds += (derived_b,)
        if not bounds:
            continue
        bound_ms = max(bounds)
        if bound_ms <= 0.0:
            continue
        if row.isolated_ms.status == "present":
            isolated_ms = float(row.isolated_ms.value)
            pred_ms: float | None = isolated_ms
            guard_ms = _clock_precision_guard_ms(isolated_ms, bound_ms)
        elif row.start_ms.status == "present" and row.end_ms.status == "present":
            start_ms, end_ms = float(row.start_ms.value), float(row.end_ms.value)
            pred_ms = end_ms - start_ms
            guard_ms = _clock_precision_guard_ms(pred_ms, bound_ms, start_ms, end_ms)
        else:
            pred_ms = None
            guard_ms = 0.0
        if pred_ms is not None and pred_ms + guard_ms < bound_ms:
            raise SoundnessInversionError(
                f"SOUNDNESS_BUG_OCCURRENCE_PRED_BELOW_LOWER_BOUND:"
                f"{row.occurrence.op_id}:pred_ms={pred_ms:.9f}<l_star_ms={bound_ms:.9f}"
            )
    span_ms = step_eval.span_ms
    if span_ms is not None:
        step_bound_ms = float(step_bound["bound_ms"])
        step_guard_ms = _clock_precision_guard_ms(float(span_ms), step_bound_ms)
        if step_bound_ms > float(span_ms) + step_guard_ms:
            raise SoundnessInversionError(
                f"SOUNDNESS_BUG_STEP_TRANSPORT_BOUND_INVERTED:"
                f"span_ms={float(span_ms):.9f}<bound_ms={step_bound_ms:.9f}"
            )


def _bound(
    scenario: ResolvedScenario, applied: AppliedPlan, summaries: tuple[FusedRegionSummary, ...],
    primitive_table: PrimitiveTable | None, rate_mode: str,
    certificate: DualBoundCertificate | None, program: ResourceChoiceProgram | None,
    dag: EventDagSpec | None, wall: int | None, u: int | None, m: int | None,
    framework: int | None, dsl: int | None, *, catalog_memo: CatalogReplayMemo | None = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
) -> int:
    if program is not None or dag is not None:
        if summaries:
            _verify_region_summary_bindings(
                scenario, applied, summaries, require_catalog=True, catalog_memo=catalog_memo,
            )
        canonical_program, canonical_dag, _ = build_dual_inputs_logical(
            scenario,
            applied=applied,
            region_summaries=summaries,
            primitive_table=primitive_table,
            rate_mode=rate_mode,
            verify_summaries=not summaries,
        )
        if (program is not None and program != canonical_program) or (dag is not None and dag != canonical_dag):
            raise ModelingError("LEAN_CERTIFICATE_INVALID:certificate_unbound_to_scenario")
    if certificate is None or program is None or dag is None:
        raise ModelingError("LEAN_CERTIFICATE_INVALID:missing_certificate")
    if not check_optimality_certificate(canonical_program, canonical_dag, certificate):
        raise ModelingError("LEAN_CERTIFICATE_INVALID")
    l_star = certificate.l_star_lean_ns
    if l_star < 0 or wall is None:
        raise ModelingError("LEAN_CERTIFICATE_INVALID:missing_or_invalid_bound_evidence")
    if any(value is not None and type(value) is not int for value in (wall, u, m, framework, dsl)):
        raise ModelingError("LADDER_MONOTONICITY_VIOLATION:invalid_wall_time")
    for name, value in (("wall", wall), ("dsl", dsl), ("framework", framework)):
        if value is not None and value < l_star:
            raise SoundnessInversionError(
                f"SOUNDNESS_BUG_LOWER_BOUND_INVERTED:{name}_ns={value}<l_star_ns={l_star}"
            )
    if dual_track_bounds is not None:
        validate_dual_track_bound_chains(
            dual_track_bounds, require_positive_global=(dual_track_bounds.t_sim_ns > 0),
        )
    if any(value is not None and value < 0 for value in (u, m)):
        raise ModelingError("LADDER_MONOTONICITY_VIOLATION:invalid_wall_time")
    chain = [value for value in (l_star, dsl, framework) if value is not None]
    baselines = [value for value in (u, m) if value is not None]
    if baselines:
        chain.append(min(baselines))
    if any(left > right for left, right in pairwise(chain)):
        raise ModelingError("LADDER_MONOTONICITY_VIOLATION")
    return l_star


def _elided_d2h_sites(scenario: ResolvedScenario, applied: AppliedPlan) -> set[_Site]:
    scoped = applied.elided_d2h_sites
    if scoped:
        return {(int(rep), str(oid)) for rep, oid in scoped}
    if not applied.elided_d2h_ops:
        return set()
    atomic_ranks, _, _ = _scenario_ssa_ranks(scenario)
    return {(rep, oid) for rep, _ in atomic_ranks for oid in applied.elided_d2h_ops}


class _TimedOrigin(Protocol):
    @property
    def evaluated_origin(self) -> EvaluatedOriginReceipt: ...

    @property
    def physical_plan(self) -> PhysicalKernelPlan: ...

    @property
    def span_ms(self) -> float: ...


def verify_applied_origin_timing(step_eval: _TimedOrigin) -> None:
    """Validate the timed leaves and lineage of the recompiled applied graph."""
    origin, plan = step_eval.evaluated_origin, step_eval.physical_plan
    if origin.physical_plan_sha256 != plan.physical_plan_sha256:
        raise ModelingError("target_origin_plan_digest_mismatch")
    expected = {kernel.occurrence_key for _, kernels in plan.kernels_by_rank for kernel in kernels}
    actual = {kernel.occurrence_key for kernel in origin.kernels}
    if actual != expected or len(actual) != len(origin.kernels):
        raise ModelingError("target_origin_occurrence_mismatch")
    end_ns = round(step_eval.span_ms * NS_PER_MS)
    for kernel in origin.kernels:
        if (
            any(type(value) is not int for value in (kernel.start_ns, kernel.end_ns, kernel.duration_ns))
            or not 0 <= kernel.start_ns <= kernel.end_ns <= end_ns
            or kernel.duration_ns != kernel.end_ns - kernel.start_ns
        ):
            raise ModelingError(f"target_origin_timing_invalid:{kernel.occurrence_key}")
        if kernel.host_submit_ns < 0 or kernel.descriptor_issue_ns < 0:
            raise ModelingError(f"target_origin_dispatch_timing_invalid:{kernel.occurrence_key}")


def _verify_step_eval_binding(scenario: ResolvedScenario, applied: AppliedPlan, step_eval: StepEvaluation) -> None:
    """Bind full-step Engine replay strictly to ``scenario``, ``step``, ``applied``, and occurrences."""
    if step_eval.request != scenario.step:
        raise ModelingError("LEAN_CERTIFICATE_INVALID:step_eval_request_mismatch")
    match step_eval:
        case _ReplayEvaluation():
            require_digests = True
        case _:
            require_digests = bool(applied.plan.edits)
    eval_scen_sha = step_eval.scenario_sha256 if isinstance(step_eval, (_ReplayEvaluation, _ScenarioDigestSource)) else ""
    if (require_digests or eval_scen_sha) and eval_scen_sha != scenario.scenario_sha256:
        raise ModelingError("LEAN_CERTIFICATE_INVALID:step_eval_scenario_mismatch")
    eval_plan_sha = step_eval.plan_sha256 if isinstance(step_eval, (_ReplayEvaluation, _PlanDigestSource)) else ""
    if (require_digests or eval_plan_sha) and eval_plan_sha != applied.plan_sha256:
        raise ModelingError("LEAN_CERTIFICATE_INVALID:step_eval_plan_mismatch")
    rows = step_eval.operators or ()
    if rows or applied.plan.edits:
        hoist_sites = _hoisted_sites(scenario, applied)
        elided_sites = _elided_d2h_sites(scenario, applied)
        row_meta = {(row.occurrence.replica, row.occurrence.op_id): (row.shape, row.family) for row in rows}
        applied_ranks, applied_work, _ = _applied_ssa_ranks(applied)
        for replica, nodes in applied_ranks:
            for node in nodes:
                site = (replica, node.op_id)
                if site in hoist_sites or site in elided_sites:
                    continue
                nw = applied_work.get(site)
                if site not in row_meta or row_meta[site] != (node_shape(node, nw), _node_family_label(node, nw)):
                    raise ModelingError(f"LEAN_CERTIFICATE_INVALID:step_eval_occurrence_mismatch:{node.op_id}")


def verify_plan_logical(
    scenario: ResolvedScenario, applied: AppliedPlan, *, step_eval: StepEvaluation | None = None,
    wall_ns: int | None = None, dual_certificate: DualBoundCertificate | None = None,
    dual_program: ResourceChoiceProgram | None = None, event_dag: EventDagSpec | None = None,
    baseline_u_ns: int | None = None, baseline_m_ns: int | None = None, framework_ns: int | None = None,
    dsl_ns: int | None = None, region_summaries: Iterable[FusedRegionSummary] = (), scope: _Scope = "full",
    baseline_eval: StepEvaluation | None = None, baseline_work: Mapping[int, _WorkTotals] | None = None,
    service_replay: _ServiceReplay | None = None, primitive_table: PrimitiveTable | None = None,
    rate_mode: str = "engine_ceiling", catalog_memo: CatalogReplayMemo | None = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
) -> VerificationReceipt:
    """Single pure SSA ``LogicalOpNode`` verification engine across structural and replay gates."""
    if scope not in {"archetype", "full"}:
        raise ModelingError(f"rewrite_verification_scope_invalid:{scope}")
    replay_wall_ns = round(step_eval.span_ms * NS_PER_MS) if step_eval is not None else None
    wall_mismatch = False
    if scope == "full":
        if replay_wall_ns is not None:
            if wall_ns is not None and wall_ns != replay_wall_ns:
                wall_mismatch = True
            else:
                wall_ns = replay_wall_ns
    elif wall_ns is None and replay_wall_ns is not None:
        wall_ns = replay_wall_ns

    region_summaries = tuple(region_summaries)
    gates = [
        _capture("convexity_and_acyclicity", _structure, scenario, applied),
        _capture("multi_pool_capacity_and_c11", _capacity_checks, scenario, applied, step_eval),
    ]
    coverage, reasons = _native_preflight(scenario, applied, step_eval)
    name = "stream_core_budget_and_overlap"
    overlap = None
    try:
        overlap, defect = _core_and_overlap(scenario, applied, step_eval)
        reason, _, detail = defect.partition(":")
        gates.append(GateReceipt(name, not defect, reason, detail))
    except ModelingError as error:
        reason, _, detail = str(error).partition(":")
        gates.append(GateReceipt(name, False, reason, detail))
    eff_memo = {} if catalog_memo is None else catalog_memo
    gates.append(_capture(
        "work_conservation_and_ledgers", _conservation,
        scenario, applied, region_summaries, step_eval, baseline_eval, baseline_work,
        service_replay, scope=scope, catalog_memo=eff_memo,
    ))
    l_star = regression = None
    if scope == "full":
        name = "lean_bound_and_monotonicity"
        try:
            if step_eval is None:
                raise ModelingError("LEAN_CERTIFICATE_INVALID:missing_step_eval")
            _verify_step_eval_binding(scenario, applied, step_eval)
            if wall_mismatch:
                raise ModelingError("LEAN_CERTIFICATE_INVALID:wall_ns_step_eval_mismatch")
            if region_summaries and not gates[-1].passed:
                raise ModelingError("LEAN_CERTIFICATE_INVALID:certificate_unbound_to_scenario")
            verify_occurrence_transport_bounds(step_eval)
            l_star = _bound(
                scenario, applied, region_summaries, primitive_table, rate_mode,
                dual_certificate, dual_program, event_dag, wall_ns,
                baseline_u_ns, baseline_m_ns, framework_ns, dsl_ns,
                catalog_memo=eff_memo, dual_track_bounds=dual_track_bounds,
            )
            gates.append(GateReceipt(name, True))
        except SoundnessInversionError:
            raise
        except ModelingError as error:
            text = (
                "LEAN_CERTIFICATE_INVALID:certificate_unbound_to_scenario"
                if str(error).startswith("LEDGER_RECONCILIATION_ERROR:unbound_region_summary") else str(error)
            )
            reason, _, detail = text.partition(":")
            gates.append(GateReceipt(name, False, reason, detail))
        if baseline_m_ns is not None and baseline_u_ns is not None and baseline_m_ns > baseline_u_ns + SHIPPING_REGRESSION_TOLERANCE_NS:
            regression = ShippingRegression(
                baseline_m_ns - baseline_u_ns, baseline_u_ns=baseline_u_ns, baseline_m_ns=baseline_m_ns,
            )
    return VerificationReceipt(
        applied.plan_sha256, scenario.scenario_sha256, scope, tuple(gates), wall_ns, l_star,
        overlap, coverage, reasons, regression,
    )


def verify_plan(
    scenario: ResolvedScenario, applied: AppliedPlan, *, step_eval: StepEvaluation | None = None,
    wall_ns: int | None = None, dual_certificate: DualBoundCertificate | None = None,
    dual_program: ResourceChoiceProgram | None = None, event_dag: EventDagSpec | None = None,
    baseline_u_ns: int | None = None, baseline_m_ns: int | None = None, framework_ns: int | None = None,
    dsl_ns: int | None = None, region_summaries: Iterable[FusedRegionSummary] = (), scope: _Scope = "full",
    baseline_eval: StepEvaluation | None = None, baseline_work: Mapping[int, _WorkTotals] | None = None,
    service_replay: _ServiceReplay | None = None, primitive_table: PrimitiveTable | None = None,
    rate_mode: str = "engine_ceiling", catalog_memo: CatalogReplayMemo | None = None,
    dual_track_bounds: DualTrackBoundSummary | None = None,
) -> VerificationReceipt:
    """# TEMP_B2_TO_B4_BRIDGE: delegate ``verify_plan`` to single pure SSA ``verify_plan_logical``."""
    return verify_plan_logical(
        scenario, applied, step_eval=step_eval, wall_ns=wall_ns, dual_certificate=dual_certificate,
        dual_program=dual_program, event_dag=event_dag, baseline_u_ns=baseline_u_ns,
        baseline_m_ns=baseline_m_ns, framework_ns=framework_ns, dsl_ns=dsl_ns,
        region_summaries=region_summaries, scope=scope, baseline_eval=baseline_eval,
        baseline_work=baseline_work, service_replay=service_replay, primitive_table=primitive_table,
        rate_mode=rate_mode, catalog_memo=catalog_memo, dual_track_bounds=dual_track_bounds,
    )


__all__ = (
    "FAKE_OVERLAP_THRESHOLD_PCT", "SHIPPING_REGRESSION_TOLERANCE_NS",
    "ACCEL_MAX_R", "ACCEL_MAX_U", "ACCEL_MAX_T", "ACCEL_MAX_L", "SoundnessInversionError",
    "AlgebraicTrait", "OpTraitInfo", "CatalogReplayMemo", "GateReceipt", "RegressionCulprit",
    "ShippingRegression", "VerificationReceipt", "classify_node_traits_logical", "classify_op_traits",
    "compute_overlap_pct", "resolve_catalog_recipe_logical", "resolve_catalog_recipe",
    "verify_occurrence_transport_bounds", "verify_plan_logical", "verify_plan",
)
