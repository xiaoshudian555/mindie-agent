# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""AttnRes and sequence-parallel planning and communication boundaries.

[Role] Validate the source-selected sequence-parallel declaration, retain the
  local/global token split, and emit ordinary allgather, reduce-scatter and
  view records for the existing graph/engine path.
[Invariants] A plan is immutable and is never rescaled after graph construction.
  The explicit source branch keeps valid query rows separate from physical
  graph/SP padding. Allgather output is sliced to the incoming positions rows
  before attention; reduce-scatter pads its output back to TP. AllToAll forced
  routing executes padded rows. Expert counts stay cohort-global, not /TP.
[Timeouts & Locks] Pure bounded validation and record construction; no I/O.
[Side-Effect Policy] No engine, topology, runtime or global mutation.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeGuard

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog import implementation_evidence as evidence
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import AxisName, DTypeFlops, SymbolName
from mindie_agent.sim.ir.graph_rewriter import (
    PortRef,
    build_def_use_index,
    replace_subgraph_nodes,
)
from mindie_agent.sim.ir.leaf_specs import sequence_right_pad_work
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    CollectiveKind,
    OpPortContract,
    OpShardingContract,
    PortBindingRecord,
    SequenceParallelDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    EMPTY_LOGICAL_OP_ATTRIBUTES,
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    Mc2MatrixDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics, LinearSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import (
    AxisPartition,
    ParallelSpec,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
)
from mindie_agent.sim.schema.workload import RequestView

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.execution.rank_ledger import RankLedger

__all__ = (
    "DECLARATION", "IMPLEMENTATION", "SOURCE_METADATA", "SequenceParallelPlan",
    "allgather", "allgather_logical", "attention_input", "attention_input_logical",
    "close_output", "close_output_logical", "emit_mc2_mask_pad", "emit_mc2_mask_pad_logical",
    "emit_reduce_scatter_pad", "emit_reduce_scatter_pad_logical", "input_shard",
    "input_shard_logical", "mmrs_eligible", "output_trim", "output_trim_logical",
    "reduce_scatter", "reduce_scatter_logical", "select", "sequence_parallel_enabled",
)

IMPLEMENTATION = "stack_sequence_parallel"
_VALID_SP_SCOPES = frozenset({"off", "stage_entry_all_layers", "moe_flashcomm1_only"})
_VALID_SP_PAD_PROVIDERS = frozenset({"none", "constant_pad_nd", "cat_zeros"})
_OPTIONAL_DECLARATION_KEYS = frozenset({
    "sp_scope", "sp_pad_provider", "capture_bucket_rows", "mc2_active_mask_active",
    "mmrs_fused", "allow_draft_scope", "rejects_sp_with_pp", "dense_sp_model_gated",
})
_MMRS_ALLOWED_TP = frozenset({2, 4, 8})
_MMRS_CANONICAL_DTYPES = MappingProxyType({"bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16"})
_MMRS_ALLOWED_DTYPES = frozenset(_MMRS_CANONICAL_DTYPES)
_MMRS_K_MIN = 256
_MMRS_K_MAX_EXCLUSIVE = 65535
_MMRS_PRODUCER_FAMILIES = frozenset({
    "gemm", "projection", "output_projection", "o_projection", "down_projection",
    "gate_up_projection", "gate_projection", "qkv_projection", "index_projection",
    "router", "logits", "vision_projector",
})
_MC2_MASK_CAST_COUNT = 3
_EAGER_GRAPH_MODES = frozenset({"none", "off", "eager", "disabled"})
_MMRS_INTERNAL_CHUNKS = 1
_MMRS_REQUIRED_DIMS = 3
_MMRS_REQUIRED_RATES = ("hbm", "l2", "mte1", "mte2_aic", "mte2_aiv", "mte3", "fixpipe", "vector")
_ARCH22_PRESET = "npu_arch_2201"
_ARCH35_PRESET = "npu_arch_3510"

#: Exact selected source declaration. Unknown or unsupported options are errors,
#: not silently ignored alternatives.
DECLARATION = MappingProxyType({
    "implementation": IMPLEMENTATION, "enable_expert_parallel": True, "padding": "none",
    "attention_output": "separate_reduce_scatter", "shard_materialization": "view",
    "shared_expert_layout": "tp_sharded",
})

@dataclass(frozen=True, slots=True)
class _SequenceSourceLocation:
    repository: str
    path: str
    revision: str = ""
    sha256: str = ""
    symbol: str = ""
    scope: str = ""

    def to_dict(self) -> JsonObject:
        fields: JsonObject = {"repository": self.repository}
        if self.revision:
            fields["revision"] = self.revision
        fields["path"] = self.path
        for name, value in (("sha256", self.sha256), ("symbol", self.symbol), ("scope", self.scope)):
            if value:
                fields[name] = value
        return fields


@dataclass(frozen=True, slots=True)
class _SequenceSource:
    name: str
    value: str | _SequenceSourceLocation

    def wire_value(self) -> JsonValue:
        return self.value.to_dict() if isinstance(self.value, _SequenceSourceLocation) else self.value


#: Provenance is mechanism-level and contains no occurrence identity.
_SOURCE_FIELDS = (
    _SequenceSource("source_implementation", IMPLEMENTATION),
    _SequenceSource("source_repository", evidence.ASCEND_CALLER_UPSTREAM.reference),
    _SequenceSource("source_file", evidence.SOURCE_MODELS_COMMON_OPS_SEQUENCE_PARALLEL_PY.reference),
    _SequenceSource("source_manifest", evidence.SOURCE_MINDIE_SIM_STACKS_MANIFEST_JSON.reference),
)
SOURCE_METADATA = tuple((entry.name, entry.wire_value()) for entry in _SOURCE_FIELDS)

_PADDING_SOURCE_FIELDS = (
    _SequenceSource("attention_row_source", _SequenceSourceLocation(
        repository=evidence.ASCEND_CALLER_UPSTREAM.reference,
        path=evidence.SOURCE_MODELS_COMMON_OPS_SEQUENCE_PARALLEL_PY.reference,
        scope="allgather_slice_to_positions_then_attention_then_sp_reduce_scatter",
    )),
    _SequenceSource("padding_helper_source", _SequenceSourceLocation(
        repository=evidence.ENGINE_CALLER_UPSTREAM.reference,
        revision="6e448d0ea9bf3d88d898b65449ca6dc2aec170ac",
        path=evidence.SOURCE_MODELS_COMMON_OPS_SEQUENCE_PARALLEL_PY_CALLER.reference,
        sha256="699fde98360fc8d604055e2987d93108ee489e87cc5563949d2a3dcd838eb8bd",
    )),
    _SequenceSource("padded_router_source", _SequenceSourceLocation(
        repository=evidence.ASCEND_CALLER_UPSTREAM.reference,
        revision="ae923905948f360f4b7ab06df52d0789a0c9316e",
        path=evidence.SOURCE_OPS_FUSED_MOE_TOKEN_DISPATCHER_PY.reference,
        sha256="86d316b1daa1b5cd633b9e74717b883eb562c4318c047a9e7110d620accee06c",
        symbol="TokenDispatcherWithAll2AllV._preprocess",
        scope="mc2_mask_gating_or_padded_rows_by_active_plan",
    )),
)

_ASSUMPTIONS = (
    "source branch: PP==1 and enable_expert_parallel and TP>1; no prefill/decode conditional",
    "no padding: tokens equal sum(q_len), nonempty q_len positive, aggregate tokens divisible by TP",
    "an idle DP replica may have no local rows while its EP cohort still has expert work",
    "the incoming sequence-parallel tensor is already TP-sharded; source_partitions=1",
    "the input shard is a declared view; no pinned primitive sp_shard payload is modeled",
    "attention consumes incoming positions rows after allgather slice; reduce-scatter repads to TP",
    "dense MLP gathers local rows, runs full-token TP matrices, then reduce-scatters",
    "MoE router and latent transforms consume local rows; expert routing uses cohort_tokens",
    "MoE expert counts remain cohort-global and are not divided by TP",
    "AttnRes and normalization consume local rows",
    "the final/source-stage close-output allgather supplies full rows; no second allreduce plus reduce-scatter",
    "shared TP-sharded experts explicitly gather full rows and reduce-scatter local outputs; factory dispatch is not inferred",
)


_NO_TP_VALID_ROWS: tuple[()] = ()


@dataclass(frozen=True, slots=True)
class SequenceParallelPlan:
    """One validated source branch for this DP replica's iteration rows."""

    implementation: str
    tokens_global: int
    tokens_local: int
    cohort_tokens: int
    source_partitions: int
    tp: int
    ep: int
    dp: int
    phases: tuple[str, ...]
    source: tuple[_SequenceSource, ...]
    assumptions: tuple[str, ...]
    padding: str = "none"
    input_rows: int = 0
    valid_global: int = 0
    valid_per_tp: tuple[int, ...] = _NO_TP_VALID_ROWS
    valid_cohort_tokens: int = 0
    sp_scope: str = "stage_entry_all_layers"
    sp_pad_provider: str = "constant_pad_nd"
    capture_bucket_rows: int = 0
    mc2_active_mask_active: bool = False
    mmrs_fused: bool = False
    pp: int = 1
    eager_execution: bool = False
    pcp: int = 1

    @property
    def physical_global(self) -> int:
        return self.tokens_global

    @property
    def stage_entry_active(self) -> bool:
        """True only when stage-entry TP shard + full-layer SP is active (not ``moe_flashcomm1_only``)."""
        return self.sp_scope == "stage_entry_all_layers"

    @property
    def applies_to_attention(self) -> bool:
        """True only when attention consumes SP-gathered/scattered activations."""
        return self.sp_scope == "stage_entry_all_layers"

    @property
    def applies_to_dense_ffn(self) -> bool:
        """True only when dense FFN participates in stage-wide sequence parallelism."""
        return self.sp_scope == "stage_entry_all_layers"

    @property
    def applies_to_moe(self) -> bool:
        """True for both stage-wide SP and MoE-only FlashComm1 SP."""
        return self.sp_scope in {"stage_entry_all_layers", "moe_flashcomm1_only"}

    def reduce_scatter_pad_rows(self, global_input_rows: int) -> int:
        """Exact G1 per-occurrence SP padding law for a global-input ``sp_reduce_scatter``."""
        if self.sp_scope == "off" or self.tp <= 1 or global_input_rows <= 0:
            return 0
        rem = int(global_input_rows) % self.tp
        return 0 if rem == 0 else self.tp - rem

    def derive_collective_reshard(
        self,
        collective: str,
        rows: int,
        hidden: int,
        elem_bytes: int | float,
        *,
        remote_slice_shape: tuple[int, ...] | None = None,
        peer_slices: Sequence[int] | None = None,
        op_id: str = "",
    ) -> ReshardAction:
        """Single-source ShardingIR derivation for one SP collective occurrence."""
        shape = (max(0, int(rows)), max(0, int(hidden)))
        if self.tp <= 1 or rows <= 0 or hidden <= 0 or float(elem_bytes) <= 0.0:
            return ReshardAction("none", "replicated", 1, 0, False, "sp_noop", op_id=op_id)
        if collective == "allgather":
            src = TensorShardingSpec("sp_activation", shape, (AxisPartition("seq", "tp", self.tp, dim=Slot.of(0)),))
            dst = TensorShardingSpec("sp_activation", shape, (AxisPartition("seq", "replicated", 1, dim=Slot.of(0)),))
        elif collective == "reduce_scatter":
            src = TensorShardingSpec("sp_activation", shape, (AxisPartition("hidden", "tp", self.tp, is_partial_sum=True),))
            dst = TensorShardingSpec("sp_activation", shape, (AxisPartition("seq", "tp", self.tp, dim=Slot.of(0)),))
        elif collective == "allreduce":
            src = TensorShardingSpec("sp_activation", shape, (AxisPartition("hidden", "tp", self.tp, is_partial_sum=True),))
            dst = TensorShardingSpec("sp_activation", shape, (AxisPartition("hidden", "replicated", 1),))
        else:
            raise ModelingError(f"sequence_parallel_unknown_collective:{collective!r}")
        return derive_reshard(
            src, dst,
            elem_bytes=Slot.of(elem_bytes) if elem_bytes is not None else Slot(),
            remote_slice_shape=Slot.of(remote_slice_shape) if remote_slice_shape is not None else Slot(),
            peer_slices=Slot.of(peer_slices) if peer_slices is not None else Slot(),
            op_id=op_id,
        )

    def directional_remote_link_bytes(self, collective: str, rows: int, hidden: int, elem_bytes: int | float) -> int:
        """Exact directional remote link bytes per rank (strictly 0 when ``tp == 1``)."""
        return self.derive_collective_reshard(collective, rows, hidden, elem_bytes).directional_bytes_per_rank

    def ffn_tokens(self, layer: LayerPlan) -> int:
        """Dense TP matrices need full rows; routed MoE consumes local rows."""
        if layer.ffn == "dense":
            return self.tokens_global
        if layer.ffn == "moe":
            return self.tokens_local
        raise ModelingError(f"sequence_parallel_ffn_kind_unsupported:{layer.ffn}")

    @property
    def attention_tokens(self) -> int:
        # positions.shape[0] belongs to the incoming graph tensor. SP padding
        # does not expand it; any separately declared graph bucket still does.
        return self.input_rows

    @property
    def attn_res_tokens(self) -> int:
        return self.tokens_local

    @property
    def normalize_tokens(self) -> int:
        return self.tokens_local

    @property
    def router_tokens(self) -> int:
        return self.tokens_local

    def to_dict(self) -> JsonObject:
        return {
            "implementation": self.implementation, "padding": self.padding, "sp_scope": self.sp_scope,
            "stage_entry_active": self.stage_entry_active, "applies_to_attention": self.applies_to_attention,
            "applies_to_dense_ffn": self.applies_to_dense_ffn, "applies_to_moe": self.applies_to_moe,
            "sp_pad_provider": self.sp_pad_provider, "capture_bucket_rows": self.capture_bucket_rows,
            "mc2_active_mask_active": self.mc2_active_mask_active, "mmrs_fused": self.mmrs_fused, "pp": self.pp,
            "input_rows": self.input_rows, "valid_global": self.valid_global,
            "physical_global": self.physical_global, "attention_tokens": self.attention_tokens,
            "valid_per_tp": list(self.valid_per_tp), "router_padding_policy": "execute_padded_rows",
            "tokens_global": self.tokens_global, "tokens_local": self.tokens_local,
            "cohort_tokens": self.cohort_tokens, "valid_cohort_tokens": self.valid_cohort_tokens,
            "source_partitions": self.source_partitions, "tp": self.tp, "ep": self.ep, "dp": self.dp,
            "phases": list(self.phases), "source": {e.name: e.wire_value() for e in self.source},
            "assumptions": list(self.assumptions),
        }


def _json_mapping(value: JsonValue | Mapping[str, JsonValue] | None) -> TypeGuard[Mapping[str, JsonValue]]:
    return isinstance(value, Mapping)


def _kernels(runtime: Software | Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    raw = runtime.get("kernels", {}) if isinstance(runtime, Mapping) else runtime.kernels
    if not _json_mapping(raw):
        raise ModelingError("sequence_parallel_runtime_kernels_invalid")
    return raw


def _positive_int(value: int, reason: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ModelingError(f"{reason}:{value!r}")
    return value


def _parallel(runtime: Software | Mapping[str, JsonValue]) -> ParallelSpec:
    if not isinstance(runtime, Mapping):
        return runtime.parallel
    raw = runtime.get("parallel")
    if not _json_mapping(raw):
        raise ModelingError("sequence_parallel_runtime_parallel_invalid")
    return ParallelSpec.from_mapping(raw)


def _tuple_names(value: Iterable[str], reason: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise ModelingError(f"{reason}:{value!r}")
    result = tuple(value)
    if any(not isinstance(item, str) or not item for item in result):
        raise ModelingError(f"{reason}:{value!r}")
    return result


def _validate_declaration(raw: JsonValue, *, has_moe_layers: bool = True) -> Mapping[str, JsonValue]:
    if not _json_mapping(raw):
        raise ModelingError("sequence_parallel_declaration_must_be_mapping")
    if unknown := (set(raw) - set(DECLARATION) - _OPTIONAL_DECLARATION_KEYS):
        raise ModelingError("sequence_parallel_declaration_unknown:" + ",".join(sorted(unknown)))
    if missing := (set(DECLARATION) - set(raw)):
        raise ModelingError("sequence_parallel_declaration_missing:" + ",".join(sorted(missing)))
    for key, expected in DECLARATION.items():
        actual = raw[key]
        if key == "enable_expert_parallel":
            if (has_moe_layers and actual is not True) or not isinstance(actual, bool):
                raise ModelingError(f"sequence_parallel_option_unsupported:{key}={actual!r}")
        elif key == "implementation" and actual == IMPLEMENTATION or key == "padding" and actual in {"none", "right_to_tp"}:
            continue
        elif actual != expected:
            raise ModelingError(f"sequence_parallel_option_unsupported:{key}={actual!r}")
    if "sp_scope" in raw and str(raw["sp_scope"]) not in _VALID_SP_SCOPES:
        raise ModelingError(f"sequence_parallel_option_unsupported:sp_scope={raw['sp_scope']!r}")
    if "sp_pad_provider" in raw and str(raw["sp_pad_provider"]) not in _VALID_SP_PAD_PROVIDERS:
        raise ModelingError(f"sequence_parallel_option_unsupported:sp_pad_provider={raw['sp_pad_provider']!r}")
    return raw


def _validate_views(views: Iterable[RequestView], tokens: int, *, padding: str = "none", pcp: int = 1) -> tuple[RequestView, ...]:
    try:
        values = tuple(views)
    except TypeError as exc:
        raise ModelingError("sequence_parallel_views_must_be_iterable") from exc
    padded, logical = [], []
    for view in values:
        q_len = view.q_len
        pcp_idle_peer = (
            pcp > 1 and padding == "right_to_tp" and type(q_len) is int
            and q_len == 0 and int(view.global_q_len or 0) > 0
        )
        if not pcp_idle_peer and (type(q_len) is not int or q_len <= 0):
            raise ModelingError(f"sequence_parallel_requires_positive_q_len:{q_len!r}")
        if view.padding:
            if padding != "right_to_tp":
                raise ModelingError("sequence_parallel_no_padding_domain")
            padded.append(view)
            continue
        logical.append(view)
        if padding == "none":
            for name, count in (("draft_proposal_tokens", view.draft_proposal_tokens), ("draft_accepted_tokens", view.draft_accepted_tokens)):
                if count:
                    raise ModelingError(f"sequence_parallel_speculative_field_unsupported:{name}")
            if view.draft_advanced_tokens not in (0, 1):
                raise ModelingError("sequence_parallel_speculative_field_unsupported:draft_advanced_tokens")
    logical_total, physical_total = sum(v.q_len for v in logical), sum(v.q_len for v in padded)
    total = physical_total + logical_total if padded else logical_total
    if padding == "none" and padded:
        raise ModelingError("sequence_parallel_no_padding_domain")
    if tokens < total or (padding == "none" and tokens != total):
        raise ModelingError(f"sequence_parallel_tokens_must_equal_sum_q_len:{tokens}!={total}")
    return values


def _validate_model(model: ModelSpec, *, padding: str = "none", allow_draft_scope: bool = True) -> None:
    plans = tuple(model.layer_plans)
    if not plans:
        raise ModelingError("sequence_parallel_requires_attn_residual_layer_plans")
    allowed_scopes = {"body", "draft"} if allow_draft_scope else {"body"}
    if any(layer.scope not in allowed_scopes for layer in plans):
        raise ModelingError("sequence_parallel_requires_body_scope")
    if padding == "none" and any(int(layer.residual_block_size) <= 0 for layer in plans):
        raise ModelingError("sequence_parallel_requires_source_attn_residual_block_size")
    if padding == "none" and any(bool(layer.hyper_connections) or int(layer.hc_mult or 0) > 0 for layer in plans):
        raise ModelingError("sequence_parallel_hyperconnections_unsupported")


def sequence_parallel_enabled(metadata: Mapping[str, JsonValue] | None, tp: int) -> bool:
    """One source capability decision for the declared SP implementation."""
    decl = (metadata or {}).get("sequence_parallel")
    return isinstance(decl, Mapping) and str(decl.get("implementation", "")) == IMPLEMENTATION and int(tp) > 1


def mmrs_eligible(
    *, tp: int, dtype: str, has_bias: bool, k_dim: int, enable_mmrs_fusion: bool = False,
) -> bool:
    """Exact CANN ``MatmulReduceScatterV2`` eligibility predicate (G1 / D1 §2.1)."""
    return (
        bool(enable_mmrs_fusion) and int(tp) in _MMRS_ALLOWED_TP
        and str(dtype or "").strip().lower() in _MMRS_ALLOWED_DTYPES
        and not bool(has_bias) and _MMRS_K_MIN <= int(k_dim) < _MMRS_K_MAX_EXCLUSIVE
    )


def _is_eager_execution(
    runtime: Software | Mapping[str, JsonValue], values: tuple[RequestView, ...], *, capture_bucket_rows: int,
) -> bool:
    """Resolve whether this invocation runs eagerly rather than inside a captured graph."""
    if capture_bucket_rows > 0:
        return False
    if isinstance(runtime, Mapping):
        graph_mode = str(runtime.get("graph_mode", "")).strip().lower()
        capture_mode = str(runtime.get("graph_capture_mode", "")).strip().lower()
    else:
        graph_mode = str(runtime.graph_mode or "").strip().lower()
        capture_mode = str(runtime.graph_capture_mode or "").strip().lower()
    if graph_mode in _EAGER_GRAPH_MODES or capture_mode in _EAGER_GRAPH_MODES:
        return True
    if not isinstance(runtime, Mapping):
        if values:
            from mindie_agent.sim.prediction.graph import GraphPolicy

            _, scope = GraphPolicy().select(values, runtime)
            return scope == "none"
        has_buckets = bool(runtime.graph_buckets or runtime.graph_capture_keys or runtime.piecewise_capture_keys)
        return graph_mode == "auto" and not has_buckets
    if graph_mode == "auto":
        return not any(runtime.get(k) for k in ("graph_buckets", "graph_capture_keys", "piecewise_capture_keys"))
    return False


DENSE_SP_MODEL_TYPES: Final[frozenset[str]] = frozenset({"qwen3_5_text"})


def _explicit_flashcomm1(runtime: Software | Mapping[str, JsonValue]) -> bool:
    flag: JsonValue | None
    options: JsonValue | None
    if isinstance(runtime, Software):
        flag = declared_field(runtime.metadata, "enable_flashcomm1").value_or(False)
        options = declared_field(runtime.metadata, "stack_extra_config").value_or(False)
    else:
        if runtime.get("enable_flashcomm1"):
            return True
        declarations = runtime.get("metadata")
        if not _json_mapping(declarations):
            return False
        flag = declarations.get("enable_flashcomm1")
        options = declarations.get("stack_extra_config")
    return bool(flag or (_json_mapping(options) and options.get("enable_flashcomm1")))


def select(
    runtime: Software | Mapping[str, JsonValue], model: ModelSpec, views: Iterable[RequestView], *,
    tokens: int, global_tokens: int | None = None, rank_ledger: RankLedger | None = None,
    valid_global_tokens: int | None = None, allow_draft_scope: bool = True,
) -> SequenceParallelPlan | None:
    """Return the immutable plan, or ``None`` when no declaration is present.

    ``none`` retains the divisible-input contract. ``right_to_tp`` pads the
    physical input, including prior graph padding, while preserving valid
    views. Cross-DP totals must already include each replica's physical rows.
    """
    kernels = _kernels(runtime)
    if "sequence_parallel" not in kernels:
        return None
    has_moe_layers = any(layer.ffn == "moe" for layer in tuple(model.layer_plans))
    declaration = _validate_declaration(kernels["sequence_parallel"], has_moe_layers=has_moe_layers)
    padding = str(declaration["padding"])
    sp_scope = str(declaration.get("sp_scope", "stage_entry_all_layers"))
    if sp_scope == "off":
        return None
    parallel = _parallel(runtime)
    dense_flashcomm = parallel.ep == 1 and not has_moe_layers
    if dense_flashcomm:
        facts = dict(model.catalog_facts)
        model_type = facts.get("hf_model_type") or facts.get("model_type")
        explicit_fc1 = bool(kernels.get("enable_flashcomm1")) or _explicit_flashcomm1(runtime)
        stack_gated = bool(declaration.get("dense_sp_model_gated", False)) or (
            declaration.get("implementation") == "stack_sequence_parallel" and padding == "right_to_tp"
        )
        if explicit_fc1 and (not isinstance(model_type, str) or DENSE_SP_MODEL_TYPES.isdisjoint((model_type,)) or parallel.tp <= 1 or parallel.pp != 1):
            return None
        if stack_gated and isinstance(model_type, str) and (DENSE_SP_MODEL_TYPES.isdisjoint((model_type,)) or parallel.tp <= 1 or parallel.pp != 1):
            return None
    capture_bucket_rows = 0
    if "capture_bucket_rows" in declaration:
        raw_bucket = declaration["capture_bucket_rows"]
        if type(raw_bucket) is not int:
            raise ModelingError("sequence_parallel_invalid_capture_bucket_rows")
        capture_bucket_rows = raw_bucket
    mc2_active_mask_active = bool(declaration.get("mc2_active_mask_active", False))
    mmrs_fused = bool(declaration.get("mmrs_fused", False))
    effective_allow_draft = bool(declaration.get("allow_draft_scope", allow_draft_scope))
    if type(tokens) is not int or tokens < 0:
        raise ModelingError(f"sequence_parallel_requires_nonnegative_tokens:{tokens!r}")
    values = _validate_views(views, tokens, padding=padding, pcp=int(parallel.pcp))
    eager_execution = _is_eager_execution(runtime, values, capture_bucket_rows=capture_bucket_rows)
    default_provider = (
        "none" if padding == "none"
        else ("cat_zeros" if (sp_scope == "moe_flashcomm1_only" or eager_execution) else "constant_pad_nd")
    )
    sp_pad_provider = str(declaration.get("sp_pad_provider", default_provider))
    valid = sum(view.q_len for view in values if not view.padding)
    input_rows = max(tokens, capture_bucket_rows) if capture_bucket_rows > 0 else tokens
    tokens = input_rows
    pp, cp, pcp = int(parallel.pp), int(parallel.cp), int(parallel.pcp)
    tp, ep, dp = int(parallel.tp), int(parallel.ep), int(parallel.dp)
    if pp < 1:
        raise ModelingError(f"sequence_parallel_requires_pp1:{pp}")
    if pp > 1 and bool(declaration.get("rejects_sp_with_pp", False)):
        raise ModelingError(f"sequence_parallel_pp_gt_1_unsupported:{pp}")
    if padding == "none" and cp != 1:
        raise ModelingError(f"sequence_parallel_requires_cp1:{cp}")
    if pcp < 1:
        raise ModelingError(f"sequence_parallel_requires_pcp1:{pcp}")
    if tp <= 1:
        raise ModelingError(f"sequence_parallel_requires_tp_gt_1:{tp}")
    if not dense_flashcomm and (ep < tp or ep % tp):
        raise ModelingError(f"sequence_parallel_requires_ep_ge_tp_and_divisible:{ep}:{tp}")
    _validate_model(model, padding=padding, allow_draft_scope=effective_allow_draft)
    if padding == "right_to_tp":
        tokens += (-tokens) % tp
    if tokens % tp:
        raise ModelingError(f"sequence_parallel_requires_tokens_divisible_by_tp:{tokens}%{tp}")
    local = tokens // tp
    if rank_ledger is not None:
        cohort = rank_ledger.physical
    elif ep > tp:
        if global_tokens is None:
            if padding == "right_to_tp" and dp == 1:
                pcp_in_ep = min(pcp, max(1, ep // tp)) if parallel.ep_spans_pcp else 1
                global_tokens = tokens * pcp_in_ep if any(v.phase == "prefill" for v in values) else tokens
            else:
                raise ModelingError("sequence_parallel_cross_dp_requires_complete_cohort_tokens")
        cohort = _positive_int(global_tokens, "sequence_parallel_global_tokens_invalid")
        if padding == "right_to_tp":
            cohort = max(cohort, tokens)
            cohort += (-cohort) % tp
        if cohort < tokens:
            raise ModelingError(f"sequence_parallel_cohort_tokens_below_local_full:{cohort}<{tokens}")
        if cohort % tp:
            raise ModelingError(f"sequence_parallel_cohort_tokens_not_divisible_by_tp:{cohort}%{tp}")
    else:
        cohort = tokens
        if not cohort:
            raise ModelingError("sequence_parallel_requires_nonempty_ep_cohort")
        if (global_tokens is not None and global_tokens != tokens
                and not (padding == "right_to_tp" and global_tokens in {input_rows, valid})
                and not (dp > 1 and global_tokens >= tokens)):
            raise ModelingError(f"sequence_parallel_global_tokens_outside_ep_cohort:{global_tokens}!={tokens}")
    if rank_ledger is not None:
        valid_cohort = int(sum(rank_ledger.valid))
    elif ep <= tp:
        valid_cohort = valid
    elif valid_global_tokens is not None:
        valid_cohort = min(cohort, max(0, int(valid_global_tokens)))
    elif padding == "right_to_tp":
        if dp == 1:
            pcp_in_ep = min(pcp, max(1, ep // tp)) if parallel.ep_spans_pcp else 1
            valid_cohort = valid * pcp_in_ep if any(v.phase == "prefill" for v in values) else valid
        elif tokens > 0:
            valid_cohort = min(cohort, valid * max(1, cohort // tokens))
        else:
            valid_cohort = cohort
    else:
        valid_cohort = cohort
    phases = tuple(sorted({str(view.phase) for view in values}))
    return SequenceParallelPlan(
        implementation=IMPLEMENTATION, tokens_global=tokens, tokens_local=local, cohort_tokens=cohort,
        source_partitions=1, tp=tp, ep=ep, dp=dp, phases=phases,
        source=_SOURCE_FIELDS + (_PADDING_SOURCE_FIELDS if padding == "right_to_tp" else ()),
        assumptions=(_ASSUMPTIONS if padding == "none" else tuple(
            item for item in _ASSUMPTIONS if not item.startswith(("no padding:", "the input shard"))) + (
                "right-pad the incoming physical tensor to TP; shard is a view of that padded allocation",
                "AllToAll force-EPLB executes padded router rows; they are not valid request queries",
                "valid_per_tp is diagnostic and does not mask expert dispatch",
                "SP helper padding is local-source verified; captured helper binary identity is not established",
            )),
        padding=padding, input_rows=input_rows, valid_global=valid,
        valid_per_tp=tuple(max(0, min(local, valid - rank * local)) for rank in range(tp)),
        valid_cohort_tokens=valid_cohort, sp_scope=sp_scope, sp_pad_provider=sp_pad_provider,
        capture_bucket_rows=capture_bucket_rows, mc2_active_mask_active=mc2_active_mask_active,
        mmrs_fused=mmrs_fused, pp=pp, eager_execution=eager_execution, pcp=pcp,
    )


def _shape(plan: SequenceParallelPlan, width: int, *, row_multiplier: int = 1, channel_multiplier: int = 1) -> tuple[int, int, int]:
    width = _positive_int(width, "sequence_parallel_width_invalid")
    rows = _positive_int(row_multiplier, "sequence_parallel_row_multiplier_invalid")
    if not isinstance(channel_multiplier, int) or isinstance(channel_multiplier, bool) or channel_multiplier <= 0:
        raise ModelingError(f"sequence_parallel_channel_multiplier_invalid:{channel_multiplier!r}")
    global_rows = plan.tokens_global * rows
    if global_rows % plan.tp:
        raise ModelingError(f"sequence_parallel_multiplied_rows_not_divisible_by_tp:{global_rows}%{plan.tp}")
    return global_rows // plan.tp, global_rows, width * channel_multiplier


_MX_BLOCK_GROUP = 32
_COMPOSITE_MX_PAYLOAD_BYTES: Mapping[str, float] = MappingProxyType({
    "mxfp8": 1.0, "mx_fp8": 1.0, "mxfp8_e4m3": 1.0, "mxfp4": 0.5, "mx_fp4": 0.5, "mxfp4_e2m1": 0.5,
})


def _collective_bytes(
    plan: SequenceParallelPlan, rows: int, width: int, dtype: str, *, collective: str, op_id: str = "",
) -> tuple[int, int]:
    """Return the leaf payload and directional transport bytes from the same reshard."""
    norm_dtype = str(dtype).strip().lower()
    mx_payload_eb = _COMPOSITE_MX_PAYLOAD_BYTES.get(norm_dtype)
    eb = mx_payload_eb if mx_payload_eb is not None else dtype_bytes(dtype)
    actions: tuple[ReshardAction, ...] = (plan.derive_collective_reshard(collective, rows, width, eb, op_id=op_id),)
    if mx_payload_eb is not None:
        actions += (plan.derive_collective_reshard(collective, rows, math.ceil(width / _MX_BLOCK_GROUP), 1, op_id=op_id),)
    return (sum((a.packed_bytes.value_or(0) for a in actions), 0), sum(a.directional_bytes_per_rank for a in actions))


def _logical_role(phase: str) -> LogicalRole:
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            return "decode"


def _tensor_spec(name: str, shape: tuple[int, ...], dtype: DTypeCode) -> TensorSpec:
    return TensorSpec(name, shape, dtype, int(round(math.prod(shape) * dtype_bytes(dtype.value))))


def _sp_sharding_contracts(
    plan: SequenceParallelPlan, *, input_shape: tuple[int, ...], output_shape: tuple[int, ...],
    collective: CollectiveKind | None = None, wire_bytes: float = 0.0, payload_bytes: int | None = None,
    materialization: str = "", native_kinds: tuple[str, ...] = (), aclnn_symbol: str = "",
    base_ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
) -> tuple[OpPortContract, OpShardingContract, OpExecutionContract]:
    axis = AxisName("tp")
    sequence = SequenceParallelDeclaration(
        enabled=True, axis=Slot.of(axis), degree=Slot.of(plan.tp),
        gathered=Slot.of(True) if collective == "allgather" else EMPTY_SLOT,
        reduce_scattered=Slot.of(True) if collective == "reduce_scatter" else EMPTY_SLOT,
    )
    sharding = OpShardingContract(sequence_parallel=Slot.of(sequence))
    if collective is not None:
        sharding = replace(
            sharding, collective=Slot.of(collective), group_axis=Slot.of(axis),
            comm_axis=Slot.of(AxisName("tp_sp")), comm_group_size=Slot.of(plan.tp),
            steps=Slot.of(plan.tp - 1), wire_bytes=Slot.of(wire_bytes),
        )
    ports = replace(
        base_ports, input_shape=Slot.of(input_shape), output_shape=Slot.of(output_shape),
        materialization=Slot.of(op_enums.parse_materialization(materialization)) if materialization else EMPTY_SLOT,
    )
    lowering = OpLoweringContract(
        native_kinds=tuple(SymbolName(name) for name in native_kinds),
        aclnn_symbol=Slot.of(SymbolName(aclnn_symbol)) if aclnn_symbol else EMPTY_SLOT,
    )
    memory = OpMemoryContract(api_bytes_per_rank=Slot.of(float(payload_bytes))) if payload_bytes is not None else OpMemoryContract()
    return ports, sharding, OpExecutionContract(lowering=lowering, memory=memory)


def _sp_node(
    op_id: str, kind: op_enums.KernelFamily, *, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, in_shape: tuple[int, ...], out_shape: tuple[int, ...],
    dtype: DTypeCode, ports: OpPortContract, sharding: OpShardingContract, execution: OpExecutionContract,
    attrs: LogicalOpAttributes = EMPTY_LOGICAL_OP_ATTRIBUTES,
    semantics: Slot[CollectiveSemantics | LinearSemantics] = EMPTY_SLOT,
    quant_role: op_enums.QuantRole | None = None, stream: str = "",
) -> LogicalOpNode:
    return LogicalOpNode(
        op_id, kind, layer, _logical_role(phase),
        (_tensor_spec("output", in_shape, dtype),), (_tensor_spec("output", out_shape, dtype),),
        deps, (), kind if quant_role is None else quant_role,
        semantics=semantics, input_producers=((0, deps[0], "output"),) if deps else (),
        logical_attrs=attrs, ports=ports, sharding=sharding, execution=execution,
        stage=stage, requests=requests, stream=stream,
    )


def input_shard_logical(
    *, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, width: int, dtype: str,
    row_multiplier: int = 1, channel_multiplier: int = 1, clone_aligned: bool = True,
) -> LogicalOpNode:
    """Emit pure SSA SP input shard (right-pad, eager aligned clone, or zero-copy view)."""
    local_rows, global_rows, width = _shape(plan, width, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier)
    deps = _tuple_names(deps, "sequence_parallel_input_shard_deps_invalid")
    if not deps:
        raise ModelingError("sequence_parallel_input_shard_requires_full_embedding_dependency")
    requests, dt, out_shape = _tuple_names(requests, "sequence_parallel_requests_invalid"), parse_dtype_code(str(dtype)), (local_rows, width)
    if plan.physical_global > plan.input_rows:
        in_shape = (plan.input_rows * row_multiplier, width)
        ports, sharding, execution = _sp_sharding_contracts(
            plan, input_shape=in_shape, output_shape=out_shape, materialization="right_padding_then_shard_view",
            native_kinds=("MemSet", "PadV3"), aclnn_symbol=cann_symbols.ConstantPadNd,
            base_ports=OpPortContract(target_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(out_shape), storage_shape=Slot.of((global_rows, width))))),
        )
        attrs = LogicalOpAttributes(elements=Slot.of(sequence_right_pad_work(in_shape[0], global_rows, width)), root_storage_shape=Slot.of((global_rows, width)))
        return _sp_node(op_id, "pad", deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, in_shape=in_shape, out_shape=out_shape, dtype=dt, ports=ports, sharding=sharding, execution=execution, attrs=attrs)
    in_shape = (global_rows, width)
    if clone_aligned and plan.padding == "right_to_tp" and plan.eager_execution and local_rows > 0:
        ports, sharding, execution = _sp_sharding_contracts(plan, input_shape=in_shape, output_shape=out_shape, materialization="aligned_clone", native_kinds=("Copy",))
        return _sp_node(op_id, "copy", deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, in_shape=in_shape, out_shape=out_shape, dtype=dt, ports=ports, sharding=sharding, execution=execution, attrs=LogicalOpAttributes(elements=Slot.of(local_rows * width)))
    ports, sharding, execution = _sp_sharding_contracts(
        plan, input_shape=in_shape, output_shape=out_shape, materialization="view",
        base_ports=OpPortContract(alias_of=Slot.of(NodeId(deps[0])), input_bindings=Slot.of((PortBindingRecord(NodeId(deps[0]), PortName("output")),))),
    )
    return _sp_node(op_id, "barrier", deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, in_shape=in_shape, out_shape=out_shape, dtype=dt, ports=ports, sharding=sharding, execution=execution, attrs=LogicalOpAttributes(barrier_role=Slot.of("sequence_parallel_view"), view=Slot.of(True)))


def output_trim_logical(
    *, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, width: int, dtype: str,
) -> LogicalOpNode:
    """Emit pure SSA view slicing gathered SP padding back to incoming tensor rows."""
    in_shape, out_shape = (plan.physical_global, width), (plan.input_rows, width)
    ports, sharding, execution = _sp_sharding_contracts(plan, input_shape=in_shape, output_shape=out_shape, materialization="view")
    return _sp_node(op_id, "barrier", deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, in_shape=in_shape, out_shape=out_shape, dtype=parse_dtype_code(str(dtype)), ports=ports, sharding=sharding, execution=execution, attrs=LogicalOpAttributes(view=Slot.of(True)))


def attention_input_logical(
    *, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, width: int, dtype: str,
) -> LogicalOpNode:
    """Emit pure SSA leading-row view aliasing the SP-gathered allocation for attention."""
    return output_trim_logical(plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, width=width, dtype=dtype)


def _sp_collective_logical(
    collective: Literal["allgather", "reduce_scatter"], *, plan: SequenceParallelPlan,
    op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    phase: str, width: int, dtype: str, row_multiplier: int, channel_multiplier: int,
) -> LogicalOpNode:
    if not plan.tokens_local:
        raise ModelingError("sequence_parallel_empty_replica_has_no_tp_collective")
    local_rows, global_rows, width = _shape(plan, width, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier)
    deps = _tuple_names(deps, f"sequence_parallel_{collective}_deps_invalid")
    requests = _tuple_names(requests, "sequence_parallel_requests_invalid")
    payload, wire = _collective_bytes(plan, global_rows, width, dtype, collective=collective, op_id=op_id)
    dt = parse_dtype_code(str(dtype))
    in_shape, out_shape = ((local_rows, width), (global_rows, width)) if collective == "allgather" else ((global_rows, width), (local_rows, width))
    ports, sharding, execution = _sp_sharding_contracts(plan, input_shape=in_shape, output_shape=out_shape, collective=collective, wire_bytes=float(wire), payload_bytes=payload)
    attrs = LogicalOpAttributes(group_axis=Slot.of(AxisName("tp")), world_size=Slot.of(plan.tp), dim=Slot.of(0), comm_dtype=Slot.of(dt))
    return _sp_node(op_id, collective, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, in_shape=in_shape, out_shape=out_shape, dtype=dt, ports=ports, sharding=sharding, execution=execution, attrs=attrs, semantics=Slot.of(CollectiveSemantics(collective_kind=collective, comm_domain="tp", ordered_group_ranks=())), quant_role="collective")


def allgather_logical(
    *, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, width: int, dtype: str, row_multiplier: int = 1, channel_multiplier: int = 1,
) -> LogicalOpNode:
    """Emit pure SSA TP allgather derived from forward ``TensorShardingSpec``."""
    return _sp_collective_logical("allgather", plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, width=width, dtype=dtype, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier)


def reduce_scatter_logical(
    *, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, width: int, dtype: str, row_multiplier: int = 1, channel_multiplier: int = 1,
) -> LogicalOpNode:
    """Emit pure SSA TP reduce-scatter derived from forward ``TensorShardingSpec``."""
    return _sp_collective_logical("reduce_scatter", plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, width=width, dtype=dtype, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier)


def emit_reduce_scatter_pad_logical(
    *, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, width: int, dtype: str,
    source_rows: int, target_rows: int | None = None, stream: str = "",
) -> LogicalOpNode | None:
    """Emit pure SSA G1 per-occurrence SP pad matching downstream ``reduce_scatter`` rows."""
    target_global, src_rows = int(target_rows) if target_rows is not None else int(plan.tokens_global), int(source_rows)
    if src_rows < 0 or src_rows > target_global:
        raise ModelingError(f"sequence_parallel_reduce_scatter_rows_outside_allocation:{src_rows}>{target_global}")
    pad_rows = max(0, target_global - src_rows) if plan.padding == "right_to_tp" else plan.reduce_scatter_pad_rows(src_rows)
    if pad_rows <= 0:
        return None
    padded_rows, is_cat_zeros = src_rows + pad_rows, plan.sp_pad_provider == "cat_zeros"
    in_shape, out_shape = (src_rows, int(width)), (padded_rows, int(width))
    ports, sharding, execution = _sp_sharding_contracts(
        plan, input_shape=in_shape, output_shape=out_shape,
        materialization="cat_zeros" if is_cat_zeros else "right_padding",
        native_kinds=("ZerosLike", "ConcatD") if is_cat_zeros else ("MemSet", "PadV3"),
        aclnn_symbol="" if is_cat_zeros else cann_symbols.ConstantPadNd,
    )
    return _sp_node(op_id, "pad", deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
                    in_shape=in_shape, out_shape=out_shape, dtype=parse_dtype_code(str(dtype)),
                    ports=ports, sharding=sharding, execution=execution,
                    attrs=LogicalOpAttributes(elements=Slot.of(pad_rows * int(width))), stream=stream)


def emit_mc2_mask_pad_logical(
    *, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, stream: str = "",
) -> LogicalOpNode | None:
    """Emit pure SSA G1 ``mc2_mask`` boolean pad (``3xCast + MemSet + PadV3``) when ``Q_bucket % T != 0``."""
    pad_rows = plan.reduce_scatter_pad_rows(plan.input_rows) if plan.mc2_active_mask_active else 0
    if pad_rows <= 0:
        return None
    padded_rows = int(plan.input_rows) + pad_rows
    in_shape, out_shape = (int(plan.input_rows),), (padded_rows,)
    ports, sharding, execution = _sp_sharding_contracts(
        plan, input_shape=in_shape, output_shape=out_shape,
        native_kinds=("Cast", "MemSet", "PadV3", "Cast", "Cast"),
    )
    return _sp_node(op_id, "pad", deps=deps, stage=stage, layer=layer, requests=requests, phase=phase,
                    in_shape=in_shape, out_shape=out_shape, dtype=DTypeCode.INT8,
                    ports=ports, sharding=sharding, execution=execution,
                    attrs=LogicalOpAttributes(elements=Slot.of(padded_rows * _MC2_MASK_CAST_COUNT)), stream=stream)


def _resolve_mmrs_ranks(
    machine: Hardware, plan: SequenceParallelPlan, tail: LogicalOpNode, *,
    replica: int | None, physical_rank: int | None, group_ranks: tuple[int, ...] | None,
) -> tuple[bool, tuple[int, ...] | None]:
    """Resolve physical TP group for MC2 MMRS, failing closed on ambiguous non-contiguous layouts."""
    die_ranks, tp = tuple(int(die.rank) for die in machine.dies), int(plan.tp)
    raw_group = group_ranks if group_ranks is not None else tail.sharding.group_ranks or None
    if raw_group is not None:
        return ((True, raw_group) if len(raw_group) == tp and len(set(raw_group)) == tp and set(raw_group) <= set(die_ranks)
                else (False, None))
    pcp, pp, stage = max(1, int(plan.pcp)), max(1, int(plan.pp)), int(tail.stage)
    width = tp * pcp
    replica_count = len(die_ranks) // (pp * width) if pp * width > 0 else 0
    stage_tp_groups = [
        grp for rep in range(replica_count) for copy_idx in range(pcp)
        if len(grp := die_ranks[(rep * pp + stage) * width + copy_idx * tp : (rep * pp + stage) * width + (copy_idx + 1) * tp]) == tp
    ]
    occ = tail.execution.lowering.occurrence
    raw_rank = physical_rank if physical_rank is not None else (occ.value.rank.value if occ.present and occ.value.rank.present else None)
    if raw_rank is not None:
        return next(((True, grp) for grp in stage_tp_groups if raw_rank in grp), (False, None))
    raw_replica = replica if replica is not None else (occ.value.replica.value if occ.present and occ.value.replica.present else None)
    if raw_replica is not None and pcp == 1:
        start = (raw_replica * pp + stage) * width
        return (True, die_ranks[start : start + tp]) if start >= 0 and start + tp <= len(die_ranks) else (False, None)
    if len(stage_tp_groups) == 1:
        return True, stage_tp_groups[0]
    if not stage_tp_groups:
        return False, None
    contiguous = all(set(grp) == set(range((rk // tp) * tp, (rk // tp) * tp + tp)) for grp in stage_tp_groups for rk in grp)
    return (True, None) if contiguous else (False, None)


def _node_matrix_dims(node: LogicalOpNode) -> tuple[int, int, int] | None:
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        return (geo.m, geo.n, geo.k) if geo.m > 0 and geo.n > 0 and geo.k > 0 else None
    if node.execution.matrix.present and node.execution.matrix.value.matrix_shape.present:
        shp = node.execution.matrix.value.matrix_shape.value
        if len(shp) >= _MMRS_REQUIRED_DIMS and shp[0] > 0 and shp[1] > 0 and shp[2] > 0:
            return int(shp[0]), int(shp[1]), int(shp[2])
    if node.logical_inputs and node.logical_outputs:
        in_s, out_s = node.logical_inputs[0].shape, node.logical_outputs[0].shape
        if len(in_s) >= 2 and len(out_s) >= 2:
            m_dim, k_dim, n_dim = math.prod(in_s[:-1]), int(in_s[-1]), int(out_s[-1])
            return (m_dim, n_dim, k_dim) if m_dim > 0 and n_dim > 0 and k_dim > 0 else None
    return None


def _build_executable_mmrs_logical(
    producer: LogicalOpNode, replacement: LogicalOpNode, tail: LogicalOpNode, *,
    plan: SequenceParallelPlan, dtype: str, machine: Hardware | None,
    replica: int | None = None, physical_rank: int | None = None,
    group_ranks: tuple[int, ...] | None = None,
) -> LogicalOpNode | None:
    """Build a pure SSA ``matmul_reduce_scatter`` node iff it has an executable matrix+collective plan."""
    if (
        producer.source_boundary or producer.semantic_kind not in _MMRS_PRODUCER_FAMILIES
        or producer.stage != tail.stage or (producer.stream or "") != (tail.stream or "")
        or producer.execution.lowering.matrix_groups.value_or(1) != 1
    ):
        return None
    dims = _node_matrix_dims(producer)
    if dims is None or dims[0] % plan.tp != 0:
        return None
    m_dim, n_dim, k_dim = dims
    semantics, quant = producer.semantics, producer.quant
    has_bias = semantics.present and isinstance(semantics.value, LinearSemantics) and semantics.value.has_bias
    prod_dt = producer.logical_outputs[0].dtype.value if producer.logical_outputs else dtype
    comp_dt = str(quant.compute_format.text_or("") or prod_dt or dtype).strip().lower()
    raw_dts = (
        comp_dt, str(quant.output_format.text_or("") or comp_dt).strip().lower(),
        quant.activation_format.value.value if quant.activation_format.present else comp_dt,
        str(quant.weight_format.text_or("") or comp_dt).strip().lower(),
        str(dtype).strip().lower() if dtype else comp_dt,
    )
    canon = tuple(_MMRS_CANONICAL_DTYPES.get(d) for d in raw_dts)
    comp_canon = canon[0]
    if comp_canon is None or any(dt != comp_canon for dt in canon[1:]):
        return None
    if not mmrs_eligible(tp=plan.tp, dtype=comp_canon, has_bias=has_bias, k_dim=k_dim, enable_mmrs_fusion=True):
        return None
    if machine is None or not machine.dies or not machine.links:
        return None
    die = machine.dies[0]
    die_rates = dict(die.rates or ())
    arch = die.compute_arch
    if (
        any(float(die_rates[r] if r in die_rates and die_rates[r] is not None else 0.0) <= 0.0 for r in _MMRS_REQUIRED_RATES)
        or arch is None or not arch.declared
        or (bool(arch.has_native_modes) and not arch.supports_native("matrix", comp_canon))
        or str(arch.preset or "").strip().lower() not in {_ARCH22_PRESET, _ARCH35_PRESET}
    ):
        return None
    ranks_ok, explicit_ranks = _resolve_mmrs_ranks(
        machine, plan, tail, replica=replica, physical_rank=physical_rank, group_ranks=group_ranks,
    )
    if not ranks_ok:
        return None
    transport = replace(
        replacement.execution.transport.value_or(TransportExecutionDeclaration()),
        mc2_contract=Slot.of(Mc2MatrixDeclaration(
            tokens_local=Slot.of(m_dim // plan.tp), internal_chunks=Slot.of(_MMRS_INTERNAL_CHUNKS),
            independent_buffers=Slot.of(True),
        )),
    )
    fusion = replace(
        replacement.execution.fusion, fused_members=(producer.op_id, tail.op_id),
        member_recipes=(producer.semantic_kind, tail.semantic_kind),
    )
    lowering = replace(
        replacement.execution.lowering, aclnn_symbol=Slot.of(SymbolName(cann_symbols.MatmulReduceScatterV2)),
        native_kinds=(SymbolName("MatmulReduceScatter"),),
    )
    dt_code, num_fmt = DTypeCode(comp_canon), op_enums.parse_numeric_format(comp_canon)
    fused_quant = replace(
        replacement.quant, compute_format=Slot.of(num_fmt), output_format=Slot.of(num_fmt),
        activation_format=Slot.of(dt_code), weight_format=Slot.of(num_fmt),
    )
    sharding = replace(replacement.sharding, group_ranks=explicit_ranks) if explicit_ranks is not None else replacement.sharding
    attrs = replace(replacement.logical_attrs, matrix_geometry=Slot.of(LogicalMatrixGeometry(m_dim, n_dim, k_dim)), comm_dtype=Slot.of(dt_code))
    return replace(
        replacement, semantic_kind="matmul_reduce_scatter", logical_inputs=producer.logical_inputs,
        logical_outputs=(_tensor_spec("output", (m_dim // plan.tp, n_dim), dt_code),),
        data_deps=producer.data_deps, control_deps=producer.control_deps, input_producers=producer.input_producers,
        semantics=semantics, logical_attrs=attrs, quant=fused_quant, sharding=sharding, stream=tail.stream,
        execution=replace(replacement.execution, lowering=lowering, transport=Slot.of(transport), fusion=fusion),
    )


def _tail_redirects(tail: LogicalOpNode, target: LogicalOpNode) -> dict[PortRef, PortRef] | dict[NodeId, NodeId]:
    target_port = target.logical_outputs[0].name if target.logical_outputs else "output"
    if not tail.logical_outputs:
        return {NodeId(tail.op_id): NodeId(target.op_id)}
    return {
        PortRef(NodeId(tail.op_id), PortName(spec.name)): PortRef(NodeId(target.op_id), PortName(target_port))
        for spec in tail.logical_outputs
    }


def close_output_logical(
    nodes: Iterable[LogicalOpNode], last: str, *, plan: SequenceParallelPlan, width: int, dtype: str,
    op_id: str | None = None, row_multiplier: int = 1, channel_multiplier: int = 1,
    input_rows: int | None = None, machine: Hardware | None = None,
    replica: int | None = None, physical_rank: int | None = None,
    group_ranks: tuple[int, ...] | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Pure SSA ``LogicalOpNode`` closure of TP attention/MLP output into SP-local rows via ``replace_subgraph_nodes``."""
    seq = tuple(nodes)
    if not seq or seq[-1].op_id != last:
        raise ModelingError("sequence_parallel_close_output_requires_exact_tail")
    tail = seq[-1]
    axis = tail.sharding.group_axis.value.value if tail.sharding.group_axis.present else ""
    if not (tail.semantic_kind == "allreduce" and axis == "tp"):
        if tail.sharding.tp_output_placement.text_or("") != "replicated":
            raise ModelingError("sequence_parallel_close_output_requires_tp_allreduce_tail")
        if not plan.tokens_local:
            raise ModelingError("sequence_parallel_empty_replica_has_no_tp_collective")
        shard_id = op_id or f"{tail.op_id}.sp_shard"
        if any(node.op_id == shard_id for node in seq):
            raise ModelingError(f"sequence_parallel_close_output_duplicate_id:{shard_id}")
        _, global_rows, _ = _shape(plan, width, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier)
        source_rows = (input_rows if input_rows is not None else plan.input_rows) * row_multiplier
        if source_rows < 0 or source_rows > global_rows:
            raise ModelingError("sequence_parallel_reduce_scatter_rows_outside_allocation")
        shard_plan = plan if input_rows is None or input_rows == plan.input_rows else replace(plan, input_rows=input_rows)
        shard_node = replace(
            input_shard_logical(
                plan=shard_plan, op_id=shard_id, deps=(tail.op_id,), stage=tail.stage, layer=tail.layer_idx,
                requests=tail.requests, phase=tail.role, width=width, dtype=dtype,
                row_multiplier=row_multiplier, channel_multiplier=channel_multiplier, clone_aligned=False,
            ),
            stream=tail.stream,
        )
        shard_node = replace(shard_node, sharding=replace(shard_node.sharding, tp_output_placement=Slot.of("replicated")))
        rewritten, _ = replace_subgraph_nodes(seq, (NodeId(tail.op_id),), (tail, shard_node), {}, preserve_shape=False, preserve_dtype=False)
        return rewritten, shard_id
    tail_deps = tuple(dict.fromkeys((*tail.data_deps, *tail.control_deps)))
    if len(tail_deps) != 1:
        raise ModelingError("sequence_parallel_close_output_requires_sole_producer")
    replacement_id = op_id or f"{tail.op_id}.reduce_scatter"
    if any(node.op_id == replacement_id for node in seq[:-1]):
        raise ModelingError(f"sequence_parallel_close_output_duplicate_id:{replacement_id}")
    dependencies, pad_node = tail_deps, None
    if input_rows is not None:
        _, global_rows, physical_width = _shape(plan, width, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier)
        source_rows = input_rows * row_multiplier
        if source_rows < 0 or source_rows > global_rows:
            raise ModelingError("sequence_parallel_reduce_scatter_rows_outside_allocation")
        pad_node = emit_reduce_scatter_pad_logical(
            plan=plan, op_id=f"{replacement_id}.pad", deps=dependencies, stage=tail.stage,
            layer=tail.layer_idx, requests=tail.requests, phase=tail.role,
            width=physical_width, dtype=dtype, source_rows=source_rows, target_rows=global_rows, stream=tail.stream,
        )
        if pad_node is not None:
            dependencies = (pad_node.op_id,)
    replacement = replace(
        reduce_scatter_logical(
            plan=plan, op_id=replacement_id, deps=dependencies, stage=tail.stage, layer=tail.layer_idx,
            requests=tail.requests, phase=tail.role, width=width, dtype=dtype,
            row_multiplier=row_multiplier, channel_multiplier=channel_multiplier,
        ),
        stream=tail.stream,
    )
    if plan.mmrs_fused and pad_node is None:
        producer = next((node for node in seq[:-1] if node.op_id == tail_deps[0]), None)
        if producer is not None and build_def_use_index(seq)[NodeId(producer.op_id)] == (NodeId(tail.op_id),):
            fused = _build_executable_mmrs_logical(
                producer, replacement, tail, plan=plan, dtype=dtype, machine=machine,
                replica=replica, physical_rank=physical_rank, group_ranks=group_ranks,
            )
            if fused is not None:
                rewritten, _ = replace_subgraph_nodes(
                    seq, (NodeId(producer.op_id), NodeId(tail.op_id)), (fused,),
                    _tail_redirects(tail, fused), preserve_shape=False, preserve_dtype=False,
                )
                return rewritten, replacement_id
    inserted: tuple[LogicalOpNode, ...] = (pad_node, replacement) if pad_node is not None else (replacement,)
    rewritten, _ = replace_subgraph_nodes(
        seq, (NodeId(tail.op_id),), inserted, _tail_redirects(tail, replacement),
        preserve_shape=False, preserve_dtype=False,
    )
    return rewritten, replacement_id


# TEMP_B2_TO_B4_BRIDGE: thin boundary adapters forwarding legacy callers to pure SSA.
_BITS_PER_BYTE = 8
_DTYPE_FOR_BITS: Mapping[int, DTypeCode] = MappingProxyType({
    4: DTypeCode.FP4_E2M1, 8: DTypeCode.FP8_E4M3, 16: DTypeCode.BF16, 32: DTypeCode.FP32, 64: DTypeCode.INT64,
})


def _affine_hi_bits(index: BitAffineIndexMap) -> tuple[int, int]:
    if not index.domain_shape or 0 in index.domain_shape:
        return index.elem_bits, index.base_offset_bits
    hi = index.base_offset_bits + sum(max(0, (s - 1) * st) for s, st in zip(index.domain_shape, index.stride_bits, strict=True)) + index.elem_bits
    return index.elem_bits, hi


def _strip_op_prefix(op_id: str, port: str) -> str:
    prefix = f"{op_id}."
    return port[len(prefix):] if port.startswith(prefix) else port


def _bridge_opspecs_to_logical(
    seq: Sequence[OpSpec], *, step_dtype: str = "",
    matrix_families: frozenset[str] = _MMRS_PRODUCER_FAMILIES,
    detect_matrix_contracts: bool = False,
) -> tuple[LogicalOpNode, ...]:
    req_ports: dict[str, set[str]] = {}
    affine_req: dict[tuple[str, str], tuple[int, int]] = {}
    for op in seq:
        p = op.ports
        port_map: dict[str, tuple[str, str]] = {}
        for rec in p.input_bindings.value_or(()):
            prod, pname = rec.producer.value, _strip_op_prefix(rec.producer.value, rec.port.value)
            req_ports.setdefault(prod, set()).add(pname)
            port_map[pname] = port_map[rec.port.value] = (prod, pname)
        if not p.input_bindings.present:
            for dep in op.deps:
                req_ports.setdefault(dep, set()).add("output")
                port_map.setdefault("output", (dep, "output"))
        for g in (*p.tensor_inputs, *p.source_views, *p.input_port_versions, *p.native_tensor_views,
                  *((p.native_tensor_view.value,) if p.native_tensor_view.present else ())):
            if g.producer.present:
                prod = g.producer.value.value
                pname = _strip_op_prefix(prod, g.producer_port.value.value if g.producer_port.present else g.port.value)
                req_ports.setdefault(prod, set()).add(pname)
                port_map[g.port.value] = port_map[pname] = (prod, pname)
        for real in p.affine_realizations:
            if real.write_target.present:
                wt = real.write_target.value
                wport = _strip_op_prefix(wt.producer_op_id, wt.producer_port_name)
                req_ports.setdefault(wt.producer_op_id, set()).add(wport)
                if real.destination.present:
                    eb, hi = _affine_hi_bits(real.destination.value)
                    prev = affine_req.get((wt.producer_op_id, wport))
                    affine_req[(wt.producer_op_id, wport)] = (eb, max(hi, prev[1] if prev else 0))
            if real.source.present:
                ref = port_map.get(real.operand_port or real.port_name) or port_map.get(real.port_name)
                if ref is not None:
                    eb, hi = _affine_hi_bits(real.source.value)
                    prev = affine_req.get(ref)
                    affine_req[ref] = (eb, max(hi, prev[1] if prev else 0))
    nodes: list[LogicalOpNode] = []
    for op in seq:
        pabi = op.precision_abi.value if op.precision_abi.present else None
        raw_dt = (
            op.dtype or op.quant.output_format.text_or("")
            or (pabi.output_dtype if pabi is not None and pabi.output_dtype else "")
            or (op.ports.tensor_outputs[0].dtype.value.value if op.ports.tensor_outputs and op.ports.tensor_outputs[0].dtype.present else step_dtype)
        )
        dt = parse_dtype_code(raw_dt) if raw_dt else DTypeCode.BF16
        shape, quant = op.local_shape or op.semantic_shape, op.quant
        if pabi is not None:
            if not quant.compute_format.present and pabi.compute_dtype:
                quant = replace(quant, compute_format=Slot.of(op_enums.parse_numeric_format(pabi.compute_dtype)))
            if not quant.output_format.present and pabi.output_dtype:
                quant = replace(quant, output_format=Slot.of(op_enums.parse_numeric_format(pabi.output_dtype)))
            if not quant.activation_format.present and pabi.input_dtype:
                quant = replace(quant, activation_format=Slot.of(parse_dtype_code(pabi.input_dtype)))
            if not quant.weight_format.present and pabi.weight_dtype:
                quant = replace(quant, weight_format=Slot.of(op_enums.parse_numeric_format(pabi.weight_dtype)))
        is_matmul = (
            (len(shape) == _MMRS_REQUIRED_DIMS if detect_matrix_contracts else len(shape) >= _MMRS_REQUIRED_DIMS)
            and (
                op.execution.lowering.program_kind.text_or("") == "matmul" or op.family in matrix_families
                or (detect_matrix_contracts and (op.execution.matrix.present or op.execution.moe.ffn_role.text_or("") in {"gate_up", "down"}))
            )
        )
        outputs: list[TensorSpec] = []
        seen: set[str] = set()
        for geom in op.ports.tensor_outputs:
            g_name = _strip_op_prefix(op.op_id, geom.port.value)
            g_dt = geom.dtype.value if geom.dtype.present else dt
            g_shape = geom.shape.value if geom.shape.present else shape
            g_store = geom.layout.value.storage_shape.value if geom.layout.present and geom.layout.value.storage_shape.present else g_shape
            g_bytes = max(geom.storage_bytes.value_or(0), int(round(math.prod(g_shape) * dtype_bytes(g_dt.value))),
                          int(round(math.prod(g_store) * dtype_bytes(g_dt.value))))
            outputs.append(TensorSpec(g_name, g_shape, g_dt, g_bytes))
            seen.add(g_name)
        attrs = EMPTY_LOGICAL_OP_ATTRIBUTES
        base_out_s: tuple[int, ...]
        inputs: tuple[TensorSpec, ...]
        if is_matmul:
            m_dim, n_dim, k_dim = int(shape[0]), int(shape[1]), int(shape[2])
            act_dt = quant.activation_format.value if quant.activation_format.present else dt
            out_dt = parse_dtype_code(quant.output_format.text_or(dt.value))
            base_out_s, inputs = (m_dim, n_dim), (_tensor_spec("x", (m_dim, k_dim), act_dt),)
            attrs = LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(m_dim, n_dim, k_dim)))
        else:
            in_s = op.ports.input_shape.value if op.ports.input_shape.present else shape
            out_dt = parse_dtype_code(quant.output_format.text_or(dt.value))
            base_out_s = op.ports.output_shape.value if op.ports.output_shape.present else shape
            inputs = (_tensor_spec("output", in_s, dt),) if in_s else ()
            if op.family in {"allgather", "reduce_scatter", "alltoall", "allreduce"}:
                attrs = LogicalOpAttributes(comm_dtype=Slot.of(dt))
        out_store = op.ports.output_layout.value.storage_shape.value if (
            op.ports.output_layout.present and op.ports.output_layout.value.storage_shape.present
        ) else base_out_s
        base_out_b = max(int(round(math.prod(base_out_s) * dtype_bytes(out_dt.value))),
                         int(round(math.prod(out_store) * dtype_bytes(out_dt.value)))) if base_out_s else 0
        if "output" not in seen and base_out_s:
            outputs.append(TensorSpec("output", base_out_s, out_dt, base_out_b))
            seen.add("output")
        if "activation_scales" in op.returns and "activation_scales" not in seen and quant.activation_scale_format.present:
            sc_dt = parse_dtype_code(quant.activation_scale_format.text_or("fp32"))
            sc_s = quant.activation_scale_shape.value_or((base_out_s[0], 1) if base_out_s else ())
            sc_b = int(round(quant.activation_scale_bytes.value_or(float(math.prod(sc_s) * dtype_bytes(sc_dt.value))))) if sc_s else 0
            outputs.append(TensorSpec("activation_scales", sc_s, sc_dt, sc_b))
            seen.add("activation_scales")
        for pname in sorted(req_ports[op.op_id]) if op.op_id in req_ports else ():
            if pname not in seen:
                req = affine_req.get((op.op_id, pname))
                p_dt = _DTYPE_FOR_BITS[req[0]] if req is not None and req[0] in _DTYPE_FOR_BITS else out_dt
                p_bytes = max(base_out_b, math.ceil(req[1] / _BITS_PER_BYTE) if req is not None else 0)
                outputs.append(TensorSpec(pname, base_out_s, p_dt, p_bytes))
                seen.add(pname)
        final_outputs = tuple(
            replace(sp, logical_bytes=max(sp.logical_bytes, math.ceil(affine_req[(op.op_id, sp.name)][1] / _BITS_PER_BYTE)))
            if (op.op_id, sp.name) in affine_req else sp for sp in outputs
        )
        bindings = op.ports.input_bindings.value_or(())
        producers = (
            tuple((idx, rec.producer.value, rec.port.value) for idx, rec in enumerate(bindings))
            if bindings else tuple((idx, dep, "output") for idx, dep in enumerate(op.deps[:len(inputs)]))
        )
        sharding = replace(op.sharding, wire_bytes=Slot.of(float(op.link_bytes))) if (op.link_bytes > 0.0 and not op.sharding.wire_bytes.present) else op.sharding
        nodes.append(LogicalOpNode(
            op.op_id, op_enums.parse_kernel_family(op.family), op.layer, _logical_role(op.phase),
            inputs, final_outputs, op.deps, (), op_enums.parse_kernel_family(op.family),
            semantics=op.semantics, input_producers=producers, is_component_exit=op.ports.component_exit.value_or(False),
            logical_attrs=attrs, ports=op.ports, quant=quant, sharding=sharding, execution=op.execution,
            capture=op.capture, provenance=op.provenance, stage=op.stage, requests=op.requests,
            stream=op.stream, source_boundary=op.source_boundary,
        ))
    return tuple(nodes)


def _sp_node_to_opspec(
    node: LogicalOpNode, *, phase: str, dtype_override: str = "",
    orig_by_id: Mapping[str, OpSpec] = MappingProxyType({}), inserted_ids: frozenset[str] = frozenset(),
) -> OpSpec:
    deps = tuple(dict.fromkeys((*node.data_deps, *node.control_deps)))
    if node.op_id in orig_by_id and node.op_id not in inserted_ids:
        orig = orig_by_id[node.op_id]
        return orig if deps == orig.deps and node.ports == orig.ports else replace(orig, deps=deps, ports=node.ports)
    out_shape = node.logical_outputs[0].shape if node.logical_outputs else ()
    in_shape = node.logical_inputs[0].shape if node.logical_inputs else out_shape
    dt_str = dtype_override or node.logical_outputs[0].dtype.value
    flops = vector_ops = link_bytes = mte2_bytes = mte3_bytes = hbm_bytes = 0.0
    matrix_flops: tuple[DTypeFlops, ...] = ()
    sem_s = loc_s = pad_s = launch_s = out_shape
    if node.semantic_kind == "matmul_reduce_scatter":
        geo = node.logical_attrs.matrix_geometry.value
        loc_s = (geo.m, geo.n, geo.k)
        p = orig_by_id.get(node.execution.fusion.fused_members[0]) if node.execution.fusion.fused_members else None
        sem_s, pad_s, launch_s = (p.semantic_shape, p.padded_shape, p.launch_shape) if p is not None else (loc_s, loc_s, loc_s)
        flops, matrix_flops = (p.flops, p.matrix_flops_typed) if p is not None else (float(2 * geo.m * geo.n * geo.k), ())
        hbm_bytes, mte2_bytes, mte3_bytes = (p.hbm_bytes, p.mte2_bytes, p.mte3_bytes) if p is not None else (0.0, 0.0, 0.0)
        link_bytes = node.sharding.wire_bytes.value_or(0.0)
    else:
        eb, pad_s = dtype_bytes(dt_str), node.logical_attrs.root_storage_shape.value_or(out_shape)
        if node.semantic_kind in {"allgather", "reduce_scatter"}:
            link_bytes = node.sharding.wire_bytes.value_or(0.0)
        elif node.semantic_kind == "pad":
            vector_ops, mat = float(node.logical_attrs.elements.value_or(0)), node.ports.materialization.text_or("")
            if mat == "cat_zeros":
                mte2_bytes, mte3_bytes = float(out_shape[0] * in_shape[1] * eb), float((2 * out_shape[0] - in_shape[0]) * in_shape[1] * eb)
            else:
                tgt = pad_s if mat == "right_padding_then_shard_view" else out_shape
                mte2_bytes, mte3_bytes = float(math.prod(in_shape) * eb), float(math.prod(tgt) * eb)
            hbm_bytes = mte2_bytes + mte3_bytes
        elif node.semantic_kind == "copy":
            mte2_bytes = mte3_bytes = float(math.prod(out_shape) * eb)
            hbm_bytes = mte2_bytes + mte3_bytes
    return OpSpec(
        op_id=node.op_id, family=node.semantic_kind, phase=phase, stage=node.stage, layer=node.layer_idx,
        requests=node.requests, semantic_shape=sem_s, local_shape=loc_s, padded_shape=pad_s, launch_shape=launch_s,
        flops=flops, matrix_flops_typed=matrix_flops, hbm_bytes=hbm_bytes, mte2_bytes=mte2_bytes,
        mte3_bytes=mte3_bytes, vector_ops=vector_ops, link_bytes=link_bytes, deps=deps, dtype=dt_str,
        stream=node.stream, precision_abi=EMPTY_SLOT, semantics=node.semantics, capture=node.capture,
        ports=node.ports, quant=node.quant, sharding=node.sharding, execution=node.execution, provenance=node.provenance,
    )


def input_shard(*, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
                requests: tuple[str, ...], phase: str, width: int, dtype: str,
                row_multiplier: int = 1, channel_multiplier: int = 1, clone_aligned: bool = True) -> OpSpec:
    """# TEMP_B2_TO_B4_BRIDGE: boundary wrapper over ``input_shard_logical``."""
    return _sp_node_to_opspec(input_shard_logical(plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, width=width, dtype=dtype, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier, clone_aligned=clone_aligned), phase=phase, dtype_override=str(dtype))


def output_trim(*, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
                requests: tuple[str, ...], phase: str, width: int, dtype: str) -> OpSpec:
    """# TEMP_B2_TO_B4_BRIDGE: boundary wrapper over ``output_trim_logical``."""
    return _sp_node_to_opspec(output_trim_logical(plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, width=width, dtype=dtype), phase=phase, dtype_override=str(dtype))


def attention_input(*, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
                    requests: tuple[str, ...], phase: str, width: int, dtype: str) -> OpSpec:
    """# TEMP_B2_TO_B4_BRIDGE: boundary wrapper over ``attention_input_logical``."""
    return _sp_node_to_opspec(attention_input_logical(plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, width=width, dtype=dtype), phase=phase, dtype_override=str(dtype))


def allgather(*, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
              requests: tuple[str, ...], phase: str, width: int, dtype: str,
              row_multiplier: int = 1, channel_multiplier: int = 1) -> OpSpec:
    """# TEMP_B2_TO_B4_BRIDGE: boundary wrapper over ``allgather_logical``."""
    return _sp_node_to_opspec(allgather_logical(plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, width=width, dtype=dtype, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier), phase=phase, dtype_override=str(dtype))


def reduce_scatter(*, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
                   requests: tuple[str, ...], phase: str, width: int, dtype: str,
                   row_multiplier: int = 1, channel_multiplier: int = 1) -> OpSpec:
    """# TEMP_B2_TO_B4_BRIDGE: boundary wrapper over ``reduce_scatter_logical``."""
    return _sp_node_to_opspec(reduce_scatter_logical(plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, width=width, dtype=dtype, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier), phase=phase, dtype_override=str(dtype))


def emit_reduce_scatter_pad(*, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
                            requests: tuple[str, ...], phase: str, width: int, dtype: str,
                            source_rows: int, target_rows: int | None = None, stream: str = "") -> OpSpec | None:
    """# TEMP_B2_TO_B4_BRIDGE: boundary wrapper over ``emit_reduce_scatter_pad_logical``."""
    node = emit_reduce_scatter_pad_logical(plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, width=width, dtype=dtype, source_rows=source_rows, target_rows=target_rows, stream=stream)
    return _sp_node_to_opspec(node, phase=phase, dtype_override=str(dtype)) if node is not None else None


def emit_mc2_mask_pad(*, plan: SequenceParallelPlan, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
                      requests: tuple[str, ...], phase: str, stream: str = "") -> OpSpec | None:
    """# TEMP_B2_TO_B4_BRIDGE: boundary wrapper over ``emit_mc2_mask_pad_logical``."""
    node = emit_mc2_mask_pad_logical(plan=plan, op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, phase=phase, stream=stream)
    return _sp_node_to_opspec(node, phase=phase, dtype_override="int8") if node is not None else None


def close_output(
    ops: Iterable[OpSpec], last: str, *, plan: SequenceParallelPlan, width: int, dtype: str,
    op_id: str | None = None, row_multiplier: int = 1, channel_multiplier: int = 1,
    input_rows: int | None = None, machine: Hardware | None = None,
    replica: int | None = None, physical_rank: int | None = None, group_ranks: tuple[int, ...] | None = None,
) -> tuple[tuple[OpSpec, ...], str]:
    """# TEMP_B2_TO_B4_BRIDGE: boundary wrapper over ``close_output_logical``."""
    seq = tuple(ops)
    orig_by_id, tail_phase = {op.op_id: op for op in seq}, (seq[-1].phase if seq else "decode")
    rewritten, out_id = close_output_logical(
        _bridge_opspecs_to_logical(seq, step_dtype=str(dtype)), last, plan=plan, width=width, dtype=dtype,
        op_id=op_id, row_multiplier=row_multiplier, channel_multiplier=channel_multiplier, input_rows=input_rows,
        machine=machine, replica=replica, physical_rank=physical_rank, group_ranks=group_ranks,
    )
    inserted_ids = frozenset((out_id, f"{out_id}.pad"))
    return tuple(_sp_node_to_opspec(n, phase=tail_phase, dtype_override="" if n.semantic_kind == "matmul_reduce_scatter" else str(dtype), orig_by_id=orig_by_id, inserted_ids=inserted_ids) for n in rewritten), out_id
