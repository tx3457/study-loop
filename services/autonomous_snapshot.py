"""Autonomous 会话快照的编解码与对外脱敏。

一份暂停中的会话有两条完全不同的出口：写进持久化快照供续跑，或者作为 HTTP
响应交给浏览器。两条路的危险是同一个——内部状态里带着工具原始参数、检索正文
和用户材料，任何一条泄漏出去都不可撤回。把两条出口放在一个模块里，脱敏规则
就只有一份，不会一边改了另一边忘了。

快照还承担恢复期的完整性校验：反序列化要求轨迹必须终止在那个待回答的
ask_user 上，并比对工具注册表指纹——工具定义变过就不允许旧会话续跑，否则模型
会在一套已经改写的工具语义下接着执行半场对话。
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_serializer,
    model_validator,
)
from models.knowledge_evidence import KnowledgeRunState

from services.citations import EvidenceChunk, EvidenceRegistry
from services.context_control import is_valid_projected_profile_payload
from services.injection import check_output_leak
from services.react_controls import CONTROL_TOOL_NAMES
from services.tool_registry import tool_registry
from services.tool_scope import (
    PROVENANCE_REQUIRED_TOOLS,
    TOOL_GRADE_EVENT_PREFIX,
    MemoryScopeMode,
    _valid_scope_value,
    canonical_grade_digest,
)

# 同一个上限同时约束"能执行几轮"和"快照能存几轮"。分开定义迟早会漂移，
# 变成跑得完却存不下的会话。
MAX_AUTONOMOUS_ROUNDS = 8

_SESSION_SCHEMA_VERSION = 4


@dataclass
class AutonomousSession:
    """暂停在 ask_user 的会话状态，等用户回答后从这里恢复。"""
    conversation_id: str
    messages: list                                  # OpenAI messages
    plan: list[str]
    steps: list["StepRecord"]
    tools_called: list[str]
    rounds_used: int
    user_id: str
    document_id: Optional[str]
    evidence_registry: EvidenceRegistry
    grounding_required: bool
    pending_ask_call_id: str                        # 待回答的 ask_user 工具 call_id
    registry_sha256: str = ""
    semantic_reservation_digests: tuple[tuple[str, str], ...] = ()
    knowledge_state: KnowledgeRunState | None = None
    untrusted_content: bool = False
    # 本次运行已用掉唯一一次联网（search_document 的 include_web），结果如何都算。
    web_search_attempted: bool = False
    # 学习记忆范围状态机与可信工具来源（独立于原始 document_id 检索约束）。
    memory_mode: Optional[MemoryScopeMode] = None
    effective_document_id: Optional[str] = None
    scope_version: int = 0
    logical_session_id: Optional[str] = None
    tool_result_provenance: dict[str, dict[str, object]] = field(default_factory=dict)
    # 阶段 D：累计已呈现证据 ID 与上下文预算策略指纹。
    observed_evidence_ids: list[str] = field(default_factory=list)
    context_policy_version: Optional[str] = None
    context_route_fingerprint: Optional[str] = None
    memory_control_version: Optional[int] = None
    retrieval_only: bool = False


class StepRecord(BaseModel):
    """单步执行记录，Trajectory Eval 可消费"""
    round_index: int = Field(ge=0)
    tool_name: Optional[str] = None
    tool_args: Optional[dict] = None
    observation_preview: Optional[str] = None
    blocked_reason: Optional[str] = None


_PUBLIC_REDACTION = "[敏感内容已隐藏]"


def _sanitize_public_value(value):
    """Recursively redact sensitive strings before trajectory data is public."""
    if isinstance(value, str):
        leaked, _ = check_output_leak(value)
        return _PUBLIC_REDACTION if leaked else value
    if isinstance(value, dict):
        return {
            _sanitize_public_value(key): _sanitize_public_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_public_value(item) for item in value]
    return value


def public_steps(
    steps: list[StepRecord],
    *,
    redact_details: bool = False,
    business_tool_names: set[str] | None = None,
) -> list[StepRecord]:
    """Return a public trajectory with unchecked answers and secrets removed."""
    public: list[StepRecord] = []
    for step in steps:
        tool_name = step.tool_name
        if (
            tool_name is not None
            and tool_name not in CONTROL_TOOL_NAMES
            and (
                tool_name not in business_tool_names
                if business_tool_names is not None
                else tool_registry.get(tool_name) is None
            )
        ):
            tool_name = "blocked_tool"
        tool_args = step.tool_args
        if redact_details or step.tool_name in CONTROL_TOOL_NAMES:
            tool_args = None
        elif tool_args is not None:
            tool_args = {
                key: _sanitize_public_value(value)
                for key, value in tool_args.items()
            }
        public.append(step.model_copy(update={
            "tool_name": tool_name,
            "tool_args": tool_args,
            "observation_preview": (
                None
                if redact_details
                else _sanitize_public_value(step.observation_preview)
            ),
        }))
    return public


def public_plan(plan: list[str]) -> list[str]:
    return [_sanitize_public_value(item) for item in plan]


def _safe_snapshot_plan(plan: list[str]) -> list[str]:
    """Keep model-authored plan text out of durable state when it trips DLP."""

    return [] if check_output_leak("\n".join(plan))[0] else list(plan)


class FinalizeArgs(BaseModel):
    """Strict runtime boundary for model-generated finalize arguments."""

    model_config = ConfigDict(extra="forbid", strict=True)

    final_answer: str = Field(max_length=20_000)
    reason: str = Field(default="explicit_finalize", max_length=1_000)
    citation_ids: list[str] = Field(default_factory=list, max_length=50)
    abstained: bool = False

    @model_validator(mode="after")
    def validate_citation_ids(self):
        if not self.final_answer.strip():
            raise ValueError("final_answer must not be blank")
        if any(
            not chunk_id.strip() or len(chunk_id) > 1_024
            for chunk_id in self.citation_ids
        ):
            raise ValueError("citation IDs must contain 1 to 1024 characters")
        return self


class AskUserArgs(BaseModel):
    """Strict runtime boundary for model-generated HITL questions."""

    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(min_length=1, max_length=4_000)

    @model_validator(mode="after")
    def validate_question(self):
        if not self.question.strip():
            raise ValueError("question must not be blank")
        return self


def pending_ask_question(
    messages: list[dict[str, object]], call_id: str
) -> str | None:
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict) or tool_call.get("id") != call_id:
                continue
            function = tool_call.get("function")
            if (
                not isinstance(function, dict)
                or function.get("name") != "ask_user"
                or not isinstance(function.get("arguments"), str)
            ):
                return None
            try:
                return AskUserArgs.model_validate_json(
                    function["arguments"]
                ).question
            except ValidationError:
                return None
    return None


class _EvidenceChunkPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    text: str
    rank: int = Field(ge=1)
    # 可选字段：页码引入前写下的快照没有它，按 None 续跑。
    page_number: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_nonblank_strings(self):
        for field_name in ("chunk_id", "document_id", "text"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be blank")
        return self

    @model_serializer(mode="wrap")
    def omit_missing_page_number(self, handler):
        # 没有页码时不写这个键：旧版本按 extra="forbid" 读快照，回滚后
        # 非 PDF 的暂停会话仍能续跑。
        data = handler(self)
        if data.get("page_number") is None:
            data.pop("page_number", None)
        return data


class _ToolResultProvenancePayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tool_name: str = Field(min_length=1, max_length=128)
    subject: str = Field(min_length=1, max_length=128)
    memory_mode: Literal["undecided", "global", "document"]
    document_id: Optional[str] = Field(default=None, max_length=512)
    scope_version: int = Field(ge=0)
    grade_event_id: Optional[str] = Field(default=None, max_length=128)
    grade_digest: Optional[str] = Field(default=None, max_length=64)
    observed_at: Optional[str] = Field(default=None, max_length=64)
    logical_session_id: Optional[str] = Field(default=None, max_length=128)

    @model_serializer(mode="wrap")
    def omit_optional_grade_fields(self, handler):
        data = handler(self)
        for key in ("grade_event_id", "grade_digest", "observed_at", "logical_session_id"):
            if data.get(key) is None:
                data.pop(key, None)
        return data

    @model_validator(mode="after")
    def validate_scope_fields(self):
        if self.memory_mode == "document":
            if not _valid_scope_value(self.document_id, max_length=512):
                raise ValueError("document provenance requires a valid document_id")
        elif self.document_id is not None:
            raise ValueError("non-document provenance must not carry document_id")
        grade_fields = (
            self.grade_event_id,
            self.grade_digest,
            self.observed_at,
            self.logical_session_id,
        )
        if any(field is not None for field in grade_fields):
            if self.tool_name != "grade_answer" or self.memory_mode != "document":
                raise ValueError(
                    "grade event provenance is only valid for document-mode grade_answer"
                )
            if not all(isinstance(field, str) and field.strip() for field in grade_fields):
                raise ValueError(
                    "grade event provenance fields must all be present and non-blank"
                )
            if not self.grade_event_id.startswith(TOOL_GRADE_EVENT_PREFIX):
                raise ValueError("grade_event_id must use the tool grade event prefix")
            if re.fullmatch(r"[0-9a-f]{64}", self.grade_digest) is None:
                raise ValueError("grade_digest must be a 64-char hex sha256")
            if not _valid_scope_value(self.logical_session_id, max_length=128):
                raise ValueError("grade provenance logical_session_id is invalid")
        elif self.tool_name == "grade_answer" and self.memory_mode == "document":
            raise ValueError(
                "document-mode grade_answer provenance requires server-minted grade_event_id"
            )
        return self


class _AutonomousSessionPayload(BaseModel):
    """Versioned JSON boundary for durable pause snapshots."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1, 2, 3, 4]
    messages: list[dict[str, object]] = Field(min_length=3, max_length=256)
    plan: list[str] = Field(max_length=6)
    steps: list[StepRecord] = Field(min_length=1, max_length=128)
    tools_called: list[str] = Field(max_length=128)
    rounds_used: int = Field(ge=1, le=MAX_AUTONOMOUS_ROUNDS)
    user_id: str = Field(min_length=1, max_length=128)
    document_id: Optional[str] = Field(default=None, max_length=512)
    evidence_registry: dict[str, _EvidenceChunkPayload]
    grounding_required: bool
    knowledge_state: KnowledgeRunState | None = None
    pending_ask_call_id: str = Field(min_length=1, max_length=256)
    registry_sha256: str = Field(default="", pattern=r"^[0-9a-f]{64}$|^$")
    semantic_reservation_digests: list[tuple[str, str]] = Field(
        default_factory=list,
        max_length=256,
    )
    # 暂停前本次运行是否读到过被标记为注入的检索正文。可疑正文仍留在
    # messages 里，续跑必须沿用同一条写入禁令。
    untrusted_content: bool = False
    # 暂停前本次运行是否已发起过联网检索；续跑后不再提供 include_web。
    web_search_attempted: bool = False
    # 学习记忆范围状态机与工具结果服务端来源。
    memory_mode: Literal["undecided", "global", "document"] | None = None
    effective_document_id: Optional[str] = Field(default=None, max_length=512)
    scope_version: int = Field(default=0, ge=0)
    logical_session_id: Optional[str] = Field(default=None, max_length=128)
    tool_result_provenance: dict[str, _ToolResultProvenancePayload] = Field(
        default_factory=dict,
        max_length=256,
    )
    observed_evidence_ids: list[str] = Field(default_factory=list, max_length=256)
    context_policy_version: Optional[str] = Field(default=None, max_length=64)
    context_route_fingerprint: Optional[str] = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    memory_control_version: Optional[int] = Field(default=None, ge=0)
    retrieval_only: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def validate_pause_boundary(self):
        if self.schema_version >= 3 and not self.registry_sha256:
            raise ValueError("v3 session is missing its registry fingerprint")
        if self.schema_version in {1, 2} and (
            self.registry_sha256 or self.semantic_reservation_digests
        ):
            raise ValueError("legacy session contains unsupported security state")
        if self.knowledge_state is not None:
            if self.schema_version < 4:
                raise ValueError("legacy snapshot cannot gain knowledge scope")
            if self.document_id is not None or self.evidence_registry:
                raise ValueError("knowledge and legacy document scopes are exclusive")
            if self.knowledge_state.owner_id != self.user_id or not self.grounding_required:
                raise ValueError("knowledge snapshot has invalid authority")
            if self.semantic_reservation_digests:
                raise ValueError("knowledge snapshot must not contain write reservations")
            if (
                self.memory_mode is not None
                or self.effective_document_id is not None
                or self.scope_version != 0
                or self.logical_session_id is not None
                or self.tool_result_provenance
            ):
                raise ValueError("knowledge snapshot must not contain learner memory scope")
        else:
            if self.memory_mode is None:
                if (
                    self.effective_document_id is not None
                    or self.scope_version != 0
                    or self.logical_session_id is not None
                    or self.tool_result_provenance
                ):
                    raise ValueError("memory scope fields require an explicit memory_mode")
            else:
                if self.logical_session_id is not None and not _valid_scope_value(
                    self.logical_session_id, max_length=128
                ):
                    raise ValueError("logical_session_id is invalid")
                if self.document_id is not None:
                    if (
                        self.memory_mode != "document"
                        or self.effective_document_id != self.document_id
                    ):
                        raise ValueError("bound snapshot memory scope mismatches document_id")
                elif self.memory_mode == "document":
                    if not _valid_scope_value(self.effective_document_id, max_length=512):
                        raise ValueError("document memory_mode requires effective_document_id")
                elif self.effective_document_id is not None:
                    raise ValueError("non-document memory_mode must not carry effective_document_id")
        for tool_name, digest in self.semantic_reservation_digests:
            if not tool_name or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError("semantic reservation digest is invalid")

        if (
            self.steps[-1].tool_name != "ask_user"
            or self.steps[-1].round_index != self.rounds_used - 1
            or any(step.round_index >= self.rounds_used for step in self.steps)
        ):
            raise ValueError("session trajectory does not end at the pending ask_user")

        if not any(message.get("role") == "system" for message in self.messages) or not any(
            message.get("role") == "user" for message in self.messages
        ):
            raise ValueError("session messages must retain system and user context")

        if self.grounding_required and self.knowledge_state is None and (
            self.document_id is None or not self.document_id.strip()
        ):
            raise ValueError("strict grounding snapshot is missing its document scope")

        if self.document_id is not None and any(
            evidence.document_id != self.document_id
            for evidence in self.evidence_registry.values()
        ):
            raise ValueError("evidence registry escapes the persisted document scope")

        # Validate persisted profile/memory tool messages and provenance proofs.
        call_tools: dict[str, str] = {}
        for message in self.messages:
            if not isinstance(message, dict):
                continue
            if message.get("role") == "assistant":
                for tool_call in message.get("tool_calls") or []:
                    if not isinstance(tool_call, dict):
                        continue
                    call_id = tool_call.get("id")
                    function = tool_call.get("function")
                    tool_name = function.get("name") if isinstance(function, dict) else None
                    if isinstance(call_id, str) and call_id and isinstance(tool_name, str) and tool_name:
                        call_tools[call_id] = tool_name
            elif message.get("role") == "tool":
                call_id = message.get("tool_call_id")
                tool_name = call_tools.get(call_id) if isinstance(call_id, str) else None
                if tool_name not in PROVENANCE_REQUIRED_TOOLS:
                    continue
                content = message.get("content")
                if not isinstance(content, str):
                    continue
                try:
                    parsed = json.loads(content)
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(parsed, dict) and "error" in parsed:
                    continue
                if tool_name == "get_user_profile" and not is_valid_projected_profile_payload(parsed):
                    raise ValueError("legacy snapshot contains unprojected learner profile")
                if self.memory_mode is None or call_id not in self.tool_result_provenance:
                    raise ValueError("session snapshot is missing tool scope provenance")
                if tool_name == "grade_answer":
                    prov = self.tool_result_provenance[call_id]
                    if prov.grade_digest is not None:
                        if (
                            not isinstance(parsed, dict)
                            or canonical_grade_digest(parsed) != prov.grade_digest
                        ):
                            raise ValueError("grade_answer snapshot payload digest mismatch")

        for call_id, prov in self.tool_result_provenance.items():
            if call_tools.get(call_id) != prov.tool_name:
                raise ValueError("tool result provenance does not match persisted tool calls")
            if prov.subject != self.user_id:
                raise ValueError("tool result provenance subject mismatch")
            if prov.scope_version > self.scope_version:
                raise ValueError("tool result provenance version exceeds session scope version")
            if prov.logical_session_id is not None:
                if (
                    self.logical_session_id is None
                    or prov.logical_session_id != self.logical_session_id
                ):
                    raise ValueError("grade provenance logical_session_id mismatch")
            if prov.memory_mode == "document":
                if self.memory_mode != "document" or prov.document_id != self.effective_document_id:
                    raise ValueError("tool result provenance conflicts with session document scope")
            elif prov.memory_mode == "global":
                if self.memory_mode != "global":
                    raise ValueError("global tool result provenance cannot coexist with non-global scope")

        question = pending_ask_question(
            self.messages, self.pending_ask_call_id
        )
        if question is None:
            raise ValueError(
                "pending ask_user tool call is missing or invalid in session messages"
            )
        if check_output_leak(question)[0]:
            raise ValueError(
                "pending ask_user question failed the safety boundary"
            )
        return self


def current_registry_sha256(registry=None) -> str:
    """Fingerprint schemas and security metadata governing business dispatch."""
    contracts = []
    selected_registry = registry if registry is not None else tool_registry
    for name in sorted(selected_registry.list_tools()):
        tool = selected_registry.get(name)
        if tool is None:
            continue
        contracts.append({
            "name": tool.name,
            "parameters_schema": tool.parameters_schema,
            "metadata": tool.metadata.security_contract_payload(),
        })
    canonical = json.dumps(
        contracts,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _has_completed_profile_update(steps: list[StepRecord]) -> bool:
    return any(
        step.tool_name == "update_learning_profile"
        and step.blocked_reason is None
        for step in steps
    )


def _validate_profile_update_reservations(
    steps: list[StepRecord],
    reservations: list[tuple[str, str]],
) -> None:
    """Bind every durable update receipt to its persisted effective arguments."""
    expected: set[tuple[str, str]] = set()
    for step in steps:
        if (
            step.tool_name != "update_learning_profile"
            or step.blocked_reason is not None
        ):
            continue
        if not isinstance(step.tool_args, dict):
            raise ValueError(
                "completed profile update lacks restorable arguments"
            )
        try:
            expected.add(tool_registry.semantic_reservation(
                "update_learning_profile",
                step.tool_args,
            ))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "completed profile update receipt cannot be reconstructed"
            ) from exc

    persisted = {
        reservation
        for reservation in reservations
        if reservation[0] == "update_learning_profile"
    }
    if persisted != expected:
        raise ValueError("profile update semantic receipt mismatch")


def _sanitize_snapshot_messages(
    raw_messages: list[dict[str, object]],
    pending_ask_call_id: str,
    business_tool_names: set[str] | None = None,
) -> tuple[list[dict[str, object]], str, dict[str, str]]:
    """Return the minimum safe tool-call history needed for HITL resume."""

    messages = deepcopy(raw_messages)
    redacted_ids: dict[str, str] = {}
    unknown_call_ids: set[str] = set()
    safe_pending_ask_call_id = pending_ask_call_id
    redacted_id_index = 0
    used_call_ids = {
        tool_call.get("id")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "assistant"
        for tool_call in (
            message.get("tool_calls")
            if isinstance(message.get("tool_calls"), list)
            else []
        )
        if isinstance(tool_call, dict) and isinstance(tool_call.get("id"), str)
    }
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "system":
            content = message.get("content")
            if (
                isinstance(content, str)
                and content.startswith("参考 plan（hint，非强制）：")
                and check_output_leak(content)[0]
            ):
                message["content"] = "参考 plan 已因安全检查移除。"
            continue
        if message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        message["content"] = None
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            raw_call_id = tool_call.get("id")
            if (
                isinstance(raw_call_id, str)
                and check_output_leak(raw_call_id)[0]
            ):
                safe_call_id = redacted_ids.get(raw_call_id)
                if safe_call_id is None:
                    while True:
                        redacted_id_index += 1
                        safe_call_id = f"redacted_call_{redacted_id_index}"
                        if safe_call_id not in used_call_ids:
                            break
                    redacted_ids[raw_call_id] = safe_call_id
                    used_call_ids.add(safe_call_id)
                tool_call["id"] = safe_call_id
                if raw_call_id == pending_ask_call_id:
                    safe_pending_ask_call_id = safe_call_id
            function = tool_call.get("function")
            function_name = (
                function.get("name") if isinstance(function, dict) else None
            )
            is_pending_ask = (
                function_name == "ask_user"
                and raw_call_id == pending_ask_call_id
            )
            if (
                isinstance(function, dict)
                and function_name not in CONTROL_TOOL_NAMES
                and (
                    function_name not in business_tool_names
                    if business_tool_names is not None
                    else tool_registry.get(function_name) is None
                )
            ):
                if isinstance(raw_call_id, str):
                    unknown_call_ids.add(raw_call_id)
                function["name"] = "blocked_tool"
                function["arguments"] = "{}"
                continue
            if (
                isinstance(function, dict)
                and function_name in CONTROL_TOOL_NAMES
                and not is_pending_ask
            ):
                function["arguments"] = '{"redacted":true}'
                continue
            if isinstance(function, dict):
                arguments = function.get("arguments")
                if (
                    isinstance(arguments, str)
                    and check_output_leak(arguments)[0]
                ):
                    function["arguments"] = '{"redacted":true}'

    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        raw_call_id = message.get("tool_call_id")
        if isinstance(raw_call_id, str) and raw_call_id in redacted_ids:
            message["tool_call_id"] = redacted_ids[raw_call_id]
        content = message.get("content")
        if (
            isinstance(raw_call_id, str)
            and raw_call_id in unknown_call_ids
        ) or (isinstance(content, str) and check_output_leak(content)[0]):
            message["content"] = '{"error":"blocked_tool"}'
    return messages, safe_pending_ask_call_id, redacted_ids


def _remap_provenance(
    raw_provenance: dict[str, dict[str, object]] | None,
    redacted_ids: dict[str, str],
) -> dict[str, dict[str, object]]:
    if not raw_provenance:
        return {}
    return {
        redacted_ids.get(call_id, call_id): deepcopy(entry)
        for call_id, entry in raw_provenance.items()
    }


def session_to_payload(session: AutonomousSession) -> dict:
    messages, pending_ask_call_id, redacted_ids = _sanitize_snapshot_messages(
        session.messages, session.pending_ask_call_id,
        session.knowledge_state.tool_names() if session.knowledge_state else None,
    )

    snapshot_steps = public_steps(
        session.steps,
        business_tool_names=session.knowledge_state.tool_names() if session.knowledge_state else None,
    )
    _validate_profile_update_reservations(
        snapshot_steps,
        list(session.semantic_reservation_digests),
    )
    remapped_provenance = _remap_provenance(session.tool_result_provenance, redacted_ids)
    payload = _AutonomousSessionPayload(
        schema_version=_SESSION_SCHEMA_VERSION,
        messages=messages,
        plan=_safe_snapshot_plan(session.plan),
        steps=snapshot_steps,
        tools_called=session.tools_called,
        rounds_used=session.rounds_used,
        user_id=session.user_id,
        document_id=session.document_id,
        evidence_registry={
            chunk_id: _EvidenceChunkPayload(
                chunk_id=evidence.chunk_id,
                document_id=evidence.document_id,
                text=evidence.text,
                rank=evidence.rank,
                page_number=evidence.page_number,
            )
            for chunk_id, evidence in session.evidence_registry.items()
        },
        grounding_required=session.grounding_required,
        knowledge_state=session.knowledge_state,
        pending_ask_call_id=pending_ask_call_id,
        registry_sha256=(session.registry_sha256 or current_registry_sha256()),
        semantic_reservation_digests=list(
            session.semantic_reservation_digests
        ),
        untrusted_content=session.untrusted_content,
        web_search_attempted=session.web_search_attempted,
        memory_mode=session.memory_mode,
        effective_document_id=session.effective_document_id,
        scope_version=session.scope_version,
        logical_session_id=session.logical_session_id,
        tool_result_provenance={
            call_id: _ToolResultProvenancePayload.model_validate(entry)
            for call_id, entry in remapped_provenance.items()
        },
        observed_evidence_ids=list(dict.fromkeys(session.observed_evidence_ids)),
        context_policy_version=session.context_policy_version,
        context_route_fingerprint=session.context_route_fingerprint,
        memory_control_version=session.memory_control_version,
        retrieval_only=session.retrieval_only,
    )
    data = payload.model_dump(mode="json")
    if not data["retrieval_only"]:
        del data["retrieval_only"]
    # 未受污染时不写这个键：旧版本按 extra="forbid" 读快照，回滚后这些
    # 会话仍能续跑；受污染的快照被旧版本拒绝，宁可作废也不丢掉写入禁令。
    if not data["untrusted_content"]:
        del data["untrusted_content"]
    # 同理：没联网过的会话（联网开关关闭时总是如此）快照格式不变。
    if not data["web_search_attempted"]:
        del data["web_search_attempted"]
    if not data["observed_evidence_ids"]:
        del data["observed_evidence_ids"]
    if data.get("context_policy_version") is None:
        data.pop("context_policy_version", None)
    if data.get("context_route_fingerprint") is None:
        data.pop("context_route_fingerprint", None)
    if data.get("memory_control_version") is None:
        data.pop("memory_control_version", None)
    if data["memory_mode"] is None:
        del data["memory_mode"]
        del data["effective_document_id"]
        del data["scope_version"]
        del data["logical_session_id"]
        del data["tool_result_provenance"]
    elif data.get("logical_session_id") is None:
        data.pop("logical_session_id", None)
    return data


def session_from_payload(
    conversation_id: str, payload: dict
) -> AutonomousSession:
    snapshot = _AutonomousSessionPayload.model_validate(payload)
    source_schema_version = snapshot.schema_version
    completed_profile_update = _has_completed_profile_update(snapshot.steps)
    if completed_profile_update and source_schema_version in {1, 2}:
        raise ValueError(
            "legacy session contains an update without a semantic receipt"
        )
    if source_schema_version >= 3:
        _validate_profile_update_reservations(
            snapshot.steps,
            snapshot.semantic_reservation_digests,
        )
    # V1 predated at-rest control-message redaction. Reapply the same
    # sanitization to every restored version so a tampered V2 row cannot turn
    # historical control text back into provider input.
    migrated = snapshot.model_dump(mode="json")
    migrated["schema_version"] = _SESSION_SCHEMA_VERSION
    if source_schema_version in {1, 2}:
        migrated["registry_sha256"] = current_registry_sha256()
        migrated["semantic_reservation_digests"] = []
    migrated["messages"], migrated["pending_ask_call_id"], redacted_ids = _sanitize_snapshot_messages(
        snapshot.messages, snapshot.pending_ask_call_id,
        snapshot.knowledge_state.tool_names() if snapshot.knowledge_state else None,
    )
    if migrated.get("tool_result_provenance"):
        migrated["tool_result_provenance"] = _remap_provenance(
            migrated["tool_result_provenance"], redacted_ids
        )
    migrated["steps"] = [
        step.model_dump(mode="json") for step in public_steps(
            snapshot.steps,
            business_tool_names=snapshot.knowledge_state.tool_names() if snapshot.knowledge_state else None,
        )
    ]
    migrated["plan"] = _safe_snapshot_plan(snapshot.plan)
    snapshot = _AutonomousSessionPayload.model_validate(migrated)
    evidence_registry: EvidenceRegistry = {}
    for chunk_id, value in snapshot.evidence_registry.items():
        if chunk_id != value.chunk_id:
            raise ValueError("evidence registry key does not match chunk_id")
        evidence_registry[chunk_id] = EvidenceChunk(**value.model_dump())
    return AutonomousSession(
        conversation_id=conversation_id,
        messages=snapshot.messages,
        plan=snapshot.plan,
        steps=snapshot.steps,
        tools_called=snapshot.tools_called,
        rounds_used=snapshot.rounds_used,
        user_id=snapshot.user_id,
        document_id=snapshot.document_id,
        evidence_registry=evidence_registry,
        grounding_required=snapshot.grounding_required,
        knowledge_state=snapshot.knowledge_state,
        pending_ask_call_id=snapshot.pending_ask_call_id,
        registry_sha256=snapshot.registry_sha256,
        semantic_reservation_digests=tuple(
            snapshot.semantic_reservation_digests
        ),
        untrusted_content=snapshot.untrusted_content,
        web_search_attempted=snapshot.web_search_attempted,
        memory_mode=snapshot.memory_mode,
        effective_document_id=snapshot.effective_document_id,
        scope_version=snapshot.scope_version,
        logical_session_id=snapshot.logical_session_id,
        tool_result_provenance={
            call_id: prov.model_dump(mode="json")
            for call_id, prov in snapshot.tool_result_provenance.items()
        },
        observed_evidence_ids=list(snapshot.observed_evidence_ids),
        context_policy_version=snapshot.context_policy_version,
        context_route_fingerprint=snapshot.context_route_fingerprint,
        memory_control_version=snapshot.memory_control_version,
        retrieval_only=snapshot.retrieval_only,
    )
