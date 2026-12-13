"""在意图识别前生成符合预算和保留要求的会话摘要。"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import groupby
from logging import getLogger
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from aiops_agent.agent_components.llm import ModelClient, client_for_node
from aiops_agent.agent_components.memory.context import (
    ContextEvaluation, evaluate_history, tool_result_chunks,
)
from aiops_agent.agent_components.memory.ingestion import TurnIngestion
from aiops_agent.graph_components.states.state import ChatTurn
from aiops_agent.utils.prompt_loader import load_prompt


_DEFAULT_COMPRESSION_RATIO = 4.0 # 原始历史 token 与摘要 token 的目标比例
_MIN_SUMMARY_TOKENS = 64 # 摘要 token 下限，覆盖 JSON 结构和溯源编号开销
_MAX_CORRECTIONS = 2 # 最大允许的错误修正次数
_MAX_BATCH_CHUNKS = 8 # 最大批量处理的chunk数
_TIGHTEN = "收紧措辞，不准新增事实。仅输出合规的 JSON 摘要，并使用可见的来源编号。"
_COMPRESS_PROMPT = load_prompt("compress_history_prompt")
_PROTECTION_INSTRUCTION = (
    "- 工具名称和参数、用户原话、堆栈会由程序单独保留。"
    "无需逐字重复这些资料，但应保留理解结果所需的关系与背景。\n"
)
_TOOL_FIELDS = ("_id", "tool_call_id", "tool_name", "arguments", "status")
logger = getLogger(__name__)


def _protected_history(
    turns: Sequence[ChatTurn], events: Sequence[Mapping[str, Any]], evaluation: ContextEvaluation,
) -> str:
    """从原始记录组装必须保留的历史内容。

    Args:
        turns: 按时间排序的已完成问答。
        events: 对应会话中独立归档的工具事件。
        evaluation: 包含原文保留标记的历史评估结果。

    Returns:
        含用户原话、工具调用字段和完整堆栈的历史文本。
    """
    sections = []
    user_inputs = [
        f"第 {index} 轮用户原话 [溯源: turn:{index}]：{turn['query']}"
        for index, turn in enumerate(turns, start=1)
    ]
    if user_inputs:
        sections.append("\n".join(user_inputs))
    if events:
        tool_calls = []
        for event in events:
            fields = {key: event[key] for key in _TOOL_FIELDS if key in event}
            fields_text = json.dumps(fields, ensure_ascii=False, default=str)
            tool_calls.append(f"{fields_text} [溯源: {event['_id']}]")
        sections.append("历史工具调用：\n" + "\n".join(tool_calls))
    protected = (chunk for chunk in evaluation.chunks if chunk.preserve_original)
    for (source, source_id), parts in groupby(protected, key=lambda chunk: (chunk.source, chunk.source_id)):
        reference = f"turn:{source_id}" if source == "turn" else source_id
        sections.append(f"原始记录 [溯源: {reference}]：\n" + "".join(part.text for part in parts))
    return "\n\n".join(sections)


def _budget_messages(prompt: Sequence[BaseMessage], history: str) -> list[BaseMessage]:
    """构造意图识别节点会收到的消息，用于检查注入预算。

    Args:
        prompt: 意图识别节点的系统提示和当前输入。
        history: 准备注入的压缩历史。

    Returns:
        模型实际接收顺序下的完整消息。
    """
    return [prompt[0], HumanMessage(content=history), *prompt[1:]]


class _CompressionFailure(Exception):
    """节点内部的固定原因码，不包含模型输出或异常正文。"""


def _parse_summary(draft: str, allowed_refs: set[int]) -> list[dict[str, Any]]:
    """校验摘要条目和模型实际可见的来源编号。

    Args:
        draft: 模型生成的 JSON 摘要。
        allowed_refs: 本批输入和上一版有效摘要中出现的编号。

    Returns:
        可用的摘要条目。校验失败时抛出可用于重试诊断的原因码。
    """
    lines = draft.splitlines()
    if len(lines) >= 3 and lines[0] in {"```json", "```"} and lines[-1] == "```":
        draft = "\n".join(lines[1:-1])
    try:
        items = json.loads(draft)
    except ValueError:
        raise _CompressionFailure("invalid_json") from None
    if not isinstance(items, list) or not items:
        raise _CompressionFailure("invalid_summary_schema")
    for item in items:
        if not isinstance(item, dict) or item.keys() != {"text", "refs"}:
            raise _CompressionFailure("invalid_summary_schema")
        text, refs = item["text"], item["refs"]
        if not isinstance(text, str) or not text.strip() or "[溯源" in text:
            raise _CompressionFailure("invalid_summary_text")
        if not isinstance(refs, list) or not refs or any(
            type(ref) is not int or ref not in allowed_refs for ref in refs
        ):
            raise _CompressionFailure("invalid_refs")
    return items


def _batch_summary_cap(
    source_tokens: int,
    *,
    available_tokens: int,
    compression_ratio: float,
    min_summary_tokens: int,
) -> int:
    """按目标压缩比和可用预算计算当前批次的摘要 token 上限。

    Args:
        source_tokens: 截至当前批次累计参与摘要的原文 token，不重复计算旧摘要。
        available_tokens: 当前允许用于摘要的最大 token 数。
        compression_ratio: 原始 token 与摘要 token 的目标比例。
        min_summary_tokens: 摘要 token 下限。

    Returns:
        当前批次允许的摘要 token 上限。
    """
    # 压缩比非法时回退，避免动态预算出现除零或非数值结果。
    ratio = compression_ratio
    if not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio <= 0:
        ratio = _DEFAULT_COMPRESSION_RATIO
    # 预算下限只保证摘要结构可表达，不能超过实际可用预算。
    target = math.ceil(source_tokens / ratio)
    floor = min(max(1, min_summary_tokens), available_tokens)
    return min(available_tokens, max(floor, target))


async def _generate_batch(
    model: ModelClient, messages: list[BaseMessage], allowed_refs: set[int],
    batch: dict[str, Any], limit: int,
) -> list[dict[str, Any]]:
    """每次尝试只记录长度和失败码。无效草稿可纠错，接口异常直接回退。"""
    request = messages
    correction = HumanMessage(content=_TIGHTEN)
    for attempt in range(_MAX_CORRECTIONS + 1):
        batch["retry_count"] = attempt
        info = {"attempt": attempt + 1, "actual_summary_tokens": None, "failure_reason": None}
        batch["attempts"].append(info)
        batch["actual_summary_tokens"] = None
        try:
            response = await model.ainvoke(request)
        except Exception as exc:
            info["failure_reason"] = "model_error"
            info["error_type"] = type(exc).__name__
            raise _CompressionFailure("model_error") from None
        draft = response.content.strip() if isinstance(response.content, str) else ""
        tokens = model.estimate_text_tokens(draft) if draft else 0
        info["actual_summary_tokens"] = batch["actual_summary_tokens"] = tokens
        try:
            if not draft:
                raise _CompressionFailure("empty_summary")
            if tokens > batch["summary_token_cap"]:
                raise _CompressionFailure("summary_exceeds_token_cap")
            return _parse_summary(draft, allowed_refs)
        except _CompressionFailure as exc:
            info["failure_reason"] = str(exc)
            if attempt == _MAX_CORRECTIONS:
                raise
        # 分批时已为纠错指令留出空间；只有放得下时才回传无效草稿。
        request = [*messages, correction]
        if draft:
            with_draft = [*messages, AIMessage(content=draft), correction]
            if model.estimate_message_tokens(with_draft) <= limit:
                request = with_draft
    raise AssertionError("unreachable")


async def _summarize(
    evaluation: ContextEvaluation, model_client: ModelClient, *,
    protect_original: bool, available_tokens: int, trace: dict[str, Any],
    compression_ratio: float, min_summary_tokens: int,
) -> str:
    """滚动合并：每批输出替换整份旧摘要，预算按已覆盖的全部原文计算。"""
    model = client_for_node(model_client, "summary")
    prompt = _COMPRESS_PROMPT.replace(
        "{protection_instruction}\n", _PROTECTION_INSTRUCTION if protect_original else "",
    )
    correction = HumanMessage(content=_TIGHTEN)
    chunks = evaluation.compressible_chunks if protect_original else evaluation.chunks
    source_refs = {
        index: f"turn:{chunk.source_id}" if chunk.source == "turn" else chunk.source_id
        for index, chunk in enumerate(chunks, start=1)
    }
    start = cumulative_tokens = 0
    summary = "[]"
    claims: list[dict[str, Any]] = []
    while start < len(chunks):
        batch = {
            "batch_index": len(trace["batches"]) + 1, "chunk_count": 0,
            "source_tokens": 0, "cumulative_source_tokens": cumulative_tokens,
            "summary_token_cap": None, "actual_summary_tokens": None,
            "retry_count": 0, "status": "running", "failure_reason": None, "attempts": [],
        }
        trace["batches"].append(batch)
        entries = []
        messages = []
        for index, chunk in enumerate(chunks[start:start + _MAX_BATCH_CHUNKS], start=start + 1):
            entry = f"来源编号 {index}，片 {chunk.part_index}：\n{chunk.text}"
            entry_tokens = model.estimate_text_tokens(entry)
            cap = _batch_summary_cap(
                cumulative_tokens + entry_tokens, available_tokens=available_tokens,
                compression_ratio=compression_ratio, min_summary_tokens=min_summary_tokens,
            )
            # 试放时就带上动态上限，避免最终提示词比试算的请求更长。
            content = "\n\n".join([f"已有摘要：\n{summary}", "本批历史：", *entries, entry])
            system = SystemMessage(content=f"{prompt}\n摘要必须在 {cap} Token 以内。")
            candidate = [system, HumanMessage(content=content)]
            if model.estimate_message_tokens([*candidate, correction]) > evaluation.input_token_limit:
                break
            entries.append(entry)
            messages = candidate
            cumulative_tokens += entry_tokens
            batch["source_tokens"] += entry_tokens
            batch.update(chunk_count=len(entries), cumulative_source_tokens=cumulative_tokens,
                         summary_token_cap=cap)
        if not entries:
            raise _CompressionFailure("batch_input_over_budget")

        allowed_refs = {ref for claim in claims for ref in claim["refs"]}
        allowed_refs.update(range(start + 1, start + len(entries) + 1))
        claims = await _generate_batch(model, messages, allowed_refs, batch, evaluation.input_token_limit)
        summary = json.dumps(claims, ensure_ascii=False, separators=(",", ":"))
        batch["status"] = "ok"
        start += len(entries)

    lines = []
    for claim in claims:
        references = ", ".join(dict.fromkeys(source_refs[ref] for ref in claim["refs"]))
        lines.append(f"{claim['text'].strip()} [溯源: {references}]")
    return "\n".join(lines)


async def compress_history_node(
    turns: Sequence[ChatTurn], prompt: Sequence[BaseMessage],
    model_client: ModelClient, ingestion: TurnIngestion | None, *,
    protect_original: bool = True,
    compression_ratio: float = _DEFAULT_COMPRESSION_RATIO,
    min_summary_tokens: int = _MIN_SUMMARY_TOKENS,
    trace: dict[str, Any] | None = None,
) -> tuple[ContextEvaluation | None, str | None]:
    """压缩失败仍返回近期历史回退信号。可选 trace 只接收本轮统计，不含原文。"""
    if trace is None:
        trace = {}
    trace.clear()
    trace.update(status="skipped", failure_reason=None, total_chunks=0, summary_chunks=0,
                 batch_count=0, batches=[], protect_original=protect_original)
    input_limit = getattr(model_client, "input_token_limit", None)
    if input_limit is None:
        trace["reason"] = "unknown_input_limit"
        return None, None
    evaluation = None
    stage = "evaluate_history"
    try:
        evaluation = evaluate_history(turns, prompt, input_limit, model_client.estimate_message_tokens)
        if not evaluation.needs_compression:
            trace["reason"] = "below_watermark"
            return evaluation, None
        stage = "read_history"
        events = await ingestion.read_history_tool_events() if ingestion is not None else []
        tool_chunks = tuple(chunk for event in events for chunk in tool_result_chunks(event))
        evaluation = replace(evaluation, chunks=evaluation.chunks + tool_chunks)
        trace["total_chunks"] = len(evaluation.chunks)
        trace["summary_chunks"] = len(evaluation.compressible_chunks if protect_original else evaluation.chunks)
        if not evaluation.chunks:
            raise _CompressionFailure("no_history_chunks")

        stage = "reserve_budget"
        protected = _protected_history(turns, events, evaluation) if protect_original else ""
        if not trace["summary_chunks"]:
            if model_client.estimate_message_tokens(_budget_messages(prompt, protected)) > input_limit:
                raise _CompressionFailure("protected_over_budget")
            trace["status"] = "protected_only"
            return evaluation, protected
        suffix = f"\n\n{protected}" if protected else ""
        prefix = "历史摘要：\n"
        reserved = model_client.estimate_message_tokens(_budget_messages(prompt, prefix + suffix))
        available = max(0, input_limit - reserved)
        output_limit = getattr(getattr(model_client, "model", None), "max_tokens", None)
        if type(output_limit) is int and output_limit > 0:
            available = min(available, output_limit)
        trace.update(reserved_input_tokens=reserved, available_summary_tokens=available)
        if not available:
            raise _CompressionFailure("protected_over_budget" if protected else "no_summary_budget")

        stage = "summarize"
        summary = await _summarize(
            evaluation, model_client, protect_original=protect_original, trace=trace,
            available_tokens=available, compression_ratio=compression_ratio,
            min_summary_tokens=min_summary_tokens,
        )
        stage = "inject"
        combined = prefix + summary + suffix
        # JSON 渲染成带来源 ID 的文本后长度可能变化，仍需校验实际注入消息。
        trace["final_input_tokens"] = model_client.estimate_message_tokens(_budget_messages(prompt, combined))
        if trace["final_input_tokens"] > input_limit:
            raise _CompressionFailure("final_input_over_budget")
        trace["status"] = "applied"
        return evaluation, combined
    except _CompressionFailure as exc:
        reason = str(exc)
    except Exception as exc:
        reason = f"{stage}_error"
        trace["error_type"] = type(exc).__name__
    finally:
        trace["batch_count"] = len(trace["batches"])
    trace.update(status="fallback", failure_reason=reason, failure_stage=stage)
    if trace["batches"] and trace["batches"][-1]["status"] == "running":
        trace["batches"][-1].update(status="failed", failure_reason=reason)
    logger.warning("历史压缩失败，沿用近期会话历史（%s，批次数 %s）", reason, trace["batch_count"])
    return evaluation, None
