"""意图识别与普通聊天节点。"""

import logging

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import BaseTool

from aiops_agent.agent_components.llm import ModelClient, client_for_node
from aiops_agent.agent_components.memory.context import recent_messages
from aiops_agent.agent_components.memory.ingestion import TurnIngestion
from aiops_agent.agent_components.toolkits.recall_history import HistoryRecall
from aiops_agent.graph_components.states.state import OverviewState
from aiops_agent.output_validation import (
    IntentOutput,
    ainvoke_structured,
    dump_model,
    fallback_chat,
    fallback_intent,
)
from aiops_agent.prompts.load_texts.load_chat_prompt import chat_agent_prompt, intent_agent_prompt

logger = logging.getLogger(__name__)


def intent_prompt_messages(question: str) -> list[BaseMessage]:
    """构造意图识别和历史预算评估共用的提示消息。

    Args:
        question: 本轮用户输入。

    Returns:
        包含系统提示和本轮输入的消息列表。
    """
    return intent_agent_prompt.format_messages(question=question)


async def intent_node(
    state: OverviewState, model_client: ModelClient, *, prompt: list[BaseMessage] | None = None,
    compressed_history: str | None = None,
) -> dict:
    """识别用户消息属于普通聊天还是故障排查。

    模型输出格式异常时降级为 chat，不触发现场查询。

    Args:
        state: 包含本轮用户问题 query 的主状态。
        model_client: 由主图注入的模型客户端。
        prompt: 已构造的意图识别提示，省略时按本轮问题构造。
        compressed_history: 通过预算校验的本轮压缩历史。

    Returns:
        包含 chat 或 aiops 意图、以及可选降级说明的状态更新。
    """
    if prompt is None:
        prompt = intent_prompt_messages(state["query"])
    history = recent_messages(state, compressed_history=compressed_history)
    parsed, error = await ainvoke_structured(
        client_for_node(model_client, "intent"), [prompt[0], *history, *prompt[1:]], IntentOutput,
    )
    if error is not None:
        logger.warning("意图识别失败，降级为 chat: %s", error)
        return {"intent": fallback_intent(), "degraded": error}
    assert parsed is not None
    return dump_model(parsed)


async def chat_node(
    state: OverviewState, model_client: ModelClient, rag_tool: BaseTool | None,
    *, ingestion: TurnIngestion | None = None, compressed_history: str | None = None,
    history_recall: HistoryRecall | None = None,
) -> dict:
    """回答本轮消息，知识问答使用 RAG 子图已检索的资料。

    Agent 异常或无有效文本时返回明确的降级回复，不向 API 层抛未处理异常。

    Args:
        state: 包含本轮用户问题、近期对话和检索资料的主图状态。
        model_client: 由主图注入的模型客户端。
        rag_tool: 普通聊天可用的知识库检索工具，知识问答时为 None。
        ingestion: 本轮会话事件采集器，缺省时跳过归档。
        compressed_history: 通过预算校验的本轮压缩历史。
        history_recall: 当前会话的原文召回能力，可选。

    Returns:
        包含聊天回复和空诊断结果的状态更新。
    """
    try:
        messages = chat_agent_prompt.format_messages(question=state["query"])
        context = recent_messages(state, compressed_history=compressed_history)
        if state.get("intent") == "knowledge":
            documents = "\n\n".join(
                f"[{doc['id']}] {doc['title']}\n{doc['content']}"
                for doc in state.get("knowledge_documents", [])
            )
            context.append(HumanMessage(content=f"本轮知识库检索结果：\n{documents or '未检索到相关文档'}"))
        tools = [rag_tool] if rag_tool is not None else []
        if history_recall is not None:
            tools.append(history_recall.make_tool(messages[0]))
        agent = create_agent(
            model=client_for_node(model_client, "chat").model,
            tools=tools,
            system_prompt=messages[0],
            middleware=[ingestion.tool_middleware("chat")] if ingestion is not None else [],
        )
        output = await agent.ainvoke({"messages": [*context, *messages[1:]]})
        output_messages = output.get("messages", [])
        response = output_messages[-1] if output_messages else None
        if (not isinstance(response, AIMessage) or response.tool_calls
                or not isinstance(response.content, str) or not response.content.strip()):
            raise ValueError("聊天节点未返回有效的最终文本回答")
        return {"reply": response.content.strip(), "result": None}
    except Exception as exc:
        logger.exception("聊天节点执行失败")
        return fallback_chat(str(exc))
