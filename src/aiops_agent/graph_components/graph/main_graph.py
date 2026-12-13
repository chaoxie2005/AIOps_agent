"""根据用户意图选择普通聊天或故障排查的主图。"""

from collections.abc import AsyncIterator
from contextlib import aclosing
from datetime import datetime, timezone
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite

from aiops_agent.agent_components.llm import ModelClient
from aiops_agent.agent_components.memory.context import ContextEvaluation, contextual_question
from aiops_agent.agent_components.memory.ingestion import TurnIngestion
from aiops_agent.output_validation import fallback_replan
from aiops_agent.graph_components.nodes.chat_node import chat_node, intent_node, intent_prompt_messages
from aiops_agent.graph_components.nodes.compress_history_node import compress_history_node
from aiops_agent.graph_components.router.intent_router import intent_router

from aiops_agent.agent_components.toolkits.rag_search import make_rag_search_tool
from aiops_agent.agent_components.toolkits.recall_history import HistoryRecall
from aiops_agent.graph_components.graph.rag_subgraph import rag_subgraph
from aiops_agent.graph_components.nodes.execute_node import ExecuteNodes
from aiops_agent.graph_components.nodes.execute_step_node import execute_step_node
from aiops_agent.graph_components.nodes.plan_node import plan_node
from aiops_agent.graph_components.nodes.rag.rag_container import RagNodes
from aiops_agent.graph_components.nodes.replan_node import replan_node
from aiops_agent.graph_components.router.plan_router import plan_router
from aiops_agent.graph_components.router.replan_router import replan_router
from aiops_agent.graph_components.states.state import ChatTurn, OverviewOutput, OverviewState


class MainGraph:
    """管理排障主图及其共享的模型、检索器和执行依赖。"""

    def __init__(
        self,
        query: str,
        max_steps: int = 5,
        rag_nodes: RagNodes | None = None,
        *,
        checkpointer: BaseCheckpointSaver | None = None,
        thread_id: str | None = None,
        ingestion: TurnIngestion | None = None,
        protect_original: bool = True,
    ):
        """保存输入并构建聊天与排障主图。

        Args:
            query: 用户提出的问题。
            max_steps: 允许执行的排障步骤上限，零表示直接进入诊断收尾。
            rag_nodes: 已初始化的排障依赖。缺省时按需创建。
            checkpointer: 保存会话状态的 LangGraph 后端。
            thread_id: 启用 checkpoint 时使用的会话 ID。
            ingestion: 本轮会话事件采集器。缺省时跳过事件归档。
            protect_original: 压缩时是否额外保留原文，不影响历史回查工具。

        Raises:
            ValueError: max_steps 不是非负整数，或 checkpointer 与 thread_id
                仅提供其一。
        """
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError("max_steps 必须为非负整数")
        if (checkpointer is None) != (thread_id is None):
            raise ValueError("checkpointer 和 thread_id 必须同时提供")
        self.query = query
        self.max_steps = max_steps # 允许执行的排障步骤上限，零表示直接进入诊断收尾。
        self.thread_id = thread_id # 会话 ID，用于 checkpoint 保存状态。
        self.ingestion = ingestion # 本轮会话事件采集器。缺省时跳过事件归档。
        self.protect_original = protect_original
        self.rag_nodes = rag_nodes # 已初始化的排障依赖。缺省时按需创建。rag检索子图
        self.model_client = rag_nodes.model_client if rag_nodes is not None else ModelClient()
        self.context_evaluation: ContextEvaluation | None = None # 上下文评估结果
        self.compression_trace: dict = {}  # 只记录本轮预算和诊断，不进入模型消息或 checkpoint。
        self.compressed_history: str | None = None # 压缩后的历史会话摘要
        self.history_recall: HistoryRecall | None = None
        self.execute_nodes = None # 已初始化的执行依赖。缺省时按需创建。
        self.builder = StateGraph(OverviewState, output_schema=OverviewOutput)
        self.builder.add_node("rag", self._rag) # 检索知识并转换为主图文档
        self.builder.add_node("plan", self._plan)  # 生成排障计划
        self.builder.add_node("execute_step", self._execute_step) # 执行排障步骤
        self.builder.add_node("replan", self._replan) # 重新生成排障计划
        self.builder.add_node("compress_history", self._compress_history)
        self.builder.add_node("intent", self._intent) # 意图识别节点
        self.builder.add_node("chat", self._chat) # 普通聊天节点
        self.builder.add_edge(START, "compress_history")
        self.builder.add_edge("compress_history", "intent")
        self.builder.add_conditional_edges("intent", intent_router, {"chat": "chat", "rag": "rag"})
        terminal = END
        if checkpointer is not None:
            terminal = "record_turn"
            self.builder.add_node(terminal, self._record_turn)
            self.builder.add_edge(terminal, END)
        self.builder.add_edge("chat", terminal)
        self.builder.add_conditional_edges(
            "rag", lambda state: "chat" if state["intent"] == "knowledge" else "plan",
            {"chat": "chat", "plan": "plan"},
        )
        self.builder.add_conditional_edges("plan", plan_router, {
            "execute_step": "execute_step", "replan": "replan",
        }) # 这里加 "replan" 是处理无法开始执行的情况：planner 返回了空步骤列表。步骤预算为 0。避免直接调用执行节点会报“没有待执行的步骤”或“预算已耗尽”，所以交给 replanner 根据现有信息生成诊断结果，说明为什么无法继续。
        self.builder.add_edge("execute_step", "replan")
        self.builder.add_conditional_edges("replan", replan_router, {
            "execute_step": "execute_step", END: terminal,
        })
        self.graph = self.builder.compile(checkpointer=checkpointer)

    async def _compress_history(self, state: OverviewState) -> dict:
        """评估并尝试压缩历史，结果保存在本轮主图实例中。

        Args:
            state: 包含当前问题和已完成问答的主图状态。

        Returns:
            空状态更新，压缩文本由本轮主图实例持有。
        """
        prompt = intent_prompt_messages(state["query"])
        turns = state.get("turns", [])
        self.history_recall = (
            HistoryRecall(self.ingestion, turns, self.model_client) if self.ingestion is not None else None
        )
        self.context_evaluation, self.compressed_history = await compress_history_node(
            turns, prompt, self.model_client, self.ingestion,
            protect_original=self.protect_original, trace=self.compression_trace,
        )
        return {}

    async def _intent(self, state: OverviewState) -> dict:
        """使用本轮选定的历史识别用户意图。

        Args:
            state: 包含用户问题的主图状态。

        Returns:
            经过校验的意图状态更新。
        """
        return await intent_node(state, self.model_client, compressed_history=self.compressed_history)

    async def _chat(self, state: OverviewState) -> dict:
        """生成普通聊天或知识问答回复，并传入本轮工具事件采集器。

        Args:
            state: 包含用户问题、会话历史及本轮检索资料的主图状态。

        Returns:
            包含自然语言回复的状态更新。
        """
        rag_tool = None
        if state.get("intent") != "knowledge":
            if self.rag_nodes is None:
                self.rag_nodes = RagNodes.from_env()
                self.rag_nodes.model_client = self.model_client
            rag_tool = make_rag_search_tool(self.rag_nodes.retriever)
        return await chat_node(
            state, self.model_client, rag_tool, ingestion=self.ingestion,
            compressed_history=self.compressed_history, history_recall=self.history_recall,
        )

    async def _rag(self, state: OverviewState) -> dict:
        """检索知识并将资料转换为主图文档。

        启用事件归档时，记录实际传入主图的检索正文。

        Args:
            state: 包含用户问题和近期对话的主图状态。

        Returns:
            包含本轮检索到的知识文档的状态更新。
        """
        if self.rag_nodes is None:
            self.rag_nodes = RagNodes.from_env()
            self.rag_nodes.model_client = self.model_client
        question = contextual_question(state, compressed_history=self.compressed_history)
        output = await rag_subgraph(question, nodes=self.rag_nodes)
        documents = [
            {
                "id": f"k{index}", "title": f"检索资料 {index}", "content": content,
                "source_uri": None, "score": None,
            }
            for index, content in enumerate(output["unique_documents"], start=1)
        ]
        if self.ingestion is not None:
            for document in documents:
                await self.ingestion.record("rag", document["content"], source_id=document["id"])
        return {"knowledge_documents": documents}

    async def _plan(self, state: OverviewState) -> dict:
        """调用规划节点。

        Args:
            state: 已包含检索知识的主状态。

        Returns:
            初始诊断步骤的状态更新。
        """
        question = contextual_question(state, compressed_history=self.compressed_history)
        return await plan_node({**state, "query": question}, self.model_client)

    async def _execute_step(self, state: OverviewState) -> dict:
        """调用单步执行节点，并传入本轮工具事件采集器。

        Args:
            state: 包含待执行步骤和历史结果的主图状态。

        Returns:
            步骤状态以及本步新增的执行结果和证据。
        """
        if self.execute_nodes is None:
            self.execute_nodes = ExecuteNodes(
                self.model_client, make_rag_search_tool(self.rag_nodes.retriever),
                ingestion=self.ingestion, history_recall=self.history_recall,
                compressed_history=self.compressed_history,
            )
        return await execute_step_node(state, self.execute_nodes)

    async def _replan(self, state: OverviewState) -> dict:
        """调用重新规划节点。

        Args:
            state: 包含最新诊断进展的主状态。

        Returns:
            后续计划或最终诊断结果的状态更新。
        """
        question = contextual_question(state, compressed_history=self.compressed_history)
        return await replan_node({**state, "query": question}, self.model_client)

    async def _record_turn(self, state: OverviewState) -> dict:
        """记录已完成的对话轮次并归档助手回复。

        结果缺失时会先补齐安全的降级内容，再写入会话轮次。

        Args:
            state: 包含用户输入、意图、回复和诊断结果的主图状态。

        Returns:
            包含本轮完整问答的状态更新。
        """
        intent = state.get("intent") or "chat"
        if intent == "aiops":
            reply = None
            result = state.get("result")
            if result is None:
                result = fallback_replan("主图结束时没有诊断结果")["result"]
        else:
            reply = state.get("reply") or "当前服务暂时无法生成可靠回复，请稍后重试。"
            result = None
        turn: ChatTurn = {
            "query": state["query"],
            "intent": intent,
            "reply": reply,
            "result": result,
            "created_at": datetime.now(timezone.utc),
        }
        if self.ingestion is not None:
            await self.ingestion.record("assistant", result if intent == "aiops" else reply)
        state["intent"] = intent
        state["reply"] = reply
        state["result"] = result
        return {"turns": [turn]}

    async def ainvoke(self) -> OverviewOutput:
        """使用独立初始状态运行一次图调用。

        Returns:
            包含 intent、reply 和 result 的对外输出。
        """
        output = await self.graph.ainvoke(
            self._initial_state(),
            config=self._run_config(),
            durability="sync" if self.thread_id is not None else None,
        )
        return self._output(output)

    def _initial_state(self) -> dict:
        # checkpoint 会保留带 add reducer 的列表；新一轮显式覆盖上一轮的排障临时数据。
        empty = Overwrite([]) if self.thread_id is not None else []
        return {
            "query": self.query, 
            "max_steps": self.max_steps,
            "steps": [], 
            "current_step_id": None, 
            "step_results": empty,
            "evidence": empty,
            "knowledge_documents": empty,
            "result": None,
            "intent": None,
            "reply": None,
        }

    @staticmethod
    def _output(state: dict) -> OverviewOutput:
        """构造包含合法意图和可展示内容的对外输出。

        Args:
            state: 图运行的最终状态。

        Returns:
            必要时补齐降级值的有效对外输出。
        """
        intent = state.get("intent") or "chat"
        reply = state.get("reply")
        result = state.get("result")
        if intent == "aiops" and result is None:
            result = fallback_replan("流程结束时没有诊断结果")["result"]
        if intent != "aiops" and not reply:
            reply = "当前服务暂时无法生成可靠回复，请稍后重试。"
        return {
            "intent": intent,
            "reply": reply if intent != "aiops" else None,
            "result": result if intent == "aiops" else None,
        }

    def _run_config(self) -> RunnableConfig:
        config: RunnableConfig = {"recursion_limit": 2 * self.max_steps + 10}
        if self.thread_id is not None:
            config["configurable"] = {"thread_id": self.thread_id}
        return config

    async def astream(
        self,
    ) -> AsyncIterator[tuple[Literal["progress"], str] | tuple[Literal["result"], OverviewOutput]]:
        """流式返回已完成的节点名称和最终对外输出。

        Yields:
            节点完成时返回 ``("progress", node_name)``，
            图结束时返回 ``("result", output)``。
        """
        final_state = {}
        stream = self.graph.astream(
            self._initial_state(),
            config=self._run_config(),
            stream_mode=["updates", "values"],
            version="v2",
            durability="sync" if self.thread_id is not None else None,
        )
        async with aclosing(stream):
            async for part in stream:
                if part["type"] == "updates":
                    for node_name in part["data"]:
                        if node_name not in {"record_turn", "compress_history"}:
                            yield "progress", node_name
                elif part["type"] == "values":
                    final_state = part["data"]

        yield "result", self._output(final_state)
