"""将知识库检索器封装为 LangChain 工具。"""
import logging

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import StructuredTool


logger = logging.getLogger(__name__)


def _log_documents(query: str, docs: list[Document]) -> None:
    """记录聊天检索工具实际使用的查询和返回文档。"""
    logger.info("检索工具检索的查询：%s；命中文档数：%d", query, len(docs))
    for doc in docs:
        logger.info("检索工具检索的文档：%s", doc)


def _format_documents(docs: list[Document]) -> str:
    if not docs:
        return "未检索到相关文档"
    return "\n\n".join(
        f"[score={doc.metadata.get('score', '?')}]\n{doc.page_content}"
        for doc in docs
    )


def make_rag_search_tool(retriever: BaseRetriever) -> StructuredTool:
    """绑定检索器，仅向模型暴露 query，支持 invoke 和 ainvoke。"""
    def rag_search_tool(query: str) -> str:
        docs = retriever.invoke(query)
        _log_documents(query, docs)
        return _format_documents(docs)

    async def arag_search_tool(query: str) -> str:
        docs = await retriever.ainvoke(query)
        _log_documents(query, docs)
        return _format_documents(docs)

    return StructuredTool.from_function(
        func=rag_search_tool,
        coroutine=arag_search_tool,
        name="rag_search_tool",
        description="检索内部知识库中的相关文档。query 为检索查询文本，返回文档片段及相关性分数。",
    )
