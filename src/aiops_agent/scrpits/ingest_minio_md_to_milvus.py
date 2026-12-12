"""
从 MinIO 拉取 Markdown，切块后增量写入 Milvus。

用法：
  PYTHONPATH=src python src/aiops_agent/scrpits/ingest_minio_md_to_milvus.py --dry-run
  PYTHONPATH=src python src/aiops_agent/scrpits/ingest_minio_md_to_milvus.py

常用参数：--bucket、--prefix、--collection、--limit、--dry-run。
环境变量：MINIO_ENDPOINT、MINIO_ACCESS_KEY、MINIO_SECRET_KEY、MILVUS_URL。
"""

import argparse
import asyncio
import fnmatch
import hashlib
import logging
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document

from aiops_agent.rag_components.chunk.chunk import MarkdownChunkSplitter
from aiops_agent.rag_components.chunk.types import ParentChildChunks
from aiops_agent.rag_components.ingestion import (
    DocumentIngestor,
    EmptyDocumentError,
    IngestionResult,
    fingerprint,
)
from aiops_agent.rag_components.minio.minio import MinioClient
from aiops_agent.rag_components.parser.parser import Parser
from aiops_agent.rag_components.retriever.factory import (
    build_embedding_from_env,
    build_milvus_client_from_env,
    get_milvus_collection_name,
)

# 加载与项目检索链路相同的 .env，保证入库和查询使用同一套 embedding/Milvus 配置。
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# 脚本专用 logger，便于在日志中区分批量入库和聊天/API 请求。
logger = logging.getLogger("aiops_agent.ingest_minio_md")
# _aiops/ 是 DocumentIngestor 写入暂存对象、manifest 和正式副本的内部目录，不能当源文件入库。
_INTERNAL_PREFIX = "_aiops/"
# 与 HTTP 上传接口保持一致的默认 MinIO 存储桶。
_DEFAULT_BUCKET = "aiops"
# 解析/切块流程版本号；修改 MarkdownChunkSplitter 或解析逻辑后递增，强制重新入库。 数字不变 = 老文件跳过；数字变大 = 老文件重新入库（文件本身没改，但脚本不再跳过它，会重新切块、重新生成数据、重新写入 Milvus。）。
_DEFAULT_PIPELINE_REVISION = "2"
# MarkdownChunkSplitter 实际处理 Markdown；.markdown 仅作为可配置的兼容后缀。
_INGEST_SUFFIXES = {".md", ".markdown"}


@dataclass(frozen=True)
class ObjectPlan:
    """一个待处理的 MinIO 对象。

    Attributes:
        key: 存储桶中的完整对象键。
        size: 对象字节数。
        etag: MinIO 返回的 ETag，仅用于日志和预演输出。
    """

    # 完整对象键会作为 DocumentIngestor 的 file_name，决定 document_id 和正式副本路径。
    key: str
    # size 为 0 的空对象直接跳过，避免无意义地下载和切分。
    size: int
    # etag 只用于预演展示，不用作版本指纹；版本判断使用本地文件 SHA-256。
    etag: str | None


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。

    Returns:
        已配置的命令行参数解析器。
    """
    parser = argparse.ArgumentParser(
        description="从 MinIO 批量读取 Markdown，切块后增量写入 Milvus。",
    )
    parser.add_argument("-b", "--bucket", default=_DEFAULT_BUCKET, help="MinIO 存储桶")
    parser.add_argument("--prefix", default="", help="只处理该前缀下的对象")
    parser.add_argument("--object-key", help="只处理单个对象键，优先于 --prefix")
    parser.add_argument(
        "--suffix", action="append", default=None,
        help="可重复指定允许的文件后缀；默认只处理 .md",
    )
    parser.add_argument(
        "--include", action="append", default=[],
        help="可重复指定包含 glob，匹配完整对象键或去除前缀后的键",
    )
    parser.add_argument(
        "--exclude", action="append", default=[],
        help="可重复指定排除 glob，匹配完整对象键或去除前缀后的键",
    )
    parser.add_argument(
        "--no-recursive", action="store_true",
        help="不递归列出前缀下的对象",
    )
    parser.add_argument(
        "--collection", default=get_milvus_collection_name(),
        help="目标 Milvus 集合，默认读取 MILVUS_COLLECTION_NAME",
    )
    parser.add_argument(
        "--milvus-url", help="Milvus 地址，默认读取 MILVUS_URL 或 http://localhost:19530",
    )
    parser.add_argument(
        "--minio-endpoint", help="MinIO 地址 host:port，默认读取 MINIO_ENDPOINT",
    )
    parser.add_argument("--minio-secure", action="store_true", help="连接 MinIO 时使用 HTTPS")
    parser.add_argument(
        "--pipeline-revision", default=_DEFAULT_PIPELINE_REVISION,
        help="解析和切分流程版本号；流程变化时递增以强制重入库",
    )
    parser.add_argument(
        "--embedding-revision", default=os.environ.get("EMBEDDING_REVISION", ""),
        help="嵌入配置版本号；默认读取 EMBEDDING_REVISION",
    )
    parser.add_argument("--parent-chunk-size", type=int, default=2000, help="父块最大字符数")
    parser.add_argument("--parent-min-chunk-size", type=int, default=500, help="父块最小字符数")
    parser.add_argument("--child-chunk-size", type=int, default=800, help="子块最大字符数")
    parser.add_argument("--child-min-chunk-size", type=int, default=200, help="子块最小字符数")
    parser.add_argument("--chunk-overlap-rate", type=float, default=0.25, help="切分重叠率")
    parser.add_argument(
        "--limit", type=int, help="最多处理的对象数；0 表示只做配置与维度预检",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="只列出将处理的对象，不下载、不连接 Milvus、不写库",
    )
    parser.add_argument(
        "--create-collection", action="store_true",
        help="目标集合不存在时按当前嵌入维度创建；不会修改已有集合",
    )
    parser.add_argument(
        "--fail-fast", action="store_true", help="任一对象失败后立即停止",
    )
    parser.add_argument("--log-level", default="INFO", help="日志级别")
    return parser


def _env_bool(name: str, default: bool = False) -> bool:
    """把环境变量解析为布尔值。

    Args:
        name: 环境变量名。
        default: 变量缺失或为空时的默认值。

    Returns:
        解析后的布尔值。
    """
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "y", "on"}


def _normalize_suffixes(values: Sequence[str] | None) -> list[str]:
    """规范化文件后缀列表。

    Args:
        values: 用户传入的后缀；None 表示使用默认值。

    Returns:
        小写且带前导点的去重后缀列表。
    """
    # 命令行未显式指定后缀时，只处理标准 Markdown 文件，避免误把 PDF/TXT 当 Markdown 解析。
    suffixes: Sequence[str] | list[str] = values if values is not None else [".md"]
    # normalized 用列表而不是 set，保证后缀顺序稳定，便于日志和调试。
    normalized = []
    for suffix in suffixes:
        # 统一小写并去掉空白，确保 .MD、md、 M D 等不同写法按同一规则比较。
        value = suffix.strip().lower()
        if not value:
            continue
        # 允许用户写 md 或 .md 两种形式。
        if not value.startswith("."):
            value = f".{value}"
        # 去重但保留首次出现顺序。
        if value not in normalized:
            normalized.append(value)
    return normalized


def _matches_patterns(key: str, prefix: str, patterns: Sequence[str]) -> bool:
    """判断对象键是否匹配任一 glob。

    Args:
        key: 完整对象键。
        prefix: 当前查询前缀。
        patterns: glob 模式列表。

    Returns:
        任一模式匹配完整对象键或去前缀键时返回 True。
    """
    relative_key = key[len(prefix):] if prefix and key.startswith(prefix) else key
    return any(
        fnmatch.fnmatch(key, pattern) or fnmatch.fnmatch(relative_key, pattern)
        for pattern in patterns
    )


def _is_ingestible(key: str, suffixes: Sequence[str]) -> bool:
    """判断对象键是否是允许的 Markdown 文件。

    Args:
        key: 完整对象键。
        suffixes: 允许的文件后缀。

    Returns:
        对象适合入库时返回 True。
    """
    # 跳过入库器内部目录和目录占位对象，防止把自己生成的 manifest/暂存副本再次当作源文件。
    if key.startswith(_INTERNAL_PREFIX) or key.endswith("/"):
        return False
    # 跳过临时上传和分段暂存路径，这些对象可能尚未写完或尚未提交。
    if "/.tmp/" in key or "/staging/" in key:
        return False
    # 只让允许的后缀进入 MarkdownChunkSplitter。
    return Path(key).suffix.lower() in suffixes


def _object_plan(item: Any) -> ObjectPlan | None:
    """把 MinIO 列表项映射为待处理对象。

    Args:
        item: MinIO list_objects 或 stat_object 返回的对象。

    Returns:
        有效对象计划；目录或字段缺失时返回 None。
    """
    key = getattr(item, "object_name", None)
    if not key or getattr(item, "is_dir", False):
        return None
    return ObjectPlan(
        key=key,
        size=int(getattr(item, "size", 0) or 0),
        etag=getattr(item, "etag", None),
    )


async def _alist_objects(
    minio: MinioClient,
    *,
    bucket: str,
    prefix: str,
    recursive: bool,
    object_key: str | None,
    suffixes: Sequence[str],
    include: Sequence[str],
    exclude: Sequence[str],
    limit: int | None,
) -> tuple[list[ObjectPlan], Counter[str]]:
    """在事件循环外异步列出并筛选 MinIO 对象。

    Args:
        minio: MinIO 客户端。
        bucket: 存储桶名称。
        prefix: 对象键前缀。
        recursive: 是否递归列出前缀下的对象。
        object_key: 指定单对象时使用的完整对象键。
        suffixes: 允许的文件后缀。
        include: 包含的 glob 模式。
        exclude: 排除的 glob 模式。
        limit: 最终选取的对象数量上限。

    Returns:
        待入库对象列表和按跳过原因汇总的计数器。
    """
    # 指定 --object-key 时走 stat_object，只处理一个对象，适合失败后单文件重试。
    if object_key:
        items = [
            await asyncio.to_thread(minio.client.stat_object, bucket, object_key)
        ]
    else:

        def list_all() -> list[Any]:
            """同步读取 MinIO 对象列表。

            Returns:
                MinIO 返回的全部对象元数据。
            """
            # 先把 MinIO 的惰性 iterator 收集成 list，避免阻塞调用跨线程延迟读取。
            return list(
                minio.client.list_objects(
                    bucket_name=bucket,
                    prefix=prefix or None,  # 空前缀传 None，保持 MinIO 默认行为。
                    recursive=recursive,    # 默认递归扫描子目录，可用 --no-recursive 关闭。
                )
            )

        # MinIO SDK 是同步阻塞 API，放到线程池执行，不阻塞 asyncio 事件循环。
        items = await asyncio.to_thread(list_all)
    return _filter_objects(
        items,
        prefix=prefix,
        suffixes=suffixes,
        include=include,
        exclude=exclude,
        limit=limit,
    )


def _filter_objects(
    items: Iterable[Any],
    *,
    prefix: str,
    suffixes: Sequence[str],
    include: Sequence[str],
    exclude: Sequence[str],
    limit: int | None,
) -> tuple[list[ObjectPlan], Counter[str]]:
    """筛选已经读取的 MinIO 对象元数据。

    Args:
        items: MinIO 对象元数据迭代器。
        prefix: 当前查询前缀。
        suffixes: 允许的文件后缀。
        include: 包含的 glob 模式。
        exclude: 排除的 glob 模式。
        limit: 最终选取的对象数量上限。

    Returns:
        待入库对象列表和按跳过原因汇总的计数器。

    Raises:
        ValueError: limit 为负数时抛出。
    """
    # --limit 用于小批量试跑；负数没有业务含义，直接拒绝避免静默处理异常。
    if limit is not None and limit < 0:
        raise ValueError("--limit 不能为负数")
    # stats 按跳过原因计数，便于根据预演/筛选日志判断文件为什么没被选中。
    stats: Counter[str] = Counter()
    # selected 保存最终真正进入入库流程的对象。
    selected: list[ObjectPlan] = []
    for item in items:
        stats["discovered"] += 1  # MinIO 返回的每一条元数据都算一次发现。
        plan = _object_plan(item)
        if plan is None:
            stats["directory"] += 1  # 目录占位或字段缺失，不能下载成文件。
            continue
        if plan.size <= 0:
            stats["empty"] += 1  # 空文件没有可切分内容。
            continue
        if not _is_ingestible(plan.key, suffixes):
            stats["suffix_or_internal"] += 1  # 后缀不允许，或属于内部目录。
            continue
        if include and not _matches_patterns(plan.key, prefix, include):
            stats["include"] += 1  # 显式 include 未命中。
            continue
        if exclude and _matches_patterns(plan.key, prefix, exclude):
            stats["exclude"] += 1  # 命中显式 exclude，按用户要求排除。
            continue
        selected.append(plan)
        # limit 统计的是“最终选中的文件数”，不是 MinIO 扫描过的原始对象数。
        if limit is not None and len(selected) >= limit:
            break
    stats["selected"] = len(selected)
    return selected, stats


async def _ingest_one(
    *,
    minio: MinioClient,
    ingestor: DocumentIngestor,
    chunker: MarkdownChunkSplitter,
    bucket: str,
    object_name: str,
    collection: str,
    pipeline_id: str,
) -> IngestionResult:
    """下载单个 Markdown 对象并执行增量入库。

    Args:
        minio: MinIO 客户端。
        ingestor: 增量入库服务。
        chunker: Markdown 父子块切分器。
        bucket: 存储桶名称。
        object_name: 完整对象键。
        collection: 目标 Milvus 集合。
        pipeline_id: 解析和切分配置指纹。

    Returns:
        单个对象的入库结果。
    """
    # 每个对象使用独立临时目录，避免同名文件并发/串行处理时互相覆盖；退出 with 后自动删除。
    with tempfile.TemporaryDirectory(prefix="minio-md-") as tmp_dir:
        # 保留对象原后缀最重要：Parser 依赖后缀选择 TextLoader，未知后缀统一按 .md 处理。
        suffix = Path(object_name).suffix.lower()
        if suffix not in _INGEST_SUFFIXES:
            suffix = ".md"
        # DocumentIngestor 会读取 file_path 并生成正式对象 source{suffix}，这里保持同名语义。
        local_path = Path(tmp_dir) / f"source{suffix}"
        # minio.fget_object 是阻塞 IO，放到线程执行，避免阻塞事件循环。
        await asyncio.to_thread(
            minio.download_file, bucket, object_name, local_path
        )
        # SHA-256 作为文件内容指纹，比 ETag 更稳定，用于判断是否需要重新切分/重算向量。
        digest = await asyncio.to_thread(_sha256_file, local_path)

        async def load_chunks(staged_url: str) -> list[ParentChildChunks]:
            """切分本地 Markdown 下载文件。

            Args:
                staged_url: DocumentIngestor 生成的暂存 URL；Markdown 路径不需要使用。

            Returns:
                按文档顺序排列的父子块列表。
            """
            # Markdown 直接从本地临时文件解析；staged_url 只给 PDF/MinerU 路径使用。
            del staged_url
            documents = await asyncio.to_thread(_parse_md, local_path, object_name)
            # MarkdownChunkSplitter 包含多次 embedding 调用和语义切分，放到线程执行。
            return await asyncio.to_thread(_split_documents, documents, chunker)

        # 委托 DocumentIngestor 处理幂等判断、manifest 标记、向量复用、 Milvus upsert/delete。
        return await ingestor.ingest(
            collection=collection,
            bucket=bucket,
            file_name=object_name,
            file_path=local_path,
            file_sha256=digest,
            pipeline_id=pipeline_id,
            load_chunks=load_chunks,
        )


def _parse_md(local_path: Path, object_name: str) -> list[Document]:
    """解析 Markdown 文件并写入稳定的来源元数据。

    Args:
        local_path: 已下载的本地 Markdown 文件。
        object_name: MinIO 中的完整对象键。

    Returns:
        带有 source、page 和 source_object 元数据的文档列表。
    """
    # TextLoader 根据本地 .md 文件读取内容，返回 LangChain Document 列表。
    documents = Parser(str(local_path)).parse()
    for document in documents:
        # source 必须写 MinIO 对象键，不能写临时路径；MarkdownChunkSplitter 会据此生成 file_name。
        document.metadata["source"] = object_name
        # Markdown 没有页码语义，统一补 page=0；切分器内部会转成 1，避免 metadata 缺失报错。
        document.metadata.setdefault("page", 0)
        # source_object 作为额外溯源字段写入 chunk_metadata，便于后续定位 MinIO 对象。
        document.metadata["source_object"] = object_name
    return documents


def _split_documents(
    documents: list[Document], chunker: MarkdownChunkSplitter
) -> list[ParentChildChunks]:
    """切分全部文档并展平父子块列表。

    Args:
        documents: 已解析的文档列表。
        chunker: Markdown 父子块切分器。

    Returns:
        所有文档的父子块列表。
    """
    return [
        chunks
        for document in documents
        for chunks in chunker.split_text(document)
    ]


def _sha256_file(path: Path) -> str:
    """流式计算文件的 SHA-256。

    Args:
        path: 本地文件路径。

    Returns:
        文件内容的 SHA-256 十六进制字符串。
    """
    # 使用增量 SHA-256，避免一次性把大文件读入内存。
    digest = hashlib.sha256()
    with path.open("rb") as file:
        # 每次读取 1 MiB，在大文件和内存占用之间取平衡。
        while block := file.read(1024 * 1024):
            digest.update(block)
    # hexdigest 返回 64 位十六进制字符串，作为 DocumentIngestor 的 file_sha256。
    return digest.hexdigest()


async def _probe_embedding_dim(embedding: Any) -> int:
    """探测当前嵌入模型输出的向量维度。

    Args:
        embedding: 项目配置的嵌入模型。

    Returns:
        查询文本的向量维度。

    Raises:
        RuntimeError: 嵌入服务未返回有效向量时抛出。
    """
    # 固定探针文本即可获得模型输出长度；不依赖具体语义，也不写入 Milvus。
    vectors = await embedding.aembed_documents(["dimension probe"])
    # OpenAI 兼容接口异常时可能返回空列表或空向量，必须显式拦截，否则后续维度比较会误导。
    if len(vectors) != 1 or not vectors[0]:
        raise RuntimeError("嵌入服务未返回有效的探测向量")
    # 向量长度就是 Milvus FLOAT_VECTOR 建集合时需要的 dim。
    return len(vectors[0])


def _dense_dim(description: dict[str, Any]) -> int:
    """从 Milvus 集合描述中读取 dense_vector 的维度。

    Args:
        description: describe_collection 返回的集合描述。

    Returns:
        dense_vector 字段的维度。

    Raises:
        ValueError: 集合描述中没有 dense_vector 或维度字段时抛出。
    """
    for field in description.get("fields", []):
        # 本脚本只写入 dense_vector；BM25 的 sparse_vector 没有固定 dim，不能拿来比较。
        if field.get("name") != "dense_vector":
            continue
        # 兼容 pymilvus 不同版本：dim 可能出现在 field/params/type_params 中。
        for container in (field, field.get("params") or {}, field.get("type_params") or {}):
            value = container.get("dim")
            if value is not None:
                # Milvus 要求 dim 为整数；强制转换可避免字符串配置导致误判。
                return int(value)
        break
    raise ValueError("集合描述中找不到 dense_vector 的维度")


async def _preflight_dimensions(
    embedding: Any,
    milvus: Any,
    *,
    collection: str,
    create_collection: bool,
) -> int:
    """在写库前确认查询向量与 Milvus 稠密向量维度一致。

    Args:
        embedding: 项目配置的嵌入模型。
        milvus: Milvus 客户端。
        collection: 目标集合名称。
        create_collection: 集合不存在时是否创建。

    Returns:
        当前嵌入模型输出的向量维度。

    Raises:
        RuntimeError: 已有集合的向量维度与嵌入模型不一致时抛出。
    """
    # dim 是当前 embedding 模型每条向量实际长度，必须在任何下载/写库前确定。
    dim = await _probe_embedding_dim(embedding)
    # 已有集合的 schema 不能原地改维度；只读描述并比较，绝不让不匹配请求进入 Milvus search/upsert。
    if await milvus.has_collection(collection_name=collection):
        description = await milvus.client.describe_collection(collection_name=collection)
        # collection_dim 是集合 dense_vector 字段声明的维度。
        collection_dim = _dense_dim(description)
        if collection_dim != dim:
            raise RuntimeError(
                f"向量维度不匹配：集合 {collection} 的 dense_vector 是 {collection_dim} 维，"
                f"当前嵌入模型 {embedding.model_name} 返回 {dim} 维。"
                "请改用匹配模型、选择匹配集合，或新建集合后重导。"
            )
        logger.info("维度预检通过: 集合=%s 维度=%d", collection, dim)
        return dim

    # 默认不替用户隐式建集合，避免拼错 collection 名时悄悄生成空知识库。
    if not create_collection:
        raise RuntimeError(
            f"Milvus 集合 {collection} 不存在；确认集合名或使用 --create-collection。"
        )
    # 只有显式授权时才按探测到的真实维度创建集合，从源头避免 1024/4096 不一致。
    await milvus.create_collection(collection_name=collection, dim=dim)
    logger.info("已创建 Milvus 集合: 集合=%s 维度=%d", collection, dim)
    return dim


def _build_pipeline_id(args: argparse.Namespace) -> str:
    """根据解析和切分参数生成流水线指纹。

    Args:
        args: 命令行参数。

    Returns:
        流水线配置的 SHA-256 指纹。
    """
    # revision 是手动递增开关；后缀和每个切块参数都进入指纹，确保参数变化后强制重切重导。
    return fingerprint(
        args.pipeline_revision,
        ".md",
        str(args.parent_chunk_size),      # 父块最大字符数。
        str(args.parent_min_chunk_size),  # 父块语义切分最小字符数。
        str(args.child_chunk_size),       # 子块最大字符数。
        str(args.child_min_chunk_size),   # 子块语义切分最小字符数。
        str(args.chunk_overlap_rate),     # 相邻块重叠比例。
    )


def _build_embedding_id(embedding: Any, args: argparse.Namespace) -> str:
    """根据嵌入配置生成指纹。

    Args:
        embedding: 项目配置的嵌入模型。
        args: 命令行参数。

    Returns:
        嵌入配置的 SHA-256 指纹。
    """
    # URL 不同可能对应不同部署的同一模型名，revision 用于模型权重/维度变化但名称不变的情况。
    return fingerprint(
        embedding.model_name,
        embedding.base_url,
        args.embedding_revision,
    )


def _make_minio_client(args: argparse.Namespace) -> MinioClient:
    """根据命令行参数和环境变量创建 MinIO 客户端。

    Args:
        args: 命令行参数。

    Returns:
        已初始化的 MinIO 客户端。

    Raises:
        ValueError: 未提供 MinIO endpoint 时抛出。
    """
    # 配置优先级：命令行 > 环境变量 > 本地默认值。
    endpoint = (
        args.minio_endpoint
        or os.environ.get("MINIO_ENDPOINT")
        or "127.0.0.1:9000"
    )
    # secure 决定 MinIO SDK 使用 http 还是 https；--minio-secure 可覆盖环境变量。
    secure = args.minio_secure or _env_bool("MINIO_SECURE")
    return MinioClient(
        endpoint=endpoint,
        # 密钥只从环境变量读取，不写入命令行，避免出现在 shell history/进程列表。
        access_key=os.environ.get("MINIO_ACCESS_KEY", "minioadmin"),
        secret_key=os.environ.get("MINIO_SECRET_KEY", "minioadmin"),
        secure=secure,
    )


async def run(args: argparse.Namespace) -> int:
    """执行从 MinIO 到 Milvus 的批量入库流程。

    Args:
        args: 已解析的命令行参数。

    Returns:
        进程退出码：成功为 0，部分或全部对象失败为 1，配置错误为 2。

    Raises:
        RuntimeError: 维度预检失败时抛出。
        ValueError: 参数不合法时抛出。
    """
    # suffixes 决定哪些 MinIO 对象会被当作 Markdown 源文件。
    suffixes = _normalize_suffixes(args.suffix)
    # dry-run 承诺不写任何外部系统，因此禁止同时传入会创建集合的开关。
    if args.dry_run and args.create_collection:
        raise ValueError("--dry-run 不能与 --create-collection 同时使用")

    minio = _make_minio_client(args)
    # 预演模式只列对象，不构造 embedding/Milvus 客户端，也不触发网络写操作。
    if args.dry_run:
        plans, stats = await _alist_objects(
            minio,
            bucket=args.bucket,
            prefix=args.prefix,
            recursive=not args.no_recursive,
            object_key=args.object_key,
            suffixes=suffixes,
            include=args.include,
            exclude=args.exclude,
            limit=args.limit,
        )
        for plan in plans:
            logger.info(
                "预演: bucket=%s key=%s size=%d etag=%s",
                args.bucket, plan.key, plan.size, plan.etag,
            )
        logger.info("预演汇总: %s", dict(stats))
        return 0  # 预演没有异常，返回成功

    # 两类客户端都复用工厂函数，保证与在线检索使用同一套配置。
    embedding = build_embedding_from_env()
    milvus = build_milvus_client_from_env(args.milvus_url)
    try:
        # 失败短路：维度不匹配时不在下载/写库上浪费时间，也不产生半成品数据。
        await _preflight_dimensions(
            embedding,
            milvus,
            collection=args.collection,
            create_collection=args.create_collection,
        )
        # --limit 0 是安全探针：只验证配置、网络和维度，不列举/下载对象。
        if args.limit == 0:
            logger.info("预检完成，按 --limit 0 要求跳过对象处理")
            return 0  # 只做预检，返回成功

        # plans 是真正要入库的对象；stats 记录每类跳过原因，便于发现过滤条件写错。
        plans, stats = await _alist_objects(
            minio,
            bucket=args.bucket,
            prefix=args.prefix,
            recursive=not args.no_recursive,
            object_key=args.object_key,
            suffixes=suffixes,
            include=args.include,
            exclude=args.exclude,
            limit=args.limit,
        )
        logger.info("对象筛选汇总: %s", dict(stats))
        if not plans:
            logger.warning("没有匹配的对象")
            return 0  # 无事可做，返回成功

        # 同一个 chunker 复用给所有文件；切分参数已纳入 pipeline_id。
        chunker = MarkdownChunkSplitter(
            embedding_model=embedding,
            parent_chunk_size=args.parent_chunk_size,
            parent_min_chunk_size=args.parent_min_chunk_size,
            child_chunk_size=args.child_chunk_size,
            child_min_chunk_size=args.child_min_chunk_size,
            chunk_overlap_rate=args.chunk_overlap_rate,
        )
        # 同一个 ingestor 复用给所有文件，使其进程内文档锁和状态保持一致。
        ingestor = DocumentIngestor(
            minio,
            milvus,
            embedding.aembed_documents,
            embedding_id=_build_embedding_id(embedding, args),
        )
        # pipeline_id 与文件 SHA-256 一起决定是否需要重新解析/切分；embedding 变化由 embedding_id 单独追踪。
        pipeline_id = _build_pipeline_id(args)

        # results 按 created/updated/unchanged/failed 统计最终处理结果。
        results: Counter[str] = Counter()
        for plan in plans:
            try:
                result = await _ingest_one(
                    minio=minio,
                    ingestor=ingestor,
                    chunker=chunker,
                    bucket=args.bucket,
                    object_name=plan.key,
                    collection=args.collection,
                    pipeline_id=pipeline_id,
                )
            except EmptyDocumentError as exc:
                # 空文档是业务异常：文件能下载但没有可入库正文，不继续写 Milvus。
                results["failed"] += 1
                logger.error("对象无有效内容: %s: %s", plan.key, exc)
                # --fail-fast 下立即返回非零码，便于 CI/批处理尽早停下。
                if args.fail_fast:
                    return 1
                continue
            except Exception:
                # 默认单文件失败隔离：网络抖动或单个坏文件不影响后续对象。
                results["failed"] += 1
                logger.exception("对象入库失败: %s", plan.key)
                # 显式打开 --fail-fast 时保留原始异常栈，交 main() 统一返回错误码。
                if args.fail_fast:
                    raise
                continue

            results[result.status] += 1
            logger.info(
                "入库完成: object=%s status=%s parents=%d children=%d url=%s",
                plan.key, result.status, result.parent_count,
                result.child_count, result.url,
            )

        logger.info("入库汇总: %s", dict(results))
        # 只要有任一对象失败就返回 1，方便上层调度系统发现批次未完全成功。
        return 1 if results["failed"] else 0
    finally:
        # 无论成功、失败还是提前返回，都释放 async gRPC 连接。
        await milvus.close()


def main() -> None:
    """程序入口，解析参数并运行批量入库。"""
    # argparse 负责校验参数形态并生成 --help 文档。
    args = build_parser().parse_args()
    logging.basicConfig(
        # 未知日志级别回退到 INFO，避免用户输入拼写错误导致脚本直接崩溃。
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        # 顶层只创建一次事件循环，所有异步 IO 在 run() 内串行编排。
        code = asyncio.run(run(args))
    except KeyboardInterrupt:
        # 130 是 Unix 习惯的 SIGINT 退出码，区别于普通业务失败。
        logger.warning("用户中断入库")
        code = 130
    except (RuntimeError, ValueError) as exc:
        # 配置错误和维度预检失败属于“运行前失败”，统一返回 2。
        logger.error("配置或预检失败: %s", exc)
        code = 2
    sys.exit(code)


if __name__ == "__main__":
    main()
