"""验证 MinIO Markdown 脚本能把单个文件送入增量入库器。"""

import asyncio
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document

from aiops_agent.rag_components.ingestion import IngestionResult
from aiops_agent.scrpits import ingest_minio_md_to_milvus as script


def test_single_markdown_object_reaches_ingestor(monkeypatch):
    """验证扫描、下载、解析、切分及入库交接时的参数和内容。"""
    content = b"# Test\n\nOne paragraph.\n"
    seen = {}

    class FakeMinio:
        """提供一个 Markdown 对象供脚本下载。"""

        def __init__(self):
            self.client = self

        def stat_object(self, bucket, key):
            seen["listed"] = (bucket, key)
            return SimpleNamespace(object_name=key, size=len(content), etag="etag", is_dir=False)

        def download_file(self, bucket, key, path):
            seen["downloaded"] = (bucket, key)
            path.write_bytes(content)

    class FakeEmbedding:
        """为预检提供固定维度，不访问外部模型。"""

        model_name = "test-embedding"
        base_url = "http://example.invalid/v1"

        async def aembed_documents(self, texts):
            return [[0.1, 0.2] for _ in texts]

    class FakeMilvus:
        """报告已存在的二元向量集合。"""

        def __init__(self):
            self.client = self
            self.closed = False

        async def has_collection(self, collection_name):
            seen["checked_collection"] = collection_name
            return True

        async def describe_collection(self, collection_name):
            return {"fields": [{"name": "dense_vector", "params": {"dim": 2}}]}

        async def close(self):
            self.closed = True

    class FakeChunker:
        """记录传入切分器的文档来源。"""

        def __init__(self, **kwargs):
            seen["chunker_embedding"] = kwargs["embedding_model"].model_name

        def split_text(self, document):
            seen["metadata"] = document.metadata
            return [{"parent": document, "children": [Document(page_content="One paragraph.")]}]

    class FakeIngestor:
        """执行 load_chunks 回调以覆盖真实解析和切分链路。"""

        def __init__(self, minio, milvus, embed, *, embedding_id):
            seen["ingestor_id"] = embedding_id

        async def ingest(self, *, collection, bucket, file_name, file_path,
                         file_sha256, pipeline_id, load_chunks):
            seen["ingest_args"] = (collection, bucket, file_name, file_sha256)
            seen["source_path"] = file_path
            seen["source_content"] = file_path.read_bytes()
            chunks = await load_chunks("unused-staged-url")
            seen["chunks"] = chunks
            return IngestionResult("created", file_name, "http://example.invalid/file.md", 1, 1)

    minio = FakeMinio()
    milvus = FakeMilvus()
    monkeypatch.setattr(script, "_make_minio_client", lambda args: minio)
    monkeypatch.setattr(script, "build_embedding_from_env", FakeEmbedding)
    monkeypatch.setattr(script, "build_milvus_client_from_env", lambda url: milvus)
    monkeypatch.setattr(script, "MarkdownChunkSplitter", FakeChunker)
    monkeypatch.setattr(script, "DocumentIngestor", FakeIngestor)

    args = script.build_parser().parse_args([
        "--bucket", "docs-bucket", "--collection", "new-collection",
        "--object-key", "guide.md", "--fail-fast",
    ])
    assert asyncio.run(script.run(args)) == 0
    assert seen["listed"] == seen["downloaded"] == ("docs-bucket", "guide.md")
    assert seen["checked_collection"] == "new-collection"
    assert seen["ingest_args"] == (
        "new-collection", "docs-bucket", "guide.md", sha256(content).hexdigest(),
    )
    assert seen["source_content"] == content
    assert seen["metadata"]["source"] == "guide.md"
    assert seen["metadata"]["page"] == 0
    assert seen["chunker_embedding"] == "test-embedding"
    assert len(seen["chunks"]) == 1
    assert not Path(seen["source_path"]).exists()
    assert milvus.closed
