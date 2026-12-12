# AIops_agent 评测集

本目录存放用于消融实验的离线评测集。

## v1

`v1/` 中的题目来自 Milvus 集合 `aiops_agent` 的实际入库文档。

生成时核对结果：

- Milvus 集合：`aiops_agent`
- 查询到的 child chunk 数：1010
- 唯一文档数：61
- `gold_doc_ids` 使用 Milvus 的 `parent_chunk_id`
- `source_docs` 使用 `child_metadata.file_name`

文件：

- `v1/compression.jsonl`：上下文压缩实验题目，5 条；
- `v1/sdom.jsonl`：RAG/SDOM 实验题目，10 条；
- `v1/manifest.json`：集合、文档数、生成日期和字段说明。

每行一个 JSON 对象，可直接按 JSONL 读取。

## v2

`v2/` 是字段命名规范化版本，数据与 `v1/` 相同，仅重命名字段并调整嵌套字段名称。旧版本保留用于复现既有实验结果。

字段变化：

- `gold_doc_ids` → `expected_doc_ids`
- `gold_answer` → `expected_answer`
- `source_docs` → `source_files`
- `dependency_type` → `dependency_pattern`
- `reference_subqueries` → `expected_subqueries`
- `reference_subqueries[].id` → `expected_subqueries[].subquery_id`
- `rewrite_expectation` → `expected_rewrite`
- `history` → `conversation_history`
- `tool_events[]._id` → `tool_events[].event_id`
- `tool_events[].content` → `tool_events[].output`
- `gold_facts` → `expected_facts`

文件：

- `v2/compression.jsonl`：上下文压缩实验题目，5 条；
- `v2/sdom.jsonl`：RAG/SDOM 实验题目，10 条；
- `v2/manifest.json`：版本、数据来源、字段映射和迁移说明。
