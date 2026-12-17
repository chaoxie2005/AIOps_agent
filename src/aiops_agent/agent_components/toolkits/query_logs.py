"""使用 Grafana Loki HTTP API 查询指定时间窗口内的日志。"""

import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool


@tool
def query_logs(query: str, minutes: int = 10, limit: int = 20) -> dict:
    """查询最近 N 分钟内匹配 LogQL 表达式的日志。

    服务地址从环境变量 LOKI_URL 读取，也支持从项目的 .env 文件加载。
    LogQL 使用标签选择器过滤日志流，再用管道表达式过滤内容，例如
    {job="aiops-agent"} |= "ERROR" 表示查询 job 为 aiops-agent 且包含 ERROR 的日志；
    {__name__!=""} 可匹配所有日志流。

    Args:
        query: LogQL 查询表达式，例如 {job="aiops-agent"} |= "ERROR"。
        minutes: 查询最近多少分钟，范围 1 到 1440，默认 10。时间窗口在工具内部计算，无需传入时间戳。
        limit: 最多返回的日志条数，范围 1 到 1000，默认 20。

    Returns:
        Loki query_range 响应的 data 字段，通常包含 resultType 和 result；不自动获取后续分页。

    Raises:
        ValueError: query、minutes 或 limit 不合法，缺少 LOKI_URL，或 Loki 返回非 success 状态。
        requests.RequestException: Loki 请求失败或响应超时。
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query 必须是非空字符串")
    if not 1 <= minutes <= 1440:
        raise ValueError("minutes 必须在 1 到 1440 之间")
    if not 1 <= limit <= 1000:
        raise ValueError("limit 必须在 1 到 1000 之间")

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    base_url = os.getenv("LOKI_URL", "").strip().rstrip("/")
    if not base_url:
        raise ValueError("请先在 .env 中设置 LOKI_URL，例如 http://localhost:3100")

    end = time.time_ns()
    start = end - minutes * 60 * 1_000_000_000
    response = requests.get(
        f"{base_url}/loki/api/v1/query_range",
        params={
            "query": query,
            "start": str(start),
            "end": str(end),
            "limit": limit,
            "direction": "backward",
        },
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        raise ValueError(f"Loki 查询失败: {payload.get('error') or payload.get('status')}")
    result = payload.get("data")
    if not isinstance(result, dict):
        raise ValueError("Loki 响应缺少 data 对象")
    return result
