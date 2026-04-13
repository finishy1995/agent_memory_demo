# -*- coding: utf-8 -*-
"""
MongoDB / Atlas 检索统一入口。

extracted_memories（mem0）— $vectorSearch（客户端嵌入 + 预过滤）+ 可选 Voyage rerank。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional

from config import (
    MONGODB_URI,
    VOYAGE_API_KEY,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------

class VoyageRerankError(RuntimeError):
    """Voyage rerank 未配置 key、参数非法或远端失败。"""


# ---------------------------------------------------------------------------
# 常量 — mem0 文档字段
# ---------------------------------------------------------------------------

_NUM_CANDIDATES_CAP = 10_000

_PROMOTED_PAYLOAD_KEYS = ("user_id", "agent_id", "run_id", "actor_id", "role")
_CORE_PAYLOAD_KEYS = {"data", "hash", "created_at", "updated_at", "id", *_PROMOTED_PAYLOAD_KEYS}

# ---------------------------------------------------------------------------
# 常量 — Voyage rerank
# ---------------------------------------------------------------------------

_VOYAGE_RERANK_MODEL = (os.getenv("VOYAGE_RERANK_MODEL") or "rerank-2.5").strip()
_VOYAGE_RERANK_DOC_MAX_CHARS = int(os.getenv("VOYAGE_RERANK_DOC_MAX_CHARS") or "4096")
_VOYAGE_RERANK_POOL_MULTIPLIER = max(1, int(os.getenv("VOYAGE_RERANK_POOL_MULTIPLIER") or "3"))
_VOYAGE_RERANK_POOL_MIN = max(1, int(os.getenv("VOYAGE_RERANK_POOL_MIN") or "10"))
_VOYAGE_RERANK_POOL_MAX = max(1, int(os.getenv("VOYAGE_RERANK_POOL_MAX") or "200"))


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _strip_query(query: Optional[str]) -> str:
    return (query or "").strip()


def _num_candidates(limit: int) -> int:
    lim = max(1, int(limit))
    return min(max(lim * 20, lim), _NUM_CANDIDATES_CAP)


def _build_vector_search_filter(
    user_id: Optional[str],
    agent_id: Optional[str],
    run_id: Optional[str],
    extra_filters: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    clauses: List[Dict[str, Any]] = []
    for field, val in (
        ("payload.user_id", user_id),
        ("payload.agent_id", agent_id),
        ("payload.run_id", run_id),
    ):
        if val is not None:
            clauses.append({field: val})
    if extra_filters:
        clauses.extend(
            {f"payload.{k}": v}
            for k, v in extra_filters.items()
            if v is not None and not isinstance(v, (dict, list))
        )
    if not clauses:
        return {}
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _raw_doc_to_memory_item(doc: dict) -> dict:
    payload = doc.get("payload") or {}
    item: Dict[str, Any] = {
        "id": str(doc.get("_id")),
        "memory": payload.get("data", "") or "",
        "hash": payload.get("hash"),
        "created_at": payload.get("created_at"),
        "updated_at": payload.get("updated_at"),
        "score": doc.get("score"),
    }
    for key in _PROMOTED_PAYLOAD_KEYS:
        if key in payload:
            item[key] = payload[key]
    extra = {k: v for k, v in payload.items() if k not in _CORE_PAYLOAD_KEYS}
    if extra:
        item["metadata"] = extra
    return item


def _docs_to_mem0_results(docs: List[dict], threshold: Optional[float]) -> List[dict]:
    out: List[dict] = []
    for doc in docs:
        item = _raw_doc_to_memory_item(doc)
        sc = item.get("score")
        if threshold is None or (isinstance(sc, (int, float)) and sc >= threshold):
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# 通用 Atlas $vectorSearch
# ---------------------------------------------------------------------------


def vector_search_with_mongodb(
    collection: Any,
    *,
    index_name: str,
    embedding_path: str = "embedding",
    limit: int = 10,
    query_vector: Optional[List[float]] = None,
    user_query: str = "",
    vector_filter: Optional[Dict[str, Any]] = None,
    result_project: Optional[Dict[str, Any]] = None,
    exclude_embedding: bool = True,
    score_meta: str = "vectorSearchScore",
) -> List[dict]:
    lim = max(1, int(limit))
    if query_vector is None and not _strip_query(user_query):
        return []

    stage: Dict[str, Any] = {
        "index": index_name,
        "path": embedding_path,
        "numCandidates": _num_candidates(lim),
        "limit": lim,
    }
    if query_vector is not None:
        stage["queryVector"] = query_vector
    else:
        stage["query"] = {"text": (user_query or "").strip()}
    if vector_filter is not None:
        stage["filter"] = vector_filter

    pipeline: List[Dict[str, Any]] = [
        {"$vectorSearch": stage},
        {"$set": {"score": {"$meta": score_meta}}},
    ]
    if result_project is not None:
        pipeline.append({"$project": result_project})
    elif exclude_embedding:
        pipeline.append({"$project": {"embedding": 0}})

    return list(collection.aggregate(pipeline))


# ---------------------------------------------------------------------------
# extracted_memories（mem0）向量检索
# ---------------------------------------------------------------------------


def _require_scope_ids(
    user_id: Optional[str],
    agent_id: Optional[str],
    run_id: Optional[str],
) -> None:
    if not any([user_id, agent_id, run_id]):
        raise ValueError("At least one of 'user_id', 'agent_id', or 'run_id' must be specified.")


def _get_collection_and_indexes(memory: Any) -> tuple[Any, str]:
    vs = memory.vector_store
    col = getattr(vs, "collection", None)
    if col is None:
        raise RuntimeError("MongoDB vector store collection is not initialized")
    return col, getattr(vs, "index_name", None) or f"{vs.collection_name}_vector_index"


def _embed_query(memory: Any, query: str) -> List[float]:
    embeddings = memory.embedding_model.embed(query, "search")
    if hasattr(embeddings, "tolist"):
        embeddings = embeddings.tolist()
    return embeddings


def vector_search_memories(
    memory: Any,
    query: str,
    *,
    user_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    run_id: Optional[str] = None,
    limit: int = 100,
    threshold: Optional[float] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """extracted_memories 纯向量检索：$vectorSearch + pre-filter。"""
    if not _strip_query(query):
        return {"results": []}
    _require_scope_ids(user_id, agent_id, run_id)
    col, index_name = _get_collection_and_indexes(memory)
    vfilter = _build_vector_search_filter(user_id, agent_id, run_id, dict(filters) if filters else None)
    qv = _embed_query(memory, query)
    vec_docs = vector_search_with_mongodb(
        col,
        index_name=index_name,
        embedding_path="embedding",
        limit=limit,
        query_vector=qv,
        vector_filter=vfilter,
        exclude_embedding=True,
        score_meta="vectorSearchScore",
    )
    return {"results": _docs_to_mem0_results(vec_docs[:limit], threshold)}


# ---------------------------------------------------------------------------
# Voyage rerank
# ---------------------------------------------------------------------------


def voyage_rerank_pool_size(final_limit: int) -> int:
    lim = max(1, int(final_limit))
    raw = max(lim * max(1, _VOYAGE_RERANK_POOL_MULTIPLIER), max(1, _VOYAGE_RERANK_POOL_MIN))
    cap = max(1, _VOYAGE_RERANK_POOL_MAX)
    return min(raw, cap, 1000)


def memory_item_text_for_rerank(item: dict) -> str:
    mx = max(256, _VOYAGE_RERANK_DOC_MAX_CHARS)
    m = (item.get("memory") or "").strip() if isinstance(item, dict) else ""
    return m[:mx] + "…" if len(m) > mx else m


def voyage_rerank_items_by_text(
    query: str,
    items: List[dict],
    *,
    top_k: int,
    text_from_item: Callable[[dict], str],
) -> List[dict]:
    if not items:
        return []
    q = _strip_query(query)
    if not q:
        raise VoyageRerankError("rerank query is empty")
    key = (VOYAGE_API_KEY or "").strip()
    if not key:
        raise VoyageRerankError("VOYAGE_API_KEY is not set")
    tk = max(1, min(int(top_k), len(items)))
    try:
        import voyageai
        client = voyageai.Client(api_key=key)
        texts = [text_from_item(d) for d in items]
        rr = client.rerank(q, texts, model=_VOYAGE_RERANK_MODEL, top_k=tk, truncation=True)
        out: List[dict] = []
        for r in rr.results:
            if 0 <= r.index < len(items):
                d = dict(items[r.index])
                d["rerank_score"] = float(r.relevance_score)
                d["score"] = float(r.relevance_score)
                out.append(d)
        if not out:
            raise VoyageRerankError("Voyage rerank returned no scored results")
        return out
    except VoyageRerankError:
        raise
    except Exception as e:
        raise VoyageRerankError(f"Voyage rerank failed: {e}") from e
