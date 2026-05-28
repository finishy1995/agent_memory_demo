# -*- coding: utf-8 -*-
"""
FastAPI 入口：POST /chat 接收用户消息，召回记忆、用 LLM 生成回复、写入记忆。
并提供 GET /logs/stream 用于前端实时展示服务端日志。
"""

import asyncio
import json
import logging
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, List, Literal, Optional, Tuple

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import (
    ASSISTANT_SYSTEM_PROMPT,
    CHAT_HISTORY_MAX_MESSAGES,
    CHAT_HISTORY_MAX_MSG_CHARS,
    CLASSIFY_SYSTEM,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    MONGODB_URI,
    VOYAGE_API_KEY,
)
from custom_categories import (
    allowed_category_keys,
    extract_memory_metadata_for_turn,
    is_allowed_category,
    item_metadata_matches_category,
    normalize_memory_metadata_dict,
)
from db_init import run_all as db_init_run_all
from memory_backends import create_memory_for_backend
from mongodb_search import (
    VoyageRerankError,
    memory_item_text_for_rerank,
    vector_search_memories,
    voyage_rerank_items_by_text,
    voyage_rerank_pool_size,
)

logger = logging.getLogger(__name__)
_memory_cache: Dict[str, Any] = {}

_llm_client: Optional[Any] = None


def _get_llm_client():
    global _llm_client
    if _llm_client is None:
        from openai import OpenAI
        _llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    return _llm_client

MEMORY_ADD_INFER = True

RECALL_LIMIT_LONG = 10
RECALL_LIMIT_SHORT = 10
RECALL_MAX_ITEMS = 15
RECALL_MAX_CHARS = 3000

LOG_BUFFER_MAX = 1000
_log_buffer: Deque[str] = deque(maxlen=LOG_BUFFER_MAX)
_log_lock = threading.Lock()


class LogBufferHandler(logging.Handler):
    """将日志写入 _log_buffer，便于 SSE 推送。"""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            with _log_lock:
                _log_buffer.append(msg)
        except Exception:
            pass


def _setup_log_stream():
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    h = LogBufferHandler()
    h.setLevel(logging.DEBUG)
    h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root.addHandler(h)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _setup_log_stream()
    db_init_run_all()
    yield
    _memory_cache.clear()


app = FastAPI(title="AI 记忆体 Demo", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


class ConversationHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    user_id: str = Field(default="user-1")
    session_id: Optional[str] = Field(default=None, description="当前会话 ID，用于短期记忆召回与写入")
    backend: str = Field(default="mongodb", description="mongodb | postgres")
    short_term_expiration_days: Optional[int] = Field(
        default=7, ge=1, le=365,
        description="短期记忆保留天数，判定为 short_term 时写入 expiration_time = now + N days",
    )
    recall_memory_vector: bool = Field(default=True, description="是否召回长期/短期向量记忆")
    memory_vector_filter_mode: Literal["pre-filter", "post-filter"] = Field(
        default="pre-filter",
        description="pre-filter：自定义 $vectorSearch 预过滤；post-filter：mem0 原生 memory.search",
    )
    use_reranker: bool = Field(
        default=False,
        description="对向量记忆启用 Voyage rerank；需配置 VOYAGE_API_KEY",
    )
    conversation_history: Optional[List[ConversationHistoryMessage]] = Field(
        default=None,
        description="当前 message 之前的对话（多轮连贯）；不含本轮用户输入。",
    )


class ChatResponse(BaseModel):
    reply: str
    recalled_memories: list = Field(default_factory=list)
    memory_type_this_turn: str = Field(default="long_term", description="本轮判定：long_term / short_term / zero_term")
    backend: str


# ---------- 记忆管理 API 的请求/响应模型 ----------
class MemorySearchQuery(BaseModel):
    query: str = Field(..., min_length=1)
    user_id: str = Field(default="user-1")
    agent_id: Optional[str] = Field(default=None)
    backend: str = Field(default="mongodb", description="mongodb | postgres")
    limit: int = Field(default=10, ge=1, le=100)
    memory_category: Optional[str] = Field(
        default=None,
        description="按 memory_metadata 该键存在且值非空过滤",
    )
    use_reranker: bool = Field(
        default=False,
        description="对检索结果启用 Voyage rerank；需配置 VOYAGE_API_KEY",
    )


class MemoryAddBody(BaseModel):
    content: str = Field(..., min_length=1)
    user_id: str = Field(default="user-1")
    agent_id: Optional[str] = Field(default=None)
    backend: str = Field(default="mongodb")
    session_id: Optional[str] = Field(default=None, description="短期记忆（会话）：用 session_id 区分")
    expiration_days: Optional[int] = Field(default=None, ge=1, le=365, description="短期记忆（过期）：N 天后过期")
    memory_type: Optional[str] = Field(default=None, description="procedural_memory 表示过程记忆")
    memory_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="直接覆盖抽取结果；合法键见 CUSTOM_CATEGORIES，值为 0~1 浮点数",
    )


class MemoryUpdateBody(BaseModel):
    new_content: str = Field(..., min_length=1)


class MemoryDeleteAllQuery(BaseModel):
    user_id: str = Field(default="user-1")
    agent_id: Optional[str] = Field(default=None)
    backend: str = Field(default="mongodb")


def _get_memory(backend: str):
    if backend not in _memory_cache:
        _memory_cache[backend] = create_memory_for_backend(backend)
    return _memory_cache[backend]


def _mongodb_search_memories(
    memory: Any,
    query: str,
    *,
    user_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    run_id: Optional[str] = None,
    limit: int = 100,
    filters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return vector_search_memories(
        memory,
        query,
        user_id=user_id,
        agent_id=agent_id,
        run_id=run_id,
        limit=limit,
        filters=filters,
    )


def _truncate_chat_message_text(text: str, max_chars: int) -> str:
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars]


def _normalize_conversation_history(
    history: Optional[List[ConversationHistoryMessage]],
) -> List[Dict[str, str]]:
    if not history:
        return []
    out: List[Dict[str, str]] = []
    for item in history:
        content = _truncate_chat_message_text(item.content, CHAT_HISTORY_MAX_MSG_CHARS)
        if not content:
            continue
        out.append({"role": item.role, "content": content})
    max_n = max(1, CHAT_HISTORY_MAX_MESSAGES)
    if len(out) > max_n:
        out = out[-max_n:]
    return out


def _build_messages(
    system_context: str,
    history: Optional[List[ConversationHistoryMessage]],
    current_user_message: str,
) -> List[Dict[str, str]]:
    prior = _normalize_conversation_history(history)
    return [
        {"role": "system", "content": system_context},
        *prior,
        {"role": "user", "content": current_user_message},
    ]


def _assistant_reply(
    user_message: str,
    recalled: list[str],
    *,
    conversation_history: Optional[List[ConversationHistoryMessage]] = None,
) -> str:
    if not LLM_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="未配置 LLM_API_KEY，无法生成回复",
        )
    client = _get_llm_client()

    if recalled:
        memory_block = "「相关记忆」:\n" + "\n".join("- " + m for m in recalled)
        system_context = ASSISTANT_SYSTEM_PROMPT + "\n\n" + memory_block
    else:
        system_context = ASSISTANT_SYSTEM_PROMPT

    messages = _build_messages(system_context, conversation_history, user_message)

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.3,
        timeout=30.0,
    )
    return (resp.choices[0].message.content or "").strip()


def _normalize_memory_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def _parse_expiration_time(metadata: Any) -> Optional[datetime]:
    if not isinstance(metadata, dict):
        return None
    exp = metadata.get("expiration_time")
    if exp is None:
        return None
    if isinstance(exp, datetime):
        return exp if exp.tzinfo else exp.replace(tzinfo=timezone.utc)
    if isinstance(exp, str):
        try:
            dt = datetime.fromisoformat(exp.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            return None
    return None


def _filter_and_pack_recalled(results: list[dict], now: datetime, *, include_expired: bool) -> list[str]:
    seen: set[str] = set()
    packed: list[str] = []
    for r in results or []:
        if not isinstance(r, dict):
            continue
        m = _normalize_memory_text(r.get("memory", "") or "")
        if not m or m in seen:
            continue
        exp = _parse_expiration_time(r.get("metadata"))
        if (not include_expired) and exp is not None and exp <= now:
            continue
        seen.add(m)
        packed.append(m)
    return packed


def _pack_recalled_memories(memory_lines: list[str]) -> list[str]:
    """去重并裁切记忆列表，受 RECALL_MAX_ITEMS / RECALL_MAX_CHARS 约束。"""
    out: list[str] = []
    seen: set[str] = set()
    total_chars = 0

    for m in memory_lines:
        if len(out) >= RECALL_MAX_ITEMS:
            break
        t = _normalize_memory_text(m)
        if not t or t in seen:
            continue
        n = len(m) + 2
        if total_chars + n > RECALL_MAX_CHARS:
            break
        seen.add(t)
        out.append(m)
        total_chars += n

    return out


def _memory_add_with_retry(memory: Any, messages: list[dict], *, infer: bool, kwargs: Dict[str, Any]) -> None:
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            memory.add(messages, infer=infer, **kwargs)
            return
        except Exception as e:
            last_err = e
            sleep_s = 0.2 * (2**attempt)
            time.sleep(sleep_s)
    raise last_err or RuntimeError("memory.add failed")


def _classify_memory_type(user_message: str) -> str:
    if not LLM_API_KEY:
        return "long_term"
    try:
        client = _get_llm_client()
        content = f"【用户】{user_message}\n"
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": CLASSIFY_SYSTEM},
                {"role": "user", "content": content},
            ],
            temperature=0.1,
            max_tokens=2000,
            timeout=30.0,
        )
        out = (resp.choices[0].message.content or "").strip().lower()
        return "short_term" if "short" in out else "long_term" if "long" in out else "zero_term"
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"记忆类型分类失败: {e}",
        ) from e


def _set_memory_metadata(meta: Dict[str, Any], mm: Dict[str, Any]) -> None:
    meta["memory_metadata"] = mm


def _category_filters_for_backend(_backend: str, memory_category: Optional[str]) -> Tuple[Dict[str, Any], bool]:
    if not memory_category or not str(memory_category).strip():
        return {}, False
    key = str(memory_category).strip()
    if not is_allowed_category(key):
        raise HTTPException(status_code=400, detail=f"无效的 memory_category: {key}")
    return {}, True


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, background_tasks: BackgroundTasks) -> ChatResponse:
    backend = (req.backend or "mongodb").strip().lower()
    if backend not in ("mongodb", "postgres"):
        raise HTTPException(status_code=400, detail="backend 只能是 mongodb 或 postgres")
    user_id = (req.user_id or "user-1").strip()
    session_id = (req.session_id or "").strip() or None
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message 不能为空")
    if req.use_reranker and not (VOYAGE_API_KEY or "").strip():
        raise HTTPException(
            status_code=400,
            detail="启用 rerank 时需配置环境变量 VOYAGE_API_KEY",
        )

    memory = _get_memory(backend)
    now = datetime.now(timezone.utc)
    long_results: list[dict] = []
    recall_mv = req.recall_memory_vector
    mem_filter_mode = req.memory_vector_filter_mode
    mongo_use_mem0_search = backend == "mongodb" and mem_filter_mode == "post-filter"

    mem_fetch_limit = voyage_rerank_pool_size(RECALL_LIMIT_LONG) if req.use_reranker else RECALL_LIMIT_LONG
    if recall_mv:
        try:
            if mongo_use_mem0_search or backend == "postgres":
                long_result = memory.search(
                    query=message,
                    user_id=user_id,
                    limit=mem_fetch_limit,
                )
            else:
                long_result = _mongodb_search_memories(
                    memory,
                    message,
                    user_id=user_id,
                    limit=mem_fetch_limit,
                )
            long_results = long_result.get("results", []) if isinstance(long_result, dict) else (long_result or [])
        except Exception as e:
            logger.error("长期记忆检索失败: %s", e, exc_info=True)
            raise HTTPException(status_code=502, detail=f"记忆检索失败: {e}") from e
        if req.use_reranker and long_results:
            try:
                long_results = voyage_rerank_items_by_text(
                    message,
                    long_results,
                    top_k=RECALL_LIMIT_LONG,
                    text_from_item=memory_item_text_for_rerank,
                )
            except VoyageRerankError as e:
                raise HTTPException(status_code=502, detail=str(e)) from e

    memory_lines: list[str] = []
    seen_mem: set[str] = set()
    for m in _filter_and_pack_recalled(long_results, now, include_expired=False):
        t = _normalize_memory_text(m)
        if not t or t in seen_mem:
            continue
        seen_mem.add(t)
        memory_lines.append(m)

    memory_type_this_turn = _classify_memory_type(message)

    recalled = _pack_recalled_memories(memory_lines)

    reply = _assistant_reply(message, recalled, conversation_history=req.conversation_history)

    if memory_type_this_turn == "zero_term":
        return ChatResponse(
            reply=reply,
            recalled_memories=recalled,
            memory_type_this_turn=memory_type_this_turn,
            backend=backend,
        )

    messages = [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]

    add_kwargs: Dict[str, Any] = {"user_id": user_id}
    add_kwargs["metadata"] = add_kwargs.get("metadata") or {}

    try:
        mm = extract_memory_metadata_for_turn(
            message, reply, api_key=LLM_API_KEY or "", model=LLM_MODEL, base_url=LLM_BASE_URL
        )
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    _set_memory_metadata(add_kwargs["metadata"], mm)

    if memory_type_this_turn == "short_term":
        if session_id:
            add_kwargs["run_id"] = session_id
        retention_days = req.short_term_expiration_days or 7
        expiration_time = datetime.now(timezone.utc) + timedelta(days=retention_days)
        add_kwargs["metadata"]["expiration_time"] = expiration_time

    store_backend = backend
    store_messages = messages
    store_infer = MEMORY_ADD_INFER
    store_kwargs = dict(add_kwargs)

    def _store():
        mem = _get_memory(store_backend)
        _memory_add_with_retry(mem, store_messages, infer=store_infer, kwargs=store_kwargs)

    background_tasks.add_task(_store)

    return ChatResponse(
        reply=reply,
        recalled_memories=recalled,
        memory_type_this_turn=memory_type_this_turn,
        backend=backend,
    )


@app.get("/health")
def health():
    return {"status": "ok"}


# -----------------------------------------------------
# ---------- 记忆管理操作：搜索、按 ID 操作 ---------
# -----------------------------------------------------
def _norm_backend(backend: str) -> str:
    b = (backend or "mongodb").strip().lower()
    if b not in ("mongodb", "postgres"):
        raise HTTPException(status_code=400, detail="backend 只能是 mongodb 或 postgres")
    return b


@app.get("/memory/by-session")
def memory_get_by_session(
    session_id: str = Query(..., min_length=1),
    user_id: Optional[str] = Query(None),
    agent_id: Optional[str] = Query(None),
    backend: str = Query("mongodb"),
    limit: int = Query(100, ge=1, le=500),
    include_expired: bool = Query(False, description="是否包含已过期的短期记忆"),
    memory_category: Optional[str] = Query(None),
) -> Dict[str, Any]:
    backend = _norm_backend(backend)
    memory = _get_memory(backend)
    try:
        kwargs = {"limit": limit}
        filters: Dict[str, Any] = {"run_id": session_id.strip()}
        if user_id and str(user_id).strip():
            filters["user_id"] = str(user_id).strip()
        if agent_id and str(agent_id).strip():
            filters["agent_id"] = str(agent_id).strip()
        cat_f, need_cat_pf = _category_filters_for_backend(backend, memory_category)
        if cat_f:
            filters.update(cat_f)
        if filters:
            kwargs["filters"] = filters
        result = memory.get_all(**kwargs)
    except Exception as e:
        logger.warning("memory.get_all(by-session) 失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    out = result if isinstance(result, dict) else {"results": result}
    results_list = out.get("results", []) if isinstance(out, dict) else []
    now = datetime.now(timezone.utc)
    filtered = []
    for item in results_list or []:
        if not isinstance(item, dict):
            continue
        exp = _parse_expiration_time(item.get("metadata"))
        if (not include_expired) and exp is not None and exp <= now:
            continue
        filtered.append(item)
    if need_cat_pf and (memory_category or "").strip():
        ck = str(memory_category).strip()
        filtered = [x for x in filtered if item_metadata_matches_category(x, ck)]
    out["results"] = filtered
    out["filtered_out_expired"] = (len(results_list or []) - len(filtered)) if not include_expired else 0
    return out


@app.get("/memory/by-user")
def memory_get_by_user(
    user_id: str = Query("user-1"),
    agent_id: Optional[str] = Query(None),
    backend: str = Query("mongodb"),
    limit: int = Query(100, ge=1, le=500),
    include_expired: bool = Query(False, description="是否包含已过期的短期记忆"),
    memory_category: Optional[str] = Query(None),
) -> Dict[str, Any]:
    backend = _norm_backend(backend)
    memory = _get_memory(backend)
    try:
        kwargs = {"limit": limit}
        filters: Dict[str, Any] = {"user_id": (user_id or "user-1").strip()}
        if agent_id and str(agent_id).strip():
            filters["agent_id"] = str(agent_id).strip()
        cat_f, need_cat_pf = _category_filters_for_backend(backend, memory_category)
        if cat_f:
            filters.update(cat_f)
        if filters:
            kwargs["filters"] = filters
        result = memory.get_all(**kwargs)
    except Exception as e:
        logger.warning("memory.get_all 失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    out = result if isinstance(result, dict) else {"results": result}
    results_list = out.get("results", []) if isinstance(out, dict) else []
    now = datetime.now(timezone.utc)
    filtered = []
    for item in results_list or []:
        if not isinstance(item, dict):
            continue
        exp = _parse_expiration_time(item.get("metadata"))
        if (not include_expired) and exp is not None and exp <= now:
            continue
        filtered.append(item)
    if need_cat_pf and (memory_category or "").strip():
        ck = str(memory_category).strip()
        filtered = [x for x in filtered if item_metadata_matches_category(x, ck)]
    out["results"] = filtered
    out["filtered_out_expired"] = (len(results_list or []) - len(filtered)) if not include_expired else 0
    return out


@app.post("/memory/search")
def memory_search(body: MemorySearchQuery) -> Dict[str, Any]:
    if body.use_reranker and not (VOYAGE_API_KEY or "").strip():
        raise HTTPException(
            status_code=400,
            detail="启用 rerank 时需配置环境变量 VOYAGE_API_KEY",
        )
    backend = _norm_backend(body.backend)
    memory = _get_memory(backend)
    agent_id = (body.agent_id or "").strip() or None
    cat_f, need_cat_pf = _category_filters_for_backend(backend, body.memory_category)
    fetch_limit = voyage_rerank_pool_size(body.limit) if body.use_reranker else body.limit
    try:
        if backend == "mongodb":
            result = _mongodb_search_memories(
                memory,
                body.query,
                user_id=(body.user_id or "user-1").strip(),
                agent_id=agent_id,
                limit=fetch_limit,
                filters=cat_f if cat_f else None,
            )
        else:
            result = memory.search(
                query=body.query,
                user_id=(body.user_id or "user-1").strip(),
                agent_id=agent_id,
                limit=fetch_limit,
                filters=cat_f if cat_f else None,
            )
    except Exception as e:
        logger.warning("memory.search 失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    out = result if isinstance(result, dict) else {"results": result}
    results_list = out.get("results", []) if isinstance(out, dict) else []
    now = datetime.now(timezone.utc)
    packed = _filter_and_pack_recalled(results_list, now, include_expired=False)
    packed_set = set(packed)
    if isinstance(out, dict):
        filtered_items = []
        for item in results_list or []:
            if isinstance(item, dict):
                m = _normalize_memory_text(item.get("memory", "") or "")
                if m and m in packed_set:
                    filtered_items.append(item)
        if need_cat_pf and (body.memory_category or "").strip():
            ck = str(body.memory_category).strip()
            filtered_items = [x for x in filtered_items if item_metadata_matches_category(x, ck)]
        dropped_from_raw = len(results_list or []) - len(filtered_items)
        if body.use_reranker and filtered_items:
            try:
                filtered_items = voyage_rerank_items_by_text(
                    body.query,
                    filtered_items,
                    top_k=body.limit,
                    text_from_item=memory_item_text_for_rerank,
                )
            except VoyageRerankError as e:
                raise HTTPException(status_code=502, detail=str(e)) from e
        elif len(filtered_items) > body.limit:
            filtered_items = filtered_items[: body.limit]
        out["results"] = filtered_items
        out["filtered_out_expired"] = dropped_from_raw
    return out


@app.get("/memory/{memory_id}")
def memory_get(
    memory_id: str,
    backend: str = Query("mongodb", description="mongodb | postgres"),
) -> Dict[str, Any]:
    backend = _norm_backend(backend)
    memory = _get_memory(backend)
    if not memory_id or not memory_id.strip():
        raise HTTPException(status_code=400, detail="memory_id 不能为空")
    try:
        out = memory.get(memory_id.strip())
    except Exception as e:
        logger.warning("memory.get 失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    if out is None:
        raise HTTPException(status_code=404, detail="记忆不存在")
    return out if isinstance(out, dict) else {"memory": out}


@app.patch("/memory/{memory_id}")
def memory_update(
    memory_id: str,
    body: MemoryUpdateBody,
    backend: str = Query("mongodb"),
) -> Dict[str, Any]:
    backend = _norm_backend(backend)
    memory = _get_memory(backend)
    if not memory_id or not memory_id.strip():
        raise HTTPException(status_code=400, detail="memory_id 不能为空")
    if not hasattr(memory, "update"):
        raise HTTPException(status_code=501, detail="当前后端不支持 update")
    try:
        memory.update(memory_id.strip(), body.new_content)
    except Exception as e:
        logger.warning("memory.update 失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    return {"status": "ok", "memory_id": memory_id}


@app.delete("/memory/{memory_id}")
def memory_delete(
    memory_id: str,
    backend: str = Query("mongodb"),
) -> Dict[str, Any]:
    backend = _norm_backend(backend)
    memory = _get_memory(backend)
    if not memory_id or not memory_id.strip():
        raise HTTPException(status_code=400, detail="memory_id 不能为空")
    try:
        memory.delete(memory_id.strip())
    except Exception as e:
        logger.warning("memory.delete 失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    return {"status": "ok", "memory_id": memory_id}


@app.delete("/memory")
def memory_delete_all(
    user_id: str = Query("user-1"),
    agent_id: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None, description="按 session_id 清空该会话记忆"),
    backend: str = Query("mongodb"),
) -> Dict[str, Any]:
    backend = _norm_backend(backend)
    memory = _get_memory(backend)
    try:
        kwargs: Dict[str, Any] = {"limit": 500}
        filters: Dict[str, Any] = {}
        if session_id and str(session_id).strip():
            filters["run_id"] = str(session_id).strip()
            if user_id and str(user_id).strip():
                filters["user_id"] = str(user_id).strip()
            if agent_id and str(agent_id).strip():
                filters["agent_id"] = str(agent_id).strip()
        else:
            filters["user_id"] = (user_id or "user-1").strip()
            if agent_id and str(agent_id).strip():
                filters["agent_id"] = str(agent_id).strip()
        if filters:
            kwargs["filters"] = filters
        result = memory.get_all(**kwargs)
        results_list = result.get("results", result) if isinstance(result, dict) else result
        ids: List[str] = []
        for item in results_list or []:
            if isinstance(item, dict):
                ids.append(item.get("id"))
            elif hasattr(item, "id"):
                ids.append(getattr(item, "id"))
        for mid in ids:
            if mid:
                memory.delete(mid)
    except Exception as e:
        logger.warning("memory delete_all 失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    return {"status": "ok", "deleted_count": len(ids)}


@app.post("/memory/add")
def memory_add(body: MemoryAddBody) -> Dict[str, Any]:
    backend = _norm_backend(body.backend)
    memory = _get_memory(backend)
    user_id = (body.user_id or "user-1").strip()
    agent_id = (body.agent_id or "").strip() or None
    messages = [{"role": "user", "content": body.content}]
    kwargs: Dict[str, Any] = {"user_id": user_id, "agent_id": agent_id}
    if body.session_id and body.session_id.strip():
        kwargs["run_id"] = body.session_id.strip()
    kwargs["metadata"] = kwargs.get("metadata") or {}
    if body.memory_metadata is not None:
        _set_memory_metadata(
            kwargs["metadata"],
            normalize_memory_metadata_dict(body.memory_metadata, body.content),
        )
    else:
        try:
            mm = extract_memory_metadata_for_turn(
                body.content, "", api_key=LLM_API_KEY or "", model=LLM_MODEL, base_url=LLM_BASE_URL
            )
        except RuntimeError as e:
            raise HTTPException(status_code=502, detail=str(e)) from e
        _set_memory_metadata(kwargs["metadata"], mm)
    if body.expiration_days is not None:
        expiration_time = datetime.now(timezone.utc) + timedelta(days=body.expiration_days)
        kwargs["metadata"]["expiration_time"] = expiration_time
        kwargs["metadata"]["expiration_date"] = expiration_time.strftime("%Y-%m-%d")
    if body.memory_type:
        kwargs["memory_type"] = body.memory_type.strip()
    try:
        result = memory.add(messages, infer=MEMORY_ADD_INFER, **kwargs)
    except Exception as e:
        logger.warning("memory.add 失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    return result if isinstance(result, dict) else {"results": [result]}


async def _logs_sse_generator():
    with _log_lock:
        lines = list(_log_buffer)
    last_n = len(lines)
    for line in lines:
        yield f"data: {json.dumps({'line': line})}\n\n"
    while True:
        await asyncio.sleep(0.3)
        with _log_lock:
            new_lines = list(_log_buffer)
        if len(new_lines) > last_n:
            for line in new_lines[last_n:]:
                yield f"data: {json.dumps({'line': line})}\n\n"
            last_n = len(new_lines)


@app.get("/logs/stream")
async def logs_stream():
    return StreamingResponse(
        _logs_sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
