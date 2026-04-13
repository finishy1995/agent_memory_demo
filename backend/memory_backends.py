# -*- coding: utf-8 -*-
"""
记忆后端：按 backend（mongodb / postgres）构造 mem0 Memory。
Embedding 使用 monkey-patch 实现 Voyage 4 Shared Embedding Space：
  - 写入（add）使用 EMBED_MODEL_WRITE（精度优先）
  - 查询（search）使用 EMBED_MODEL_QUERY（延迟/成本优先）
custom_fact_extraction_prompt 使用 config.CUSTOM_FACT_EXTRACTION_PROMPT（通用事实抽取）。
"""

import os

from config import (
    CUSTOM_FACT_EXTRACTION_PROMPT,
    EMBEDDING_API_KEY,
    EMBEDDING_BASE_URL,
    EMBEDDING_DIMS,
    EMBED_MODEL_QUERY,
    EMBED_MODEL_WRITE,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    MONGODB_URI,
    POSTGRES_URI,
)

# ============ Monkey-patch: Voyage 4 Shared Embedding Space ============
import mem0.embeddings.openai as _openai_emb

_OriginalEmbed = _openai_emb.OpenAIEmbedding


class _PatchedOpenAIEmbedding(_OriginalEmbed):
    def embed(self, text, memory_action=None):
        text = text.replace("\n", " ")

        if memory_action == "add":
            model = EMBED_MODEL_WRITE
            input_type = "document"
        else:
            model = EMBED_MODEL_QUERY
            input_type = "query"

        response = self.client.embeddings.create(
            input=[text],
            model=model,
            extra_body={"input_type": input_type},
        )
        return response.data[0].embedding


_openai_emb.OpenAIEmbedding = _PatchedOpenAIEmbedding
# ============ Patch 结束 ============


def _embedder_config():
    return {
        "provider": "openai",
        "config": {
            "model": EMBED_MODEL_WRITE,
            "api_key": EMBEDDING_API_KEY,
            "openai_base_url": EMBEDDING_BASE_URL,
            "embedding_dims": EMBEDDING_DIMS,
        },
    }


def _llm_config():
    return {
        "provider": "openai",
        "config": {
            "model": LLM_MODEL,
            "api_key": LLM_API_KEY,
            "openai_base_url": LLM_BASE_URL,
            "temperature": 0.2,
            "max_tokens": 2000,
        },
    }


def get_mongodb_config():
    return {
        "custom_fact_extraction_prompt": CUSTOM_FACT_EXTRACTION_PROMPT,
        "vector_store": {
            "provider": "mongodb",
            "config": {
                "db_name": "mem0_agent_memory",
                "collection_name": "extracted_memories",
                "mongo_uri": MONGODB_URI,
                "embedding_model_dims": EMBEDDING_DIMS,
            },
        },
        "embedder": _embedder_config(),
        "llm": _llm_config(),
    }


def get_postgres_config():
    connection_string = POSTGRES_URI or ""
    if connection_string and "sslmode=" not in connection_string:
        connection_string = connection_string.rstrip("/") + "?sslmode=require"
    return {
        "custom_fact_extraction_prompt": CUSTOM_FACT_EXTRACTION_PROMPT,
        "vector_store": {
            "provider": "pgvector",
            "config": {
                "connection_string": connection_string,
                "collection_name": "mem0_memories",
                "embedding_model_dims": EMBEDDING_DIMS,
            },
        },
        "embedder": _embedder_config(),
        "llm": _llm_config(),
    }


def create_memory_for_backend(backend: str):
    os.environ.setdefault("OPENAI_AGENTS_DISABLE_TRACING", "true")
    os.environ["OPENAI_API_KEY"] = LLM_API_KEY
    from mem0 import Memory
    if backend == "mongodb":
        config = get_mongodb_config()
    elif backend == "postgres":
        config = get_postgres_config()
    else:
        raise ValueError(f"Unknown backend: {backend}")
    return Memory.from_config(config)
