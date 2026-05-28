# -*- coding: utf-8 -*-
"""
记忆元数据维度定义与 LLM 抽取。
memory_metadata 为各维度 0~1 的浮点分数字段（0 最差，1 最好），数值统一保留小数点后 1 位。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from config import (
    MEMORY_METADATA_EXTRACT_SYSTEM_PROMPT_PREFIX,
    MEMORY_METADATA_EXTRACT_SYSTEM_PROMPT_SUFFIX,
)

logger = logging.getLogger(__name__)

CUSTOM_CATEGORIES: List[dict[str, str]] = [
    {"importance": "该记忆对用户的重要程度（0=无关紧要 1=非常重要，如个人身份、核心偏好等）"},
    {"confidence": "对该记忆准确性的置信度（0=非常不确定 1=非常确定）"},
    {"emotion": "用户在该对话中的整体情绪（0=很负面 1=很正面）"},
    {"relevance": "该记忆与用户核心需求的相关性（0=完全不相关 1=高度相关）"},
    {"engagement": "用户对当前对话的投入与专注度（0=心不在焉 1=很投入）"},
]

CATEGORY_VALUE_KIND: Dict[str, str] = {}
for _item in CUSTOM_CATEGORIES:
    for _k in _item:
        CATEGORY_VALUE_KIND[_k] = "score"


def allowed_category_keys() -> List[str]:
    keys: List[str] = []
    for item in CUSTOM_CATEGORIES:
        keys.extend(item.keys())
    return keys


def default_category_key() -> str:
    keys = allowed_category_keys()
    return keys[0] if keys else "importance"


def is_allowed_category(key: str) -> bool:
    return key in set(allowed_category_keys())


def _clamp01(x: Any) -> float:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return 0.5
    if f != f:  # NaN
        return 0.5
    return max(0.0, min(1.0, f))


def _score01(x: Any) -> float:
    return round(_clamp01(x), 1)


def neutral_score_metadata() -> Dict[str, float]:
    return {k: _score01(0.5) for k in allowed_category_keys()}


def _category_descriptions_for_prompt() -> str:
    lines: List[str] = []
    for item in CUSTOM_CATEGORIES:
        for k, v in item.items():
            lines.append(f"  - {k} (0~1，保留一位小数): {v}")
    return "\n".join(lines)


def memory_metadata_value_is_present(val: Any) -> bool:
    if val is None or val is False:
        return False
    if isinstance(val, bool):
        return val is True
    if isinstance(val, (int, float)):
        if isinstance(val, float) and val != val:
            return False
        return 0.0 <= float(val) <= 1.0
    if isinstance(val, str):
        return bool(val.strip())
    return True


def finalize_score_metadata(partial: Dict[str, Any]) -> Dict[str, float]:
    out = neutral_score_metadata()
    if not isinstance(partial, dict):
        return out
    for k, v in partial.items():
        if not is_allowed_category(k):
            continue
        if CATEGORY_VALUE_KIND.get(k) == "score":
            out[k] = _score01(v)
    return out


def normalize_memory_metadata_dict(raw: Dict[str, Any], seed_text: str) -> Dict[str, float]:
    _ = seed_text
    if not isinstance(raw, dict):
        return neutral_score_metadata()
    return finalize_score_metadata(dict(raw))


def _memory_metadata_extract_system_prompt() -> str:
    return (
        MEMORY_METADATA_EXTRACT_SYSTEM_PROMPT_PREFIX
        + _category_descriptions_for_prompt()
        + MEMORY_METADATA_EXTRACT_SYSTEM_PROMPT_SUFFIX
    )


def extract_memory_metadata_for_turn(
    user_message: str,
    assistant_reply: str = "",
    *,
    api_key: str,
    model: str,
    base_url: str = "",
) -> Dict[str, float]:
    """
    用 LLM 抽取 memory_metadata；未配置 key 时返回全 0.5 中性量表。
    已配置 key 时，抽取失败则抛出异常。
    """
    if not api_key:
        return neutral_score_metadata()
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url or None)
        if (assistant_reply or "").strip():
            user_content = f"【用户】\n{user_message}\n\n【助手】\n{assistant_reply}\n"
        else:
            user_content = f"【待归档内容】\n{user_message}\n"
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _memory_metadata_extract_system_prompt()},
                {"role": "user", "content": user_content},
            ],
            temperature=0.15,
            max_tokens=2000,
            timeout=30.0,
        )
        raw = (resp.choices[0].message.content or "").strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            si = raw.find("{")
            ei = raw.rfind("}")
            if si >= 0 and ei > si:
                data = json.loads(raw[si : ei + 1])
            else:
                raise
        if not isinstance(data, dict):
            raise ValueError("not a dict")
        return finalize_score_metadata(data)
    except Exception as e:
        raise RuntimeError(f"memory_metadata LLM 抽取失败: {e}") from e


def item_metadata_matches_category(item: dict, category: str) -> bool:
    if not is_allowed_category(category):
        return False
    meta = item.get("metadata") or {}
    if meta.get("memory_category") == category:
        return True
    mm = meta.get("memory_metadata")
    if not isinstance(mm, dict):
        return False
    if category not in mm:
        return False
    return memory_metadata_value_is_present(mm.get(category))
