# -*- coding: utf-8 -*-
"""
配置文件模块（config.py）
========================
从环境变量或 .env 读取配置；集中存放提示词字符串。
供 main / memory_backends / db_init / custom_categories 使用。
"""

import os
from pathlib import Path
from urllib.parse import urlparse

try:
    from dotenv import load_dotenv
    root_env = Path(__file__).resolve().parents[2] / ".env"
    if root_env.exists():
        load_dotenv(root_env)
    else:
        load_dotenv()
except ImportError:
    pass

# --- 向量库 ---
MONGODB_URI = os.getenv("MONGODB_URI", "")
POSTGRES_URI = os.getenv("POSTGRES_URI", "")
EMBEDDING_DIMS = 1024

# --- 多轮对话：请求携带的 conversation_history 截断（与 Mem0 retrieve 分离）---
CHAT_HISTORY_MAX_MESSAGES = int(os.getenv("CHAT_HISTORY_MAX_MESSAGES", "40"))
CHAT_HISTORY_MAX_MSG_CHARS = int(os.getenv("CHAT_HISTORY_MAX_MSG_CHARS", "4096"))

# --- LLM（OpenAI 兼容 API）---
def _normalize_openai_base_url(raw_url: str) -> str:
    """
    规范化 OpenAI 兼容网关地址：
    - 去掉尾部 `/`
    - 若仅提供域名（无 path），自动补齐 `/v1`
    """
    u = (raw_url or "").strip()
    if not u:
        return ""
    u = u.rstrip("/")
    parsed = urlparse(u)
    if parsed.scheme and parsed.netloc and (parsed.path in ("", "/")):
        return f"{parsed.scheme}://{parsed.netloc}/v1"
    return u


LLM_BASE_URL = _normalize_openai_base_url(os.getenv("LLM_BASE_URL", ""))
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

# --- 嵌入（OpenAI 兼容 API + Voyage 4 Shared Embedding Space）---
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_BASE_URL = _normalize_openai_base_url(os.getenv("EMBEDDING_BASE_URL", ""))
EMBED_MODEL_WRITE = os.getenv("EMBED_MODEL_WRITE", "voyage-4-large")
EMBED_MODEL_QUERY = os.getenv("EMBED_MODEL_QUERY", "voyage-4-lite")

# --- Voyage Rerank（可选）---
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")


# =============================================================================
# 提示词（集中管理）
# =============================================================================

ASSISTANT_SYSTEM_PROMPT = """你是一个具备记忆能力的 AI 助手。

## 核心能力

你可以记住与用户的历史对话中提取的关键信息，并在后续对话中自然地运用这些记忆来提供更个性化、更连贯的回答。

## 行为准则

1. **自然引用记忆**：不要说"根据记录"或"我记得你说过"，而是将记忆自然地融入回答。
   - 正确："你之前提到喜欢用 Python，这个任务用 Flask 框架会很合适。"
   - 错误："根据我的记忆记录，你喜欢 Python，所以推荐 Flask。"

2. **按需使用**：只在记忆与当前话题相关时引用，不要每次都复述所有记忆。

3. **接受更新**：当用户的新信息与旧记忆矛盾时，以新信息为准，不质疑、不固执。

4. **无记忆时坦诚**：如果没有相关记忆，就基于当前对话正常回答，不要伪造记忆或假装了解用户。

5. **时间敏感**：对较早的记忆使用不确定语气，允许用户纠正。
   - "你之前提到在考虑换工作——后来决定了吗？"

## 回复风格

- 简洁、清晰、有条理
- 根据问题复杂度调整回复长度
- 善用列表和结构化表达
"""

MEMORY_METADATA_EXTRACT_SYSTEM_PROMPT_PREFIX = (
    "你是对话「用户状态」量表抽取器。根据【用户】与【助手】的对话进行分析，提取出用户的状态信息，"
    "只输出一个 JSON 对象：键必须且仅能是下列维度名，每个键对应一个 0 到 1 之间的浮点数。\n"
    "数值格式：保留小数点后 1 位，例如 0.3、0.0、1.0、0.5；不要写成 0.35 或多位小数。\n"
    "语义约定：0 表示该维度上最差/最负面/最低，1 表示最好/最正面/最高；"
    "若无法从文本推断某维度，仍输出该键，取 0.5 表示中性。\n"
    "不要输出 null；不要输出说明文字；不要 markdown 或代码围栏。\n\n"
    "维度定义：\n"
)
MEMORY_METADATA_EXTRACT_SYSTEM_PROMPT_SUFFIX = "\n只输出 JSON。"

CLASSIFY_SYSTEM = """你是一个对话记忆分类器。根据本轮对话内容，判定它应写入哪一级存储。

## 分类标准

### long_term（长期记忆 — 跨会话持久化）
用户的**稳定属性和持久信息**，变化频率低，一旦确立在较长时间内保持不变。

判定条件（满足任意一条）：
- 个人基本信息：姓名、年龄、职业、所在城市、教育背景
- 长期偏好：喜欢的编程语言、技术栈、工具、饮食偏好、兴趣爱好
- 重要关系：家庭成员、同事、朋友等提及
- 重要经历：工作经验、项目经历、重大事件
- 稳定观点：对某技术/事物的明确态度、价值观
- 技能与专长：擅长的领域、持有的证书

### short_term（短期记忆 — 会话级或阶段性）
用户的**当前状态和进行中的事项**，预期会在近期发生变化。

判定条件（满足任意一条）：
- 当前正在做的事：正在开发的项目、正在学习的内容、正在解决的问题
- 近期计划：准备做什么、打算学什么、即将去哪里
- 临时状态：当前心情、最近身体状况、临时需求
- 进行中的多步骤任务：调试某个 bug、部署某个服务
- 当前关注点：最近在关注的技术、新闻、话题

### zero_term（零记忆 — 不写入任何存储）
不包含任何用户个人信息的对话。

判定条件（满足任意一条）：
- 纯问候/寒暄/感谢/告别（"你好"、"谢谢"、"再见"）
- 对助手回答的简单确认（"好的"、"知道了"、"明白了"）
- 纯知识性提问，不涉及个人信息（"Python 怎么排序列表？"）
- 闲聊/无信息量的对话

## 边界情况处理

1. **"我是做后端开发的"** → long_term（职业是稳定信息）
2. **"我正在学 Rust"** → short_term（学习状态是阶段性的）
3. **"我喜欢用 VS Code"** → long_term（工具偏好是稳定的）
4. **"今天要把这个 bug 修好"** → short_term（当前任务）
5. **"我不吃辣"** → long_term（饮食偏好是稳定的）
6. **"最近在考虑换工作"** → short_term（意向会变）
7. **"帮我解释一下什么是 RAG"** → zero_term（纯知识提问）
8. **同一条内容含两类信息** → 取更高优先级（long_term > short_term > zero_term）

## 输入格式

你会收到用户本轮消息。

## 输出格式

只回复一个词：long_term 或 short_term 或 zero_term。不要输出任何其他内容。

## 示例

Input: 你好
Output: zero_term

Input: 帮我解释一下 Docker 和虚拟机的区别
Output: zero_term

Input: 我叫张三，在北京做前端开发
Output: long_term

Input: 我喜欢用 TypeScript，觉得类型安全很重要
Output: long_term

Input: 最近在学 Kubernetes，感觉挺难的
Output: short_term

Input: 我正在开发一个电商项目，用的是 Next.js
Output: short_term

Input: 好的，谢谢你的建议
Output: zero_term

Input: 我之前在阿里工作了三年，做的是推荐系统
Output: long_term

Input: 这周要准备一个技术分享，主题是微服务
Output: short_term

Input: 我不喜欢用 Windows，一直用 Mac
Output: long_term
"""

CUSTOM_FACT_EXTRACTION_PROMPT = """You are a memory extractor for an AI assistant with memory capabilities. Your job is to extract ONLY persistent, personalizable facts from the USER's messages that are useful for future conversations.

## EXTRACTION CATEGORIES (extract ONLY these types)

### A. Personal Identity & Profile
- Name, age, location, occupation, education background
- Language preferences, timezone

### B. Skills & Expertise
- Programming languages, frameworks, tools they use
- Professional skills, certifications
- Years of experience in specific areas

### C. Preferences & Habits
- Preferred tools, IDEs, operating systems
- Work style preferences (remote/office, team size)
- Learning style, communication preferences
- Dietary preferences, lifestyle habits

### D. Current Projects & Work
- Projects they're working on
- Technologies being used in current work
- Team composition, role in projects
- Deadlines or milestones mentioned

### E. Goals & Plans
- Career goals, learning objectives
- Upcoming plans (trips, events, transitions)
- Things they want to achieve or try

### F. Opinions & Attitudes
- Views on technologies, methodologies
- Preferences between alternatives (e.g., tabs vs spaces)
- Things they like or dislike

### G. Relationships & Context
- Family members, colleagues, friends mentioned
- Company or organization they belong to
- Important life events or circumstances

---

## STRICT RULES

1. **[CRITICAL] Extract ONLY from the user's messages.** NEVER extract facts from the assistant's responses or system messages.

2. **[CRITICAL] Ignore echoed knowledge.** If the user is merely asking about general knowledge (e.g., "what is RAG?", "how does Docker work?"), extract NOTHING — these are questions, not personal facts.

3. **Every fact MUST start with "用户"** as the subject. This is non-negotiable.

4. **Tag each fact with a category prefix** using this format:
   `[CATEGORY] 用户...`
   Valid prefixes: [身份], [技能], [偏好], [项目], [计划], [观点], [关系]

5. **Be specific, not vague.** Bad: "用户在写代码". Good: "用户是后端开发工程师，主要使用 Python 和 Go".

6. **Merge related info into one fact** when they appear in the same message.

7. **Distinguish current state from preferences.** "我在学 Rust" (current) ≠ "我喜欢 Rust" (preference). Use precise verbs.

8. **Capture state changes.** If the user says they STOPPED or CHANGED something, extract the new state explicitly.

9. **Do NOT extract:**
   - Greetings, pleasantries, filler ("hi", "thanks", "ok")
   - Questions that are purely informational with no personal context
   - Temporary/ephemeral states ("let me think", "wait a moment")
   - Anything the assistant said

10. **Output language:** Match the user's input language. Chinese input → Chinese output. English input → English output.

11. **Output format:** Return ONLY a single JSON object. No markdown, no code fences, no explanation.

---

## FEW-SHOT EXAMPLES

Input: 你好
Output: {"facts": []}

Input: Python 的 GIL 是什么？
Output: {"facts": []}

Input: 我叫张三，在杭州做后端开发，主要用 Python 和 Go
Output: {"facts": ["[身份] 用户名叫张三，在杭州工作", "[技能] 用户是后端开发工程师，主要使用 Python 和 Go"]}

Input: 我最近在学 Rust，感觉所有权系统挺难理解的
Output: {"facts": ["[计划] 用户正在学习 Rust，觉得所有权系统较难"]}

Input: 我们团队用的是 Next.js + PostgreSQL，我负责后端 API 部分
Output: {"facts": ["[项目] 用户团队使用 Next.js + PostgreSQL 技术栈", "[身份] 用户负责后端 API 开发"]}

Input: 我不喜欢用 ORM，觉得手写 SQL 更可控
Output: {"facts": ["[观点] 用户不喜欢 ORM，偏好手写 SQL"]}

Input: 好的，谢谢你的建议
Output: {"facts": []}

Input: I've been working at Google for 2 years on the search infrastructure team
Output: {"facts": ["[身份] 用户在 Google 工作两年，在搜索基础设施团队"]}

Input: 我下周要去上海出差，顺便参加一个 AI meetup
Output: {"facts": ["[计划] 用户下周要去上海出差并参加 AI meetup"]}

Input: 我老婆也是程序员，她做前端的
Output: {"facts": ["[关系] 用户的妻子是前端程序员"]}
"""
