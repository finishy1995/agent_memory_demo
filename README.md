<div align="center">

# AI 记忆体 Demo

基于 **[mem0](https://github.com/mem0ai/mem0)** 的 AI 助手记忆系统 Demo  
支持 **长期 / 短期 / 过程记忆**，可切换 **MongoDB** 或 **PostgreSQL（pgvector）** 对比存储与召回表现

</div>

---

## 功能概览

| Tab | 功能 |
|-----|------|
| **对话记忆** | 用户与 AI 助手对话 → 自动召回记忆 → 生成回复 → LLM 判定长期/短期并写入；展示判定结果与召回内容 |
| **记忆管理** | 按关键词搜索 · 按用户 ID 获取/删除记忆 |
| **短期与过程记忆** | 按会话（session_id）/ 按过期时间 / 过程记忆（步骤流程）三种方式添加 |

> 右侧日志面板（SSE 实时推送）在所有 Tab 中共用。

**详细业务流程与架构图见：** [docs/业务说明与流程.md](docs/业务说明与流程.md)

---

## 记忆类型说明

| 类型 | 区分方式 | 适用场景 | 存储 / 检索 |
|:-----|:---------|:---------|:------------|
| **长期记忆** | `user_id`，不设过期 | 用户偏好、个人信息、重要事实 | 永久保存，按 `user_id` 检索 |
| **短期记忆（会话）** | `session_id`（mem0 内部 `run_id`） | 当前会话上下文、多步任务 | 会话结束可清空 |
| **短期记忆（过期）** | `expiration_time`（如 7 天后） | 临时提醒 | 过期后不再被检索 |
| **过程记忆** | `memory_type=procedural_memory` | 步骤、流程、操作说明 | 按「怎么做」召回 |

### 写入规则

对话时由 LLM 根据本轮内容判定为「**长期类**」「**短期类**」或「**零记忆**」：

- **长期类**（用户偏好、个人信息、重要事实）→ 始终按长期记忆写入
- **短期类**（当前任务、近期计划、临时状态）→ 按短期记忆写入，带 `expiration_time`
- **零记忆**（纯问候、确认、知识提问）→ 不写入任何存储

---

## 技术栈

| 层 | 技术 |
|----|------|
| 后端 | FastAPI · mem0（OSS） · Voyage 嵌入 · DeepSeek（或其他 OpenAI 兼容 LLM） |
| 向量库 | MongoDB Atlas 或 PostgreSQL（pgvector） |
| 前端 | 单页 HTML + 原生 JS · 左侧内容区 + 右侧可拖拽日志面板 |

---

## 目录结构

```
agent_memory_demo/
├── backend/
│   ├── config.py              # 环境变量与配置、集中管理的 prompt
│   ├── db_init.py             # 启动时创建库/表/索引（存在则跳过）
│   ├── memory_backends.py     # mem0 双后端封装（MongoDB / PostgreSQL）
│   ├── mongodb_search.py      # Atlas 向量检索 + Voyage rerank
│   ├── custom_categories.py   # 记忆元数据维度定义与 LLM 抽取
│   ├── main.py                # 对话、记忆管理、日志流等 API
│   ├── requirements.txt
│   └── run.sh                 # 推荐启动方式
├── frontend/
│   └── index.html             # 三 Tab 界面 + 日志面板
├── docs/
│   └── 业务说明与流程.md       # 业务流程与架构图
└── README.md
```

---

## 环境变量

在仓库根目录放置 `.env`（后端会优先读取仓库根目录的 `.env`），参考 `.env.sample`：

| 变量 | 必填 | 说明 |
|------|:----:|------|
| `MONGODB_URI` | △ | MongoDB 连接串（至少配一个向量库） |
| `POSTGRES_URI` | △ | PostgreSQL 连接串 |
| `LLM_API_KEY` | 是 | LLM API Key（如 DeepSeek） |
| `LLM_BASE_URL` | 是 | LLM API Base URL |
| `LLM_MODEL` | | 可选，默认 `deepseek-chat` |
| `EMBEDDING_API_KEY` | 是 | Voyage 嵌入 API Key |
| `EMBEDDING_BASE_URL` | 是 | Voyage API Base URL |
| `VOYAGE_API_KEY` | | 可选，Voyage rerank 用 |

> △ 表示至少配置一个向量库即可。

---

## 本地运行

### 1. 后端（必须）

**推荐**（使用 `run.sh`）：

```bash
cd backend
./run.sh
```

**手动启动**：

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$(pwd)
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

> API 文档：`http://127.0.0.1:8000/docs`

### 2. 前端

```bash
cd frontend
python -m http.server 5500
```

浏览器打开 `http://127.0.0.1:5500`，默认请求 `http://127.0.0.1:8000` 作为 API。

---

## 使用说明

### 页头控制栏

| 控件 | 说明 |
|------|------|
| 记忆后端 | MongoDB / PostgreSQL 切换 |
| 用户 ID | 同一 ID 下记忆共用，默认 `user-1` |
| 记忆向量召回 | 开启/关闭向量记忆检索 |
| pre/post filter | MongoDB 向量检索过滤模式 |
| Voyage rerank | 可选，对召回结果重排序 |

### Tab 1 · 对话记忆

- 输入消息 → 后端召回记忆 → 生成 AI 回复 → 判定本轮为长期/短期/零并写入
- 每条回复下方展示：`系统判定为 短期/长期/零 记忆，本轮召回的记忆`

### Tab 2 · 记忆管理

- **搜索记忆**：关键词 + 条数，按当前用户搜索
- **按用户 ID 获取**：列出该用户的所有记忆
- **按用户 ID 删除**：清空该用户下全部记忆

### Tab 3 · 短期与过程记忆

| 功能 | 操作 |
|------|------|
| 短期（按会话） | 输入内容 + 会话 ID → 添加 / 获取 / 清空 |
| 短期（按过期时间） | 输入内容 + 过期天数 → 添加，N 天后自动失效 |
| 过程记忆 | 输入步骤流程文本 → 添加，类型为 `procedural_memory` |

---

## API 一览

| 方法 | 路径 | 说明 |
|:----:|------|------|
| `POST` | `/chat` | 对话：召回记忆 → 生成回复 → 判定长短记忆并写入 |
| `GET` | `/health` | 健康检查 |
| `GET` | `/logs/stream` | SSE 服务端日志流 |
| `POST` | `/memory/search` | 语义搜索记忆 |
| `POST` | `/memory/add` | 添加记忆（支持 `session_id` / `expiration_days` / `memory_type`） |
| `GET` | `/memory/by-user` | 按用户 ID 列出记忆 |
| `GET` | `/memory/by-session` | 按会话列出短期记忆 |
| `GET` | `/memory/{memory_id}` | 按 ID 获取单条 |
| `PATCH` | `/memory/{memory_id}` | 按 ID 更新内容 |
| `DELETE` | `/memory/{memory_id}` | 按 ID 删除单条 |
| `DELETE` | `/memory` | 按范围删除（`user_id` / `session_id`） |

> 完整参数见 `http://127.0.0.1:8000/docs`

---

## 库表与索引

| 后端 | 自动初始化 |
|------|------------|
| **MongoDB** | 数据库 `mem0_agent_memory` → 集合 `extracted_memories` → 向量搜索索引 |
| **PostgreSQL** | `CREATE EXTENSION IF NOT EXISTS vector;`，mem0 首次写入时自动建表 |

---

## 依赖

```
mem0ai · voyageai · pymongo · pgvector · psycopg2-binary
fastapi · uvicorn · openai · python-dotenv
```

详见 `backend/requirements.txt`。
