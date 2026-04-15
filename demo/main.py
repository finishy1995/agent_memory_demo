import os
from dotenv import load_dotenv
from mem0 import Memory

load_dotenv()

LLM_BASE_URL = os.environ["LLM_BASE_URL"]
LLM_MODEL = os.environ["LLM_MODEL"]
LLM_API_KEY = os.environ["LLM_API_KEY"]

EMBEDDING_API_KEY = os.environ["EMBEDDING_API_KEY"]
EMBEDDING_BASE_URL = os.environ["EMBEDDING_BASE_URL"]

# ====== Voyage 4 Shared Embedding Space 配置 ======
EMBED_MODEL_WRITE = os.environ.get("EMBED_MODEL_WRITE", "voyage-4-large")  # 写入用大模型，精度最高
EMBED_MODEL_QUERY = os.environ.get("EMBED_MODEL_QUERY", "voyage-4-lite")   # 查询用轻量模型，延迟低、便宜

MONGO_URI = os.environ["MONGO_URI"]
MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "mem0")

os.environ["OPENAI_API_KEY"] = LLM_API_KEY

# ============ Monkey-patch: Voyage 4 Shared Embedding Space ============
import mem0.embeddings.openai as _openai_emb

_OriginalEmbed = _openai_emb.OpenAIEmbedding

class PatchedOpenAIEmbedding(_OriginalEmbed):
    def embed(self, text, memory_action=None):
        text = text.replace("\n", " ")

        # 根据操作类型选择模型和 input_type
        if memory_action == "add":
            model = EMBED_MODEL_WRITE       # voyage-4-large: 最高精度
            input_type = "document"
        else:
            model = EMBED_MODEL_QUERY       # voyage-4-lite: 低延迟
            input_type = "query"

        response = self.client.embeddings.create(
            input=[text],
            model=model,
            extra_body={"input_type": input_type},  # Voyage 特有参数
        )
        return response.data[0].embedding

_openai_emb.OpenAIEmbedding = PatchedOpenAIEmbedding
# ============ Patch 结束 ============

config = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": LLM_MODEL,
            "api_key": LLM_API_KEY,
            "openai_base_url": LLM_BASE_URL,
            "temperature": 0.1,
            "max_tokens": 2000,
        }
    },
    "embedder": {
        "provider": "openai",
        "config": {
            "model": EMBED_MODEL_WRITE,  # 默认值，实际由 patch 动态切换
            "api_key": EMBEDDING_API_KEY,
            "openai_base_url": EMBEDDING_BASE_URL,
            "embedding_dims": 1024,
        }
    },
    "vector_store": {
        "provider": "mongodb",
        "config": {
            "mongo_uri": MONGO_URI,
            "db_name": MONGO_DB_NAME,
            "collection_name": "memories",
            "embedding_model_dims": 1024,
        }
    }
}

m = Memory.from_config(config)

# ====== Demo: 写入用 voyage-4-large ======
print(f"\n📝 写入记忆 (model: {EMBED_MODEL_WRITE})")
m.add("用户喜欢用 Python 写代码，偏好异步编程", user_id="user_001")

# ====== Demo: 查询用 voyage-4-lite ======
print(f"\n🔍 搜索记忆 (model: {EMBED_MODEL_QUERY})")
results = m.search("编程偏好", user_id="user_001")
for r in results["results"]:
    print(f"  - {r['memory']}  (score: {r.get('score', 'N/A')})")

m.vector_store.client.close()
