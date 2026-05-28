"""
Atlas Search Demo - 50 hotels
- fuzzy_search:           Atlas Search + fuzzy（英文关键字）
- vector_search_filtered: Atlas Vector Search + pre-filter（中文 → 本地 Voyage 向量化）
- auto_vector_search:     Atlas Vector Search auto-embedding（中文 → Atlas 内置 Voyage）
"""

import os
import time
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel
import voyageai
from dotenv import load_dotenv

# ---------- 配置 ----------
load_dotenv()  # 从当前目录的 .env 加载环境变量

MONGODB_URI     = os.environ["MONGODB_URI"]
DB_NAME         = "Demo"
COLL_NAME       = "Hotels"
VOYAGE_API_KEY  = os.environ["EMBEDDING_API_KEY"]

TEXT_INDEX        = "hotel_text_index"            # 步骤 1：Atlas Search
VECTOR_INDEX      = "hotel_vector_index"          # 步骤 2：手动向量
AUTO_VECTOR_INDEX = "hotel_auto_vector_index"     # 步骤 3：auto embedding

EMBEDDING_MODEL = "voyage-4-large"
EMBEDDING_DIM   = 1024
EMBEDDING_FIELD = "Description_embedding"         # 步骤 2 用，步骤 3 直接对 Description 自动嵌入

# ---------- 客户端 ----------
client  = MongoClient(MONGODB_URI)
coll    = client[DB_NAME][COLL_NAME]
voyage  = voyageai.Client(api_key=VOYAGE_API_KEY)


# ---------- 工具函数 ----------
def _embed(text: str, input_type: str = "document") -> list[float]:
    """调用 Voyage API 把一段文本变向量。input_type: 'document' 或 'query'。"""
    return voyage.embed([text], model=EMBEDDING_MODEL, input_type=input_type).embeddings[0]


def _index_exists(name: str) -> bool:
    return any(idx["name"] == name for idx in coll.list_search_indexes())


def _wait_until_queryable(name: str, timeout: int = 600) -> None:
    """Search/Vector index 创建后需要等几十秒到几分钟才能用。"""
    start = time.time()
    while time.time() - start < timeout:
        for idx in coll.list_search_indexes():
            if idx["name"] == name and idx.get("queryable"):
                print(f"  ✓ index '{name}' ready")
                return
        time.sleep(5)
    raise TimeoutError(f"Index '{name}' not queryable after {timeout}s")


# ---------- 初始化 ----------
def init_indexes() -> None:
    """
    检查三个索引是否存在；不存在则创建。
    如果向量索引（步骤 2）是新建的，对所有缺少 embedding 的文档做一次回填。
    """
    created = []

    # —— 1. Atlas Search 文本索引 ——
    if not _index_exists(TEXT_INDEX):
        coll.create_search_index(SearchIndexModel(
            definition={
                "mappings": {
                    "dynamic": False,
                    "fields": {
                        "Description": {"type": "string"},
                        "HotelName":   {"type": "string"},
                    },
                }
            },
            name=TEXT_INDEX,
        ))
        created.append(TEXT_INDEX)
        print(f"Created search index: {TEXT_INDEX}")

    # —— 2. Vector Search 索引（手动 embedding）——
    vector_index_new = not _index_exists(VECTOR_INDEX)
    if vector_index_new:
        coll.create_search_index(SearchIndexModel(
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": EMBEDDING_FIELD,
                        "numDimensions": EMBEDDING_DIM,
                        "similarity": "cosine",
                    },
                    {"type": "filter", "path": "Rating"},
                ]
            },
            name=VECTOR_INDEX,
            type="vectorSearch",
        ))
        created.append(VECTOR_INDEX)
        print(f"Created vector index: {VECTOR_INDEX}")

    # 如果索引是新建的，或者还有文档没有向量字段，则回填
    missing = coll.count_documents({
        EMBEDDING_FIELD: {"$exists": False},
        "Description":   {"$exists": True},
    })
    if vector_index_new or missing > 0:
        print(f"Embedding backfill: {missing} docs need vectors...")
        for doc in coll.find(
            {EMBEDDING_FIELD: {"$exists": False}, "Description": {"$exists": True}},
            {"Description": 1},
        ):
            vec = _embed(doc["Description"], input_type="document")
            coll.update_one({"_id": doc["_id"]}, {"$set": {EMBEDDING_FIELD: vec}})
        print("Embedding backfill done.")

    # —— 3. Auto-Embedding Vector Search 索引 ——
    #     Atlas 直接在写入/查询时调用内置 Voyage，无需本地 embedding
    if not _index_exists(AUTO_VECTOR_INDEX):
        coll.create_search_index(SearchIndexModel(
            definition={
                "fields": [
                    {
                        "type": "autoEmbed",          # 必须是 autoEmbed
                        "modality": "text",           # 文本模态
                        "path": "Description",
                        "model": EMBEDDING_MODEL,    # 字符串，不是 object
                    },
                    {"type": "filter", "path": "Rating"},
                ]
            },
            name=AUTO_VECTOR_INDEX,
            type="vectorSearch",
        ))
        created.append(AUTO_VECTOR_INDEX)
        print(f"Created auto-embedding vector index: {AUTO_VECTOR_INDEX}")

    # 等到所有新建的索引可查询
    for name in created:
        _wait_until_queryable(name)
    print("All indexes ready.\n")


# ---------- 1. Atlas Search Fuzzy（英文关键字） ----------
def fuzzy_search(keyword: str, limit: int = 5) -> list[dict]:
    """
    模糊匹配 Description 中的英文关键字。可容忍拼写错误，例如 'luxery' → 'luxury'。
    """
    pipeline = [
        {
            "$search": {
                "index": TEXT_INDEX,
                "text": {
                    "query": keyword,
                    "path":  "Description",
                    "fuzzy": {
                        "maxEdits":      2,   # 最多 2 个字符的编辑距离
                        "prefixLength":  1,   # 前 1 个字符必须精确匹配
                        "maxExpansions": 50,
                    },
                },
            }
        },
        {"$limit": limit},
        {"$project": {
            "HotelId": 1, "HotelName": 1, "Rating": 1, "Category": 1, "Description": 1,
            "score": {"$meta": "searchScore"},
        }},
    ]
    return list(coll.aggregate(pipeline))


# ---------- 2. Vector Search + pre-filter（中文，手动 embedding） ----------
def vector_search_filtered(query_zh: str, min_rating: float = 4.0, limit: int = 5) -> list[dict]:
    """
    把中文查询用本地 Voyage 转向量，再做 vector search，并按 Rating 预过滤。
    """
    qvec = _embed(query_zh, input_type="query")
    pipeline = [
        {
            "$vectorSearch": {
                "index":         VECTOR_INDEX,
                "path":          EMBEDDING_FIELD,
                "queryVector":   qvec,
                "numCandidates": 100,
                "limit":         limit,
                "filter":        {"Rating": {"$gte": min_rating}},
            }
        },
        {"$project": {
            "HotelId": 1, "HotelName": 1, "Rating": 1, "Category": 1, "Description": 1,
            "score": {"$meta": "vectorSearchScore"},
        }},
    ]
    return list(coll.aggregate(pipeline))


# ---------- 3. Auto-Embedding Vector Search（中文，Atlas 自动嵌入） ----------
def auto_vector_search(query_zh: str, min_rating: float = 4.0, limit: int = 5) -> list[dict]:
    """
    直接把中文文本传给 Atlas，由 Atlas 调用内置 Voyage 完成 query 向量化。
    本地不需要 embedding API。
    """
    pipeline = [
        {
            "$vectorSearch": {
                "index":         AUTO_VECTOR_INDEX,
                "path":          "Description",
                "query":         {"text": query_zh},  # autoEmbed: query 是 {"text": "..."} 对象
                "numCandidates": 100,
                "limit":         limit,
                "filter":        {"Rating": {"$gte": min_rating}},
            }
        },
        {"$project": {
            "HotelId": 1, "HotelName": 1, "Rating": 1, "Category": 1, "Description": 1,
            "score": {"$meta": "vectorSearchScore"},
        }},
    ]
    return list(coll.aggregate(pipeline))


# ---------- Demo ----------
if __name__ == "__main__":
    init_indexes()

    # print("=== 1. Fuzzy search: 'luxery beachfront' (typo: luxury) ===")
    # for h in fuzzy_search("luxery beachfront"):
    #     print(f"  [{h['score']:.3f}] {h.get('HotelName')} (Rating {h.get('Rating')})\n      {h.get('Description')}")

    # print("\n=== 2. Vector search + Rating>=4: '靠近海滩的豪华度假酒店' ===")
    # for h in vector_search_filtered("靠近海滩的豪华度假酒店", min_rating=4.0):
    #     print(f"  [{h['score']:.3f}] {h.get('HotelName')} (Rating {h.get('Rating')})\n      {h.get('Description')}")

    # print("\n=== 3. Auto-embedding search + Rating>=4: '市中心购物方便的精品酒店' ===")
    # for h in auto_vector_search("市中心购物方便的精品酒店", min_rating=4.0):
    #     print(f"  [{h['score']:.3f}] {h.get('HotelName')} (Rating {h.get('Rating')})\n      {h.get('Description')}")