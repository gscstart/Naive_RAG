
from src.rag.document_loader_api import load_document
from src.rag.embedding_api import get_embeddings_batch, client
from src.rag.query_rag import rag_query
from src.rag.text_spliter import split_text
from src.rag.vector_store import build_faiss_index

from src.rag.vector_store import save_index

import os
# 项目根目录（test -> rag -> src -> Naive_RAG）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

def init_data():
    """
    初始化数据
    """
    # 1.加载文档数据
    doc = load_document(os.path.join(PROJECT_ROOT, "src", "测试物料", "员工假期管理制度.pdf"))

    # 2.对文本进行切片拆分 chunk
    chunks = split_text(doc["content"], chunk_size=500, overlap=50)
    texts = [chunk["content"] for chunk in chunks]

    # 3.对chunk向量化
    embeddings = get_embeddings_batch(texts, client, "text-embedding-v3")

    # 4.构建索引并持久化
    index = build_faiss_index(embeddings)

    ## 5. 保存索引和元数据
    save_index(index, chunks,
               os.path.join(PROJECT_ROOT, "faiss_index.pkl"),
               os.path.join(PROJECT_ROOT, "faiss_metadata.pkl"))

    return index, chunks


def test_rag_query():
    index, chunks = init_data()
    # 请确认模型名称为当前可用版本（查询日期：2026-02）
    EMBED_MODEL = "text-embedding-v3"   # Qwen Embedding，仍有效；可选升级 text-embedding-v4
    CHAT_MODEL  = "qwen3.7-plus"           # 或 "gpt-5-mini"（GPT-5 家族的轻量变体，更低成本），支持 OpenAI 协议的模型均可

    test_queries = [
        "年假可以申请几天？",                        # 知识库内有答案（PDF）
        "年假的申请流程是什么？",                     # 换一种措辞提问，测试语义检索（PDF）
        "量子纠缠是什么？",                          # 故意超出知识库范围，测试兜底逻辑
    ]

    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"❓ 问题：{q}")
        result = rag_query(q, client, EMBED_MODEL, CHAT_MODEL, index, chunks)

        print(f"✅ 回答：\n{result['answer']}")
        print(f"\n📚 引用来源（检索到 {result['total_retrieved']} 条，实际使用 {len(result['sources'])} 条）：")
        for src in result["sources"]:
            print(f"   - {src['metadata'].get('source')} (score={src['score']:.4f})")

test_rag_query()