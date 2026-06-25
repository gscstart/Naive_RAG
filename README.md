# Naive RAG

一个基于 Python 的简易 RAG（Retrieval-Augmented Generation）项目，使用阿里云通义千问 API 进行文本向量化处理。

## 项目结构

```
Naive_RAG/
├── src/
│   ├── agent/          # Agent 模块（开发中）
│   ├── rag/            # RAG 核心模块
│   │   └── embedding_api.py   # Embedding 向量化接口
│   └── __init__.py
├── .env                # 环境变量配置
├── .env.example        # 环境变量示例
└── .gitignore
```

## 功能

- **单文本向量化**：将单条文本转换为 Embedding 向量
- **批量文本向量化**：支持多条文本批量转换为 Embedding 向量

## 快速开始

### 1. 安装依赖

```bash
pip install openai python-dotenv
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并填入你的 API Key：

```env
BASE_URL_CHAT=https://dashscope.aliyuncs.com/compatible-mode/v1
API_KEY=sk-your-api-key
```

### 3. 运行测试

```bash
python src/rag/embedding_api.py
```

### 4. 开发过程

#### 4.1 embedding模型接入和封装 

1. 创建 `.env` 文件并填入 API Key 和 Base URL
2. 创建 `embedding_api.py` 文件并编写向量化接口

#### 4.2 构建离线知识库

1. **文档加载**：手搓 Document Loader 
2. **文本切分**：手搓 Text Splitter
   - 两个关键参数：chunk_size 与 overlap 
3. **向量索引构建**：使用 Faiss `IndexFlatIP`（内积索引），配合向量 L2 归一化以实现余弦相似度检索

### 4.3 在线查询阶段

1. Top-K 检索与结果后处理：使用 Faiss 进行向量检索，并对结果进行后处理
2. 



## 技术栈

- **Python 3**
- **OpenAI SDK**（兼容阿里云通义千问 DashScope 接口）
- **text-embedding-v3** 向量化模型

