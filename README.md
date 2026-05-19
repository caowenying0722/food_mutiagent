# 多智能体膳食与营养助手

基于多智能体协作的膳食与营养助手系统，支持意图识别、任务分解、Text2SQL查询、RAG检索和双层记忆系统。

## 功能特性

- **多智能体协作**: Router + Planner + Nutrition Analyzer + Recipe Generator
- **Human-in-the-Loop**: 意图模糊时主动追问用户
- **Text2SQL**: 自然语言转SQL查询营养数据库
- **高级RAG**: Docling文档解析 + Milvus向量索引 + 混合检索 + Cross-encoder重排
- **双层记忆**: 短期滑动窗口 + 长期偏好记忆

## 环境配置

```bash
# 创建conda环境
conda env create -f conda.yml
conda activate nutrition_assistant

# 配置环境变量
export DEEPSEEK_API_KEY="your-api-key"
export LLM_MODEL="deepseek-chat"
export LLM_BASE_URL="https://api.deepseek.com"
export POSTGRES_HOST="localhost"
export POSTGRES_PORT="5432"
export POSTGRES_DB="nutrition_db"
export POSTGRES_USER="postgres"
export POSTGRES_PASSWORD="postgres"
export MILVUS_HOST="localhost"
export MILVUS_PORT="19530"
```

## 数据库初始化

```bash
# PostgreSQL需要安装pgvector扩展
psql -U postgres -d nutrition_db -c "CREATE EXTENSION IF NOT EXISTS vector;"

# 执行schema初始化
psql -U postgres -d nutrition_db -f src/database/schema.sql
```

## 运行

```bash
# 从项目根目录启动Gradio Web界面
python -m src.web.app
```

或者

```bash
python main.py
```

访问 `http://localhost:7860`

## 项目结构

```
nutrition_assistant/
├── src/
│   ├── agents/          # Agent定义
│   │   ├── base.py              # Agent基类
│   │   ├── router.py           # 意图分类器
│   │   ├── planner.py          # 任务分解
│   │   ├── nutrition_analyzer.py  # 营养分析
│   │   └── recipe_generator.py    # 菜谱生成
│   ├── graph/
│   │   └── orchestration.py    # LangGraph工作流
│   ├── tools/
│   │   ├── text2sql/          # Text2SQL子图
│   │   ├── rag/               # RAG引擎
│   │   └── memory/            # 记忆系统
│   ├── database/
│   │   └── schema.sql         # 数据库Schema
│   └── web/
│       └── app.py             # Gradio界面
├── tests/
├── conda.yml
├── requirements.txt
└── main.py
```

## 测试

```bash
pytest tests/ -v
```

## 技术栈

- **框架**: LangGraph, LangChain
- **数据库**: PostgreSQL (pgvector), Milvus
- **LLM**: DeepSeek (ChatOpenAI兼容)
- **文档解析**: Docling
- **评估**: RAGAS
- **界面**: Gradio