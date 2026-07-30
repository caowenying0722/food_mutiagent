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

## 前端单独调试

如果你只是想改界面，不想每次都把数据库、RAG、管理服务一起启动，可以使用前端预览模式：

```bash
# 轻量预览模式，只启动前端
python frontend_dev.py
```

访问 `http://localhost:7861`

如果 `7861` 已被占用，可以切换端口：

```bash
$env:FRONTEND_DEV_PORT=7862
python frontend_dev.py
```

如果指定端口已被占用，预览模式会自动顺延尝试后续端口，例如从 `7861` 自动切到 `7862`。

如果你想边改边自动刷新，推荐使用 Gradio 的 watch 模式：

```bash
gradio frontend_dev.py --watch-dirs src/web
```

这个模式会加载模拟对话数据，方便你专注调试样式、布局、聊天气泡和流式输出效果，不会调用真实后端。

如果热重载模式下也遇到端口占用，可以这样指定：

```bash
$env:GRADIO_SERVER_PORT=7863
gradio frontend_dev.py --watch-dirs src/web
```

如果这个端口也被占用，热重载模式同样会自动尝试下一个可用端口，并在终端打印实际使用的端口号。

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
