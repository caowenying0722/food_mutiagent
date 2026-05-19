from setuptools import setup, find_packages

setup(
    name="nutrition_assistant",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "langgraph>=0.2.0",
        "langchain>=0.3.75",
        "langchain-anthropic>=1.1.0",
        "langchain-community>=0.3.0",
        "psycopg2-binary>=2.9.9",
        "sqlalchemy>=2.0.0",
        "milvus-lite>=2.4.0",
        "docling>=2.0.0",
        "pypdf>=4.0.0",
        "pillow>=10.0.0",
        "ragas>=0.1.0",
        "sentence-transformers>=2.2.0",
        "bm25s>=0.1.0",
        "gradio>=4.0.0",
        "pydantic>=2.0.0",
        "python-dotenv>=1.0.0",
        "aiofiles>=23.0.0",
    ],
)