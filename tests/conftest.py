import os


os.environ.setdefault("LLM__MOCK_MODE", "true")
os.environ.setdefault("LANGFUSE_ENABLED", "false")
os.environ.setdefault("LANGFUSE__ENABLED", "false")
os.environ.setdefault("LANGCHAIN_TRACING", "false")
