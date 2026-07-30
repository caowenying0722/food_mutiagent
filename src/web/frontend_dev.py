"""Frontend-only Gradio preview with mock responses and fast UI iteration."""

from __future__ import annotations

import asyncio
import os
import socket
from typing import List, Tuple
from uuid import uuid4

import gradio as gr

from src.web.ui import build_gradio_demo, get_ui_launch_kwargs


PREVIEW_TRACE_HTML = """
<div class="trace-panel">
  <div class="trace-summary">
    <div><b>Trace</b><br><code>preview-trace</code></div>
    <div><b>Session</b><br><code>preview-session</code></div>
    <div><b>状态</b><br><span class="trace-badge trace-success">success</span></div>
    <div><b>总耗时</b><br>42.00ms</div>
    <div><b>节点数</b><br>3</div>
  </div>
  <div class="trace-langfuse">前端预览模式：未连接 Langfuse，仅展示组件样式</div>
  <table class="trace-table">
    <thead><tr><th>节点</th><th>类型</th><th>状态</th><th>耗时</th><th>关键信息</th></tr></thead>
    <tbody>
      <tr><td><span class="trace-node-name">web.process_message</span></td><td>span</td><td><span class="trace-badge trace-success">success</span></td><td>42.00ms</td><td><span class="trace-chip">session: preview</span></td></tr>
      <tr><td>&nbsp;&nbsp;&nbsp;&nbsp;<span class="trace-node-name">orchestrator.astream</span></td><td>span</td><td><span class="trace-badge trace-success">success</span></td><td>31.00ms</td><td><span class="trace-chip">intent: simple</span></td></tr>
      <tr><td>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="trace-node-name">nutrition_analyzer._mock</span></td><td>generation</td><td><span class="trace-badge trace-success">success</span></td><td>12.00ms</td><td><span class="trace-chip">tokens: 128</span></td></tr>
    </tbody>
  </table>
</div>
"""


class FrontendPreviewApp:
    """Lightweight preview app that skips all backend initialization."""

    async def process_message(
        self,
        message: str,
        history: List[dict] | None,
        session_id: str | None,
    ):
        history = history or []
        if not message or not message.strip():
            preview_id = session_id or self._create_session_id()
            yield "", history, "前端预览模式", preview_id, preview_id, "预览 Trace", PREVIEW_TRACE_HTML
            return

        preview_id = session_id or self._create_session_id()
        history = list(history)
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "前端预览模式：正在模拟流式输出..."})
        status = "前端预览模式：未调用数据库、RAG 或管理服务"
        yield "", history, status, preview_id, preview_id, "预览 Trace", PREVIEW_TRACE_HTML

        streamed_text = ""
        for chunk in self._build_preview_reply(message):
            streamed_text += chunk
            history[-1]["content"] = streamed_text
            await asyncio.sleep(0.015)
            yield "", history, status, preview_id, preview_id, "预览 Trace", PREVIEW_TRACE_HTML

    def clear_conversation(self, session_id: str | None) -> Tuple[List[dict], str, str, str, str, str, str]:
        preview_id = session_id or self._create_session_id()
        return [], "", "前端预览模式", preview_id, preview_id, "预览 Trace", PREVIEW_TRACE_HTML

    def save_memory(self, session_id: str | None) -> str:
        if not session_id:
            return "前端预览模式：当前没有会话"
        return f"前端预览模式：已模拟保存 {session_id}"

    def load_trace_panel(self, session_id: str | None) -> Tuple[str, str]:
        return "预览 Trace", PREVIEW_TRACE_HTML

    def _create_session_id(self) -> str:
        return f"preview-{uuid4().hex[:8]}"

    def _build_preview_reply(self, message: str) -> List[str]:
        response = (
            "这是前端预览模式的模拟响应。\n\n"
            f"你刚刚输入的是：`{message}`\n\n"
            "这里不会触发真实后端，所以你可以专注调样式、布局、气泡、按钮和流式展示效果。"
        )
        return list(response)


def get_frontend_dev_port() -> int:
    return int(os.getenv("FRONTEND_DEV_PORT") or os.getenv("GRADIO_SERVER_PORT") or "7861")


def resolve_frontend_dev_port() -> int:
    """Pick the first available port at or above the preferred one."""

    start_port = get_frontend_dev_port()
    max_attempts = 20

    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", port))
            except OSError:
                continue
        if port != start_port:
            print(f"[frontend-dev] Port {start_port} is busy, switched to {port}.")
        return port

    raise OSError(f"Cannot find an available port in range {start_port}-{start_port + max_attempts - 1}.")


def create_frontend_preview_app() -> gr.Blocks:
    app = FrontendPreviewApp()
    return build_gradio_demo(
        process_message=app.process_message,
        clear_conversation=app.clear_conversation,
        save_memory=app.save_memory,
        load_trace_panel=app.load_trace_panel,
        header_subtitle="前端预览模式 - 专注调试界面，跳过数据库、RAG 和管理服务",
        info_banner_html="推荐用 <code>gradio frontend_dev.py --watch-dirs src/web</code> 启动，这样改前端文件后页面会自动重载。",
        debug_open=True,
    )


demo = create_frontend_preview_app()


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=resolve_frontend_dev_port(),
        **get_ui_launch_kwargs(),
    )
