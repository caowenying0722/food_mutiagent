"""Shared Gradio UI builder for production and frontend preview modes."""

from __future__ import annotations

from typing import Any, Callable

import gradio as gr


def get_ui_launch_kwargs() -> dict[str, Any]:
    """Return Gradio 6 launch-time UI configuration."""

    theme = gr.themes.Soft(
        primary_hue="emerald",
        secondary_hue="green",
        neutral_hue="gray",
        font=gr.themes.GoogleFont("Inter"),
    ).set(
        body_background_fill="#f9fafb",
        block_background_fill="white",
        block_border_width="0px",
        button_primary_background_fill="*primary_600",
        button_primary_background_fill_hover="*primary_700",
        button_secondary_background_fill="white",
        button_secondary_border_color="*neutral_200",
    )

    custom_css = """
    .gradio-container { max-width: 1200px !important; margin: 0 auto !important; font-family: 'Inter', system-ui, sans-serif; }
    .app-header { text-align: center; padding: 2rem 0 1.5rem 0; margin-bottom: 1rem; border-bottom: 1px solid #f3f4f6; }
    .app-header h1 { font-size: 2rem; font-weight: 800; color: #065f46; margin-bottom: 0.5rem; letter-spacing: -0.02em; }
    .app-header p { color: #6b7280; font-size: 1rem; font-weight: 400; }
    .info-banner {
        margin: 0 auto 1rem auto;
        padding: 0.9rem 1rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 100%);
        border: 1px solid #a7f3d0;
        color: #065f46;
        font-size: 0.95rem;
        box-shadow: 0 6px 16px rgba(16, 185, 129, 0.08);
    }
    .side-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        transition: box-shadow 0.3s ease, transform 0.3s ease;
    }
    .side-card:hover {
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
        transform: translateY(-2px);
    }
    .side-card h3 { margin-top: 0; color: #047857; font-size: 1.1rem; font-weight: 600; display: flex; align-items: center; gap: 8px; }
    .side-card p, .side-card li { color: #4b5563; font-size: 0.9rem; line-height: 1.6; margin-bottom: 0.5rem; }
    .side-card ul { padding-left: 1.2rem; margin-top: 0.5rem; }
    .side-card li::marker { color: #10b981; }
    .bubble-wrap { border-radius: 16px !important; box-shadow: 0 1px 2px rgba(0,0,0,0.05) !important; }
    textarea { border-radius: 12px !important; border: 1px solid #d1d5db !important; transition: border-color 0.2s; }
    textarea:focus { border-color: #10b981 !important; box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.2) !important; }
    button { border-radius: 10px !important; font-weight: 600 !important; }
    .trace-panel {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        background: #ffffff;
        padding: 0.9rem;
        font-size: 0.85rem;
        color: #374151;
    }
    .trace-empty { color: #6b7280; }
    .trace-summary {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .trace-summary > div {
        border: 1px solid #edf2f7;
        border-radius: 8px;
        background: #f9fafb;
        padding: 0.55rem;
        min-width: 0;
        overflow-wrap: anywhere;
    }
    .trace-langfuse {
        border-left: 3px solid #10b981;
        background: #ecfdf5;
        color: #065f46;
        padding: 0.5rem 0.65rem;
        border-radius: 8px;
        margin-bottom: 0.75rem;
    }
    .trace-errors { margin-bottom: 0.75rem; display: grid; gap: 0.5rem; }
    .trace-error-card {
        border: 1px solid #fecaca;
        background: #fef2f2;
        color: #991b1b;
        border-radius: 8px;
        padding: 0.6rem;
    }
    .trace-table {
        width: 100%;
        border-collapse: collapse;
        table-layout: fixed;
    }
    .trace-table th, .trace-table td {
        border-bottom: 1px solid #eef2f7;
        padding: 0.5rem;
        text-align: left;
        vertical-align: top;
        overflow-wrap: anywhere;
    }
    .trace-table th {
        color: #4b5563;
        background: #f9fafb;
        font-weight: 700;
    }
    .trace-node-name { font-weight: 650; color: #111827; }
    .trace-badge {
        display: inline-block;
        border-radius: 999px;
        padding: 0.1rem 0.45rem;
        font-size: 0.75rem;
        font-weight: 700;
        background: #f3f4f6;
        color: #374151;
    }
    .trace-success { background: #dcfce7; color: #166534; }
    .trace-running { background: #dbeafe; color: #1d4ed8; }
    .trace-error { background: #fee2e2; color: #991b1b; }
    .trace-chip {
        display: inline-block;
        margin: 0 0.25rem 0.25rem 0;
        border-radius: 6px;
        background: #f3f4f6;
        padding: 0.12rem 0.35rem;
        color: #4b5563;
    }
    .trace-muted { color: #9ca3af; }
    @media (max-width: 900px) {
        .trace-summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .trace-table { font-size: 0.78rem; }
    }
    """

    return {"theme": theme, "css": custom_css}


def build_gradio_demo(
    *,
    process_message: Callable[..., Any],
    clear_conversation: Callable[..., Any],
    save_memory: Callable[..., Any],
    load_trace_panel: Callable[..., Any] | None = None,
    header_title: str = "🥗 膳食与营养助手",
    header_subtitle: str = "AI 驱动的智能营养顾问 — 支持食物查询、食谱生成、膳食规划",
    info_banner_html: str = "",
    debug_open: bool = False,
) -> gr.Blocks:
    """Build the shared Gradio interface with pluggable event handlers."""

    with gr.Blocks(title="膳食与营养助手") as demo:
        gr.HTML(
            f"""
            <div class="app-header">
                <h1>{header_title}</h1>
                <p>{header_subtitle}</p>
            </div>
            """
        )

        if info_banner_html:
            gr.HTML(f'<div class="info-banner">{info_banner_html}</div>')

        session_state = gr.State("")

        with gr.Row(equal_height=False):
            with gr.Column(scale=7):
                chatbot = gr.Chatbot(
                    label="",
                    height=600,
                    show_label=False,
                    avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=nutrition"),
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        label="",
                        placeholder="💬 输入你的问题，例如：鸡胸肉的热量是多少？",
                        lines=2,
                        show_label=False,
                        scale=8,
                    )
                    submit_btn = gr.Button("发送", variant="primary", scale=1, size="lg")

                with gr.Row():
                    clear_btn = gr.Button("🗑️ 清空对话", variant="secondary", size="sm")
                    save_btn = gr.Button("🧠 保存记忆", variant="secondary", size="sm")

            with gr.Column(scale=3):
                gr.HTML(
                    """
                    <div class="side-card">
                        <h3>💡 灵感触发</h3>
                        <p><b>简单查询：</b>"鸡胸肉的热量是多少？"</p>
                        <p><b>复杂任务：</b>"制定一周减脂计划"</p>
                        <p><b>营养分析：</b>"西兰花的营养价值"</p>
                        <p><b>食谱生成：</b>"帮我设计一份低脂午餐"</p>
                    </div>
                    """
                )

                gr.HTML(
                    """
                    <div class="side-card">
                        <h3>📖 支持功能</h3>
                        <ul>
                            <li>食物营养精准查询</li>
                            <li>个性化膳食计划生成</li>
                            <li>食谱智能推荐与改良</li>
                            <li>偏好记忆自动保存</li>
                        </ul>
                    </div>
                    """
                )

                with gr.Accordion("⚙️ 系统状态与调试", open=debug_open):
                    memory_status = gr.Textbox(
                        label="🧠 记忆状态",
                        interactive=False,
                        lines=1,
                        placeholder="等待对话...",
                    )
                    session_display = gr.Textbox(
                        label="🔑 Session ID",
                        interactive=False,
                        lines=1,
                        max_lines=1,
                    )
                    trace_status = gr.Textbox(
                        label="🧭 Trace 状态",
                        interactive=False,
                        lines=1,
                        max_lines=1,
                        value="暂无 Trace",
                    )
                    trace_refresh_btn = gr.Button("刷新最近一次追踪", variant="secondary", size="sm")
                    trace_view = gr.HTML(
                        """
                        <div class="trace-panel trace-empty">
                          <div>暂无可追踪的请求。发送一条消息后，这里会展示最近一次问答链路。</div>
                        </div>
                        """
                    )

        msg_input.submit(
            process_message,
            inputs=[msg_input, chatbot, session_state],
            outputs=[msg_input, chatbot, memory_status, session_state, session_display, trace_status, trace_view],
        )
        submit_btn.click(
            process_message,
            inputs=[msg_input, chatbot, session_state],
            outputs=[msg_input, chatbot, memory_status, session_state, session_display, trace_status, trace_view],
        )
        clear_btn.click(
            clear_conversation,
            inputs=[session_state],
            outputs=[chatbot, msg_input, memory_status, session_state, session_display, trace_status, trace_view],
        )
        save_btn.click(save_memory, inputs=[session_state], outputs=[memory_status])
        if load_trace_panel is not None:
            trace_refresh_btn.click(
                load_trace_panel,
                inputs=[session_state],
                outputs=[trace_status, trace_view],
            )

    return demo
