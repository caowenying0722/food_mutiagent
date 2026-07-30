"""Entrypoint for frontend-only Gradio development."""

from src.web.frontend_dev import demo, get_ui_launch_kwargs, resolve_frontend_dev_port


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=resolve_frontend_dev_port(),
        **get_ui_launch_kwargs(),
    )
