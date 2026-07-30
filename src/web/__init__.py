"""Web package."""


def create_gradio_app():
    from src.web.app import create_gradio_app as _create_gradio_app

    return _create_gradio_app()


__all__ = ["create_gradio_app"]
