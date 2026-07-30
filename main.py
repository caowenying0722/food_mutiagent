"""Main entry point for Nutrition Assistant."""

import os
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

# Load local runtime secrets before importing modules that build CONFIG.
load_dotenv(project_root / ".env", override=False)
env_name = os.getenv("NUTRITION_ENV", "dev").strip().lower() or "dev"
load_dotenv(project_root / f".env.{env_name}", override=False)

from src.web.app import create_gradio_app
from src.web.ui import get_ui_launch_kwargs
from src.logging_config import configure_logging
from src.management.server import start_management_server


def main():
    """Run the Gradio web interface."""
    configure_logging()
    demo = create_gradio_app()
    start_management_server()
    demo.launch(server_name="0.0.0.0", server_port=7860, **get_ui_launch_kwargs())


if __name__ == "__main__":
    main()
