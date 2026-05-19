"""Main entry point for Nutrition Assistant."""

import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.web.app import create_gradio_app


def main():
    """Run the Gradio web interface."""
    demo = create_gradio_app()
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()