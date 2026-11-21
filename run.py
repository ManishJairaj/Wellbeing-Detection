"""
Wellbeing Detective — Application entry point.

Usage:
  python run.py

Requirements:
  Python 3.11+ in virtual environment
  pip install -r requirements.txt
  python -m spacy download en_core_web_sm
"""
from __future__ import annotations
import sys
import logging

logger = logging.getLogger(__name__)


def check_python_version() -> None:
    """Ensure we're running on Python 3.11."""
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 11):
        print(f"ERROR: Python 3.11+ required. Got {major}.{minor}")
        print("Please activate your Python 3.11 virtual environment.")
        sys.exit(1)
    if (major, minor) > (3, 13):
        print(f"WARNING: Python {major}.{minor} detected. Developed for 3.11.")


if __name__ == "__main__":
    check_python_version()

    import os
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])

    print("=" * 60)
    print("  Wellbeing Detective — NLP Wellbeing Journal System")
    print(f"  Visit: http://localhost:{port}")
    print(f"  API Docs: http://localhost:{port}/api/docs")
    print("=" * 60)
    print()
    print("NOTE: First startup downloads NLP models (~350 MB total).")
    print("Subsequent startups use cached models (~15 seconds to load).")
    print()

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        reload=False,  # Reload conflicts with model loading
        log_level="info",
    )
