"""Run with: streamlit run streamlit_app.py"""

import sys
from pathlib import Path

# Lets Streamlit Community Cloud import the src/ package without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from claimwise.app import main  # noqa: E402

main()