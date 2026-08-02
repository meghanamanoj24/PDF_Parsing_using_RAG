# conftest.py — shared pytest configuration
# Adds the project root to sys.path so that `import app` works from tests/
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
