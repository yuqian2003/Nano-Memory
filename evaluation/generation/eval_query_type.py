"""Compatibility entry point. Use the repository's top-level eval_query_type.py."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from eval_query_type import main
    main()
