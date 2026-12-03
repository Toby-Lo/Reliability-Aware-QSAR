
import sys as _sys
from pathlib import Path as _Path
_repo = _Path(__file__).resolve().parents[0]
_sys.path.insert(0, str(_repo))
_sys.path.insert(0, str(_repo / "scripts" / "revision"))
