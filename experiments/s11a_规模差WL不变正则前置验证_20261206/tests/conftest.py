from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import s11_io  # Register the pinned upstream module paths before collection.
