from pathlib import Path
import sys

# Direct invocation: python nodes/<node>/entry.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from node_runtime import configure

configure()

from s015_object_model import main


if __name__ == "__main__":
    sys.exit(main())
