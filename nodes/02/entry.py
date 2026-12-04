from pathlib import Path
import sys

# Direct invocation: python nodes/<node>/entry.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from node_runtime import configure

configure()

import argparse
import json

from workflow_02_seg import run_segment


def main():
    parser = argparse.ArgumentParser(description="Run the default node 02 tracking chain.")
    parser.add_argument("--segment", required=True)
    args = parser.parse_args()
    print(json.dumps(run_segment(args.segment), ensure_ascii=False))


if __name__ == "__main__":
    main()
