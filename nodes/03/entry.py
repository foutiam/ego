from pathlib import Path
import sys

# Direct invocation: python nodes/<node>/entry.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from node_runtime import configure

configure()

import argparse
import json

import data_root
import workflow_recorded_perception as perception
from workflow_segments import Segments


def main():
    parser = argparse.ArgumentParser(description="Run node 03 on one registered recording segment.")
    parser.add_argument("--segment", required=True)
    parser.add_argument("--method", choices=("human_emf_tip_ik", "hand03_touch_fast"), default="human_emf_tip_ik")
    args = parser.parse_args()
    segments = Segments()
    segment = segments.resolve(args.segment)
    folder = data_root.layer("tmp") / "node-03" / segment.key
    folder.mkdir(parents=True, exist_ok=True)
    result = perception.run(segment, segments.registry, "skeleton", args.method, folder / f"{args.method}.json")
    print(json.dumps({key: result.get(key) for key in ("status", "reason", "method")}, ensure_ascii=False))
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
