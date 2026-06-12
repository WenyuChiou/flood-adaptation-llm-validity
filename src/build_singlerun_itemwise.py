"""Compatibility wrapper for floodllm.datasets.extract_single_run."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floodllm.datasets import extract_single_run


def main():
    tag_or_arm = sys.argv[1] if len(sys.argv) > 1 else "fiwg12bD3"
    run_id = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    extract_single_run(tag_or_arm, run_id=run_id)


if __name__ == "__main__":
    main()
