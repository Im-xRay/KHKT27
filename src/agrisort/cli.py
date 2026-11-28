"""Unified CLI dispatcher: python -m agrisort <command> [args]."""

from __future__ import annotations

import sys

COMMANDS = {
    "collect": "agrisort.data.collector",
    "clean": "agrisort.data.cleaner",
    "label": "agrisort.data.labeler",
    "visualize": "agrisort.data.visualizer",
    "train": "agrisort.training.trainer",
    "export": "agrisort.export.tflite_int8",
    "header": "agrisort.export.header_gen",
    "eval-tflite": "agrisort.inference.tflite_runner",
    "simulate": "agrisort.inference.simulator",
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python -m agrisort <command> [options]")
        print("Commands:", ", ".join(COMMANDS))
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        print(f"Unknown command '{cmd}'. Available: {', '.join(COMMANDS)}")
        sys.exit(2)

    import importlib

    sys.argv = [f"agrisort {cmd}", *sys.argv[2:]]
    mod = importlib.import_module(COMMANDS[cmd])
    mod.main()


if __name__ == "__main__":
    main()
