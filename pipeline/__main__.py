"""Run with python -m pipeline from the repository root."""

import argparse
import json
from pathlib import Path

from . import MODELS, PROJECT
from .paths import COMPARISON_CSV, detector_paths
from .checkpoints import fetch, register, status
from .data import audit


def main():
    parser = argparse.ArgumentParser(description="LogoSpotter-G9 data and saved-model pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Verify frozen data and published checkpoints offline")
    commands.add_parser("status", help="Show available checkpoints by owner")
    add = commands.add_parser("register", help="Register a validation-selected local checkpoint")
    add.add_argument("detector", choices=MODELS)
    add.add_argument("source", type=Path)
    add.add_argument("--filename", help="Unique published filename for the selected checkpoint")
    add.add_argument("--url", help="Optional public release URL for the same file")
    download = commands.add_parser("fetch", help="Fetch and verify published weights")
    download.add_argument("detector", choices=MODELS)
    run = commands.add_parser("run", help="Audit, run saved YOLO26 on test and score it")
    run.add_argument("--device", default=PROJECT["test_device"])
    rescore = commands.add_parser("score", help="Audit and score an existing prediction export")
    rescore.add_argument("detector", choices=MODELS)
    commands.add_parser("compare", help="Re-score all five current exports with one evaluator")
    args = parser.parse_args()
    if args.command == "status":
        status()
        return
    if args.command == "register":
        print(register(args.detector, args.source, args.url, filename=args.filename))
        return
    if args.command == "fetch":
        print(fetch(args.detector))
        return

    summary = audit()
    print(json.dumps(summary, indent=2))
    if args.command == "check":
        status()
        return

    from .evaluation import infer_yolo, score, write_csv

    if args.command == "run":
        infer_yolo(args.device)
        score("yolo26")
    elif args.command == "score":
        score(args.detector)
    elif args.command == "compare":
        missing = [k for k in MODELS if not (detector_paths(k).evaluation / "predictions.json").is_file()]
        if missing:
            raise ValueError("Missing exports: " + ", ".join(missing))
        rows = [score(k) for k in MODELS]
        mismatched = [row["detector"] for row in rows if row["device"] != PROJECT["test_device"]]
        if mismatched:
            raise ValueError(f"Re-run final inference on {PROJECT['test_device']} for: " + ", ".join(mismatched))
        rows.sort(key=lambda row: row["AP50_95"], reverse=True)
        COMPARISON_CSV.parent.mkdir(parents=True, exist_ok=True)
        write_csv(COMPARISON_CSV, rows, rows[0].keys())
        print(COMPARISON_CSV)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError, KeyError) as error:
        raise SystemExit(f"Pipeline stopped: {error}") from error
