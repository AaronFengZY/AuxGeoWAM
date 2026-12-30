"""Shared command-line options and trial accounting."""

import argparse
import json
from pathlib import Path


def new_output(value):
    path = Path(value).resolve()
    if path.exists():
        raise argparse.ArgumentTypeError(f"Output already exists: {path}")
    return path


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--root", type=Path, required=True, help="Simulator checkout")
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--stats", type=Path, required=True)
    cli.add_argument(
        "--output", type=new_output, help="Save the summary and per-task counts as JSON"
    )
    return cli


def totals(rows):
    n = sum(row["trials"] for row in rows)
    successes = sum(row["successes"] for row in rows)
    return {"successes": successes, "trials": n, "percent": 100 * successes / n}


def report(benchmark, args, results, group):
    rows = []
    for row in results:
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "episodes"}), flush=True)
    if not rows:
        raise ValueError("No tasks evaluated")
    groups = {
        name: totals([row for row in rows if row[group] == name])
        for name in sorted({row[group] for row in rows})
    }
    summary = {
        "benchmark": benchmark,
        "checkpoint": args.checkpoint.name,
        "overall": totals(rows),
        f"by_{group}": groups,
    }
    if group == "category" and len(groups) == 7:
        summary["macro7_percent"] = sum(v["percent"] for v in groups.values()) / 7
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump({**summary, "tasks": rows}, stream, indent=2)
            stream.write("\n")
