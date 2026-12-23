"""Score eight metrics for one WWTP simulation task."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
import re

import numpy as np

from scoring import CODE, dataset_path, load_task, reference_columns, score, task_evidence


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def load_json(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def tabulate(path, value, *, columns=None, stage_key=False):
    expected = columns if columns is not None else ["row_id", value]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        if stage_key and value == "prediction" and header == ["DateSerial", "Stage", "y_true", "y_pred"]:
            expected, value = header, "y_pred"
        elif stage_key and value != "prediction":
            if len(set(header)) != len(header) or not set(columns).issubset(header):
                raise ValueError(f"Missing or duplicate task columns in {path}")
            expected = header
        if header != expected:
            raise ValueError(f"Expected {','.join(expected)} in {path}")
        if stage_key:
            day, stage = header.index("DateSerial"), header.index("Stage")
        index = expected.index(value)
        result = {}
        for row in rows:
            if len(row) != len(expected):
                raise ValueError(f"Unexpected column count in {path}")
            key = (row[day], row[stage]) if stage_key else row[0]
            number = row[index]
            if not key or (stage_key and not all(key)) or key in result or not isfinite(float(number)):
                raise ValueError(f"Bad identifier or value in {path}")
            result[key] = float(number)
        return result


def repeated_ids(ids):
    """Generate the same 30 holdouts for training, scoring and replay."""
    from sklearn.model_selection import ShuffleSplit

    ids = np.array(sorted(ids, key=int))
    for n, (tr, te) in enumerate(ShuffleSplit(30, test_size=0.2, random_state=42).split(ids), 1):
        yield n, ids[tr], ids[te]


def test_labels(task, root=CODE):
    """Read observations for scoring after prediction, preserving the test row order."""
    meta = load_task(task, root)
    test = meta["dataset"]["test"]
    columns = reference_columns(task, root)
    if {"DateSerial", "Stage"}.issubset(columns[1:-1]):
        labels = tabulate(dataset_path(test, root), columns[-1], columns=columns[1:], stage_key=True)
    else:
        labels = tabulate(dataset_path(test, root), columns[-1], columns=columns)
    if len(labels) != test["sample_count"]:
        raise ValueError(f"Test row count disagrees with the task description for {task}")
    if task_evidence(task, root).get("protocol") == "repeat_30":
        training = meta["dataset"]["nontest"]
        pool = tabulate(dataset_path(training, root), columns[-1], columns=columns)
        if len(pool) != training["sample_count"] or pool.keys() & labels.keys():
            raise ValueError(f"Invalid resampling pool for {task}")
        pool.update(labels)
        return {f"{n:02d}:{key}": pool[key] for n, _, te in repeated_ids(pool) for key in te}
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--task", help="Task ID such as task1 or task01, for the organizer")
    source.add_argument("--targets", type=Path, help="CSV with row_id,target")
    parser.add_argument("--train", type=Path, help="Reference training CSV for a standalone --targets run")
    parser.add_argument("--predictions", type=Path, help="CSV with row_id,prediction or DateSerial,Stage,prediction for task1")
    parser.add_argument("--measurements", type=Path, help="IT, MPC, input_columns and target_column in JSON")
    parser.add_argument("--bounds", type=Path, help="Use alternative bounds only for a separate sensitivity analysis")
    parser.add_argument("--output", type=Path, help="New JSON file, defaults to standard output")
    args = parser.parse_args()
    try:
        run = load_json(args.measurements) if args.measurements else None
        bounds = load_json(args.bounds) if args.bounds else None
        actual = predicted = train_header = None
        if run is None or run.get("status", "success") == "success":
            if not (args.task or args.targets) or not args.predictions:
                parser.error("Supply --task or --targets together with --predictions")
            if args.task is not None:
                if not re.fullmatch(r"task[0-9]{1,2}", args.task):
                    parser.error("Expected a task ID such as task1 or task01")
                if args.train is not None:
                    parser.error("Use --train only with --targets")
                observations = test_labels(args.task)
                if run is not None:
                    train_header = reference_columns(args.task)
            else:
                observations = tabulate(args.targets, "target")
                if run is not None:
                    if args.train is None:
                        parser.error("Supply --train with --targets for eight-metric scoring")
                    with args.train.open(encoding="utf-8-sig", newline="") as stream:
                        train_header = next(csv.reader(stream), [])
            if isinstance(next(iter(observations), None), tuple):
                estimates = tabulate(args.predictions, "prediction", columns=["DateSerial", "Stage", "prediction"], stage_key=True)
            else:
                estimates = tabulate(args.predictions, "prediction")
            if list(observations) != list(estimates):
                parser.error("Prediction IDs differ from the answer key in content or order")
            actual = list(observations.values())
            predicted = list(estimates.values())
        result = score(actual, predicted, run, bounds, train_header=train_header)
        if args.output:
            dump(args.output, result)
        else:
            print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
