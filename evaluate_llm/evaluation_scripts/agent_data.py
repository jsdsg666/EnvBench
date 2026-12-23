"""Host-side outer splits and scoring for autonomous submissions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluate_baseline/evaluation_scripts"))
from evaluate import dump, repeated_ids, test_labels
from scoring import CODE, dataset_path, load_task, reference_columns, score, task_evidence


def folds(task):
    """Yield one raw training table and its label-free test inputs at a time."""
    dataset = load_task(task)["dataset"]
    protocol = task_evidence(task).get("protocol")
    header = reference_columns(task)
    rolling = protocol == "rolling_year"
    # Task 1 has no physical row_id. Both key columns are also raw predictors.
    columns = header[1:] if rolling else header
    keys = ["DateSerial", "Stage"] if rolling else ["row_id"]

    def read(split, names):
        spec = dataset[split]
        frame = pd.read_csv(dataset_path(spec), usecols=names,
                            dtype={"row_id": str}, float_precision="round_trip")[names]
        if len(frame) != spec["sample_count"] or frame[keys].isna().any().any():
            raise ValueError(f"{task} invalid sample count or missing row identifier in {split}")
        return frame

    train = read("nontest", columns)
    # Only the organizer needs these labels, for rows entering a later training fold.
    test = read("test", columns if protocol else columns[:-1])
    if pd.concat([train[keys], test[keys]]).duplicated().any():
        raise ValueError(f"{task} duplicate row identifiers")
    if rolling:
        years = pd.to_datetime(test.DateSerial, unit="D", origin="1899-12-30").dt.year
        for year in (2006, 2007, 2008):
            past = pd.concat([train, test.loc[years < year]], ignore_index=True)
            future = test.loc[years == year, columns[:-1]]
            if future.empty or past.DateSerial.max() >= future.DateSerial.min():
                raise ValueError("Invalid chronological window")
            yield past, future.reset_index(drop=True)
    elif protocol == "repeat_30":
        pool = pd.concat([train, test]).set_index("row_id")
        for n, tr, te in repeated_ids(pool.index):
            if n == 1 and (list(tr) != list(train.row_id) or list(te) != list(test.row_id)):
                raise ValueError("Saved files disagree with the first paper split")
            inputs = pool.loc[te, header[1:-1]].reset_index()
            inputs["row_id"] = f"{n:02d}:" + inputs["row_id"]
            yield pool.loc[tr].reset_index(), inputs
    elif protocol is None:
        yield train, test
    else:
        raise ValueError(f"Unknown protocol {protocol}")


def save_result(task, dest, predictions, measurements):
    """Score the ordered predictions only after all outer folds have finished."""
    if measurements.get("status") != "success":
        raise ValueError("Expected a completed submission")
    labels = test_labels(task)
    actual = list(labels.values())
    predictions = np.asarray(predictions, dtype=float)
    result = score(actual, predictions, measurements, train_header=reference_columns(task))
    keys = ["DateSerial", "Stage"] if isinstance(next(iter(labels)), tuple) else ["row_id"]
    ids = pd.DataFrame(list(labels), columns=keys)
    dump(dest / "measurements.json", measurements)
    ids.assign(prediction=predictions).to_csv(dest / "predictions.csv", index=False, mode="x", lineterminator="\n")
    ids.assign(y_true=actual, y_pred=predictions).to_csv(dest / "result.csv", index=False, mode="x", lineterminator="\n")
    pd.DataFrame([result["raw"]]).to_csv(dest / "raw_metrics.csv", index=False, mode="x", lineterminator="\n")
    dump(dest / "scores.json", result)
    return result
