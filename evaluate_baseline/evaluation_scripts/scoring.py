"""Score predictions, inference costs and the variable columns read for a task."""

import json
from math import isfinite, log10
from pathlib import Path
from statistics import mean

import numpy as np


CODE = Path(__file__).resolve().parents[2]
DEFAULT_BOUNDS = {"tolerance_pct": 10, "WAPE": 50, "PBIAS": 20,
                  "ITPS": [0.0001, 0.1], "MPC": [5, 100000]}
METRICS = ("R2", "PHR", "WAPE", "PBIAS", "PCC", "ITPS", "MPC", "VRA")
PREDICTIVE_METRICS = ("R2", "PHR", "WAPE")


def dataset_path(spec, root=CODE):
    """Resolve a split inside this checkout, regardless of the checkout's name."""
    return root / spec["path"]


def load_task(task, root=CODE):
    path = root / "task/task_description" / f"task{int(task[4:])}.json"
    return json.loads(path.read_bytes())


def task_evidence(task, root=CODE):
    path = root / "evaluate_baseline/evaluation_protocol/task_evidence.json"
    return json.loads(path.read_bytes())[f"task{int(task[4:])}"]


def reference_columns(task, root=CODE):
    meta = load_task(task, root)
    inputs = [item["name"] for item in meta["feature"]]
    target = meta["label"]["name"]
    columns = ["row_id", *inputs, target]
    if not inputs or not all(columns) or len(set(columns)) != len(columns):
        raise ValueError(f"Expected distinct predictor names and exactly one response for {task}")
    return columns


def _clip(value):
    return min(1.0, max(0.0, value))


def _nonnegative(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _cost_score(key, value, bounds):
    pair = bounds.get(key)
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(f"Expected [minimum, maximum] for {key}")
    low, high = pair
    if not (_nonnegative(low) and _nonnegative(high) and high > low > 0):
        raise ValueError(f"Invalid scoring bounds for {key}")
    if value <= low:
        return 1.0
    if value >= high:
        return 0.0
    return (log10(high) - log10(value)) / (log10(high) - log10(low))


def _reading_score(run, header):
    """Give the recorded predictor set and response name equal weight."""
    if not header or len(header) < 3 or header[0] != "row_id" or len(set(header)) != len(header):
        raise ValueError("Expected unique training columns: row_id, predictors, response")
    inputs = run.get("input_columns", [])
    if not isinstance(inputs, list) or not all(isinstance(name, str) for name in inputs):
        raise ValueError("input_columns must be a list of column names")
    expected = set(header[1:-1])
    matched = len(expected.intersection(inputs))
    extra = len(inputs) - matched
    feature_score = matched / (len(expected) + extra)
    label_score = float(run.get("target_column") == header[-1])
    return (feature_score + label_score) / 2


def score(actual, predicted, run=None, bounds=None, *, train_header=None):
    """Return eight metrics. Prediction-only submissions have no composite score."""
    bounds = DEFAULT_BOUNDS if bounds is None else {**DEFAULT_BOUNDS, **bounds}
    tolerance = bounds["tolerance_pct"]
    if not _nonnegative(tolerance):
        raise ValueError("tolerance_pct must be a finite nonnegative percentage")
    for key in ("WAPE", "PBIAS"):
        if not _nonnegative(bounds[key]) or bounds[key] == 0:
            raise ValueError(f"{key} must be a finite positive percentage")
    status = "predictions_only" if run is None else run.get("status", "success")
    raw = dict.fromkeys(METRICS)
    normalized = dict.fromkeys(METRICS)
    result = dict(status=status, tolerance_pct=tolerance, raw=raw, normalized=normalized,
                  testing=None, predictive=None)
    if status == "testing_failed":
        normalized.update(dict.fromkeys(METRICS, 0.0))
        result["testing"] = result["predictive"] = 0.0
        return result
    if run is not None and status != "success":
        raise ValueError("Expected success or testing_failed")

    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.ndim != 1 or not y.size or p.shape != y.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Expected nonempty, aligned, finite observations and predictions")
    nonzero = y != 0
    result.update(n_test=len(y), n_nonzero=int(nonzero.sum()))
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        try:
            if np.any(y != y[0]):
                scale = np.abs(y).max()
                z = y / scale
                raw["R2"] = float(1 - np.sum((z - p / scale) ** 2) / np.sum((z - z.mean()) ** 2))
                normalized["R2"] = _clip(raw["R2"])
                if np.any(p != p[0]):
                    raw["PCC"] = float(np.corrcoef(z, p / np.abs(p).max())[0, 1])
                    normalized["PCC"] = _clip(raw["PCC"])
                else:
                    normalized["PCC"] = 0.0
            if nonzero.any():
                reference = y[nonzero]
                radius = np.abs(reference) * (tolerance / 100)
                hits = (p[nonzero] >= reference - radius) & (p[nonzero] <= reference + radius)
                normalized["PHR"] = float(np.mean(hits))
                raw["PHR"] = 100 * normalized["PHR"]
                error = p - y
                raw["WAPE"] = float(np.abs(error).sum() / np.abs(y).sum() * 100)
                normalized["WAPE"] = _clip(1 - raw["WAPE"] / bounds["WAPE"])
                total = y.sum()
                if total != 0:
                    raw["PBIAS"] = float(error.sum() / total * 100)
                    normalized["PBIAS"] = _clip(1 - abs(raw["PBIAS"]) / bounds["PBIAS"])
        except FloatingPointError as exc:
            raise ValueError("Numerical overflow in prediction scoring") from exc

    predictive = [normalized[k] for k in PREDICTIVE_METRICS if normalized[k] is not None]
    result["predictive"] = mean(predictive) if predictive else None
    if run is None:
        return result
    if not _nonnegative(run.get("IT")):
        raise ValueError("IT must be the total inference time in seconds")
    if type(run.get("MPC")) is not int or run["MPC"] < 0:
        raise ValueError("MPC must be a nonnegative integer parameter count")
    raw["ITPS"] = 1000.0 * (run["IT"] / len(y))
    raw["MPC"] = run["MPC"]
    for key in ("ITPS", "MPC"):
        normalized[key] = _cost_score(key, raw[key], bounds)
    normalized["VRA"] = _reading_score(run, train_header)
    raw["VRA"] = 100 * normalized["VRA"]
    result["testing"] = mean(value for value in normalized.values() if value is not None)
    return result
