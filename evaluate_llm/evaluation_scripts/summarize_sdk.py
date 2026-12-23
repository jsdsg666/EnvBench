"""Audit saved trials offline and summarize tasks, independent runs and models."""

import argparse
from datetime import datetime
from hashlib import sha256
from math import isclose
from pathlib import Path
import sys

import pandas as pd

from models import MODELS, REPLICATES, interrupted_dir, trial_dir
from sdk_metrics import AUTONOMOUS, COSTS, score_process

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluate_baseline/evaluation_scripts"))
from evaluate import load_json, tabulate, test_labels
from scoring import CODE, METRICS, reference_columns, score, task_evidence


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(saved, computed, key):
    if isinstance(computed, dict):
        for name, value in computed.items():
            compare(saved[name], value, f"{key}.{name}")
    elif isinstance(computed, float):
        require(isclose(saved, computed, rel_tol=1e-12, abs_tol=1e-12), f"{key} mismatch")
    else:
        require(saved == computed, f"{key} mismatch")


def flatten(result):
    return {**result["raw"], **{"normalized_" + k: v for k, v in result["normalized"].items()}}


def verify_predictions(folder, labels, header, test):
    for name in ("testing/test_01.py", "prompt.md"):
        require((folder / name).is_file(), f"{folder} missing {name}")
    stage_key = isinstance(next(iter(labels)), tuple)
    ids = ["DateSerial", "Stage"] if stage_key else ["row_id"]
    pred = tabulate(folder / "predictions.csv", "prediction", columns=ids + ["prediction"], stage_key=stage_key)
    require(list(labels) == list(pred), f"{folder} prediction IDs or order differ")
    vector = list(pred.values())
    pairs = pd.read_csv(folder / "result.csv", dtype={k: str for k in ids}, float_precision="round_trip")
    expected = pd.DataFrame(list(labels), columns=ids).assign(y_true=list(labels.values()), y_pred=vector)
    pd.testing.assert_frame_equal(pairs, expected, check_dtype=False, check_exact=True)
    measurements = load_json(folder / "measurements.json")
    require(measurements.get("status") == "success", f"{folder} invalid model status")
    features = measurements["input_columns"]
    require(measurements["target_column"] == header[-1] and isinstance(features, list) and features
            and header[0] not in features and header[-1] not in features, f"{folder} invalid variable selection")
    runs = test.get("runs", [])
    require(len(runs) == test["folds"] and sum(r["rows"] for r in runs) == len(labels),
            f"{folder} test fold sizes differ")
    require(all(r["input_columns"] == features and r["mpc_source"] in {"benchmark", "submission"}
                and r["IT"] >= 0 and r["MPC"] >= 0 and r["rows"] > 0 for r in runs),
            f"{folder} invalid fold measurement")
    compare(measurements, dict(IT=sum(r["IT"] for r in runs), MPC=max(r["MPC"] for r in runs),
                               mpc_source=sorted({r["mpc_source"] for r in runs})), str(folder))
    result = score(list(labels.values()), vector, measurements, train_header=header)
    raw = pd.read_csv(folder / "raw_metrics.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(raw, pd.DataFrame([result["raw"]], dtype=float),
                                  check_dtype=False, rtol=1e-12, atol=1e-12)
    return result, vector, ",".join(measurements.get("mpc_source", []))


def verify_run(folder, task, method, used_ids, n_folds):
    usage, events = (load_json(folder / f"{name}.json") for name in ("usage", "events"))
    model = MODELS[method]
    replicate = REPLICATES[method]
    key = f"{task}/{method}"
    require(usage.get("protocol") == AUTONOMOUS, f"{key} protocol mismatch")
    compare(usage, dict(task=task, model=model, replicate=replicate), key)
    success = usage["status"] == "success"
    require(success or (usage["status"] == "failed" and usage.get("error")), f"{key} no terminal status")
    ids = {role: thread["id"] for role, thread in usage["threads"].items()}
    roles = {"agent"}
    require(set(ids) <= roles and all(ids.values()) and
            len(set(ids.values())) == len(ids) and not used_ids.intersection(ids.values()),
            f"{key} invalid or reused SDK threads")
    used_ids.update(ids.values())
    requests = events["requests"]
    require(all(r["model"] == model and r["conversation.id"] in ids.values() for r in requests),
            f"{key} request attributed to another model or thread")
    blocked = events.get("rate_limited_requests", [])
    prior_ids = {r["conversation.id"] for r in blocked}
    require(not prior_ids.intersection(used_ids) and
            all(r["model"] == model and str(r["http.response.status_code"]) == "429" for r in blocked),
            f"{key} unexpected request in quota pauses")
    used_ids.update(prior_ids)
    stages = events["stages"]
    files = sorted(p.name for p in (folder / "training").glob("train_*.py"))
    numbers = list(range(1, len(stages) + 1))
    require(len(stages) <= 5 and [s["attempt"] for s in stages] == numbers and
            files == [f"train_{i:02d}.py" for i in numbers], f"{key} invalid training attempts")
    statuses = [s["status"] for s in stages]
    require(set(statuses) <= {"failure", "success"}, f"{key} invalid attempt status")
    turns = events["turns"]
    start, end = (datetime.fromisoformat(usage[k]) for k in ("started_utc", "completed_utc"))
    duration = (end - start).total_seconds()
    require(start.tzinfo and end.tzinfo and duration >= 0
            and isclose(duration, usage["elapsed_seconds"], rel_tol=0, abs_tol=1e-6),
            f"{key} elapsed time must cover the entire trial")
    if usage.get("attempt", 1) > 1:
        first = load_json(interrupted_dir(folder, 1) / "usage.json")
        require(first["started_utc"] == usage["started_utc"], f"{key} clock reset on resume")
    require(usage.get("prompt_sha256") == sha256((folder / "prompt.md").read_bytes()).hexdigest(),
            f"{key} prompt checksum mismatch")
    require(all(t["role"] == "agent" and t["thread_id"] == ids.get("agent") for t in turns),
            f"{key} unexpected agent thread")
    test = events.get("test")
    files = sorted(p.name for p in (folder / "testing").glob("test_*.py"))
    require(files in ([], ["test_01.py"]), f"{key} invalid test submissions")
    if test:
        require(stages and statuses[-1] == "success" and test["status"] in {"success", "failure"},
                f"{key} test without a valid final training submission")
    if success:
        require(test and test["status"] == "success" and test["folds"] == n_folds,
                f"{key} incomplete test evidence")
        require(sum(r["IT"] for r in test["runs"]) <= duration + 1e-6,
                f"{key} inference times exceed the end-to-end duration")
        actions = events.get("actions", [])
        require(len(actions) == len(turns) and
                [t.get("stage") for t in turns] == ["task"] + ["execution_result"] * (len(turns) - 1),
                f"{key} expected one initial task followed by execution feedback")
        submitted = [(a.get("file"), a["status"]) for a in actions if a.get("file") not in (None, "analysis.py")]
        expected = [(f"training/train_{s['attempt']:02d}.py", s["status"]) for s in stages]
        require(submitted == expected + [("testing/test_01.py", "success")]
                and actions[-1].get("file") == "testing/test_01.py", f"{key} inconsistent submissions")
        require(stages and turns and set(ids) == roles and not usage.get("error"), f"{key} missing evidence")
        require(all(t["status"] == "completed" and t["thread_id"] == ids[t["role"]] for t in turns),
                f"{key} SDK turns do not match submissions")
        replies = {r["conversation.id"] for r in requests if str(r["http.response.status_code"]) == "200"}
        require(replies == set(ids.values()), f"{key} no model response for a completed thread")
    process = score_process(usage, events)
    recorded = load_json(folder / "llm_scores.json")
    require(all(recorded[k].keys() == v.keys() for k, v in process.items()), f"{key} unexpected process metrics")
    compare(recorded, process, f"{key}.process")
    return success, process, len(stages), events.get("test"), usage


def run_summary(metrics):
    # The two scorers already distinguish zero scores from unavailable measurements.
    normalized = [f"normalized_{k}" for k in METRICS]
    fields = [*normalized, "testing", "predictive", *METRICS, *COSTS, *(f"normalized_{k}" for k in COSTS)]
    rows = []
    for method, model in MODELS.items():
        trials = metrics[metrics.method == method]
        if trials.empty:
            continue
        valid = trials.status.eq("success")
        completed = int(valid.sum())
        means = trials[fields].astype(float).mean(skipna=True).to_dict()
        means.update(base_method=method.rsplit("_", 1)[0], replicate=REPLICATES[method])
        for k in COSTS:
            observed = trials.loc[valid, k].dropna().astype(float)
            means[k] = observed.mean()
            means[f"n_{k}"] = len(observed)
        rows.append(dict(method=method, model=model, tasks=len(trials), completed=completed,
                         failed=len(trials)-completed, **means))
    return pd.DataFrame(rows)


def repeated_summaries(metrics, runs):
    """Average repeats per task first so each task has equal weight, including in partial reports."""
    fields = [*METRICS, "testing", "predictive", *COSTS, *(f"normalized_{k}" for k in (*METRICS, *COSTS))]
    trials = metrics.copy()
    trials[fields] = trials[fields].astype(float)
    trials["completed"] = trials.status.eq("success").astype(int)
    trials["failed"] = 1 - trials.completed
    trials.loc[trials.failed.eq(1), list(COSTS)] = float("nan")
    counts = dict(trials=("method", "size"), completed=("completed", "sum"), failed=("failed", "sum"))
    groups = trials.groupby(["task", "base_method"], sort=False)
    means = groups[fields].mean()
    comparison = groups.agg(stratum=("stratum", "first"), n_test=("n_test", "first"),
                            n_nonzero=("n_nonzero", "first"), **counts).join(means)
    comparison["status"] = "mixed"
    comparison.loc[comparison.failed == 0, "status"] = "success"
    comparison.loc[comparison.completed == 0, "status"] = "testing_failed"

    by_model = trials.groupby("base_method", sort=False)
    models = by_model.agg(model=("model", "first"), tasks=("task", "nunique"),
                          runs=("method", "nunique"), **counts)
    models = models.join(by_model[list(COSTS)].count().add_prefix("n_"))
    models = models.join(means.groupby(level="base_method", sort=False).mean())
    # Sample standard deviations across independent run means, undefined for a single run.
    models = models.join(runs.groupby("base_method")[fields].std(ddof=1).add_suffix("_std"))
    tasks = trials.groupby("task", sort=False).agg(stratum=("stratum", "first"),
                                                  models=("base_method", "nunique"), **counts)
    tasks = tasks.join(means.groupby(level="task", sort=False).mean())
    return (models.rename_axis("method").reset_index(), tasks.reset_index(),
            comparison.reset_index().rename(columns={"base_method": "method"}))


def compare_baselines(root, predictions, compared):
    """Include only baselines with matching held-out rows and labels."""
    def available(folder):
        return (folder / "metrics.csv").is_file() and (folder / "predictions.csv").is_file()

    tasks = predictions.task.unique()
    folders = [root] if available(root) else [root / t for t in tasks if available(root / t)]
    keys = ["task", "row_id", "y_true"]
    baselines = []
    for folder in folders:
        base = pd.read_csv(folder / "metrics.csv", float_precision="round_trip")
        reference = pd.read_csv(folder / "predictions.csv", float_precision="round_trip",
                                dtype={"row_id": str, "DateSerial": str, "Stage": str})
        if folder != root:
            for table in (base, reference):
                if "task" not in table:
                    table.insert(0, "task", folder.name)
                require(table.task.eq(folder.name).all(), f"Unexpected baseline task in {folder}")
            if "row_id" not in reference:
                reference["row_id"] = reference.DateSerial + ":" + reference.Stage
        base = base[base.task.isin(tasks)].copy()
        if base.empty:
            continue
        require(set(base.columns) == set(compared.loc[:, :"predictive"].columns),
                f"Baseline columns differ in {folder}")
        actual = predictions.loc[predictions.task.isin(base.task), keys].reset_index(drop=True)
        expected = reference.loc[reference.task.isin(base.task), keys].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, check_exact=True, check_dtype=False)
        base["trials"] = 1
        base["completed"] = base.status.eq("success").astype(int)
        base["failed"] = 1 - base.completed
        baselines.append(base[compared.columns])
    result = pd.concat([*baselines, compared], ignore_index=True)
    require(not result.duplicated(["task", "method"]).any(), "Duplicate task and method")
    return result.sort_values("task", key=lambda col: col.str[4:].astype(int), kind="stable")


def summarize(root=CODE, *, tasks=None, models=None):
    output = root / "result_llm"
    catalog = sorted((p.stem for p in (root / "task/task_description").glob("task*.json")),
                     key=lambda t: int(t[4:]))
    groups = {}
    for task in catalog:
        if tasks and task not in tasks:
            continue
        methods = []
        for method in MODELS:
            if models and method not in models:
                continue
            path = trial_dir(output, task, method) / "usage.json"
            if not path.is_file() or load_json(path)["status"] in {"quota_wait", "interrupted", "running"}:
                continue
            methods.append(method)
        if methods:
            groups[task] = methods
    require(groups, f"No matching terminal trials in {output}")
    require(not tasks or set(groups) == set(tasks), "Missing requested task")
    require(not models or set(models) == set().union(*groups.values()), "Missing requested model")
    if tasks and models:
        require(all(set(ms) == set(models) for ms in groups.values()), "Missing requested task and model pair")
    rows, vectors, used_ids = [], [], set()
    for task, methods in groups.items():
        labels, header = test_labels(task, root), reference_columns(task, root)
        evidence = task_evidence(task, root)
        stratum = "core" if evidence["scope"] == "plant" else "unit"
        folds = {"rolling_year": 3, "repeat_30": 30, None: 1}[evidence.get("protocol")]
        ids = [":".join(k) if isinstance(k, tuple) else k for k in labels]
        table = pd.DataFrame({"task": task, "row_id": ids, "y_true": list(labels.values())})
        prompt_path = output / "batch/prompts" / f"{task}.md"
        prompt = prompt_path.read_bytes()
        require(prompt.strip(), f"{task} empty prompt")
        for method in methods:
            folder = trial_dir(output, task, method)
            require((folder / "prompt.md").read_bytes() == prompt, f"{task}/{method} prompt differs")
            success, process, attempts, test, usage = verify_run(folder, task, method, used_ids, folds)
            if success:
                result, table[method], source = verify_predictions(folder, labels, header, test)
            else:
                result = score(None, None, {"status": "testing_failed"})
                table[method] = float("nan")
                source = None
            compare(load_json(folder / "scores.json"), result, f"{task}/{method}.simulation")
            rows.append(dict(task=task, stratum=stratum, method=method, status=result["status"],
                             n_test=result.get("n_test"), n_nonzero=result.get("n_nonzero"),
                             **flatten(result), testing=result["testing"], predictive=result["predictive"],
                             **flatten(process), train_attempts=attempts, mpc_source=source,
                             model=usage["model"], replicate=usage["replicate"],
                             base_method=method.rsplit("_", 1)[0], started_utc=usage["started_utc"],
                             completed_utc=usage["completed_utc"]))
        vectors.append(table)

    metrics = pd.DataFrame(rows)
    for k in ("n_test", "n_nonzero", "MPC", "MRC", "IT", "OT"):
        metrics[k] = metrics[k].astype("Int64")
    runs = run_summary(metrics)
    summary, tasks_table, compared = repeated_summaries(metrics, runs)
    predictions = pd.concat(vectors, ignore_index=True)
    columns = [*metrics.loc[:, :"predictive"].columns, "trials", "completed", "failed"]
    comparison = compare_baselines(root / "result_baseline", predictions, compared[columns])
    tables = dict(metrics=metrics, run_summary=runs, model_summary=summary, task_summary=tasks_table,
                  predictions=predictions, comparison=comparison)
    if tasks or models:
        output /= "selection"
        output.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
    print(f"Verified {len(metrics)} trials, {metrics.status.eq('success').sum()} completed, "
          f"{len(comparison)} comparison rows in {output}.")
    print(tables["model_summary"][["method", "tasks", "completed", "failed", "R2", "predictive", "testing"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", help="Autonomous task IDs to summarize in selection/")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), help="Autonomous methods to summarize in selection/")
    args = parser.parse_args()
    try:
        summarize(**vars(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
