"""Fit reviewed source methods, ordinary least squares and a fixed DNN on each task."""

from argparse import ArgumentParser
from importlib import import_module
from inspect import getmodule, getsource
from pathlib import Path
from textwrap import dedent
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate import dump, test_labels, repeated_ids
from scoring import CODE, dataset_path, load_task, reference_columns, score, task_evidence


def linear():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression(n_jobs=1))


def neural():
    estimator = TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                               solver="adam", max_iter=500, random_state=42),
        transformer=StandardScaler(),
    )
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def load_split(path, columns=None):
    keys = ["DateSerial", "Stage"]
    if columns and set(keys).issubset(columns):
        # The reference header uses a virtual row_id. Both physical keys are predictors.
        names = columns[1:]
        frame = pd.read_csv(path, usecols=names, float_precision="round_trip")[names]
        if frame[keys].isna().any().any() or not (frame["Coliform_inf"] > 0).all():
            raise ValueError(f"Missing stage identifier or invalid Coliform_inf in {path}")
        frame.index = pd.MultiIndex.from_frame(frame[keys].astype(str))
        frame["Coliform_inf"] = np.log(frame["Coliform_inf"])
        return frame
    return pd.read_csv(path, index_col="row_id", dtype={"row_id": str},
                       float_precision="round_trip", usecols=columns)


def fit(model, train, target="target"):
    x, y = train.drop(columns=target), train[target]
    columns = dict(input_columns=list(x.columns), target_column=y.name)
    model.fit(x, y)
    return columns


def predict(model, test, method, online=False):
    if online and (not test.index.is_monotonic_increasing or not test.index.is_unique):
        raise ValueError("Expected strictly increasing timestamps")
    batches = (test.iloc[i:i + 1].copy() for i in range(len(test))) if online else (test,)
    elapsed = 0.0
    outputs = []
    for batch in batches:
        start = perf_counter()
        values = np.asarray(model.predict(batch))
        elapsed += perf_counter() - start
        if values.shape != (len(batch),) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {method} predictions")
        outputs.append(values)
    values = np.concatenate(outputs)
    if method == "lin":
        count = model[-1].coef_.size + np.size(model[-1].intercept_)
    elif method == "dnn":
        net = model[-1].regressor_
        count = sum(a.size for a in net.coefs_ + net.intercepts_)
    else:
        count = model.parameter_count_
    # Keep float32 tree estimates exact when CSV readers parse them as doubles.
    return values.astype(float, copy=False), dict(status="success", IT=elapsed, MPC=int(count))


def partitions(train, test, target, protocol):
    """Expose the outcome of a row only in folds where that row is in training."""
    if protocol == "rolling_year":
        years = pd.to_datetime(test.DateSerial, unit="D", origin="1899-12-30").dt.year
        for year in (2006, 2007, 2008):
            past = pd.concat([train, test.loc[years < year]])
            future = test.loc[years == year].drop(columns=target)
            if future.empty or past.DateSerial.max() >= future.DateSerial.min():
                raise ValueError("Invalid chronological window")
            yield past, future
    elif protocol == "repeat_30":
        pool = pd.concat([train, test])
        for n, tr, te in repeated_ids(pool.index):
            if n == 1 and (list(tr) != list(train.index) or list(te) != list(test.index)):
                raise ValueError("Saved files disagree with the first paper split")
            predictors = pool.loc[te].drop(columns=target)
            predictors.index = predictors.index.map(lambda key: f"{n:02d}:{key}")
            yield pool.loc[tr], predictors
    else:
        raise ValueError(f"Unknown protocol {protocol}")


def predict_folds(factory, train, test, target, method, protocol):
    results = []
    total, peak = 0.0, 0
    for training, inputs in partitions(train, test, target, protocol):
        model = factory()
        columns = fit(model, training, target)
        estimates, costs = predict(model, inputs, method)
        results.append(pd.Series(estimates, index=inputs.index, name="prediction"))
        total += costs["IT"]
        peak = max(peak, costs["MPC"])
    measurements = dict(status="success", IT=total, MPC=peak, **columns)
    return pd.concat(results, verify_integrity=True), measurements


def snapshot(dest, method, factory, train_path, test_path, header, protocol=None, online=False):
    """Save the exact functions used, with a replay entry point that writes only to stdout."""
    if method == "ori":
        model = getsource(getmodule(factory))
    else:
        imports = {
            "lin": "from sklearn.linear_model import LinearRegression\n",
            "dnn": ("from sklearn.compose import TransformedTargetRegressor\n"
                    "from sklearn.neural_network import MLPRegressor\n"),
        }[method]
        imports += ("from sklearn.impute import SimpleImputer\nfrom sklearn.pipeline import make_pipeline\n"
                    "from sklearn.preprocessing import StandardScaler\n")
        model = imports + "\n\n" + dedent(getsource(factory)) + f"\n\nbuild = {factory.__name__}\n"
    train = "import numpy as np\nimport pandas as pd\n\n\n" + getsource(load_split) + "\n\n" + getsource(fit)
    test = "import numpy as np\nfrom time import perf_counter\n\n\n" + getsource(predict)
    if protocol:
        test = "import pandas as pd\n" + test
        for helper in (repeated_ids, partitions, predict_folds):
            test += "\n\n" + getsource(helper)
    test += f'''

if __name__ == "__main__":
    from pathlib import Path
    from threadpoolctl import threadpool_limits
    from model import build
    from train import fit, load_split

    # For snapshots outside the checkout, launch this script from the repository root.
    root = next((p for p in Path(__file__).resolve().parents if (p / {train_path!r}).is_file()), Path.cwd())
    with threadpool_limits(limits=1):
'''
    if protocol:
        test += f"""        train = load_split(root / {train_path!r}, {header!r})
        test = load_split(root / {test_path!r}, {header!r})
        values, measurements = predict_folds(build, train, test, {header[-1]!r}, {method!r}, {protocol!r})
    print(values.to_frame().to_csv(lineterminator="\\n"), end="")
"""
    else:
        test += f'''        model = build()
        fit(model, load_split(root / {train_path!r}, {header!r}), {header[-1]!r})
        test = load_split(root / {test_path!r}, {header[:-1]!r})
        values, measurements = predict(model, test, "{method}", online={online!r})
    print(test.assign(prediction=values)[["prediction"]].to_csv(lineterminator="\\n"), end="")
'''
    for name, code in (("model", model), ("train", train), ("test", test)):
        with (dest / f"{name}.py").open("x", encoding="utf8", newline="\n") as stream:
            stream.write(code)


def combined_tables(output, tasks):
    """Combine the per-task tables without combining their test populations."""
    tables, estimates = [], []
    for task in tasks:
        tables.append(pd.read_csv(output / task / "metrics.csv", float_precision="round_trip"))
        frame = pd.read_csv(output / task / "predictions.csv", dtype=str, keep_default_na=False)
        if "row_id" not in frame:
            frame.insert(1, "row_id", frame.pop("DateSerial") + ":" + frame.pop("Stage"))
        estimates.append(frame)
    return pd.concat(tables, ignore_index=True), pd.concat(estimates, ignore_index=True)


def run(root=CODE, output=None, task=None):
    folder = root / "task/task_description"
    files = sorted(folder.glob("task[0-9]*.json"), key=lambda p: int(p.stem[4:]))
    if task is not None:
        files = [folder / f"task{int(task[4:])}.json"]
    if not files:
        raise ValueError("No active task descriptions")
    if output is None:
        output = root / "result_baseline"
        if len(files) == 1:
            output = output / files[0].stem
    if any((output / f).exists() for f in ("metrics.csv", "predictions.csv")):
        raise FileExistsError("Choose an empty result directory to preserve existing baselines.")
    if len(files) > 1:
        for path in files:
            run(root, output / path.stem, path.stem)
        metrics, estimates = combined_tables(output, [p.stem for p in files])
        metrics.to_csv(output / "metrics.csv", index=False, mode="x", lineterminator="\n")
        estimates.to_csv(output / "predictions.csv", index=False, mode="x", lineterminator="\n")
        return output
    task = files[0].stem
    split = load_task(task, root)["dataset"]
    header = reference_columns(task, root)
    info = task_evidence(task, root)
    protocol = info.get("protocol")
    online = task in ("task10", "task30")
    stratum = "core" if info["scope"] == "plant" else "unit"
    original = import_module(f"ori_models.{task}").build
    train_path = dataset_path(split["nontest"], root)
    test_path = dataset_path(split["test"], root)
    rows = []
    with threadpool_limits(limits=1):
        train = load_split(train_path, header)
        test_header = header if protocol else header[:-1]
        test = load_split(test_path, test_header)
        if len(train) != split["nontest"]["sample_count"] or len(test) != split["test"]["sample_count"]:
            raise ValueError(f"{task} sample counts differ from the task definition")
        if (list(train) != header[1:] or list(test) != test_header[1:]
                or any(not frame.index.is_unique or frame.index.to_frame(index=False).isna().any().any()
                       for frame in (train, test))
                or not train.index.intersection(test.index).empty):
            raise ValueError(f"{task} invalid columns or row identifiers")
        if isinstance(train.index, pd.MultiIndex) and train.DateSerial.max() >= test.DateSerial.min():
            raise ValueError(f"{task} test dates must follow all training dates")
        keys = list(test.index.names)
        index = test.index
        if protocol:
            indices = [x.index for _, x in partitions(train, test, header[-1], protocol)]
            index = indices[0].append(indices[1:])
        pred = index.to_frame(index=False)
        pred.insert(0, "task", task)
        measurements = {}
        for method, factory in (("ori", original), ("lin", linear), ("dnn", neural)):
            dest = output / method
            dest.mkdir(parents=True, exist_ok=True)
            snapshot(dest, method, factory, train_path.relative_to(root).as_posix(),
                     test_path.relative_to(root).as_posix(), header, protocol, online)
            if protocol:
                values, measurements[method] = predict_folds(factory, train, test, header[-1], method, protocol)
                if not index.equals(values.index):
                    raise ValueError(f"{task} inconsistent fold order")
                pred[method] = values.to_numpy()
                continue
            model = factory()
            columns = fit(model, train, header[-1])
            pred[method], costs = predict(model, test, method, online)
            measurements[method] = {**costs, **columns}

        # Independently align targets to the complete out-of-sample sequence.
        labels = test_labels(task, root)
        if list(labels) != list(index):
            raise ValueError(f"{task} target alignment error")
        pred.insert(1 + len(keys), "y_true", list(labels.values()))
        for method in pred.columns[2 + len(keys):]:
            record = dict(task=task, stratum=stratum, method=method)
            dest = output / method
            run_info = measurements[method]
            result = score(pred.y_true, pred[method], run_info, train_header=header)
            for filename, fields, name in (("predictions", [*keys, method], "prediction"),
                                            ("result", [*keys, "y_true", method], "y_pred")):
                pred[fields].rename(columns={method: name}).to_csv(
                    dest / f"{filename}.csv", index=False, mode="x", lineterminator="\n")
            dump(dest / "measurements.json", run_info)
            pd.DataFrame([result["raw"]]).to_csv(
                dest / "raw_metrics.csv", index=False, mode="x", lineterminator="\n")
            dump(dest / "scores.json", result)
            normalized = {f"normalized_{k}": v for k, v in result["normalized"].items()}
            rows.append(dict(**record, status=result["status"], n_test=result["n_test"],
                             n_nonzero=result["n_nonzero"], **result["raw"], **normalized,
                             testing=result["testing"], predictive=result["predictive"]))
    pred.to_csv(output / "predictions.csv", index=False, mode="x", lineterminator="\n")
    summary = pd.DataFrame(rows).astype({"n_test": "Int64", "n_nonzero": "Int64", "MPC": "Int64"})
    summary.to_csv(output / "metrics.csv", index=False, mode="x", lineterminator="\n")
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New result directory for an independent run")
    parser.add_argument("--task", help="Run one active task, e.g. task1")
    args = parser.parse_args()
    print(run(output=args.output, task=args.task))
