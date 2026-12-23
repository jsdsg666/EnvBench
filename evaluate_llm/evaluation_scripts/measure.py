"""Runs inside the disposable sandbox. Only the submission reads data or fits a model."""
import json
from pathlib import Path
import runpy
import sys
from time import perf_counter

from estimator import parameter_count


def train(path):
    variables = runpy.run_path(str(path), run_name="__main__")
    model = variables["model"]
    try:
        count = parameter_count(model)
        source = "benchmark"
    except (ValueError, AttributeError, TypeError):
        if not callable(variables.get("count_parameters")):
            raise ValueError("Provide count_parameters(model) for this estimator")
        count = variables["count_parameters"](model)
        source = "submission"
    if int(count) != count or count < 0:
        raise ValueError("Parameter count must be a nonnegative integer")
    return dict(input_columns=list(variables["input_columns"]), target_column=variables["target_column"],
                MPC=int(count), mpc_source=source)


def online_test():
    import numpy as np
    import pandas as pd

    # Reserve stdout for a single committed prediction per input.
    output, sys.stdout = sys.stdout, sys.stderr
    variables = runpy.run_path("testing/test_01.py", run_name="__main__")
    model, predict = variables["model"], variables["predict"]
    Path("model.bin").unlink()
    elapsed = 0.0
    for line in sys.stdin:
        data = pd.DataFrame([json.loads(line)])
        start = perf_counter()
        values = np.asarray(predict(model, data))
        elapsed += perf_counter() - start
        if values.shape != (1,) or not np.isfinite(values).all():
            raise ValueError("Expected one finite prediction for the current row")
        print(float(values[0]), file=output, flush=True)
    return dict(IT=elapsed)


def test():
    import numpy as np
    import pandas as pd

    variables = runpy.run_path("testing/test_01.py", run_name="__main__")
    model, data, predict = variables["model"], variables["test_data"], variables["predict"]
    if not isinstance(data, pd.DataFrame) or model is None:
        raise ValueError("Expected an in-memory model and a raw test_data DataFrame")
    keys = ["row_id"] if "row_id" in data else ["DateSerial", "Stage"]
    result = data[keys].copy()
    # These are disposable copies inside the test sandbox. Load both before inference.
    Path("model.bin").unlink()
    Path("dataset/test.csv").unlink()
    start = perf_counter()
    values = np.asarray(predict(model, data))
    elapsed = perf_counter() - start
    if values.shape != (len(result),):
        raise ValueError("Expected one prediction per input row in a one-dimensional array")
    result["prediction"] = values.astype(float)
    result.to_csv("_predictions.csv", index=False)
    return dict(IT=elapsed)


if __name__ == "__main__":
    entry = next(Path("training").glob("train_*.py"), None)
    if entry:
        info = train(entry)
    elif Path("dataset/test.csv").exists():
        info = test()
    else:
        info = online_test()
    Path("_report.json").write_text(json.dumps(info, ensure_ascii=False, allow_nan=False), encoding="utf8")
