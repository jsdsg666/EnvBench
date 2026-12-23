"""Build the common English task prompt without showing test outcomes."""

import argparse
import csv
from pathlib import Path
import re
import sys

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "evaluate_baseline/evaluation_scripts"))
from scoring import dataset_path, load_task


PLANT_FIELDS = {
    "name": "Name", "location": "Location", "influent_source": "Influent source",
    "design_capacity": "Design capacity", "daily_flow": "Daily flow", "hrt": "Hydraulic retention time",
}


def generate_prompt(task_id: str) -> str:
    task_id = task_id.removesuffix(".json")
    if not re.fullmatch(r"task[1-9][0-9]*", task_id):
        raise ValueError("Use a task ID such as task1 or task1.json")
    online = task_id in ("task10", "task30")
    meta = load_task(task_id)
    plant, data = meta["plant_description"], meta["dataset"]
    features, label = meta["feature"], meta["label"]
    columns = [v["name"] for v in features] + [label["name"]]
    if len(set(columns)) != len(columns):
        raise ValueError(f"{task_id} has duplicate variable names")

    lines = [f"# {task_id} wastewater simulation", "", "## Objective", "", meta["task"],
             "", "## Plant or treatment unit", "", "| Property | Description |", "| --- | --- |"]
    for key, title in PLANT_FIELDS.items():
        lines.append(f"| {title} | {plant[key]} |")
    lines += ["", "### Process flow", ""]
    flow = plant["process_flow"]
    for key in sorted(flow, key=lambda k: int(k.removeprefix("flow"))):
        lines.append(f"- `{key}` {flow[key]}")

    lines += ["", "## Reference model", "",
              "You may use, adapt or replace the published model. Choose the architecture, "
              "hyperparameters and training strategy independently.", "", meta["paper_model"],
              "", "## Dataset", "",
              "The isolated workspace provides UTF-8 CSV files. Analysis and training have access "
              "only to the non-test data. Testing provides the predictors and your saved model.",
              "", "| Split | Path | Rows |", "| --- | --- | ---: |"]
    for key, title in (("nontest", "Non-test"), ("test", "Test")):
        spec = data[key]
        with dataset_path(spec).open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        missing = [name for name in columns if name not in header]
        if missing:
            raise ValueError(f"{task_id} {key} missing columns: {missing}")
        path = "Streamed one row at a time" if online and key == "test" else f"`dataset/{key}.csv`"
        lines.append(f"| {title} | {path} | {spec['sample_count']} |")
    lines += ["", "### Data notes", "", data["note"]]

    for title, variables in (("Predictors", features), ("Target", [label])):
        lines += ["", f"## {title}", "", "| Source column | Meaning | Unit |", "| --- | --- | --- |"]
        for var in variables:
            lines.append(f"| `{var['name']}` | {var['meaning']} | {var['unit']} |")

    lines += ["", "## Evaluation rules", ""]
    if task_id == "task1":
        lines.append("Use 2000–2005 for development. Each of the 2006, 2007 and 2008 test folds "
                     "refits on earlier years only. DateSerial and Stage are both predictors and "
                     "joint identifiers. Keep both columns. There is no row_id. Apply the specified log transform.")
    else:
        lines.append("Read row_id as a string and use it only for alignment.")
    if task_id == "task36":
        lines.append("Each independent fold has 72 training rows and 18 test rows. Exploration "
                     "shows only the header. Training feedback gives only the status. Preserve "
                     "the fold prefix in every test row_id.")
    if online:
        interface = ("At module scope load `model.bin` into `model`. There is no test file. "
                     "Define `predict(model, test_data)`. The evaluator calls it in chronological order "
                     "with a one-row pandas DataFrame including row_id. Return a length-one array "
                     "before the next row is released. You may keep past inputs in model state. ")
    else:
        interface = ("At module scope load `model.bin` into `model` and read `dataset/test.csv` into the pandas "
                     "DataFrame `test_data`, preserving all columns and row order. Define `predict(model, test_data)`. ")
    timing = "The evaluator times each call. " if online else "The evaluator calls and times it once per fold. "
    lines += [
        "", "Use Python to inspect the data, select features, preprocess, fit and test your model. "
        "Validation is optional. Fit all transformations on training data alone. Do not look up "
        "external answers or use test labels.",
        "", "## Python submissions", "",
        "Return exactly one complete Python code block per turn. Start with a comment giving the "
        "relative filename as shown below. Each submission runs in a fresh working directory. "
        "Only execution feedback is returned. Use Python 3.12 with NumPy, pandas, SciPy, "
        "scikit-learn, joblib, XGBoost and CatBoost. There is no network access.",
        "", "1. Optional exploration. Start with `# analysis.py`. Read `dataset/nontest.csv` and "
        "print data checks. Do not fit models or save training artifacts during exploration.",
        "", "2. Training. Start with `# training/train_01.py`. Submit up to five independent "
        "training files in sequence, ending at most with `# training/train_05.py`. Use "
        "`dataset/nontest.csv`. Leave the list of original predictor names used in `input_columns`, "
        "the target name in `target_column` and the fitted predictor in `model` as global variables. "
        "Save all state needed for prediction in one file named `model.bin` in the working directory. "
        "If the evaluator cannot count your parameters, define `count_parameters(model)` to return the fitted count.",
        "", "3. Testing. After successful training, submit one file starting with `# testing/test_01.py`. "
        + interface +
        "Perform all transformations and inference inside this function using only its arguments. "
        "Return a finite one-dimensional numeric array in original units with one prediction per input row. "
        "Do not call predict or save results yourself. " + timing +
        "Total task time includes every stage. The submitted files are frozen and reused across folds. "
        "No retraining within the test script, revisions or retries are allowed.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Task ID, e.g. task1")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(generate_prompt(args.task), end="")
