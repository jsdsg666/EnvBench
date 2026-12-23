"""Execute the agent's own programs and reveal only pre-test feedback."""
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from agent_data import folds
from scoring import task_evidence
from evaluate import tabulate
from isolated import run_python


SCRIPTS = Path(__file__).resolve().parent
FILES = re.compile(r"#\s*(analysis\.py|training/train_0[1-5]\.py|testing/test_01\.py)\s*")


def submission(reply):
    blocks = re.findall(r"\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)\x60{3}", reply, re.S | re.I)
    if len(blocks) > 1:
        raise ValueError("Expected exactly one Python file")
    source = (blocks[0] if blocks else reply).strip() + "\n"
    match = FILES.fullmatch(source.splitlines()[0])
    if not match:
        raise ValueError("Missing or invalid # filename on the first line")
    return match[1], source


def write_file(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(source)


def run_file(python, source, table, record, deadline, *, model=None, hide=False, online=False):
    """Each invocation sees either training rows or test inputs, never the original project."""
    testing = source.name == "test_01.py"
    analysis = source.parent.name == "analysis"
    with TemporaryDirectory(prefix="wwtp_program_") as tmp:
        work = Path(tmp)
        data = work / "dataset"
        data.mkdir()
        if online:
            if not testing or not table.row_id.is_monotonic_increasing or not table.row_id.is_unique:
                raise ValueError("Expected strictly increasing test timestamps")
            values = []

            def exchange(send, receive):
                for row in table.itertuples(index=False, name=None):
                    packet = dict(zip(table.columns, row))
                    send.write(json.dumps(packet, allow_nan=False).encode() + b"\n")
                    line = receive.readline(256)
                    if not line.endswith(b"\n"):
                        raise ValueError("Missing or oversized online prediction")
                    value = json.loads(line)
                    if type(value) not in (int, float) or not math.isfinite(value):
                        raise ValueError("Invalid online prediction")
                    values.append(value)
        else:
            table.to_csv(data / ("test.csv" if testing else "nontest.csv"), index=False)
        entry = "analysis.py" if analysis else str(Path(source.parent.name) / source.name)
        write_file(work / entry, source.read_text(encoding="utf8"))
        if not analysis:
            for file in ("measure.py", "estimator.py"):
                shutil.copyfile(SCRIPTS / file, work / file)
            entry = "measure.py"
        if testing:
            shutil.copyfile(model, work / "model.bin")
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise TimeoutError("Task deadline reached")
        result = run_python(python, work, entry, min(600, remaining), exchange=exchange if online else None)
        if testing or not hide:
            record["exit_code"] = result.returncode
        if not hide:
            record["stdout"] = result.stdout.strip()[:12000]
            record["stderr"] = result.stderr.strip()[-4000:]
        if result.returncode:
            if testing:
                record["stderr"] = result.stderr.strip()[-4000:]
            raise ValueError("Python execution failed")
        if analysis:
            return
        report = work / "_report.json"
        if not report.is_file() or report.stat().st_size > 65536:
            raise ValueError("Missing or oversized measurement record")
        info = json.loads(report.read_bytes())
        if testing:
            elapsed = info["IT"]
            if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Invalid inference time")
            if online:
                if len(values) != len(table):
                    raise ValueError("Incomplete online predictions")
                return elapsed, values
            stages = "row_id" not in table
            keys = ["DateSerial", "Stage"] if stages else ["row_id"]
            pred = tabulate(work / "_predictions.csv", "prediction", columns=keys + ["prediction"], stage_key=stages)
            expected = list(map(tuple, table[keys].astype(str).values)) if stages else list(table.row_id)
            if list(pred) != expected:
                raise ValueError("Prediction identifiers or row order differ from the assigned test inputs")
            return elapsed, list(pred.values())
        artifact = work / "model.bin"
        if not artifact.is_file() or not artifact.stat().st_size:
            raise ValueError("Training did not save model.bin")
        inputs = info.get("input_columns")
        if (not isinstance(inputs, list) or not inputs or any(not isinstance(c, str) for c in inputs)
                or "row_id" in inputs or table.columns[-1] in inputs or info["target_column"] != table.columns[-1]):
            raise ValueError("Check input_columns and target_column")
        if type(info["MPC"]) is not int or info["MPC"] < 0 or info["mpc_source"] not in ("benchmark", "submission"):
            raise ValueError("Invalid parameter measurement")
        shutil.copyfile(artifact, model)
        return info


def official_test(task, dest, python, split, test, train_file, model, info, log, deadline):
    """Freeze both programs. No test output or later-fold feedback returns to the conversation."""
    evidence = log["test"] = dict(status="failure", folds=0, runs=[])
    predictions = []
    elapsed, peak = 0.0, 0
    columns = info["input_columns"]
    while True:
        run = {}
        evidence["runs"].append(run)
        run.update(MPC=info["MPC"], mpc_source=info["mpc_source"], input_columns=info["input_columns"])
        if info["input_columns"] != columns:
            raise ValueError("The source column declaration must be stable across folds")
        duration, values = run_file(python, dest / "testing/test_01.py", test, run, deadline,
                                    model=model, hide=True, online=task in ("task10", "task30"))
        run.update(IT=duration, rows=len(values))
        peak = max(peak, info["MPC"])
        elapsed += duration
        predictions.extend(values)
        evidence["folds"] += 1
        next_fold = next(split, None)
        if next_fold is None:
            break
        train, test = next_fold
        model.unlink()
        info = run_file(python, train_file, train, {}, deadline, model=model, hide=True)
    measures = dict(status="success", input_columns=columns, target_column=info["target_column"],
                    IT=elapsed, MPC=peak, mpc_source=sorted({r["mpc_source"] for r in evidence["runs"]}))
    evidence["status"] = "success"
    return predictions, measures


def submit(agent, task, dest, python, prompt, events, deadline):
    split = iter(folds(task))
    train, test = next(split)
    repeated = task_evidence(task).get("protocol") == "repeat_30"
    last = None
    message = prompt
    stages = events["stages"]
    actions = events["actions"] = []
    with TemporaryDirectory(prefix="wwtp_artifact_") as tmp:
        model = Path(tmp) / "model.bin"
        while True:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise TimeoutError("Task deadline reached")
            reply = agent.ask(message, min(240, remaining))
            action = dict(status="failure")
            actions.append(action)
            try:
                name, code = submission(reply)
            except ValueError as error:
                action.update(error=str(error))
                if len(stages) == 5:
                    raise ValueError("Only the final test may follow five training files") from error
                write_file(dest / "responses" / f"invalid_{len(actions):02d}.txt", reply)
                if sum("file" not in a for a in actions) >= 3:
                    raise
                message = json.dumps(action)
                continue
            action["file"] = name
            if name.startswith("testing/"):
                if not stages or stages[-1]["status"] != "success":
                    raise ValueError("A successful final training file is required before testing")
                write_file(dest / name, code)
                result = official_test(task, python, split, test, last, model, info, events, deadline)
                action["status"] = "success"
                return result
            analysis = name == "analysis.py"
            if len(stages) == 5:
                raise ValueError("Only one final test submission is allowed after five training files")
            if analysis:
                path = dest / "analysis" / f"analysis_{len(actions):02d}.py"
            else:
                n = len(stages) + 1
                if name != f"training/train_{n:02d}.py":
                    raise ValueError(f"Expected training/train_{n:02d}.py")
                path = dest / name
                stages.append(dict(attempt=n, status="failure"))
            write_file(path, code)
            try:
                if analysis:
                    run_file(python, path, train.head(0) if repeated else train, action, deadline)
                else:
                    info = run_file(python, path, train, action, deadline, model=model, hide=repeated)
                    last = path
                    stages[-1]["status"] = "success"
                action["status"] = "success"
            except (ValueError, KeyError, subprocess.TimeoutExpired) as error:
                action["error"] = "Training failed" if repeated else str(error)[:400]
                if not analysis and len(stages) == 5:
                    raise RuntimeError("Fifth training file failed") from error
            message = json.dumps(action, ensure_ascii=False)
