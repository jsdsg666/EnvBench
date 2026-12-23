"""Prepare, validate and schedule the three autonomous rounds."""
import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from generate_prompt import CODE, generate_prompt
from isolated import _runtime
from scoring import dataset_path
from models import KIMI_MODELS, MODELS, NATIVE_MODELS, REPLICATES, trial_dir
from sdk_metrics import AUTONOMOUS
from sdk_session import kimi_key


SEED = 42
TASKS = tuple(f"task{i}" for i in range(1, 37))


def schedule():
    pairs = []
    rng = random.Random(SEED)
    for i in (1, 2, 3):
        wave = [(task, run) for task in TASKS for run in MODELS
                if REPLICATES[run] == i and MODELS[run] not in NATIVE_MODELS]
        rng.shuffle(wave)
        pairs.extend(wave)
    pairs.extend((t, m) for m, model in MODELS.items() if model in NATIVE_MODELS for t in TASKS)
    return pairs


def freeze(root, pairs, create):
    """Pin task texts, data and evaluation code before the first real trial."""
    folder = root / "batch"
    if create:
        (folder / "prompts").mkdir(parents=True, exist_ok=True)

    def check(path, data):
        if create and not path.exists():
            with path.open("xb") as f:
                f.write(data)
        elif path.read_bytes() != data:
            raise ValueError(f"Changed batch input: {path}")

    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    writer.writerow(["order", "round", "task", "method", "model", "prompt_sha256"])
    digests = {}
    files = []
    for task in dict.fromkeys(t for t, _ in pairs):
        prompt = generate_prompt(task).encode("utf8")
        check(folder / "prompts" / f"{task}.md", prompt)
        digests[task] = sha256(prompt).hexdigest()
        spec = CODE / "task/task_description" / f"{task}.json"
        files.append(spec)
        dataset = json.loads(spec.read_bytes())["dataset"]
        files.extend(dataset_path(dataset[k]) for k in ("nontest", "test"))
    for n, (task, run) in enumerate(pairs, 1):
        writer.writerow([n, REPLICATES[run], task, run, MODELS[run], digests[task]])
    check(folder / "schedule.csv", rows.getvalue().encode())
    scripts = Path(__file__).resolve().parent
    files.extend(sorted(scripts.glob("*.py")))
    files.extend(CODE / "evaluate_baseline/evaluation_scripts" / name for name in ("evaluate.py", "scoring.py"))
    files.append(CODE / "evaluate_baseline/evaluation_protocol/task_evidence.json")
    manifest = dict(protocol=AUTONOMOUS, seed=SEED, files={
        f.relative_to(CODE).as_posix(): sha256(f.read_bytes()).hexdigest() for f in files})
    check(folder / "manifest.json", (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode())


def check_environment(python):
    for executable, requirements in (
            (sys.executable, CODE / "evaluate_llm/evaluation_protocol/requirements-sdk.txt"),
            (python, CODE / "evaluate_baseline/evaluation_protocol/requirements.txt")):
        check = """from importlib.metadata import version
import sys
from pathlib import Path
if sys.argv[1].endswith("requirements.txt") and sys.version_info[:2] != (3, 12):
    sys.exit("The model worker requires Python 3.12")
for line in Path(sys.argv[1]).read_text(encoding="utf-8-sig").splitlines():
    if not line or line.startswith("#") or (line.startswith("tomli==") and sys.version_info >= (3,11)):
        continue
    name, wanted = line.split(";")[0].split("==")
    if version(name) != wanted:
        sys.exit(f"Expected {name}=={wanted}, found {version(name)}")
"""
        subprocess.run([executable, "-B", "-X", "utf8", "-c", check, str(requirements)], check=True)


@contextmanager
def exclusive(root):
    import msvcrt
    with (root / "batch/runner.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Another runner is active in this directory")
        yield


def main(run_round, pending_trial):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-python", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--rounds", nargs="+", type=int, choices=(1, 2, 3))
    selection.add_argument("--models", nargs="+", choices=list(MODELS))
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="freeze inputs without SDK calls")
    mode.add_argument("--dry-run", action="store_true", help="check frozen inputs and report pending counts")
    args = parser.parse_args()
    if os.name != "nt" or args.jobs < 1 or not args.worker_python.is_file():
        parser.error("Expected Windows, a positive job count and an installed worker Python")
    if not (args.prepare or args.dry_run or args.rounds or args.models):
        parser.error("Select --rounds or --models to launch trials")
    root = CODE / "result_llm"
    pairs = schedule()
    python = str(args.worker_python.resolve())
    check_environment(python)
    freeze(root, pairs, args.prepare)
    selected = [(t, m) for t, m in pairs if (not args.tasks or t in args.tasks)
                and (m in args.models if args.models else MODELS[m] not in NATIVE_MODELS)
                and (not args.rounds or REPLICATES[m] in args.rounds)]
    if not selected:
        parser.error("No selected tasks")
    pending = [(t, m) for t, m in selected if pending_trial(trial_dir(root, t, m))]
    print(f"{root}: {len(selected)} selected, {len(pending)} pending, {len(selected)-len(pending)} terminal", flush=True)
    if args.prepare or args.dry_run:
        return
    if any(m in KIMI_MODELS for _, m in pending):
        kimi_key()
    with exclusive(root):
        if pending:
            _runtime(python)
        for i in (1, 2, 3):
            wave = [(t, m) for t, m in pending if REPLICATES[m] == i]
            if wave and not run_round(wave, python, root, args.jobs):
                sys.exit("Batch paused. Check the log and repeat the same command to resume.")
        from summarize_sdk import summarize
        summarize()
