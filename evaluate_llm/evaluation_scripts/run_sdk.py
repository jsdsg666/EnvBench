"""Run autonomous simulations in independent SDK threads with end-to-end wall time."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

from agent_data import save_result
from agent_runner import submit
from generate_prompt import CODE, generate_prompt
from models import KIMI_MODELS, MODELS, NATIVE_MODELS, REPLICATES, interrupted_dir, trial_dir
from native_sdk import native_session
from sdk_session import Session, safe_error, session
from sdk_metrics import AUTONOMOUS, score_process
from evaluate import dump
from scoring import score


RESULTS = CODE / "result_llm"


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                   encoding="utf8", newline="\n")
    tmp.replace(path)


def pending_trial(folder):
    path = folder / "usage.json"
    if not path.exists():
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"Unrecognized trial directory: {folder}")
        return True
    status = json.loads(path.read_bytes())["status"]
    if status not in {"success", "failed", "running", "quota_wait", "interrupted"}:
        raise ValueError(f"Unrecognized trial status in {path}")
    return status not in {"success", "failed"}


def resume(dest, usage):
    """Preserve evidence of an interrupted pre-test attempt and the original clock."""
    previous = json.loads((dest / "usage.json").read_bytes())
    for key in ("protocol", "model", "replicate", "task", "prompt_sha256"):
        if previous[key] != usage[key]:
            raise ValueError(f"Cannot resume {dest}: changed {key}")
    if (dest / "testing/test_01.py").exists():
        raise RuntimeError(f"Interrupted after test submission. Refusing to repeat the test: {dest}")
    usage["started_utc"] = previous["started_utc"]
    usage["attempt"] = previous["attempt"] + 1
    costs = dest / "llm_scores.json"
    if costs.exists():
        raw = json.loads(costs.read_bytes())["raw"]
        # A provider rejection before a model response consumed no model tokens.
        unanswered = not any(t.get("total") for t in previous["threads"].values())
        usage["prior_costs"] = {k: (previous.get("prior_costs", {}).get(k, 0)
                                    if unanswered and k != "MRC" else raw[k]) for k in ("MRC", "IT", "OT")}
    else:
        usage["prior_costs"] = dict.fromkeys(("MRC", "IT", "OT"))
    root = dest.parents[2].resolve()
    target = interrupted_dir(dest, previous["attempt"])
    if dest.resolve().parents[2] != root or not target.resolve().is_relative_to(root):
        raise ValueError("Invalid trial path")
    target.parent.mkdir(parents=True, exist_ok=True)
    dest.rename(target)


def check_requests(usage, log):
    thread = usage["threads"]["agent"]["id"]
    if any(r["model"] != usage["model"] or r["conversation.id"] != thread for r in log["requests"]):
        raise RuntimeError("Unexpected SDK model or conversation")
    observed = {(r["timestamp_ns"], r["attempt"]) for r in log["requests"]}
    if len(observed) < sum(t["usage_updates"] for t in log["turns"]):
        log["telemetry_complete"] = False
    if not any(str(r["http.response.status_code"]) == "200" for r in log["requests"]):
        raise RuntimeError("Missing successful SDK request evidence")


def failure_status(error, log):
    if log.get("test"):
        return "failed"
    codes = [str(r["http.response.status_code"]) for r in log["requests"]]
    turn = log["turns"][-1] if log["turns"] else {}
    if (codes and codes[-1] == "429") or "429" in turn.get("error", ""):
        return "quota_wait"
    if isinstance(error, TimeoutError):
        return "failed"
    if isinstance(error, OSError) or turn.get("status") != "completed":
        return "interrupted"
    return "failed"


def run_task(task, method, python, root=RESULTS):
    dest = trial_dir(root, task, method)
    if not pending_trial(dest):
        return "skipped"
    start = perf_counter()
    now = datetime.now(timezone.utc)
    model = MODELS[method]
    print(method, task, "started", flush=True)
    prompt = generate_prompt(task)
    encoded = prompt.encode("utf8")
    if encoded != (root / "batch/prompts" / f"{task}.md").read_bytes():
        raise ValueError(f"{task} changed since batch preparation")
    provider = NATIVE_MODELS.get(model)
    package = {"claude": "anthropic", "gemini": "google-genai"}.get(provider, "openai-codex")
    usage = dict(protocol=AUTONOMOUS, prompt_sha256=sha256(encoded).hexdigest(),
                 task=task, model=model, replicate=REPLICATES[method], status="running", threads={},
                 sdk=version(package), sdk_package=package, started_utc=now.isoformat(), attempt=1)
    log = dict(requests=[], items=[], turns=[], stages=[], telemetry_complete=True, stream_complete=True)
    if (dest / "usage.json").exists():
        resume(dest, usage)
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "usage.json", usage)
    (dest / "prompt.md").write_bytes(encoded)
    try:
        with TemporaryDirectory(prefix="wwtp_sdk_") as tmp:
            folder = Path(tmp)
            context = native_session(provider, usage, log) if provider else session(folder, log, model)
            with context as client:
                agent = client if provider else Session(client, folder, usage, log)
                values, measurements = submit(agent, task, dest, python, prompt, log, start + 3600)
        check_requests(usage, log)
        save_result(task, dest, values, measurements)
        usage["status"] = "success"
    except Exception as exc:
        usage["error"] = f"{type(exc).__name__}: {safe_error(exc)[:350]}"
        log["stream_complete"] = False
        usage["status"] = failure_status(exc, log)
        if usage["status"] == "failed" and not (dest / "scores.json").exists():
            dump(dest / "scores.json", score(None, None, {"status": "testing_failed"}))

    # Include grading, SDK shutdown, result serialization and evidence writes. Only
    # the final commit of the clock and its dependent score follows the end stamp.
    write_json(dest / "events.json", log)
    write_json(dest / "usage.json", {**usage, "status": "running"})
    write_json(dest / "llm_scores.json", score_process(usage, log))
    end = datetime.now(timezone.utc)
    usage["completed_utc"] = end.isoformat()
    usage["elapsed_seconds"] = (end - datetime.fromisoformat(usage["started_utc"])).total_seconds()
    result = score_process(usage, log)
    write_json(dest / "llm_scores.json", result)
    write_json(dest / "usage.json", usage)
    print(method, task, usage["status"], usage.get("error", ""), result["raw"], flush=True)
    return usage["status"]


def run_round(pairs, python, root, jobs):
    paused = {name: Event() for name in ("kimi", "codex", *NATIVE_MODELS.values())}

    def stop(signum, frame):
        for flag in paused.values():
            flag.set()
        print("Stopping after active trials finish. No more trials will start.", flush=True)

    def dispatch(pair):
        method = pair[1]
        flag = paused["kimi" if method in KIMI_MODELS else NATIVE_MODELS.get(MODELS[method], "codex")]
        if not flag.is_set():
            try:
                status = run_task(*pair, python, root)
            except Exception:
                for other in paused.values():
                    other.set()
                raise
            if status in ("interrupted", "quota_wait"):
                flag.set()

    previous = signal.signal(signal.SIGINT, stop)
    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(dispatch, pairs))
    finally:
        signal.signal(signal.SIGINT, previous)
    return not any(flag.is_set() for flag in paused.values())


if __name__ == "__main__":
    from batch import main
    main(run_round, pending_trial)
