"""Unique SDK model IDs and three separately tracked runs per model."""

BASE_MODELS = {
    "6.3astra": "gpt-6.3-astra",
    "6.2astra": "gpt-6.2-astra",
    "6.2sol": "gpt-6.2-sol",
    "6.1terra": "gpt-6.1-terra",
    "6.1sol": "gpt-6.1-sol",
    "6astra": "gpt-6-astra",
    "6sol": "gpt-6-sol",
    "6luna": "gpt-6-luna",
    "5.6luna": "gpt-5.6-luna",
    "kimi-for-coding": "kimi-for-coding",
    "kimi-k3.1-pro": "k3.1-pro",
}

NATIVE_MODELS = {"claude-haiku-5-5": "claude", "gemini-4-hydrogen": "gemini"}
ALL_MODELS = {**BASE_MODELS, **{model: model for model in NATIVE_MODELS}}
MODELS = {f"{name}_{i}": model for i in (1, 2, 3) for name, model in ALL_MODELS.items()}
REPLICATES = {run: int(run.rsplit("_", 1)[1]) for run in MODELS}
KIMI_MODELS = {run: model for run, model in MODELS.items() if run.startswith("kimi-")}


def trial_dir(root, task, method):
    return root / MODELS[method] / task / f"run_{REPLICATES[method]}"


def interrupted_dir(trial, attempt):
    root = trial.parents[2]
    return root / "batch/interrupted" / trial.relative_to(root) / str(attempt)
