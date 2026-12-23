# LLM evaluation protocol

## Providers

Use the [model registry](../evaluation_scripts/models.py) to select a run. The suffix `_1`, `_2` or `_3` identifies an independent repeat. Availability depends on the configured account and endpoint.

- GPT uses the local authenticated Codex SDK configuration. Kimi uses the Codex SDK with `KIMI_API_KEY` in the environment.
- Claude and Gemini use their [native SDKs](../evaluation_scripts/native_sdk.py). Set `CLAUDE_API_KEY` and `GEMINI_API_KEY` in the process or Windows user environment for the corresponding providers. Set the API roots through `CLAUDE_BASE_URL` and `GEMINI_BASE_URL` or copy [the example](../../.env.example) to `../.env` one level above the repository. A configured model ID must match the requested run. Requests send the prompt and execution feedback, which may contain training data, to the configured endpoint.

Use [the launch commands](../../README.md) from the repository root. Select specific runs with `--models`. Alternatively, `--rounds 1` selects the first repeat for all registered Codex providers, including Kimi. Select native models explicitly. Omitting `--tasks` selects all 36 tasks. The optional `--jobs` defaults to one.

## Execution

Preparation freezes [English prompts](../evaluation_scripts/generate_prompt.py), the schedule and input hashes under `result_llm/batch/`. Use a fresh result directory when inputs or code change. Each trial starts a new session. Only the task prompt and permitted feedback enter the conversation. The prompt omits the top-level paper score and source fields.

The [runner](../evaluation_scripts/agent_runner.py) executes each submission in an isolated Windows process without network access. Each turn allows 240 seconds, each program 600 seconds and each trial one hour. The model can inspect non-test data, submit up to five independent training programs, then submit one test program. Training saves a single `model.bin`. The evaluator withholds test labels and never returns test feedback to the model.

The [fold rules](../../evaluate_baseline/evaluation_protocol/protocol.md#paper-splits-and-statistics) also apply here. Task 36 exposes only headers during exploration and status during training. The same frozen programs run on each independent fold. Tests receive a whole fold of inputs except for tasks 10 and 30. For these two tasks the host keeps the test file outside the sandbox and sends one row at a time in chronological order. The same process calls `predict(model, test_data)` on each one-row DataFrame. The host records one finite prediction before releasing the next row. Inference time sums the calls and array conversions, excluding data transfer. Use a fresh run for this protocol. Earlier batch submissions that read a test file are incompatible.

The evaluator times the call to `predict` and conversion of its output to an array. Column declarations come from submitted training code. When the evaluator cannot count fitted parameters, the submission can supply a counting function. The measurement records identify the source. Native sessions use local conversation IDs and record provider response IDs and model names when available.

## Reports

A success or a failed submission is terminal. An interruption before test submission can be resumed by repeating the same command. Prior attempts remain under `batch/interrupted/`, and elapsed time starts at the first attempt. A test already submitted cannot be repeated on resume.

The [offline report](../evaluation_scripts/summarize_sdk.py) includes all registered models with terminal trials by default. A failed trial contributes zero to both simulation scores. Pending trials have no final score. Compare coverage using the completed and failed counts. Each model mean first averages repeats within each task, then averages tasks with equal weight. Process costs are averaged over successful trials with measurements. Explicit report filters write to `result_llm/selection/`.
