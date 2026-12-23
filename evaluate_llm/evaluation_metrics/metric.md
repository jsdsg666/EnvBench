# LLM process metrics

The [autonomous protocol](../evaluation_protocol/protocol.md) records four costs for each task and model. The [offline scorer](../evaluation_scripts/sdk_metrics.py) stores each cost and its normalized score in `llm_scores.json`. These costs are separate from the [shared simulation scores](../../evaluate_baseline/evaluation_metrics/metric.md). The `predictive` score averages normalized R², PHR and WAPE. The `testing` score averages all eight normalized metrics. Both means include only applicable scores with equal weights.

| Key | Measure | Raw value | Reference U |
| --- | --- | --- | ---: |
| TTT | Total task time | Wall-clock seconds from the start of one task evaluation through scoring and result persistence | 960 s |
| MRC | Model request count | Distinct SDK requests to `/responses`, `/v1/messages` or `generateContent`, including failed attempts | 32 requests |
| IT | Input tokens | Cumulative input tokens reported for the agent thread, including cached input | 475,000 tokens |
| OT | Output tokens | Cumulative output tokens reported for the agent thread | 16,384 tokens |

For a successful trial with raw cost $x$, the score is $\max(0, 1-x/U)$. Lower costs earn higher scores. The reference sets the zero point of the scoring scale. For instance, TTT above 960 seconds scores zero even if the trial completes within its one-hour limit. The raw cost remains available.

`TTT = completed_utc − started_utc` for each task and run. Start before prompt preparation. Include session setup, data handling, model calls, waits, retries, program execution, training, validation, model loading, every test fold, shutdown, scoring and writing the results. The final timestamp and its dependent scores are committed immediately after the clock stops. A resumed evaluation keeps the original start time, including time between launches. Waiting in the batch queue before the trial starts and cross-task reporting after it ends are outside the trial.

The separate inference timer runs inside this interval. `measurements.json` stores total inference seconds in `IT`. Compute ITPS as 1,000 times those seconds divided by the number of held-out predictions. Inference is already included once in TTT. Keep ITPS in milliseconds per sample. The process field `IT` in `llm_scores.json` and `metrics.csv` counts input tokens.

Count each request once by conversation ID, nanosecond timestamp and attempt, including saved rate-limited attempts. An incomplete request log, missing identifiers or no matching requests gives a missing MRC. Read the latest cumulative token totals once per thread. Summing successive updates would double count earlier turns. Include known request and token costs from earlier interrupted attempts.

Failed trials keep observed costs and have `null` normalized costs. The eight simulation scores, `predictive` and `testing` are zero. In the autonomous model summary, average each cost over successful tasks with a measurement. Columns `n_TTT`, `n_MRC`, `n_IT` and `n_OT` give those counts. The task, completion and failure counts cover all recorded terminal trials. For comparisons, use the same task set and report missing measurements.

The native clients disable automatic retries. Claude input totals include cache reads and writes. Gemini uses the prompt token count and adds any reported thought tokens to the candidate token count for output. Native token counts accumulate across turns. Provider tokenization and accounting can differ.
