"""One Codex SDK process with an ephemeral agent thread and a local OTLP sink."""

from contextlib import contextmanager
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import re
from pathlib import Path
import threading
from time import perf_counter, sleep

try:
    import tomllib
except ImportError:
    import tomli as tomllib

from openai_codex import ApprovalMode, Codex, CodexConfig, Sandbox

from models import KIMI_MODELS


def safe_error(error):
    return re.sub(r"sk-[A-Za-z0-9_-]+", "[redacted]", str(error))


def kimi_key():
    key = os.environ.get("KIMI_API_KEY")
    if key:
        return key
    raise RuntimeError("Supply KIMI_API_KEY for Kimi trials")


TOKEN_KEYS = ("input_tokens", "output_tokens", "total_tokens", "cached_input_tokens",
              "cache_write_input_tokens", "reasoning_output_tokens")


def collect_requests(payload, requests):
    for resource in payload["resourceLogs"]:
        for scope in resource["scopeLogs"]:
            for record in scope["logRecords"]:
                attrs = {e["key"]: next(iter(e["value"].values())) for e in record["attributes"]}
                if attrs.get("event.name") != "codex.api_request" or attrs.get("endpoint") != "/responses":
                    continue
                row = {key: attrs.get(key) for key in ("conversation.id", "endpoint", "model", "attempt",
                                                       "http.response.status_code", "duration_ms")}
                timestamp = int(record.get("timeUnixNano") or 0)
                if not timestamp and attrs.get("event.timestamp"):
                    stamp = datetime.fromisoformat(attrs["event.timestamp"].replace("Z", "+00:00"))
                    timestamp = int(stamp.timestamp()) * 10**9 + stamp.microsecond * 1000
                row["timestamp_ns"] = str(timestamp) if timestamp else None
                requests.append(row)


def isolation_options():
    # Keep the host's provider settings, without loading unrelated tools or project instructions.
    yield "project_doc_max_bytes=0"
    yield "features.memories=false"
    yield "features.chronicle=false"
    yield "features.apps=false"
    config = Path(os.getenv("CODEX_HOME") or Path.home() / ".codex") / "config.toml"
    if config.is_file():
        settings = tomllib.loads(config.read_text(encoding="utf-8-sig"))
        for group in ("plugins", "mcp_servers"):
            for name in settings.get(group, {}):
                yield f"{group}.{name}.enabled=false"


@contextmanager
def session(folder, events, model):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                data = self.rfile.read(int(self.headers["Content-Length"]))
                collect_requests(json.loads(data), events["requests"])
            except (KeyError, TypeError, ValueError, StopIteration):
                events["telemetry_complete"] = False
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        listener = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        listener.start()
        exporter = 'otel.exporter={otlp-http={endpoint="http://127.0.0.1:%d/v1/logs",protocol="json"}}' % server.server_port
        overrides = (exporter, "otel.log_user_prompt=false", "features.shell_tool=false", "features.multi_agent=false",
                     'model_reasoning_effort="low"', 'web_search="disabled"', *isolation_options())
        env = {"KIMI_API_KEY": ""}
        if model in KIMI_MODELS.values():
            env = {"KIMI_API_KEY": kimi_key()}
            overrides += ('model_provider="kimi"', f'model="{model}"',
                          'model_providers.kimi.name="Kimi Code"',
                          'model_providers.kimi.base_url="https://api.kimi.com/coding/v1"',
                          'model_providers.kimi.env_key="KIMI_API_KEY"',
                          'model_providers.kimi.wire_api="responses"')
        try:
            with Codex(CodexConfig(cwd=str(folder), config_overrides=overrides, env=env)) as client:
                try:
                    yield client
                finally:
                    expected = sum(t["usage_updates"] for t in events["turns"])
                    deadline = perf_counter() + 6
                    while len(events["requests"]) < expected and perf_counter() < deadline:
                        sleep(.1)
        finally:
            server.shutdown()
            listener.join()


class Session:
    def __init__(self, client, folder, usage, events):
        self.model = usage["model"]
        self.client, self.folder = client, folder
        self.usage, self.events = usage, events
        self.thread = None

    def ask(self, prompt, seconds):
        start = perf_counter()
        first = self.thread is None
        if first:
            self.thread = self.client.thread_start(
                model=self.model, cwd=str(self.folder), sandbox=Sandbox.read_only, ephemeral=True,
                approval_mode=ApprovalMode.deny_all)
            self.usage["threads"]["agent"] = dict(id=self.thread.id, total=None)
        thread = self.thread
        details = self.usage["threads"]["agent"]
        turn = thread.turn(prompt, model=self.model)
        record = dict(stage="task" if first else "execution_result", role="agent",
                      thread_id=thread.id, turn_id=turn.id,
                      status="incomplete", usage_updates=0)
        self.events["turns"].append(record)
        reply = ""
        timer = threading.Timer(max(.01, seconds - (perf_counter() - start)), turn.interrupt)
        timer.daemon = True
        timer.start()
        try:
            for event in turn.stream():
                obj = event.payload
                kind = type(obj).__name__
                if kind == "ThreadTokenUsageUpdatedNotification":
                    record["usage_updates"] += 1
                    total = obj.token_usage.total
                    details["total"] = {k: getattr(total, k, None) for k in TOKEN_KEYS}
                    details["model_context_window"] = obj.token_usage.model_context_window
                elif kind == "ItemCompletedNotification":
                    item = obj.item.root
                    status = getattr(item, "status", None)
                    row = dict(thread_id=obj.thread_id, turn_id=obj.turn_id, id=item.id,
                               type=item.type, status=getattr(status, "value", status))
                    if item.type == "mcpToolCall":
                        row.update(server=item.server, tool=item.tool)
                    self.events["items"].append(row)
                    if item.type == "agentMessage":
                        reply = item.text
                elif kind == "ErrorNotification":
                    error = obj.error
                    record["error"] = safe_error(getattr(error, "message", "model error"))[:300]
                elif kind == "ModelReroutedNotification":
                    raise RuntimeError("Model rerouting is not permitted")
                elif kind == "TurnCompletedNotification":
                    record["status"] = obj.turn.status.value
                    record["duration_ms"] = obj.turn.duration_ms
        finally:
            timer.cancel()
            record["seconds"] = perf_counter() - start
            if record["status"] != "completed":
                self.events["stream_complete"] = False
        if record["seconds"] > seconds:
            raise TimeoutError("SDK turn timed out")
        if record["status"] != "completed":
            raise RuntimeError(f"Agent SDK turn {record['status']}")
        return reply
