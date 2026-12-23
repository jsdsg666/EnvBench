"""Native multi-turn sessions for the Claude Messages and Gemini generateContent APIs."""
from contextlib import contextmanager
import os
from pathlib import Path
from time import perf_counter, time_ns

from dotenv import dotenv_values


def credentials(provider, model):
    config = dotenv_values(Path(__file__).resolve().parents[3] / ".env", interpolate=False)
    prefix = provider.upper()
    name = prefix + "_API_KEY"
    key = os.getenv(name)
    if not key and os.name == "nt":
        # A running Windows application may predate the user's environment changes.
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as env:
                key = winreg.QueryValueEx(env, name)[0]
        except FileNotFoundError:
            pass
    if not key or not key.strip():
        raise RuntimeError(f"Set {name} in the environment")
    url = os.getenv(prefix + "_BASE_URL") or config.get(prefix + "_BASE_URL")
    if not url:
        raise RuntimeError(f"Set {prefix}_BASE_URL")
    configured = os.getenv(prefix + "_MODEL") or config.get(prefix + "_MODEL")
    if configured and configured != model:
        raise ValueError(f"{prefix}_MODEL does not match the selected model")
    return key, url.rstrip("/")


@contextmanager
def native_session(provider, usage, events):
    model = usage["model"]
    key, url = credentials(provider, model)
    if provider == "claude":
        from anthropic import Anthropic
        with Anthropic(api_key=key, base_url=url, max_retries=0) as client:
            messages = []

            def send(prompt, seconds, request):
                messages.append({"role": "user", "content": prompt})
                response = client.messages.create(model=model, messages=messages, max_tokens=8192, timeout=seconds)
                request.update(response_id=response.id, response_model=response.model,
                               request_id=getattr(response, "_request_id", None))
                messages.append({"role": "assistant", "content": response.content})
                text = "".join(block.text for block in response.content if block.type == "text")
                counts = response.usage
                inputs = counts.input_tokens + (counts.cache_read_input_tokens or 0) + (counts.cache_creation_input_tokens or 0)
                return text, inputs, counts.output_tokens

            yield NativeSession(send, "/v1/messages", usage, events)
    else:
        from google import genai
        options = dict(base_url=url, retry_options={"attempts": 1})
        with genai.Client(api_key=key, vertexai=False, http_options=options) as client:
            chat = client.chats.create(model=model)

            def send(prompt, seconds, request):
                response = chat.send_message(prompt, config={"http_options": {"timeout": max(1, int(seconds * 1000))}})
                request.update(response_id=response.response_id, response_model=response.model_version)
                counts = response.usage_metadata
                if not counts:
                    return response.text, None, None
                output = counts.candidates_token_count
                if output is not None:
                    output += counts.thoughts_token_count or 0
                return response.text, counts.prompt_token_count, output

            yield NativeSession(send, "generateContent", usage, events)


class NativeSession:
    def __init__(self, send, endpoint, usage, events):
        self.send, self.endpoint, self.events = send, endpoint, events
        self.model = usage["model"]
        self.thread = usage["threads"]["agent"] = dict(id=f"{self.model}-{time_ns()}", total=None)

    def ask(self, prompt, seconds):
        start = perf_counter()
        thread = self.thread["id"]
        turns = self.events["turns"]
        turn = dict(stage="execution_result" if turns else "task", role="agent", thread_id=thread,
                    turn_id=str(len(turns) + 1), status="incomplete", usage_updates=0)
        turns.append(turn)
        request = {"conversation.id": thread, "model": self.model, "endpoint": self.endpoint,
                   "attempt": 1, "timestamp_ns": str(time_ns())}
        self.events["requests"].append(request)
        try:
            reply, inputs, outputs = self.send(prompt, seconds, request)
        except Exception as exc:
            # Provider error bodies and URLs can contain credentials.
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            request["http.response.status_code"] = status
            raise RuntimeError(f"{self.model} {type(exc).__name__} (status {status})") from None
        finally:
            turn["seconds"] = perf_counter() - start
            request["duration_ms"] = round(turn["seconds"] * 1000)
        request["http.response.status_code"] = 200
        total = self.thread["total"] or dict(input_tokens=0, output_tokens=0)
        for key, value in (("input_tokens", inputs), ("output_tokens", outputs)):
            total[key] = total[key] + value if value is not None and total[key] is not None else None
        self.thread["total"] = total
        turn.update(status="completed", usage_updates=1)
        if turn["seconds"] > seconds:
            raise TimeoutError("SDK turn timed out")
        if not reply:
            raise ValueError("Empty model response")
        return reply
