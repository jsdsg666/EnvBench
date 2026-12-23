"""Score one autonomous SDK run from recorded metadata, offline."""

from math import isfinite


AUTONOMOUS = "autonomous_v2"
UPPER = {"TTT": 960, "MRC": 32, "IT": 475_000, "OT": 16_384}
COSTS = tuple(UPPER)


def _requests(events, thread_id):
    if events.get("telemetry_complete") is not True or events.get("requests") is None:
        return None
    attempts = set()
    blocked = events.get("rate_limited_requests", [])
    ids = {thread_id} | {r["conversation.id"] for r in blocked}
    for request in events["requests"] + blocked:
        if request.get("endpoint") not in ("/responses", "/v1/messages", "generateContent"):
            continue
        key = (request.get("conversation.id"), request.get("timestamp_ns"), request.get("attempt"))
        if any(v in (None, "") for v in key):
            return None
        if key[0] in ids:
            attempts.add(key)
    return len(attempts) or None


def score_process(usage, events):
    """Score an agent session, including costs from earlier interrupted attempts."""
    events = events or {}
    protocol = usage.get("protocol")
    if protocol != AUTONOMOUS:
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    success = usage.get("status") == "success"
    elapsed = usage.get("elapsed_seconds")
    if type(elapsed) not in (float, int) or not isfinite(elapsed) or elapsed < 0:
        elapsed = None
    agent = (usage.get("threads") or {}).get("agent") or {}

    def tokens(field):
        value = (agent.get("total") or {}).get(field)
        return value if agent.get("id") and type(value) is int and value >= 0 else None

    raw = dict(TTT=elapsed, MRC=_requests(events, agent.get("id")), IT=tokens("input_tokens"),
               OT=tokens("output_tokens"))
    for key, previous in usage.get("prior_costs", {}).items():
        if key in ("MRC", "IT", "OT") and raw[key] is not None:
            raw[key] = None if previous is None else raw[key] + previous
    normalized = {
        key: max(0.0, 1.0 - raw[key] / upper) if success and raw[key] is not None else None
        for key, upper in UPPER.items()
    }
    return {"raw": raw, "normalized": normalized}
