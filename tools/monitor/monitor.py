#!/usr/bin/env python3
"""A full-screen monitor for a running b70-serve server: GET /v1/telemetry, redrawn every interval.

Usage:
  python tools/monitor/monitor.py --url http://127.0.0.1:8080
  python tools/monitor/monitor.py --url http://127.0.0.1:8080 --interval 2
  python tools/monitor/monitor.py --url http://127.0.0.1:8080 --once
  python tools/monitor/monitor.py --url http://127.0.0.1:8080 --json
  python tools/monitor/monitor.py --url http://127.0.0.1:8080 --api-key sk-...

The screen shows the model and version, slots decoding against the total, KV page
usage, the live decoding slots with their context length and per-slot output rate,
the recent requests with their token counts and rates, and the lifetime totals.
Rates come from deltas between consecutive samples, divided by the real time
between them; a slot whose generation restarted (its seq changed) shows "--"
until its next full window of tokens. A measurement that has not happened yet
prints "--".

Keys: q quit, r refresh now.
"""
import argparse
import json
import os
import select
import sys
import time
import tty
import urllib.error
import urllib.request

BLOCKS = "▁▂▃▅▇"  # one glyph per scale step, low to high
HISTORY = 60  # samples kept for the sparklines


class FetchError(Exception):
    """The endpoint could not be read."""


def fetch(url, api_key=None):
    """Return the parsed telemetry object from `url`, or raise FetchError."""
    req = urllib.request.Request(url)
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise FetchError("the server wants an API key (--api-key)")
        raise FetchError("HTTP %d from %s" % (exc.code, url))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise FetchError(str(exc))


def rates(prev, curr, dt):
    """Return the output and prompt tokens/s between two totals dicts, or None."""
    if prev is None or dt <= 0:
        return None
    out = curr["generation_tokens"] - prev["generation_tokens"]
    prompt = curr["prompt_tokens"] - prev["prompt_tokens"]
    return {"output": out / dt, "prompt": prompt / dt}


def slot_rates(prev_rows, curr_rows, dt):
    """Return {slot: tokens/s} for the slots in curr_rows. A slot whose seq changed
    between samples (a new generation started on it) gets None: its tokens are a
    fresh count, so the delta would mix two generations."""
    prev = {row["slot"]: row for row in prev_rows}
    out = {}
    for row in curr_rows:
        before = prev.get(row["slot"])
        if (
            before is None
            or before["seq"] != row["seq"]
            or row["tokens"] < before["tokens"]
        ):
            out[row["slot"]] = None
        else:
            out[row["slot"]] = (row["tokens"] - before["tokens"]) / dt
    return out


def sparkline(values):
    """Return the block-glyph sparkline for `values`, scaled to their maximum."""
    if not values:
        return "--"
    top = max(values)
    if top <= 0:
        return BLOCKS[0] * len(values)
    return "".join(
        BLOCKS[int(value / top * (len(BLOCKS) - 1) + 0.5)] for value in values
    )


def fmt(value, unit=""):
    """Format a possibly-missing measurement for display."""
    if value is None:
        return "--"
    if abs(value) >= 100:
        return "%d%s" % (round(value), unit)
    return "%.1f%s" % (value, unit)


def _percent(part, whole):
    if not whole:
        return 0.0
    return part / whole * 100.0


def render(samples):
    """Return the dashboard lines for `samples`, a list of (timestamp, snapshot)
    pairs, oldest first, the current one last. Pure text: no terminal codes."""
    lines = []
    if not samples:
        return ["no samples yet"]

    snapshot = samples[-1][1]
    totals = snapshot.get("totals") or {}
    kv = snapshot.get("kv_usage")
    kv_text = "--" if kv is None else "%d%%" % round(kv * 100)
    lines.append(
        "%s · %s · %s · slots %d/%d · KV %s"
        % (
            snapshot.get("model", "?"),
            snapshot.get("version", "?"),
            snapshot.get("mode", "?"),
            snapshot.get("running") or 0,
            snapshot.get("slots") or 0,
            kv_text,
        )
    )

    # Output and prompt rates over the history, the output rate with its sparkline.
    series = []
    for i in range(1, len(samples)):
        r = rates(samples[i - 1][1].get("totals") or {}, samples[i][1].get("totals") or {},
                  samples[i][0] - samples[i - 1][0])
        series.append(r["output"] if r else 0.0)
    current = None
    if len(samples) > 1:
        current = rates(samples[-2][1].get("totals") or {}, totals, samples[-1][0] - samples[-2][0])
    if current:
        lines.append("out  %s  prompt  %s  %s"
                     % (fmt(current["output"], " t/s"), fmt(current["prompt"], " t/s"), sparkline(series)))
    else:
        lines.append("out  --  prompt  --  --")

    # The slots holding a request.
    prev_rows = samples[-2][1].get("slot_rows") if len(samples) > 1 else None
    per_slot = (
        slot_rates(prev_rows, snapshot.get("slot_rows") or [], samples[-1][0] - samples[-2][0])
        if prev_rows is not None
        else {}
    )
    for row in snapshot.get("slot_rows") or []:
        pos = row.get("pos") or 0
        max_pos = row.get("max_pos") or 0
        ctx = "%d/%d (%d%%)" % (pos, max_pos, round(pos / max_pos * 100)) if max_pos else "--"
        rate = per_slot.get(row["slot"])
        lines.append(
            "  slot %-2d card %d  %-8s ctx %-18s tokens %-8s %s"
            % (
                row.get("slot", -1),
                row.get("card", 0),
                row.get("state", "?"),
                ctx,
                row.get("tokens", 0),
                fmt(rate, " t/s") if rate is not None else "--",
            )
        )

    # Recent requests, oldest first as the server's ring returns them.
    recent = snapshot.get("recent") or []
    if recent:
        lines.append("recent")
        for item in recent:
            lines.append(
                "  #%-4d slot %-2d %-9s prompt %-6d gen %-6d first %s  %s"
                % (
                    item.get("seq", 0),
                    item.get("slot", -1),
                    item.get("reason", "?"),
                    item.get("prompt_tokens", 0),
                    item.get("completion_tokens", 0),
                    fmt(item.get("first_s"), "s"),
                    fmt(item.get("gen_tps"), " t/s"),
                )
            )

    # Lifetime totals.
    finished = totals.get("finished") or {}
    fin_text = " ".join(
        "%s %d" % (name, finished.get(name, 0))
        for name in ("stop", "length", "abort", "error", "repetition")
    )
    lines.append("totals  %s" % fin_text)
    lines.append(
        "gen %s  prompt %s  prefix hit %.1f%%  spec accept %.1f%%"
        % (
            totals.get("generation_tokens", 0),
            totals.get("prompt_tokens", 0),
            _percent(totals.get("prefix_hits", 0), totals.get("prefix_queries", 0)),
            _percent(totals.get("spec_accepted", 0), totals.get("spec_drafts", 0)),
        )
    )
    lines.append("q quit  r refresh")
    return lines


def _terminal_size():
    try:
        size = os.get_terminal_size()
        return size.columns, size.lines
    except OSError:
        return 80, 24


def _keys(timeout):
    """Return the keys pressed within `timeout` seconds, or []."""
    keys = []
    while True:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            return keys
        ch = sys.stdin.read(1)
        if ch:
            keys.append(ch)
            timeout = 0  # drain anything already buffered, without waiting again
        else:
            return keys


def _run(url, api_key, interval):
    samples = []
    last_error = None
    while True:
        try:
            snapshot = fetch(url, api_key)
            last_error = None
        except FetchError as exc:
            last_error = str(exc)
            snapshot = None

        if snapshot is not None:
            samples.append((time.monotonic(), snapshot))
            if len(samples) > HISTORY:
                samples.pop(0)
            frame = render(samples)
        else:
            frame = ["error: %s" % last_error]

        columns, _ = _terminal_size()
        sys.stdout.write("\033[H\033[2J" + "\n".join(frame) + "\n" + " " * columns + "\r")
        sys.stdout.flush()

        keys = _keys(interval)
        if any(k in ("q", "Q", "\x03") for k in keys):
            return


def main(argv=None):
    parser = argparse.ArgumentParser(description="Monitor a b70-serve server's telemetry.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="the server's base URL")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("B70_API_KEY"),
        help="bearer token, if the server requires one",
    )
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    parser.add_argument("--once", action="store_true", help="print one snapshot and exit")
    parser.add_argument("--json", action="store_true", help="print the raw telemetry JSON")
    args = parser.parse_args(argv)

    url = args.url.rstrip("/") + "/v1/telemetry"
    try:
        if args.json:
            print(json.dumps(fetch(url, args.api_key), indent=2))
            return 0
        if args.once:
            print("\n".join(render([(time.monotonic(), fetch(url, args.api_key))])))
            return 0
        if not sys.stdin.isatty():
            print("monitor needs a terminal; use --once or --json", file=sys.stderr)
            return 1
        sys.stdout.write("\033[?1049h\033[?25l")  # alternate screen, hide cursor
        tty.setraw(sys.stdin.fileno())
        try:
            _run(url, args.api_key, args.interval)
        finally:
            tty.setcbreak(sys.stdin.fileno())
            sys.stdout.write("\033[?1049l\033[?25h")  # leave alternate screen, show cursor
            sys.stdout.flush()
    except FetchError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())