#!/usr/bin/env python3
"""A full-screen monitor for a running b70-serve server: GET /v1/telemetry, redrawn every interval.

Usage:
  python tools/monitor/monitor.py --url http://127.0.0.1:8080
  python tools/monitor/monitor.py --url http://127.0.0.1:8080 --interval 2
  python tools/monitor/monitor.py --url http://127.0.0.1:8080 --once
  python tools/monitor/monitor.py --url http://127.0.0.1:8080 --json
  python tools/monitor/monitor.py --url http://127.0.0.1:8080 --api-key sk-...

The screen shows the model and version, the server's state, a panel grid with the output
and prefill rates (the output's with its history), the KV pool, the slots, the prefix cache
and the speculative acceptances, the context fill, each with a bar; below them the live
slots and the recent requests with their token counts and rates, then the lifetime totals.
Rates come from deltas between consecutive samples, divided by the real time between them; a
slot whose generation restarted (its seq changed) shows "--" until its next full window of
tokens. A measurement that has not happened yet prints "--".

Keys: q quit, r refresh now, Space freeze.
"""
import argparse
import json
import os
import select
import sys
import termios
import time
import tty
import urllib.error
import urllib.request

BLOCKS = "▁▂▃▅▇"  # one glyph per scale step, low to high
HISTORY = 60  # samples kept for the sparklines
STATES = ("idle", "prefilling", "decoding", "queued")  # the server's state, in the order the screen lists them
_STATE_STYLE = {"decoding": "green", "prefilling": "yellow", "queued": "yellow", "idle": "dim"}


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


def server_output_rate(prev_rows, curr_rows, dt):
    """The whole server's output tokens/s, summed from the slots' live token counts.
    The lifetime generation_tokens total only moves when a request finishes, so a delta
    of it reads zero through the whole decode."""
    if dt <= 0:
        return 0.0
    return sum(rate for rate in slot_rates(prev_rows or [], curr_rows or [], dt).values()
               if rate is not None)


def server_prompt_rate(prev_rows, curr_rows, dt):
    """The whole server's prompt tokens/s, summed from the slots prefilling in both
    samples: their context position delta is the prompt tokens they processed. A slot
    that began or ended prefilling mid-window, or whose seq changed, is left out - its
    delta would mix prefill and decode tokens, or span two requests."""
    if dt <= 0:
        return 0.0
    prev = {row["slot"]: row for row in prev_rows or []}
    total = 0.0
    for row in curr_rows or []:
        before = prev.get(row["slot"])
        if (
            before is None
            or before["seq"] != row["seq"]
            or before.get("state") != "prefilling"
            or row.get("state") != "prefilling"
            or (row.get("pos") or 0) < (before.get("pos") or 0)
        ):
            continue
        total += ((row.get("pos") or 0) - (before.get("pos") or 0)) / dt
    return total


def state_of(snapshot):
    """The server's state: the busiest slot's wins, then the queue, then idle."""
    states = {str(row.get("state")) for row in snapshot.get("slot_rows") or []}
    if "decoding" in states:
        return "decoding"
    if "prefilling" in states:
        return "prefilling"
    if (snapshot.get("waiting") or 0) > 0:
        return "queued"
    return "idle"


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


def fmt_count(n):
    """A token count, compact: 96, 5.1k, 125k, 2.13M."""
    n = int(n)
    if n >= 1_000_000:
        return "%.2fM" % (n / 1_000_000)
    if n >= 100_000:
        return "%dk" % round(n / 1000)
    if n >= 1_000:
        return "%.1fk" % (n / 1000)
    return str(n)


def kv_bar(kv, width=14):
    """A usage bar filled to kv (0..1); spaces when the usage is unknown."""
    if kv is None:
        return " " * width
    filled = max(0, min(width, round(kv * width)))
    return "█" * filled + "░" * (width - filled)


def pct_text(part, whole):
    """The percentage of whole that part is, "--" when nothing has been measured."""
    if not whole:
        return "--"
    return "%.1f%%" % (part / whole * 100.0)


# The display colours. render() emits none of them unless it is asked to (color=True), so the
# tests read plain text; the TUI turns them on when its stdout is a terminal.
_ANSI = {"dim": "\033[2m", "green": "\033[32m", "yellow": "\033[33m", "cyan": "\033[36m",
         "red": "\033[31m", "bold": "\033[1m"}


def _paint(text, style, color):
    if not color or not style:
        return text
    return _ANSI[style] + text + "\033[0m"


def _cell(text, width, align, color=False, style=""):
    """Pad `text` to `width`, then colour the padded cell (padding is by the plain length, so a
    coloured cell still lines up)."""
    cell = text.rjust(width) if align == "r" else text.ljust(width)
    return _paint(cell, style, color)


# The tables' columns: (header, width, align). Rows are built from the same spec, so the header
# and the data line up whatever the numbers' widths.
_RECENT_COLS = [("seq", 5, "r"), ("status", 9, "l"), ("prompt", 9, "r"), ("reused", 9, "r"),
                ("output", 9, "r"), ("t/s", 9, "r"), ("time", 8, "r")]
_SLOT_COLS = [("slot", 5, "r"), ("card", 5, "r"), ("state", 10, "l"), ("context", 13, "r"),
              ("tokens", 8, "r"), ("rate", 9, "r")]


def _row(cells, cols, styles=None, color=False):
    if styles is None:
        styles = [""] * len(cols)
    return "  ".join(_cell(c, width, align, color, style)
                     for c, (_, width, align), style in zip(cells, cols, styles))


def _fit(text, width):
    """Trim `text` to `width`, so a cell never overflows its panel."""
    return text if len(text) <= width else text[:width]


def _truncate(text, width):
    """Cut `text` to `width` visible characters, leaving colour codes intact."""
    if len(text) <= width:
        return text
    out = []
    visible = 0
    i = 0
    n = len(text)
    while i < n and visible < width:
        if text[i] == "\033" and i + 1 < n and text[i + 1] == "[":
            j = i + 2
            while j < n and not (0x40 <= ord(text[j]) <= 0x7E):
                j += 1
            j += 1  # the sequence's final byte
            out.append(text[i:j])
            i = j
        else:
            out.append(text[i])
            visible += 1
            i += 1
    return "".join(out)


def _panel(title, lines, width, color):
    """One bordered panel: the title on the top border, then `lines`, a list of
    (text, style) pairs padded to the inner width and painted."""
    inner = max(4, width - 4)
    out = ["┌ %s %s┐" % (title, "─" * max(0, width - 4 - len(title)))]
    for text, style in lines:
        # Pad to the inner width so the closing border lines up with the panel's edge.
        out.append("│ %s │" % _paint(_fit(text, inner).ljust(inner), style, color))
    out.append("└" + "─" * (width - 2) + "┘")
    return out


def render(samples, color=False, url=None, width=80, height=24, error=None, frozen=False):
    """Return the dashboard lines for `samples`, a list of (timestamp, snapshot)
    pairs, oldest first, the current one last. Plain text unless `color`. Every line
    is cut to `width` and the recent rows are capped so the frame fits `height`."""
    lines = []
    if error:
        lines.append(_paint("error: %s" % error, "red", color))
    if not samples:
        lines.append("no samples yet")
        return lines

    snapshot = samples[-1][1]
    totals = snapshot.get("totals") or {}
    pool = snapshot.get("kv_pool") or {}
    kv = snapshot.get("kv_usage")
    state = state_of(snapshot)
    running = snapshot.get("running") or 0
    slots = snapshot.get("slots") or 0
    waiting = snapshot.get("waiting") or 0
    rows = snapshot.get("slot_rows") or []
    in_flight = sum(row.get("pos") or 0 for row in rows)
    capacity = sum(row.get("max_pos") or 0 for row in rows) or slots * (snapshot.get("max_len") or 0)

    # The header: the badge first so it survives a narrow terminal, then what is
    # watched and what it is doing.
    badge = "[FROZEN]" if frozen else ("[LIVE]" if not error else "[ERROR]")
    badge_style = "yellow" if frozen else ("green" if not error else "red")
    head = _paint(badge, badge_style, color)
    if url:
        shown = url[: -len("/v1/telemetry")] if url.endswith("/v1/telemetry") else url
        head += _paint("  %s" % shown, "dim", color)
    head += _paint("  %s %d/%d slots" % (state, running, slots), _STATE_STYLE[state], color)
    head += _paint("   %s · %s · v%s" % (snapshot.get("model", "?"), snapshot.get("mode", "?"),
                                          snapshot.get("version", "?")), "bold", color)
    lines.append(head)

    # The state, then what is in flight.
    lines.append(
        "   ".join(
            _paint("[%s]" % s, _STATE_STYLE[s], color) if s == state else s for s in STATES
        )
        + "   in flight %s/%s · %s" % (
            fmt_count(in_flight), fmt_count(capacity),
            pct_text(in_flight, capacity) if capacity else "--"))

    cols = 3 if width >= 72 else 2 if width >= 48 else 1
    pw = max(20, (width - (cols - 1)) // cols)
    inner = max(4, pw - 4)

    # The panel grid: each panel's value, a sub line, and a meter (sparkline or bar).
    # The output rate is summed from the slots' live token counts; the prompt rate from the
    # prefilling slots' live context positions. The sparkline shows the last `inner` rates,
    # so only that window of samples is turned into rates.
    window = samples[-(inner + 1):]
    series = [
        server_output_rate(window[i][1].get("slot_rows"), window[i + 1][1].get("slot_rows"),
                           window[i + 1][0] - window[i][0])
        for i in range(len(window) - 1)
    ]
    current = None
    if len(samples) > 1:
        dt = samples[-1][0] - samples[-2][0]
        current = {"output": server_output_rate(samples[-2][1].get("slot_rows"), rows, dt),
                   "prompt": server_prompt_rate(samples[-2][1].get("slot_rows"), rows, dt)}
    panels = [
        ("Speed", [(fmt(current["output"], " t/s") if current else "--", "green"),
                   ("prompt %s t/s" % (fmt(current["prompt"]) if current else "--"), "cyan"),
                   (sparkline(series[-inner:]), "green")]),
        ("KV pool", [("--" if kv is None else "%d%%" % round(kv * 100), "yellow"),
                     ("free %s / %s pages" % (fmt_count(pool.get("free", 0)), fmt_count(pool.get("pages", 0))), "dim"),
                     (kv_bar(kv, inner), "yellow")]),
        ("Slots", [("%d/%d" % (running, slots), ""),
                   ("queue %d" % waiting, "dim"),
                   (kv_bar(running / slots if slots else None, inner), "green")]),
        ("Prefix cache", [(pct_text(totals.get("prefix_hits", 0), totals.get("prefix_queries", 0)), "cyan"),
                          ("%s / %s hits" % (fmt_count(totals.get("prefix_hits", 0)),
                                             fmt_count(totals.get("prefix_queries", 0))), "dim"),
                          (kv_bar(totals.get("prefix_hits", 0) / totals["prefix_queries"]
                                  if totals.get("prefix_queries") else None, inner), "cyan")]),
        ("Speculative", [(pct_text(totals.get("spec_accepted", 0), totals.get("spec_drafts", 0)), "green"),
                         ("%s / %s accepted" % (fmt_count(totals.get("spec_accepted", 0)),
                                                fmt_count(totals.get("spec_drafts", 0))), "dim"),
                         (kv_bar(totals.get("spec_accepted", 0) / totals["spec_drafts"]
                                 if totals.get("spec_drafts") else None, inner), "green")]),
        ("Context", [("%s / %s tokens" % (fmt_count(in_flight), fmt_count(capacity)), ""),
                     ("%d slots · max %s" % (slots, fmt_count(snapshot.get("max_len") or 0)), "dim"),
                     (kv_bar(in_flight / capacity if capacity else None, inner), "cyan")]),
    ]
    for start in range(0, len(panels), cols):
        drawn = [_panel(title, body, pw, color) for title, body in panels[start:start + cols]]
        for row in range(len(drawn[0])):
            lines.append(" ".join(p[row] for p in drawn))

    # The slots holding a request, each with its context and output rate.
    prev_rows = samples[-2][1].get("slot_rows") if len(samples) > 1 else None
    per_slot = (
        slot_rates(prev_rows, rows, samples[-1][0] - samples[-2][0])
        if prev_rows is not None
        else {}
    )
    if rows:
        lines.append(_paint("  " + _row([h for h, _, _ in _SLOT_COLS], _SLOT_COLS, color=color), "dim", color))
        for row in rows:
            pos = row.get("pos") or 0
            max_pos = row.get("max_pos") or 0
            ctx = "%d/%d" % (pos, max_pos) if max_pos else "--"
            st = str(row.get("state", "?"))
            rate = per_slot.get(row["slot"])
            style = "green" if st == "decoding" else "yellow"
            lines.append("  " + _row(
                [str(row.get("slot", -1)), str(row.get("card", 0)), st, ctx,
                 fmt_count(row.get("tokens", 0)), fmt(rate, " t/s") if rate is not None else "--"],
                _SLOT_COLS, styles=["", "", style, "", "", ""], color=color))

    # The requests that ended most recently, newest first. The rows are capped so the
    # whole frame still fits the terminal's height.
    recent = snapshot.get("recent") or []
    grid_rows = (len(panels) + cols - 1) // cols
    slots_lines = (1 + len(rows)) if rows else 0
    # The fixed part of the frame: the error banner, the header, the state line, the panel grid
    # (grid_rows rows of five lines each: the width picks the columns, so one, two or three
    # grid rows), the slots table, the recent header when there is anything to list, and the
    # three footers.
    fixed = 5 * grid_rows + 5 + (1 if error else 0) + slots_lines + (1 if recent else 0)
    budget = max(0, min(10, height - fixed))
    if recent and budget > 0:
        lines.append(_paint("  " + _row([h for h, _, _ in _RECENT_COLS], _RECENT_COLS, color=color), "dim", color))
        for item in reversed(recent[-budget:]):
            lines.append("  " + _row(
                [str(item.get("seq", 0)), str(item.get("reason", "?")),
                 fmt_count(item.get("prompt_tokens", 0)), fmt_count(item.get("cached_tokens", 0)),
                 fmt_count(item.get("completion_tokens", 0)), fmt(item.get("gen_tps")),
                 fmt((item.get("first_s") or 0) + (item.get("decode_s") or 0), "s")],
                _RECENT_COLS, color=color))

    # Lifetime totals, then the keys.
    lines.append(
        "Lifetime  gen %s · prompt %s · prefix hit %s · spec accept %s"
        % (
            fmt_count(totals.get("generation_tokens", 0)),
            fmt_count(totals.get("prompt_tokens", 0)),
            pct_text(totals.get("prefix_hits", 0), totals.get("prefix_queries", 0)),
            pct_text(totals.get("spec_accepted", 0), totals.get("spec_drafts", 0)),
        )
    )
    finished = totals.get("finished") or {}
    lines.append(_paint("finished  " + " · ".join(
        "%s %d" % (name, finished.get(name, 0))
        for name in ("stop", "length", "abort", "error", "repetition")
    ), "dim", color))
    lines.append(_paint("read only · q quit · r refresh · Space freeze", "dim", color))
    if color:
        return [_truncate(line, width) for line in lines]
    return [line[:width] for line in lines]


def _terminal_size():
    try:
        size = os.get_terminal_size()
        if size.columns > 0 and size.lines > 0:
            return size.columns, size.lines
    except OSError:
        pass
    return 80, 24  # a detached process or an unsized pty reports 0x0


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


def _run(url, api_key, interval, color):
    samples = []
    error = None
    frozen = False
    last_frame = None
    while True:
        if not frozen:
            try:
                snapshot = fetch(url, api_key)
                error = None
                samples.append((time.monotonic(), snapshot))
                if len(samples) > HISTORY:
                    samples.pop(0)
            except FetchError as exc:
                error = str(exc)

        columns, rows = _terminal_size()
        frame = render(samples, color=color, url=url, width=columns, height=rows, error=error, frozen=frozen)
        # The terminal is in raw mode, so "\n" would not reset the column: every line
        # is preceded by "\r" to start it at column zero. An unchanged frame, as an idle
        # server produces every second, needs no redraw.
        if frame != last_frame:
            sys.stdout.write("\033[H\033[2J" + "\r\n".join(frame))
            sys.stdout.flush()
            last_frame = frame

        keys = _keys(interval)
        if any(k in ("q", "Q", "\x03") for k in keys):
            return
        if " " in keys:
            frozen = not frozen
        if "r" in keys:
            frozen = False  # a refresh while frozen unfreezes; the loop then redraws without waiting
            continue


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
    parser.add_argument("--no-color", action="store_true", help="never colour the output")
    args = parser.parse_args(argv)
    args.interval = max(0.1, args.interval)  # a non-positive interval would spin the loop

    url = args.url.rstrip("/") + "/v1/telemetry"
    use_color = sys.stdout.isatty() and not args.no_color
    try:
        if args.json:
            print(json.dumps(fetch(url, args.api_key), indent=2))
            return 0
        if args.once:
            columns, rows = _terminal_size()
            print("\n".join(render([(time.monotonic(), fetch(url, args.api_key))],
                                   color=use_color, url=args.url, width=columns, height=rows)))
            return 0
        if not sys.stdin.isatty():
            print("monitor needs a terminal; use --once or --json", file=sys.stderr)
            return 1
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)  # the terminal's own settings, to put back on exit
        try:
            sys.stdout.write("\033[?1049h\033[?25l")  # alternate screen, hide cursor
            tty.setraw(fd)
            _run(url, args.api_key, args.interval, use_color)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)  # restore, not merely cbreak
            sys.stdout.write("\033[?1049l\033[?25h")  # leave alternate screen, show cursor
            sys.stdout.flush()
    except FetchError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
