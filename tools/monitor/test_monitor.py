#!/usr/bin/env python3
"""Tests for monitor.py. Run: python3 tools/monitor/test_monitor.py"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import monitor


def totals(prompt=0, gen=0, finished=None, prefix_q=0, prefix_h=0, drafts=0, accepted=0):
    return {
        "prompt_tokens": prompt,
        "generation_tokens": gen,
        "finished": finished or {"stop": 0, "length": 0, "abort": 0, "error": 0, "repetition": 0},
        "prefix_queries": prefix_q,
        "prefix_hits": prefix_h,
        "spec_drafts": drafts,
        "spec_accepted": accepted,
    }


def slot_row(slot, card=0, state="decoding", pos=0, max_pos=0, tokens=0, seq=0):
    return {
        "slot": slot,
        "card": card,
        "state": state,
        "pos": pos,
        "max_pos": max_pos,
        "tokens": tokens,
        "seq": seq,
    }


def snapshot(model="Qwen3.8-27B", version="1.14.1", mode="tp", slots=2, running=0,
             waiting=0, kv_usage=0.5, slot_rows=None, recent=None, totals_=None):
    return {
        "model": model,
        "version": version,
        "mode": mode,
        "slots": slots,
        "max_len": 32768,
        "running": running,
        "waiting": waiting,
        "kv_usage": kv_usage,
        "kv_pool": {"pages": 100, "free": 50, "borrowed": 0, "ceiling": 80, "page_positions": []},
        "slot_rows": slot_rows or [],
        "recent": recent or [],
        "totals": totals_ or totals(),
    }


class SlotRatesTest(unittest.TestCase):
    def test_plain_delta(self):
        prev = [slot_row(0, tokens=10, seq=3)]
        curr = [slot_row(0, tokens=30, seq=3)]
        self.assertEqual(monitor.slot_rates(prev, curr, 2.0), {0: 10.0})

    def test_seq_change_resets_to_none(self):
        prev = [slot_row(0, tokens=10, seq=3)]
        curr = [slot_row(0, tokens=100, seq=4)]
        self.assertEqual(monitor.slot_rates(prev, curr, 1.0), {0: None})

    def test_new_slot_is_none(self):
        prev = []
        curr = [slot_row(1, tokens=5, seq=1)]
        self.assertEqual(monitor.slot_rates(prev, curr, 1.0), {1: None})

    def test_token_decrease_is_none(self):
        prev = [slot_row(0, tokens=30, seq=3)]
        curr = [slot_row(0, tokens=10, seq=3)]
        self.assertEqual(monitor.slot_rates(prev, curr, 1.0), {0: None})


class PromptRateTest(unittest.TestCase):
    def test_prefilling_slots_sum(self):
        # Both slots prefill through the window: their position deltas are the prompt tokens/s.
        prev = [slot_row(0, state="prefilling", pos=100, seq=1),
                slot_row(1, state="prefilling", pos=0, seq=2)]
        curr = [slot_row(0, state="prefilling", pos=600, seq=1),
                slot_row(1, state="prefilling", pos=300, seq=2)]
        self.assertEqual(monitor.server_prompt_rate(prev, curr, 2.0), 400.0)

    def test_mixed_windows_are_left_out(self):
        # A slot that ended prefilling mid-window, one that took a new request, and one whose
        # position went back: none of their deltas are this window's prompt tokens.
        prev = [slot_row(0, state="prefilling", pos=100, seq=1),
                slot_row(1, state="prefilling", pos=0, seq=2),
                slot_row(2, state="prefilling", pos=50, seq=3),
                slot_row(3, state="prefilling", pos=50, seq=4)]
        curr = [slot_row(0, state="decoding", pos=600, seq=1),
                slot_row(1, state="prefilling", pos=300, seq=9),
                slot_row(2, state="prefilling", pos=20, seq=3),
                slot_row(3, state="prefilling", pos=350, seq=4)]
        self.assertEqual(monitor.server_prompt_rate(prev, curr, 1.0), 300.0)

    def test_bad_dt(self):
        self.assertEqual(monitor.server_prompt_rate([], [], 0.0), 0.0)
        self.assertEqual(monitor.server_prompt_rate([], [], -1.0), 0.0)


class SparklineTest(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(monitor.sparkline([]), "--")

    def test_all_zero_is_flat(self):
        self.assertEqual(monitor.sparkline([0, 0, 0]), "▁▁▁")

    def test_scales_to_max(self):
        # The max maps to the top glyph; half of it lands two steps down.
        self.assertEqual(monitor.sparkline([0, 5, 10]), "▁▃▇")


class StateTest(unittest.TestCase):
    def test_busy_slot_wins(self):
        self.assertEqual(monitor.state_of(snapshot(
            slot_rows=[slot_row(0, state="prefilling"), slot_row(1, state="decoding")])), "decoding")
        self.assertEqual(monitor.state_of(snapshot(slot_rows=[slot_row(0, state="prefilling")])), "prefilling")

    def test_queue_then_idle(self):
        snap = snapshot(waiting=2)
        self.assertEqual(monitor.state_of(snap), "queued")
        self.assertEqual(monitor.state_of(snapshot()), "idle")


class RenderTest(unittest.TestCase):
    def test_single_sample_has_no_rate(self):
        lines = monitor.render([(0.0, snapshot())])
        self.assertTrue(any("prompt -- t/s" in line for line in lines))
        self.assertTrue(any("Qwen3.8-27B" in line for line in lines))
        self.assertTrue(any("│ 0/2" in line for line in lines))
        self.assertTrue(any("queue 0" in line for line in lines))

    def test_header_and_badge(self):
        # The badge leads the header so it survives a narrow terminal.
        lines = monitor.render([(0.0, snapshot())], url="http://127.0.0.1:8000")
        header = next(line for line in lines if "[LIVE]" in line)
        self.assertTrue(header.startswith("[LIVE]"))
        self.assertIn("http://127.0.0.1:8000", header)
        self.assertTrue(any("Qwen3.8-27B" in line and "tp" in line for line in lines))

    def test_error_banner_and_frozen_badge(self):
        lines = monitor.render([(0.0, snapshot())], error="HTTP 500 from x")
        self.assertEqual(lines[0], "error: HTTP 500 from x")
        lines = monitor.render([(0.0, snapshot())], frozen=True)
        self.assertTrue(any("[FROZEN]" in line for line in lines))

    def test_state_line(self):
        snap = snapshot(running=1, slot_rows=[slot_row(0, state="decoding", pos=20, max_pos=100)])
        lines = monitor.render([(0.0, snap)])
        self.assertTrue(any("[decoding]" in line and "idle" in line and "queued" in line for line in lines))
        self.assertTrue(any("in flight 20/100 · 20.0%" in line for line in lines))

    def test_lines_fit_the_width(self):
        lines = monitor.render([(0.0, snapshot())], width=60)
        for line in lines:
            self.assertLessEqual(len(line), 60)

    def test_recent_rows_capped_to_fit(self):
        recent = [{"seq": n, "slot": 0, "reason": "stop", "prompt_tokens": n, "completion_tokens": n,
                   "cached_tokens": 0, "first_s": 0.0, "decode_s": 1.0, "gen_tps": 1.0,
                   "spec_drafted": 0, "spec_accepted": 0} for n in range(1, 17)]
        lines = monitor.render([(0.0, snapshot(recent=recent))], height=24)
        # 24 rows: header, state, ten panel lines, recent header, three footers leave eight.
        rows = [l for l in lines if l.startswith("  ") and "stop" in l]
        self.assertEqual(len(rows), 8)
        self.assertIn("16", rows[0])  # the newest first
        self.assertLessEqual(len(lines), 24)

    def test_frame_fits_the_widths(self):
        recent = [{"seq": n, "slot": 0, "reason": "stop", "prompt_tokens": n, "completion_tokens": n,
                   "cached_tokens": 0, "first_s": 0.0, "decode_s": 1.0, "gen_tps": 1.0,
                   "spec_drafted": 0, "spec_accepted": 0} for n in range(1, 17)]
        # Two columns: the grid is three rows of five lines, so the recent rows shrink to fit.
        lines = monitor.render([(0.0, snapshot(recent=recent))], width=60, height=24)
        self.assertLessEqual(len(lines), 24)
        # One column: the grid alone is thirty lines, more than the terminal holds; the frame
        # is the fixed content (35 lines) with no recent rows at all.
        lines = monitor.render([(0.0, snapshot(recent=recent))], width=40, height=24)
        self.assertLessEqual(len(lines), 35)

    def test_idle_state_and_kv(self):
        lines = monitor.render([(0.0, snapshot(kv_usage=0.25))])
        self.assertTrue(any("[idle]" in line for line in lines))
        self.assertTrue(any("25%" in line for line in lines))
        self.assertTrue(any("█" in line for line in lines))

    def test_missing_kv_is_dash(self):
        lines = monitor.render([(0.0, snapshot(kv_usage=None))])
        self.assertTrue(any("free" in line and "pages" in line for line in lines))

    def test_panel_titles(self):
        lines = monitor.render([(0.0, snapshot())])
        # Only the first panel of each grid row starts a line; the others sit mid-line.
        for title in ("Speed", "KV pool", "Slots", "Prefix cache", "Speculative", "Context"):
            self.assertTrue(any("┌ " + title + " " in line for line in lines))

    def test_rate_and_slot_rows(self):
        # The slot's 20 new tokens are the whole server's 20 new generation tokens.
        s1 = snapshot(running=1, slot_rows=[slot_row(0, pos=10, max_pos=100, tokens=10, seq=7)],
                      totals_=totals(prompt=100, gen=100))
        s2 = snapshot(running=1, slot_rows=[slot_row(0, pos=20, max_pos=100, tokens=30, seq=7)],
                      totals_=totals(prompt=100, gen=120))
        lines = monitor.render([(0.0, s1), (1.0, s2)])
        # 20 tokens in 1s -> 20 t/s, the slot's rate on the slots table
        self.assertTrue(any("prompt 0.0 t/s" in line for line in lines))
        self.assertTrue(any("decoding" in line and "20/100" in line and "20.0 t/s" in line for line in lines))
        # The Speed panel's headline is the live slot rate, not the lifetime-total delta.
        self.assertTrue(any("│ 20.0 t/s" in line for line in lines))
        # The slot table carries its own header.
        self.assertTrue(any("state" in line and "context" in line and "tokens" in line for line in lines))

    def test_prompt_rate_is_live(self):
        # The slot prefilling through the window: the prompt rate reads off its position,
        # not the lifetime totals, which only move when a request finishes.
        prev = snapshot(slot_rows=[slot_row(0, state="prefilling", pos=100, max_pos=2000, seq=1)])
        curr = snapshot(slot_rows=[slot_row(0, state="prefilling", pos=600, max_pos=2000, seq=1)])
        lines = monitor.render([(0.0, prev), (1.0, curr)])
        self.assertTrue(any("prompt 500 t/s" in line for line in lines))

    def test_recent_and_totals(self):
        recent = [{
            "seq": 5, "slot": 1, "reason": "length", "prompt_tokens": 12,
            "completion_tokens": 34, "cached_tokens": 4, "first_s": 0.05,
            "decode_s": 1.0, "gen_tps": 33.0, "spec_drafted": 0, "spec_accepted": 0,
        }]
        snap = snapshot(recent=recent, totals_=totals(
            prompt=12, gen=34, finished={"stop": 0, "length": 1, "abort": 0, "error": 0, "repetition": 0},
            prefix_q=10, prefix_h=4, drafts=20, accepted=8))
        lines = monitor.render([(0.0, snap)])
        self.assertTrue(any("length" in line and "33.0" in line for line in lines))
        self.assertTrue(any("finished" in line and "length 1" in line for line in lines))
        self.assertTrue(any("prefix hit 40.0%" in line and "spec accept 40.0%" in line for line in lines))

    def test_recent_newest_first(self):
        # The server's ring is oldest first; the screen shows the newest first.
        recent = [{"seq": n, "slot": 0, "reason": "stop", "prompt_tokens": n, "completion_tokens": n,
                   "cached_tokens": 0, "first_s": 0.0, "decode_s": 1.0, "gen_tps": 1.0,
                   "spec_drafted": 0, "spec_accepted": 0} for n in (1, 2, 3)]
        lines = monitor.render([(0.0, snapshot(recent=recent))])
        # The finished line also says "stop"; the recent rows do not carry "repetition".
        rows = [line for line in lines if "stop" in line and "repetition" not in line]
        self.assertIn("3", rows[0])
        self.assertIn("1", rows[-1])

    def test_color_emits_ansi(self):
        lines = monitor.render([(0.0, snapshot())], color=True)
        self.assertTrue(any("\033[" in line for line in lines))

    def test_no_ansi_codes(self):
        snap = snapshot(recent=[{"seq": 1, "slot": 0, "reason": "stop", "prompt_tokens": 1,
                                 "completion_tokens": 2, "cached_tokens": 0, "first_s": 0.0,
                                 "decode_s": 0.0, "gen_tps": 0.0, "spec_drafted": 0, "spec_accepted": 0}])
        for line in monitor.render([(0.0, snap)]):
            self.assertNotIn("\033", line)


class FormatTest(unittest.TestCase):
    def test_fmt_count(self):
        self.assertEqual(monitor.fmt_count(96), "96")
        self.assertEqual(monitor.fmt_count(5078), "5.1k")
        self.assertEqual(monitor.fmt_count(124951), "125k")
        self.assertEqual(monitor.fmt_count(2125650), "2.13M")

    def test_kv_bar(self):
        self.assertEqual(monitor.kv_bar(0.5, 4), "██░░")
        self.assertEqual(monitor.kv_bar(None, 4), "    ")

    def test_pct_text(self):
        self.assertEqual(monitor.pct_text(4, 10), "40.0%")
        self.assertEqual(monitor.pct_text(0, 0), "--")


if __name__ == "__main__":
    unittest.main()
