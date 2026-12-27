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
             kv_usage=0.5, slot_rows=None, recent=None, totals_=None):
    return {
        "model": model,
        "version": version,
        "mode": mode,
        "slots": slots,
        "max_len": 32768,
        "running": running,
        "waiting": 0,
        "kv_usage": kv_usage,
        "kv_pool": {"pages": 100, "free": 50, "borrowed": 0, "ceiling": 80, "page_positions": []},
        "slot_rows": slot_rows or [],
        "recent": recent or [],
        "totals": totals_ or totals(),
    }


class RatesTest(unittest.TestCase):
    def test_output_and_prompt_rates(self):
        prev = totals(prompt=100, gen=50)
        curr = totals(prompt=200, gen=150)
        r = monitor.rates(prev, curr, 2.0)
        self.assertEqual(r["output"], 50.0)
        self.assertEqual(r["prompt"], 50.0)

    def test_missing_prev_or_bad_dt(self):
        self.assertIsNone(monitor.rates(None, totals(), 1.0))
        self.assertIsNone(monitor.rates(totals(), totals(), 0.0))
        self.assertIsNone(monitor.rates(totals(), totals(), -1.0))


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


class SparklineTest(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(monitor.sparkline([]), "--")

    def test_all_zero_is_flat(self):
        self.assertEqual(monitor.sparkline([0, 0, 0]), "▁▁▁")

    def test_scales_to_max(self):
        # The max maps to the top glyph; half of it lands two steps down.
        self.assertEqual(monitor.sparkline([0, 5, 10]), "▁▃▇")


class RenderTest(unittest.TestCase):
    def test_single_sample_has_no_rate(self):
        lines = monitor.render([(0.0, snapshot())])
        self.assertIn("out  --  prompt  --  --", lines)
        self.assertTrue(any("Qwen3.8-27B" in line and "slots 0/2" in line for line in lines))

    def test_header_and_kv(self):
        lines = monitor.render([(0.0, snapshot(kv_usage=0.25))])
        self.assertTrue(any("slots 0/2" in line and "KV 25%" in line for line in lines))

    def test_missing_kv_is_dash(self):
        lines = monitor.render([(0.0, snapshot(kv_usage=None))])
        self.assertTrue(any("KV --" in line for line in lines))

    def test_rate_and_slot_rows(self):
        # The slot's 20 new tokens are the whole server's 20 new generation tokens.
        s1 = snapshot(running=1, slot_rows=[slot_row(0, pos=10, max_pos=100, tokens=10, seq=7)],
                      totals_=totals(prompt=100, gen=100))
        s2 = snapshot(running=1, slot_rows=[slot_row(0, pos=20, max_pos=100, tokens=30, seq=7)],
                      totals_=totals(prompt=100, gen=120))
        lines = monitor.render([(0.0, s1), (1.0, s2)])
        # 20 tokens in 1s -> 20 t/s
        self.assertTrue(any(line.startswith("out  20.0 t/s") and "prompt  0.0 t/s" in line for line in lines))
        self.assertTrue(any("card 0" in line and "decoding" in line and "ctx 20/100 (20%)" in line
                            for line in lines))
        self.assertTrue(any("tokens 30" in line and "20.0 t/s" in line for line in lines))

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
        self.assertTrue(any("#5" in line and "length" in line and "prompt 12" in line for line in lines))
        self.assertTrue(any("length 1" in line for line in lines))
        self.assertTrue(any("prefix hit 40.0%" in line and "spec accept 40.0%" in line for line in lines))

    def test_no_ansi_codes(self):
        snap = snapshot(recent=[{"seq": 1, "slot": 0, "reason": "stop", "prompt_tokens": 1,
                                 "completion_tokens": 2, "cached_tokens": 0, "first_s": 0.0,
                                 "decode_s": 0.0, "gen_tps": 0.0, "spec_drafted": 0, "spec_accepted": 0}])
        for line in monitor.render([(0.0, snap)]):
            self.assertNotIn("\033", line)


if __name__ == "__main__":
    unittest.main()