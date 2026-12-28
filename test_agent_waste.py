import json
import os
import sqlite3
import tempfile
import unittest

import agent_waste as aw


def req(id, ts, read=0, w1h=0, w5=0, fresh=0, out=0, model="claude-opus-5-6", effort="high"):
    return aw.Request(id, ts, model, effort, fresh, read, w5, w1h, out)


def run(*reqs, sub=False, tool="T", **kw):
    return aw.analyze([aw.Session(tool, sub, False, list(reqs))], **kw)[tool]


class Core(unittest.TestCase):
    def test_cost(self):
        r = req(1, 0, read=1_000_000, w1h=100_000, w5=100_000, fresh=100_000, out=100_000)
        self.assertAlmostEqual(aw.cost(r, aw.rates(r)), .2 + .8 + .5 + .4 + 2)

    def test_long_context_tier(self):
        r = req(1, 0, fresh=300_000, out=100_000, model="gpt-6.3-astra")
        self.assertAlmostEqual(aw.cost(r, aw.rates(r)), .3 * 16 + .1 * 60)

    def test_idle_loss(self):
        t = run(req(1, 0, w1h=100_000), req(2, 3601, w1h=100_000))
        self.assertAlmostEqual(t["usd"]["idle"], .1 * (8 - .2))
        # 60k of the refill avoided, minus reading 100k and writing a 5k summary
        self.assertAlmostEqual(t["compact"], .06 * 8 - (.1 * .2 + .005 * 20))

    def test_five_minute_cache(self):
        self.assertEqual(run(req(1, 0, w5=100_000), req(2, 301, w5=100_000))["n"], {"idle": 1})
        self.assertEqual(run(req(1, 0, w5=100_000), req(2, 299, w5=100_000))["n"], {"wait": 1})
        self.assertEqual(run(req(1, 0, w5=100_000), req(2, 59, w5=100_000))["n"], {"other": 1})

    def test_switch(self):
        self.assertEqual(run(req(1, 0, w1h=100_000), req(2, 60, w1h=100_000, effort="low"))["n"], {"switch": 1})

    def test_no_loss_when_cache_hits_or_compacted(self):
        self.assertFalse(run(req(1, 0, w1h=100_000), req(2, 9999, read=100_000, w1h=500))["n"])
        self.assertFalse(run(req(1, 0, w1h=100_000), req(2, 9999, w1h=40_000))["n"])

    def test_long_context_and_subagent(self):
        self.assertAlmostEqual(run(req(1, 0, read=250_000))["usd"]["long"], .1 * .2)
        self.assertEqual(run(req(1, 0, read=250_000), req(2, 1, read=250_000), sub=True)["n"], {"subagent": 1})

    def test_fork_counted_once_in_original(self):
        a = aw.Session("T", False, False, [req(1, 0, w1h=1000)])
        b = aw.Session("T", False, True, [req(1, 0, w1h=1000), req(2, 5, read=1000)])
        self.assertEqual(aw.analyze([b, a])["T"]["requests"], 2)

    def test_unpriced_and_since(self):
        t = run(req(1, 0, fresh=10, model="secret"), req(2, 10, fresh=5, model="secret"), since=5)
        self.assertEqual((t["requests"], t["unpriced"], t["cost"]), (1, 5, 0))
        self.assertNotIn("secret", aw.report({"T": t}, 1, [], []))


class Readers(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = os.path.join(d.name, "log")

    def lines(self, *rows):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + '\n{"type":"assistant","half')

    def test_claude_merges_blocks(self):
        def row(out):
            return {"type": "assistant", "timestamp": "2026-12-01T00:00:00.000Z", "effort": "high", "message": {
                "id": "m", "model": "claude-opus-5-6", "usage": {
                    "input_tokens": 2, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 10,
                    "cache_creation": {"ephemeral_1h_input_tokens": 4}, "output_tokens": out}}}
        self.lines(row(1), row(9))
        (r,), = [s.requests for s in aw.read_claude(self.path)]
        self.assertEqual(r[4:], (2, 3, 6, 4, 9))

    def test_codex_repeats_and_overlap(self):
        def row(total):
            return {"type": "event_msg", "timestamp": "2026-12-01T00:00:00.000Z", "payload": {
                "type": "token_count", "info": {
                    "last_token_usage": {"input_tokens": 100, "cached_input_tokens": 80, "output_tokens": 7},
                    "total_token_usage": {"input_tokens": total}}}}
        self.lines({"type": "session_meta", "payload": {"source": {"subagent": "x"}}},
                   {"type": "turn_context", "payload": {"model": "gpt-6-sol", "effort": "low"}},
                   row(100), row(100), row(200))
        s, = aw.read_codex(self.path)
        self.assertTrue(s.is_subagent)
        self.assertEqual([r[2:] for r in s.requests], [("gpt-6-sol", "low", 20, 80, 0, 0, 7)] * 2)

    def test_opencode(self):
        db = sqlite3.connect(self.path)
        db.execute("create table session(id, parent_id)")
        db.execute("create table message(id, session_id, time_created, data)")
        db.execute("insert into session values('s', 'p')")
        ok = {"role": "assistant", "modelID": "k3", "tokens": {"input": 5, "output": 1, "reasoning": 2, "cache": {"read": 3, "write": 4}}}
        failed = {"role": "assistant", "modelID": "k3", "tokens": {"input": 0, "output": 0, "cache": {"read": 0, "write": 0}}}
        db.executemany("insert into message values(?,'s',2000,?)", [("a", json.dumps(ok)), ("b", json.dumps(failed))])
        db.commit()
        db.close()
        s, = aw.read_opencode(self.path)
        self.assertEqual((s.is_subagent, s.requests), (True, [aw.Request("a", 2.0, "k3", "", 5, 3, 4, 0, 3)]))

    def test_gemini(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"messages": [{"type": "user"}, {"id": "g", "timestamp": "2026-12-01T00:00:00Z", "model": "x",
                       "tokens": {"input": 10, "cached": 4, "output": 1, "thoughts": 2}}]}, f)
        s, = aw.read_gemini(self.path)
        self.assertEqual(s.requests[0][4:], (6, 4, 0, 0, 3))

    def test_bad_file_is_reported_without_its_path(self):
        self.lines()
        found, error = aw.load((aw.read_gemini, self.path))
        self.assertEqual((found, error), ([], "gemini: JSONDecodeError"))


if __name__ == "__main__":
    unittest.main()
