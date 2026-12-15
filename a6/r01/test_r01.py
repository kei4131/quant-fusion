"""Synthetic deterministic probes including executable legacy regressions."""

from types import SimpleNamespace
import unittest, tempfile, io, contextlib
from unittest.mock import patch
from pathlib import Path
from engine import *
import run as R
from protocol import *
from patches import self_engine_v2 as v2
from sim import engine as v0, rules
import audit_v1


def bar(o=100, h=101, l=99, c=100, i=0):
    return dict(time=i * 900, open=o, high=h, low=l, close=c)


def args(side="buy", kind="limit", e=100):
    d = direction(side)
    return dict(
        side=side, kind=kind, entry=e, sl=e - d * 4, tp1=e + d * 5, tp2=e + d * 10
    )


def new(side="buy", kind="limit", e=100, ref=100, ttl=80):
    b = book()
    command(b, "place", 0, ref, "a", ttl=ttl, **args(side, kind, e))
    return b


def ledger_events(b):
    return [(e["event"], e.get("px")) for e in b["events"] if "px" in e]


def synthetic():
    t = np.arange(420) * 900
    m = pd.DataFrame(
        dict(
            time=t,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            tick_volume=100.0,
            taker_buy_volume=51.0,
            atr=1.0,
            ema20=100.0,
        )
    )
    m.loc[325, "high"] = 111.0
    h = m.iloc[::4].copy()
    f = pd.DataFrame(dict(calc_time=[322 * 900000], last_funding_rate=[0.001]))
    return m, h, f


spec = dict(episode_id="synthetic", start_time=320 * 900)
plan = dict(cycle="震荡区间", upper=101.5, lower=98.5, reason="case", skip=0)
idle = dict(
    action="hold",
    side="",
    entry=0,
    sl=0,
    tp1=0,
    tp2=0,
    upper=102,
    lower=98,
    cycle="下跌通道",
    reason="case",
    flow_effect="none",
)


def response(x):
    return dict(
        input_tokens=20,
        response=dict(
            usage=dict(prompt_tokens=20),
            choices=[dict(finish_reason="stop", message=dict(content=dump(x)))],
        ),
    )


def fake(msg, seed):
    if seed == 4131:
        return response(plan)
    if seed == 4132:
        return response(
            dict(
                idle,
                action="place_limit",
                side="buy",
                entry=100,
                sl=96,
                tp1=105,
                tp2=110,
            )
        )
    return response(idle)


class Orders(unittest.TestCase):
    def test_market(self):
        for side in ("buy", "sell"):
            b = new(side, "market")
            advance(b, bar(101, 102))
            self.assertEqual(b["pos"]["filled"], 101)

    def test_passive(self):
        for side in ("buy", "sell"):
            e = 100 - 2 * direction(side)
            b = new(side, e=e)
            advance(b, bar())
            self.assertIsNone(b["pos"])
            advance(b, bar(100, 103, 97, 100, 1))
            self.assertEqual(b["pos"]["filled"], e)

    def test_marketable(self):
        for side in ("buy", "sell"):
            d = direction(side)
            b = new(side, e=100 + d)
            self.assertTrue(b["order"]["marketable"])
            advance(b, bar())
            self.assertEqual(b["pos"]["filled"], 100)
            c = new(side, e=100 + d)
            advance(c, bar(*([100 + d * 2] * 4)))
            self.assertIsNone(c["pos"])

    def test_stops(self):
        for side in ("buy", "sell"):
            d = direction(side)
            with self.assertRaises(ValueError):
                new(side, "stop", 100 - d)
            b = new(side, "stop", 100 + d)
            advance(b, bar(*([100 + d * 3] * 4)))
            self.assertEqual(b["pos"]["filled"], 100 + 3 * d)

    def test_replace_atomic(self):
        b = new("buy", "stop", 102)
        orig = deepcopy(b)
        for kw in [
            args("buy", "stop", 99),
            args("sell", "stop", 98),
            dict(args("buy", "stop", 101), tp2=0),
            args("buy", "stop", 102),
        ]:
            with self.assertRaises(ValueError):
                command(b, "replace", 0, 100, "b", **kw)
            self.assertEqual(b, orig)
        command(b, "replace", 0, 100, "b", **args("buy", "stop", 101))
        self.assertEqual(b["order"]["entry"], 101)

    def test_cancel_expiry_duplicate(self):
        b = new(e=98, ttl=1)
        with self.assertRaises(ValueError):
            command(b, "place", 0, 100, "b", **args())
        with self.assertRaises(ValueError):
            command(b, "cancel", 0, 100, "a")
        command(b, "cancel", 0, 100, "c")
        advance(b, bar())
        self.assertIsNone(b["order"])
        b = new(e=98, ttl=1)
        advance(b, bar())
        advance(b, bar(l=95, i=1))
        self.assertEqual(b["events"][-1]["event"], "expire")

    def test_price_validation(self):
        for x in (0, -1, float("inf"), float("nan"), False):
            with self.assertRaises(ValueError):
                place(**dict(args(), tp1=x), ref=100, t=0, ttl=1)

    def test_gap_stop(self):
        for side in ("buy", "sell"):
            b = new(side)
            advance(b, bar())
            x = 100 - direction(side) * 9
            a = advance(b, bar(x, x, x, x, 1))
            self.assertAlmostEqual(a["gross_R"], -2.25)

    def test_gap_profit(self):
        for side in ("buy", "sell"):
            b = new(side)
            advance(b, bar())
            x = 100 + direction(side) * 13
            a = advance(b, bar(x, 114, 86, 101, 1))
            self.assertEqual(a["gross"], 13)

    def test_limit_gap_beyond_sl(self):
        b = new(e=99)
        r = advance(b, bar(90, 100, 88, 90))
        self.assertEqual(r["gross"], 0)
        self.assertLess(r["5"]["net"], 0)
        self.assertEqual(r["initial_risk"], 4)

    def test_tp_equal(self):
        b = new()
        b["order"]["tp2"] = 105
        self.assertEqual(advance(b, bar(h=105))["gross"], 5)

    def test_partial_lock(self):
        b = new()
        r = advance(b, bar(100, 106, 99, 104))
        self.assertEqual(
            (r["remaining"], r["realized"], r["unrealized"], r["stop_risk"]),
            (0.5, 2.5, 2, 2),
        )
        for kw in [dict(tp1=106), dict(sl=100), dict(tp2=109)]:
            with self.assertRaises(ValueError):
                command(b, "modify", 900000, 104, "m", **kw)
        command(b, "modify", 900000, 104, "m", tp2=112)
        z = advance(b, bar(104, 113, 102, 110, 1))
        self.assertEqual(z["gross_R"], 8.5 / 4)
        self.assertEqual(z["remaining"], 0)

    def test_same_bar(self):
        b = new()
        r = advance(b, bar(100, 112, 95, 105))
        self.assertEqual(r["gross_R"], -1)
        self.assertTrue(b["ambiguity"][0]["economic"])
        self.assertEqual(b["ambiguity"][0]["alternative"][-1]["event"], "tp2")

    def test_entry_after_low(self):
        b = new("buy", "stop", 102)
        advance(b, bar(100, 108, 95, 105))
        self.assertEqual(b["pos"]["qty"], 0.5)
        self.assertEqual(b["ambiguity"][0]["alternative"][-1]["event"], "sl")

    def test_funding_sign_quantity(self):
        for side in ("buy", "sell"):
            d = direction(side)
            b = new(side)
            r = advance(
                b,
                bar(100, 106 if d > 0 else 101, 94 if d < 0 else 99, 100),
                [(0, 0.02, 99), (1, 0.001, 99), (899999, 0.002, 101)],
            )
            self.assertAlmostEqual(r["funding"], -d * 0.2)
            self.assertEqual(
                [e["qty"] for e in b["events"] if e["event"] == "funding"], [1, 0.5]
            )

    def test_funding_boundary(self):
        b = new()
        advance(b, bar())
        r = advance(
            b, bar(92, 93, 91, 92, 1), [(900000, -0.01, 100), (900001, 0.01, 100)]
        )
        self.assertEqual(r["funding"], 1.0)

    def test_cost_recompute(self):
        b = new()
        r = advance(b, bar(100, 106, 99, 104), [(1, 0.001, 100)], True)
        self.assertEqual(economics(b, 104), r)
        for bp in (0, 5, 12):
            self.assertAlmostEqual(r[str(bp)]["net"], 4.5 - 0.1 - 204.5 * bp / 1e4)
        b["events"][-1]["qty"] = 1
        with self.assertRaises(ValueError):
            economics(b, 104)

    def test_duplicate_bar(self):
        b = new()
        advance(b, bar())
        with self.assertRaises(ValueError):
            advance(b, bar())

    def test_bad_flow_clock(self):
        with self.assertRaises(ValueError):
            advance(new(), bar(), [(900000, 0.01, 100)])

    def test_fixed_r_gap(self):
        b = new(kind="stop", e=101)
        z = advance(b, bar(104, 105, 97, 100))
        self.assertEqual(
            (z["initial_risk"], z["actual_entry_risk"], z["gross_R"]), (4, 7, -1.75)
        )


class Legacy(unittest.TestCase):
    def test_v0_outside(self):
        o = v0.Order("limit", "buy", 103, 99, 108, 113)
        self.assertTrue(v0._fill_pending(o, bar()))
        self.assertGreater(o.entry, bar()["high"])
        b = new(e=103)
        advance(b, bar())
        self.assertEqual(ledger_events(b)[0], ("entry", 100))

    def test_v2_prior_high(self):
        o = v0.Order("limit", "sell", 102, 106, 97, 92)
        p = v0.Position("sell", 102, 106, 97, 92, initial_risk=4)
        r = bar(100, 103, 91, 100)
        self.assertTrue(v2.entry_bar_exit_v2(p, o, r, 0, tp1_time_box=[])[0])
        b = new("sell", e=102)
        advance(b, r)
        self.assertEqual(b["pos"]["qty"], 1)
        self.assertTrue(b["ambiguity"][0]["economic"])

    def test_v2_gap_profit(self):
        p = v0.Position("buy", 100, 96, 105, 110, initial_risk=4)
        self.assertEqual(
            v2.exit_hit_v2(p, bar(113, 114, 90, 91), 0, tp1_time_box=[])[2], "止损"
        )
        b = new()
        advance(b, bar())
        self.assertEqual(advance(b, bar(113, 114, 90, 91, 1))["gross"], 13)

    def test_v2_late_funding(self):
        self.assertEqual(
            v2.compute_funding_pnl_frac(
                "buy", 0, 900, None, np.array([900]), np.array([0.01])
            )[1],
            1,
        )
        b = new()
        z = advance(b, bar(l=95), [(899999, 0.01, 100)])
        self.assertEqual(z["funding"], 0)

    def test_v2_review_order(self):
        class Rule:
            def plan(self, x):
                return v0.ZonePlan("上涨通道", 101, 97)

            def decide(self, x, s):
                return v0.BarDecision("place_limit", "buy", 100, 96, 105, 110)

        m, _, _ = synthetic()
        ep, meta = v2.run_episode_v2(
            m,
            Rule(),
            "test",
            320,
            fund_times=np.array([322 * 900]),
            fund_rates=np.array([0.01]),
        )
        cf = next(
            z["extra"]["counterfactual"]
            for z in ep.steps
            if "counterfactual" in z.get("extra", {})
        )
        self.assertNotAlmostEqual(cf["action_R"], ep.result_R)

    def test_passive_gap(self):
        st = v0.EpisodeState(pending=v0.Order("limit", "buy", 99, 95, 104, 109))
        r = bar(90, 92, 88, 91)
        self.assertEqual(v2.EpisodeRunnerV2(None, "gap")._passive_R(st, [r]), -1)
        self.assertAlmostEqual(advance(new(e=99), r)["5"]["R"], -0.09 / 4)

    def test_legacy_rezone_clock(self):
        m, h, f = synthetic()
        seen = []
        dec = SimpleNamespace(
            plan=lambda x: seen.append(x.time.iat[-1])
            or v0.ZonePlan("上涨通道", 101, 97)
        )
        v0._rezone(m, dec, 320, 1.0)
        self.assertEqual(seen, [319 * 900])
        self.assertEqual(history(m, h, 321 * 900)[0].time.iat[-1], 320 * 900)

    def test_old_overwrite(self):
        s = v0.EpisodeState()
        for e in (100, 101):
            v0._apply_decision(v0.BarDecision("place_limit", "buy", e, 96, 106, 109), s)
        self.assertEqual(s.pending.entry, 101)
        with self.assertRaises(ValueError):
            command(new(), "place", 0, 100, "b", **args(e=101))

    def test_old_negative_stop(self):
        self.assertLess(rules.enforce("buy", 1, -1, 3, 4)[0], 0)
        with self.assertRaises(ValueError):
            place("limit", "buy", 1, -1, 3, 4, 1, 0, 1)

    def test_old_locked_modify(self):
        s = v0.EpisodeState(position=v0.Position("buy", 100, 96, 105, 110))
        v0._apply_decision(v0.BarDecision("modify", sl=98), s)
        self.assertEqual(s.position.sl, 96)

    def test_v1_extra_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "x/episodes"
            folder.mkdir(parents=True)
            ep = dict(
                episode_id="x",
                steps=[
                    dict(
                        bar_index=1,
                        bar=[100, 101, 99, 100],
                        decision=dict(action="place_limit", **args()),
                    )
                ],
            )
            R.write(folder / "x.json", ep)
            m = pd.DataFrame([bar(i=i) for i in range(4)])
            f = pd.DataFrame(dict(time=[0], last_funding_rate=[0.0]))
            with patch.multiple(
                audit_v1, RUNS_DIR=root, RESULTS_DIR=root
            ), patch.object(
                pd, "read_parquet", side_effect=[m, f]
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                z = audit_v1.audit_v0_arm("x")
            self.assertTrue(z.v1_traded.iat[0])
            b = new(e=98)
            advance(b, bar(l=99), final=True)
            self.assertTrue(b["done"])
            self.assertFalse(ledger_events(b))


class Loop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = synthetic()

    def simulate(self, folder="a", fn=fake, **kw):
        return R.episode(
            self.root / folder, spec, self.data, {"version": 1}, [], fn, **kw
        )

    def test_terminal_bar_no_new_order(self):
        with patch.dict(CFG, max_bars=1):
            s = self.simulate()
        self.assertEqual((s["calls"], s["status"], s["step"]), (1, "no_trade", 1))
        self.assertFalse(s["book"]["events"])

    def test_relative_index(self):
        s = self.simulate(stop_after=1)
        for i in range(2):
            txt = R.read(self.root / f"a/calls/{i:04}.json")["request"]["messages"][1][
                "content"
            ]
            self.assertEqual(txt.splitlines()[-1].split()[0], "0")

    def test_pending_resume(self):
        a = self.simulate(stop_after=1)
        self.assertTrue(a["book"]["order"])
        self.assertEqual(self.simulate(), self.simulate("b"))

    def test_manage_after_partial(self):
        self.data[0].loc[322, "high"] = 106.0
        self.simulate(stop_after=3)
        z = R.read(self.root / "a/calls/0002.json")
        self.assertEqual(z["request"]["phase"], "manage")
        self.assertIn('"qty":0.5', z["request"]["messages"][1]["content"])
        self.assertNotIn("至少等于 tp1", z["request"]["messages"][0]["content"])

    def test_json(self):
        self.assertEqual(parse(dump(idle), "decide", 1), idle)
        for bad in [
            "{}",
            "[]",
            '{"a":1,"a":2}',
            '{"side":NaN}',
            dump(dict(idle, cycle="M15")),
            dump(dict(idle, entry=2)),
            dump(dict(idle, tp1=True)),
            dump(dict(idle, action="close")),
            dump(idle) + "text",
        ]:
            with self.assertRaises(ValueError):
                parse(bad, "decide", 1)

    def test_tp2(self):
        for side in ("buy", "sell"):
            z = dict(idle, **args(side))
            z.pop("kind")
            z.update(action="place_limit")
            apply(
                book(),
                parse(dump(z), "decide", 1),
                0,
                SimpleNamespace(close=100, atr=1),
                "x",
                1,
            )
            with self.assertRaises(ValueError):
                parse(dump(dict(z, tp2=0)), "decide", 1)

    def test_model_invalid_plan(self):
        s = self.simulate(fn=lambda m, n: response({}))
        self.assertEqual((s["status"], s["calls"], s["errors"]), ("invalid_plan", 1, 1))

    def test_invalid_turn(self):
        def broken(msg, n):
            if n == 4132:
                r = fake(msg, n)
                r["response"]["choices"][0]["finish_reason"] = "length"
                return r
            return fake(msg, n)

        s = self.simulate(fn=broken, stop_after=2)
        self.assertEqual(s["turns"][1]["effect"], "invalid_no_action")
        self.assertIsNone(s["book"]["order"])

    def test_cards_mature(self):
        rows = [dict(end=i, cycle="上涨通道", delta_R=1) for i in range(10)]
        self.assertEqual([z["end"] for z in cards_at(rows, 6, "上涨通道")], [4, 5])
        self.assertFalse(cards_at(rows, 6, "下跌通道"))

    def test_clock(self):
        m, h, _ = self.data
        cut = 321 * 900
        x, y = history(m, h, cut)
        self.assertEqual(x.time.iat[-1], 320 * 900)
        self.assertEqual(y.time.iat[-1], 316 * 900)
        a = messages(x, {}, "plan", [])
        m.loc[m.time >= cut, "high"] = 100000
        h.loc[h.time + 3600 > cut, "high"] = 200000
        self.assertEqual(a, messages(history(m, h, cut)[0], {}, "plan", []))
        with self.assertRaises(ValueError):
            D.h1_closed_before(cut + 3600)

    def test_flow_future(self):
        x, y = history(*self.data[:2], 320 * 900)
        with patch.object(
            tradeflow, "features", return_value=dict(available=True, as_of=321 * 900)
        ):
            with self.assertRaises(ValueError):
                messages(x, {}, "plan", [])

    def test_real_state_feedback(self):
        s = self.simulate()
        self.assertEqual(s["status"], "closed")
        self.assertLess(s["ledger"]["funding"], 0)
        msg = R.read(self.root / "a/calls/0002.json")["request"]["messages"][1][
            "content"
        ]
        self.assertIn('"filled":100', msg)
        self.assertNotIn('"submitted"', msg)
        cards = R.cards_for(s, self.data)
        self.assertAlmostEqual(cards[0]["delta_R"], s["ledger"]["5"]["R"])

    def test_resume_mid_position(self):
        original = self.simulate()
        partial = self.simulate("b", stop_after=3)
        self.assertIsNotNone(partial["book"]["pos"])
        self.assertEqual(original, self.simulate("b"))
        self.assertEqual(original, self.simulate("b", fn=lambda *a: self.fail("reran")))

    def test_interrupted_journal(self):
        def crash(*args):
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            self.simulate(fn=crash)
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            self.simulate()

    def test_reuse_answer(self):
        with patch.object(R, "tick", wraps=R.tick) as step:

            def crash(*args):
                step._mock_wraps(*args)
                raise KeyboardInterrupt

            step.side_effect = crash
            with self.assertRaises(KeyboardInterrupt):
                self.simulate()

        def resumed(m, n):
            self.assertNotEqual(n, 4131)
            return fake(m, n)

        self.assertEqual(self.simulate(fn=resumed), self.simulate("b"))

    def test_drift(self):
        self.simulate(stop_after=2)
        p = self.root / "a/checkpoint.json"
        x = R.read(p)
        x["state"]["time"] += 900000
        R.write(p, x)
        with self.assertRaises(ValueError):
            self.simulate()

    def test_log_mutation(self):
        self.simulate(stop_after=2)
        R.write(self.root / "a/calls/0000.json", {})
        with self.assertRaises(ValueError):
            self.simulate()

    def test_binding(self):
        self.simulate(stop_after=2)
        with self.assertRaises(ValueError):
            R.episode(self.root / "a", spec, self.data, {"version": 2}, [], fake)

    def test_prompt_lock(self):
        self.assertEqual(R.locked(), digest(dump(manifest())))
        with patch.object(R, "manifest", return_value={}):
            with self.assertRaises(ValueError):
                R.locked()

    def test_context(self):
        with patch.object(
            R, "rpc", side_effect=[dict(prompt="x"), dict(tokens=[0] * 24500)]
        ) as calls:
            with self.assertRaises(ValueError):
                R.local([], 3)
            self.assertEqual(calls.call_count, 2)

    def test_skip(self):
        s = self.simulate(fn=lambda *a: response(dict(plan, skip=5)))
        self.assertEqual(s["status"], "no_trade")
        self.assertEqual(s["calls"], 6)

    def test_stop(self):
        (self.root / "STOP").touch()
        s = self.simulate()
        self.assertEqual((s["status"], s["calls"]), ("running", 0))

    def test_repeated_short_rule(self):
        s = self.simulate(fn=None)
        self.assertEqual(s, self.simulate("b", fn=None))

    def test_source(self):
        ids = {z["episode_id"] for z in CFG["samples"]}
        self.assertEqual(len(ids), 3)
        self.assertEqual(len({z["prior_regime"] for z in CFG["samples"]}), 3)
        import evidence

        for row in evidence.scan().values():
            self.assertFalse(ids.intersection(row["completed"]))

    def test_cash_verifier(self):
        import verify

        s = self.simulate()
        verify.check(s)
        s["ledger"]["5"]["net"] -= 0.01
        with self.assertRaises(ValueError):
            verify.check(s)
        verify.check(self.simulate("none", fn=lambda *a: response(dict(plan, skip=5))))
