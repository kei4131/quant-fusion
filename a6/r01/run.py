"""Three episodes, offline rule or loopback-only local inference. No account API."""

from protocol import (
    CFG,
    HERE,
    A6,
    WS,
    EXT,
    dump,
    digest,
    manifest,
    filehash,
    old,
    load,
    history,
    messages,
    parse,
    apply,
)
from engine import book, advance, require, economics
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import os, sys, json, argparse, time
from copy import deepcopy
import httpx


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        f.write(dump(obj))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def locked():
    actual = manifest()
    require(read(HERE / "freeze.json") == actual, "source or config drift")
    return digest(dump(actual))


def rpc(route, **obj):
    with httpx.Client(trust_env=False, timeout=480, follow_redirects=False) as client:
        r = client.post("http://127.0.0.1:18090/" + route, json=obj)
        if route == "v1/chat/completions":
            try:
                return (
                    r.json()
                    if r.is_success
                    else dict(http_status=r.status_code, raw_body=r.text)
                )
            except ValueError:
                return dict(http_status=r.status_code, raw_body=r.text)
        r.raise_for_status()
        return r.json()


def local(msg, seed):
    prompt = rpc("apply-template", messages=msg)["prompt"]
    n = len(
        rpc("tokenize", content=prompt, add_special=True, parse_special=True)["tokens"]
    )
    require(n + CFG["output"] + 64 <= CFG["context"], "context overflow")
    result = rpc(
        "v1/chat/completions",
        model="local",
        messages=msg,
        seed=seed,
        max_tokens=CFG["output"],
        temperature=CFG["temperature"],
        cache_prompt=True,
    )
    return dict(response=result, input_tokens=n, template_hash=digest(prompt))


def ask(folder, s, phase, x, cards, fn):
    msg = messages(x, s, phase, cards)
    num = s["calls"]
    seed = CFG["seed"] + num
    rec = dict(
        ms=s["time"],
        phase=phase,
        seed=seed,
        index=num,
        messages=msg,
        hash=digest(dump(msg)),
        binding=s["binding"],
    )
    path = folder / "calls" / f"{num:04}.json"
    if path.exists():
        prev = read(path)
        require(prev["request"] == rec, "journal drift")
        if "answer" in prev:
            answer = prev["answer"]
        else:
            raise RuntimeError("unresolved inference in journal; see LOCAL_HANDOFF")
    else:
        write(path, dict(request=rec))
        answer = fn(msg, seed)
        write(path, dict(request=rec, answer=answer))
    s["calls"] += 1
    report = dict(request=rec, answer=answer)
    try:
        payload = answer["response"]
        if isinstance(payload, dict) and "http_status" in payload:
            raise RuntimeError("server response failure saved in journal")
        choice = payload["choices"][0]
        require(choice["finish_reason"] == "stop", "nonstop or truncated")
        nt = payload.get("usage", {}).get("prompt_tokens")
        require(
            type(nt) == int and abs(nt - answer["input_tokens"]) <= 8,
            "prompt truncation or tokenizer drift",
        )
        obj = parse(choice["message"]["content"], phase, float(x.atr.iat[-1]))
        report["parsed"] = obj
    except (ValueError, OverflowError, KeyError, TypeError, IndexError) as exc:
        report["error"] = str(exc)
        obj = None
    write(path, report)
    return obj, report.get("error")


def initial(spec, binding):
    return dict(
        id=spec["episode_id"],
        start=spec["start_time"] * 1000,
        time=spec["start_time"] * 1000,
        binding=binding,
        book=book(),
        step=0,
        calls=0,
        skip=0,
        rezones=0,
        engaged=False,
        cycle="",
        plan=None,
        ledger={},
        turns=[],
        bars=[],
        errors=0,
        status="running",
    )


def tick(s, folder, data, cards, fn):
    m, h, f = data
    b = s["book"]
    t = s["time"]
    if s["plan"] is None:
        phase = "plan"
    else:
        i = int(m.time.searchsorted(t // 1000))
        row = m.iloc[i]
        require(int(row.time) * 1000 == t, "clock")
        r = dict(
            time=t // 1000,
            **{k: float(row[k]) for k in ("open", "high", "low", "close")},
        )
        fees = [
            (int(w.calc_time), float(w.last_funding_rate), float(m.close.iat[i - 1]))
            for w in f.iloc[
                f.calc_time.searchsorted(t) : f.calc_time.searchsorted(t + 900000)
            ].itertuples()
        ]
        s["step"] += 1
        start = len(b["events"])
        s["ledger"] = advance(b, r, fees, final=s["step"] >= CFG["max_bars"])
        s["time"] = t = t + 900000
        s["bars"].append(
            dict(end=t, ledger=s["ledger"], settlements=[list(fee) for fee in fees])
        )
        if b["done"]:
            s["status"] = "closed" if s["ledger"]["initial_risk"] else "no_trade"
            return
        if any(e["event"] == "entry" for e in b["events"][start:]):
            return
        plan = s["plan"]
        atr = s["zone_atr"]
        if not s["engaged"]:
            s["engaged"] = any(
                row.low <= plan[k] + 0.75 * atr and row.high >= plan[k] - 0.75 * atr
                for k in ("upper", "lower")
            )
        if (
            not b["order"]
            and not b["pos"]
            and (
                row.close > plan["upper"] + 2 * atr
                or row.close < plan["lower"] - 2 * atr
            )
        ):
            if s["rezones"] >= CFG["max_rezone"]:
                s["status"] = "no_trade"
                return
            s["rezones"] += 1
            s["engaged"] = False
            phase = "plan"
        elif not s["engaged"]:
            return
        else:
            phase = "manage" if b["pos"] else "decide"
    x, y = history(m, h, t // 1000)
    atr = float(x.atr.iat[-1])
    if fn is None:
        rule = old.ValidRuleDecider("breakout")
        z = (
            rule.plan(x.tail(200))
            if phase == "plan"
            else rule.decide(
                x.tail(100), SimpleNamespace(position=b["pos"], pending=b["order"])
            )
        )
        obj = asdict(z)
        err = None
    else:
        obj, err = ask(folder, s, phase, x, cards, fn)
    turn = dict(
        phase=phase,
        ms=t,
        h1_end=(int(y.time.iat[-1]) + 3600) * 1000,
        flow_end=t,
        parsed=obj,
        error=err,
    )
    s["turns"].append(turn)
    if obj is None:
        s["errors"] += 1
        if phase == "plan":
            s["status"] = "invalid_plan"
        else:
            turn["effect"] = "invalid_no_action"
        return
    if phase == "plan":
        if obj["skip"]:
            s["skip"] += 1
            if s["skip"] > CFG["max_skip"]:
                s["status"] = "no_trade"
                return
            s["time"] += obj["skip"] * 900000
            s["plan"] = None
            b["last"] = s["time"]
        else:
            s.update(plan=deepcopy(obj), zone_atr=atr, cycle=obj["cycle"])
        return
    before = deepcopy(b) if obj["action"] != "hold" else None
    try:
        apply(b, obj, t, x.iloc[-1], str(t), CFG["max_bars"] - s["step"])
    except ValueError as exc:
        turn["error"] = str(exc)
        turn["effect"] = "rejected"
        s["errors"] += 1
        return
    turn["effect"] = "accepted"
    if before is not None:
        s["reviews"].append(dict(at=t, decision=obj, before=before, after=deepcopy(b)))
    s["cycle"] = obj["cycle"] or s["cycle"]
    s["plan"]["cycle"] = s["cycle"]
    if obj["lower"] > 0 and obj["upper"] - obj["lower"] >= 3 * s["zone_atr"]:
        s["plan"].update(upper=obj["upper"], lower=obj["lower"])


def seal(s):
    return dict(state=s, sha256=digest(dump(s)))


def episode(folder, spec, data, binding, cards, fn=None, stop_after=None):
    path = folder / "checkpoint.json"
    if path.exists():
        obj = read(path)
        s = obj["state"]
        require(
            obj == seal(s)
            and s["binding"] == binding
            and s["id"] == spec["episode_id"]
            and s["prior_cards"] == cards,
            "checkpoint drift",
        )
        require(len(s["journal"]) == s["calls"], "call count")
        for i, value in enumerate(s["journal"]):
            require(
                filehash(folder / "calls" / f"{i:04}.json") == value, "response drift"
            )
    else:
        require(not (folder / "calls").exists(), "calls without checkpoint")
        s = initial(spec, binding)
        s.update(prior_cards=cards, journal=[], reviews=[])
        write(path, seal(s))
    while s["status"] == "running":
        if (folder.parent / "STOP").exists() or s["step"] == stop_after:
            break
        tick(s, folder, data, cards, fn)
        if s["calls"] > len(s["journal"]):
            s["journal"].append(filehash(folder / "calls" / f"{s['calls']-1:04}.json"))
        write(path, seal(s))
    return s


def cards_for(s, data):
    # Retrospective CREDITS use only bars through this episode, never influence this episode.
    if s["status"] not in ("closed", "no_trade") or s["errors"]:
        return []
    m, h, f = data

    def passive(original, t):
        b = deepcopy(original)
        if not b["pos"] and not b["order"]:
            return 0.0
        for ts in range(t, s["time"], 900000):
            i = int(m.time.searchsorted(ts // 1000))
            row = m.iloc[i]
            bar = dict(
                time=ts // 1000,
                **{k: float(row[k]) for k in ("open", "high", "low", "close")},
            )
            fees = [
                (
                    int(w.calc_time),
                    float(w.last_funding_rate),
                    float(m.close.iat[i - 1]),
                )
                for w in f.iloc[
                    f.calc_time.searchsorted(ts) : f.calc_time.searchsorted(ts + 900000)
                ].itertuples()
            ]
            ledger = advance(b, bar, fees, final=ts + 900000 >= s["time"])
            if b["done"]:
                break
        return ledger["5"]["R"] or 0.0

    cards = []
    for review in s["reviews"]:
        t = review["at"]
        if t >= s["time"]:
            continue
        z = review["decision"]
        act = passive(review["after"], t)
        hold = passive(review["before"], t)
        prior = review["before"]["pos"] or review["before"]["order"] or {}
        cards.append(
            dict(
                episode=s["id"],
                cycle=z["cycle"],
                side=z["side"] or prior.get("side", ""),
                action=z["action"],
                end=s["time"],
                reason=z["reason"][:140],
                action_R=act,
                hold_R=hold,
                delta_R=act - hold,
            )
        )
    return cards


def versions():
    from importlib.metadata import version

    return dict(
        python=sys.version.split()[0],
        **{k: version(k) for k in ("pandas", "numpy", "httpx", "pyarrow")},
    )


def perform(arm, cloud=False):
    require(not cloud or arm == "rule", "cloud restriction")
    stamp = locked()
    m, h, f, hashes = load(WS / "cache/perp", cloud)
    binding = dict(
        freeze=stamp, data=hashes, arm=arm, cloud=cloud, dependencies=versions()
    )
    if arm == "ai":
        require((WS / "cache/a6_runs").is_dir(), "missing A6 cache")
        # Read-only identity preflight, performed before any generation.
        with httpx.Client(trust_env=False, timeout=20) as client:
            props = client.get("http://127.0.0.1:18090/props").raise_for_status().json()
        require(
            props["default_generation_settings"]["n_ctx"] == CFG["context"],
            "wrong context",
        )
        require(
            Path(props["model_path"]).resolve()
            == (WS / "models" / CFG["model"]).resolve(),
            "wrong model",
        )
        binding.update(
            gguf=filehash(WS / "models" / CFG["model"]),
            server=filehash(WS / "tools/llama/llama-server.exe"),
        )
        for spec in CFG["samples"]:
            for hist in (WS / "cache/a6_runs").glob(
                "v0_qwen*/episodes/" + spec["episode_id"] + ".json"
            ):
                raise ValueError("unexpected prior AI overlap " + str(hist))
    root = WS / "cache/a6_r01" / ("cloud_rule_" + stamp[:12] if cloud else arm)
    root.mkdir(parents=True, exist_ok=True)
    results = root / "register.json"
    reg = {e["episode_id"]: dict(status="unstarted") for e in CFG["samples"]}
    if results.exists():
        reg = read(results)
    write(results, reg)
    cards = []
    for spec in CFG["samples"]:
        key = spec["episode_id"]
        folder = root / key
        require(int(m.time.iat[spec["start_index"]]) == spec["start_time"], "schedule")
        try:
            if reg[key]["status"] not in ("unstarted", "interrupted"):
                require((folder / "checkpoint.json").exists(), "missing checkpoint")
            s = episode(
                folder, spec, (m, h, f), binding, cards, local if arm == "ai" else None
            )
        except (Exception, KeyboardInterrupt) as exc:
            reg[key] = dict(status="interrupted", reason=repr(exc))
            write(results, reg)
            raise
        reg[key] = dict(
            status=s["status"],
            calls=s["calls"],
            errors=s["errors"],
            bars=s["step"],
            ledger=s["ledger"],
            ambiguities=len(s["book"]["ambiguity"]),
            economic_ambiguities=sum(x["economic"] for x in s["book"]["ambiguity"]),
        )
        write(results, reg)
        if s["status"] == "running":
            break
        cards += cards_for(s, (m, h, f))
        write(root / "cards.json", cards)
        print(key, reg[key]["status"], s["calls"], s["errors"])
    return dict(binding=binding, episodes=reg)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "rule", "ai", "cloud_rule"])
    mode = p.parse_args().mode
    if mode == "check":
        print(locked(), versions())
        print(load(WS / "cache/perp")[3])
        for path in [WS / "models" / CFG["model"], WS / "tools/llama/llama-server.exe"]:
            print(path.name, filehash(path))
    elif mode == "cloud_rule":
        write(HERE / "results/cloud_rule.json", perform("rule", True))
    else:
        perform(mode)
