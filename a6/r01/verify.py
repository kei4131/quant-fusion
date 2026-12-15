"""Read-only independent cash-flow checks for completed local runs, including no fills."""

import sys, json, math
import run as r
from engine import require, direction


def check(s):
    b = s["book"]
    require(not b["pos"] and not b["order"], "unresolved inventory")
    q = cash = volume = funding = risk = 0.0
    prev = s["start"]
    for e in b["events"]:
        require(prev <= e["ms"] <= s["time"], "clock reversal")
        prev = e["ms"]
        if e["event"] == "funding":
            require(
                q == e["qty"] > 0 and direction(e["side"]) == d, "wrong funding size"
            )
            val = -d * q * e["rate"] * e["mark"]
            require(math.isclose(e["cash"], val), "funding")
            funding += val
        elif "px" in e:
            if e["event"] == "entry":
                require(not risk, "reentry")
                risk = e["r0"]
                d = direction(e["side"])
                change = e["qty"]
            else:
                change = -e["qty"]
            q += change
            require(q in (0.0, 0.5, 1.0), "inventory")
            volume += abs(change) * e["px"]
            cash -= d * change * e["px"]
    require(q == 0 and bool(risk) == (s["status"] == "closed"), "final position")
    if risk:
        for k in (0, 5, 12):
            a = s["ledger"][str(k)]
            target = cash + funding - volume * k / 10000
            require(
                math.isclose(a["net"], target, abs_tol=1e-8)
                and math.isclose(a["R"] * risk, target, abs_tol=1e-8),
                "cash reconciliation",
            )


def verify(root, arm):
    table = r.read(root / "register.json")
    freeze = r.locked()
    report = {}
    for spec in r.CFG["samples"]:
        key = spec["episode_id"]
        folder = root / key
        blob = r.read(folder / "checkpoint.json")
        s = blob["state"]
        require(
            r.seal(s) == blob
            and s["binding"]["freeze"] == freeze
            and s["binding"]["arm"] == arm
            and s["id"] == key,
            "wrong checkpoint",
        )
        require(
            s["status"] == table[key]["status"]
            and s["status"] in ("closed", "no_trade", "invalid_plan")
            and s["ledger"] == table[key]["ledger"],
            "incomplete",
        )
        require(
            len(s["journal"])
            == s["calls"]
            == len(list((folder / "calls").glob("*.json"))),
            "call sequence",
        )
        for i, sha in enumerate(s["journal"]):
            require(
                sha == r.filehash(folder / "calls" / f"{i:04}.json"),
                "response mismatch",
            )
        check(s)
        report[key] = [
            s["status"],
            s["calls"],
            s["errors"],
            s["ledger"].get("5", {}).get("R"),
        ]
    return report


if __name__ == "__main__":
    arm = sys.argv[1]
    require(arm in ("ai", "rule", "cloud_rule"), "arm")
    cloud = arm == "cloud_rule"
    folder = "cloud_rule_" + r.locked()[:12] if cloud else arm
    print(
        json.dumps(
            verify(r.WS / "cache/a6_r01" / folder, "rule" if cloud else arm), indent=2
        )
    )
