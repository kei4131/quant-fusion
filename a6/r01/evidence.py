"""Read-only old records. Never infer an earlier prompt from current builder alone."""

from protocol import *
import csv


def scan():
    result = {}
    for name in ["orig", "compact"]:
        arm = "v0_qwen7b_" + name
        with (A6 / "results" / ("v1_audit_" + arm + ".csv")).open(
            encoding="utf-8-sig"
        ) as fh:
            rows = list(csv.DictReader(fh))
        root = WS / "cache/a6_runs" / arm
        systems = {}
        log = root / "calls.jsonl"
        calls = (
            log.read_text(encoding="utf-8-sig").splitlines() if log.exists() else None
        )
        by_hash = {}
        for line, n in enumerate(calls or [], 1):
            key = json.loads(n).get("prompt_sha256")
            by_hash.setdefault(key, []).append(line)
        trace_matches = []
        for path in sorted((root / "episodes").glob("*.json")):
            ep = json.loads(path.read_text(encoding="utf8"))
            for step in ep.get("steps", []):
                trace = (step.get("extra") or {}).get("trace") or {}
                system = trace.get("system", "")
                if not system or "place_limit" not in system:
                    continue
                # Exact final trace to log join. Retries can leave unmatched earlier requests.
                key = digest(system + "\n---\n" + trace.get("user", ""))
                trace_matches.append(
                    dict(
                        episode=path.stem,
                        system=digest(system),
                        prompt=key,
                        lines=by_hash.get(key, []),
                    )
                )
                info = systems.setdefault(
                    digest(system),
                    dict(explicit_tp2="tp2 绝不能填 0" in system, episodes=[]),
                )
                if path.stem not in info["episodes"]:
                    info["episodes"].append(path.stem)
        result[arm] = dict(
            completed=[x["episode_id"] for x in rows],
            outside=sum(x["v0_entry_outside_bar"] == "True" for x in rows),
            diverged=sum(x["v1_state_diverged"] == "True" for x in rows),
            local_lines=len(calls) if calls is not None else None,
            systems=systems,
            trace_matches=trace_matches,
            mixed_observed=(
                len({e["explicit_tp2"] for e in systems.values()}) > 1
                if systems
                else None
            ),
        )
    return result


if __name__ == "__main__":
    print(json.dumps(scan(), ensure_ascii=False, indent=2))
