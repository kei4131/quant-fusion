from common import *
import subprocess, ast

pins = json.loads(Path("a5/pins.json").read_bytes())
rows = []
for repo, rev in pins.items():
    d = Path.cwd() if repo.endswith("quant-fusion") else W / repo.split("/")[-1]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(d), *args], text=True).strip()

    assert git("rev-parse", "--is-shallow-repository") == "false"
    assert git("rev-parse", rev + "^{commit}") == rev
    if repo.endswith("quant-fusion"):
        assert not git("diff", "--name-only", rev, "--", ".", ":(exclude)a5")
    else:
        assert git("rev-parse", "HEAD") == rev and not git("status", "--porcelain")
    rows.append(
        [
            repo,
            rev,
            git("rev-list", "--count", rev),
            git("rev-parse", rev + "^{tree}"),
            sha(d / "LICENSE") if (d / "LICENSE").exists() else "",
        ]
    )
pd.DataFrame(
    rows, columns=["repository", "baseline", "commits", "tree", "license_sha256"]
).to_csv(R / "sources.csv", index=False)
old = json.loads(Path("a4/candidates.json").read_bytes())
old["status"] = "A5 frozen historical controls. No optimization or independent test."
old["pins"] = {k: v for k, v in pins.items() if k.startswith("kei4131")}
old["artifacts"] = {
    s: sha(s)
    for s in [
        "a3/SHA256SUMS",
        "a4/SHA256SUMS",
        "a4/candidates.json",
        "a2/freeze.json",
        "../quant-math/a3/scales.json",
        "../quant-math/results/logit.json",
        "../quant-math/a2/results/SOL.json",
        "../quant-ai/a3/frozen_cards.py",
        "../quant-math/a3/frozen_features.py",
        "a3/locked.py",
        "../quant-ai/a4/results/BTC_weights.npz",
        "../quant-ai/a4/results/ETH_weights.npz",
        "a3/results/asof.json",
        "a3/results/data.csv",
        "results/sha256.txt",
        "a1/results/sources.txt",
    ]
}
old["strategies"] = {
    k: v
    for k, v in json.loads(Path("a2/freeze.json").read_bytes())["strategies"].items()
    if k in ["E1", "B2", "S3"]
}
old["joint"]["columns"] = next(
    x.value.func.value.value.split()
    for x in ast.parse((W / "quant-math/a4/actions.py").read_text()).body
    if isinstance(x, ast.Assign) and getattr(x.targets[0], "id", "") == "FEATURES"
)
old["B_old"] = "expand 2024Q1 scale/fill/post throughout, S3 continues updating"
old["standard"] = {
    "delay_min": 1,
    "strict_extra_bp": 5,
    "each_side_bp": 12,
    "timezone": "UTC",
}
old["ids"] = {
    k: old[v]["id"]
    for k, v in zip(
        ["C1", "C2", "C3", "control"],
        [
            "primary_research",
            "alternative",
            "mechanism_control",
            "fixed_parameter_control",
        ],
    )
}
write("freeze.json", old)
summary = pd.read_csv("a4/results/summary.csv").set_index("model")
summary.loc[
    list(old["ids"].values()),
    ["n", "dd", "usage", "r0", "r5", "r12", "r20", "2024", "2025", "2026"],
].to_csv(R / "frozen_reference.csv")
