from common import *
import torch, random, os
from types import SimpleNamespace

sys.path[:0] = [str(W / p) for p in ["AlphaMaster", "quant-ai/a1", "quant-ai/a2"]]
from model_core.engine import (
    AlphaEngine,
    ModelConfig as C,
    FORMULA_VOCAB as V,
    _build_walk_forward_folds,
)
from model_core.features import MT5FeatureEngineer
from data_pipeline.data_manager import MT5DataManager
from strategy_manager.signal import compute_target_positions_stateless as positions


def raw():
    data = []
    for a in coins:
        d = pd.concat(
            [
                pd.read_csv(p, header=None, usecols=range(6))
                for p in sorted(Path("cache").glob(a + "USDT-1h-2023-*.zip"))
            ],
            ignore_index=True,
        )
        d.columns = "time open high low close volume".split()
        d.time //= 1000
        d = d.iloc[-6600:]
        data.append(
            pd.concat(
                [d, bars(a).rename(columns={"tick_volume": "volume"})],
                ignore_index=True,
            )
        )
    assert all(np.all(np.diff(d.time) == 3600) for d in data)
    return {
        k: torch.tensor(
            np.array([d[k] for d in data]),
            dtype=torch.long if k == "time" else torch.float32,
        )
        for k in data[0]
    }


def dm(raw):
    return SimpleNamespace(
        raw_dict=raw,
        feat_tensor=MT5FeatureEngineer.compute_features(raw),
        target_ret=MT5DataManager._compute_target_ret(raw["open"]),
    )


def gold():
    d = bars("GOLD").rename(columns={"tick_volume": "volume"})
    return {
        k: torch.tensor(
            d[k].values[None, :], dtype=torch.long if k == "time" else torch.float32
        )
        for k in d
    }


def seed(value=4131):
    random.seed(value)
    torch.manual_seed(value)
    np.random.seed(value)
    torch.set_num_threads(1)
    C.PARALLEL_EVAL = False


def fit(name, steps):
    seed(int(name.split("_")[1]) if name.startswith("seed_") else 4131)
    rawd = gold() if name == "gold" else raw()
    n = int((rawd["time"][0] < 1704067200).sum())
    data = dm({k: v[:, :n].contiguous() for k, v in rawd.items()})
    eng = AlphaEngine(data)
    if name not in ["original", "gold"] and not name.startswith("seed_"):
        adapt(eng, name)
    trace = []
    orig = eng._eval_formula_task

    def observe(*args):
        x = orig(*args)
        trace.append([x["fml"], x["status"], float(x["reward"]), float(x["val_score"])])
        return x

    eng._eval_formula_task = observe
    home = Path.cwd()
    work = K / name
    work.mkdir(exist_ok=True)
    os.chdir(work)
    try:
        eng.train(end_step=steps)
    finally:
        os.chdir(home)
    print(name, eng.best_formula, eng.best_score)
    assert eng.best_formula
    info = dict(
        name=name,
        steps=steps,
        batch=C.BATCH_SIZE,
        vocab=V.size,
        features=V.feature_count,
        parameters=sum(x.numel() for x in eng.model.parameters()),
        cost=eng.bt.cost_rate,
        folds=_build_walk_forward_folds(n, 5, gap=C.WF_GAP),
        tokens=eng.best_formula,
        formula=eng._decode_formula(eng.best_formula),
        score=eng.best_score,
        elite=eng._elite_pool,
        evaluations=trace,
    )
    write(name + ".json", info)
    np.savez_compressed(
        R / (name + ".npz"),
        **{k: v.cpu().numpy() for k, v in eng.model.state_dict().items()}
    )


def adapt(eng, name):
    import ast
    from torch import nn

    # A1's module runs a study at import. Compile just the pinned classes.
    is_a1 = name == "A1"
    path = W / "quant-ai" / ("a1/train.py" if is_a1 else "a2/search.py")
    node = next(
        x for x in ast.parse(path.read_text()).body if isinstance(x, ast.ClassDef)
    )
    env = dict(torch=torch, nn=nn, N=V.size, device="cpu", choices=range(7))
    exec(compile(ast.Module([node], []), str(path), "exec"), env)
    mode = (
        "transformer"
        if is_a1
        else ("pg" if name in ("random", "evolve", "plain") else name)
    )

    class Adapter(env[node.name]):
        def forward(self, ids):
            h = super().forward(ids)
            if is_a1:
                h = h[:, -1]
            if name == "evolve" and len(ids) == 144 and eng._elite_pool:
                if ids.shape[1] == 1:
                    self.parents = torch.tensor(
                        [r[2] for r in random.choices(eng._elite_pool, k=len(ids))]
                    )
                # A2 72% inheritance applied in postfix space. Mask invalid mutations.
                pick = self.parents[:, ids.shape[1] - 1]
                h = h + nn.functional.one_hot(pick, V.size).float() * (
                    (torch.rand(len(ids), 1) < 0.72) * 60
                )
            return h, None, None

    eng.model = Adapter(mode)
    eng.opt = torch.optim.AdamW(
        eng.model.parameters(), lr=0 if name in ("random", "evolve") else 1e-3
    )
    eng.use_lord = False
    if name == "plain":
        C.ENTROPY_COEFF_MAX = 0
    if name in ("random", "plain"):
        eng._update_elite_pool = lambda *a, **kw: None


if __name__ == "__main__":
    fit(sys.argv[1], int(sys.argv[2]))
