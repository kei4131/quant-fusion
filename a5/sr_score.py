from levels import *


def metrics(y, p):
    y = np.array(y, float)
    p = np.array(p)
    bins = np.minimum((10 * p).astype(int), 9)
    return dict(
        n=len(y),
        base=y.mean(),
        mean=p.mean(),
        auc=roc_auc_score(y, p) if len(set(y)) > 1 else None,
        brier=np.mean((y - p) ** 2),
        ece=sum(abs((p - y)[bins == k].sum()) for k in range(10)) / len(y),
    )


d = pd.read_pickle(K / "levels.pkl")
table = []
weights = {}
for (tf, det, side), g in d.groupby(["tf", "detector", "kind"]):
    for target in ["touch", "hold", "up"]:
        h = (
            g
            if target == "touch"
            else (
                g[g.result.isin(["hold", "break"])]
                if target == "hold"
                else g.dropna(subset=["up"])
            )
        )
        y = (
            h.touched
            if target == "touch"
            else (h.result == "hold") if target == "hold" else h.up
        )
        te = h["sample"] == "test"
        tr = h["sample"] == "fit"
        if not te.any():
            continue

        def add(name, p):
            table.append(
                dict(
                    tf=tf,
                    det=det,
                    side=side,
                    target=target,
                    model=name,
                    **metrics(y[te], p)
                )
            )

        if target == "up":
            add("A0_frozen", h.p_up[te])
            continue
        X = features_from_frame(h)
        if det == "V3_fusion" or det.startswith("A"):
            pub = models.get(target, side)
            add("published", pub.predict(X[te].values))
            if det == "V3_fusion":
                for name, cols in [
                    ("fit_all", X.columns),
                    ("geometry", ["dist", "dist_sq", "width", "atr_pct"]),
                ]:
                    model = train_model(X.loc[tr, cols], y[tr].values.astype(float))
                    weights["_".join([tf, side, target, name])] = model.to_dict()
                    add(name, model.predict(X.loc[te, cols].values))
                add("constant", np.repeat(y[tr].mean(), te.sum()))
write("sr_weights.json", weights)
pd.DataFrame(table).to_csv(R / "sr_scores.csv", index=False)
d["held"] = np.where(
    d.result.isin(["hold", "break"]), (d.result == "hold").astype(float), np.nan
)
d["broken"] = (d.result == "break").astype(int)
d["absdist"] = abs(d.dist_atr)
d["missing"] = d.result == "undecided"
d.groupby(["tf", "sample", "detector", "kind"]).agg(
    rows=("code", "size"),
    symbols=("code", "nunique"),
    distance=("absdist", "mean"),
    median_width=("width_atr", "median"),
    touch=("touched", "mean"),
    resolved=("held", "count"),
    hold=("held", "mean"),
    breaks=("broken", "sum"),
    unresolved=("missing", "sum"),
    edge=("edge_atr", "mean"),
    reaction_pct=("fwd_ret_pct", "mean"),
).to_csv(R / "sr_levels.csv")
d.groupby(["tf", "sample", "detector", "kind", "code"]).agg(
    rows=("t", "size"),
    touch=("touched", "mean"),
    hold=("held", "mean"),
    resolved=("held", "count"),
    edge=("edge_atr", "mean"),
).to_csv(R / "sr_by_asset.csv")
