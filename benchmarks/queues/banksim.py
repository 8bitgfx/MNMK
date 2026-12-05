"""Independent daily fraud transfer on the publisher's BankSim file."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run import adapter, fit, score


def evaluate(folder):
    path = folder / "banksim.zip"
    if not path.exists():
        urlretrieve(
            "https://www.kaggle.com/api/v1/datasets/download/ealaxi/banksim1", path
        )
    with ZipFile(path) as archive:
        raw = archive.read("bs140513_032310.csv")
    if (
        hashlib.sha256(raw).hexdigest()
        != "e37006f76d993bfaec3a02d717b4f0bdc1ebfa5d36449e91fb7c07e225278377"
    ):
        raise ValueError("Unexpected BankSim file")
    df = (
        pd.read_csv(io.BytesIO(raw))
        .sample(frac=1, random_state=42)
        .sort_values("step", kind="stable")
    )
    x = np.column_stack(
        [
            df.amount,
            pd.Categorical(df.category).codes,
            pd.Categorical(df.merchant).codes,
        ]
    )
    y = df.fraud.to_numpy()
    day = df.step.to_numpy()
    train = np.flatnonzero(day <= 83)
    base = fit(x, y, train, [1, 2])
    models = {a: adapter(base, x, train, [1, 2], a) for a in ("neutral", "frozen")}
    methods = ["base", *models]
    hits = {k: [] for k in methods}
    loss = {k: [] for k in methods}
    pending = {}
    for d in range(90, 180):
        previous = np.flatnonzero(day == d - 7)
        if d > 90:
            for anchor, model in models.items():
                saved = pending.pop((d - 7, anchor), None)
                for idx in np.array_split(
                    np.arange(len(previous)), (len(previous) + 499) // 500
                ):
                    batch = previous[idx]
                    model.update(
                        x[batch],
                        y[batch],
                        t=batch,
                        update_meta=saved is not None,
                        expert_preds=saved[:, idx] if saved is not None else None,
                    )
        ids = np.flatnonzero(day == d)
        preds = {"base": base.predict(x[ids])}
        for anchor, model in models.items():
            probs, experts = [], []
            for part in np.array_split(ids, (len(ids) + 255) // 256):
                p, diag = model.predict_with_diagnostics(x[part], t=part)
                probs.append(p)
                experts.append(diag["expert_preds"])
            preds[anchor] = np.concatenate(probs)
            pending[(d, anchor)] = np.concatenate(experts, axis=1)
        for key, p in preds.items():
            picks = ids[np.argsort(-p, kind="stable")[:20]]
            hits[key].append(int(y[picks].sum()))
            loss[key].extend(score(y[ids], np.clip(p, 1e-12, 1 - 1e-12)))
    return dict(
        training=len(train),
        issued=int((day >= 90).sum()),
        positives=int(y[day >= 90].sum()),
        reviews=1800,
        methods={
            k: dict(hits=sum(hits[k]), logloss=float(np.mean(loss[k]))) for k in methods
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = evaluate(args.data)
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
