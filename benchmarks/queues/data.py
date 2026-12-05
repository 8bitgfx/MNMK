"""Load published records and reconstruct the decision and feedback clocks."""

import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected input digest for {path}")
    return path


def flights(folder):
    path = checked(
        folder / "flights.csv.zip",
        "b6b5560eeae070d89916f5d6b7019179c07d97cef3a61db0887ca9cf78a7ad5d",
    )
    f = pd.read_csv(path)
    epoch = pd.Timestamp("2013-01-01", tz="UTC")
    sched = pd.to_datetime(f.time_hour, utc=True) + pd.to_timedelta(f.minute, unit="m")
    issue = ((sched - epoch).dt.total_seconds() // 3600 - 1).astype(int)
    dep = (sched - epoch).dt.total_seconds() / 3600 + f.dep_delay / 60
    tz = pd.read_csv(folder / "airports.csv").set_index("faa").tzone.to_dict()
    tz.update(
        SJU="America/Puerto_Rico",
        BQN="America/Puerto_Rico",
        PSE="America/Puerto_Rico",
        STT="America/St_Thomas",
    )
    dates = pd.to_datetime(f[["year", "month", "day"]])
    wall = dates + pd.to_timedelta(
        f.sched_arr_time // 100 * 60 + f.sched_arr_time % 100, unit="m"
    )
    release = np.full(len(f), np.inf)
    for zone, ids in f.groupby(f.dest.map(tz)).groups.items():
        local = wall.loc[ids]
        utc = local.dt.tz_localize(
            zone, ambiguous=False, nonexistent="shift_forward"
        ).dt.tz_convert("UTC")
        overnight = utc <= sched.loc[ids]
        utc = (
            (local + pd.to_timedelta(overnight.astype(int), unit="D"))
            .dt.tz_localize(zone, ambiguous=False, nonexistent="shift_forward")
            .dt.tz_convert("UTC")
        )
        release[ids] = (utc - epoch).dt.total_seconds() / 3600 + f.arr_delay.loc[
            ids
        ] / 60
    known = f.arr_delay.notna()
    if not np.isfinite(release[known]).all():
        raise ValueError(
            f"Missing time zone for {f.dest[known & ~np.isfinite(release)].unique()}"
        )
    release[~known] = np.inf
    if (release[known] <= issue[known]).any():
        raise ValueError("Arrival precedes queue")
    X = f[["hour", "minute", "distance", "flight", "month"]].copy()
    X["weekday"] = dates.dt.dayofweek
    for col in ["carrier", "origin", "dest"]:
        X[col] = pd.Categorical(f[col]).codes
    base_cols = len(X.columns)
    # Two-hour window of previously observed departures from this origin.
    for origin, ids in f.groupby("origin").groups.items():
        actual = (
            pd.DataFrame({"time": dep[ids], "late": f.dep_delay[ids]})
            .dropna()
            .sort_values("time")
        )
        cut = issue[ids].to_numpy()
        lo, hi = (np.searchsorted(actual.time, k, side="left") for k in (cut - 2, cut))
        sums = np.r_[0, actual.late.cumsum()]
        X.loc[ids, "prior_count"] = hi - lo
        X.loc[ids, "prior_mean_delay"] = (sums[hi] - sums[lo]) / np.maximum(1, hi - lo)
    frame = pd.DataFrame(
        dict(
            issue=issue,
            release=release,
            group=f.origin,
            y=np.where(known, (f.arr_delay >= 15).astype(float), np.nan),
        )
    )
    schedule = f.sort_values(
        ["time_hour", "minute", "origin", "carrier", "flight", "dest"], kind="stable"
    ).index
    frame.loc[schedule, "schedule_order"] = np.arange(len(f))
    start = int(
        (pd.Timestamp("2013-09-01", tz="America/New_York") - epoch).total_seconds()
        / 3600
    )
    return frame, X.to_numpy(dtype="float32"), base_cols, start


def cards(folder):
    path = folder / "creditcard.csv"
    if not path.exists():
        urlretrieve(
            "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
            path,
        )
    f = pd.read_csv(
        checked(
            path, "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
        )
    )
    issue = (f.Time // 3600).astype(int) + 1
    X = f.drop(columns=["Time", "Class"]).copy()
    base_cols = len(X.columns)
    hourly = f.groupby(issue).Amount.agg(["size", "mean"])
    X["prior_count"] = (issue - 1).map(hourly["size"]).fillna(0)
    X["prior_mean_amount"] = (issue - 1).map(hourly["mean"]).fillna(0)
    frame = pd.DataFrame(
        dict(
            issue=issue,
            release=f.Time / 3600 + 6,
            group=np.digitize(f.Amount, [10, 100]),
            y=f.Class,
        )
    )
    return frame, X.to_numpy(dtype="float32"), base_cols, 25
