"""Reproducible, Zero-API-Key Real Financial Markets Data Loader (Yahoo Finance + FRED + Binance Vision).

Downloads and locally caches real chronological market data across 5 asset classes:
  1. US Equities & Macro ETFs daily panel (Yahoo Finance, ~2007->2026, 16 liquid tickers)
  2. Crypto hourly microstructure panel with order-flow imbalance (Binance Vision, 2021->2026, 4 coins)
  3. Federal Reserve US Credit Spreads & Macro Rates (FRED + Yahoo, ~2006->2026)

Every feature is strictly causal (computed using information available at or before time t),
and every forward target explicitly reports its exact physical settlement delay `settlement_lag_rows`
so strictly prequential benchmarks NEVER leak unsettled future labels.
"""

from __future__ import annotations

import io
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

EQUITY_TICKERS = [
    "SPY", "QQQ", "IWM", "TLT", "GLD", "HYG",
    "AAPL", "MSFT", "NVDA", "AMZN", "JPM", "BAC",
    "XOM", "CVX", "UNH", "CAT",
]
ALPHA_STOCKS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "JPM", "BAC",
    "XOM", "CVX", "UNH", "CAT", "QQQ", "IWM",
]
CRYPTO_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]


def _http_get(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; MNMK-Research/0.4)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# ---------------------------------------------------------------------------
# 1. Yahoo Finance Daily OHLCV Loader (2007 -> Present)
# ---------------------------------------------------------------------------

def fetch_yahoo_daily(ticker: str, start_ts: int = 1167609600) -> pd.DataFrame:
    """Fetch daily OHLCV from Yahoo Finance chart API (start_ts=2007-01-01)."""
    safe_name = ticker.replace("^", "IDX_")
    cache_path = CACHE_DIR / f"yahoo_{safe_name}.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path)

    end_ts = int(time.time())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(ticker)}"
        f"?period1={start_ts}&period2={end_ts}&interval=1d&includeAdjustedClose=true"
    )
    raw = json.loads(_http_get(url).decode("utf-8"))
    res = raw["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", q["close"])

    df = pd.DataFrame({
        "date": pd.to_datetime(ts, unit="s", utc=True).tz_convert(None).normalize(),
        "open": q["open"],
        "high": q["high"],
        "low": q["low"],
        "close": q["close"],
        "adj_close": adj,
        "volume": q["volume"],
    })
    df = df.dropna(subset=["close", "high", "low", "open"]).drop_duplicates(subset=["date"]).sort_values("date")
    df = df[df["close"] > 0].reset_index(drop=True)
    df.to_pickle(cache_path)
    return df


# ---------------------------------------------------------------------------
# 2. FRED Official Federal Reserve Daily Macro Series
# ---------------------------------------------------------------------------

def fetch_fred_series(series_id: str, start_date: str = "2006-01-01") -> pd.DataFrame:
    cache_path = CACHE_DIR / f"fred_{series_id}.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path)

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    raw = _http_get(url).decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"])
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    df = df.dropna().sort_values("date").reset_index(drop=True)
    df.to_pickle(cache_path)
    return df


# ---------------------------------------------------------------------------
# 3. Binance Vision Hourly Crypto Microstructure Loader
# ---------------------------------------------------------------------------

def fetch_binance_hourly(symbol: str, n_bars: int = 12000) -> pd.DataFrame:
    """Fetch last `n_bars` hourly OHLCV + taker buy volume + trade count from Binance Vision."""
    cache_path = CACHE_DIR / f"binance_{symbol}_1h_{n_bars}.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path)

    rows = []
    end_ms = None
    remaining = n_bars
    while remaining > 0:
        lim = min(1000, remaining)
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}&interval=1h&limit={lim}"
        if end_ms is not None:
            url += f"&endTime={end_ms}"
        chunk = json.loads(_http_get(url).decode("utf-8"))
        if not chunk:
            break
        rows.extend(chunk)
        end_ms = int(chunk[0][0]) - 1
        remaining -= len(chunk)
        if len(chunk) < lim:
            break

    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "n_trades", "taker_buy_vol", "taker_buy_quote", "ignore",
    ])
    for c in ["open", "high", "low", "close", "volume", "quote_vol", "n_trades", "taker_buy_vol"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_convert(None)
    df = df[["timestamp", "open", "high", "low", "close", "volume", "quote_vol", "n_trades", "taker_buy_vol"]]
    df = df.dropna().drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df.to_pickle(cache_path)
    return df


# ---------------------------------------------------------------------------
# Feature Engineering & Dataset Builders (Strictly Causal + True Lag)
# ---------------------------------------------------------------------------

def _build_equity_panel_df() -> pd.DataFrame:
    cache_path = CACHE_DIR / "panel_us_equities_v1.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path)

    vix = fetch_yahoo_daily("^VIX")[["date", "close"]].rename(columns={"close": "vix"})
    vix["vix_chg_5d"] = np.log(vix["vix"] / vix["vix"].shift(5).clip(lower=1.0))
    vix["vix_ma20_ratio"] = vix["vix"] / vix["vix"].rolling(20).mean().clip(lower=1.0)

    spy = fetch_yahoo_daily("SPY")[["date", "adj_close", "high", "low"]].copy()
    spy["spy_ret_1d"] = np.log(spy["adj_close"] / spy["adj_close"].shift(1))
    spy["spy_ret_5d"] = np.log(spy["adj_close"] / spy["adj_close"].shift(5))
    spy["spy_ret_20d"] = np.log(spy["adj_close"] / spy["adj_close"].shift(20))
    spy["spy_vol_5d"] = spy["spy_ret_1d"].rolling(5).std() * np.sqrt(252.0)
    spy["spy_vol_20d"] = spy["spy_ret_1d"].rolling(20).std() * np.sqrt(252.0)
    spy["spy_fwd_ret_5d"] = np.log(spy["adj_close"].shift(-5) / spy["adj_close"])
    spy_cols = spy[["date", "spy_ret_5d", "spy_ret_20d", "spy_vol_5d", "spy_vol_20d", "spy_fwd_ret_5d"]]

    tlt = fetch_yahoo_daily("TLT")[["date", "adj_close"]].copy()
    tlt["tlt_ret_20d"] = np.log(tlt["adj_close"] / tlt["adj_close"].shift(20))
    tlt_cols = tlt[["date", "tlt_ret_20d"]]

    frames = []
    for tid, ticker in enumerate(EQUITY_TICKERS):
        df = fetch_yahoo_daily(ticker).copy()
        ac = df["adj_close"].clip(lower=1e-6)
        r1 = np.log(ac / ac.shift(1))
        hl = np.log((df["high"] / df["low"]).clip(lower=1.0))
        oc = np.log((df["close"] / df["open"]).clip(lower=1e-6))

        df["ticker"] = ticker
        df["ticker_id"] = float(tid)
        df["ret_1d"] = r1
        df["ret_5d"] = np.log(ac / ac.shift(5))
        df["ret_20d"] = np.log(ac / ac.shift(20))
        df["ret_60d"] = np.log(ac / ac.shift(60))

        # HAR-RV realized volatility features (annualized)
        df["rv_1d"] = np.abs(r1) * np.sqrt(252.0)
        df["rv_5d"] = r1.rolling(5).std() * np.sqrt(252.0)
        df["rv_20d"] = r1.rolling(20).std() * np.sqrt(252.0)
        df["rv_60d"] = r1.rolling(60).std() * np.sqrt(252.0)
        df["rv_ratio_5_20"] = df["rv_5d"] / df["rv_20d"].clip(lower=0.02)

        # Parkinson & Garman-Klass range volatility
        park_var = (hl ** 2) / (4.0 * np.log(2.0))
        gk_var = np.maximum(0.5 * (hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (oc ** 2), 1e-8)
        df["park_vol_5d"] = np.sqrt(park_var.rolling(5).mean() * 252.0)
        df["gk_vol_5d"] = np.sqrt(gk_var.rolling(5).mean() * 252.0)

        # Drawdown & Volume spike
        roll_max_60 = ac.rolling(60).max().clip(lower=1e-6)
        df["dd_60d"] = (ac / roll_max_60) - 1.0
        log_vol = np.log1p(df["volume"].clip(lower=0.0))
        df["vol_z_20d"] = (log_vol - log_vol.rolling(20).mean()) / log_vol.rolling(20).std().clip(lower=0.05)

        # Forward 5-day targets (strictly settled at t + 5 trading days!)
        # Next-5-day annualized realized vol: sqrt((252/5) * sum_{k=1..5} r_{t+k}^2)
        r1_sq = r1 ** 2
        fwd_rv5 = np.sqrt((252.0 / 5.0) * sum(r1_sq.shift(-k) for k in range(1, 6)).clip(lower=1e-8))
        df["target_log_rv5"] = np.log(fwd_rv5.clip(lower=0.02))
        df["target_rv5"] = fwd_rv5

        # Forward 5-day worst close drawdown & total return
        fwd_min_ac = pd.concat([ac.shift(-k) for k in range(1, 6)], axis=1).min(axis=1)
        df["fwd_dd_5d"] = (fwd_min_ac / ac) - 1.0
        df["fwd_ret_5d"] = np.log(ac.shift(-5) / ac)
        df["target_tail_risk"] = ((df["fwd_dd_5d"] <= -0.035) | (fwd_rv5 >= 0.30)).astype(np.float64)

        df = df.merge(vix, on="date", how="left").merge(spy_cols, on="date", how="left").merge(tlt_cols, on="date", how="left")
        df["target_alpha_vs_spy"] = (df["fwd_ret_5d"] > df["spy_fwd_ret_5d"]).astype(np.float64)
        frames.append(df)

    panel = pd.concat(frames, ignore_index=True)
    feat_cols = [
        "ticker_id", "ret_1d", "ret_5d", "ret_20d", "ret_60d",
        "rv_1d", "rv_5d", "rv_20d", "rv_60d", "rv_ratio_5_20",
        "park_vol_5d", "gk_vol_5d", "dd_60d", "vol_z_20d",
        "vix", "vix_chg_5d", "vix_ma20_ratio",
        "spy_ret_5d", "spy_ret_20d", "spy_vol_5d", "spy_vol_20d", "tlt_ret_20d",
    ]
    keep = ["date", "ticker"] + feat_cols + ["target_log_rv5", "target_rv5", "target_tail_risk", "target_alpha_vs_spy", "fwd_ret_5d"]
    panel = panel[keep].dropna().sort_values(["date", "ticker_id"]).reset_index(drop=True)
    panel.to_pickle(cache_path)
    return panel


def _build_crypto_panel_df() -> pd.DataFrame:
    cache_path = CACHE_DIR / "panel_crypto_hourly_v1.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path)

    btc = fetch_binance_hourly("BTCUSDT", n_bars=12000).copy()
    btc["btc_r1"] = np.log(btc["close"] / btc["close"].shift(1))
    btc["btc_ret_24h"] = np.log(btc["close"] / btc["close"].shift(24))
    btc["btc_rv_24h"] = np.sqrt(24.0 * (btc["btc_r1"] ** 2).rolling(24).mean().clip(lower=1e-10))
    btc_cols = btc[["timestamp", "btc_ret_24h", "btc_rv_24h"]]

    frames = []
    for cid, sym in enumerate(CRYPTO_SYMBOLS):
        df = fetch_binance_hourly(sym, n_bars=12000).copy()
        c = df["close"].clip(lower=1e-8)
        r1 = np.log(c / c.shift(1))
        hl = np.log((df["high"] / df["low"]).clip(lower=1.0))

        df["symbol"] = sym
        df["coin_id"] = float(cid)
        df["ret_1h"] = r1
        df["ret_6h"] = np.log(c / c.shift(6))
        df["ret_24h"] = np.log(c / c.shift(24))
        df["ret_72h"] = np.log(c / c.shift(72))
        df["ret_168h"] = np.log(c / c.shift(168))

        r1_sq = r1 ** 2
        df["rv_6h"] = np.sqrt(24.0 * r1_sq.rolling(6).mean().clip(lower=1e-10))
        df["rv_24h"] = np.sqrt(24.0 * r1_sq.rolling(24).mean().clip(lower=1e-10))
        df["rv_72h"] = np.sqrt(24.0 * r1_sq.rolling(72).mean().clip(lower=1e-10))
        df["rv_168h"] = np.sqrt(24.0 * r1_sq.rolling(168).mean().clip(lower=1e-10))
        df["rv_ratio_6_72"] = df["rv_6h"] / df["rv_72h"].clip(lower=0.002)

        park_var = (hl ** 2) / (4.0 * np.log(2.0))
        df["park_vol_24h"] = np.sqrt(24.0 * park_var.rolling(24).mean().clip(lower=1e-10))

        # Order-flow microstructure features
        df["taker_buy_ratio"] = df["taker_buy_vol"] / df["volume"].clip(lower=1e-8)
        df["taker_imb_24h"] = df["taker_buy_ratio"].rolling(24).mean() - 0.5
        log_tr = np.log1p(df["n_trades"].clip(lower=0.0))
        df["trades_z_72h"] = (log_tr - log_tr.rolling(72).mean()) / log_tr.rolling(72).std().clip(lower=0.05)
        log_qv = np.log1p(df["quote_vol"].clip(lower=0.0))
        df["qvol_z_72h"] = (log_qv - log_qv.rolling(72).mean()) / log_qv.rolling(72).std().clip(lower=0.05)
        df["hour_sin"] = np.sin(2.0 * np.pi * df["timestamp"].dt.hour / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * df["timestamp"].dt.hour / 24.0)

        # Forward 24-hour targets (strictly settled at h + 24 hours!)
        fwd_rv24 = np.sqrt(sum(r1_sq.shift(-k) for k in range(1, 25)).clip(lower=1e-10))
        df["target_log_rv24"] = np.log(fwd_rv24.clip(lower=0.002))
        fwd_ret24 = np.log(c.shift(-24) / c)
        fwd_hi = pd.concat([df["high"].shift(-k) for k in range(1, 25)], axis=1).max(axis=1)
        fwd_lo = pd.concat([df["low"].shift(-k) for k in range(1, 25)], axis=1).min(axis=1)
        fwd_rng24 = (fwd_hi / fwd_lo.clip(lower=1e-8)) - 1.0
        df["target_extreme_move"] = ((np.abs(fwd_ret24) >= 0.04) | (fwd_rng24 >= 0.065)).astype(np.float64)

        df = df.merge(btc_cols, on="timestamp", how="left")
        frames.append(df)

    panel = pd.concat(frames, ignore_index=True)
    feat_cols = [
        "coin_id", "ret_1h", "ret_6h", "ret_24h", "ret_72h", "ret_168h",
        "rv_6h", "rv_24h", "rv_72h", "rv_168h", "rv_ratio_6_72", "park_vol_24h",
        "taker_buy_ratio", "taker_imb_24h", "trades_z_72h", "qvol_z_72h",
        "hour_sin", "hour_cos", "btc_ret_24h", "btc_rv_24h",
    ]
    keep = ["timestamp", "symbol"] + feat_cols + ["target_log_rv24", "target_extreme_move"]
    panel = panel[keep].dropna().sort_values(["timestamp", "coin_id"]).reset_index(drop=True)
    panel.to_pickle(cache_path)
    return panel


def _build_fred_credit_df() -> pd.DataFrame:
    cache_path = CACHE_DIR / "panel_fred_credit_v1.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path)

    hy = fetch_fred_series("BAMLH0A0HYM2", "2006-01-01")
    ig = fetch_fred_series("BAMLC0A0CM", "2006-01-01")
    y10_2 = fetch_fred_series("T10Y2Y", "2006-01-01")
    dgs10 = fetch_fred_series("DGS10", "2006-01-01")
    vix = fetch_fred_series("VIXCLS", "2006-01-01")
    wti = fetch_fred_series("DCOILWTICO", "2006-01-01")

    df = hy.merge(ig, on="date", how="inner")
    for other in (y10_2, dgs10, vix, wti):
        df = df.merge(other, on="date", how="left")
    df = df.sort_values("date").ffill().dropna().reset_index(drop=True)

    spy = fetch_yahoo_daily("SPY")[["date", "adj_close"]].rename(columns={"adj_close": "spy"})
    df = df.merge(spy, on="date", how="left").ffill().dropna().reset_index(drop=True)

    hy_s = df["BAMLH0A0HYM2"]
    ig_s = df["BAMLC0A0CM"]
    df["hy_level"] = hy_s
    df["ig_level"] = ig_s
    df["hy_ig_diff"] = hy_s - ig_s
    df["hy_chg_1d"] = hy_s - hy_s.shift(1)
    df["hy_chg_5d"] = hy_s - hy_s.shift(5)
    df["hy_chg_20d"] = hy_s - hy_s.shift(20)
    df["hy_chg_60d"] = hy_s - hy_s.shift(60)
    df["hy_vol_20d"] = df["hy_chg_1d"].rolling(20).std()
    df["ig_chg_5d"] = ig_s - ig_s.shift(5)
    df["ig_chg_20d"] = ig_s - ig_s.shift(20)
    df["vix_level"] = df["VIXCLS"]
    df["vix_chg_5d"] = df["VIXCLS"] - df["VIXCLS"].shift(5)
    df["vix_chg_20d"] = df["VIXCLS"] - df["VIXCLS"].shift(20)
    df["curve_10_2"] = df["T10Y2Y"]
    df["curve_chg_20d"] = df["T10Y2Y"] - df["T10Y2Y"].shift(20)
    df["dgs10_level"] = df["DGS10"]
    df["dgs10_chg_20d"] = df["DGS10"] - df["DGS10"].shift(20)
    df["wti_ret_20d"] = np.log(df["DCOILWTICO"].clip(lower=1.0) / df["DCOILWTICO"].shift(20).clip(lower=1.0))
    df["spy_ret_5d"] = np.log(df["spy"] / df["spy"].shift(5))
    df["spy_ret_20d"] = np.log(df["spy"] / df["spy"].shift(20))

    # Target: next-5-trading-day US High-Yield OAS (percentage points), settled at t+5
    df["target_hy_fwd5"] = hy_s.shift(-5)
    # Target (binary): credit spread widens by >= +15 bps over next 5 trading days
    df["target_credit_widening"] = ((hy_s.shift(-5) - hy_s) >= 0.15).astype(np.float64)

    feat_cols = [
        "hy_level", "ig_level", "hy_ig_diff",
        "hy_chg_1d", "hy_chg_5d", "hy_chg_20d", "hy_chg_60d", "hy_vol_20d",
        "ig_chg_5d", "ig_chg_20d", "vix_level", "vix_chg_5d", "vix_chg_20d",
        "curve_10_2", "curve_chg_20d", "dgs10_level", "dgs10_chg_20d",
        "wti_ret_20d", "spy_ret_5d", "spy_ret_20d",
    ]
    keep = ["date"] + feat_cols + ["target_hy_fwd5", "target_credit_widening"]
    df = df[keep].dropna().sort_values("date").reset_index(drop=True)
    df.to_pickle(cache_path)
    return df


def load_real_finance_dataset(name: str) -> tuple[np.ndarray, np.ndarray, list[int], dict[str, Any]]:
    """Load one of 6 real financial market datasets with exact physical settlement lag metadata."""
    if name in ("us_equities_vol_panel", "equity_tail_risk_alert", "equity_cross_sectional_alpha"):
        df = _build_equity_panel_df()
        if name == "equity_cross_sectional_alpha":
            df = df[df["ticker"].isin(ALPHA_STOCKS)].reset_index(drop=True)
            n_assets = len(ALPHA_STOCKS)
        else:
            n_assets = len(EQUITY_TICKERS)

        # Take most recent 32,000 rows (~2016->2026 for 16 assets, or ~2015->2026 for 12 stocks)
        # Wait: let's span 2012->2026 (~56k rows) or cap at 36,000 rows spanning 2017->2026 (Volmageddon, COVID, 2022 bear, 2024-26 AI/tariffs)!
        if len(df) > 40000:
            df = df.iloc[-40000:].reset_index(drop=True)

        feat_cols = [
            "ticker_id", "ret_1d", "ret_5d", "ret_20d", "ret_60d",
            "rv_1d", "rv_5d", "rv_20d", "rv_60d", "rv_ratio_5_20",
            "park_vol_5d", "gk_vol_5d", "dd_60d", "vol_z_20d",
            "vix", "vix_chg_5d", "vix_ma20_ratio",
            "spy_ret_5d", "spy_ret_20d", "spy_vol_5d", "spy_vol_20d", "tlt_ret_20d",
        ]
        X = df[feat_cols].to_numpy(dtype=np.float32)
        cats = [0]
        date_span = f"{df['date'].iloc[0].strftime('%Y-%m-%d')} -> {df['date'].iloc[-1].strftime('%Y-%m-%d')}"
        if name == "us_equities_vol_panel":
            y = df["target_log_rv5"].to_numpy(dtype=np.float64)
            meta = {
                "name": name, "task": "regression", "asset_class": "US Equities & ETFs (16 tickers)",
                "date_span": date_span, "unit": "log(ann_vol_5d)",
                "settlement_lag_rows": 5 * n_assets, "batch_size": 5 * n_assets,
                "regime": "Cross-sectional 5d realized vol across Volmageddon/COVID/2022/2025-26",
                "dates": df["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            }
        elif name == "equity_tail_risk_alert":
            y = df["target_tail_risk"].to_numpy(dtype=np.float64)
            meta = {
                "name": name, "task": "binary", "asset_class": "US Equities & ETFs (16 tickers)",
                "date_span": date_span, "pos_rate": round(float(np.mean(y)), 4),
                "settlement_lag_rows": 5 * n_assets, "batch_size": 5 * n_assets,
                "regime": "5d tail drawdown (<= -3.5%) or vol breach (>= 30%) alert",
                "dates": df["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            }
        else:
            y = df["target_alpha_vs_spy"].to_numpy(dtype=np.float64)
            meta = {
                "name": name, "task": "binary", "asset_class": "US Equities (12 stocks vs SPY)",
                "date_span": date_span, "pos_rate": round(float(np.mean(y)), 4),
                "settlement_lag_rows": 5 * n_assets, "batch_size": 5 * n_assets,
                "regime": "Low-SNR Stress Test: 5d cross-sectional outperformance vs SPY",
                "dates": df["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            }
        meta["n_total"] = int(len(y))
        meta["n_features"] = int(X.shape[1])
        return X, y, cats, meta

    elif name in ("crypto_hourly_vol", "crypto_extreme_move_alert"):
        df = _build_crypto_panel_df()
        if len(df) > 36000:
            df = df.iloc[-36000:].reset_index(drop=True)
        feat_cols = [
            "coin_id", "ret_1h", "ret_6h", "ret_24h", "ret_72h", "ret_168h",
            "rv_6h", "rv_24h", "rv_72h", "rv_168h", "rv_ratio_6_72", "park_vol_24h",
            "taker_buy_ratio", "taker_imb_24h", "trades_z_72h", "qvol_z_72h",
            "hour_sin", "hour_cos", "btc_ret_24h", "btc_rv_24h",
        ]
        X = df[feat_cols].to_numpy(dtype=np.float32)
        cats = [0]
        date_span = f"{df['timestamp'].iloc[0].strftime('%Y-%m-%d')} -> {df['timestamp'].iloc[-1].strftime('%Y-%m-%d')}"
        n_coins = len(CRYPTO_SYMBOLS)
        if name == "crypto_hourly_vol":
            y = df["target_log_rv24"].to_numpy(dtype=np.float64)
            meta = {
                "name": name, "task": "regression", "asset_class": "Crypto Hourly (BTC/ETH/SOL/BNB)",
                "date_span": date_span, "unit": "log(rv_24h)",
                "settlement_lag_rows": 24 * n_coins, "batch_size": 24 * n_coins,
                "regime": "Hourly 24h realized volatility + taker order-flow imbalance",
                "dates": df["timestamp"].dt.strftime("%Y-%m-%d").to_numpy(),
            }
        else:
            y = df["target_extreme_move"].to_numpy(dtype=np.float64)
            meta = {
                "name": name, "task": "binary", "asset_class": "Crypto Hourly (BTC/ETH/SOL/BNB)",
                "date_span": date_span, "pos_rate": round(float(np.mean(y)), 4),
                "settlement_lag_rows": 24 * n_coins, "batch_size": 24 * n_coins,
                "regime": "24h extreme-move / liquidation-risk alert (|r|>=4% or range>=6.5%)",
                "dates": df["timestamp"].dt.strftime("%Y-%m-%d").to_numpy(),
            }
        meta["n_total"] = int(len(y))
        meta["n_features"] = int(X.shape[1])
        return X, y, cats, meta

    elif name == "macro_credit_bonds_vol":
        cache_path = CACHE_DIR / "panel_macro_credit_bonds_v1.pkl"
        if cache_path.exists():
            df = pd.read_pickle(cache_path)
        else:
            macro_tickers = ["HYG", "LQD", "JNK", "TLT", "IEF", "GLD", "USO", "UUP"]
            vix = fetch_yahoo_daily("^VIX")[["date", "close"]].rename(columns={"close": "vix"})
            vix["vix_chg_5d"] = np.log(vix["vix"] / vix["vix"].shift(5).clip(lower=1.0))
            tnx = fetch_yahoo_daily("^TNX")[["date", "close"]].rename(columns={"close": "us10y"})
            tnx["us10y_chg_20d"] = tnx["us10y"] - tnx["us10y"].shift(20)
            hyg_ref = fetch_yahoo_daily("HYG")[["date", "adj_close"]].rename(columns={"adj_close": "hyg_px"})
            hyg_ref["hyg_ret_20d"] = np.log(hyg_ref["hyg_px"] / hyg_ref["hyg_px"].shift(20))
            spy_ref = fetch_yahoo_daily("SPY")[["date", "adj_close"]].rename(columns={"adj_close": "spy_px"})
            spy_ref["spy_ret_20d"] = np.log(spy_ref["spy_px"] / spy_ref["spy_px"].shift(20))

            frames = []
            for tid, tk in enumerate(macro_tickers):
                d = fetch_yahoo_daily(tk).copy()
                ac = d["adj_close"].clip(lower=1e-6)
                r1 = np.log(ac / ac.shift(1))
                hl = np.log((d["high"] / d["low"]).clip(lower=1.0))
                d["asset_id"] = float(tid)
                d["ret_1d"] = r1
                d["ret_5d"] = np.log(ac / ac.shift(5))
                d["ret_20d"] = np.log(ac / ac.shift(20))
                d["ret_60d"] = np.log(ac / ac.shift(60))
                d["rv_1d"] = np.abs(r1) * np.sqrt(252.0)
                d["rv_5d"] = r1.rolling(5).std() * np.sqrt(252.0)
                d["rv_20d"] = r1.rolling(20).std() * np.sqrt(252.0)
                d["rv_60d"] = r1.rolling(60).std() * np.sqrt(252.0)
                d["rv_ratio_5_20"] = d["rv_5d"] / d["rv_20d"].clip(lower=0.01)
                park_var = (hl ** 2) / (4.0 * np.log(2.0))
                d["park_vol_5d"] = np.sqrt(park_var.rolling(5).mean() * 252.0)
                d["dd_60d"] = (ac / ac.rolling(60).max().clip(lower=1e-6)) - 1.0
                lv = np.log1p(d["volume"].clip(lower=0.0))
                d["vol_z_20d"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std().clip(lower=0.05)

                r1_sq = r1 ** 2
                fwd_rv5 = np.sqrt((252.0 / 5.0) * sum(r1_sq.shift(-k) for k in range(1, 6)).clip(lower=1e-8))
                d["target_log_rv5"] = np.log(fwd_rv5.clip(lower=0.01))
                d = (
                    d.merge(vix, on="date", how="left")
                     .merge(tnx[["date", "us10y", "us10y_chg_20d"]], on="date", how="left")
                     .merge(hyg_ref[["date", "hyg_ret_20d"]], on="date", how="left")
                     .merge(spy_ref[["date", "spy_ret_20d"]], on="date", how="left")
                )
                frames.append(d)

            df = pd.concat(frames, ignore_index=True)
            fcols = [
                "asset_id", "ret_1d", "ret_5d", "ret_20d", "ret_60d",
                "rv_1d", "rv_5d", "rv_20d", "rv_60d", "rv_ratio_5_20",
                "park_vol_5d", "dd_60d", "vol_z_20d",
                "vix", "vix_chg_5d", "us10y", "us10y_chg_20d", "hyg_ret_20d", "spy_ret_20d",
            ]
            df = df[["date"] + fcols + ["target_log_rv5"]].dropna().sort_values(["date", "asset_id"]).reset_index(drop=True)
            df.to_pickle(cache_path)

        if len(df) > 32000:
            df = df.iloc[-32000:].reset_index(drop=True)
        fcols = [
            "asset_id", "ret_1d", "ret_5d", "ret_20d", "ret_60d",
            "rv_1d", "rv_5d", "rv_20d", "rv_60d", "rv_ratio_5_20",
            "park_vol_5d", "dd_60d", "vol_z_20d",
            "vix", "vix_chg_5d", "us10y", "us10y_chg_20d", "hyg_ret_20d", "spy_ret_20d",
        ]
        X = df[fcols].to_numpy(dtype=np.float32)
        y = df["target_log_rv5"].to_numpy(dtype=np.float64)
        date_span = f"{df['date'].iloc[0].strftime('%Y-%m-%d')} -> {df['date'].iloc[-1].strftime('%Y-%m-%d')}"
        meta = {
            "name": name, "task": "regression",
            "asset_class": "Credit, Treasuries & Commodities (HYG/LQD/JNK/TLT/IEF/GLD/USO/UUP)",
            "date_span": date_span, "unit": "log(ann_vol_5d)",
            "settlement_lag_rows": 5 * 8, "batch_size": 5 * 8,
            "regime": "Fixed-income, credit & commodity 5d vol (2015 Oil, 2020 COVID, 2022 Bond Crash)",
            "dates": df["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "n_total": int(len(y)), "n_features": int(X.shape[1]),
        }
        return X, y, [0], meta

    elif name in ("fred_credit_spread_macro", "fred_credit_widening_alert"):
        df = _build_fred_credit_df()
        feat_cols = [
            "hy_level", "ig_level", "hy_ig_diff",
            "hy_chg_1d", "hy_chg_5d", "hy_chg_20d", "hy_chg_60d", "hy_vol_20d",
            "ig_chg_5d", "ig_chg_20d", "vix_level", "vix_chg_5d", "vix_chg_20d",
            "curve_10_2", "curve_chg_20d", "dgs10_level", "dgs10_chg_20d",
            "wti_ret_20d", "spy_ret_5d", "spy_ret_20d",
        ]
        X = df[feat_cols].to_numpy(dtype=np.float32)
        cats = []
        date_span = f"{df['date'].iloc[0].strftime('%Y-%m-%d')} -> {df['date'].iloc[-1].strftime('%Y-%m-%d')}"
        if name == "fred_credit_spread_macro":
            y = df["target_hy_fwd5"].to_numpy(dtype=np.float64)
            meta = {
                "name": name, "task": "regression", "asset_class": "US High-Yield Credit Spreads (FRED)",
                "date_span": date_span, "unit": "HY OAS (%)",
                "settlement_lag_rows": 5, "batch_size": 25,
                "regime": "5d US High-Yield corporate credit spread (2006 GFC -> 2020 COVID -> 2022-26)",
                "dates": df["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            }
        else:
            y = df["target_credit_widening"].to_numpy(dtype=np.float64)
            meta = {
                "name": name, "task": "binary", "asset_class": "US High-Yield Credit Spreads (FRED)",
                "date_span": date_span, "pos_rate": round(float(np.mean(y)), 4),
                "settlement_lag_rows": 5, "batch_size": 25,
                "regime": "5d credit-stress widening alert (HY OAS +15bps)",
                "dates": df["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            }
        meta["n_total"] = int(len(y))
        meta["n_features"] = int(X.shape[1])
        return X, y, cats, meta

    else:
        raise ValueError(f"Unknown real finance dataset: {name}")


if __name__ == "__main__":
    for nm in [
        "us_equities_vol_panel",
        "crypto_hourly_vol",
        "fred_credit_spread_macro",
        "equity_tail_risk_alert",
        "crypto_extreme_move_alert",
        "equity_cross_sectional_alpha",
    ]:
        X, y, cats, meta = load_real_finance_dataset(nm)
        extra = f"pos={meta['pos_rate']:.3f}" if meta["task"] == "binary" else f"y_mean={np.mean(y):.3f}, y_std={np.std(y):.3f}"
        print(f"{nm:30s} | n={len(y):6d} d={X.shape[1]:2d} | lag={meta['settlement_lag_rows']:3d} | {meta['date_span']} | {extra}")
