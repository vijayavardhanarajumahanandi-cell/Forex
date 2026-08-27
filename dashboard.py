
from __future__ import annotations

import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import MetaTrader5 as mt5

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

st.set_page_config(page_title="XAUUSD Strategy Terminal", page_icon="🥇", layout="wide")

# Current uploaded strategy settings
DEFAULT_SYMBOL = "GOLD.i#"
RISK_PCT = 0.01
RR = 4
MAX_TRADES = 2
MAX_DAILY_LOSS = 0.03
MAX_SPREAD = 80
MIN_SL_POINTS = 250
SL_CANDLES = 3
ML_THRESHOLD = 0.55

MODEL_CANDIDATES = [
    Path(r"C:\forex strategy\xgb_model.pkl"),
    Path(r"C:\Users\Bangaram\Downloads\xgb_model.pkl"),
    Path(__file__).resolve().parent / "xgb_model.pkl",
]


def load_model():
    for p in MODEL_CANDIDATES:
        if p.exists():
            try:
                with p.open("rb") as f:
                    saved = pickle.load(f)
                return saved["model"], saved["features"], str(p)
            except Exception as e:
                return None, None, f"Model load error: {e}"
    return None, None, "xgb_model.pkl not found."


MODEL, MODEL_FEATURES, MODEL_STATUS = load_model()


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def get_session_name(dt):
    t = dt.time()
    if datetime.strptime("00:00", "%H:%M").time() <= t < datetime.strptime("09:00", "%H:%M").time():
        return "Asia"
    elif datetime.strptime("07:00", "%H:%M").time() <= t < datetime.strptime("16:00", "%H:%M").time():
        return "London"
    elif datetime.strptime("12:00", "%H:%M").time() <= t < datetime.strptime("21:00", "%H:%M").time():
        return "NewYork"
    return "Other"


def detect_patterns(df):
    x = df.copy()
    body = abs(x["Close"] - x["Open"])
    upper_wick = x["High"] - x[["Open", "Close"]].max(axis=1)
    lower_wick = x[["Open", "Close"]].min(axis=1) - x["Low"]

    x["Hammer"] = ((lower_wick > 2 * body) & (upper_wick < body)).astype(int)
    x["Bullish_Engulfing"] = (
        (x["Close"] > x["Open"])
        & (x["Open"] < x["Close"].shift(1))
        & (x["Close"] > x["Open"].shift(1))
    ).astype(int)
    x["Bearish_Engulfing"] = (
        (x["Close"] < x["Open"])
        & (x["Open"] > x["Close"].shift(1))
        & (x["Close"] < x["Open"].shift(1))
    ).astype(int)
    return x


def build_features(df):
    x = detect_patterns(df)
    x["Session"] = x.index.map(get_session_name)
    x["SMA_20"] = x["Close"].rolling(20).mean()
    x["SMA_50"] = x["Close"].rolling(50).mean()
    x["SMA20_dist"] = (x["Close"] - x["SMA_20"]) / x["SMA_20"] * 100
    x["SMA50_dist"] = (x["Close"] - x["SMA_50"]) / x["SMA_50"] * 100
    x["SMA_cross"] = (x["SMA_20"] - x["SMA_50"]) / x["SMA_50"] * 100
    x["RSI"] = calculate_rsi(x["Close"])
    x["Range"] = x["High"] - x["Low"]
    x["Volatility"] = x["Range"].rolling(20).mean()
    x["Vol_ratio"] = x["Range"] / x["Volatility"]
    x["Body_ratio"] = abs(x["Close"] - x["Open"]) / (x["Range"] + 1e-9)
    x["Return_1"] = x["Close"].pct_change(1) * 100
    x["Return_3"] = x["Close"].pct_change(3) * 100
    x["Return_5"] = x["Close"].pct_change(5) * 100
    return x.dropna()


def get_pattern_signal(row, prev):
    if row["Session"] == "Other":
        return "NO TRADE"
    body = row["Close"] - row["Open"]
    upper = row["High"] - max(row["Open"], row["Close"])
    lower = min(row["Open"], row["Close"]) - row["Low"]
    green_hammer = lower > 2 * abs(body) and body > 0
    red_hammer = upper > 2 * abs(body) and body < 0

    if (green_hammer or row["Bullish_Engulfing"]) and row["High"] > prev["High"]:
        return "BUY"
    if (red_hammer or row["Bearish_Engulfing"]) and row["Low"] < prev["Low"]:
        return "SELL"
    return "NO TRADE"


def ml_prediction(row):
    if MODEL is None:
        return "NO TRADE", 0.0, 0.0
    missing = [c for c in MODEL_FEATURES if c not in row.index]
    if missing:
        raise ValueError(f"Missing model features: {missing}")

    x = row[MODEL_FEATURES].astype(float).to_numpy().reshape(1, -1)
    p = MODEL.predict_proba(x)[0]
    sell_prob = float(p[0])
    buy_prob = float(p[1])

    if buy_prob >= ML_THRESHOLD:
        return "BUY", buy_prob, sell_prob
    if sell_prob >= ML_THRESHOLD:
        return "SELL", sell_prob, buy_prob
    return "NO TRADE", max(buy_prob, sell_prob), min(buy_prob, sell_prob)


def final_signal(row, prev):
    pattern = get_pattern_signal(row, prev)
    ml, confidence, other = ml_prediction(row)
    return (pattern if pattern != "NO TRADE" and pattern == ml else None,
            pattern, ml, confidence)


def mt5_data(symbol, bars):
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, bars + 1)
    if rates is None or len(rates) < 200:
        raise RuntimeError(f"Not enough M1 data: {mt5.last_error()}")
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df.set_index("time", inplace=True)
    return df.iloc[:-1].copy()


def resolve_symbol(preferred):
    for s in [preferred, "GOLD", "XAUUSD", "XAUUSDm", "GOLDm"]:
        if mt5.symbol_info(s) is not None:
            mt5.symbol_select(s, True)
            return s
    raise RuntimeError("No Gold symbol found in MT5.")


def lot_size(balance, entry, sl):
    risk = balance * RISK_PCT
    distance = abs(entry - sl)
    if distance <= 0:
        return 0.01
    points = distance / 0.01
    return round(max(0.01, min(50.0, risk / max(points, 1))), 2)


def backtest(raw, initial_balance):
    x = build_features(raw)
    if MODEL is None:
        raise RuntimeError(MODEL_STATUS)

    missing = [c for c in MODEL_FEATURES if c not in x.columns]
    if missing:
        raise RuntimeError(f"Model features missing: {missing}")

    balance = float(initial_balance)
    trades = []
    curve = [{"time": x.index[0], "balance": balance}]

    for i in range(1, len(x) - 1):
        row = x.iloc[i]
        prev = x.iloc[i - 1]
        signal, pattern, ml, confidence = final_signal(row, prev)
        if signal is None:
            continue

        entry = float(x["Open"].iloc[i + 1])
        recent = x.iloc[max(0, i - SL_CANDLES + 1):i + 1]

        if signal == "BUY":
            sl = min(float(recent["Low"].min()), entry - MIN_SL_POINTS * 0.01)
            tp = entry + (entry - sl) * RR
        else:
            sl = max(float(recent["High"].max()), entry + MIN_SL_POINTS * 0.01)
            tp = entry - (sl - entry) * RR

        risk_cash = balance * RISK_PCT
        lot = lot_size(balance, entry, sl)
        result = None
        exit_i = None

        for j in range(i + 1, len(x)):
            hi = float(x["High"].iloc[j])
            lo = float(x["Low"].iloc[j])
            if signal == "BUY":
                hit_sl, hit_tp = lo <= sl, hi >= tp
            else:
                hit_sl, hit_tp = hi >= sl, lo <= tp

            if hit_sl and hit_tp:
                result, pnl, exit_i = "LOSS", -risk_cash, j
                break
            if hit_sl:
                result, pnl, exit_i = "LOSS", -risk_cash, j
                break
            if hit_tp:
                result, pnl, exit_i = "WIN", risk_cash * RR, j
                break

        if result is None:
            continue

        balance += pnl
        trades.append({
            "Open Time": row.name,
            "Close Time": x.index[exit_i],
            "Symbol": DEFAULT_SYMBOL,
            "Direction": signal,
            "Pattern": pattern,
            "ML Confidence": confidence,
            "Session": row["Session"],
            "Day": row.name.day_name(),
            "Entry": entry,
            "SL": sl,
            "TP": tp,
            "Lot": lot,
            "Risk $": risk_cash,
            "Result": result,
            "P&L": pnl,
            "R Multiple": RR if result == "WIN" else -1.0,
            "Duration Min": int((x.index[exit_i] - row.name).total_seconds() / 60),
        })
        curve.append({"time": x.index[exit_i], "balance": balance})

    return pd.DataFrame(trades), pd.DataFrame(curve)


def render_metrics(trades, curve):
    if trades.empty:
        st.warning("No trades found.")
        return

    total = len(trades)
    wins = int((trades.Result == "WIN").sum())
    losses = int((trades.Result == "LOSS").sum())
    win_rate = wins / total * 100
    net = float(trades["P&L"].sum())
    avg_trade = float(trades["P&L"].mean())
    avg_win = float(trades.loc[trades.Result == "WIN", "P&L"].mean()) if wins else 0
    avg_loss = float(trades.loc[trades.Result == "LOSS", "P&L"].mean()) if losses else 0
    gross_win = float(trades.loc[trades.Result == "WIN", "P&L"].sum())
    gross_loss = float(-trades.loc[trades.Result == "LOSS", "P&L"].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")
    avg_r = float(trades["R Multiple"].mean())
    best = float(trades["P&L"].max())
    worst = float(trades["P&L"].min())

    curve["Peak"] = curve["balance"].cummax()
    curve["Drawdown"] = curve["balance"] - curve["Peak"]
    max_dd = float(curve["Drawdown"].min())

    c = st.columns(4)
    c[0].metric("Net P&L", f"${net:,.2f}")
    c[1].metric("Average Realized R:R", f"{avg_r:.2f}")
    c[2].metric("Win Rate", f"{win_rate:.2f}%", f"{wins} W / {losses} L")
    c[3].metric("Profit Factor", f"{pf:.2f}")

    c = st.columns(4)
    c[0].metric("Total Trades", total)
    c[1].metric("Average Trade", f"${avg_trade:,.2f}")
    c[2].metric("Best / Worst", f"${best:,.2f} / ${worst:,.2f}")
    c[3].metric("Max Drawdown", f"${max_dd:,.2f}")

    st.subheader("Daily Net Cumulative P&L")
    st.plotly_chart(px.line(curve, x="time", y="balance"), width="stretch")

    current = float(curve.balance.iloc[-1])
    peak = float(curve.balance.max())
    trough = float(curve.balance.min())
    c = st.columns(3)
    c[0].metric("Current", f"${current:,.2f}")
    c[1].metric("Peak", f"${peak:,.2f}")
    c[2].metric("Trough", f"${trough:,.2f}")

    st.subheader("Weekly Trade Distribution")
    d = trades.groupby("Day").agg(
        Trades=("P&L", "count"),
        Win_Rate=("Result", lambda s: (s == "WIN").mean() * 100),
        Net_PnL=("P&L", "sum"),
    ).reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).reset_index()
    st.plotly_chart(px.bar(d, x="Day", y="Net_PnL"), width="stretch")
    st.dataframe(d, width="stretch")

    st.subheader("Session Performance")
    s = trades.groupby("Session").agg(
        Trades=("P&L", "count"),
        Win_Rate=("Result", lambda x: (x == "WIN").mean() * 100),
        Net_PnL=("P&L", "sum"),
    ).reset_index()
    st.dataframe(s, width="stretch")

    st.subheader("Long / Short Trades")
    ls = trades.groupby("Direction").agg(
        Trades=("P&L", "count"),
        Winners=("Result", lambda x: int((x == "WIN").sum())),
        Losers=("Result", lambda x: int((x == "LOSS").sum())),
        Win_Rate=("Result", lambda x: (x == "WIN").mean() * 100),
        Net_PnL=("P&L", "sum"),
        Avg_Trade=("P&L", "mean"),
        Avg_Duration_Min=("Duration Min", "mean"),
    ).reset_index()
    st.dataframe(ls, width="stretch")

    st.subheader("XGBoost Confidence")
    q = trades.copy()
    q["Bucket"] = pd.cut(
        q["ML Confidence"],
        [0.55,0.60,0.65,0.70,0.75,0.80,1.01],
        right=False,
        labels=["55-60%","60-65%","65-70%","70-75%","75-80%","80%+"],
    )
    q = q.groupby("Bucket", observed=False).agg(
        Trades=("P&L", "count"),
        Win_Rate=("Result", lambda x: (x == "WIN").mean() * 100),
        Net_PnL=("P&L", "sum"),
    ).reset_index()
    st.dataframe(q, width="stretch")

    st.subheader("P&L Statistics")
    c = st.columns(4)
    c[0].metric("Avg Winning Trade", f"${avg_win:,.2f}")
    c[1].metric("Avg Losing Trade", f"${avg_loss:,.2f}")
    c[2].metric("Trading Days", trades["Day"].nunique())
    c[3].metric("Avg Daily P&L", f"${trades.groupby('Day')['P&L'].sum().mean():,.2f}")

    st.subheader("Streaks & Patterns")
    results = trades["Result"].tolist()
    cur_w = cur_l = max_w = max_l = 0
    for r in results:
        if r == "WIN":
            cur_w += 1; cur_l = 0
        else:
            cur_l += 1; cur_w = 0
        max_w = max(max_w, cur_w)
        max_l = max(max_l, cur_l)
    c = st.columns(4)
    c[0].metric("Max Win Streak", max_w)
    c[1].metric("Max Loss Streak", max_l)
    c[2].metric("Best Trade", f"${best:,.2f}")
    c[3].metric("Worst Trade", f"${worst:,.2f}")

    st.subheader("Recent Trades")
    st.dataframe(trades.sort_values("Close Time", ascending=False).head(100), width="stretch")
    st.download_button(
        "⬇ Download Backtest CSV",
        trades.to_csv(index=False).encode(),
        "xauusd_backtest_trades.csv",
        "text/csv",
    )


# =========================================================
# UI
# =========================================================
st.title("🥇 XAUUSD Strategy Terminal")
st.caption("Current uploaded M1 XGBoost + Hammer/Engulfing strategy analytics")

if MODEL is not None:
    st.success(f"✅ Model loaded: {MODEL_PATH}")
else:
    st.error(f"❌ {MODEL_STATUS}")

st.sidebar.header("Current Strategy")
for label, value in [
    ("Risk / Trade", f"{RISK_PCT:.0%}"),
    ("Risk : Reward", f"1:{RR}"),
    ("Max Open Trades", str(MAX_TRADES)),
    ("Daily Loss Limit", f"{MAX_DAILY_LOSS:.0%}"),
    ("Max Spread", f"{MAX_SPREAD} pts"),
    ("Minimum SL", f"{MIN_SL_POINTS} pts"),
    ("SL Candles", str(SL_CANDLES)),
    ("ML Threshold", f"{ML_THRESHOLD:.0%}"),
]:
    st.sidebar.write(f"{label}: **{value}**")

bt_tab, live_tab = st.tabs(["📊 Backtest & Analytics", "🟢 Live MT5"])

with bt_tab:
    st.header("Backtest & Analytics")
    source = st.radio("Historical data", ["MT5 directly", "Upload M1 CSV"], horizontal=True)
    initial = st.number_input("Initial balance", min_value=100.0, value=10000.0, step=100.0)

    if source == "MT5 directly":
        symbol_text = st.text_input("MT5 Gold symbol", DEFAULT_SYMBOL)
        days = st.slider("Backtest days", 1, 365, 30)
        if st.button("▶ Run Backtest", type="primary"):
            try:
                symbol = resolve_symbol(symbol_text) if mt5.initialize() else None
                if not symbol:
                    raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
                raw = mt5_data(symbol, min(300000, max(5000, days * 1440)))
                trades, curve, err = None, None, None
                with st.spinner("Running backtest..."):
                    trades, curve, err = backtest(raw, initial) + (None,)
                mt5.shutdown()
                st.session_state["trades"] = trades
                st.session_state["curve"] = curve
                st.session_state["bt_source"] = f"MT5 {symbol}"
            except Exception as e:
                try: mt5.shutdown()
                except: pass
                st.error(str(e))
    else:
        up = st.file_uploader("Upload M1 OHLC CSV", type="csv")
        if up:
            raw = pd.read_csv(up)
            cols = {c.lower(): c for c in raw.columns}
            if "time" not in cols:
                st.error("CSV needs time/open/high/low/close columns.")
            else:
                raw[cols["time"]] = pd.to_datetime(raw[cols["time"]])
                raw = raw.set_index(cols["time"])
                try:
                    raw = raw.rename(columns={
                        cols["open"]: "Open", cols["high"]: "High",
                        cols["low"]: "Low", cols["close"]: "Close"
                    })[["Open","High","Low","Close"]].dropna()
                except KeyError:
                    st.error("CSV needs open, high, low and close columns.")
                    raw = None
                if raw is not None and st.button("▶ Run Backtest", type="primary"):
                    try:
                        trades, curve = backtest(raw, initial)
                        st.session_state["trades"] = trades
                        st.session_state["curve"] = curve
                        st.session_state["bt_source"] = up.name
                    except Exception as e:
                        st.error(str(e))

    if st.session_state.get("trades") is not None:
        st.info(f"Backtest source: {st.session_state.get('bt_source','')}")
        render_metrics(st.session_state["trades"], st.session_state["curve"])


with live_tab:
    st.header("Live MT5 Account & Strategy")
    symbol_text = st.text_input("MT5 symbol", DEFAULT_SYMBOL, key="live_symbol")
    auto = st.checkbox("Auto-refresh every 10 seconds", True)

    if auto and st_autorefresh is not None:
        st_autorefresh(interval=10000, key="mt5_auto")

    try:
        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
        symbol = resolve_symbol(symbol_text)
        account = mt5.account_info()
        info = mt5.symbol_info(symbol)
        tick = mt5.symbol_info_tick(symbol)
        if account is None or info is None or tick is None:
            raise RuntimeError("MT5 account/symbol/tick unavailable.")

        positions = list(mt5.positions_get(symbol=symbol) or [])
        start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        deals = list(mt5.history_deals_get(start, datetime.now()) or [])
        deals = [d for d in deals if getattr(d, "symbol", None) == symbol]
        today_pnl = sum(float(d.profit) for d in deals)
        floating = sum(float(p.profit) for p in positions)
        spread = (tick.ask - tick.bid) / info.point

        c = st.columns(6)
        c[0].metric("Balance", f"${account.balance:,.2f}")
        c[1].metric("Equity", f"${account.equity:,.2f}")
        c[2].metric("Floating P&L", f"${floating:,.2f}")
        c[3].metric("Today's P&L", f"${today_pnl:,.2f}")
        c[4].metric("Open Trades", len(positions))
        c[5].metric("Bid / Ask", f"{tick.bid:.2f} / {tick.ask:.2f}")

        st.progress(min(max(spread / MAX_SPREAD, 0), 1), text=f"Spread: {spread:.0f} / {MAX_SPREAD} pts")

        # Current signal from exactly the uploaded strategy.
        live_raw = mt5_data(symbol, 1000)
        live_feat = build_features(live_raw)
        if len(live_feat) >= 2 and MODEL is not None:
            row = live_feat.iloc[-1]
            prev = live_feat.iloc[-2]
            final, pattern, ml, conf = final_signal(row, prev)
            st.subheader("Current Strategy Signal")
            c = st.columns(6)
            c[0].metric("Pattern", pattern)
            c[1].metric("ML Signal", ml)
            c[2].metric("ML Confidence", f"{conf:.1%}")
            c[3].metric("RSI", f"{row['RSI']:.1f}")
            c[4].metric("Session", row["Session"])
            c[5].metric("FINAL SIGNAL", final or "NO TRADE")
        else:
            st.info("Waiting for enough data/model to calculate the signal.")

        st.subheader("Open Positions")
        if positions:
            rows = []
            for p in positions:
                rows.append({
                    "Ticket": p.ticket,
                    "Direction": "BUY" if p.type == mt5.POSITION_TYPE_BUY else "SELL",
                    "Volume": p.volume,
                    "Entry": p.price_open,
                    "Current": p.price_current,
                    "SL": p.sl,
                    "TP": p.tp,
                    "P&L": p.profit,
                    "Swap": p.swap,
                })
            st.dataframe(pd.DataFrame(rows), width="stretch")
        else:
            st.info("No open positions.")

        st.subheader("Today's Deals")
        dr = [{
            "Time": datetime.fromtimestamp(d.time),
            "Type": d.type,
            "Volume": d.volume,
            "Price": d.price,
            "Profit": d.profit,
            "Commission": getattr(d, "commission", 0.0),
            "Swap": getattr(d, "swap", 0.0),
        } for d in deals]

        if dr:
            st.dataframe(pd.DataFrame(dr).sort_values("Time", ascending=False), width="stretch")
        else:
            st.info("No deals today.")

        st.subheader("Live Risk Status")
        c = st.columns(4)
        c[0].metric("Risk / Trade", f"${account.balance * RISK_PCT:,.2f}")
        c[1].metric("Daily Loss Cap", f"${account.balance * MAX_DAILY_LOSS:,.2f}")
        c[2].metric("Open Trade Cap", f"{len(positions)} / {MAX_TRADES}")
        c[3].metric("Spread", f"{spread:.0f} pts")

        mt5.shutdown()
    except Exception as e:
        try: mt5.shutdown()
        except: pass
        st.error(str(e))
