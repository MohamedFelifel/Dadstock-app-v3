# app.py
# Streamlit stock movement tracker — final unified version with sidebar single-ticker strict checker
# - Tabs 1 & 2 preserved (yfinance behavior)
# - Tab 3 includes pre/post minute reconstruction + shaded session legend
# - Sidebar helper to strictly verify "last N minutes" percent for any ticker
# - Fix: debug raw samples serialized to JSON strings before showing in dataframe (avoids pyarrow error)

import time
import json
import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

st.set_page_config(page_title="Stock Movement Tracker", layout="wide")

# ----------------------------
# Defaults
# ----------------------------
STOCKS = [
    "META","TSLA","AMZN","MSFT","NVDA","ORCL","AVGO","GFI","GOOG","GOOGL",
    "AAPL","AMD","PANW","VRT","QCOM","INOD","SMCI","RGTI","QBTS","QUBT",
    "LAES","BBAI","LUMN","IREN","ANET","HIMS","OKTA","MRVL","INTC","SOUN",
    "AGI","AEM","HMY","IAG","NEM","LAC","POET","UNH","JOBY","IONQ","JNJ","LLY"
]

SECTOR_MAPPING = {
    "META": "Tech","TSLA": "Automotive","AMZN": "E-Commerce","MSFT": "Tech","NVDA": "Tech",
    "ORCL": "Tech","AVGO": "Tech","GFI": "Finance","GOOG": "Tech","GOOGL": "Tech",
    "AAPL": "Tech","AMD": "Tech","PANW": "Tech","VRT": "Industrial","QCOM": "Tech",
    "INOD": "Tech","SMCI": "Tech","RGTI": "Tech","QBTS": "Tech","QUBT": "Tech",
    "LAES": "Energy","BBAI": "Tech","LUMN": "Telecom","IREN": "Energy","ANET": "Tech",
    "HIMS": "Healthcare","OKTA": "Tech","MRVL": "Tech","INTC": "Tech","SOUN": "Tech",
    "AGI": "Mining","AEM": "Mining","HMY": "Mining","IAG": "Mining","NEM": "Mining",
    "LAC": "Mining","POET": "Tech","UNH": "Healthcare","JOBY": "Aerospace","IONQ": "Tech"
}

TIME_WINDOWS = {
    "5 Minutes": 5/60,
    "10 Minutes": 10/60,
    "15 Minutes": 15/60,
    "30 Minutes": 30/60,
    "1 Hour": 1,
    "2 Hours": 2,
    "4 Hours": 4,
    "6 Hours": 6,
    "12 Hours": 12,
    "24 Hours": 24,
    "36 Hours": 36,
    "48 Hours": 48,
    "72 Hours": 72,
    "96 Hours": 96,
    "1 Week": 24 * 7,
    "2 Weeks": 24 * 14,
    "1 Month": 24 * 30,
    "2 Months": 24 * 60,
    "6 Months": 24 * 30 * 6,
    "1 Year": 24 * 365,
    "2 Years": 24 * 365 * 2
}
PRESET_LABELS = list(TIME_WINDOWS.keys())
REQUEST_DELAY_SECONDS = 0.12

# ----------------------------
# Sidebar: single-ticker strict-check helper (A: yfinance only)
# ----------------------------
st.sidebar.markdown("### Single-ticker strict minute check (yfinance)")
helper_ticker = st.sidebar.text_input("Ticker to check", value="LUMN")
helper_minutes = st.sidebar.number_input("Minutes to check", min_value=1, max_value=720, value=30)
helper_prepost = st.sidebar.checkbox("Include pre/post minute bars", value=True)
if st.sidebar.button("Check ticker now"):
    def fetch_raw_minute_with_prepost(ticker, period, interval, prepost=True):
        tk = yf.Ticker(ticker)
        df = tk.history(period=period, interval=interval, auto_adjust=True, prepost=prepost)
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.DatetimeIndex):
            try:
                if df.index.tz is None:
                    df.index = df.index.tz_localize("UTC")
                else:
                    df.index = df.index.tz_convert("UTC")
            except Exception:
                pass
        return df

    def strict_percent_for_ticker(ticker, minutes=30, prepost=True):
        period, interval = ("2d", "1m")
        now_ny = pd.Timestamp.now(tz="America/New_York")
        cutoff_ny = now_ny - pd.Timedelta(minutes=minutes)
        cutoff_utc = cutoff_ny.tz_convert("UTC")

        raw = fetch_raw_minute_with_prepost(ticker, period, interval, prepost=prepost)
        if raw is None or raw.empty:
            return {"error":"no raw rows returned by yfinance (try prepost toggle / longer period).", "ticker": ticker}

        s_raw = raw["Close"].dropna().sort_index()

        result = {
            "ticker": ticker,
            "requested_minutes": minutes,
            "cutoff_ny": cutoff_ny.isoformat(),
            "cutoff_utc": cutoff_utc.isoformat(),
            "raw_rows_head": None,
            "raw_rows_tail": None,
            "base_time_utc": None,
            "base_price": None,
            "last_time_utc": None,
            "last_price": None,
            "percent": None,
            "note": None
        }

        try:
            result["raw_rows_head"] = {str(k): float(v) for k,v in s_raw.head(5).items()} if not s_raw.empty else None
            result["raw_rows_tail"] = {str(k): float(v) for k,v in s_raw.tail(5).items()} if not s_raw.empty else None
        except Exception:
            pass

        if s_raw.empty:
            result["note"] = "raw close series empty"
            return result

        try:
            pos_arr = s_raw.index.get_indexer([cutoff_utc], method="ffill")
            pos = int(pos_arr[0])
        except Exception:
            pos = -1

        if pos == -1:
            result["note"] = "no bar at-or-before cutoff (pos == -1). Try longer period or prepost toggle."
            if s_raw.shape[0] >= 2:
                base_time = s_raw.index[0]
                base_price = float(s_raw.iloc[0])
                last_time = s_raw.index[-1]
                last_price = float(s_raw.iloc[-1])
                pct = (last_price / base_price - 1.0) * 100.0 if base_price != 0 else None
                result.update({
                    "base_time_utc": base_time.isoformat(),
                    "base_price": round(base_price,8),
                    "last_time_utc": last_time.isoformat(),
                    "last_price": round(last_price,8),
                    "percent": round(float(pct),6) if pct is not None else None,
                    "note": result["note"] + " Used first two raw bars as fallback."
                })
            return result

        base_time = s_raw.index[pos]
        base_price = float(s_raw.iloc[pos])
        ser_after = s_raw.loc[base_time:]
        if ser_after.shape[0] < 2:
            result["note"] = "After selecting base at-or-before cutoff, there are <2 points (cannot compute percent)."
            result.update({"base_time_utc": base_time.isoformat(), "base_price": round(base_price,8)})
            return result

        last_time = ser_after.index[-1]
        last_price = float(ser_after.iloc[-1])
        pct = (last_price / base_price - 1.0) * 100.0 if base_price != 0 else None

        result.update({
            "base_time_utc": base_time.isoformat(),
            "base_price": round(base_price,8),
            "last_time_utc": last_time.isoformat(),
            "last_price": round(last_price,8),
            "percent": round(float(pct),6) if pct is not None else None,
            "note": "success"
        })
        return result

    out = strict_percent_for_ticker(helper_ticker.strip().upper(), minutes=int(helper_minutes), prepost=bool(helper_prepost))
    st.sidebar.json(out)

# ----------------------------
# Helpers
# ----------------------------
def to_utc_ts(ts_or_iso):
    if ts_or_iso is None:
        return None
    ts = pd.Timestamp(ts_or_iso)
    if ts.tz is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")

def is_regular_market(timestamp):
    try:
        ts_ny = timestamp.tz_convert("America/New_York")
    except Exception:
        ts_ny = timestamp.tz_localize("UTC").tz_convert("America/New_York")
    if ts_ny.weekday() >= 5:
        return "closed"
    t = ts_ny.time()
    if t >= pd.Timestamp("04:00").time() and t < pd.Timestamp("09:30").time():
        return "pre-market"
    if t >= pd.Timestamp("09:30").time() and t <= pd.Timestamp("16:00").time():
        return "regular"
    if t > pd.Timestamp("16:00").time() and t <= pd.Timestamp("20:00").time():
        return "post-market"
    return "off-hours"

def percent_change_series(series: pd.Series):
    if series is None or series.empty:
        return None
    s = series.astype(float).dropna().sort_index()
    if s.shape[0] < 2:
        return None
    base = s.iloc[0]
    if base == 0 or pd.isna(base):
        return None
    return (s / base - 1.0) * 100.0

# Aggressive mapping for short windows to try and get 1m data
def map_hours_to_period_interval(hours: float):
    if hours <= 0.5:
        return ("2d", "1m")
    if hours <= 1:
        return ("2d", "2m")
    if hours <= 2:
        return ("5d", "5m")
    if hours <= 4:
        return ("5d", "15m")
    if hours <= 6:
        return ("7d", "30m")
    if hours <= 12:
        return ("7d", "60m")
    if hours <= 24:
        return ("14d", "1h")
    if hours <= 36:
        return ("30d", "1h")
    if hours <= 48:
        return ("30d", "1h")
    if hours <= 72:
        return ("60d", "1d")
    if hours <= 96:
        return ("90d", "1d")
    if hours <= 24 * 21:
        return ("3mo", "1d")
    if hours <= 24 * 62:
        return ("6mo", "1d")
    if hours <= 24 * 200:
        return ("1y", "1d")
    return ("2y", "1d")

# fetch_time_series_for_range returns filtered series if >=2 rows else None, plus raw_df for reconstruction/debug
def fetch_time_series_for_range(ticker: str, period: str, interval: str, cutoff: pd.Timestamp = None, prepost=False):
    try:
        tk = yf.Ticker(ticker)
        df = tk.history(period=period, interval=interval, auto_adjust=True, prepost=prepost)
        if df is None or df.empty:
            return None, None
        if isinstance(df.index, pd.DatetimeIndex):
            try:
                if df.index.tz is None:
                    df.index = df.index.tz_localize("UTC")
                else:
                    df.index = df.index.tz_convert("UTC")
            except Exception:
                pass
        raw_df = df.copy()
        filtered = df
        if cutoff is not None:
            try:
                filtered = df.loc[df.index >= cutoff]
            except Exception:
                filtered = df
        if "Close" not in filtered.columns or filtered["Close"].dropna().shape[0] < 2:
            return None, raw_df
        return filtered["Close"].sort_index(), raw_df
    except Exception:
        return None, None

@st.cache_data(ttl=30)
def fetch_percent_changes_for_tickers(tickers, period, interval, cutoff_iso: str, prepost=False):
    results = []
    warnings = []
    series_dict = {}
    debug = {}
    cutoff = to_utc_ts(cutoff_iso) if cutoff_iso else None

    for t in tickers:
        ser = None
        raw_df_for_debug = None
        used_fallback = None
        failure_reasons = []

        ser, raw = fetch_time_series_for_range(t, period, interval, cutoff=cutoff, prepost=prepost)
        raw_df_for_debug = raw if raw is not None else raw_df_for_debug
        time.sleep(REQUEST_DELAY_SECONDS)
        if ser is None:
            failure_reasons.append(f"primary({period},{interval},prepost={prepost}) returned no usable series")

        if ser is None and interval != "1m":
            ser, raw = fetch_time_series_for_range(t, "2d", "1m", cutoff=cutoff, prepost=prepost)
            raw_df_for_debug = raw if raw is not None else raw_df_for_debug
            time.sleep(REQUEST_DELAY_SECONDS)
            if ser is not None:
                used_fallback = "forced_2d_1m"
            else:
                failure_reasons.append("forced_2d_1m failed")

        if ser is None and prepost:
            ser, raw = fetch_time_series_for_range(t, period, interval, cutoff=cutoff, prepost=False)
            raw_df_for_debug = raw if raw is not None else raw_df_for_debug
            time.sleep(REQUEST_DELAY_SECONDS)
            if ser is not None:
                used_fallback = "prepost_false"
            else:
                failure_reasons.append("prepost_false failed")

        if ser is None and cutoff is not None:
            ser, raw = fetch_time_series_for_range(t, period, interval, cutoff=None, prepost=prepost)
            raw_df_for_debug = raw if raw is not None else raw_df_for_debug
            time.sleep(REQUEST_DELAY_SECONDS)
            if ser is not None:
                used_fallback = "no_cutoff"
            else:
                failure_reasons.append("no_cutoff failed")

        if ser is None:
            ser, raw = fetch_time_series_for_range(t, "2d", "1m", cutoff=None, prepost=prepost)
            raw_df_for_debug = raw if raw is not None else raw_df_for_debug
            time.sleep(REQUEST_DELAY_SECONDS)
            if ser is not None:
                used_fallback = "2d_1m_no_cutoff"
            else:
                failure_reasons.append("2d_1m_no_cutoff failed")

        debug_entry = {
            "ticker": t,
            "used_fallback": used_fallback,
            "failure_reasons": failure_reasons,
            "applied_cutoff_utc": cutoff.isoformat() if cutoff is not None else None,
            "first_time_utc": None,
            "first_price": None,
            "first_session": None,
            "last_time_utc": None,
            "last_price": None,
            "last_session": None,
            "raw_rows_sample": None
        }

        if raw_df_for_debug is not None:
            try:
                debug_entry["raw_rows_sample"] = {
                    "head": raw_df_for_debug.head(3).to_dict(orient="index"),
                    "tail": raw_df_for_debug.tail(3).to_dict(orient="index")
                }
            except Exception:
                debug_entry["raw_rows_sample"] = "unavailable"

        # try reconstruct from raw df if filtered ser missing
        if ser is None and raw_df_for_debug is not None:
            try:
                s_raw = raw_df_for_debug["Close"].dropna().sort_index()
                if not s_raw.empty:
                    if cutoff is not None:
                        pos_arr = s_raw.index.get_indexer([cutoff], method="ffill")
                        pos = int(pos_arr[0])
                        if pos == -1:
                            if s_raw.shape[0] >= 2:
                                ser_candidate = s_raw
                                used_fallback = (used_fallback or "") + ("; raw_first_two" if used_fallback else "raw_first_two")
                            else:
                                ser_candidate = pd.Series(dtype=float)
                        else:
                            base_time = s_raw.index[pos]
                            ser_candidate = s_raw.loc[base_time:]
                            used_fallback = (used_fallback or "") + ("; raw_reconstructed" if used_fallback else "raw_reconstructed")
                    else:
                        ser_candidate = s_raw
                        used_fallback = (used_fallback or "") + ("; raw_full" if used_fallback else "raw_full")
                    if isinstance(ser_candidate, pd.Series) and ser_candidate.shape[0] >= 2:
                        ser = ser_candidate
            except Exception as e:
                debug_entry["failure_reasons"].append(f"reconstruction_exception:{e}")

        if ser is None:
            results.append((t, np.nan))
            warnings.append(f"{t}: no usable series after fallbacks/reconstruction")
            debug[t] = debug_entry
            continue

        try:
            if cutoff is not None:
                # keep base at-or-before cutoff if available (we want that base)
                if ser.index[0] < cutoff:
                    pass
                else:
                    ser = ser.loc[ser.index >= cutoff]
        except Exception:
            debug_entry["failure_reasons"].append("cutoff_re_filter_failed")

        ser_sorted = ser.dropna().sort_index() if ser is not None else pd.Series(dtype=float)

        if ser_sorted.empty or ser_sorted.shape[0] < 2:
            results.append((t, np.nan))
            warnings.append(f"{t}: insufficient points after applying cutoff (window too short or no intraday rows).")
            debug_entry["failure_reasons"].append("insufficient_points_after_cutoff")
            debug[t] = debug_entry
            continue

        first_ts = ser_sorted.index[0]
        last_ts  = ser_sorted.index[-1]
        first_price = float(ser_sorted.iloc[0])
        last_price  = float(ser_sorted.iloc[-1])
        debug_entry.update({
            "first_time_utc": first_ts.isoformat(),
            "first_price": round(first_price, 8),
            "first_session": is_regular_market(first_ts),
            "last_time_utc": last_ts.isoformat(),
            "last_price": round(last_price, 8),
            "last_session": is_regular_market(last_ts)
        })

        try:
            pct = (last_price / first_price - 1.0) * 100.0 if first_price != 0 else None
        except Exception:
            pct = None

        if pct is None:
            results.append((t, np.nan))
            warnings.append(f"{t}: could not compute percent (invalid base).")
            debug_entry["failure_reasons"].append("percent_compute_failed")
            debug[t] = debug_entry
            continue

        series_dict[t] = percent_change_series(ser_sorted)
        results.append((t, round(float(pct), 6)))
        if used_fallback:
            warnings.append(f"{t}: used fallback '{used_fallback}'")
            debug_entry["used_fallback"] = used_fallback
        debug[t] = debug_entry

    df = pd.DataFrame(results, columns=["Stock", "Change %"]).sort_values("Change %", ascending=False, na_position="last").reset_index(drop=True)
    return df, warnings, series_dict, debug

# x-axis helper
def get_dtick_and_format(hours_span):
    if hours_span <= 0.5:
        return 5*60*1000, "%H:%M"
    if hours_span <= 1:
        return 10*60*1000, "%H:%M"
    if hours_span <= 6:
        return 30*60*1000, "%H:%M"
    if hours_span <= 12:
        return 60*60*1000, "%H:%M"
    if hours_span <= 24:
        return 2*60*60*1000, "%H:%M"
    if hours_span <= 24*7:
        return "D1", "%b %d"
    return "D7", "%b %d"

# Renderer (used for both Tab 1 and Tab 3)
def render_stock_tab(prepost=False, key_prefix="t"):
    st.title("📊 Stock Movement Tracker" + (" — Pre/Post included" if prepost else ""))
    st.write("Pick a timeframe. Percent changes computed for NY-local 'past N minutes' (includes pre/post when requested).")
    col_left, col_right = st.columns([3,1])
    with col_left:
        preset_label = st.selectbox("Select Timeframe", PRESET_LABELS, index=3, key=f"{key_prefix}_preset")
        hours = TIME_WINDOWS[preset_label]
        period, interval = map_hours_to_period_interval(hours)
        tickers_text = st.text_area("Tickers (comma separated) — leave blank to use defaults:", value=", ".join(STOCKS), height=120, key=f"{key_prefix}_tickers")
        tickers = [t.strip().upper() for t in tickers_text.split(",") if t.strip()] or STOCKS
        LIST_HEIGHT = st.slider("Gainers/Losers box height (px)", 150, 800, 300, 50, key=f"{key_prefix}_list_height")
    with col_right:
        view_mode = st.radio("View mode", ["Percent change (normalized)", "Raw price series"], key=f"{key_prefix}_view")
        fetch_btn = st.button("Fetch & Show", key=f"{key_prefix}_fetch")
        verify_btn = st.button("Verify calculations (show debug)", key=f"{key_prefix}_verify")

    now_ny = pd.Timestamp.now(tz="America/New_York")
    cutoff_ny = now_ny - pd.Timedelta(hours=hours)
    cutoff_utc = cutoff_ny.tz_convert("UTC")
    cutoff_iso = cutoff_utc.isoformat()

    if fetch_btn or verify_btn:
        st.info(f"Using period={period}, interval={interval}, prepost={prepost}, cutoff={cutoff_iso} (UTC) — corresponds to {cutoff_ny.isoformat()} NY time.")
        df, warnings, series_dict, debug = fetch_percent_changes_for_tickers(tickers, period, interval, cutoff_iso, prepost=prepost)

        if verify_btn:
            dbg_rows = []
            for t in tickers:
                d = debug.get(t, {})
                raw_sample = d.get("raw_rows_sample")
                # serialize raw sample to JSON string to avoid pyarrow/st.dataframe conversion issues
                raw_head = json.dumps(raw_sample.get("head"), default=str) if isinstance(raw_sample, dict) and raw_sample.get("head") else None
                raw_tail = json.dumps(raw_sample.get("tail"), default=str) if isinstance(raw_sample, dict) and raw_sample.get("tail") else None
                dbg_rows.append({
                    "Stock": t,
                    "Used fallback": d.get("used_fallback"),
                    "Failure reasons": "; ".join(d.get("failure_reasons", [])) or None,
                    "Applied cutoff (UTC)": d.get("applied_cutoff_utc"),
                    "First time (UTC)": d.get("first_time_utc"),
                    "First price": d.get("first_price"),
                    "First session": d.get("first_session"),
                    "Last time (UTC)": d.get("last_time_utc"),
                    "Last price": d.get("last_price"),
                    "Last session": d.get("last_session"),
                    "Raw sample (head)": raw_head,
                    "Raw sample (tail)": raw_tail
                })
            st.subheader("🔍 Verification & Debug — per-ticker")
            st.dataframe(pd.DataFrame(dbg_rows), height=650)

        if fetch_btn:
            if df.empty and not series_dict:
                st.warning("No series data retrieved for that timeframe. Try a longer timeframe or fewer tickers.")
                if warnings:
                    st.subheader("Warnings")
                    for w in warnings:
                        st.write("•", w)
                return

            df_display = df.copy()
            df_display["Change % display"] = df_display["Change %"].apply(lambda x: f"{x:.2f}%" if pd.notna(x) else "—")
            st.subheader(f"🏆 Gainers & 📉 Losers — {preset_label} {'(Pre/Post)' if prepost else ''}")
            g_col, l_col = st.columns(2)
            g_col.dataframe(df_display.sort_values("Change %", ascending=False).reset_index(drop=True)[["Stock","Change % display"]], height=LIST_HEIGHT)
            l_col.dataframe(df_display.sort_values("Change %", ascending=True).reset_index(drop=True)[["Stock","Change % display"]], height=LIST_HEIGHT)

            numeric_df = df.dropna(subset=["Change %"])
            if not numeric_df.empty:
                labels = numeric_df["Stock"].tolist()
                values = numeric_df["Change %"].tolist()
                fig, ax = plt.subplots(figsize=(max(10, len(labels)*0.45), 5.5))
                colors = ["green" if v>=0 else "red" for v in values]
                ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.3)
                ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}%"))
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()
                st.subheader("📊 Full Stock Movement (Bar Chart)")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("No numeric percent-change values available to plot.")

            if series_dict:
                st.subheader("📈 Interactive Chart")
                fig = go.Figure()
                all_vals = []
                valid_series = {}
                for t, s in series_dict.items():
                    if s is None or s.empty:
                        continue
                    s = s.dropna().sort_index()
                    try:
                        s_disp = s.copy()
                        s_disp.index = s_disp.index.tz_convert("America/New_York")
                    except Exception:
                        s_disp = s
                    all_vals.append(s.values)
                    valid_series[t] = s_disp
                    fig.add_trace(go.Scatter(x=s_disp.index, y=s_disp.values, mode="lines", name=t,
                                             hovertemplate="%{y:.2f}%<extra>%{fullData.name}</extra>"))
                if all_vals:
                    combined_vals = np.concatenate(all_vals)
                    pad = max(5.0, (combined_vals.max()-combined_vals.min())*0.12)
                    fig.update_yaxes(range=[combined_vals.min()-pad, combined_vals.max()+pad], tickformat=".2f", ticks="outside")
                else:
                    fig.update_yaxes(range=[-5,5])

                if valid_series:
                    combined_index = next(iter(valid_series.values())).index
                    total_seconds = (combined_index[-1] - combined_index[0]).total_seconds()
                    total_hours = total_seconds / 3600 if total_seconds>0 else 1
                    dtick, tickformat = get_dtick_and_format(total_hours)
                    fig.update_xaxes(title="Time", dtick=dtick, tickformat=tickformat)
                    fig.add_shape(type="line", x0=combined_index[0], x1=combined_index[-1], y0=0, y1=0,
                                  line=dict(color="gray", width=1, dash="dash"))

                    # Shaded areas & legend for prepost True
                    if prepost:
                        min_date = combined_index[0].normalize()
                        max_date = combined_index[-1].normalize()
                        current_date = min_date
                        while current_date <= max_date:
                            pre_start = current_date + pd.Timedelta(hours=4)
                            pre_end   = current_date + pd.Timedelta(hours=9, minutes=30)
                            reg_start = pre_end
                            reg_end   = current_date + pd.Timedelta(hours=16)
                            post_start= reg_end
                            post_end  = current_date + pd.Timedelta(hours=20)
                            fig.add_vrect(x0=pre_start, x1=pre_end, fillcolor="yellow", opacity=0.15, line_width=0)
                            fig.add_vrect(x0=reg_start, x1=reg_end, fillcolor="lightblue", opacity=0.1, line_width=0)
                            fig.add_vrect(x0=post_start, x1=post_end, fillcolor="lightgreen", opacity=0.15, line_width=0)
                            current_date += pd.Timedelta(days=1)

                        try:
                            mid_y = float(np.mean(combined_vals)) if all_vals else 0
                        except Exception:
                            mid_y = 0
                        fig.add_trace(go.Scatter(x=[combined_index[0]], y=[mid_y], mode="markers",
                                                 marker=dict(size=10, color="yellow", symbol="square"),
                                                 name="Pre-market", visible="legendonly", hoverinfo="skip"))
                        fig.add_trace(go.Scatter(x=[combined_index[0]], y=[mid_y], mode="markers",
                                                 marker=dict(size=10, color="lightblue", symbol="square"),
                                                 name="Regular market", visible="legendonly", hoverinfo="skip"))
                        fig.add_trace(go.Scatter(x=[combined_index[0]], y=[mid_y], mode="markers",
                                                 marker=dict(size=10, color="lightgreen", symbol="square"),
                                                 name="Post-market", visible="legendonly", hoverinfo="skip"))

                fig.update_layout(title=f"Percent Change — {preset_label} {'(Pre/Post)' if prepost else ''}", hovermode="x unified", height=600,
                                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No series available to plot (all tickers had no usable data).")

            if warnings:
                st.subheader("Warnings / Debug Info")
                for w in warnings:
                    st.write("•", w)

# Build tabs
tab1, tab2, tab3 = st.tabs(["Stock Movements", "Sector Percent Trends", "Stock Movements (Pre/Post)"])

with tab1:
    render_stock_tab(prepost=False, key_prefix="t1")

with tab2:
    st.title("📈 Sector Percent Trends")
    sectors = sorted(set(SECTOR_MAPPING.values()))
    selected_sector = st.selectbox("Choose sector", sectors, key="sector_select")
    sector_tickers = [t for t,s in SECTOR_MAPPING.items() if s==selected_sector]
    sector_range_label = st.selectbox("Range", PRESET_LABELS, index=3, key="sector_range")
    show_btn = st.button("Show Sector Percent Chart", key="sector_show")
    if show_btn and sector_tickers:
        hours = TIME_WINDOWS[sector_range_label]
        period, interval = map_hours_to_period_interval(hours)
        now_ny = pd.Timestamp.now(tz="America/New_York")
        cutoff_ny = now_ny - pd.Timedelta(hours=hours)
        cutoff_utc = cutoff_ny.tz_convert("UTC")
        cutoff_iso = cutoff_utc.isoformat()
        st.info(f"Fetching {len(sector_tickers)} tickers for {sector_range_label} (period={period}, interval={interval}), cutoff {cutoff_iso} (UTC).")
        pct_series = {}
        warnings = []
        for t in sector_tickers:
            ser, _ = fetch_time_series_for_range(t, period, interval, cutoff=cutoff_utc, prepost=False)
            time.sleep(REQUEST_DELAY_SECONDS)
            p = percent_change_series(ser)
            if p is not None:
                pct_series[t] = p
            else:
                warnings.append(f"{t} skipped or insufficient data")
        fig = go.Figure()
        all_vals = []
        valid_series = {}
        for t,s in pct_series.items():
            if s is None or len(s) == 0:
                continue
            s = s.dropna().sort_index()
            try:
                s.index = s.index.tz_convert("America/New_York")
            except Exception:
                pass
            all_vals.append(s.values)
            valid_series[t] = s
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=t,
                                     hovertemplate="%{y:.2f}%<extra>%{fullData.name}</extra>"))
        if all_vals:
            combined_vals = np.concatenate(all_vals)
            pad = max(5.0, (combined_vals.max()-combined_vals.min())*0.12)
            fig.update_yaxes(range=[combined_vals.min()-pad, combined_vals.max()+pad])
        else:
            fig.update_yaxes(range=[-5,5])
        if valid_series:
            combined_index = next(iter(valid_series.values())).index
            total_seconds = (combined_index[-1] - combined_index[0]).total_seconds()
            total_hours = total_seconds / 3600 if total_seconds>0 else 1
            dtick, tickformat = get_dtick_and_format(total_hours)
            fig.update_xaxes(title="Time", dtick=dtick, tickformat=tickformat)
            fig.add_shape(type="line", x0=combined_index[0], x1=combined_index[-1], y0=0, y1=0,
                          line=dict(color="gray", width=1, dash="dash"))
        fig.update_layout(title=f"{selected_sector} — Percent Change ({sector_range_label})",
                          yaxis_title="Change %", hovermode="x unified", height=600,
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    render_stock_tab(prepost=True, key_prefix="t3")

# EOF
