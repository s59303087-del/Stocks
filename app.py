import streamlit as st
import yfinance as yf
import pandas as pd
import mplfinance as mpf

st.set_page_config(page_title="股票技術分析", layout="wide")
st.title("股票技術分析")


@st.cache_data(ttl=3600)
def load(code, period="1y"):
    df = yf.download(code, period=period, progress=False)
    df.columns = df.columns.get_level_values(0)
    return df


def indicators(df):
    c = df["Close"]
    d = c.diff()
    rsi = 100 - 100 / (1 + d.clip(lower=0).rolling(14).mean() / (-d.clip(upper=0)).rolling(14).mean())
    low9, high9 = df["Low"].rolling(9).min(), df["High"].rolling(9).max()
    rsv = ((c - low9) / (high9 - low9) * 100).fillna(50)
    k = rsv.ewm(alpha=1/3, adjust=False).mean()
    dd = k.ewm(alpha=1/3, adjust=False).mean()
    dif = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = dif.ewm(span=9, adjust=False).mean()
    return c, rsi, k, dd, dif, sig


def crossed_up(a, b, n=3):
    # 近 n 個交易日內，a 是否由下往上穿過 b
    return bool(((a > b) & (a.shift(1) <= b.shift(1))).iloc[-n:].any())


def summary(code):
    df = load(code)
    c, rsi, k, dd, dif, sig = indicators(df)
    ma5, ma20 = c.rolling(5).mean(), c.rolling(20).mean()
    trend = "多頭" if ma5.iloc[-1] > ma20.iloc[-1] else "空頭"
    big_volume = bool(df["Volume"].iloc[-1] > 1.5 * df["Volume"].rolling(20).mean().iloc[-1])
    signals = {
        "KD黃金交叉": crossed_up(k, dd),
        "MACD黃金交叉": crossed_up(dif, sig),
        "RSI回升": bool(((rsi > 30) & (rsi.shift(1) <= 30)).iloc[-3:].any()),
        "均線黃金交叉": crossed_up(ma5, ma20),
        "放量上漲": big_volume and bool(c.iloc[-1] > c.iloc[-2]),
    }
    sells = {
        "KD死亡交叉": crossed_up(dd, k),
        "MACD死亡交叉": crossed_up(sig, dif),
        "RSI由高檔回落": bool(((rsi < 70) & (rsi.shift(1) >= 70)).iloc[-3:].any()),
        "均線死亡交叉": crossed_up(ma20, ma5),
        "放量下跌": big_volume and bool(c.iloc[-1] < c.iloc[-2]),
    }
    return {
        "代號": code,
        "收盤": round(c.iloc[-1], 2),
        "RSI": round(rsi.iloc[-1], 1),
        "K": round(k.iloc[-1], 1),
        "D": round(dd.iloc[-1], 1),
        "KD": "偏多" if k.iloc[-1] > dd.iloc[-1] else "偏空",
        "DIF": round(dif.iloc[-1], 2),
        "MACD": round(sig.iloc[-1], 2),
        "MACD狀態": "偏多" if dif.iloc[-1] > sig.iloc[-1] else "偏空",
        "均線": trend,
        "買進訊號分數": sum(signals.values()),
        "賣出訊號分數": sum(sells.values()),
        "買進訊號": "、".join(name for name, hit in signals.items() if hit) or "無",
        "賣出訊號": "、".join(name for name, hit in sells.items() if hit) or "無",
    }


def backtest(code, period, fee):
    c, rsi, k, dd, dif, sig = indicators(load(code, period))
    ret = c.pct_change().fillna(0)
    rules = {
        "KD": k > dd,
        "MACD": dif > sig,
        "均線": c.rolling(5).mean() > c.rolling(20).mean(),
    }
    out = {"買進持有": ((1 + ret).prod() - 1) * 100}
    for name, rule in rules.items():
        pos = rule.astype(int).shift(1).fillna(0)
        strat = ret * pos - pos.diff().abs().fillna(0) * fee
        out[name] = ((1 + strat).prod() - 1) * 100
    return pd.Series(out).round(1)


def recent_cross(a, b, n=3):
    # 每一天：近 n 個交易日內 a 是否由下往上穿過 b（1 或 0）
    up = ((a > b) & (a.shift(1) <= b.shift(1))).astype(int)
    return up.rolling(n, min_periods=1).max()


def buy_score_history(df):
    # 算出歷史上每一天的買進訊號分數，規則與表格相同
    c, rsi, k, dd, dif, sig = indicators(df)
    ma5, ma20 = c.rolling(5).mean(), c.rolling(20).mean()
    rsi_up = ((rsi > 30) & (rsi.shift(1) <= 30)).astype(int).rolling(3, min_periods=1).max()
    big_up = ((df["Volume"] > 1.5 * df["Volume"].rolling(20).mean()) & (c > c.shift(1))).astype(int)
    return recent_cross(k, dd) + recent_cross(dif, sig) + rsi_up + recent_cross(ma5, ma20) + big_up


def score_backtest(code, period, min_score, hold, fee):
    # 訊號當天收盤後確認，隔天收盤買進，持有 hold 天後收盤賣出
    df = load(code, period)
    c = df["Close"]
    fwd = (c.shift(-(hold + 1)) / c.shift(-1) - 1 - 2 * fee).dropna()
    score = buy_score_history(df).reindex(fwd.index)
    return fwd, fwd[score >= min_score]


def stats(r):
    if len(r) == 0:
        return {"次數": 0, "平均報酬(%)": None, "勝率(%)": None}
    return {"次數": len(r), "平均報酬(%)": round(r.mean() * 100, 2), "勝率(%)": round((r > 0).mean() * 100, 1)}


text = st.text_area(
    "輸入股票代號（一行一檔；上市 .TW、上櫃 .TWO、美股直接寫代號）",
    "2330.TW\n2317.TW\n2454.TW\nAAPL",
)
codes = [x.strip() for x in text.splitlines() if x.strip()]

if st.button("開始分析"):
    rows = []
    for x in codes:
        try:
            rows.append(summary(x))
        except Exception:
            st.warning(f"抓不到 {x}，請檢查代號格式")
    if rows:
        t = pd.DataFrame(rows).sort_values(["買進訊號分數", "賣出訊號分數", "RSI"], ascending=[False, True, True])
        t["狀態"] = pd.cut(t["RSI"], [0, 30, 70, 100], labels=["超賣", "中性", "過熱"])
        st.session_state["table"] = t

if "table" in st.session_state:
    table = st.session_state["table"]
    st.dataframe(table, hide_index=True)
    st.caption(
        "買進訊號分數＝近 3 個交易日內出現的訊號數（最高 5 分）：KD 黃金交叉、MACD 黃金交叉、"
        "RSI 由 30 以下回升、5 日線上穿 20 日線、放量上漲（成交量大於 20 日均量 1.5 倍且當日上漲）。"
        "賣出訊號分數則反過來：KD 死亡交叉、MACD 死亡交叉、5 日線下穿 20 日線、RSI 由 70 以上回落、放量下跌。"
        "僅供技術面參考，不是買賣建議。"
    )
    st.download_button("下載 CSV", table.to_csv(index=False).encode("utf-8-sig"), "stock_analysis.csv")

    pick = st.selectbox("看哪一檔的 K 線圖", table["代號"])
    fig, _ = mpf.plot(load(pick)[-120:], type="candle", mav=(5, 20), volume=True, returnfig=True)
    st.pyplot(fig)

    with st.expander("回測（過去 5 年）"):
        fee = st.number_input("每次進出成本（0.003 = 0.3%，美股可填 0）", value=0.003, format="%.4f")
        st.dataframe(backtest(pick, "5y", fee).rename("報酬率(%)"))
        st.caption("回測只代表過去，不保證未來；訊號僅供技術面參考，不是買賣建議。")

    with st.expander("買進訊號分數回測（分數高的股票，之後真的比較會漲嗎？）"):
        c1, c2, c3 = st.columns(3)
        min_score = c1.number_input("買進分數 ≥", 1, 5, 2)
        hold = c2.number_input("持有天數", 1, 60, 5)
        years = c3.selectbox("回測期間", ["3y", "5y", "10y"], index=1)
        fee2 = st.number_input("每次進出成本（美股可填 0）", value=0.003, format="%.4f")
        alls, hits, rows = [], [], []
        for code in table["代號"]:
            try:
                fwd, hit = score_backtest(code, years, min_score, hold, fee2)
            except Exception:
                continue
            alls.append(fwd)
            hits.append(hit)
            rows.append({"代號": code, **stats(hit)})
        if alls:
            st.write("全部股票合併")
            st.dataframe(
                pd.DataFrame([
                    {"買進條件": f"分數 ≥ {min_score}", **stats(pd.concat(hits))},
                    {"買進條件": "任意一天買進（基準）", **stats(pd.concat(alls))},
                ]),
                hide_index=True,
            )
            st.write("各股票")
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption(
                "訊號當天收盤後確認，隔天收盤買進，持有指定天數後收盤賣出，並扣除進出成本。"
                "連續多天出現訊號會重複計算，樣本數也不多，結果只供參考。"
            )
