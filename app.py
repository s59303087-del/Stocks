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


def summary(code):
    c, rsi, k, dd, dif, sig = indicators(load(code))
    trend = "多頭" if c.rolling(5).mean().iloc[-1] > c.rolling(20).mean().iloc[-1] else "空頭"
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
        t = pd.DataFrame(rows).sort_values("RSI")
        t["狀態"] = pd.cut(t["RSI"], [0, 30, 70, 100], labels=["超賣", "中性", "過熱"])
        st.session_state["table"] = t

if "table" in st.session_state:
    table = st.session_state["table"]
    st.dataframe(table, hide_index=True)
    st.download_button("下載 CSV", table.to_csv(index=False).encode("utf-8-sig"), "stock_analysis.csv")

    pick = st.selectbox("看哪一檔的 K 線圖", table["代號"])
    fig, _ = mpf.plot(load(pick)[-120:], type="candle", mav=(5, 20), volume=True, returnfig=True)
    st.pyplot(fig)

    with st.expander("回測（過去 5 年）"):
        fee = st.number_input("每次進出成本（0.003 = 0.3%，美股可填 0）", value=0.003, format="%.4f")
        st.dataframe(backtest(pick, "5y", fee).rename("報酬率(%)"))
        st.caption("回測只代表過去，不保證未來；訊號僅供技術面參考，不是買賣建議。")
