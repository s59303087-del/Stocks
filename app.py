import streamlit as st
import yfinance as yf
import pandas as pd
import mplfinance as mpf
import requests

st.set_page_config(page_title="股票技術分析", layout="wide")
st.title("股票技術分析")


@st.cache_data(ttl=3600)
def load(code, period="1y"):
    try:
        df = yf.download(code, period=period, progress=False)
        if df.empty:
            raise RuntimeError("Yahoo 沒有回傳資料（可能暫時限制連線）")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        sid = tw_id(code)
        if sid is None:
            raise RuntimeError(f"Yahoo 抓取失敗：{type(e).__name__} {e}")
        try:
            return tw_price_from_finmind(sid, period)  # 台股備援：改用 FinMind 的股價
        except Exception as e2:
            raise RuntimeError(f"Yahoo 失敗（{e}）；FinMind 備援也失敗（{e2}）")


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
    chips, funds = tw_signals(code)
    chip_score = sum(chips.values()) if chips is not None else None
    fund_score = sum(funds.values()) if funds is not None else None
    all_buy = {**signals, **(chips or {}), **(funds or {})}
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
        "技術分數": sum(signals.values()),
        "籌碼分數": chip_score,
        "基本面分數": fund_score,
        "綜合分數": sum(signals.values()) + (chip_score or 0) + (fund_score or 0),
        "滿分": 5 + (3 if chips is not None else 0) + (2 if funds is not None else 0),
        "賣出訊號分數": sum(sells.values()),
        "買進訊號": "、".join(name for name, hit in all_buy.items() if hit) or "無",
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


@st.cache_data(ttl=3600)
def finmind(dataset, stock_id, days):
    # 從 FinMind 抓台股資料；若有設定 FINMIND_TOKEN（選填）就會帶上，提高請求上限
    start = (pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    params = {"dataset": dataset, "data_id": stock_id, "start_date": start}
    try:
        token = st.secrets.get("FINMIND_TOKEN", "")
    except Exception:
        token = ""
    if token:
        params["token"] = token
    data = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=30).json()
    if data.get("status") != 200:
        raise RuntimeError(data.get("msg", "FinMind 回傳錯誤"))
    df = pd.DataFrame(data["data"])
    if df.empty:
        raise RuntimeError("查無資料")
    return df


def tw_id(code):
    # 2330.TW -> 2330；非台股回傳 None
    return code.split(".")[0] if code.upper().endswith((".TW", ".TWO")) else None


PERIOD_DAYS = {"1y": 400, "3y": 1100, "5y": 1850, "10y": 3700}


def tw_price_from_finmind(sid, period):
    df = finmind("TaiwanStockPrice", sid, PERIOD_DAYS.get(period, 400))
    df = df.rename(columns={"open": "Open", "max": "High", "min": "Low", "close": "Close", "Trading_Volume": "Volume"})
    df.index = pd.to_datetime(df["date"])
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float).sort_index()


def safe(fn, code):
    try:
        fn(code)
    except Exception as e:
        st.warning(f"資料暫時抓不到（{e}）。可能是資料來源限制連線次數，稍後再試。")


def tw_signals(code):
    # 台股的籌碼與基本面買進訊號；美股或資料抓不到時回傳 None
    sid = tw_id(code)
    if sid is None:
        return None, None
    try:
        inst = finmind("TaiwanStockInstitutionalInvestorsBuySell", sid, 60)
        inst["net"] = inst["buy"] - inst["sell"]
        daily = inst.pivot_table(index="date", columns="name", values="net", aggfunc="sum").sort_index().tail(5)
        margin = finmind("TaiwanStockMarginPurchaseShortSale", sid, 60).sort_values("date")["MarginPurchaseTodayBalance"]
        chips = {
            "外資5日買超": bool("Foreign_Investor" in daily and daily["Foreign_Investor"].sum() > 0),
            "投信5日買超": bool("Investment_Trust" in daily and daily["Investment_Trust"].sum() > 0),
            "融資5日下降": bool(margin.iloc[-1] < margin.iloc[-6]),
        }
    except Exception:
        chips = None
    try:
        rev = finmind("TaiwanStockMonthRevenue", sid, 800).sort_values(["revenue_year", "revenue_month"])
        yoy = (rev["revenue"] / rev["revenue"].shift(12) - 1).tail(3)
        eps = finmind("TaiwanStockFinancialStatements", sid, 900)
        eps = eps[eps["type"] == "EPS"].sort_values("date")["value"]
        funds = {
            "營收連3月年增": bool((yoy > 0).all()),
            "EPS年增": bool(eps.iloc[-1] > eps.iloc[-5]),
        }
    except Exception:
        funds = None
    return chips, funds


def show_fundamentals(code):
    sid = tw_id(code)
    if sid is None:
        info = yf.Ticker(code).info
        rows = {"本益比 PE": info.get("trailingPE"), "股價淨值比 PB": info.get("priceToBook")}
        for name, key in {"ROE(%)": "returnOnEquity", "淨利率(%)": "profitMargins", "營收成長率(%)": "revenueGrowth"}.items():
            rows[name] = info[key] * 100 if info.get(key) is not None else None
        st.dataframe(pd.to_numeric(pd.Series(rows, name="數值"), errors="coerce").round(2))
        return
    per = finmind("TaiwanStockPER", sid, 30).sort_values("date").iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("本益比 PER", round(float(per["PER"]), 2))
    c2.metric("股價淨值比 PBR", round(float(per["PBR"]), 2))
    c3.metric("殖利率(%)", round(float(per["dividend_yield"]), 2))
    rev = finmind("TaiwanStockMonthRevenue", sid, 800).sort_values(["revenue_year", "revenue_month"])
    rev["年增率(%)"] = (rev["revenue"] / rev["revenue"].shift(12) - 1) * 100
    rev["月份"] = rev["revenue_year"].astype(str) + "-" + rev["revenue_month"].astype(str).str.zfill(2)
    st.write("近 12 個月營收年增率（%）")
    st.bar_chart(rev.tail(12).set_index("月份")["年增率(%)"])
    st.caption("PER、PBR、殖利率是最近一個交易日的數值；營收年增率＝和去年同月相比。")


def show_financials(code):
    sid = tw_id(code)
    if sid is None:
        st.info("財報分析目前只支援台股；美股請看「基本面」分頁的數據。")
        return
    fs = finmind("TaiwanStockFinancialStatements", sid, 900)
    p = fs.pivot_table(index="date", columns="type", values="value", aggfunc="last").sort_index()
    out = pd.DataFrame(index=p.index)
    if "EPS" in p:
        out["EPS"] = p["EPS"]
    for name, col in {"毛利率(%)": "GrossProfit", "營業利益率(%)": "OperatingIncome", "稅後淨利率(%)": "IncomeAfterTaxes"}.items():
        if "Revenue" in p and col in p:
            out[name] = p[col] / p["Revenue"] * 100
    try:
        b = finmind("TaiwanStockBalanceSheet", sid, 900).pivot_table(
            index="date", columns="type", values="value", aggfunc="last").sort_index()
        if "Liabilities" in b and "TotalAssets" in b:
            out["負債比(%)"] = b["Liabilities"] / b["TotalAssets"] * 100
    except Exception:
        pass
    if out.empty:
        raise RuntimeError("沒有可用的財報欄位")
    out = out.tail(8).round(2)
    st.dataframe(out)
    if "EPS" in out:
        st.write("近 8 季 EPS")
        st.bar_chart(out["EPS"])
    st.caption("以上為單季數字，日期是財報所屬季度的結束日。")


def show_chips(code):
    sid = tw_id(code)
    if sid is None:
        st.info("籌碼分析（三大法人、融資融券）目前只支援台股。")
        return
    inst = finmind("TaiwanStockInstitutionalInvestorsBuySell", sid, 60)
    names = {"Foreign_Investor": "外資", "Investment_Trust": "投信", "Dealer_self": "自營商", "Dealer_Hedging": "自營商"}
    inst["法人"] = inst["name"].map(names)
    inst["買賣超(張)"] = (inst["buy"] - inst["sell"]) / 1000
    pv = inst.dropna(subset=["法人"]).pivot_table(
        index="date", columns="法人", values="買賣超(張)", aggfunc="sum").sort_index().tail(20)
    st.write("三大法人每日買賣超（張），近 20 個交易日")
    st.bar_chart(pv)
    cols = st.columns(len(pv.columns))
    for col, name in zip(cols, pv.columns):
        col.metric(f"{name} 近 5 日合計", f"{int(pv[name].tail(5).sum()):,} 張")
    mg = finmind("TaiwanStockMarginPurchaseShortSale", sid, 60).sort_values("date").tail(20).set_index("date")
    left, right = st.columns(2)
    left.write("融資餘額（張）")
    left.line_chart(mg["MarginPurchaseTodayBalance"])
    right.write("融券餘額（張）")
    right.line_chart(mg["ShortSaleTodayBalance"])
    if mg["MarginPurchaseTodayBalance"].iloc[-1] > 0:
        st.metric("最新券資比(%)", round(mg["ShortSaleTodayBalance"].iloc[-1] / mg["MarginPurchaseTodayBalance"].iloc[-1] * 100, 2))
    st.caption("買賣超為正代表買進多於賣出。一般常把法人連續買超、融資下降視為籌碼轉佳，反之則偏弱，但這只是常見解讀，不保證股價走勢。")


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
        except Exception as e:
            st.warning(f"抓不到 {x}：{e}")
    if rows:
        t = pd.DataFrame(rows)
        t["_比例"] = t["綜合分數"] / t["滿分"]
        t = t.sort_values(["_比例", "賣出訊號分數", "RSI"], ascending=[False, True, True]).drop(columns="_比例")
        for col in ["籌碼分數", "基本面分數"]:
            t[col] = t[col].astype("Int64")
        t["狀態"] = pd.cut(t["RSI"], [0, 30, 70, 100], labels=["超賣", "中性", "過熱"])
        st.session_state["table"] = t

if "table" in st.session_state:
    table = st.session_state["table"]
    st.dataframe(table, hide_index=True)
    st.caption(
        "技術分數＝近 3 個交易日內出現的買進訊號數（最高 5 分）：KD 黃金交叉、MACD 黃金交叉、"
        "RSI 由 30 以下回升、5 日線上穿 20 日線、放量上漲（成交量大於 20 日均量 1.5 倍且當日上漲）。"
        "賣出訊號分數則反過來：KD 死亡交叉、MACD 死亡交叉、5 日線下穿 20 日線、RSI 由 70 以上回落、放量下跌。"
        "籌碼分數（滿分 3，僅台股）：外資近 5 日買超、投信近 5 日買超、融資餘額近 5 日下降。"
        "基本面分數（滿分 2，僅台股）：最近 3 個月營收年增率皆為正、最新一季 EPS 高於去年同季。"
        "綜合分數是三者相加，台股滿分 10、美股只有技術面滿分 5，比較時請看「滿分」欄。"
        "籌碼與基本面的分數尚未回測驗證，賣出訊號分數目前只含技術面。僅供參考，不是買賣建議。"
    )
    st.download_button("下載 CSV", table.to_csv(index=False).encode("utf-8-sig"), "stock_analysis.csv")

    pick = st.selectbox("看哪一檔的 K 線圖", table["代號"])
    fig, _ = mpf.plot(load(pick)[-120:], type="candle", mav=(5, 20), volume=True, returnfig=True)
    st.pyplot(fig)

    st.subheader(f"{pick} 基本面、財務與籌碼")
    tab1, tab2, tab3 = st.tabs(["基本面", "財務", "籌碼"])
    with tab1:
        safe(show_fundamentals, pick)
    with tab2:
        safe(show_financials, pick)
    with tab3:
        safe(show_chips, pick)
    st.caption("台股資料來自 FinMind，美股基本面來自 Yahoo。")

    with st.expander("回測（過去 5 年）"):
        fee = st.number_input("每次進出成本（0.003 = 0.3%，美股可填 0）", value=0.003, format="%.4f")
        st.dataframe(backtest(pick, "5y", fee).rename("報酬率(%)"))
        st.caption("回測只代表過去，不保證未來；訊號僅供技術面參考，不是買賣建議。")

    with st.expander("技術分數回測（只含技術面；籌碼與基本面尚未回測）"):
        c1, c2, c3 = st.columns(3)
        min_score = c1.number_input("技術分數 ≥", 1, 5, 2)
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
                    {"買進條件": f"技術分數 ≥ {min_score}", **stats(pd.concat(hits))},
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
