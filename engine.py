import backtrader as bt
import pandas as pd
import numpy as np
import datetime as dt
import yfinance as yf
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.gridspec import GridSpec
from strategy import PairsTrading
from strategy import PairsTradingBeta

# --- config ---

AUTO_ADJ = True
START = dt.datetime(2024, 10, 1)
END   = dt.datetime(2025,10,1)

def fetch_bt_ready_df(ticker, start, end, auto_adjust=AUTO_ADJ):
    df = yf.download(ticker, start=start, end=end, auto_adjust=auto_adjust).dropna()

    # ---- Flatten/standardize columns (handles MultiIndex or tuple names) ----
    if isinstance(df.columns, pd.MultiIndex):
        # single-ticker MultiIndex sometimes shows up depending on yf/pandas versions
        df.columns = df.columns.get_level_values(0)

    # Convert any tuple column names to their first element (e.g., ('Open',) -> 'Open')
    df.columns = [c[0] if isinstance(c, tuple) and len(c) > 0 else c for c in df.columns]

    # Ensure we have what Backtrader expects
    # If not auto-adjusted, you may have 'Adj Close' — map it into Close if needed
    if 'Close' not in df.columns and 'Adj Close' in df.columns:
        df['Close'] = df['Adj Close']

    # Keep only the standard OHLCV columns (ignore extras)
    keep = [c for c in ['Open', 'High', 'Low', 'Close', 'Volume'] if c in df.columns]
    df = df[keep].copy()

    # Backtrader expects datetime index named 'datetime'
    df.index.name = 'datetime'
    return df

# ---- Build feeds ----
df_kmb = fetch_bt_ready_df('KMB', START, END)
df_cl  = fetch_bt_ready_df('CL',  START, END)

data_kmb = bt.feeds.PandasData(dataname=df_kmb, name='KMB', timeframe=bt.TimeFrame.Days)
data_cl  = bt.feeds.PandasData(dataname=df_cl,  name='CL',  timeframe=bt.TimeFrame.Days)

# ---- Cerebro setup ----
cerebro = bt.Cerebro()
cerebro.adddata(data_kmb)   # self.datas[0] / 'KMB'
cerebro.adddata(data_cl)    # self.datas[1] / 'CL'

cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
cerebro.addanalyzer(bt.analyzers.Transactions, _name='tx')
cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', timeframe=bt.TimeFrame.Days)
cerebro.addanalyzer(bt.analyzers.SharpeRatio_A, _name="sharpeA",timeframe=bt.TimeFrame.Days, riskfreerate=0.00)
cerebro.addanalyzer(bt.analyzers.DrawDown, _name='dd')
cerebro.addanalyzer(bt.analyzers.AnnualReturn, _name='ann')
cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='timereturn', timeframe=bt.TimeFrame.Days)


cerebro.addstrategy(PairsTradingBeta)
cerebro.broker.setcash(100000)
cerebro.broker.setcommission(0.001)

print(f"Starting Portfolio Value: {cerebro.broker.getvalue():.2f}")
results = cerebro.run()
strat = results[0]
print(f"Final Portfolio Value: {cerebro.broker.getvalue():.2f}")


tx = strat.analyzers.tx.get_analysis()

rows = []
for dt, trades in tx.items():
    for t in trades:
        size, price, side, ticker, value = t
        rows.append({
            "Date": pd.to_datetime(dt),
            "Ticker": ticker,
            "Side": "Buy" if size > 0 else "Sell",
            "Size": abs(size),
            "Price": round(price, 2),
            "Value": round(value, 2)
        })

df = pd.DataFrame(rows)
df = df.sort_values(["Date"]).reset_index(drop=True)
print(df.to_string(index=False))


# --- Robust round-trip reconstruction (handles partials/misaligned fills) ---
df = df.sort_values(["Date"]).reset_index(drop=True)

def signed_size(row):
    return row["Size"] if row["Side"] == "Buy" else -row["Size"]

pos = {"KMB": 0, "CL": 0}
legs = []
rounds = []

for _, r in df.iterrows():
    # track running positions
    ssz = signed_size(r)
    pos[r["Ticker"]] += ssz

    # store the leg (Value is already signed cashflow)
    legs.append({"Date": r["Date"], "Ticker": r["Ticker"], "Side": r["Side"], "Value": r["Value"]})

    # when both legs are flat again, we have a completed spread trade
    if pos["KMB"] == 0 and pos["CL"] == 0 and legs:
        entry_date = min(l["Date"] for l in legs)
        exit_date  = max(l["Date"] for l in legs)

        # determine spread side from the first action on each ticker
        first_kmb = next(l for l in legs if l["Ticker"] == "KMB")
        first_cl  = next(l for l in legs if l["Ticker"] == "CL")
        side = "Long" if (first_kmb["Side"] == "Buy" and first_cl["Side"] == "Sell") else "Short"

        pnl = round(sum(l["Value"] for l in legs), 2)

        rounds.append({"Entry Date": entry_date, "Exit Date": exit_date, "Side": side, "PnL": pnl})

        # reset for next round
        legs = []

round_df = pd.DataFrame(rounds)
print("\nRound-Trip Summary")
print(round_df.to_string(index=False))

print("\nPerformance Stats")
if len(round_df):
    print("Total Trades:", len(round_df))
    print("Average PnL per Trade:", round_df["PnL"].mean())
    print("Best Trade:", round_df["PnL"].max())
    print("Worst Trade:", round_df["PnL"].min())
    print("Long Spread Avg PnL:", round_df.loc[round_df["Side"]=="Long","PnL"].mean())
    print("Short Spread Avg PnL:", round_df.loc[round_df["Side"]=="Short","PnL"].mean())
else:
    print("No completed round-trips reconstructed.")



sharpe = strat.analyzers.sharpe.get_analysis()
print("Sharpe Ratio:", sharpe.get("sharperatio", None))
sr = strat.analyzers.sharpeA.get_analysis().get('sharperatio')
print(f"Annualized Sharpe Ratio: {sr:.4f}")
print("Max DD (%):", strat.analyzers.dd.get_analysis().get('max').drawdown)
print("Annual Returns:", strat.analyzers.ann.get_analysis())
ta = strat.analyzers.trades.get_analysis()
if ta.total and ta.total.closed:
    winrate = ta.won.total / ta.total.closed
    print("Win rate:", f"{winrate:.1%}")
cerebro.plot()



# Graph for drawdown and equity over time
rets = pd.Series(strat.analyzers.timereturn.get_analysis())
equity = (rets + 1).cumprod() * 1_000_000  # starting cash
# --- helpers ---
def fmt_money(x, _):
    return f"${x:,.0f}"
def ensure_ts(x):
    return pd.to_datetime(x)  # handles date or str


running_max = equity.cummax()
drawdown = equity / running_max - 1.0   # in fraction (-0.05 = -5%)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11,7), sharex=True, dpi=120)

# --- Top: Equity curve ---
ax1.plot(equity.index, equity.values, lw=2, label="Equity", color="blue")
ax1.fill_between(
    equity.index, equity.values, running_max.values,
    where=equity.values < running_max.values,
    facecolor="red", alpha=0.2, interpolate=True, label="Drawdown"
)
ax1.set_ylabel("Portfolio Value ($)")
ax1.legend(loc="upper left")
ax1.grid(alpha=0.3)

# trade PnL markers (same as before)
if len(round_df):
    exits = pd.to_datetime(round_df["Exit Date"])
    pnls  = round_df["PnL"].values
    eq_at_exit = equity.reindex(exits, method="ffill")
    ax1.scatter(exits, eq_at_exit, s=40, color="orange")
    for dt, y, pnl in zip(exits, eq_at_exit, pnls):
        color = "green" if pnl >= 0 else "red"
        ax1.annotate(f"{pnl:,.0f}",
                     xy=(dt, y), xytext=(0, 10), textcoords="offset points",
                     ha="center", fontsize=9, color=color,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=0.8, alpha=0.8))

# --- Bottom: Drawdown chart ---
drawdown = equity / running_max - 1.0
ax2.fill_between(drawdown.index, drawdown.values*100, 0,
                 facecolor="red", alpha=0.4)
ax2.set_ylabel("Drawdown (%)")
ax2.set_xlabel("Date")
ax2.grid(alpha=0.3)

plt.suptitle("Equity Curve & Drawdowns", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
