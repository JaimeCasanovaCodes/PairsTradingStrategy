# sanity_check.py
import os
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

load_dotenv()

KEY = os.getenv("APCA_API_KEY_ID")
SEC = os.getenv("APCA_API_SECRET_KEY")
BASE = os.getenv("APCA_API_BASE_URL", "https://paper-api.alpaca.markets/v2")

# Trading client (paper)
tclient = TradingClient(KEY, SEC, paper=True)

acct = tclient.get_account()
print("Account status:", acct.status, "| Buying power:", acct.buying_power)

# Historical data client (works for both free & ultra)
dclient = StockHistoricalDataClient(KEY, SEC)

req = StockBarsRequest(
    symbol_or_symbols=["SPY"],
    timeframe=TimeFrame.Minute,
    limit=5
)
bars = dclient.get_stock_bars(req)
print("Last 5 bars for SPY:\n", bars.df.tail())
