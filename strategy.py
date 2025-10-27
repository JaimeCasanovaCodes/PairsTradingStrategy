import backtrader as bt
import backtrader.indicators as btind
import numpy as np
from signals import PairsEngine, ENTER_LONG, ENTER_SHORT, EXIT

class PairsTrading(bt.Strategy):
    params = dict(
        period=90,     # lookback for mean/std
        z_entry=1.5,  # enter when |z| >= z_entry
        z_exit=0.7,   # exit when |z| <= z_exit
        size=100000        # shares per leg (you can size by value if you prefer)
    )

    def __init__(self):
        # Name legs for clarity
        self.y = self.datas[0]  # e.g., KMB
        self.x = self.datas[1]  # e.g., CL

        # Simple spread (no beta hedge). For beta-hedged spread, compute beta and use y - beta*x
        self.spread = self.y.close - self.x.close

        # Z-score of spread
        self.spread_mean = btind.SMA(self.spread, period=self.p.period)
        self.spread_std  = btind.StdDev(self.spread, period=self.p.period)
        # protect against div-by-zero
        self.zscore = (self.spread - self.spread_mean) / (self.spread_std + 1e-9)

    def log(self, txt):
        dt = self.datas[0].datetime.date(0)
        print(f'{dt} | {txt}')

    def notify_order(self, order):
        if order.status in [order.Completed]:
            self.log(f'ORDER {order.getordername()} {order.data._name} '
                     f'@{order.executed.price:.2f} size {order.executed.size}')
        elif order.status in [order.Rejected, order.Canceled, order.Margin]:
            self.log(f'ORDER {order.getordername()} {order.data._name} REJ/CXL/MGN')

    def next(self):
        z = float(self.zscore[0])

        # Current positions per leg
        pos_y = self.getposition(self.y).size
        pos_x = self.getposition(self.x).size

        # ENTRY: open when flat and |z| >= z_entry
        if pos_y == 0 and pos_x == 0:
            if z >= self.p.z_entry:
                # Short Y, Long X (short spread)
                self.order_target_size(data=self.y, target=-self.p.size)
                self.order_target_size(data=self.x, target= self.p.size)
                self.log(f'ENTER short spread | z={z:.2f}')
            elif z <= -self.p.z_entry:
                # Long Y, Short X (long spread)
                self.order_target_size(data=self.y, target= self.p.size)
                self.order_target_size(data=self.x, target=-self.p.size)
                self.log(f'ENTER long spread  | z={z:.2f}')
            return  # nothing else to do this bar

        # EXIT: when mean-reverted (|z| <= z_exit), close both legs
        if abs(z) <= self.p.z_exit:
            if pos_y != 0:
                self.close(self.y)
            if pos_x != 0:
                self.close(self.x)
            self.log(f'EXIT spread        | z={z:.2f}')



class PairsTradingBeta(bt.Strategy):
    params = dict(
        beta_lookback=95,   # regression lookback for beta
        z_lookback=28,      # rolling mean/std of spread
        z_entry=1.75,        # enter threshold
        z_exit=0.5,         # exit threshold
        stake_pct=0.75       # % of portfolio per leg (0.5 = 50%)
    )

    def __init__(self):
        self.y = self.datas[0]  # stock Y
        self.x = self.datas[1]  # stock X

        # keep rolling history for beta
        self.y_hist, self.x_hist = [], []
        self.spread_hist = []

        self.long_spread = False
        self.short_spread = False

    def log(self, txt):
        dt = self.datas[0].datetime.date(0)
        print(f'{dt} | {txt}')

    def next(self):
        y0, x0 = self.y.close[0], self.x.close[0]
        if np.isnan(y0) or np.isnan(x0):
            return

        # --- update rolling history ---
        self.y_hist.append(y0)
        self.x_hist.append(x0)
        if len(self.y_hist) < max(self.p.beta_lookback, self.p.z_lookback):
            return

        # --- compute rolling beta ---
        yw = np.array(self.y_hist[-self.p.beta_lookback:])
        xw = np.array(self.x_hist[-self.p.beta_lookback:])
        beta = np.polyfit(xw, yw, 1)[0]  # slope

        # --- spread & z-score ---
        spread = y0 - beta * x0
        self.spread_hist.append(spread)
        if len(self.spread_hist) < self.p.z_lookback:
            return
        sw = np.array(self.spread_hist[-self.p.z_lookback:])
        z = (spread - sw.mean()) / (sw.std() if sw.std() > 1e-9 else 1e-9)

        # --- portfolio sizing (% of equity) ---
        value = self.broker.getvalue()
        stake_val = value * self.p.stake_pct  # e.g. 50% per leg
        size_y = int(stake_val / y0)
        size_x = int((stake_val / x0) * abs(beta))  # scale X leg by beta

        # --- ENTRY RULES ---
        if not (self.long_spread or self.short_spread):
            if z > self.p.z_entry:
                # Short Y, Long X
                self.sell(self.y, size=size_y)
                self.buy(self.x, size=size_x)
                self.short_spread = True
                self.log(f'ENTER short spread | z={z:.2f} beta={beta:.2f}')
            elif z < -self.p.z_entry:
                # Long Y, Short X
                self.buy(self.y, size=size_y)
                self.sell(self.x, size=size_x)
                self.long_spread = True
                self.log(f'ENTER long spread  | z={z:.2f} beta={beta:.2f}')

        # --- EXIT RULE ---
        if abs(z) <= self.p.z_exit:
            if self.long_spread or self.short_spread:
                self.close(self.y)
                self.close(self.x)
                self.log(f'EXIT spread        | z={z:.2f}')
                self.long_spread = self.short_spread = False


class PairsTradingBetaLive(bt.Strategy):
    params = dict(
        beta_lookback=95,
        z_lookback=28,
        z_entry=1.75,
        z_exit=0.8,
        stake_pct=0.75)

    def __init__(self):
        self.y = self.datas[0]
        self.x = self.datas[1]
        self.engine = PairsEngine(**self.p._getkwargs())  # pass your params

    def next(self):
        equity = self.broker.getvalue()
        action, (size_x, size_y), d = self.engine.update(self.x.close[0], self.y.close[0], equity)
        if not d.get("ready"): return

        pos_x = self.getposition(self.x).size
        pos_y = self.getposition(self.y).size
        in_pair = (pos_x != 0) or (pos_y != 0)

        if action == ENTER_SHORT and not in_pair:
            self.sell(self.y, size=size_y)  # -Y
            self.buy(self.x, size=size_x)   # +X
        elif action == ENTER_LONG and not in_pair:
            self.buy(self.y, size=size_y)   # +Y
            self.sell(self.x, size=size_x)  # -X
        elif action == EXIT and in_pair:
            self.close(self.y); self.close(self.x)