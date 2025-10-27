# signals.py
from collections import deque
import numpy as np

ENTER_LONG, ENTER_SHORT, EXIT, HOLD = "ENTER_LONG", "ENTER_SHORT", "EXIT", "HOLD"

class PairsEngine:
    def __init__(self, beta_lookback=95, z_lookback=28, z_entry=1.75, z_exit=0.5, stake_pct=0.25):
        self.beta_lookback = beta_lookback
        self.z_lookback = z_lookback
        self.z_entry = z_entry
        self.z_exit = z_exit
        self.stake_pct = stake_pct

        m = max(beta_lookback, z_lookback)
        self.x_hist = deque(maxlen=m)
        self.y_hist = deque(maxlen=m)
        self.spread_hist = deque(maxlen=z_lookback)

        self.in_long = False   # +Y / -X
        self.in_short = False  # -Y / +X

    def update(self, x_close: float, y_close: float, equity: float):
        """Feed latest closes and current equity. Returns (action, sizes, diag)."""
        if np.isnan(x_close) or np.isnan(y_close):
            return HOLD, (0, 0), {"ready": False}

        self.x_hist.append(float(x_close))
        self.y_hist.append(float(y_close))
        if len(self.x_hist) < max(self.beta_lookback, self.z_lookback):
            return HOLD, (0, 0), {"ready": False}

        # --- beta via OLS: y = beta*x + alpha ---
        xw = np.array(list(self.x_hist)[-self.beta_lookback:])
        yw = np.array(list(self.y_hist)[-self.beta_lookback:])
        A = np.vstack([xw, np.ones_like(xw)]).T
        beta, alpha = np.linalg.lstsq(A, yw, rcond=None)[0]

        # --- spread & z-score on last z_lookback ---
        spread_now = y_close - beta * x_close - alpha
        self.spread_hist.append(spread_now)
        if len(self.spread_hist) < self.z_lookback:
            return HOLD, (0, 0), {"ready": False}

        sw = np.array(self.spread_hist)
        sd = sw.std(ddof=1) if sw.size > 1 else 0.0
        z = (spread_now - sw.mean()) / (sd + 1e-9)

        # --- sizing (same stake_pct logic you used) ---
        stake_val = equity * self.stake_pct
        size_y = int(max(stake_val / max(y_close, 1e-9), 0))
        size_x = int(max((stake_val / max(x_close, 1e-9)) * abs(beta), 0))

        action = HOLD
        if not (self.in_long or self.in_short):
            if z > self.z_entry:
                action = ENTER_SHORT  # -Y / +X
                self.in_short = True
            elif z < -self.z_entry:
                action = ENTER_LONG   # +Y / -X
                self.in_long = True
        else:
            if abs(z) <= self.z_exit:
                action = EXIT
                self.in_long = self.in_short = False

        diag = {"ready": True, "z": float(z), "beta": float(beta), "alpha": float(alpha)}
        return action, (size_x, size_y), diag
