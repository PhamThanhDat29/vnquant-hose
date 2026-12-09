from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class BaseStrategy(ABC):
    """Abstract base class for quantitative trading strategies."""

    name: str = "BaseStrategy"

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        """
        Compute trading signals evaluated on bar Close(t):
          +1 = Buy signal
          -1 = Sell signal
           0 = Hold / No action
        Returns (signals_series, indicator_payload).
        """


class SMACrossoverStrategy(BaseStrategy):
    """Dual Simple Moving Average crossover strategy."""

    name = "SMA Crossover"

    def __init__(self, fast_period: int = 10, slow_period: int = 30) -> None:
        self.fast_period = max(2, int(fast_period))
        self.slow_period = max(self.fast_period + 1, int(slow_period))

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        close = df["close"].astype(float)
        sma_fast = close.rolling(window=self.fast_period, min_periods=self.fast_period).mean()
        sma_slow = close.rolling(window=self.slow_period, min_periods=self.slow_period).mean()

        prev_fast = sma_fast.shift(1)
        prev_slow = sma_slow.shift(1)

        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (prev_fast <= prev_slow) & (sma_fast > sma_slow)
        sell_cond = (prev_fast >= prev_slow) & (sma_fast < sma_slow)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "sma",
            "fastLen": self.fast_period,
            "slowLen": self.slow_period,
            "smaFast": sma_fast,
            "smaSlow": sma_slow,
        }
        return signals, indicators


class RSIMeanReversionStrategy(BaseStrategy):
    """Wilder RSI mean-reversion strategy."""

    name = "RSI Mean Reversion"

    def __init__(
        self, period: int = 14, oversold: float = 30.0, overbought: float = 70.0
    ) -> None:
        self.period = max(2, int(period))
        self.oversold = float(oversold)
        self.overbought = float(overbought)

    @staticmethod
    def _wilder_rsi(close: pd.Series, period: int) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)

        avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi = rsi.where(avg_loss != 0.0, 100.0)
        rsi.iloc[:period] = np.nan
        return rsi

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        close = df["close"].astype(float)
        rsi = self._wilder_rsi(close, self.period)
        prev_rsi = rsi.shift(1)

        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (prev_rsi <= self.oversold) & (rsi > self.oversold)
        sell_cond = (prev_rsi >= self.overbought) & (rsi < self.overbought)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "rsi",
            "period": self.period,
            "oversold": self.oversold,
            "overbought": self.overbought,
            "rsi": rsi,
        }
        return signals, indicators


class DonchianBreakoutStrategy(BaseStrategy):
    """Donchian Channel breakout strategy using shifted rolling windows (zero look-ahead)."""

    name = "Donchian Breakout"

    def __init__(self, entry_period: int = 20, exit_period: int = 10) -> None:
        self.entry_period = max(2, int(entry_period))
        self.exit_period = max(2, int(exit_period))

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        upper = high.shift(1).rolling(window=self.entry_period, min_periods=self.entry_period).max()
        lower = low.shift(1).rolling(window=self.exit_period, min_periods=self.exit_period).min()

        signals = pd.Series(0, index=df.index, dtype=int)
        signals.loc[close > upper] = 1
        signals.loc[close < lower] = -1

        indicators = {
            "type": "donchian",
            "entryPeriod": self.entry_period,
            "exitPeriod": self.exit_period,
            "upper": upper,
            "lower": lower,
        }
        return signals, indicators


class TrendPullbackStrategy(BaseStrategy):
    """Uptrend pullback strategy: buy short-term RSI dips while Close > Trend SMA."""

    name = "Trend Pullback (SMA + RSI)"

    def __init__(
        self,
        trend_period: int = 100,
        rsi_period: int = 5,
        rsi_buy: float = 30.0,
        exit_ma_period: int = 10,
    ) -> None:
        self.trend_period = max(20, int(trend_period))
        self.rsi_period = max(2, int(rsi_period))
        self.rsi_buy = float(rsi_buy)
        self.exit_ma_period = max(3, int(exit_ma_period))

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        close = df["close"].astype(float)
        trend_ma = close.rolling(window=self.trend_period, min_periods=self.trend_period).mean()
        exit_ma = close.rolling(window=self.exit_ma_period, min_periods=self.exit_ma_period).mean()
        rsi = RSIMeanReversionStrategy._wilder_rsi(close, self.rsi_period)

        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (close > trend_ma) & (rsi <= self.rsi_buy)
        sell_cond = (close > exit_ma) | (close < trend_ma * 0.95)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "trend_pullback",
            "trendPeriod": self.trend_period,
            "exitMaPeriod": self.exit_ma_period,
            "rsiPeriod": self.rsi_period,
            "rsiBuy": self.rsi_buy,
            "trendMa": trend_ma,
            "exitMa": exit_ma,
            "rsi": rsi,
        }
        return signals, indicators


class BollingerRSIStrategy(BaseStrategy):
    """Mean-reversion strategy combining Bollinger Bands and Wilder RSI."""

    name = "Bollinger + RSI"

    def __init__(
        self,
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        rsi_buy: float = 35.0,
        rsi_sell: float = 70.0,
    ) -> None:
        self.bb_period = max(5, int(bb_period))
        self.bb_std = max(0.5, float(bb_std))
        self.rsi_period = max(2, int(rsi_period))
        self.rsi_buy = float(rsi_buy)
        self.rsi_sell = float(rsi_sell)

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        close = df["close"].astype(float)
        low = df["low"].astype(float)

        bb_mid = close.rolling(window=self.bb_period, min_periods=self.bb_period).mean()
        sd = close.rolling(window=self.bb_period, min_periods=self.bb_period).std(ddof=0)
        bb_upper = bb_mid + self.bb_std * sd
        bb_lower = bb_mid - self.bb_std * sd
        rsi = RSIMeanReversionStrategy._wilder_rsi(close, self.rsi_period)

        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (low <= bb_lower) & (rsi <= self.rsi_buy)
        sell_cond = (close >= bb_upper) | (rsi >= self.rsi_sell)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "bb_rsi",
            "bbPeriod": self.bb_period,
            "bbStd": self.bb_std,
            "rsiPeriod": self.rsi_period,
            "rsiBuy": self.rsi_buy,
            "rsiSell": self.rsi_sell,
            "bbUpper": bb_upper,
            "bbMid": bb_mid,
            "bbLower": bb_lower,
            "rsi": rsi,
        }
        return signals, indicators


class MACDTrendStrategy(BaseStrategy):
    """MACD crossover filtered by long-term EMA trend for strong drawdown protection."""

    name = "MACD + Trend EMA"

    def __init__(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
        trend_period: int = 100,
    ) -> None:
        self.fast_period = max(2, int(fast_period))
        self.slow_period = max(self.fast_period + 1, int(slow_period))
        self.signal_period = max(2, int(signal_period))
        self.trend_period = max(10, int(trend_period))

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        close = df["close"].astype(float)
        ema_fast = close.ewm(span=self.fast_period, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow_period, adjust=False).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=self.signal_period, adjust=False).mean()
        macd_hist = macd - macd_signal
        trend_ema = close.ewm(span=self.trend_period, adjust=False).mean()

        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (macd.shift(1) <= macd_signal.shift(1)) & (macd > macd_signal) & (close > trend_ema)
        sell_cond = (macd.shift(1) >= macd_signal.shift(1)) & (macd < macd_signal)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "macd_trend",
            "fastLen": self.fast_period,
            "slowLen": self.slow_period,
            "signalLen": self.signal_period,
            "trendPeriod": self.trend_period,
            "trendEma": trend_ema,
            "macd": macd,
            "macdSignal": macd_signal,
            "macdHist": macd_hist,
        }
        return signals, indicators


class EMACrossoverStrategy(BaseStrategy):
    """Dual Exponential Moving Average crossover strategy (reacts faster than SMA)."""

    name = "EMA Crossover"

    def __init__(self, fast_period: int = 9, slow_period: int = 21) -> None:
        self.fast_period = max(2, int(fast_period))
        self.slow_period = max(self.fast_period + 1, int(slow_period))

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        close = df["close"].astype(float)
        ema_fast = close.ewm(span=self.fast_period, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow_period, adjust=False).mean()

        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (ema_fast.shift(1) <= ema_slow.shift(1)) & (ema_fast > ema_slow)
        sell_cond = (ema_fast.shift(1) >= ema_slow.shift(1)) & (ema_fast < ema_slow)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "ema_cross",
            "fastLen": self.fast_period,
            "slowLen": self.slow_period,
            "emaFast": ema_fast,
            "emaSlow": ema_slow,
        }
        return signals, indicators


class IchimokuStrategy(BaseStrategy):
    """Causal Ichimoku Kinko Hyo strategy evaluating past cloud at bar t (zero look-ahead)."""

    name = "Ichimoku Cloud"

    def __init__(
        self, tenkan_period: int = 9, kijun_period: int = 26, senkou_b_period: int = 52
    ) -> None:
        self.tenkan_period = max(3, int(tenkan_period))
        self.kijun_period = max(self.tenkan_period + 1, int(kijun_period))
        self.senkou_b_period = max(self.kijun_period + 1, int(senkou_b_period))

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        tenkan = (
            high.rolling(self.tenkan_period, min_periods=self.tenkan_period).max()
            + low.rolling(self.tenkan_period, min_periods=self.tenkan_period).min()
        ) / 2.0
        kijun = (
            high.rolling(self.kijun_period, min_periods=self.kijun_period).max()
            + low.rolling(self.kijun_period, min_periods=self.kijun_period).min()
        ) / 2.0
        span_a = ((tenkan + kijun) / 2.0).shift(self.kijun_period)
        span_b = (
            (
                high.rolling(self.senkou_b_period, min_periods=self.senkou_b_period).max()
                + low.rolling(self.senkou_b_period, min_periods=self.senkou_b_period).min()
            )
            / 2.0
        ).shift(self.kijun_period)

        cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
        cloud_bottom = pd.concat([span_a, span_b], axis=1).min(axis=1)

        signals = pd.Series(0, index=df.index, dtype=int)
        tk_cross_up = (tenkan.shift(1) <= kijun.shift(1)) & (tenkan > kijun) & (close > cloud_top)
        cloud_breakout = (close.shift(1) <= cloud_top.shift(1)) & (close > cloud_top) & (tenkan >= kijun)
        buy_cond = tk_cross_up | cloud_breakout
        sell_cond = (close < cloud_bottom) | ((tenkan.shift(1) >= kijun.shift(1)) & (tenkan < kijun))
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "ichimoku",
            "tenkanPeriod": self.tenkan_period,
            "kijunPeriod": self.kijun_period,
            "senkouBPeriod": self.senkou_b_period,
            "tenkan": tenkan,
            "kijun": kijun,
            "spanA": span_a,
            "spanB": span_b,
        }
        return signals, indicators


class SuperTrendStrategy(BaseStrategy):
    """ATR-based trailing trend-following SuperTrend strategy."""

    name = "SuperTrend (ATR)"

    def __init__(self, atr_period: int = 10, multiplier: float = 3.0) -> None:
        self.atr_period = max(3, int(atr_period))
        self.multiplier = max(0.5, float(multiplier))

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        prev_close = close.shift(1)
        tr = pd.concat(
            [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        atr = tr.ewm(alpha=1.0 / self.atr_period, min_periods=self.atr_period, adjust=False).mean()

        hl2 = (high + low) / 2.0
        basic_upper = (hl2 + self.multiplier * atr).to_numpy(dtype=float)
        basic_lower = (hl2 - self.multiplier * atr).to_numpy(dtype=float)
        close_arr = close.to_numpy(dtype=float)
        hl2_arr = hl2.to_numpy(dtype=float)
        n = len(close_arr)

        final_upper = np.full(n, np.nan, dtype=float)
        final_lower = np.full(n, np.nan, dtype=float)
        st_up = np.full(n, np.nan, dtype=float)
        st_down = np.full(n, np.nan, dtype=float)
        sig_arr = np.zeros(n, dtype=int)

        valid_indices = np.flatnonzero(~np.isnan(basic_upper) & ~np.isnan(basic_lower))
        if len(valid_indices) > 0:
            first_idx = int(valid_indices[0])
            final_upper[first_idx] = basic_upper[first_idx]
            final_lower[first_idx] = basic_lower[first_idx]
            direction = 1 if close_arr[first_idx] >= hl2_arr[first_idx] else -1
            if direction == 1:
                st_up[first_idx] = final_lower[first_idx]
            else:
                st_down[first_idx] = final_upper[first_idx]

            for i in range(first_idx + 1, n):
                bu = basic_upper[i]
                bl = basic_lower[i]
                if bu < final_upper[i - 1] or close_arr[i - 1] > final_upper[i - 1]:
                    final_upper[i] = bu
                else:
                    final_upper[i] = final_upper[i - 1]

                if bl > final_lower[i - 1] or close_arr[i - 1] < final_lower[i - 1]:
                    final_lower[i] = bl
                else:
                    final_lower[i] = final_lower[i - 1]

                prev_dir = direction
                if prev_dir == 1:
                    direction = -1 if close_arr[i] < final_lower[i] else 1
                else:
                    direction = 1 if close_arr[i] > final_upper[i] else -1

                if direction == 1:
                    st_up[i] = final_lower[i]
                    if prev_dir == -1:
                        sig_arr[i] = 1
                else:
                    st_down[i] = final_upper[i]
                    if prev_dir == 1:
                        sig_arr[i] = -1

        signals = pd.Series(sig_arr, index=df.index, dtype=int)
        indicators = {
            "type": "supertrend",
            "atrPeriod": self.atr_period,
            "multiplier": self.multiplier,
            "stUp": pd.Series(st_up, index=df.index),
            "stDown": pd.Series(st_down, index=df.index),
        }
        return signals, indicators


class StochasticStrategy(BaseStrategy):
    """Slow Stochastic (%K/%D) oscillator crossover in oversold/overbought zones."""

    name = "Stochastic (%K/%D)"

    def __init__(
        self,
        k_period: int = 14,
        d_period: int = 3,
        oversold: float = 20.0,
        overbought: float = 80.0,
    ) -> None:
        self.k_period = max(3, int(k_period))
        self.d_period = max(2, int(d_period))
        self.oversold = float(oversold)
        self.overbought = float(overbought)

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        ll = low.rolling(window=self.k_period, min_periods=self.k_period).min()
        hh = high.rolling(window=self.k_period, min_periods=self.k_period).max()
        raw_k = 100.0 * (close - ll) / (hh - ll).replace(0.0, np.nan)
        stoch_k = raw_k.rolling(window=3, min_periods=3).mean()
        stoch_d = stoch_k.rolling(window=self.d_period, min_periods=self.d_period).mean()

        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (
            (stoch_k.shift(1) <= stoch_d.shift(1))
            & (stoch_k > stoch_d)
            & (stoch_k.shift(1) <= self.oversold)
        )
        sell_cond = (
            (stoch_k.shift(1) >= stoch_d.shift(1))
            & (stoch_k < stoch_d)
            & (stoch_k.shift(1) >= self.overbought)
        )
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "stochastic",
            "kPeriod": self.k_period,
            "dPeriod": self.d_period,
            "oversold": self.oversold,
            "overbought": self.overbought,
            "stochK": stoch_k,
            "stochD": stoch_d,
        }
        return signals, indicators


class ADXDmiStrategy(BaseStrategy):
    """Directional Movement (+DI / -DI) trend strategy filtered by Wilder ADX strength."""

    name = "ADX + DMI"

    def __init__(self, period: int = 14, adx_threshold: float = 25.0) -> None:
        self.period = max(3, int(period))
        self.adx_threshold = max(10.0, float(adx_threshold))

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        prev_close = close.shift(1)
        tr = pd.concat(
            [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = pd.Series(
            np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
            index=df.index,
            dtype=float,
        )
        minus_dm = pd.Series(
            np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
            index=df.index,
            dtype=float,
        )

        atr = tr.ewm(alpha=1.0 / self.period, min_periods=self.period, adjust=False).mean().replace(0.0, np.nan)
        plus_di = 100.0 * (
            plus_dm.ewm(alpha=1.0 / self.period, min_periods=self.period, adjust=False).mean() / atr
        )
        minus_di = 100.0 * (
            minus_dm.ewm(alpha=1.0 / self.period, min_periods=self.period, adjust=False).mean() / atr
        )

        di_sum = (plus_di + minus_di).replace(0.0, np.nan)
        dx = 100.0 * (plus_di - minus_di).abs() / di_sum
        adx = dx.ewm(alpha=1.0 / self.period, min_periods=self.period, adjust=False).mean()

        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (
            (adx >= self.adx_threshold)
            & (plus_di > minus_di)
            & ((plus_di.shift(1) <= minus_di.shift(1)) | (adx.shift(1) < self.adx_threshold))
        )
        sell_cond = (plus_di.shift(1) >= minus_di.shift(1)) & (plus_di < minus_di)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "adx_dmi",
            "period": self.period,
            "adxThreshold": self.adx_threshold,
            "adx": adx,
            "plusDi": plus_di,
            "minusDi": minus_di,
        }
        return signals, indicators


class MFIStrategy(BaseStrategy):
    """Money Flow Index (volume-weighted RSI) mean-reversion strategy."""

    name = "MFI (Dòng tiền)"

    def __init__(
        self, period: int = 14, oversold: float = 20.0, overbought: float = 80.0
    ) -> None:
        self.period = max(3, int(period))
        self.oversold = float(oversold)
        self.overbought = float(overbought)

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        tp = (high + low + close) / 3.0
        rmf = tp * volume
        tp_diff = tp.diff()

        pos_mf = rmf.where(tp_diff > 0.0, 0.0).rolling(window=self.period, min_periods=self.period).sum()
        neg_mf = rmf.where(tp_diff < 0.0, 0.0).rolling(window=self.period, min_periods=self.period).sum()

        mfi = 100.0 - (100.0 / (1.0 + pos_mf / neg_mf.replace(0.0, np.nan)))
        mfi = mfi.where(~((neg_mf == 0.0) & (pos_mf > 0.0)), 100.0)
        mfi = mfi.where(~((neg_mf == 0.0) & (pos_mf == 0.0)), 50.0)
        mfi.iloc[: self.period] = np.nan

        prev_mfi = mfi.shift(1)
        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (prev_mfi <= self.oversold) & (mfi > self.oversold)
        sell_cond = (prev_mfi >= self.overbought) & (mfi < self.overbought)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "mfi",
            "period": self.period,
            "oversold": self.oversold,
            "overbought": self.overbought,
            "mfi": mfi,
        }
        return signals, indicators


class CCIStrategy(BaseStrategy):
    """Commodity Channel Index momentum-reversal strategy with vectorized MAD."""

    name = "CCI"

    def __init__(
        self, period: int = 20, buy_level: float = -100.0, sell_level: float = 100.0
    ) -> None:
        self.period = max(3, int(period))
        self.buy_level = float(buy_level)
        self.sell_level = float(sell_level)

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        tp = (df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3.0
        tp_sma = tp.rolling(window=self.period, min_periods=self.period).mean()
        tp_arr = tp.to_numpy(dtype=float)

        mad_arr = np.full(len(tp_arr), np.nan, dtype=float)
        if len(tp_arr) >= self.period:
            win = np.lib.stride_tricks.sliding_window_view(tp_arr, self.period)
            win_mean = np.mean(win, axis=1, keepdims=True)
            mad_arr[self.period - 1 :] = np.mean(np.abs(win - win_mean), axis=1)

        mad = pd.Series(mad_arr, index=df.index).replace(0.0, np.nan)
        cci = (tp - tp_sma) / (0.015 * mad)

        prev_cci = cci.shift(1)
        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (prev_cci <= self.buy_level) & (cci > self.buy_level)
        sell_cond = (prev_cci >= self.sell_level) & (cci < self.sell_level)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "cci",
            "period": self.period,
            "buyLevel": self.buy_level,
            "sellLevel": self.sell_level,
            "cci": cci,
        }
        return signals, indicators


class OBVTrendStrategy(BaseStrategy):
    """On-Balance Volume + Price EMA trend confirmation strategy."""

    name = "OBV + EMA"

    def __init__(self, obv_ma_period: int = 20, price_ma_period: int = 20) -> None:
        self.obv_ma_period = max(3, int(obv_ma_period))
        self.price_ma_period = max(3, int(price_ma_period))

    def generate_signals(self, df: pd.DataFrame) -> tuple[pd.Series, dict[str, Any]]:
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        direction = np.sign(close.diff().fillna(0.0))
        obv = (direction * volume).cumsum()
        obv_ema = obv.ewm(span=self.obv_ma_period, adjust=False).mean()
        price_ema = close.ewm(span=self.price_ma_period, adjust=False).mean()

        signals = pd.Series(0, index=df.index, dtype=int)
        buy_cond = (
            (obv > obv_ema)
            & (close > price_ema)
            & ((obv.shift(1) <= obv_ema.shift(1)) | (close.shift(1) <= price_ema.shift(1)))
        )
        sell_cond = (obv < obv_ema) & (close < price_ema)
        signals.loc[buy_cond] = 1
        signals.loc[sell_cond] = -1

        indicators = {
            "type": "obv_trend",
            "obvMaPeriod": self.obv_ma_period,
            "priceMaPeriod": self.price_ma_period,
            "priceEma": price_ema,
            "obv": obv,
            "obvEma": obv_ema,
        }
        return signals, indicators


def get_strategy(strategy_key: str, params: dict[str, Any] | None = None) -> BaseStrategy:
    """Factory returning the requested strategy instance."""
    key = (strategy_key or "sma").strip().lower()
    p = params or {}
    if key == "sma":
        return SMACrossoverStrategy(
            fast_period=p.get("fast", p.get("fast_period", 10)),
            slow_period=p.get("slow", p.get("slow_period", 30)),
        )
    if key == "ema_cross":
        return EMACrossoverStrategy(
            fast_period=p.get("fast", p.get("fast_period", 9)),
            slow_period=p.get("slow", p.get("slow_period", 21)),
        )
    if key == "rsi":
        return RSIMeanReversionStrategy(
            period=p.get("period", 14),
            oversold=p.get("oversold", 30),
            overbought=p.get("overbought", 70),
        )
    if key == "donchian":
        return DonchianBreakoutStrategy(
            entry_period=p.get("entryPeriod", p.get("entry_period", 20)),
            exit_period=p.get("exitPeriod", p.get("exit_period", 10)),
        )
    if key == "trend_pullback":
        return TrendPullbackStrategy(
            trend_period=p.get("trendPeriod", p.get("trend_period", 100)),
            rsi_period=p.get("rsiPeriod", p.get("rsi_period", 5)),
            rsi_buy=p.get("rsiBuy", p.get("rsi_buy", 30)),
            exit_ma_period=p.get("exitMaPeriod", p.get("exit_ma_period", 10)),
        )
    if key == "bb_rsi":
        return BollingerRSIStrategy(
            bb_period=p.get("bbPeriod", p.get("bb_period", 20)),
            bb_std=p.get("bbStd", p.get("bb_std", 2.0)),
            rsi_period=p.get("rsiPeriod", p.get("rsi_period", 14)),
            rsi_buy=p.get("rsiBuy", p.get("rsi_buy", 35)),
            rsi_sell=p.get("rsiSell", p.get("rsi_sell", 70)),
        )
    if key == "macd_trend":
        return MACDTrendStrategy(
            fast_period=p.get("fast", p.get("fast_period", 12)),
            slow_period=p.get("slow", p.get("slow_period", 26)),
            signal_period=p.get("signal", p.get("signal_period", 9)),
            trend_period=p.get("trendPeriod", p.get("trend_period", 100)),
        )
    if key == "ichimoku":
        return IchimokuStrategy(
            tenkan_period=p.get("tenkan", p.get("tenkan_period", 9)),
            kijun_period=p.get("kijun", p.get("kijun_period", 26)),
            senkou_b_period=p.get("senkouB", p.get("senkou_b_period", 52)),
        )
    if key == "supertrend":
        return SuperTrendStrategy(
            atr_period=p.get("atrPeriod", p.get("atr_period", 10)),
            multiplier=p.get("multiplier", 3.0),
        )
    if key == "stochastic":
        return StochasticStrategy(
            k_period=p.get("kPeriod", p.get("k_period", 14)),
            d_period=p.get("dPeriod", p.get("d_period", 3)),
            oversold=p.get("oversold", 20),
            overbought=p.get("overbought", 80),
        )
    if key == "adx_dmi":
        return ADXDmiStrategy(
            period=p.get("period", 14),
            adx_threshold=p.get("adxThreshold", p.get("adx_threshold", 25)),
        )
    if key == "mfi":
        return MFIStrategy(
            period=p.get("period", 14),
            oversold=p.get("oversold", 20),
            overbought=p.get("overbought", 80),
        )
    if key == "cci":
        return CCIStrategy(
            period=p.get("period", 20),
            buy_level=p.get("buyLevel", p.get("buy_level", -100)),
            sell_level=p.get("sellLevel", p.get("sell_level", 100)),
        )
    if key == "obv_trend":
        return OBVTrendStrategy(
            obv_ma_period=p.get("obvMaPeriod", p.get("obv_ma_period", 20)),
            price_ma_period=p.get("priceMaPeriod", p.get("price_ma_period", 20)),
        )
    raise ValueError(f"Chiến lược không được hỗ trợ: {strategy_key!r}")
