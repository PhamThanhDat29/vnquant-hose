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


def get_strategy(strategy_key: str, params: dict[str, Any] | None = None) -> BaseStrategy:
    """Factory returning the requested strategy instance."""
    key = (strategy_key or "sma").strip().lower()
    p = params or {}
    if key == "sma":
        return SMACrossoverStrategy(
            fast_period=p.get("fast", p.get("fast_period", 10)),
            slow_period=p.get("slow", p.get("slow_period", 30)),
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
    raise ValueError(f"Chiến lược không được hỗ trợ: {strategy_key!r}")
