"""
s01_sma_crossover.py
TIQ | Strategy #1: SMA Crossover (10/50)
-----------------------------------------
Category  : Trend Following
Instrument: EURUSD
Timeframe : Daily

CRISP-TIQ™ Phase 3 — Strategy Engineering
------------------------------------------
Entry Long  : SMA10 crosses above SMA50 → buy next candle open
Entry Short : SMA10 crosses below SMA50 → sell next candle open
Stop Loss   : 1.5 × ATR(14) from entry
Take Profit : 2.0 × ATR(14) from entry (2R)
Signal Exit : Close on opposite crossover

Usage:
    import s01_sma_crossover as strategy
    from backtest_engine import load_data, run_backtest, print_summary, plot_equity_curve

    df      = load_data('EURUSD=X', '2018-01-01', '2024-12-31')
    df      = strategy.add_indicators(df, PARAMS)
    results = run_backtest(df, strategy, PARAMS)
    print_summary(results, strategy.NAME)
    plot_equity_curve(df, results, strategy.NAME,
                      fast_col='SMA_fast', slow_col='SMA_slow')
"""

import pandas as pd

# ── Identity ──────────────────────────────────────────────────────────────────
NAME     = "Strategy #1: SMA Crossover (10/50)"
CATEGORY = "Trend Following"

# ── Default Parameters ────────────────────────────────────────────────────────
PARAMS = {
    'fast'       : 10,
    'slow'       : 50,
    'sl_atr_mult': 1.5,
    'tp_atr_mult': 2.0,
}


# ── Indicators ────────────────────────────────────────────────────────────────

def add_indicators(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Add SMA_fast and SMA_slow columns to the DataFrame."""
    df = df.copy()
    df['SMA_fast'] = df['Close'].rolling(params['fast']).mean()
    df['SMA_slow'] = df['Close'].rolling(params['slow']).mean()
    df.dropna(inplace=True)
    return df


# ── Signal ────────────────────────────────────────────────────────────────────

def generate_signal(df: pd.DataFrame, params: dict) -> dict:
    """
    Detect an SMA crossover on the most recent two bars.

    Returns
    -------
    dict with keys:
        signal    : bool  — True if a trade signal exists
        direction : str   — 'long' | 'short' | None
    """
    no_signal = {'signal': False, 'direction': None}

    if 'SMA_fast' not in df.columns or 'SMA_slow' not in df.columns:
        return no_signal

    if len(df) < 2:
        return no_signal

    curr = df.iloc[-1]
    prev = df.iloc[-2]

    cross_above = (curr['SMA_fast'] >  curr['SMA_slow'] and
                   prev['SMA_fast'] <= prev['SMA_slow'])

    cross_below = (curr['SMA_fast'] <  curr['SMA_slow'] and
                   prev['SMA_fast'] >= prev['SMA_slow'])

    if cross_above:
        return {'signal': True, 'direction': 'long'}
    if cross_below:
        return {'signal': True, 'direction': 'short'}

    return no_signal


# ── Run Standalone ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    from backtest_engine import load_data, run_backtest, print_summary, plot_equity_curve

    df      = load_data('EURUSD=X', '2018-01-01', '2024-12-31')
    df      = add_indicators(df, PARAMS)
    results = run_backtest(df, strategy_fn=None, params=PARAMS)

    # Pass this module as strategy_fn
    import s01_sma_crossover as strategy
    results = run_backtest(df, strategy, PARAMS)

    print_summary(results, NAME)
    plot_equity_curve(df, results, NAME,
                      fast_col='SMA_fast', slow_col='SMA_slow',
                      save_path='strategy_01_equity_curve.png')
