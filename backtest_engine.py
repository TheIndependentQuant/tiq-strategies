"""
backtest_engine.py
TIQ | Shared Backtesting Engine
--------------------------------
Used by all 50 strategies. Write once, reuse everywhere.

Usage:
    from backtest_engine import load_data, run_backtest, print_summary, plot_equity_curve
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf


# ── Data ─────────────────────────────────────────────────────────────────────

def load_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch OHLC data and calculate ATR(14)."""
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True)
    df  = raw[['Open', 'High', 'Low', 'Close']].copy()
    df.dropna(inplace=True)

    # ATR(14)
    hl  = df['High'] - df['Low']
    hc  = (df['High'] - df['Close'].shift()).abs()
    lc  = (df['Low']  - df['Close'].shift()).abs()
    tr  = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14).mean()

    df.dropna(inplace=True)
    print(f"Loaded {len(df)} bars | {df.index[0].date()} → {df.index[-1].date()}")
    return df


# ── Backtest ──────────────────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame, strategy_fn, params: dict) -> pd.DataFrame:
    """
    Run a backtest against any strategy that implements generate_signal().

    Parameters
    ----------
    df          : OHLC + ATR DataFrame from load_data()
    strategy_fn : a strategy module with a generate_signal(df, params) function
    params      : strategy-specific parameter dict

    Returns
    -------
    DataFrame of completed trades with columns:
        entry_date, exit_date, direction, entry_price,
        exit_price, exit_reason, pnl_pips
    """
    trades      = []
    in_trade    = False
    direction   = None
    entry_price = 0.0
    stop_loss   = 0.0
    take_profit = 0.0
    entry_date  = None

    sl_mult = params.get('sl_atr_mult', 1.5)
    tp_mult = params.get('tp_atr_mult', 2.0)

    for i in range(1, len(df)):
        row  = df.iloc[i]
        prev = df.iloc[i - 1]
        date = df.index[i]

        # ── Manage open trade ───────────────────────────────────────────────
        if in_trade:
            exit_price  = None
            exit_reason = None

            if direction == 'long':
                if row['Low'] <= stop_loss:
                    exit_price, exit_reason = stop_loss, 'SL'
                elif row['High'] >= take_profit:
                    exit_price, exit_reason = take_profit, 'TP'

            elif direction == 'short':
                if row['High'] >= stop_loss:
                    exit_price, exit_reason = stop_loss, 'SL'
                elif row['Low'] <= take_profit:
                    exit_price, exit_reason = take_profit, 'TP'

            # Check for opposite signal exit
            if exit_price is None:
                sig = strategy_fn.generate_signal(df.iloc[:i + 1], params)
                if sig['signal'] and sig['direction'] != direction:
                    exit_price  = row['Open']
                    exit_reason = 'Signal'

            if exit_price is not None:
                pnl = (exit_price - entry_price) if direction == 'long' \
                      else (entry_price - exit_price)
                trades.append({
                    'entry_date' : entry_date,
                    'exit_date'  : date,
                    'direction'  : direction,
                    'entry_price': entry_price,
                    'exit_price' : exit_price,
                    'exit_reason': exit_reason,
                    'pnl_pips'   : round(pnl * 10000, 1)
                })
                in_trade = False

        # ── Check for new signal ────────────────────────────────────────────
        if not in_trade:
            sig = strategy_fn.generate_signal(df.iloc[:i + 1], params)
            if sig['signal']:
                atr         = prev['ATR']
                direction   = sig['direction']
                entry_price = row['Open']
                entry_date  = date

                if direction == 'long':
                    stop_loss   = entry_price - sl_mult * atr
                    take_profit = entry_price + tp_mult * atr
                else:
                    stop_loss   = entry_price + sl_mult * atr
                    take_profit = entry_price - tp_mult * atr

                in_trade = True

    return pd.DataFrame(trades)


# ── Performance ───────────────────────────────────────────────────────────────

def print_summary(results: pd.DataFrame, strategy_name: str):
    """Print a standard performance summary."""
    if len(results) == 0:
        print("No completed trades.")
        return

    winners = results[results['pnl_pips'] > 0]
    losers  = results[results['pnl_pips'] <= 0]

    win_rate      = len(winners) / len(results) * 100
    avg_win       = winners['pnl_pips'].mean() if len(winners) > 0 else 0
    avg_loss      = losers['pnl_pips'].mean()  if len(losers)  > 0 else 0
    profit_factor = (winners['pnl_pips'].sum() / abs(losers['pnl_pips'].sum())
                     if len(losers) > 0 else float('inf'))
    avg_r         = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    total_pips    = results['pnl_pips'].sum()

    print('=' * 45)
    print(f'  PHASE 5 — PERFORMANCE EVALUATION')
    print(f'  {strategy_name}')
    print(f'  CRISP-TIQ™ | The Independent Quant')
    print('=' * 45)
    print(f'  Total Trades     : {len(results)}')
    print(f'  Win Rate         : {win_rate:.1f}%')
    print(f'  Avg Win  (pips)  : {avg_win:.1f}')
    print(f'  Avg Loss (pips)  : {avg_loss:.1f}')
    print(f'  Avg R            : {avg_r:.2f}')
    print(f'  Profit Factor    : {profit_factor:.2f}')
    print(f'  Total PnL (pips) : {total_pips:.1f}')
    print('=' * 45)
    print(f"\nExit breakdown:\n{results['exit_reason'].value_counts().to_string()}")


# ── Equity Curve ──────────────────────────────────────────────────────────────

def plot_equity_curve(df: pd.DataFrame, results: pd.DataFrame,
                      strategy_name: str, fast_col: str = None,
                      slow_col: str = None, save_path: str = None):
    """
    Plot price (with optional indicator overlays) and cumulative equity curve.

    Parameters
    ----------
    df            : OHLC DataFrame with indicators
    results       : trade results from run_backtest()
    strategy_name : display name for the chart title
    fast_col      : optional column name to overlay on price (e.g. 'SMA_fast')
    slow_col      : optional column name to overlay on price (e.g. 'SMA_slow')
    save_path     : if provided, saves chart to this path
    """
    if len(results) == 0:
        print("No trades to plot.")
        return

    results = results.copy()
    results['cumulative_pips'] = results['pnl_pips'].cumsum()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(f'{strategy_name} | EURUSD Daily | CRISP-TIQ™',
                 fontsize=13, fontweight='bold', color='white')
    fig.patch.set_facecolor('#0f0f23')

    # Price + optional indicator overlays
    ax1 = axes[0]
    ax1.plot(df.index, df['Close'], color='#888888', linewidth=0.8, label='EURUSD')
    if fast_col and fast_col in df.columns:
        ax1.plot(df.index, df[fast_col], color='#f39c12', linewidth=1.5, label=fast_col)
    if slow_col and slow_col in df.columns:
        ax1.plot(df.index, df[slow_col], color='#3498db', linewidth=1.5, label=slow_col)
    ax1.set_facecolor('#1a1a2e')
    ax1.tick_params(colors='#aaaaaa')
    ax1.set_ylabel('Price', color='#aaaaaa')
    ax1.legend(loc='upper left', fontsize=9, facecolor='#1a1a2e', labelcolor='white')
    for spine in ax1.spines.values():
        spine.set_color('#333')

    # Equity curve
    ax2 = axes[1]
    final_pips = results['cumulative_pips'].iloc[-1]
    color = '#2ecc71' if final_pips > 0 else '#e74c3c'
    ax2.plot(range(len(results)), results['cumulative_pips'], color=color, linewidth=2)
    ax2.axhline(0, color='#555', linestyle='--', linewidth=0.8)
    ax2.fill_between(range(len(results)), results['cumulative_pips'], 0,
                     where=results['cumulative_pips'] >= 0, alpha=0.15, color='#2ecc71')
    ax2.fill_between(range(len(results)), results['cumulative_pips'], 0,
                     where=results['cumulative_pips'] <  0, alpha=0.15, color='#e74c3c')
    ax2.set_facecolor('#1a1a2e')
    ax2.tick_params(colors='#aaaaaa')
    ax2.set_xlabel('Trade #', color='#aaaaaa')
    ax2.set_ylabel('Cumulative Pips', color='#aaaaaa')
    for spine in ax2.spines.values():
        spine.set_color('#333')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0f0f23')
        print(f'Saved: {save_path}')

    plt.show()
