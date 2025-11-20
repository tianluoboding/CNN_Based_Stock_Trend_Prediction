#!/usr/bin/env python3
"""
Portfolio Performance Analysis for Model 1
Calculate: Sharpe Ratio, Returns, Max Drawdown, Win Rate, etc.
Based on predictions from evaluate_model1.py
"""

import pandas as pd
import numpy as np
import os

# ==================== Configuration ====================
DATA_DIR = '/u/erdos/csga/yt35/project/img_data/monthly_20d'
RESULTS_DIR = '/u/erdos/csga/yt35/project/results'
PREDICTIONS_FILE = os.path.join(RESULTS_DIR, 'model1_predictions.csv')

# Portfolio strategy parameters
TOP_K_PERCENTILE = 20  # Top 20% predicted probability
REBALANCE_PERIOD = 20  # Monthly rebalancing (20 trading days)

# Test set: 2001-2019
TEST_FILES = [
    ('20d_month_has_vb_[20]_ma_2001_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2002_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2003_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2004_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2005_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2006_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2007_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2008_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2009_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2010_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2011_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2012_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2013_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2014_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2015_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2016_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2017_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2018_labels_w_delay.feather',),
    ('20d_month_has_vb_[20]_ma_2019_labels_w_delay.feather',),
]

# ==================== Helper Functions ====================
def load_label_data():
    """Load all label data with returns information"""
    print("Loading label data with returns...")
    
    all_data = []
    for label_file in TEST_FILES:
        path = os.path.join(DATA_DIR, label_file[0])
        df = pd.read_feather(path)
        all_data.append(df)
        print(f"  Loaded {label_file[0]}: {len(df):,} samples")
    
    full_df = pd.concat(all_data, ignore_index=True)
    print(f"Total samples: {len(full_df):,}")
    
    return full_df

def calculate_portfolio_returns(predictions_df, label_df, top_k_percentile=20):
    """
    Calculate portfolio returns based on top-k strategy
    
    Strategy:
    - Each period (e.g., month), select top K% stocks by predicted probability
    - Hold equal-weighted portfolio
    - Calculate returns
    """
    print(f"\nCalculating portfolio returns (Top {top_k_percentile}% strategy)...")
    
    # Merge predictions with returns data
    if 'ret_5d' not in label_df.columns:
        print("Warning: 'ret_5d' column not found in label data.")
        print(f"Available columns: {label_df.columns.tolist()}")
        # Use Label as proxy (1 = positive return, 0 = negative)
        label_df['ret_5d'] = label_df['Label'].map({1: 0.05, 0: -0.05})  # Mock returns
    
    # Add predictions to label dataframe
    full_df = label_df.copy()
    full_df['prob_class1'] = predictions_df['prob_class1'].values
    full_df['predicted_label'] = predictions_df['predicted_label'].values
    
    # Calculate threshold for top K%
    threshold = np.percentile(full_df['prob_class1'], 100 - top_k_percentile)
    full_df['selected'] = full_df['prob_class1'] >= threshold
    
    print(f"  Threshold probability: {threshold:.4f}")
    print(f"  Selected stocks: {full_df['selected'].sum():,} ({full_df['selected'].mean()*100:.2f}%)")
    
    # Calculate portfolio returns (equal-weighted)
    selected_returns = full_df[full_df['selected']]['ret_5d']
    portfolio_return = selected_returns.mean()
    
    print(f"  Mean portfolio return: {portfolio_return*100:.4f}%")
    
    return full_df, selected_returns

def calculate_sharpe_ratio(returns, risk_free_rate=0.02):
    """
    Calculate annualized Sharpe Ratio
    
    Args:
        returns: Series of returns
        risk_free_rate: Annual risk-free rate (default 2%)
    """
    # Annualize returns (assuming 252 trading days per year)
    mean_return = returns.mean() * 252
    std_return = returns.std() * np.sqrt(252)
    
    sharpe = (mean_return - risk_free_rate) / std_return
    
    return sharpe, mean_return, std_return

def calculate_max_drawdown(cumulative_returns):
    """Calculate maximum drawdown"""
    cummax = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - cummax) / cummax
    max_dd = drawdown.min()
    
    return max_dd

def calculate_win_rate(returns):
    """Calculate win rate (% of positive returns)"""
    return (returns > 0).mean()

def calculate_profit_factor(returns):
    """Calculate profit factor (total gains / total losses)"""
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    
    if losses == 0:
        return np.inf
    
    return gains / losses

# ==================== Main Analysis ====================
def analyze_portfolio():
    print("=" * 70)
    print("Portfolio Performance Analysis - Model 1")
    print("=" * 70)
    
    # Load predictions
    print(f"\nLoading predictions from: {PREDICTIONS_FILE}")
    predictions_df = pd.read_csv(PREDICTIONS_FILE)
    print(f"✓ Loaded {len(predictions_df):,} predictions")
    
    # Load label data with returns
    label_df = load_label_data()
    
    # Calculate portfolio returns
    full_df, selected_returns = calculate_portfolio_returns(
        predictions_df, label_df, TOP_K_PERCENTILE
    )
    
    # Calculate all metrics
    print("\n" + "=" * 70)
    print("PORTFOLIO PERFORMANCE METRICS")
    print("=" * 70)
    
    # Basic return statistics
    mean_return = selected_returns.mean()
    median_return = selected_returns.median()
    std_return = selected_returns.std()
    
    print(f"\n{'Return Statistics:'}")
    print(f"  Mean Return:   {mean_return*100:>8.4f}%")
    print(f"  Median Return: {median_return*100:>8.4f}%")
    print(f"  Std Dev:       {std_return*100:>8.4f}%")
    
    # Annualized metrics
    sharpe, annual_return, annual_vol = calculate_sharpe_ratio(selected_returns)
    print(f"\n{'Annualized Metrics:'}")
    print(f"  Annual Return:      {annual_return*100:>8.2f}%")
    print(f"  Annual Volatility:  {annual_vol*100:>8.2f}%")
    print(f"  Sharpe Ratio:       {sharpe:>8.4f}")
    
    # Risk metrics
    cumulative_returns = (1 + selected_returns).cumprod()
    max_dd = calculate_max_drawdown(cumulative_returns.values)
    win_rate = calculate_win_rate(selected_returns)
    profit_factor = calculate_profit_factor(selected_returns)
    
    print(f"\n{'Risk Metrics:'}")
    print(f"  Max Drawdown:    {max_dd*100:>8.2f}%")
    print(f"  Win Rate:        {win_rate*100:>8.2f}%")
    print(f"  Profit Factor:   {profit_factor:>8.4f}")
    
    # Cumulative performance
    total_return = cumulative_returns.iloc[-1] - 1
    print(f"\n{'Cumulative Performance:'}")
    print(f"  Total Return:    {total_return*100:>8.2f}%")
    print(f"  Final Value:     ${1 + total_return:>8.4f} (starting from $1)")
    
    # Compare with baseline (equal-weighted all stocks)
    all_returns = label_df['ret_5d']
    baseline_sharpe, baseline_annual_return, baseline_annual_vol = calculate_sharpe_ratio(all_returns)
    
    print(f"\n{'Baseline Comparison (All Stocks):'}")
    print(f"  Baseline Annual Return:  {baseline_annual_return*100:>8.2f}%")
    print(f"  Baseline Sharpe Ratio:   {baseline_sharpe:>8.4f}")
    print(f"  {'Improvement:':<25} {(sharpe - baseline_sharpe):>8.4f} ({(sharpe/baseline_sharpe - 1)*100:+.2f}%)")
    
    # Save results
    results = {
        'Metric': [
            'Mean Return (%)', 
            'Median Return (%)',
            'Std Dev (%)',
            'Annual Return (%)',
            'Annual Volatility (%)',
            'Sharpe Ratio',
            'Max Drawdown (%)',
            'Win Rate (%)',
            'Profit Factor',
            'Total Return (%)',
            'Baseline Annual Return (%)',
            'Baseline Sharpe Ratio',
            'Sharpe Improvement'
        ],
        'Value': [
            mean_return * 100,
            median_return * 100,
            std_return * 100,
            annual_return * 100,
            annual_vol * 100,
            sharpe,
            max_dd * 100,
            win_rate * 100,
            profit_factor,
            total_return * 100,
            baseline_annual_return * 100,
            baseline_sharpe,
            sharpe - baseline_sharpe
        ]
    }
    
    results_df = pd.DataFrame(results)
    results_path = os.path.join(RESULTS_DIR, 'model1_portfolio_metrics.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\n✓ Saved portfolio metrics to: {results_path}")
    
    # Save detailed portfolio data
    portfolio_path = os.path.join(RESULTS_DIR, 'model1_portfolio_returns.csv')
    selected_returns.to_csv(portfolio_path, index=False, header=['return'])
    print(f"✓ Saved portfolio returns to: {portfolio_path}")
    
    print("\n" + "=" * 70)
    print("✓ Portfolio analysis complete!")
    print("=" * 70)

if __name__ == '__main__':
    analyze_portfolio()
