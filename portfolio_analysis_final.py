#!/usr/bin/env python3
"""
Portfolio Performance Analysis for Model 1
根据论文方法计算Sharpe Ratio、年化收益等指标
"""

import pandas as pd
import numpy as np
import os
import sys

# ==================== Configuration ====================
DATA_DIR = '/u/erdos/csga/yt35/project/img_data/monthly_20d'
RESULTS_DIR = '/u/erdos/csga/yt35/project/results'
PREDICTIONS_FILE = os.path.join(RESULTS_DIR, 'model1_predictions.csv')
OUTPUT_DIR = RESULTS_DIR

# Test set files (与评估脚本一致)
TEST_FILES = [
    'I20_2001_2004_R5_labels.feather',
    'I20_2005_2008_R5_labels.feather',
    'I20_2009_2012_R5_labels.feather',
    'I20_2013_2016_R5_labels.feather',
    'I20_2017_2019_R5_labels.feather',
]

# ==================== Load Data ====================
def load_test_data_with_returns():
    """加载测试集的返回率数据"""
    print("=" * 70)
    print("Loading test data with returns...")
    print("=" * 70)
    
    all_data = []
    for label_file in TEST_FILES:
        path = os.path.join(DATA_DIR, label_file)
        df = pd.read_feather(path)
        all_data.append(df)
        print(f"  Loaded {label_file}: {len(df):,} samples")
    
    full_df = pd.concat(all_data, ignore_index=True)
    print(f"\nTotal samples: {len(full_df):,}")
    print(f"Columns: {full_df.columns.tolist()}")
    print(f"\nDate range: {full_df['Date'].min()} to {full_df['Date'].max()}")
    
    return full_df

def merge_predictions_with_returns(predictions_df, returns_df):
    """合并预测结果和实际收益率"""
    print("\n" + "=" * 70)
    print("Merging predictions with actual returns...")
    print("=" * 70)
    
    # 确保索引一致
    if len(predictions_df) != len(returns_df):
        print(f"⚠️ Warning: Length mismatch!")
        print(f"   Predictions: {len(predictions_df):,}")
        print(f"   Returns data: {len(returns_df):,}")
        # 使用较短的长度
        min_len = min(len(predictions_df), len(returns_df))
        predictions_df = predictions_df.iloc[:min_len].reset_index(drop=True)
        returns_df = returns_df.iloc[:min_len].reset_index(drop=True)
    
    # 合并数据
    merged_df = pd.concat([
        predictions_df.reset_index(drop=True),
        returns_df[['Date', 'StockID', 'Return']].reset_index(drop=True)
    ], axis=1)
    
    print(f"✓ Merged {len(merged_df):,} samples")
    print(f"\nFirst 5 rows:")
    print(merged_df.head())
    
    return merged_df

# ==================== Portfolio Analysis ====================
def create_decile_portfolios(merged_df):
    """
    根据预测概率创建十分位组合（论文方法）
    
    对于每个时期（Date），按预测概率排序分成10组
    """
    print("\n" + "=" * 70)
    print("Creating Decile Portfolios (Paper Method)")
    print("=" * 70)
    
    # 按日期分组，对每一天的股票按预测概率排序
    merged_df['Date'] = pd.to_datetime(merged_df['Date'])
    
    def assign_decile(group):
        # 按prob_class1降序排序
        group = group.sort_values('prob_class1', ascending=False)
        n = len(group)
        decile_size = n // 10
        
        deciles = []
        for i in range(10):
            if i < 9:
                deciles.extend([i+1] * decile_size)
            else:
                # 最后一个decile包含剩余所有样本
                deciles.extend([10] * (n - len(deciles)))
        
        group['decile'] = deciles
        return group
    
    # 对每个日期分别分组
    merged_df = merged_df.groupby('Date', group_keys=False).apply(assign_decile)
    
    print(f"✓ Created 10 decile portfolios")
    print(f"\nDecile distribution:")
    print(merged_df['decile'].value_counts().sort_index())
    
    return merged_df

def calculate_portfolio_metrics(portfolio_df):
    """计算组合的Sharpe Ratio、年化收益等指标"""
    print("\n" + "=" * 70)
    print("Calculating Portfolio Performance Metrics")
    print("=" * 70)
    
    # 按decile分组计算平均收益
    decile_stats = []
    
    for decile in range(1, 11):
        decile_data = portfolio_df[portfolio_df['decile'] == decile]
        
        # 计算平均收益和Sharpe Ratio
        mean_return = decile_data['Return'].mean()
        std_return = decile_data['Return'].std()
        
        # 年化指标 (假设5天一期，一年约252/5=50.4期)
        periods_per_year = 252 / 5
        annual_return = mean_return * periods_per_year
        annual_vol = std_return * np.sqrt(periods_per_year)
        
        # Sharpe Ratio (假设无风险利率=2%)
        risk_free_rate = 0.02
        sharpe = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0
        
        decile_stats.append({
            'Decile': decile,
            'Mean_Return': mean_return,
            'Std_Return': std_return,
            'Annual_Return': annual_return,
            'Annual_Vol': annual_vol,
            'Sharpe_Ratio': sharpe,
            'N_Samples': len(decile_data)
        })
    
    decile_df = pd.DataFrame(decile_stats)
    
    # 计算Long-Short (D10 - D1)
    d10_return = decile_df.loc[decile_df['Decile'] == 10, 'Mean_Return'].values[0]
    d1_return = decile_df.loc[decile_df['Decile'] == 1, 'Mean_Return'].values[0]
    
    d10_samples = portfolio_df[portfolio_df['decile'] == 10]['Return']
    d1_samples = portfolio_df[portfolio_df['decile'] == 1]['Return']
    
    # Long D10, Short D1
    long_short_returns = d10_samples.values[:min(len(d10_samples), len(d1_samples))] - \
                         d1_samples.values[:min(len(d10_samples), len(d1_samples))]
    
    ls_mean = long_short_returns.mean()
    ls_std = long_short_returns.std()
    ls_annual_return = ls_mean * periods_per_year
    ls_annual_vol = ls_std * np.sqrt(periods_per_year)
    ls_sharpe = (ls_annual_return - risk_free_rate) / ls_annual_vol if ls_annual_vol > 0 else 0
    
    # 打印结果
    print(f"\n{'Decile':<10} {'Avg Return':<12} {'Annual Ret':<12} {'Sharpe':<10} {'Samples':<10}")
    print("-" * 60)
    for _, row in decile_df.iterrows():
        decile_label = f"D{row['Decile']}" + (" (Low)" if row['Decile'] == 1 else " (High)" if row['Decile'] == 10 else "")
        print(f"{decile_label:<10} {row['Mean_Return']*100:>10.4f}% {row['Annual_Return']*100:>10.2f}% "
              f"{row['Sharpe_Ratio']:>8.4f} {row['N_Samples']:>10,}")
    
    print("-" * 60)
    print(f"{'H-L':<10} {ls_mean*100:>10.4f}% {ls_annual_return*100:>10.2f}% {ls_sharpe:>8.4f}")
    
    # 与论文对比
    print("\n" + "=" * 70)
    print("Comparison with Paper (I20/R5 Equal Weight)")
    print("=" * 70)
    print(f"\n{'Metric':<20} {'Your Model':<20} {'Paper':<20} {'Gap':<20}")
    print("-" * 80)
    print(f"{'D10 Annual Ret':<20} {decile_df.loc[9, 'Annual_Return']*100:>18.2f}% {0.52:>18.2f}% "
          f"{(decile_df.loc[9, 'Annual_Return']*100 - 0.52):>18.2f}%")
    print(f"{'D10 Sharpe':<20} {decile_df.loc[9, 'Sharpe_Ratio']:>18.4f} {2.76:>18.2f} "
          f"{(decile_df.loc[9, 'Sharpe_Ratio'] - 2.76):>18.4f}")
    print(f"{'H-L Annual Ret':<20} {ls_annual_return*100:>18.2f}% {0.84:>18.2f}% "
          f"{(ls_annual_return*100 - 0.84):>18.2f}%")
    print(f"{'H-L Sharpe':<20} {ls_sharpe:>18.4f} {6.75:>18.2f} "
          f"{(ls_sharpe - 6.75):>18.4f}")
    
    return decile_df, {
        'long_short_return': ls_annual_return,
        'long_short_sharpe': ls_sharpe,
        'long_short_mean': ls_mean
    }

def calculate_cumulative_returns(portfolio_df):
    """计算累计收益曲线"""
    print("\n" + "=" * 70)
    print("Calculating Cumulative Returns")
    print("=" * 70)
    
    # 按日期排序
    portfolio_df = portfolio_df.sort_values('Date')
    
    # 计算D10、D1和H-L的日均收益
    daily_returns = portfolio_df.groupby('Date').apply(
        lambda x: pd.Series({
            'D10_return': x[x['decile'] == 10]['Return'].mean(),
            'D1_return': x[x['decile'] == 1]['Return'].mean(),
        })
    ).fillna(0)
    
    daily_returns['HL_return'] = daily_returns['D10_return'] - daily_returns['D1_return']
    
    # 计算累计收益
    daily_returns['D10_cumret'] = (1 + daily_returns['D10_return']).cumprod() - 1
    daily_returns['D1_cumret'] = (1 + daily_returns['D1_return']).cumprod() - 1
    daily_returns['HL_cumret'] = (1 + daily_returns['HL_return']).cumprod() - 1
    
    print(f"\nCumulative Returns (Final):")
    print(f"  D10 (High): {daily_returns['D10_cumret'].iloc[-1]*100:>8.2f}%")
    print(f"  D1 (Low):   {daily_returns['D1_cumret'].iloc[-1]*100:>8.2f}%")
    print(f"  H-L:        {daily_returns['HL_cumret'].iloc[-1]*100:>8.2f}%")
    
    return daily_returns

# ==================== Main Analysis ====================
def main():
    print("=" * 70)
    print("Portfolio Performance Analysis - Model 1")
    print("Based on Paper's Methodology")
    print("=" * 70)
    
    # 1. Load predictions
    print(f"\nLoading predictions from: {PREDICTIONS_FILE}")
    predictions_df = pd.read_csv(PREDICTIONS_FILE)
    print(f"✓ Loaded {len(predictions_df):,} predictions")
    
    # 2. Load returns data
    returns_df = load_test_data_with_returns()
    
    # 3. Merge
    merged_df = merge_predictions_with_returns(predictions_df, returns_df)
    
    # 4. Create decile portfolios
    portfolio_df = create_decile_portfolios(merged_df)
    
    # 5. Calculate metrics
    decile_stats, ls_metrics = calculate_portfolio_metrics(portfolio_df)
    
    # 6. Calculate cumulative returns
    cum_returns = calculate_cumulative_returns(portfolio_df)
    
    # 7. Save results
    decile_path = os.path.join(OUTPUT_DIR, 'model1_decile_performance.csv')
    decile_stats.to_csv(decile_path, index=False)
    print(f"\n✓ Saved decile performance to: {decile_path}")
    
    cum_returns_path = os.path.join(OUTPUT_DIR, 'model1_cumulative_returns.csv')
    cum_returns.to_csv(cum_returns_path)
    print(f"✓ Saved cumulative returns to: {cum_returns_path}")
    
    # 8. Summary
    print("\n" + "=" * 70)
    print("✓ Portfolio Analysis Complete!")
    print("=" * 70)
    print(f"\nKey Takeaways:")
    print(f"  • Long-Short (H-L) Sharpe Ratio: {ls_metrics['long_short_sharpe']:.4f} (Paper: 6.75)")
    print(f"  • Long-Short Annual Return: {ls_metrics['long_short_return']*100:.2f}% (Paper: 0.84%)")
    
    if ls_metrics['long_short_sharpe'] > 1.0:
        print(f"\n✅ Model shows positive Sharpe Ratio!")
    elif ls_metrics['long_short_sharpe'] > 0:
        print(f"\n⚠️ Model shows weak positive Sharpe Ratio")
    else:
        print(f"\n❌ Model shows negative Sharpe Ratio")

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

