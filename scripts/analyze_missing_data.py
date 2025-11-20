#!/usr/bin/env python3
"""
Analyze CRSP data completeness - understand missing OPENPRC patterns
"""

import pandas as pd
import numpy as np
from datetime import datetime

print("="*70)
print("📊 CRSP Data Completeness Analysis")
print("="*70)

DATA_PATH = '/u/erdos/csga/yt35/project/data/d_ohlc_vol.csv'

print("\n🔄 Loading data...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df['DATE'] = pd.to_datetime(df['DATE'])
print(f"✅ Loaded {len(df):,} rows, {df['PERMNO'].nunique():,} stocks")

# Filter to 1993-2019
df = df[(df['DATE'] >= '1993-01-01') & (df['DATE'] <= '2019-12-31')]
print(f"✅ Filtered to {len(df):,} rows (1993-2019)")

# Prepare OHLCV
df['Close'] = df['PRC'].abs()
df['Open'] = df['OPENPRC']
df['High'] = df['ASKHI']
df['Low'] = df['BIDLO']
df['Volume'] = df['VOL']

print("\n" + "="*70)
print("1️⃣ Overall Missing Data Statistics")
print("="*70)

for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
    missing = df[col].isna().sum()
    pct = missing / len(df) * 100
    print(f"  {col:8s}: {missing:>10,} missing ({pct:>5.2f}%)")

print("\n" + "="*70)
print("2️⃣ Missing OPENPRC by Year")
print("="*70)

df['Year'] = df['DATE'].dt.year
yearly_stats = df.groupby('Year').agg({
    'Open': lambda x: (x.isna().sum(), len(x), x.isna().sum()/len(x)*100)
}).reset_index()

print(f"{'Year':<6} {'Missing':>10} {'Total':>10} {'Pct':>8}")
print("-"*40)
for year in sorted(df['Year'].unique()):
    year_data = df[df['Year'] == year]
    missing = year_data['Open'].isna().sum()
    total = len(year_data)
    pct = missing / total * 100
    print(f"{year:<6} {missing:>10,} {total:>10,} {pct:>7.2f}%")

print("\n" + "="*70)
print("3️⃣ Impact on 20-day Windows")
print("="*70)

# Sample 1000 random stocks to estimate impact
sample_stocks = np.random.choice(df['PERMNO'].unique(), min(1000, df['PERMNO'].nunique()), replace=False)
df_sample = df[df['PERMNO'].isin(sample_stocks)].copy()

print(f"\n📊 Analyzing sample of {len(sample_stocks)} stocks...")

total_potential_windows = 0
rejected_all_missing = 0
rejected_open_missing = 0
valid_with_fill = 0

for stock_id in sample_stocks:
    stock_data = df_sample[df_sample['PERMNO'] == stock_id].sort_values('DATE')
    
    for i in range(len(stock_data) - 20):
        window = stock_data.iloc[i:i+20]
        total_potential_windows += 1
        
        # Check if rejected with current strict method
        if window[['Open', 'High', 'Low', 'Close', 'Volume']].isna().any().any():
            rejected_all_missing += 1
            
            # Would it be saved if we fill Open?
            if not window[['High', 'Low', 'Close', 'Volume']].isna().any().any():
                valid_with_fill += 1
            
            # Is it only Open that's missing?
            if window['Open'].isna().any() and not window[['High', 'Low', 'Close', 'Volume']].isna().any().any():
                rejected_open_missing += 1

print(f"\n📊 Results (from {total_potential_windows:,} potential 20-day windows):")
print(f"  Current method (strict):")
print(f"    Rejected:  {rejected_all_missing:,} ({rejected_all_missing/total_potential_windows*100:.1f}%)")
print(f"    Accepted:  {total_potential_windows-rejected_all_missing:,} ({(total_potential_windows-rejected_all_missing)/total_potential_windows*100:.1f}%)")

print(f"\n  If we fill missing OPENPRC:")
print(f"    Would save: {valid_with_fill:,} additional windows ({valid_with_fill/total_potential_windows*100:.1f}%)")
print(f"    New total:  {total_potential_windows-rejected_all_missing+valid_with_fill:,} ({(total_potential_windows-rejected_all_missing+valid_with_fill)/total_potential_windows*100:.1f}%)")

print(f"\n  Windows rejected ONLY due to missing OPENPRC: {rejected_open_missing:,}")

print("\n" + "="*70)
print("4️⃣ Stocks Most Affected by Missing OPENPRC")
print("="*70)

stock_missing = df.groupby('PERMNO').agg({
    'Open': lambda x: x.isna().sum() / len(x) * 100,
    'DATE': 'count'
}).reset_index()
stock_missing.columns = ['PERMNO', 'Pct_Missing_Open', 'Total_Days']
stock_missing = stock_missing[stock_missing['Total_Days'] >= 100]  # At least 100 days
stock_missing = stock_missing.sort_values('Pct_Missing_Open', ascending=False)

print(f"\nTop 20 stocks with most missing OPENPRC:")
print(f"{'PERMNO':<10} {'Missing %':>12} {'Total Days':>12}")
print("-"*40)
for _, row in stock_missing.head(20).iterrows():
    print(f"{row['PERMNO']:<10} {row['Pct_Missing_Open']:>11.1f}% {row['Total_Days']:>12,.0f}")

print(f"\n{'Stocks with 0% missing:':<30} {(stock_missing['Pct_Missing_Open'] == 0).sum():,}")
print(f"{'Stocks with <5% missing:':<30} {(stock_missing['Pct_Missing_Open'] < 5).sum():,}")
print(f"{'Stocks with <20% missing:':<30} {(stock_missing['Pct_Missing_Open'] < 20).sum():,}")
print(f"{'Stocks with ≥20% missing:':<30} {(stock_missing['Pct_Missing_Open'] >= 20).sum():,}")

print("\n" + "="*70)
print("5️⃣ Recommendation")
print("="*70)

if rejected_open_missing / total_potential_windows > 0.50:
    print("🔴 CRITICAL: >50% of windows rejected ONLY due to missing OPENPRC")
    print("   → Strongly recommend filling missing OPENPRC")
elif rejected_open_missing / total_potential_windows > 0.20:
    print("⚠️  WARNING: >20% of windows rejected ONLY due to missing OPENPRC")
    print("   → Recommend filling missing OPENPRC")
else:
    print("✅ OK: <20% of windows affected by missing OPENPRC")
    print("   → Optional to fill, but would improve data utilization")

print(f"\n💡 Filling strategy: Use previous day's Close → same day's Close")
print("="*70)
