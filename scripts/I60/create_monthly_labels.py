#!/usr/bin/env python3
"""
Create Monthly Labels for I60 Model
Filter existing I60 full dataset to month-end samples and recalculate returns as calendar month returns.

Author: yt35
Date: 2025-11-17
Purpose: Create monthly-sampled dataset for supervisor's request
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime

# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = "/u/erdos/csga/yt35/project"
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "d_ohlc_vol.csv")
FULL_LABELS_PATH = os.path.join(PROJECT_ROOT, "img_data", "I60_full", "I60_1993_2019_R20_labels.feather")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "img_data", "I60_monthly")
os.makedirs(OUTPUT_DIR, exist_ok=True)

LOOKBACK_DAYS = 60  # I60 configuration

# ============================================================================
# Logging Functions
# ============================================================================

def log(msg, level="INFO"):
    """Print timestamped log message"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {msg}", flush=True)

def log_section(title):
    """Print section header"""
    print("\n" + "="*80, flush=True)
    print(f"  {title}", flush=True)
    print("="*80 + "\n", flush=True)

# ============================================================================
# Step 1: Load Data
# ============================================================================

def load_data():
    """Load raw OHLCV data and existing full labels"""
    log_section("Step 1: Loading Data")
    
    # Load raw OHLCV data
    log("Loading raw OHLCV data...")
    start_time = time.time()
    df = pd.read_csv(DATA_PATH, low_memory=False)
    log(f"  Loaded {len(df):,} rows in {time.time()-start_time:.1f}s")
    
    # Convert date and filter years
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df[(df['DATE'] >= '1993-01-01') & (df['DATE'] <= '2019-12-31')]
    log(f"  Filtered to 1993-2019: {len(df):,} rows")
    
    # Rename columns
    df = df.rename(columns={
        'PERMNO': 'stock_id',
        'DATE': 'date',
        'PRC': 'Close',
        'OPENPRC': 'Open',
        'ASKHI': 'High',
        'BIDLO': 'Low',
        'VOL': 'Volume'
    })
    df['Close'] = df['Close'].abs()
    
    # Convert RET to numeric
    df['RET'] = pd.to_numeric(df['RET'], errors='coerce')
    
    # Fill missing Open prices
    df = df.sort_values(['stock_id', 'date'])
    df['Open'] = df.groupby('stock_id')['Close'].shift(1).combine_first(df['Open'])
    df['Open'] = df['Open'].fillna(df['Close'])
    
    log(f"  Final data: {len(df):,} rows, {df['stock_id'].nunique():,} stocks")
    
    # Load existing full labels
    log("Loading existing I60 full labels...")
    labels_df = pd.read_feather(FULL_LABELS_PATH)
    labels_df['Date'] = pd.to_datetime(labels_df['Date'])
    log(f"  Loaded {len(labels_df):,} existing labels")
    
    return df, labels_df

# ============================================================================
# Step 2: Filter to Month-End Samples
# ============================================================================

def filter_month_end(labels_df):
    """Filter labels to last trading day of each month per stock"""
    log_section("Step 2: Filtering to Month-End Samples")
    
    log("Identifying month-end samples...")
    
    # Rename columns to match expected format
    labels_df = labels_df.rename(columns={'StockID': 'stock_id'})
    
    # Add year-month column
    labels_df['year_month'] = labels_df['Date'].dt.to_period('M')
    
    # Group by stock and year-month, take the last date (last trading day of month)
    monthly_labels = labels_df.sort_values(['stock_id', 'Date']).groupby(
        ['stock_id', 'year_month'], as_index=False
    ).last()
    
    # Drop the year_month helper column
    monthly_labels = monthly_labels.drop(columns=['year_month'])
    
    log(f"  Original samples: {len(labels_df):,}")
    log(f"  Monthly samples: {len(monthly_labels):,}")
    log(f"  Reduction: {len(labels_df)/len(monthly_labels):.1f}x")
    
    return monthly_labels

# ============================================================================
# Step 3: Recalculate Returns as Calendar Month Returns
# ============================================================================

def recalculate_monthly_returns(monthly_labels, raw_df, full_labels_df):
    """Recalculate returns as calendar month cumulative returns"""
    log_section("Step 3: Recalculating Calendar Month Returns")
    
    log("Processing stocks...")
    
    # Prepare raw data for fast lookup
    raw_df = raw_df.sort_values(['stock_id', 'date']).reset_index(drop=True)
    
    # Create mapping from (date, stock_id) to original index in full_labels_df
    # This is needed to get the correct image index
    full_labels_df_renamed = full_labels_df.rename(columns={'StockID': 'stock_id'})
    full_labels_df_renamed = full_labels_df_renamed.reset_index().rename(columns={'index': 'image_idx'})
    date_stock_to_idx = {(row['Date'], row['stock_id']): row['image_idx'] 
                         for _, row in full_labels_df_renamed.iterrows()}
    
    new_labels = []
    stats = {
        'success': 0,
        'missing_next_month': 0,
        'insufficient_data': 0,
        'missing_image_idx': 0
    }
    
    # Process by stock
    stock_ids = monthly_labels['stock_id'].unique()
    
    for stock_id in tqdm(stock_ids, desc="  Processing stocks"):
        # Get monthly labels for this stock
        stock_monthly = monthly_labels[monthly_labels['stock_id'] == stock_id].copy()
        
        # Get raw data for this stock
        stock_raw = raw_df[raw_df['stock_id'] == stock_id].reset_index(drop=True)
        
        if len(stock_raw) < LOOKBACK_DAYS + 30:  # Need at least 60 + 30 days
            stats['insufficient_data'] += len(stock_monthly)
            continue
        
        for _, row in stock_monthly.iterrows():
            current_date = row['Date']
            
            # Get image index from full labels
            if (current_date, stock_id) not in date_stock_to_idx:
                stats['missing_image_idx'] += 1
                continue
            
            image_idx = date_stock_to_idx[(current_date, stock_id)]
            
            # Calculate next month's date range
            next_month_start = (current_date + pd.DateOffset(months=1)).replace(day=1)
            next_month_end = (next_month_start + pd.DateOffset(months=1) - pd.DateOffset(days=1))
            
            # Get returns for next calendar month
            next_month_data = stock_raw[
                (stock_raw['date'] >= next_month_start) & 
                (stock_raw['date'] <= next_month_end)
            ]
            
            if len(next_month_data) == 0 or next_month_data['RET'].isna().any():
                stats['missing_next_month'] += 1
                continue
            
            # Calculate cumulative return for the calendar month
            fwd_ret_1m = (1 + next_month_data['RET']).prod() - 1
            
            # Create new label entry
            new_labels.append({
                'stock_id': stock_id,
                'Date': current_date,
                'fwd_ret_1m': fwd_ret_1m,
                'label_1m': 1 if fwd_ret_1m > 0 else 0,
                'image_idx': image_idx  # Original image index from full dataset
            })
            stats['success'] += 1
    
    # Create DataFrame
    result_df = pd.DataFrame(new_labels)
    
    log(f"✅ Return recalculation complete")
    log(f"  Success: {stats['success']:,}")
    log(f"  Missing next month data: {stats['missing_next_month']:,}")
    log(f"  Insufficient data: {stats['insufficient_data']:,}")
    log(f"  Missing image index: {stats['missing_image_idx']:,}")
    total = sum(stats.values())
    if total > 0:
        log(f"  Success rate: {stats['success']/total*100:.2f}%")
    
    return result_df

# ============================================================================
# Step 4: Save Results
# ============================================================================

def save_results(monthly_labels_df):
    """Save monthly labels to feather file"""
    log_section("Step 4: Saving Results")
    
    output_path = os.path.join(OUTPUT_DIR, "I60_1993_2019_R1M_labels.feather")
    
    log(f"Saving to {output_path}...")
    monthly_labels_df.to_feather(output_path)
    
    # Get file size
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    log(f"  File size: {file_size_mb:.1f} MB")
    
    # Print summary statistics
    log("\n📊 Summary Statistics:")
    log(f"  Total samples: {len(monthly_labels_df):,}")
    log(f"  Unique stocks: {monthly_labels_df['stock_id'].nunique():,}")
    log(f"  Date range: {monthly_labels_df['Date'].min()} to {monthly_labels_df['Date'].max()}")
    log(f"  Positive labels: {monthly_labels_df['label_1m'].sum():,} ({monthly_labels_df['label_1m'].mean()*100:.2f}%)")
    log(f"  Mean return: {monthly_labels_df['fwd_ret_1m'].mean()*100:.4f}%")
    log(f"  Std return: {monthly_labels_df['fwd_ret_1m'].std()*100:.4f}%")
    
    log(f"\n✅ Monthly labels saved successfully!")
    log(f"📁 Output: {output_path}")

# ============================================================================
# Main Function
# ============================================================================

def main():
    start_time = time.time()
    
    log_section("I60 Monthly Labels Creation")
    log("Creating monthly-sampled labels with calendar month returns")
    log("This will reduce dataset from 33M to ~1.6M samples (20x reduction)")
    
    # Step 1: Load data
    raw_df, full_labels_df = load_data()
    
    # Step 2: Filter to month-end
    monthly_labels = filter_month_end(full_labels_df)
    
    # Step 3: Recalculate returns
    monthly_labels_final = recalculate_monthly_returns(monthly_labels, raw_df, full_labels_df)
    
    # Step 4: Save results
    save_results(monthly_labels_final)
    
    elapsed = time.time() - start_time
    log(f"\n⏱️  Total time: {elapsed/60:.1f} minutes")
    log("="*80)

if __name__ == "__main__":
    main()

