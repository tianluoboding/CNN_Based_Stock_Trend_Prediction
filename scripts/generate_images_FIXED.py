#!/usr/bin/env python3
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🎨 CRSP Full Market Image Generation (FIXED)")
print("="*70)

DATA_PATH = '/u/erdos/csga/yt35/project/data/d_ohlc_vol.csv'
OUTPUT_DIR = '/u/erdos/csga/yt35/project/images'
LOG_DIR = '/u/erdos/csga/yt35/project/logs'
CHUNK_SIZE = 500
TEST_MODE = True  # Set to True for testing
TEST_STOCKS = 20   # Number of stocks to test

def generate_20day_image_fast(stock_data, start_idx, img_h=64, img_w=60):
    window_data = stock_data.iloc[start_idx:start_idx+20].copy()
    if len(window_data) < 20:
        return None
    
    # ✅ NEW: Fill missing Open with Close (AFTER creating window)
    if window_data['Open'].isna().any():
        window_data['Open'] = window_data['Open'].fillna(window_data['Close'])
    
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    if window_data[required_cols].isna().any().any():
        return None
    
    first_close = window_data.iloc[0]['Close']
    if first_close <= 0:
        return None
    
    window_data['Open_n'] = window_data['Open'] / first_close
    window_data['High_n'] = window_data['High'] / first_close
    window_data['Low_n'] = window_data['Low'] / first_close
    window_data['Close_n'] = window_data['Close'] / first_close
    
    max_vol = window_data['Volume'].max()
    window_data['Vol_n'] = window_data['Volume'] / max_vol if max_vol > 0 else 0
    
    img = np.ones((img_h, img_w), dtype=np.uint8) * 255
    
    price_min = window_data['Low_n'].min()
    price_max = window_data['High_n'].max()
    price_range = price_max - price_min if (price_max - price_min) > 0 else 1
    
    price_h_start = int(img_h * 0.3)
    price_h_end = img_h
    vol_h_end = int(img_h * 0.25)
    candle_w = img_w // 20
    
    for i, (_, row) in enumerate(window_data.iterrows()):
        x = i * candle_w
        open_y = int((1 - (row['Open_n'] - price_min) / price_range) * (price_h_end - price_h_start) + price_h_start)
        close_y = int((1 - (row['Close_n'] - price_min) / price_range) * (price_h_end - price_h_start) + price_h_start)
        high_y = int((1 - (row['High_n'] - price_min) / price_range) * (price_h_end - price_h_start) + price_h_start)
        low_y = int((1 - (row['Low_n'] - price_min) / price_range) * (price_h_end - price_h_start) + price_h_start)
        
        open_y = np.clip(open_y, price_h_start, price_h_end-1)
        close_y = np.clip(close_y, price_h_start, price_h_end-1)
        high_y = np.clip(high_y, price_h_start, price_h_end-1)
        low_y = np.clip(low_y, price_h_start, price_h_end-1)
        
        img[high_y:low_y+1, x+candle_w//2] = 0
        body_top = min(open_y, close_y)
        body_bottom = max(open_y, close_y)
        color = 255 if close_y < open_y else 0
        img[body_top:body_bottom+1, x:x+candle_w] = color
        
        vol_h = int(row['Vol_n'] * vol_h_end)
        if vol_h > 0:
            img[vol_h_end-vol_h:vol_h_end, x:x+candle_w] = 128
    return img

def main():
    start_time = datetime.now()
    log_file = f"{LOG_DIR}/image_gen_FIXED_{start_time.strftime('%Y%m%d_%H%M%S')}.log"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    def log(msg):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_msg = f"[{timestamp}] {msg}"
        print(log_msg)
        with open(log_file, 'a') as f:
            f.write(log_msg + '\n')
    
    if TEST_MODE:
        log(f"🧪 TEST MODE: Processing only {TEST_STOCKS} stocks")
    
    log("Loading data...")
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df['DATE'] = pd.to_datetime(df['DATE'])
    log(f"Loaded {len(df):,} rows")
    
    log("Filtering 1993-2019...")
    df = df[(df['DATE'] >= '1993-01-01') & (df['DATE'] <= '2019-12-31')]
    log(f"Filtered to {len(df):,} rows, {df['PERMNO'].nunique():,} stocks")
    
    df['Close'] = df['PRC'].abs()
    df['Open'] = df['OPENPRC']
    df['High'] = df['ASKHI']
    df['Low'] = df['BIDLO']
    df['Volume'] = df['VOL']
    
    # ✅ NEW: Fill missing Open with previous day's Close, then same-day Close
    log("Filling missing OPENPRC...")
    df = df.sort_values(['PERMNO', 'DATE'])
    df['Open'] = df.groupby('PERMNO')['Close'].shift(1).combine_first(df['Open'])
    df['Open'] = df['Open'].fillna(df['Close'])
    log(f"✅ Filled missing OPENPRC")
    
    stock_counts = df.groupby('PERMNO').size()
    valid_stocks = stock_counts[stock_counts >= 100].index
    df = df[df['PERMNO'].isin(valid_stocks)]
    log(f"{len(valid_stocks):,} valid stocks")
    
    df = df.sort_values(['PERMNO', 'DATE']).reset_index(drop=True)
    all_stocks = df['PERMNO'].unique()
    
    # ✅ TEST MODE: Limit to first N stocks
    if TEST_MODE:
        all_stocks = all_stocks[:TEST_STOCKS]
        df = df[df['PERMNO'].isin(all_stocks)]
        log(f"Limited to {len(all_stocks)} stocks for testing")
    
    n_chunks = (len(all_stocks) + CHUNK_SIZE - 1) // CHUNK_SIZE
    log(f"Processing {len(all_stocks):,} stocks in {n_chunks} chunks")
    
    for chunk_idx in range(n_chunks):
        chunk_start = datetime.now()
        chunk_stocks = all_stocks[chunk_idx*CHUNK_SIZE:(chunk_idx+1)*CHUNK_SIZE]
        chunk_df = df[df['PERMNO'].isin(chunk_stocks)]
        log(f"Chunk {chunk_idx+1}/{n_chunks}: {len(chunk_stocks)} stocks")
        
        chunk_images, chunk_labels, chunk_metadata = [], [], []
        
        for stock_id in tqdm(chunk_stocks, desc=f"Chunk {chunk_idx+1}"):
            stock_data = chunk_df[chunk_df['PERMNO'] == stock_id].reset_index(drop=True)
            max_idx = len(stock_data) - 80
            if max_idx <= 20:
                continue
            
            for i in range(max_idx - 20):
                img = generate_20day_image_fast(stock_data, i)
                if img is None:
                    continue
                
                try:
                    ret_5d = stock_data.iloc[i+20:i+25]['RET']
                    ret_20d = stock_data.iloc[i+20:i+40]['RET']
                    ret_60d = stock_data.iloc[i+20:i+80]['RET']
                    
                    if ret_5d.isna().any() or ret_20d.isna().any() or ret_60d.isna().any():
                        continue
                    
                    ret5 = (1 + ret_5d).prod() - 1
                    ret20 = (1 + ret_20d).prod() - 1
                    ret60 = (1 + ret_60d).prod() - 1
                    
                    chunk_images.append(img)
                    chunk_labels.append({
                        'label_5d': 1 if ret5 > 0 else 0,
                        'label_20d': 1 if ret20 > 0 else 0,
                        'label_60d': 1 if ret60 > 0 else 0,
                        'return_5d': ret5,
                        'return_20d': ret20,
                        'return_60d': ret60
                    })
                    chunk_metadata.append({
                        'PERMNO': stock_id,
                        'date': stock_data.iloc[i+19]['DATE']
                    })
                except:
                    continue
        
        if len(chunk_images) > 0:
            np.save(f"{OUTPUT_DIR}/images_chunk_{chunk_idx:03d}.npy", np.array(chunk_images))
            pd.DataFrame(chunk_labels).to_csv(f"{OUTPUT_DIR}/labels_chunk_{chunk_idx:03d}.csv", index=False)
            pd.DataFrame(chunk_metadata).to_csv(f"{OUTPUT_DIR}/metadata_chunk_{chunk_idx:03d}.csv", index=False)
            elapsed = (datetime.now() - chunk_start).total_seconds()
            log(f"✅ Saved {len(chunk_images):,} images ({elapsed/60:.1f} min)")
        else:
            log(f"⚠️ No images generated for chunk {chunk_idx+1}")
    
    log(f"COMPLETED in {(datetime.now() - start_time).total_seconds()/3600:.2f} hours!")

if __name__ == '__main__':
    main()
