#!/usr/bin/env python3
"""
I60 Full数据生成脚本 (1993-2019)
关键改进：添加First-Close归一化

作者: yt35
日期: 2025-11-14
用途: 生成全量训练数据集
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime

# ============================================================================
# 配置区域
# ============================================================================

# 路径配置
PROJECT_ROOT = "/u/erdos/csga/yt35/project"
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "d_ohlc_vol.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "img_data", "I60_full")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# I60图像配置
IMAGE_H, IMAGE_W = 96, 180  # 96高 x 180宽 (60天 × 3像素/天)
LOOKBACK_DAYS = 60          # 60天窗口
RETURN_HORIZON = 20         # 预测20天收益

# Full版本：处理1993-2019
YEAR_START = 1993
YEAR_END = 2019

# 测试模式（设置为False进行全量生成）
TEST_MODE = False
TEST_STOCKS = 50

# ============================================================================
# 日志函数
# ============================================================================

def log(msg, level="INFO"):
    """打印带时间戳的日志"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {msg}", flush=True)

def log_section(title):
    """打印章节标题"""
    print("\n" + "="*80, flush=True)
    print(f"  {title}", flush=True)
    print("="*80 + "\n", flush=True)

# ============================================================================
# 步骤1: 加载和清洗数据
# ============================================================================

def load_and_clean_data():
    """
    加载CRSP数据并进行清洗
    
    返回: 清洗后的DataFrame
    """
    log_section("步骤1: 加载和清洗CRSP数据")
    
    try:
        # 加载数据
        log("正在加载CRSP数据...")
        start_time = time.time()
        df = pd.read_csv(DATA_PATH, low_memory=False)
        log(f"原始数据: {len(df):,} 行, {df['PERMNO'].nunique():,} 只股票")
        
        # 时间过滤 (需要1992年数据提供60天历史，2020年数据计算20天收益)
        log(f"过滤时间范围 (1992-2020)...")
        df['DATE'] = pd.to_datetime(df['DATE'])
        df = df[(df['DATE'] >= '1992-01-01') & (df['DATE'] <= '2020-12-31')]
        log(f"过滤后: {len(df):,} 行")
        
        # 转换RET为数字
        log("转换RET列为数字...")
        original_ret_na = df['RET'].isna().sum()
        df['RET'] = pd.to_numeric(df['RET'], errors='coerce')
        new_ret_na = df['RET'].isna().sum()
        log(f"  RET列类型: {df['RET'].dtype}")
        log(f"  RET缺失: {original_ret_na:,} → {new_ret_na:,}")
        
        # 创建OHLCV列
        log("创建OHLCV列...")
        df['Close'] = df['PRC'].abs()
        df['Open'] = df['OPENPRC']
        df['High'] = df['ASKHI']
        df['Low'] = df['BIDLO']
        df['Volume'] = df['VOL']
        
        # 填充缺失的OPENPRC
        log("填充缺失的OPENPRC...")
        openprc_missing_before = df['Open'].isna().sum()
        df = df.sort_values(['PERMNO', 'DATE'])
        df['Open'] = df.groupby('PERMNO')['Close'].shift(1).combine_first(df['Open'])
        df['Open'] = df['Open'].fillna(df['Close'])
        openprc_missing_after = df['Open'].isna().sum()
        log(f"  OPENPRC缺失: {openprc_missing_before:,} → {openprc_missing_after:,}")
        
        # 保留需要的列
        df = df[['PERMNO', 'DATE', 'Open', 'High', 'Low', 'Close', 'Volume', 'RET']]
        df = df.rename(columns={'PERMNO': 'stock_id', 'DATE': 'date'})
        
        load_time = time.time() - start_time
        log(f"✅ 数据加载和清洗完成，耗时: {load_time:.1f}秒")
        log(f"最终数据: {len(df):,} 行, {df['stock_id'].nunique():,} 只股票")
        
        return df
        
    except Exception as e:
        log(f"❌ 数据加载失败: {str(e)}", "ERROR")
        raise

# ============================================================================
# 步骤2: 生成窗口
# ============================================================================

def generate_windows(df):
    """
    为1993-2019年份生成60天窗口
    
    返回: 窗口列表
    """
    log_section(f"步骤2: 生成 {YEAR_START}-{YEAR_END} 年份的60天窗口")
    
    log(f"  数据范围: {df['date'].min()} 到 {df['date'].max()}")
    log(f"  股票数: {df['stock_id'].nunique():,}")
    
    # 测试模式
    if TEST_MODE:
        stock_ids = df['stock_id'].value_counts().head(TEST_STOCKS).index.tolist()
        df = df[df['stock_id'].isin(stock_ids)]
        log(f"  ⚠️ 测试模式: 仅处理 {TEST_STOCKS} 只股票")
    
    windows = []
    stats = {
        'too_short': 0,
        'missing_ohlcv': 0,
        'non_trading': 0,
        'missing_ret_20d': 0,
        'success': 0
    }
    
    # 逐股票处理
    stock_ids = df['stock_id'].unique()
    for stock_id in tqdm(stock_ids, desc=f"  处理股票"):
        stock_data = df[df['stock_id'] == stock_id].reset_index(drop=True)
        n = len(stock_data)
        
        # 检查数据长度（至少需要60天lookback + 20天forward）
        if n < LOOKBACK_DAYS + RETURN_HORIZON:
            stats['too_short'] += 1
            continue
        
        # 逐窗口处理
        for i in range(LOOKBACK_DAYS - 1, n - RETURN_HORIZON):
            window_date = stock_data.iloc[i]['date']
            
            # 只保留目标年份范围内的窗口
            if not (f'{YEAR_START}-01-01' <= str(window_date) <= f'{YEAR_END}-12-31'):
                continue
            
            # 提取60天窗口
            window = stock_data.iloc[i - LOOKBACK_DAYS + 1 : i + 1]
            
            # 检查OHLCV完整性
            if window[['Open', 'High', 'Low', 'Close', 'Volume']].isna().any().any():
                stats['missing_ohlcv'] += 1
                continue
            
            # 检查非交易日
            non_trading = (window['Open'] == window['High']) & \
                         (window['High'] == window['Low']) & \
                         (window['Low'] == window['Close'])
            if non_trading.sum() > LOOKBACK_DAYS * 0.2:
                stats['non_trading'] += 1
                continue
            
            # 计算未来20天收益（I60R20）
            future_ret_20d = stock_data.iloc[i+1:i+21]['RET']
            if future_ret_20d.isna().any() or len(future_ret_20d) < 20:
                stats['missing_ret_20d'] += 1
                continue
            fwd_ret_20d = (1 + future_ret_20d).prod() - 1
            
            # 保存窗口
            windows.append({
                'stock_id': stock_id,
                'date': window_date,
                'open': window['Open'].values,
                'high': window['High'].values,
                'low': window['Low'].values,
                'close': window['Close'].values,
                'volume': window['Volume'].values,
                'fwd_ret_20d': fwd_ret_20d,
                'label_20d': 1 if fwd_ret_20d > 0 else 0,
            })
            stats['success'] += 1
    
    # 打印统计
    log(f"✅ {YEAR_START}-{YEAR_END} 窗口生成完成")
    log(f"  成功: {stats['success']:,}")
    log(f"  拒绝 - 数据太短: {stats['too_short']:,}")
    log(f"  拒绝 - OHLCV缺失: {stats['missing_ohlcv']:,}")
    log(f"  拒绝 - 非交易日多: {stats['non_trading']:,}")
    log(f"  拒绝 - RET_20d缺失: {stats['missing_ret_20d']:,}")
    total_attempts = sum(stats.values())
    if total_attempts > 0:
        log(f"  成功率: {stats['success']/total_attempts*100:.2f}%")
    
    return windows

# ============================================================================
# 步骤3: 渲染图像（关键：First-Close归一化）
# ============================================================================

def render_candlestick_I60(open_arr, high_arr, low_arr, close_arr, vol_arr):
    """
    渲染60天蜡烛图 (96×180)
    
    关键改进：First-Close归一化！
    
    返回: 96x180 uint8 图像
    """
    img = np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)
    
    # ========== 关键：First-Close归一化 ==========
    first_close = close_arr[0]
    if first_close <= 0:
        first_close = 1.0  # 防止除零
    
    # 归一化所有价格（第一天收盘价=1.0）
    open_norm = open_arr / first_close
    high_norm = high_arr / first_close
    low_norm = low_arr / first_close
    close_norm = close_arr / first_close
    # ============================================
    
    # Min-Max映射到像素 (在归一化后的价格上)
    p_min = min(low_norm.min(), open_norm.min(), close_norm.min())
    p_max = max(high_norm.max(), open_norm.max(), close_norm.max())
    if p_max == p_min:
        p_max = p_min + 1e-6
    
    # 分配高度（论文要求：价格4/5，成交量1/5）
    price_height = 77  # 价格占77行 (96 × 0.8 ≈ 77)
    vol_height = 19    # 成交量占19行 (96 × 0.2 = 19.2)
    price_offset = vol_height
    
    # 价格像素化 (映射到第19-95行)
    open_pix = ((open_norm - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
    high_pix = ((high_norm - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
    low_pix = ((low_norm - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
    close_pix = ((close_norm - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
    
    # 成交量像素化 (映射到第0-18行)
    v_min, v_max = vol_arr.min(), vol_arr.max()
    if v_max == v_min:
        v_max = v_min + 1.0
    vol_pix = ((vol_arr - v_min) / (v_max - v_min) * (vol_height - 1)).astype(int)
    
    # 绘制每一天 (3列/天)
    for i in range(LOOKBACK_DAYS):
        col_base = i * 3
        
        # 列0: 开盘价
        img[open_pix[i], col_base] = 255
        
        # 列1: 高低价线 + 成交量柱
        img[low_pix[i]:high_pix[i]+1, col_base+1] = 255
        img[0:vol_pix[i]+1, col_base+1] = 255
        
        # 列2: 收盘价
        img[close_pix[i], col_base+2] = 255
    
    return img

# ============================================================================
# 步骤4: 保存数据
# ============================================================================

def save_batch(windows):
    """
    保存图像和标签（分批渲染以避免内存溢出）
    """
    log_section("步骤3: 渲染和保存图像")
    
    n_samples = len(windows)
    log(f"准备渲染 {n_samples:,} 个样本...")
    
    # 内部批处理大小（每次处理10万个样本 = ~1.6GB内存）
    RENDER_BATCH_SIZE = 100000
    n_batches = (n_samples - 1) // RENDER_BATCH_SIZE + 1
    log(f"将分 {n_batches} 批次处理，每批 {RENDER_BATCH_SIZE:,} 个样本")
    
    # 准备标签数据
    labels_data = []
    
    # 预创建memmap文件
    images_path = os.path.join(OUTPUT_DIR, f'I60_{YEAR_START}_{YEAR_END}_images.dat')
    images_mmap = np.memmap(images_path, dtype='uint8', mode='w+', 
                            shape=(n_samples, IMAGE_H, IMAGE_W))
    
    # 分批渲染和保存
    start_time = time.time()
    for batch_idx in range(n_batches):
        start_idx = batch_idx * RENDER_BATCH_SIZE
        end_idx = min(start_idx + RENDER_BATCH_SIZE, n_samples)
        batch_windows = windows[start_idx:end_idx]
        batch_size = len(batch_windows)
        
        log(f"\n批次 {batch_idx + 1}/{n_batches}: 处理样本 {start_idx:,} - {end_idx:,} ({batch_size:,} 个)")
        
        # 为这一批创建图像数组
        batch_images = np.zeros((batch_size, IMAGE_H, IMAGE_W), dtype=np.uint8)
        
        # 渲染这一批
        for i, w in enumerate(tqdm(batch_windows, desc=f"  渲染批次{batch_idx + 1}")):
            img = render_candlestick_I60(
                w['open'], w['high'], w['low'], w['close'], w['volume']
            )
            batch_images[i] = img
            
            labels_data.append({
                'Date': w['date'],
                'StockID': w['stock_id'],
                'Return': w['fwd_ret_20d'],
                'Label': w['label_20d']
            })
        
        # 写入memmap
        images_mmap[start_idx:end_idx] = batch_images
        images_mmap.flush()
        
        # 释放内存
        del batch_images
        
        elapsed = time.time() - start_time
        progress = end_idx / n_samples * 100
        log(f"  ✅ 批次完成: {end_idx:,}/{n_samples:,} ({progress:.1f}%), 已用时: {elapsed/60:.1f}分钟")
    
    # 关闭memmap
    del images_mmap
    
    render_time = time.time() - start_time
    log(f"\n✅ 图像渲染完成，总耗时: {render_time/60:.1f}分钟")
    log(f"  平均速度: {render_time/n_samples*1000:.2f} ms/图像")
    log(f"  ✅ 图像保存: {images_path}")
    log(f"  文件大小: {os.path.getsize(images_path) / 1024**3:.2f} GB")
    
    # 保存标签
    log("\n保存标签文件...")
    labels_df = pd.DataFrame(labels_data)
    labels_path = os.path.join(OUTPUT_DIR, f'I60_{YEAR_START}_{YEAR_END}_R20_labels.feather')
    labels_df.to_feather(labels_path)
    log(f"  ✅ 标签保存: {labels_path}")
    
    # 打印最终统计
    log(f"\n📊 最终统计:")
    log(f"  样本数: {n_samples:,}")
    log(f"  图像形状: ({n_samples}, {IMAGE_H}, {IMAGE_W})")
    log(f"  标签分布:")
    log(f"    Up (Label=1): {labels_df['Label'].sum():,} ({labels_df['Label'].mean()*100:.1f}%)")
    log(f"    Down (Label=0): {(1-labels_df['Label']).sum():,} ({(1-labels_df['Label'].mean())*100:.1f}%)")
    log(f"  平均收益: {labels_df['Return'].mean()*100:.4f}%")
    log(f"  收益标准差: {labels_df['Return'].std()*100:.4f}%")

# ============================================================================
# 主函数
# ============================================================================

def main():
    """主执行函数"""
    log("=" * 80)
    log(f"I60 Full图像生成 - {YEAR_START}-{YEAR_END}年")
    log("关键改进：First-Close归一化")
    log("=" * 80)
    
    overall_start = time.time()
    
    # 步骤1: 加载数据
    df = load_and_clean_data()
    
    # 步骤2: 生成窗口
    windows = generate_windows(df)
    
    if len(windows) == 0:
        log("❌ 没有生成任何窗口，请检查数据！", "ERROR")
        return
    
    # 步骤3: 保存数据
    save_batch(windows)
    
    # 总结
    overall_time = time.time() - overall_start
    log("\n" + "=" * 80)
    log(f"✅ 全部完成！总耗时: {overall_time/3600:.2f} 小时")
    log("=" * 80)

if __name__ == '__main__':
    main()



