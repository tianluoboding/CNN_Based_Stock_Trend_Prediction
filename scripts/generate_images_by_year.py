#!/usr/bin/env python3
"""
生产环境脚本：按年份分批生成20天窗口图像
同时生成 I20R5 和 I20R20 标签

作者: yt35
日期: 2025-11-01
用途: 为金融机器学习项目生成全量训练数据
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
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "img_data", "monthly_20d")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 图像配置
IMAGE_H, IMAGE_W = 64, 60
LOOKBACK_DAYS = 20

# 年份批次配置（7个批次）
YEAR_BATCHES = [
    (1993, 1996),  # 批次1: 4年
    (1997, 2000),  # 批次2: 4年
    (2001, 2004),  # 批次3: 4年
    (2005, 2008),  # 批次4: 4年
    (2009, 2012),  # 批次5: 4年
    (2013, 2016),  # 批次6: 4年
    (2017, 2019),  # 批次7: 3年
]

# 测试模式（设置为False进行全量生成）
TEST_MODE = False
TEST_STOCKS = 50  # 测试模式下只处理50只股票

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
        
        # 时间过滤
        log("过滤时间范围 (1993-2019)...")
        df['DATE'] = pd.to_datetime(df['DATE'])
        df = df[(df['DATE'] >= '1993-01-01') & (df['DATE'] <= '2019-12-31')]
        log(f"过滤后: {len(df):,} 行")
        
        # 关键修复1: 转换RET为数字
        log("修复1: 转换RET列为数字...")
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
        
        # 关键修复2: 填充缺失的OPENPRC
        log("修复2: 填充缺失的OPENPRC...")
        openprc_missing_before = df['Open'].isna().sum()
        df = df.sort_values(['PERMNO', 'DATE'])
        df['Open'] = df.groupby('PERMNO')['Close'].shift(1).combine_first(df['Open'])
        df['Open'] = df['Open'].fillna(df['Close'])
        openprc_missing_after = df['Open'].isna().sum()
        log(f"  OPENPRC缺失: {openprc_missing_before:,} → {openprc_missing_after:,}")
        log(f"  填充率: {(openprc_missing_before-openprc_missing_after)/openprc_missing_before*100:.2f}%")
        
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
# 步骤2: 生成窗口（包含R5和R20标签）
# ============================================================================

def generate_windows_for_batch(df, year_start, year_end):
    """
    为指定年份范围生成窗口
    
    参数:
        df: 完整数据
        year_start: 起始年份
        year_end: 结束年份（包含）
    
    返回: 窗口列表
    """
    log(f"正在生成 {year_start}-{year_end} 年份的窗口...")
    
    # 过滤该批次的数据（需要额外的数据用于计算未来收益）
    df_batch = df[
        (df['date'] >= f'{year_start-1}-01-01') &  # 提前1年获取lookback数据
        (df['date'] <= f'{year_end+1}-12-31')      # 延后1年获取forward数据
    ].copy()
    
    log(f"  批次数据: {len(df_batch):,} 行, {df_batch['stock_id'].nunique():,} 只股票")
    
    # 测试模式
    if TEST_MODE:
        stock_ids = df_batch['stock_id'].value_counts().head(TEST_STOCKS).index.tolist()
        df_batch = df_batch[df_batch['stock_id'].isin(stock_ids)]
        log(f"  ⚠️ 测试模式: 仅处理 {TEST_STOCKS} 只股票")
    
    windows = []
    stats = {
        'too_short': 0,
        'missing_ohlcv': 0,
        'non_trading': 0,
        'missing_ret_5d': 0,
        'missing_ret_20d': 0,
        'success': 0
    }
    
    # 逐股票处理
    stock_ids = df_batch['stock_id'].unique()
    for stock_id in tqdm(stock_ids, desc=f"  处理股票 ({year_start}-{year_end})"):
        stock_data = df_batch[df_batch['stock_id'] == stock_id].reset_index(drop=True)
        n = len(stock_data)
        
        # 检查数据长度（至少需要20天lookback + 60天forward）
        if n < LOOKBACK_DAYS + 60:
            stats['too_short'] += 1
            continue
        
        # 逐窗口处理
        for i in range(LOOKBACK_DAYS - 1, n - 60):  # 预留60天确保R20有足够数据
            window_date = stock_data.iloc[i]['date']
            
            # 只保留目标年份范围内的窗口
            if not (f'{year_start}-01-01' <= str(window_date) <= f'{year_end}-12-31'):
                continue
            
            # 提取20天窗口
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
            
            # 计算未来5天收益（I20R5）
            future_ret_5d = stock_data.iloc[i+1:i+6]['RET']
            if future_ret_5d.isna().any() or len(future_ret_5d) < 5:
                stats['missing_ret_5d'] += 1
                continue
            fwd_ret_5d = (1 + future_ret_5d).prod() - 1
            
            # 计算未来20天收益（I20R20）
            future_ret_20d = stock_data.iloc[i+1:i+21]['RET']
            if future_ret_20d.isna().any() or len(future_ret_20d) < 20:
                stats['missing_ret_20d'] += 1
                continue
            fwd_ret_20d = (1 + future_ret_20d).prod() - 1
            
            # 保存窗口（包含两种标签）
            windows.append({
                'stock_id': stock_id,
                'date': window_date,
                'open': window['Open'].values,
                'high': window['High'].values,
                'low': window['Low'].values,
                'close': window['Close'].values,
                'volume': window['Volume'].values,
                'fwd_ret_5d': fwd_ret_5d,
                'label_5d': 1 if fwd_ret_5d > 0 else 0,
                'fwd_ret_20d': fwd_ret_20d,
                'label_20d': 1 if fwd_ret_20d > 0 else 0,
            })
            stats['success'] += 1
    
    # 打印统计
    log(f"✅ {year_start}-{year_end} 窗口生成完成")
    log(f"  成功: {stats['success']:,}")
    log(f"  拒绝 - 数据太短: {stats['too_short']:,}")
    log(f"  拒绝 - OHLCV缺失: {stats['missing_ohlcv']:,}")
    log(f"  拒绝 - 非交易日多: {stats['non_trading']:,}")
    log(f"  拒绝 - RET_5d缺失: {stats['missing_ret_5d']:,}")
    log(f"  拒绝 - RET_20d缺失: {stats['missing_ret_20d']:,}")
    total_attempts = sum(stats.values())
    if total_attempts > 0:
        log(f"  成功率: {stats['success']/total_attempts*100:.2f}%")
    
    return windows, stats

# ============================================================================
# 步骤3: 渲染图像
# ============================================================================

def render_candlestick(open_arr, high_arr, low_arr, close_arr, vol_arr):
    """
    渲染20天蜡烛图+成交量
    
    返回: 64x60 uint8 图像
    """
    img = np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)
    
    # 价格归一化
    p_min = min(low_arr.min(), open_arr.min(), close_arr.min())
    p_max = max(high_arr.max(), open_arr.max(), close_arr.max())
    if p_max == p_min:
        p_max = p_min + 1e-6
    
    # 分配高度
    price_height = 51  # 价格占51行
    vol_height = 13    # 成交量占13行
    price_offset = vol_height
    
    # 价格像素化 (映射到第13-63行)
    open_pix = ((open_arr - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
    high_pix = ((high_arr - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
    low_pix = ((low_arr - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
    close_pix = ((close_arr - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
    
    # 成交量像素化 (映射到第0-12行)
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
# 步骤4: 保存图像和标签
# ============================================================================

def save_batch(windows, year_start, year_end):
    """
    保存一个批次的图像和标签
    
    参数:
        windows: 窗口列表
        year_start: 起始年份
        year_end: 结束年份
    """
    log(f"正在保存 {year_start}-{year_end} 的数据...")
    
    n_samples = len(windows)
    if n_samples == 0:
        log("⚠️ 没有窗口需要保存", "WARNING")
        return
    
    # 文件名
    prefix = f"I20_{year_start}_{year_end}"
    images_file = os.path.join(OUTPUT_DIR, f"{prefix}_images.dat")
    labels_r5_file = os.path.join(OUTPUT_DIR, f"{prefix}_R5_labels.feather")
    labels_r20_file = os.path.join(OUTPUT_DIR, f"{prefix}_R20_labels.feather")
    
    try:
        # 保存图像（只需保存一次）
        log(f"  保存图像到: {images_file}")
        images = np.memmap(images_file, dtype=np.uint8, mode='w+',
                          shape=(n_samples, IMAGE_H, IMAGE_W))
        
        labels_r5_data = []
        labels_r20_data = []
        
        for idx, w in enumerate(tqdm(windows, desc=f"  渲染图像 ({year_start}-{year_end})")):
            # 渲染图像
            img = render_candlestick(w['open'], w['high'], w['low'], w['close'], w['volume'])
            images[idx] = img
            
            # 收集R5标签
            labels_r5_data.append({
                'Date': w['date'],
                'StockID': w['stock_id'],
                'Return': w['fwd_ret_5d'],
                'Label': w['label_5d'],
            })
            
            # 收集R20标签
            labels_r20_data.append({
                'Date': w['date'],
                'StockID': w['stock_id'],
                'Return': w['fwd_ret_20d'],
                'Label': w['label_20d'],
            })
            
            # 定期刷新
            if (idx + 1) % 10000 == 0:
                images.flush()
        
        images.flush()
        del images
        log(f"  ✅ 图像保存完成: {n_samples:,} 张")
        
        # 保存R5标签
        log(f"  保存R5标签到: {labels_r5_file}")
        labels_r5_df = pd.DataFrame(labels_r5_data)
        labels_r5_df.to_feather(labels_r5_file)
        log(f"  ✅ R5标签保存完成")
        log(f"    正标签: {labels_r5_df['Label'].sum():,} ({labels_r5_df['Label'].mean()*100:.2f}%)")
        
        # 保存R20标签
        log(f"  保存R20标签到: {labels_r20_file}")
        labels_r20_df = pd.DataFrame(labels_r20_data)
        labels_r20_df.to_feather(labels_r20_file)
        log(f"  ✅ R20标签保存完成")
        log(f"    正标签: {labels_r20_df['Label'].sum():,} ({labels_r20_df['Label'].mean()*100:.2f}%)")
        
        # 文件大小
        img_size_gb = os.path.getsize(images_file) / (1024**3)
        log(f"  文件大小: {img_size_gb:.2f} GB")
        
    except Exception as e:
        log(f"❌ 保存失败: {str(e)}", "ERROR")
        raise

# ============================================================================
# 主函数
# ============================================================================

def main():
    """主执行函数"""
    log_section("🚀 开始生成20天窗口图像数据集")
    log(f"配置:")
    log(f"  数据路径: {DATA_PATH}")
    log(f"  输出目录: {OUTPUT_DIR}")
    log(f"  图像尺寸: {IMAGE_H}x{IMAGE_W}")
    log(f"  Lookback: {LOOKBACK_DAYS}天")
    log(f"  预测窗口: R5(5天) + R20(20天)")
    log(f"  批次数量: {len(YEAR_BATCHES)}个")
    log(f"  测试模式: {'是' if TEST_MODE else '否'}")
    
    total_start_time = time.time()
    
    try:
        # 步骤1: 加载数据
        df = load_and_clean_data()
        
        # 步骤2-4: 逐批次处理
        total_windows = 0
        for batch_idx, (year_start, year_end) in enumerate(YEAR_BATCHES, 1):
            log_section(f"批次 {batch_idx}/{len(YEAR_BATCHES)}: {year_start}-{year_end}")
            batch_start_time = time.time()
            
            # 生成窗口
            windows, stats = generate_windows_for_batch(df, year_start, year_end)
            
            # 保存数据
            if len(windows) > 0:
                save_batch(windows, year_start, year_end)
                total_windows += len(windows)
            
            batch_time = time.time() - batch_start_time
            log(f"✅ 批次 {batch_idx} 完成，耗时: {batch_time/60:.1f}分钟")
            log(f"   本批次窗口: {len(windows):,}")
            log(f"   累计窗口: {total_windows:,}")
        
        # 完成
        total_time = time.time() - total_start_time
        log_section("🎉 全部批次处理完成！")
        log(f"总耗时: {total_time/3600:.2f}小时")
        log(f"总窗口数: {total_windows:,}")
        log(f"输出目录: {OUTPUT_DIR}")
        log(f"")
        log(f"生成的文件:")
        for year_start, year_end in YEAR_BATCHES:
            prefix = f"I20_{year_start}_{year_end}"
            log(f"  - {prefix}_images.dat")
            log(f"  - {prefix}_R5_labels.feather")
            log(f"  - {prefix}_R20_labels.feather")
        
        return 0
        
    except Exception as e:
        log(f"❌ 程序异常终止: {str(e)}", "ERROR")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
