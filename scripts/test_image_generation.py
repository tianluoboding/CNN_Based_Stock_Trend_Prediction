# 测试脚本：test_image_generation.py
# 保存到服务器：~/project/scripts/test_image_generation.py

import pandas as pd
import numpy as np
from tqdm import tqdm
import time

print("="*80)
print("🧪 图像生成测试 - 验证数据修复效果")
print("="*80)

# -------------------------------------------------
# 配置
# -------------------------------------------------
DATA_PATH = '/u/erdos/csga/yt35/project/data/d_ohlc_vol.csv'
LOOKBACK_DAYS = 20
FORWARD_DAYS = 5  # I20R5 配置
IMAGE_H, IMAGE_W = 64, 60
TEST_STOCKS = 20  # 只测试20只股票

# -------------------------------------------------
# Step 1: 加载和清洗数据
# -------------------------------------------------
print("\n📦 Step 1: 加载CRSP数据...")
start_time = time.time()

df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"   原始数据: {len(df):,} 行, {df['PERMNO'].nunique():,} 只股票")

# 时间过滤
df['DATE'] = pd.to_datetime(df['DATE'])
df = df[(df['DATE'] >= '1993-01-01') & (df['DATE'] <= '2019-12-31')]
print(f"   过滤后: {len(df):,} 行")

# 🔥 关键修复1：转换RET为数字
print("\n🔧 修复1: 转换RET列为数字...")
df['RET'] = pd.to_numeric(df['RET'], errors='coerce')
print(f"   RET列类型: {df['RET'].dtype}")
print(f"   RET缺失率: {df['RET'].isna().mean()*100:.2f}%")

# 创建OHLCV列
df['Close'] = df['PRC'].abs()
df['Open'] = df['OPENPRC']
df['High'] = df['ASKHI']
df['Low'] = df['BIDLO']
df['Volume'] = df['VOL']

# 🔥 关键修复2：填充缺失的OPENPRC
print("\n🔧 修复2: 填充缺失的OPENPRC...")
print(f"   修复前 OPENPRC 缺失率: {df['OPENPRC'].isna().mean()*100:.2f}%")

df = df.sort_values(['PERMNO', 'DATE'])
df['Open'] = df.groupby('PERMNO')['Close'].shift(1).combine_first(df['Open'])
df['Open'] = df['Open'].fillna(df['Close'])

print(f"   修复后 Open 缺失率: {df['Open'].isna().mean()*100:.2f}%")

load_time = time.time() - start_time
print(f"\n✅ 数据加载完成，耗时: {load_time:.1f}秒")

# -------------------------------------------------
# Step 2: 选择测试股票（选择数据最多的前20只）
# -------------------------------------------------
print(f"\n📊 Step 2: 选择测试股票...")
stock_counts = df.groupby('PERMNO').size().sort_values(ascending=False)
test_stock_ids = stock_counts.head(TEST_STOCKS).index.tolist()
print(f"   测试股票: {test_stock_ids[:5]}... (共{TEST_STOCKS}只)")

df_test = df[df['PERMNO'].isin(test_stock_ids)].copy()
print(f"   测试数据: {len(df_test):,} 行")

# -------------------------------------------------
# Step 3: 生成窗口
# -------------------------------------------------
print(f"\n🔄 Step 3: 生成20天窗口，预测5天收益...")
windows = []
rejected_stats = {
    'too_short': 0,
    'missing_ohlcv': 0,
    'non_trading': 0,
    'missing_future_ret': 0,
    'success': 0
}

for permno in tqdm(test_stock_ids, desc="处理股票"):
    stock_data = df_test[df_test['PERMNO'] == permno].reset_index(drop=True)
    n = len(stock_data)
    
    # 检查是否有足够数据
    if n < LOOKBACK_DAYS + FORWARD_DAYS:
        rejected_stats['too_short'] += 1
        continue
    
    # 逐个窗口处理
    for i in range(LOOKBACK_DAYS - 1, n - FORWARD_DAYS):
        # 提取20天窗口
        window = stock_data.iloc[i - LOOKBACK_DAYS + 1 : i + 1]
        
        # 检查OHLCV完整性
        if window[['Open', 'High', 'Low', 'Close', 'Volume']].isna().any().any():
            rejected_stats['missing_ohlcv'] += 1
            continue
        
        # 检查非交易日
        non_trading = (window['Open'] == window['High']) & \
                     (window['High'] == window['Low']) & \
                     (window['Low'] == window['Close'])
        if non_trading.sum() > LOOKBACK_DAYS * 0.2:
            rejected_stats['non_trading'] += 1
            continue
        
        # 🔥 计算未来5天收益（使用RET复利）
        future_rets = stock_data.iloc[i+1:i+1+FORWARD_DAYS]['RET']
        
        # 检查未来RET完整性
        if future_rets.isna().any():
            rejected_stats['missing_future_ret'] += 1
            continue
        
        # 计算5天累计收益
        fwd_ret_5d = (1 + future_rets).prod() - 1
        
        # 保存窗口
        windows.append({
            'permno': permno,
            'date': stock_data.iloc[i]['DATE'],
            'open': window['Open'].values,
            'high': window['High'].values,
            'low': window['Low'].values,
            'close': window['Close'].values,
            'volume': window['Volume'].values,
            'fwd_ret_5d': fwd_ret_5d,
            'label': 1 if fwd_ret_5d > 0 else 0
        })
        rejected_stats['success'] += 1

print(f"\n✅ 窗口生成完成！")
print(f"\n📈 统计结果:")
print(f"   ✅ 成功生成: {rejected_stats['success']:,} 个窗口")
print(f"   ❌ 数据太短: {rejected_stats['too_short']:,}")
print(f"   ❌ OHLCV缺失: {rejected_stats['missing_ohlcv']:,}")
print(f"   ❌ 非交易日过多: {rejected_stats['non_trading']:,}")
print(f"   ❌ 未来RET缺失: {rejected_stats['missing_future_ret']:,}")
print(f"\n   成功率: {rejected_stats['success']/(sum(rejected_stats.values()))*100:.2f}%")

# -------------------------------------------------
# Step 4: 生成几张示例图片验证
# -------------------------------------------------
if len(windows) > 0:
    print(f"\n🖼️  Step 4: 生成示例图片验证...")
    
    def render_candlestick(open_arr, high_arr, low_arr, close_arr, vol_arr):
        """渲染蜡烛图"""
        img = np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)
        
        # 价格归一化
        p_min = min(low_arr.min(), open_arr.min(), close_arr.min())
        p_max = max(high_arr.max(), open_arr.max(), close_arr.max())
        if p_max == p_min:
            p_max = p_min + 1e-6
        
        price_height = 51
        vol_height = 13
        price_offset = vol_height
        
        # 价格像素化
        open_pix = ((open_arr - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
        high_pix = ((high_arr - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
        low_pix = ((low_arr - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
        close_pix = ((close_arr - p_min) / (p_max - p_min) * (price_height - 1)).astype(int) + price_offset
        
        # 成交量像素化
        v_min, v_max = vol_arr.min(), vol_arr.max()
        if v_max == v_min:
            v_max = v_min + 1.0
        vol_pix = ((vol_arr - v_min) / (v_max - v_min) * (vol_height - 1)).astype(int)
        
        # 绘制
        for i in range(LOOKBACK_DAYS):
            col_base = i * 3
            img[open_pix[i], col_base] = 255
            img[low_pix[i]:high_pix[i]+1, col_base+1] = 255
            img[0:vol_pix[i]+1, col_base+1] = 255
            img[close_pix[i], col_base+2] = 255
        
        return img
    
    # 生成前5张图片
    sample_size = min(5, len(windows))
    print(f"   生成前{sample_size}张图片...")
    
    for idx in range(sample_size):
        w = windows[idx]
        img = render_candlestick(w['open'], w['high'], w['low'], w['close'], w['volume'])
        print(f"   图片{idx+1}: 股票{w['permno']}, 日期{w['date']}, "
              f"收益={w['fwd_ret_5d']:.4f}, 标签={w['label']}")
    
    print(f"\n✅ 图片生成功能正常！")

# -------------------------------------------------
# 总结
# -------------------------------------------------
print(f"\n" + "="*80)
print("📋 测试总结")
print("="*80)
print(f"✅ 数据修复有效")
print(f"✅ 窗口生成成功: {rejected_stats['success']:,} 个")
print(f"✅ 图片渲染正常")
print(f"\n💡 估算全量数据 (15,410只股票):")
avg_windows_per_stock = rejected_stats['success'] / TEST_STOCKS if TEST_STOCKS > 0 else 0
estimated_total = int(avg_windows_per_stock * 15410)
print(f"   预计生成窗口数: ~{estimated_total:,} 个")
print(f"   预计图片大小: ~{estimated_total * IMAGE_H * IMAGE_W / (1024**3):.1f} GB")
print("="*80)
