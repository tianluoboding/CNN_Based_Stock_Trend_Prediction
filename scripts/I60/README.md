# I60 Mini验证脚本使用指南

## 概述

本目录包含I60 Mini验证的完整脚本，用于快速验证First-Close归一化是否能消除预测反转问题。

## 关键改进

1. **First-Close归一化**: `price_norm = price / close[0]`
2. **I60配置**: 60天窗口，96×180图像，预测20天收益
3. **4层CNN架构**: 64→128→256→512通道
4. **随机分割验证集**: 70/30随机分割

## 脚本列表

### 1. `generate_I60_mini.py` - 数据生成
生成2018-2019年的I60图像数据（约40,000样本）

**运行方式**:
```bash
cd /u/erdos/csga/yt35/project
nohup python -u scripts/I60/generate_I60_mini.py > logs/I60_mini_generation.log 2>&1 &
echo $! > logs/I60_mini_generation.pid
```

**预期时间**: 6-8小时  
**输出文件**:
- `img_data/I60_mini/I60_2018_2019_images.dat` (~7GB)
- `img_data/I60_mini/I60_2018_2019_R20_labels.feather`

### 2. `train_I60_mini.py` - 模型训练
训练I60 4层CNN模型（20 epochs）

**运行方式**:
```bash
cd /u/erdos/csga/yt35/project
nohup python -u scripts/I60/train_I60_mini.py > logs/I60_mini_training.log 2>&1 &
echo $! > logs/I60_mini_training.pid
```

**预期时间**: 12-20小时  
**输出文件**:
- `models/I60/I60_mini_auc_*.pt` (最佳模型)
- `models/I60/I60_mini_training_history.csv`

### 3. `evaluate_I60_mini.py` - 模型评估
评估模型性能并与I20对比

**运行方式**:
```bash
cd /u/erdos/csga/yt35/project
python scripts/I60/evaluate_I60_mini.py
```

**预期时间**: 5-10分钟  
**输出文件**:
- `results/I60/I60_mini_evaluation.csv`

### 4. `monitor_I60_mini.sh` - 任务监控
监控数据生成或训练进度

**运行方式**:
```bash
bash /u/erdos/csga/yt35/project/scripts/I60/monitor_I60_mini.sh
```

### 5. `auto_train_after_data_gen.sh` - 自动化训练
等待数据生成完成后自动启动训练

**运行方式**:
```bash
nohup bash /u/erdos/csga/yt35/project/scripts/I60/auto_train_after_data_gen.sh > /u/erdos/csga/yt35/project/logs/auto_train.log 2>&1 &
```

## 完整工作流

### 方式1: 手动执行（推荐，便于监控）

```bash
# 步骤1: 启动数据生成
cd /u/erdos/csga/yt35/project
nohup python -u scripts/I60/generate_I60_mini.py > logs/I60_mini_generation.log 2>&1 &
echo $! > logs/I60_mini_generation.pid

# 步骤2: 监控数据生成进度
tail -f logs/I60_mini_generation.log
# 或
bash scripts/I60/monitor_I60_mini.sh

# 步骤3: 数据生成完成后，启动训练
nohup python -u scripts/I60/train_I60_mini.py > logs/I60_mini_training.log 2>&1 &
echo $! > logs/I60_mini_training.pid

# 步骤4: 监控训练进度
tail -f logs/I60_mini_training.log

# 步骤5: 训练完成后，运行评估
python scripts/I60/evaluate_I60_mini.py
```

### 方式2: 自动化执行

```bash
# 启动数据生成
cd /u/erdos/csga/yt35/project
nohup python -u scripts/I60/generate_I60_mini.py > logs/I60_mini_generation.log 2>&1 &
echo $! > logs/I60_mini_generation.pid

# 启动自动化训练（会等待数据生成完成）
nohup bash scripts/I60/auto_train_after_data_gen.sh > logs/auto_train.log 2>&1 &

# 监控整个流程
tail -f logs/auto_train.log
```

## 成功标准

Mini验证成功的标志：

1. **AUC ≥ 0.55**: 显著优于随机（I20为0.5263）
2. **Sharpe Ratio > 0**: 不再负向（I20为-0.632）
3. **预测方向正确**: 预测上涨的平均收益 > 预测下跌的平均收益

如果达到以上标准，说明First-Close归一化有效，可以继续进行全量I60训练。

## 故障排查

### 数据生成失败
```bash
# 查看错误日志
tail -100 logs/I60_mini_generation.log

# 检查数据文件是否存在
ls -lh data/d_ohlc_vol.csv

# 检查磁盘空间
df -h /u/erdos/csga/yt35/
```

### 训练失败
```bash
# 查看错误日志
tail -100 logs/I60_mini_training.log

# 检查数据文件是否生成
ls -lh img_data/I60_mini/

# 检查GPU状态
nvidia-smi
```

### 评估失败
```bash
# 检查模型文件是否存在
ls -lh models/I60/

# 检查数据文件
ls -lh img_data/I60_mini/
```

## 停止任务

```bash
# 停止数据生成
kill $(cat logs/I60_mini_generation.pid)

# 停止训练
kill $(cat logs/I60_mini_training.pid)
```

## 时间线

```
Day 1 (今天):
  00:00-00:30  环境准备 ✓
  00:30-08:30  数据生成（后台运行，进行中...）
  
Day 1-2:
  08:30-23:30  模型训练（后台运行，15小时）
  
Day 2:
  23:30-01:30  评估和决策
  
总计：约1.5天完成Mini验证
```

## 下一步

- **如果成功**: 进行全量I60数据生成（1993-2019，~270GB，22小时）
- **如果失败**: 重新分析问题原因，避免浪费资源

## 联系信息

- 作者: yt35
- 日期: 2025-11-10
- 项目: I60 Mini验证



