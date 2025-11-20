# I60 Mini验证项目 - 当前状态

**更新时间**: 2025-11-10 15:19  
**状态**: Phase 1 进行中（数据生成）

---

## 项目概述

使用2018-2019年数据快速验证First-Close归一化是否能消除I20模型的预测反转问题。

### 核心问题
I20模型出现严重的预测反转：
- Test AUC: 0.5263（接近随机）
- Sharpe Ratio: **-0.632**（负向）
- 反向操作Sharpe: +14.41（说明预测完全反转）

### 解决方案
**I60配置 + First-Close归一化**

---

## 当前进度

### ✅ Phase 0: 环境准备（已完成）

- [x] 压缩旧日志文件
- [x] 创建文件夹结构
  - `img_data/I60_mini/`
  - `scripts/I60/`
  - `models/I60/`
  - `results/I60/`
  - `docs/`
- [x] 磁盘空间检查：821GB可用（充足）

### 🔄 Phase 1: 数据生成（进行中）

**状态**: 运行中  
**PID**: 1297055  
**开始时间**: 2025-11-10 15:14:45  
**已运行**: 4分42秒  
**进度**: 22/4617 股票（0.5%）  

**当前速度**: ~1.89秒/股票  
**预计总时间**: 约2.4小时（比预期快！）

**日志位置**: `/u/erdos/csga/yt35/project/logs/I60_mini_generation.log`

**监控命令**:
```bash
tail -f /u/erdos/csga/yt35/project/logs/I60_mini_generation.log
bash /u/erdos/csga/yt35/project/scripts/I60/monitor_I60_mini.sh
```

### ⏳ Phase 2: 模型训练（待启动）

**脚本**: `scripts/I60/train_I60_mini.py` ✅ 已创建  
**配置**:
- 4层CNN架构（64→128→256→512）
- 随机分割验证集（70/30）
- 20 epochs
- 预计时间：12-20小时

**启动方式**（数据生成完成后）:
```bash
cd /u/erdos/csga/yt35/project
nohup python -u scripts/I60/train_I60_mini.py > logs/I60_mini_training.log 2>&1 &
echo $! > logs/I60_mini_training.pid
```

或使用自动化脚本（已在后台运行）:
```bash
nohup bash scripts/I60/auto_train_after_data_gen.sh > logs/auto_train.log 2>&1 &
```

### ⏳ Phase 3: 模型评估（待执行）

**脚本**: `scripts/I60/evaluate_I60_mini.py` ✅ 已创建

**评估指标**:
- AUC（目标：≥0.55）
- Sharpe Ratio（目标：>0）
- 预测方向正确性

**运行方式**（训练完成后）:
```bash
python scripts/I60/evaluate_I60_mini.py
```

---

## 已创建的脚本

### 核心脚本
1. ✅ `scripts/I60/generate_I60_mini.py` - 数据生成（运行中）
2. ✅ `scripts/I60/train_I60_mini.py` - 模型训练
3. ✅ `scripts/I60/evaluate_I60_mini.py` - 模型评估

### 辅助脚本
4. ✅ `scripts/I60/monitor_I60_mini.sh` - 任务监控
5. ✅ `scripts/I60/auto_train_after_data_gen.sh` - 自动化训练
6. ✅ `scripts/I60/README.md` - 使用指南

---

## 关键技术改进

### 1. First-Close归一化（Critical）
```python
# I20错误实现（缺少First-Close归一化）
p_min = min(low_arr.min(), ...)
p_max = max(high_arr.max(), ...)

# I60正确实现
first_close = close_arr[0]
open_norm = open_arr / first_close  # 第一天收盘价=1.0
high_norm = high_arr / first_close
low_norm = low_arr / first_close
close_norm = close_arr / first_close
# 然后再Min-Max映射
```

### 2. I60配置
- 窗口：60天（vs I20的20天）
- 图像：96×180像素（vs I20的64×60）
- 预测：20天收益（vs I20的5天）

### 3. 4层CNN架构
```
Input (96×180×1)
  ↓
Conv1 (1→64) → BN → LeakyReLU → MaxPool(2×1)
  ↓
Conv2 (64→128) → BN → LeakyReLU → MaxPool(2×1)
  ↓
Conv3 (128→256) → BN → LeakyReLU → MaxPool(2×1)
  ↓
Conv4 (256→512) → BN → LeakyReLU → MaxPool(2×1)  ← 新增
  ↓
Flatten → 176,128 features
  ↓
Dropout(0.5) → FC(176,128→2)
```

### 4. 随机分割验证集
- I20：时间分割（2000-2001作为验证集）
- I60：70/30随机分割训练期数据（与论文一致）

---

## 预期时间线

```
✅ Day 1 (今天) 00:00-00:30   环境准备
🔄 Day 1 (今天) 15:14-17:30   数据生成（预计2.4小时）
⏳ Day 1-2      17:30-08:30   模型训练（预计15小时）
⏳ Day 2        08:30-09:00   模型评估
---
总计：约18小时完成Mini验证
```

---

## 成功标准

| 指标 | I20 Model 1 | I60 Mini目标 | 判断标准 |
|------|-------------|-------------|---------|
| Test AUC | 0.5263 | **≥0.55** | 显著优于随机 |
| Sharpe (原始) | -0.632 | **>0** | 不再负向 |
| 预测方向 | 反转 | **正确** | 预测上涨收益>预测下跌收益 |

---

## 下一步决策

### 如果Mini验证成功 ✅
→ 进入Phase 4：全量I60训练
- 数据生成：1993-2019（~270GB，22小时）
- 模型训练：1个模型，100 epochs（~100小时）
- 总计：约5-6天

### 如果Mini验证失败 ❌
→ 重新分析问题原因
- 检查是否还有其他实现错误
- 考虑其他可能的原因（市场regime变化等）
- 避免浪费5-6天进行全量训练

---

## 监控和管理

### 实时监控
```bash
# 查看数据生成进度
tail -f /u/erdos/csga/yt35/project/logs/I60_mini_generation.log

# 查看训练进度（训练开始后）
tail -f /u/erdos/csga/yt35/project/logs/I60_mini_training.log

# 使用监控脚本
bash /u/erdos/csga/yt35/project/scripts/I60/monitor_I60_mini.sh
```

### 停止任务
```bash
# 停止数据生成
kill $(cat /u/erdos/csga/yt35/project/logs/I60_mini_generation.pid)

# 停止训练
kill $(cat /u/erdos/csga/yt35/project/logs/I60_mini_training.pid)
```

### 检查输出
```bash
# 检查数据文件
ls -lh /u/erdos/csga/yt35/project/img_data/I60_mini/

# 检查模型文件
ls -lh /u/erdos/csga/yt35/project/models/I60/

# 检查结果文件
ls -lh /u/erdos/csga/yt35/project/results/I60/
```

---

## 联系信息

- **项目**: I60 Mini验证
- **目标**: 验证First-Close归一化效果
- **开始日期**: 2025-11-10
- **预计完成**: 2025-11-11

---

**备注**: 本文档会随着项目进展持续更新。



