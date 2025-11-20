# I60 Full模型训练启动说明

**日期**: 2025-11-16  
**状态**: 准备就绪，等待Mini评估结果

---

## 训练脚本已完成

所有功能已实现并测试通过：
- ✅ 数据加载和年份分割 (1993-2000训练/验证, 2001-2019测试)
- ✅ 4层CNN模型架构 (64→128→256→512)
- ✅ Checkpoint保存和恢复机制
- ✅ 早停机制 (patience=10)
- ✅ 进度跟踪和剩余时间估算
- ✅ 自动清理旧checkpoint (保留最近3个)

---

## 启动前检查清单

### 1. 确认Mini评估结果
```bash
# 检查评估是否完成
ps -p $(cat /u/erdos/csga/yt35/project/logs/I60_mini_evaluation.pid)

# 查看评估日志
tail -100 /u/erdos/csga/yt35/project/logs/I60_mini_evaluation.log
```

**决策标准**:
- 如果 Sharpe Ratio > 0 → 继续Full训练
- 如果 Sharpe Ratio ≤ 0 → 需要进一步调试

### 2. 确认数据完整性
```bash
# 检查数据文件
ls -lh /u/erdos/csga/yt35/project/img_data/I60_full/

# 应该看到:
# I60_1993_2019_images.dat (533GB)
# I60_1993_2019_R20_labels.feather (1.8GB)
```

### 3. 确认GPU可用性
```bash
# 在node001或node003上检查
nvidia-smi

# 确认有可用的GPU且内存充足 (需要10-12GB)
```

### 4. 确认磁盘空间
```bash
df -h /u/erdos

# 需要至少20GB可用空间用于checkpoint和日志
```

---

## 启动训练

### 方式1: 直接启动（推荐）
```bash
cd /u/erdos/csga/yt35/project

# 后台运行训练
nohup python -u scripts/I60/train_I60_full.py > logs/I60_full_training.log 2>&1 &

# 保存PID
echo $! > logs/I60_full_training.pid

# 查看PID
cat logs/I60_full_training.pid

# 查看初始日志（等待几秒）
sleep 5
tail -50 logs/I60_full_training.log
```

### 方式2: 使用screen（更稳定）
```bash
# 创建新screen会话
screen -S i60_full_training

# 在screen中运行
cd /u/erdos/csga/yt35/project
python -u scripts/I60/train_I60_full.py 2>&1 | tee logs/I60_full_training.log

# 分离screen: Ctrl+A, 然后按D
# 重新连接: screen -r i60_full_training
```

---

## 监控训练

### 实时监控
```bash
# 查看实时日志
tail -f /u/erdos/csga/yt35/project/logs/I60_full_training.log

# 使用监控脚本
/u/erdos/csga/yt35/project/scripts/I60/monitor_full_training.sh
```

### 检查进程状态
```bash
# 检查进程是否运行
ps -p $(cat /u/erdos/csga/yt35/project/logs/I60_full_training.pid)

# 查看GPU使用
nvidia-smi

# 查看磁盘使用
df -h /u/erdos
```

### 查看训练进度
```bash
# 查看最近的epoch结果
tail -100 /u/erdos/csga/yt35/project/logs/I60_full_training.log | grep "Epoch.*Summary"

# 查看checkpoint文件
ls -lht /u/erdos/csga/yt35/project/models/I60/I60_full_* | head -10
```

---

## 训练配置

### 数据配置
- 总样本: 33,116,119
- 训练集 (1993-2000, 70%): ~9,184,582 样本
- 验证集 (1993-2000, 30%): ~3,936,250 样本
- 测试集 (2001-2019): 19,995,287 样本

### 模型配置
- 架构: 4层CNN (64→128→256→512)
- 参数量: ~23M
- Dropout: 0.5
- 激活函数: LeakyReLU(0.01)

### 训练配置
- Epochs: 50 (带早停)
- Batch Size: 256
- Learning Rate: 0.001
- Optimizer: Adam (weight_decay=1e-4)
- Early Stopping: patience=10

### 时间估算
- 单epoch: ~18-20小时
- 50 epochs: ~900-1000小时 (37-42天)
- 早停优化后: ~360-600小时 (15-25天)

---

## Checkpoint管理

### 自动保存
- **定期checkpoint**: 每5个epoch保存
  - 文件名: `I60_full_epoch_{epoch}.pt`
  - 自动清理: 只保留最近3个
  
- **最佳模型**: Val AUC提升时保存
  - 文件名: `I60_full_best_auc_{auc:.4f}.pt`
  - 自动覆盖旧的最佳模型

### 从中断恢复
如果训练中断，脚本会自动：
1. 查找最新的checkpoint文件
2. 加载模型和优化器状态
3. 从下一个epoch继续训练

无需手动操作，直接重新运行训练脚本即可。

---

## 早停机制

### 触发条件
- 连续10个epoch Val AUC无提升（min_delta=0.001）
- 自动停止训练并保存最终状态

### 监控
训练日志会显示：
```
Early stopping counter: 3/10
```

当counter达到10时，训练自动停止。

---

## 故障排查

### 问题1: 训练进程意外停止
```bash
# 查看日志最后几行
tail -50 /u/erdos/csga/yt35/project/logs/I60_full_training.log

# 常见原因:
# - GPU内存不足: 降低batch_size
# - 磁盘空间不足: 清理旧文件
# - 系统重启: 重新运行训练脚本（自动恢复）
```

### 问题2: GPU内存不足
```bash
# 修改batch_size (在train_I60_full.py中)
# 将 batch_size=256 改为 batch_size=128
```

### 问题3: 磁盘空间不足
```bash
# 清理旧的checkpoint
cd /u/erdos/csga/yt35/project/models/I60
rm I60_full_epoch_5.pt  # 删除旧的checkpoint

# 压缩旧日志
gzip /u/erdos/csga/yt35/project/logs/*.log.old
```

---

## 成功标准

### 训练指标
- ✅ Val AUC > 0.80 (至少保持Mini水平0.8525)
- ✅ Train AUC - Val AUC < 0.15 (无严重过拟合)
- ✅ Loss稳定下降

### 财务指标（评估后）
- ✅ Sharpe Ratio > 1.0
- ✅ H-L收益 > 5% 年化
- ✅ 十分位组合单调性

---

## 训练完成后

### 1. 运行评估
```bash
cd /u/erdos/csga/yt35/project
python scripts/I60/evaluate_I60_full.py
```

### 2. 分析结果
- 查看Val AUC和Test AUC
- 计算Sharpe Ratio
- 分析十分位组合收益
- 与I20和I60 Mini对比

### 3. 生成报告
- 整理训练曲线
- 对比不同模型性能
- 分析herding和lottery效应

---

## 联系信息

如有问题，请检查：
1. `/u/erdos/csga/yt35/project/logs/I60_full_training.log` (训练日志)
2. `/u/erdos/csga/yt35/project/docs/I60_full_training_plan.md` (详细计划)
3. `/u/erdos/csga/yt35/project/plan.md` (项目总体计划)

---

**最后更新**: 2025-11-16 14:30  
**状态**: 准备就绪，等待启动


