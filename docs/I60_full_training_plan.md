# I60 Full模型训练计划

**日期**: 2025-11-16  
**状态**: 待执行（等待Mini评估结果）

---

## 1. 训练前提条件

### 1.1 数据准备 ✅
- [x] I60 Full数据生成完成
  - 样本数: 33,116,119
  - 图像大小: 532.95 GB
  - 标签文件: 1.8 GB
  - 数据路径: `/u/erdos/csga/yt35/project/img_data/I60_full/`

### 1.2 Mini验证 🔄
- [ ] I60 Mini评估完成（运行中，PID: 2897818）
- [ ] Sharpe Ratio > 0（确认First-Close归一化修复成功）
- [ ] 与I20结果对比分析

### 1.3 资源确认
- [ ] GPU可用性检查（node001或node003）
- [ ] 磁盘空间充足（当前剩余277GB，需要~50GB存储模型和日志）

---

## 2. 训练配置

### 2.1 数据分割（严格按照论文）
```
训练+验证期: 1993-2000
  - 随机分割: 70% 训练 / 30% 验证
  - Stratified split (保持标签平衡)
  
测试期: 2001-2019
  - 用于最终评估
  - 不参与训练过程
```

### 2.2 模型架构（4层CNN）
```python
Layer 1: Conv2d(1, 64, kernel=(5,3)) + BatchNorm + LeakyReLU(0.01) + MaxPool(2,1) + Dropout(0.5)
Layer 2: Conv2d(64, 128, kernel=(5,3)) + BatchNorm + LeakyReLU(0.01) + MaxPool(2,1) + Dropout(0.5)
Layer 3: Conv2d(128, 256, kernel=(5,3)) + BatchNorm + LeakyReLU(0.01) + MaxPool(2,1) + Dropout(0.5)
Layer 4: Conv2d(256, 512, kernel=(5,3)) + BatchNorm + LeakyReLU(0.01) + MaxPool(2,1) + Dropout(0.5)
FC: Linear(512*2*172, 2)

输入: (96, 180) 灰度图像
输出: 2类（Up/Down）
```

### 2.3 训练超参数
```python
Epochs: 50
Batch Size: 256
Learning Rate: 0.001
Optimizer: Adam
Loss: CrossEntropyLoss
Early Stopping: Patience=10 (基于Val AUC)
```

### 2.4 数据加载
```python
# 使用MemMapDataset避免内存溢出
Dataset: MemMapDataset
  - images: np.memmap (33,116,119, 96, 180)
  - labels: feather格式
  
DataLoader:
  - num_workers: 4
  - pin_memory: True (GPU训练)
  - shuffle: True (训练集)
```

---

## 3. 训练步骤

### 3.1 创建训练脚本
**文件**: `/u/erdos/csga/yt35/project/scripts/I60/train_I60_full.py`

**关键修改**（相比Mini脚本）:
1. 数据路径: `I60_mini` → `I60_full`
2. 年份范围: 2018-2019 → 1993-2019
3. 数据分割: 按年份分割训练/验证/测试
4. Checkpoint频率: 每5个epoch保存一次（防止中断）

### 3.2 训练命令
```bash
# 在node001或node003上执行
cd /u/erdos/csga/yt35/project

# 后台运行训练
nohup python -u scripts/I60/train_I60_full.py > logs/I60_full_training.log 2>&1 &

# 保存PID
echo $! > logs/I60_full_training.pid

# 查看初始日志
tail -50 logs/I60_full_training.log
```

### 3.3 监控命令
```bash
# 实时查看训练日志
tail -f logs/I60_full_training.log

# 查看GPU使用情况
nvidia-smi

# 检查进程状态
ps -p $(cat logs/I60_full_training.pid)
```

---

## 4. 时间和资源估算

### 4.1 训练时间估算

**基于Mini训练经验**:
- Mini数据: 1,764,790 样本
- Mini训练时间: ~20小时 (20 epochs)
- Mini单epoch时间: ~1小时

**Full训练估算**:
- Full数据: 33,116,119 样本（18.8倍）
- 预计单epoch时间: ~18-20小时
- 预计50 epochs总时间: **900-1000小时 (37-42天)**

**优化策略**:
1. **早停机制**: 如果Val AUC在10个epoch内不提升，提前停止
   - 预计实际训练: 20-30 epochs
   - 优化后总时间: **360-600小时 (15-25天)**

2. **Checkpoint恢复**: 每5个epoch保存，中断后可恢复

3. **分阶段训练**:
   - 阶段1: 训练20 epochs，观察收敛情况
   - 阶段2: 根据结果决定是否继续

### 4.2 资源需求

**GPU**:
- 类型: NVIDIA Tesla V100 (16GB)
- 数量: 1个
- 位置: node001 (device 0或1) 或 node003

**内存**:
- 训练时: ~8-10GB (batch_size=256)
- MemMap加载: 不占用主内存

**磁盘**:
- 模型checkpoint: ~500MB/个 × 10个 = 5GB
- 训练日志: ~5GB
- 评估结果: ~2GB
- **总需求: ~12GB**

**当前可用**: 277GB ✅

---

## 5. 训练脚本创建

### 5.1 核心修改点

```python
# 1. 数据路径
DATA_DIR = '/u/erdos/csga/yt35/project/img_data/I60_full'
IMAGES_FILE = 'I60_1993_2019_images.dat'
LABELS_FILE = 'I60_1993_2019_R20_labels.feather'

# 2. 数据分割（按论文要求）
def split_data_by_year(labels_df):
    """
    训练+验证: 1993-2000 (随机70/30分割)
    测试: 2001-2019
    """
    labels_df['Date'] = pd.to_datetime(labels_df['Date'])
    labels_df['Year'] = labels_df['Date'].dt.year
    
    # 训练+验证期
    train_val_mask = labels_df['Year'] <= 2000
    train_val_df = labels_df[train_val_mask].reset_index(drop=True)
    
    # 测试期
    test_df = labels_df[~train_val_mask].reset_index(drop=True)
    
    # 随机分割训练/验证（70/30）
    train_indices, val_indices = train_test_split(
        np.arange(len(train_val_df)),
        test_size=0.3,
        random_state=42,
        stratify=train_val_df['Label'].values
    )
    
    return train_indices, val_indices, test_df.index.values

# 3. Checkpoint保存策略
def save_checkpoint(epoch, model, optimizer, val_auc, is_best=False):
    """每5个epoch保存checkpoint，最佳模型单独保存"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_auc': val_auc
    }
    
    # 定期checkpoint
    if epoch % 5 == 0:
        path = f'models/I60/I60_full_epoch_{epoch}.pt'
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")
    
    # 最佳模型
    if is_best:
        path = f'models/I60/I60_full_best_auc_{val_auc:.4f}.pt'
        torch.save(checkpoint, path)
        print(f"Best model saved: {path}")

# 4. 早停机制
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_auc = 0
        
    def __call__(self, val_auc):
        if val_auc > self.best_auc + self.min_delta:
            self.best_auc = val_auc
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"Early stopping triggered after {self.counter} epochs without improvement")
                return True
        return False
```

### 5.2 训练循环优化

```python
# 添加更详细的进度跟踪
for epoch in range(1, num_epochs + 1):
    epoch_start = time.time()
    
    # 训练
    train_loss, train_auc = train_epoch(model, train_loader, criterion, optimizer, device)
    
    # 验证
    val_loss, val_auc = validate(model, val_loader, criterion, device)
    
    epoch_time = time.time() - epoch_start
    
    # 估算剩余时间
    remaining_epochs = num_epochs - epoch
    estimated_time = remaining_epochs * epoch_time
    
    print(f"Epoch {epoch}/{num_epochs}")
    print(f"  Train Loss: {train_loss:.4f}, Train AUC: {train_auc:.4f}")
    print(f"  Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
    print(f"  Time: {epoch_time/3600:.2f}h")
    print(f"  Estimated remaining: {estimated_time/3600:.1f}h ({estimated_time/3600/24:.1f} days)")
    
    # 保存checkpoint
    is_best = val_auc > best_val_auc
    if is_best:
        best_val_auc = val_auc
    save_checkpoint(epoch, model, optimizer, val_auc, is_best)
    
    # 早停检查
    if early_stopping(val_auc):
        print(f"Training stopped early at epoch {epoch}")
        break
```

---

## 6. 风险和应对

### 6.1 潜在风险

| 风险 | 概率 | 影响 | 应对措施 |
|------|------|------|----------|
| 训练时间过长 | 高 | 中 | 早停机制，分阶段训练 |
| GPU资源被占用 | 中 | 高 | 提前预约，准备备用节点 |
| 训练中断 | 中 | 中 | Checkpoint恢复机制 |
| 过拟合 | 低 | 中 | Dropout(0.5)，早停 |
| 磁盘空间不足 | 低 | 高 | 定期清理旧checkpoint |

### 6.2 中断恢复

```python
# 从checkpoint恢复训练
def load_checkpoint(checkpoint_path, model, optimizer):
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_auc = checkpoint['val_auc']
    return start_epoch, best_val_auc

# 使用方法
if os.path.exists('models/I60/I60_full_epoch_20.pt'):
    start_epoch, best_val_auc = load_checkpoint(
        'models/I60/I60_full_epoch_20.pt', model, optimizer
    )
    print(f"Resuming from epoch {start_epoch}")
else:
    start_epoch = 1
    best_val_auc = 0
```

---

## 7. 执行时间表

### 7.1 立即执行（今天）
- [x] 后台运行I60 Mini评估（已启动）
- [ ] 等待评估结果（预计1-2小时）
- [ ] 分析Sharpe Ratio和十分位组合收益

### 7.2 条件执行（今天晚上）
**如果Mini Sharpe Ratio > 0**:
1. 创建`train_I60_full.py`脚本
2. 检查GPU可用性
3. 启动I60 Full训练（后台运行）
4. 设置监控脚本

**如果Mini Sharpe Ratio ≤ 0**:
1. 分析失败原因
2. 检查数据处理流程
3. 调试后重新训练Mini

### 7.3 训练期间（未来15-25天）
- 每天检查训练进度
- 监控Val AUC曲线
- 观察是否触发早停
- 定期清理旧checkpoint（保留最近3个）

### 7.4 训练完成后
1. 运行完整评估（训练集、验证集、测试集）
2. 计算Sharpe Ratio、十分位组合收益
3. 与I20、I60 Mini对比
4. 生成最终报告

---

## 8. 成功标准

### 8.1 训练成功指标
- Val AUC > 0.80（至少保持Mini水平）
- 训练收敛（Loss稳定下降）
- 无过拟合（Train AUC - Val AUC < 0.15）

### 8.2 财务性能指标
- **Sharpe Ratio > 1.0**（论文中为1.5-2.0）
- H-L收益 > 5% 年化
- 十分位组合单调性（D1 < D2 < ... < D10）

### 8.3 对比I20基准
- Val AUC提升 > 50%
- Sharpe Ratio从负转正
- 预测方向正确（不再反转）

---

## 9. 下一步行动

### 优先级1: 等待Mini评估结果
```bash
# 监控评估进度
tail -f logs/I60_mini_evaluation.log

# 检查是否完成
ps -p $(cat logs/I60_mini_evaluation.pid)
```

### 优先级2: 准备Full训练脚本
- 复制`train_I60_mini.py` → `train_I60_full.py`
- 修改数据路径和分割逻辑
- 添加checkpoint和早停机制
- 测试脚本（dry run）

### 优先级3: 资源协调
- 检查node001和node003的GPU使用情况
- 预约GPU时间段
- 确认磁盘空间充足

---

## 10. 监控脚本

创建统一监控脚本: `scripts/I60/monitor_full_training.sh`

```bash
#!/bin/bash

echo "========================================================================"
echo "  I60 Full训练监控"
echo "========================================================================"

# 检查进程
if [ -f logs/I60_full_training.pid ]; then
    PID=$(cat logs/I60_full_training.pid)
    if ps -p $PID > /dev/null; then
        echo "✅ 训练进程运行中 (PID: $PID)"
    else
        echo "❌ 训练进程已停止"
    fi
else
    echo "❌ 未找到PID文件"
fi

echo ""
echo "【最近训练日志】"
echo "------------------------------------------------------------------------"
tail -30 logs/I60_full_training.log

echo ""
echo "【GPU使用情况】"
echo "------------------------------------------------------------------------"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv

echo ""
echo "【磁盘空间】"
echo "------------------------------------------------------------------------"
df -h /u/erdos | tail -1

echo ""
echo "========================================================================"
```

---

## 附录: 论文要求对照

| 项目 | 论文要求 | 当前实现 | 状态 |
|------|----------|----------|------|
| 窗口长度 | 60天 | 60天 | ✅ |
| 图像尺寸 | 96×180 | 96×180 | ✅ |
| 归一化 | First-Close=1 | First-Close=1 | ✅ |
| CNN层数 | 4层 | 4层 | ✅ |
| 通道数 | 64→128→256→512 | 64→128→256→512 | ✅ |
| 数据分割 | 1993-2000训练/验证<br>2001-2019测试 | 1993-2000训练/验证<br>2001-2019测试 | ✅ |
| 验证分割 | 随机70/30 | 随机70/30 | ✅ |
| Dropout | 0.5 | 0.5 | ✅ |
| 激活函数 | LeakyReLU | LeakyReLU(0.01) | ✅ |

---

**文档版本**: 1.0  
**创建时间**: 2025-11-16 12:20  
**最后更新**: 2025-11-16 12:20  
**状态**: 待执行（等待Mini评估结果）


