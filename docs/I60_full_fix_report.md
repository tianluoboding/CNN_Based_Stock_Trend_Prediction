# I60 Full数据生成修复报告

**日期**: 2025-11-15  
**状态**: ✅ 脚本已修复，等待手动重启

---

## 问题诊断

### 原始错误
```
numpy.core._exceptions._ArrayMemoryError: Unable to allocate 533. GiB for an array with shape (33116119, 96, 180) and data type uint8
```

### 根本原因
- **数据处理成功**: 成功生成了33,116,119个窗口（98.98%成功率）
- **渲染失败**: `save_batch`函数尝试一次性分配533GB内存来渲染所有图像
- **代码问题**: 第299行 `images = np.zeros((n_samples, IMAGE_H, IMAGE_W), dtype=np.uint8)` 没有实现分批处理

---

## 修复方案

### 关键改进
1. **分批渲染**: 每次只处理100,000个样本（约1.6GB内存）
2. **总批次数**: 331批次（33,116,119 / 100,000）
3. **内存安全**: 每批最多使用1.6GB，远低于可用内存
4. **进度跟踪**: 每批完成后显示进度和预计时间

### 修改的代码段
```python
# 修复前（错误）
images = np.zeros((n_samples, IMAGE_H, IMAGE_W), dtype=np.uint8)
for idx, w in enumerate(tqdm(windows, desc="渲染图像")):
    img = render_candlestick_I60(...)
    images[idx] = img

# 修复后（正确）
RENDER_BATCH_SIZE = 100000
images_mmap = np.memmap(images_path, dtype='uint8', mode='w+', 
                        shape=(n_samples, IMAGE_H, IMAGE_W))

for batch_idx in range(n_batches):
    start_idx = batch_idx * RENDER_BATCH_SIZE
    end_idx = min(start_idx + RENDER_BATCH_SIZE, n_samples)
    batch_windows = windows[start_idx:end_idx]
    
    # 只为当前批次分配内存
    batch_images = np.zeros((batch_size, IMAGE_H, IMAGE_W), dtype=np.uint8)
    
    # 渲染当前批次
    for i, w in enumerate(tqdm(batch_windows)):
        img = render_candlestick_I60(...)
        batch_images[i] = img
    
    # 写入memmap并释放内存
    images_mmap[start_idx:end_idx] = batch_images
    images_mmap.flush()
    del batch_images
```

---

## 预计性能

### 时间估算
- **每个样本渲染时间**: ~3-5秒（基于Mini数据生成经验）
- **总样本数**: 33,116,119
- **预计总时间**: 30-50小时
- **完成时间**: 约2025-11-17 00:00（如果现在启动）

### 资源使用
- **内存峰值**: ~2GB（批处理 + 系统开销）
- **磁盘空间**: ~570GB（最终文件大小）
- **CPU**: 单核100%（渲染过程）

---

## 手动重启步骤

由于SSH密钥问题，需要手动在node002上重启任务：

### 步骤1: 登录ciscluster
```bash
ssh ciscluster
```

### 步骤2: 修复node002的SSH密钥
```bash
ssh-keygen -R node002 -f ~/.ssh/known_hosts
```

### 步骤3: 登录node002
```bash
ssh node002  # 输入 yes 接受新密钥
```

### 步骤4: 在node002上执行
```bash
cd /u/erdos/csga/yt35/project

# 清理旧进程
pkill -f generate_I60_full.py

# 启动新任务（使用修复后的脚本）
nohup python -u scripts/I60/generate_I60_full.py > logs/I60_full_generation.log 2>&1 &

# 保存PID
echo $! > logs/I60_full_generation.pid

# 查看PID
cat logs/I60_full_generation.pid

# 查看初始日志
sleep 3
tail -30 logs/I60_full_generation.log
```

### 步骤5: 退出并监控
```bash
# 按 Ctrl+D 退出node002
# 按 Ctrl+D 退出ciscluster

# 回到erdos后，运行监控脚本
/u/erdos/csga/yt35/project/scripts/I60/monitor_all.sh
```

---

## 验证清单

任务启动后，确认以下内容：

- [ ] 日志显示"将分 331 批次处理"
- [ ] 日志显示"批次 1/331: 处理样本 0 - 100,000"
- [ ] 没有内存错误
- [ ] 进度条正常显示
- [ ] memmap文件正在创建（`I60_1993_2019_images.dat`）

---

## 并行任务状态

### I60 Mini训练（node001 GPU1）
- **状态**: ✅ 运行中
- **进度**: Batch 2940/9652 (30%)
- **预计完成**: 2025-11-16 10:00（约20小时）

### I60 Full数据生成（node002）
- **状态**: ⏳ 等待手动重启
- **预计完成**: 2025-11-17 00:00（约50小时）

---

## 下一步计划

1. **立即**: 手动重启node002上的Full数据生成
2. **11-16 10:00**: Mini训练完成，运行评估
3. **11-17 00:00**: Full数据生成完成，验证数据
4. **11-17 02:00**: 如果Mini效果好，启动Full训练

---

## 技术总结

### 教训
- 处理大规模数据时，必须实现真正的批处理
- 预分配大数组前要检查内存需求
- 使用`np.memmap`可以避免内存限制，但仍需分批写入

### 最佳实践
- 批处理大小应根据可用内存动态调整
- 每批完成后立即释放内存（`del`）
- 使用进度条和日志跟踪长时间任务
- 定期flush memmap确保数据持久化

---

**报告生成时间**: 2025-11-15 17:40  
**修复人员**: AI Assistant  
**审核状态**: 待用户确认重启



