#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
I60 Monthly模型训练脚本
关键改进：月采样数据 + 日历月收益 + 4层CNN架构 + Checkpoint恢复 + 早停机制

作者: yt35
日期: 2025-11-17
用途: 月度采样数据训练（1993-2019，~1.6M样本）
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import os
from datetime import datetime
import time
import sys
import glob

# ============================================================
# Configuration
# ============================================================
DATA_DIR = '/u/erdos/csga/yt35/project/img_data/I60_monthly'
IMAGES_PATH = '/u/erdos/csga/yt35/project/img_data/I60_full/I60_1993_2019_images.dat'  # Reuse full images
MODELS_DIR = '/u/erdos/csga/yt35/project/models/I60_monthly'
LOGS_DIR = '/u/erdos/csga/yt35/project/logs'

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"{'='*70}")
print(f"I60 Monthly CNN Training")
print(f"{'='*70}")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"PyTorch: {torch.__version__}")
print(f"Data: {DATA_DIR}")
print(f"Images: {IMAGES_PATH}")
print(f"{'='*70}\n")
sys.stdout.flush()

# ============================================================
# Model Architecture - I60 4-Layer CNN (Same as Full)
# ============================================================
class I60_CNN(nn.Module):
    """
    I60 4层CNN架构
    输入: 96×180图像
    输出: 2类（二分类）
    """
    def __init__(self, num_classes=2):
        super(I60_CNN, self).__init__()
        
        # Layer 1: 1 → 64
        self.conv1 = nn.Conv2d(1, 64, kernel_size=(5, 3), padding=0)
        self.bn1 = nn.BatchNorm2d(64)
        self.lrelu1 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        # Layer 2: 64 → 128
        self.conv2 = nn.Conv2d(64, 128, kernel_size=(5, 3), padding=0)
        self.bn2 = nn.BatchNorm2d(128)
        self.lrelu2 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        # Layer 3: 128 → 256
        self.conv3 = nn.Conv2d(128, 256, kernel_size=(5, 3), padding=0)
        self.bn3 = nn.BatchNorm2d(256)
        self.lrelu3 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        # Layer 4: 256 → 512
        self.conv4 = nn.Conv2d(256, 512, kernel_size=(5, 3), padding=0)
        self.bn4 = nn.BatchNorm2d(512)
        self.lrelu4 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.pool4 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        # FC层输入: 512 × 2 × 172 = 176,128
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(512 * 2 * 172, num_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = self.pool1(self.lrelu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.lrelu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.lrelu3(self.bn3(self.conv3(x))))
        x = self.pool4(self.lrelu4(self.bn4(self.conv4(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

# ============================================================
# Dataset with Year-based Split Support
# ============================================================
class I60Dataset(Dataset):
    """
    I60数据集，支持按年份分割
    使用image_idx从full images.dat中读取
    """
    def __init__(self, images_path, labels_df, indices=None, normalize=True, train_stats=None):
        """
        Args:
            images_path: .dat文件路径（full images）
            labels_df: 标签DataFrame（monthly subset）
            indices: 要使用的样本索引（在labels_df中的索引）
            normalize: 是否归一化
            train_stats: (mean, std) 元组，用于验证集
        """
        self.labels_df = labels_df
        n_samples_full = 33116119  # Full dataset size
        
        # 加载图像（memmap，使用full dataset）
        self.images_mmap = np.memmap(images_path, dtype='uint8', mode='r', 
                                      shape=(n_samples_full, 96, 180))
        
        # 如果指定了indices，只使用这些样本
        if indices is not None:
            self.indices = indices
            self.labels = labels_df.iloc[indices]['label_1m'].values
            self.image_indices = labels_df.iloc[indices]['image_idx'].values
        else:
            self.indices = np.arange(len(labels_df))
            self.labels = labels_df['label_1m'].values
            self.image_indices = labels_df['image_idx'].values
        
        # 计算归一化统计量
        if train_stats is None and normalize:
            print("Computing normalization stats from training data...")
            sample_size = min(10000, len(self.indices))
            sample_indices = np.random.choice(self.indices, sample_size, replace=False)
            sample_image_indices = labels_df.iloc[sample_indices]['image_idx'].values
            sample_images = np.array([self.images_mmap[i] for i in sample_image_indices]).astype(np.float32)
            self.mean = float(sample_images.mean())
            self.std = float(sample_images.std())
            print(f"  Mean: {self.mean:.2f}, Std: {self.std:.2f}")
        elif train_stats is not None:
            self.mean, self.std = train_stats
        else:
            self.mean, self.std = 0, 1
        
        self.normalize = normalize
        
        print(f"Dataset initialized: {len(self.indices):,} samples")
        sys.stdout.flush()
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image_idx = self.image_indices[idx]  # Get image index from full dataset
        image = self.images_mmap[image_idx].astype(np.float32)
        if self.normalize:
            image = (image - self.mean) / self.std
        image = image[np.newaxis, :, :]  # 添加通道维度
        label = self.labels[idx]
        return torch.FloatTensor(image), torch.LongTensor([label])[0]
    
    def get_stats(self):
        """返回归一化统计量"""
        return (self.mean, self.std)

# ============================================================
# Data Split by Year
# ============================================================
def split_data_by_year(labels_df):
    """
    按年份分割数据
    训练+验证期: 1993-2000 (70/30随机分割)
    测试期: 2001-2019
    """
    labels_df['Date'] = pd.to_datetime(labels_df['Date'])
    labels_df['Year'] = labels_df['Date'].dt.year
    
    # 训练+验证期: 1993-2000
    train_val_mask = labels_df['Year'] <= 2000
    train_val_df = labels_df[train_val_mask].reset_index(drop=True)
    
    # 测试期: 2001-2019
    test_mask = labels_df['Year'] > 2000
    test_indices = labels_df[test_mask].index.values
    
    # 70/30随机分割训练/验证
    train_indices, val_indices = train_test_split(
        train_val_df.index.values,
        test_size=0.3,
        random_state=42,
        stratify=train_val_df['label_1m'].values
    )
    
    # 转换回原始索引
    train_indices = labels_df[train_val_mask].index[train_indices].values
    val_indices = labels_df[train_val_mask].index[val_indices].values
    
    return train_indices, val_indices, test_indices

# ============================================================
# Early Stopping
# ============================================================
class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_auc = 0
        self.should_stop = False
        
    def __call__(self, val_auc):
        if val_auc > self.best_auc + self.min_delta:
            self.best_auc = val_auc
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        return False

# ============================================================
# Checkpoint Functions
# ============================================================
def cleanup_old_checkpoints(models_dir, keep_last_n=3):
    """清理旧的checkpoint，只保留最近N个"""
    checkpoint_files = glob.glob(os.path.join(models_dir, 'I60_monthly_epoch_*.pt'))
    if len(checkpoint_files) > keep_last_n:
        # 按修改时间排序
        checkpoint_files.sort(key=os.path.getmtime)
        # 删除旧的
        for old_file in checkpoint_files[:-keep_last_n]:
            try:
                os.remove(old_file)
                print(f"  Cleaned up old checkpoint: {os.path.basename(old_file)}")
            except:
                pass

def save_checkpoint(epoch, model, optimizer, val_auc, train_stats, 
                   models_dir, is_best=False, keep_last_n=3):
    """保存checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_auc': val_auc,
        'train_stats': train_stats
    }
    
    # 定期checkpoint（每5个epoch）
    if epoch % 5 == 0:
        path = os.path.join(models_dir, f'I60_monthly_epoch_{epoch}.pt')
        torch.save(checkpoint, path)
        print(f"  Checkpoint saved: {path}")
        
        # 清理旧checkpoint
        cleanup_old_checkpoints(models_dir, keep_last_n)
    
    # 最佳模型
    if is_best:
        # 删除旧的最佳模型
        old_best = glob.glob(os.path.join(models_dir, 'I60_monthly_best_auc_*.pt'))
        for f in old_best:
            try:
                os.remove(f)
            except:
                pass
        
        path = os.path.join(models_dir, f'I60_monthly_best_auc_{val_auc:.4f}.pt')
        torch.save(checkpoint, path)
        print(f"  Best model saved: {path}")

def load_checkpoint(models_dir, model, optimizer):
    """加载最新的checkpoint"""
    checkpoint_files = glob.glob(os.path.join(models_dir, 'I60_monthly_epoch_*.pt'))
    if not checkpoint_files:
        return 1, 0.0, None  # start_epoch=1, best_val_auc=0.0, train_stats=None
    
    # 找到最新的checkpoint
    latest_checkpoint = max(checkpoint_files, key=os.path.getmtime)
    print(f"\nLoading checkpoint: {latest_checkpoint}")
    
    checkpoint = torch.load(latest_checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_auc = checkpoint['val_auc']
    train_stats = checkpoint.get('train_stats', None)
    
    print(f"  Resuming from epoch {checkpoint['epoch']}")
    print(f"  Best Val AUC so far: {best_val_auc:.4f}\n")
    
    return start_epoch, best_val_auc, train_stats

# ============================================================
# Training Function
# ============================================================
def train_epoch(model, train_loader, criterion, optimizer, epoch):
    model.train()
    running_loss = 0.0
    all_labels = []
    all_probs = []
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # 收集预测概率
        probs = torch.softmax(outputs, dim=1)[:, 1].detach().cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())
        
        if (batch_idx + 1) % 100 == 0:
            print(f"  Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.4f}")
            sys.stdout.flush()
    
    avg_loss = running_loss / len(train_loader)
    auc = roc_auc_score(all_labels, all_probs)
    
    return avg_loss, auc

# ============================================================
# Validation Function
# ============================================================
def validate(model, val_loader, criterion):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = running_loss / len(val_loader)
    auc = roc_auc_score(all_labels, all_probs)
    
    return avg_loss, auc

# ============================================================
# Main Training Loop
# ============================================================
def main():
    print("\n" + "="*70)
    print("Loading Data with Year-based Split")
    print("="*70 + "\n")
    
    # 数据文件路径
    labels_path = os.path.join(DATA_DIR, 'I60_1993_2019_R1M_labels.feather')
    
    # 检查文件是否存在
    if not os.path.exists(labels_path):
        print(f"❌ 错误: 标签文件不存在: {labels_path}")
        print("请先运行标签生成脚本: scripts/I60/create_monthly_labels.py")
        return
    
    if not os.path.exists(IMAGES_PATH):
        print(f"❌ 错误: 图像文件不存在: {IMAGES_PATH}")
        print("请先运行全量数据生成脚本: scripts/I60/generate_I60_full.py")
        return
    
    # 读取标签并按年份分割
    print("Loading labels and splitting by year...")
    labels_df = pd.read_feather(labels_path)
    n_samples = len(labels_df)
    print(f"Total samples: {n_samples:,}")
    
    train_indices, val_indices, test_indices = split_data_by_year(labels_df)
    
    print(f"\nData split:")
    print(f"  Train (1993-2000, 70%): {len(train_indices):,} samples")
    print(f"  Val (1993-2000, 30%): {len(val_indices):,} samples")
    print(f"  Test (2001-2019): {len(test_indices):,} samples")
    print()
    
    # 创建模型
    print("="*70)
    print("Creating I60 4-Layer CNN Model")
    print("="*70 + "\n")
    
    model = I60_CNN(num_classes=2).to(device)
    
    # 打印模型架构
    print(model)
    print()
    
    # 计算参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    # 尝试加载checkpoint
    start_epoch, best_val_auc, loaded_train_stats = load_checkpoint(MODELS_DIR, model, optimizer)
    
    # 创建数据集
    print("Creating training dataset...")
    train_dataset = I60Dataset(IMAGES_PATH, labels_df, indices=train_indices, 
                                normalize=True, train_stats=loaded_train_stats)
    train_stats = train_dataset.get_stats()
    
    print("\nCreating validation dataset...")
    val_dataset = I60Dataset(IMAGES_PATH, labels_df, indices=val_indices, 
                             normalize=True, train_stats=train_stats)
    
    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, 
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, 
                           num_workers=4, pin_memory=True)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # 训练配置
    num_epochs = 50
    patience = 10
    early_stopping = EarlyStopping(patience=patience, min_delta=0.001)
    early_stopping.best_auc = best_val_auc  # 恢复早停状态
    
    # 训练历史
    history = []
    
    print("\n" + "="*70)
    print("Starting Training")
    print("="*70 + "\n")
    print(f"Configuration:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch Size: 256")
    print(f"  Learning Rate: 0.001")
    print(f"  Early Stopping Patience: {patience}")
    print(f"  Starting from epoch: {start_epoch}")
    print(f"  Best Val AUC so far: {best_val_auc:.4f}")
    print()
    
    epoch_times = []
    
    for epoch in range(start_epoch, num_epochs + 1):
        epoch_start = time.time()
        
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 70)
        
        # 训练
        train_loss, train_auc = train_epoch(model, train_loader, criterion, optimizer, epoch)
        
        # 验证
        val_loss, val_auc = validate(model, val_loader, criterion)
        
        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        
        # 估算剩余时间
        avg_epoch_time = np.mean(epoch_times)
        remaining_epochs = num_epochs - epoch
        estimated_time = remaining_epochs * avg_epoch_time
        
        # 打印结果
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_loss:.4f}, Train AUC: {train_auc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
        print(f"  Time: {epoch_time/3600:.2f}h")
        print(f"  Estimated remaining: {estimated_time/3600:.1f}h ({estimated_time/3600/24:.1f} days)")
        sys.stdout.flush()
        
        # 保存历史
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_auc': train_auc,
            'val_loss': val_loss,
            'val_auc': val_auc,
            'time': epoch_time
        })
        
        # 保存checkpoint和最佳模型
        is_best = val_auc > best_val_auc
        if is_best:
            best_val_auc = val_auc
            print(f"  ✓ New best Val AUC: {best_val_auc:.4f}")
        
        save_checkpoint(epoch, model, optimizer, val_auc, train_stats, 
                       MODELS_DIR, is_best=is_best, keep_last_n=3)
        
        # 早停检查
        if early_stopping(val_auc):
            print(f"\n⚠️ Early stopping triggered at epoch {epoch}")
            print(f"   No improvement for {patience} epochs")
            break
        elif early_stopping.counter > 0:
            print(f"  Early stopping counter: {early_stopping.counter}/{patience}")
    
    # 保存训练历史
    history_df = pd.DataFrame(history)
    history_path = os.path.join(MODELS_DIR, 'I60_monthly_training_history.csv')
    history_df.to_csv(history_path, index=False)
    print(f"\n✓ Training history saved: {history_path}")
    
    print("\n" + "="*70)
    print("Training Complete!")
    print(f"Best Val AUC: {best_val_auc:.4f}")
    print("="*70)

if __name__ == '__main__':
    main()





