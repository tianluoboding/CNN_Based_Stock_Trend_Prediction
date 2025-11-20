#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
I60 Mini模型训练脚本
关键改进：4层CNN架构 + 随机分割验证集

作者: yt35
日期: 2025-11-10
用途: 快速验证First-Close归一化效果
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

# ============================================================
# Configuration
# ============================================================
DATA_DIR = '/u/erdos/csga/yt35/project/img_data/I60_mini'
MODELS_DIR = '/u/erdos/csga/yt35/project/models/I60'
LOGS_DIR = '/u/erdos/csga/yt35/project/logs'

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"{'='*70}")
print(f"I60 Mini CNN Training")
print(f"{'='*70}")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
print(f"PyTorch: {torch.__version__}")
print(f"Data: {DATA_DIR}")
print(f"{'='*70}\n")
sys.stdout.flush()

# ============================================================
# Model Architecture - I60 4-Layer CNN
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
        
        # Layer 4: 256 → 512 (新增)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=(5, 3), padding=0)
        self.bn4 = nn.BatchNorm2d(512)
        self.lrelu4 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.pool4 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        # 计算FC层输入维度
        # 输入: 96×180
        # Conv1: (96-4)×(180-2) = 92×178 → Pool: 46×178
        # Conv2: (46-4)×(178-2) = 42×176 → Pool: 21×176
        # Conv3: (21-4)×(176-2) = 17×174 → Pool: 8×174
        # Conv4: (8-4)×(174-2) = 4×172 → Pool: 2×172
        # FC输入: 512 × 2 × 172 = 176,128
        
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
        x = self.pool4(self.lrelu4(self.bn4(self.conv4(x))))  # 新增第4层
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

# ============================================================
# Dataset with Random Split Support
# ============================================================
class I60Dataset(Dataset):
    """
    I60数据集，支持随机分割
    """
    def __init__(self, images_path, labels_path, indices=None, normalize=True, train_stats=None):
        """
        Args:
            images_path: .dat文件路径
            labels_path: .feather文件路径
            indices: 要使用的样本索引（用于随机分割）
            normalize: 是否归一化
            train_stats: (mean, std) 元组，用于验证集
        """
        # 加载标签
        labels_df = pd.read_feather(labels_path)
        n_samples = len(labels_df)
        
        # 加载图像（memmap）
        self.images_mmap = np.memmap(images_path, dtype='uint8', mode='r', 
                                      shape=(n_samples, 96, 180))
        
        # 如果指定了indices，只使用这些样本
        if indices is not None:
            self.indices = indices
            self.labels = labels_df.iloc[indices]['Label'].values
        else:
            self.indices = np.arange(n_samples)
            self.labels = labels_df['Label'].values
        
        # 计算归一化统计量
        if train_stats is None and normalize:
            print("Computing normalization stats from training data...")
            sample_size = min(10000, len(self.indices))
            sample_indices = np.random.choice(self.indices, sample_size, replace=False)
            sample_images = np.array([self.images_mmap[i] for i in sample_indices]).astype(np.float32)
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
        image = self.images_mmap[real_idx].astype(np.float32)
        if self.normalize:
            image = (image - self.mean) / self.std
        image = image[np.newaxis, :, :]  # 添加通道维度
        label = self.labels[idx]
        return torch.FloatTensor(image), torch.LongTensor([label])[0]
    
    def get_stats(self):
        """返回归一化统计量"""
        return (self.mean, self.std)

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
        
        if (batch_idx + 1) % 10 == 0:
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
    print("Loading Data with Random Split (70/30)")
    print("="*70 + "\n")
    
    # 数据文件路径
    images_path = os.path.join(DATA_DIR, 'I60_2018_2019_images.dat')
    labels_path = os.path.join(DATA_DIR, 'I60_2018_2019_R20_labels.feather')
    
    # 检查文件是否存在
    if not os.path.exists(images_path):
        print(f"❌ 错误: 图像文件不存在: {images_path}")
        print("请先运行数据生成脚本: scripts/I60/generate_I60_mini.py")
        return
    
    # 读取标签获取总样本数
    labels_df = pd.read_feather(labels_path)
    n_samples = len(labels_df)
    print(f"Total samples: {n_samples:,}")
    
    # 随机分割：70% 训练，30% 验证
    all_indices = np.arange(n_samples)
    train_indices, val_indices = train_test_split(
        all_indices, test_size=0.3, random_state=42, 
        stratify=labels_df['Label'].values
    )
    
    print(f"Train samples: {len(train_indices):,} ({len(train_indices)/n_samples*100:.1f}%)")
    print(f"Val samples: {len(val_indices):,} ({len(val_indices)/n_samples*100:.1f}%)")
    print()
    
    # 创建数据集
    print("Creating training dataset...")
    train_dataset = I60Dataset(images_path, labels_path, indices=train_indices, 
                                normalize=True, train_stats=None)
    train_stats = train_dataset.get_stats()
    
    print("\nCreating validation dataset...")
    val_dataset = I60Dataset(images_path, labels_path, indices=val_indices, 
                             normalize=True, train_stats=train_stats)
    
    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, 
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, 
                           num_workers=4, pin_memory=True)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # 创建模型
    print("\n" + "="*70)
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
    optimizer = optim.Adam(model.parameters(), lr=2e-5, weight_decay=1e-4)
    
    # 训练配置
    num_epochs = 20
    best_val_auc = 0.0
    patience = 5
    patience_counter = 0
    
    # 训练历史
    history = []
    
    print("="*70)
    print("Starting Training")
    print("="*70 + "\n")
    
    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 70)
        
        # 训练
        train_loss, train_auc = train_epoch(model, train_loader, criterion, optimizer, epoch)
        
        # 验证
        val_loss, val_auc = validate(model, val_loader, criterion)
        
        epoch_time = time.time() - epoch_start
        
        # 打印结果
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_loss:.4f}, Train AUC: {train_auc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
        print(f"  Time: {epoch_time:.1f}s")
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
        
        # 保存最佳模型
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            
            model_path = os.path.join(MODELS_DIR, f'I60_mini_auc_{val_auc:.4f}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
                'train_stats': train_stats,
            }, model_path)
            print(f"  ✓ Saved best model: {model_path}")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{patience})")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\n⚠️ Early stopping triggered at epoch {epoch}")
            break
    
    # 保存训练历史
    history_df = pd.DataFrame(history)
    history_path = os.path.join(MODELS_DIR, 'I60_mini_training_history.csv')
    history_df.to_csv(history_path, index=False)
    print(f"\n✓ Training history saved: {history_path}")
    
    print("\n" + "="*70)
    print("Training Complete!")
    print(f"Best Val AUC: {best_val_auc:.4f}")
    print("="*70)

if __name__ == '__main__':
    main()



