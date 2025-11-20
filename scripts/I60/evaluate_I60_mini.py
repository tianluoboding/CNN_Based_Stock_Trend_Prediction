#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
I60 Mini模型评估脚本
对比I20和I60的性能，验证First-Close归一化效果

作者: yt35
日期: 2025-11-10
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
import os
import sys

# ============================================================
# Configuration
# ============================================================
DATA_DIR = '/u/erdos/csga/yt35/project/img_data/I60_mini'
MODELS_DIR = '/u/erdos/csga/yt35/project/models/I60'
RESULTS_DIR = '/u/erdos/csga/yt35/project/results/I60'

os.makedirs(RESULTS_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"{'='*70}")
print(f"I60 Mini Model Evaluation")
print(f"{'='*70}")
print(f"Device: {device}")
print(f"{'='*70}\n")
sys.stdout.flush()

# ============================================================
# Model Architecture (same as training)
# ============================================================
class I60_CNN(nn.Module):
    def __init__(self, num_classes=2):
        super(I60_CNN, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 64, kernel_size=(5, 3), padding=0)
        self.bn1 = nn.BatchNorm2d(64)
        self.lrelu1 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=(5, 3), padding=0)
        self.bn2 = nn.BatchNorm2d(128)
        self.lrelu2 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=(5, 3), padding=0)
        self.bn3 = nn.BatchNorm2d(256)
        self.lrelu3 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.pool3 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        self.conv4 = nn.Conv2d(256, 512, kernel_size=(5, 3), padding=0)
        self.bn4 = nn.BatchNorm2d(512)
        self.lrelu4 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.pool4 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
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
# Dataset
# ============================================================
class I60Dataset(Dataset):
    def __init__(self, images_path, labels_path, normalize=True, train_stats=None):
        labels_df = pd.read_feather(labels_path)
        n_samples = len(labels_df)
        
        self.images_mmap = np.memmap(images_path, dtype='uint8', mode='r', 
                                      shape=(n_samples, 96, 180))
        self.labels = labels_df['Label'].values
        self.returns = labels_df['Return'].values
        self.dates = labels_df['Date'].values
        self.stock_ids = labels_df['StockID'].values
        
        if train_stats is not None:
            self.mean, self.std = train_stats
        else:
            self.mean, self.std = 0, 1
        
        self.normalize = normalize
        
        print(f"Dataset loaded: {n_samples:,} samples")
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        image = self.images_mmap[idx].astype(np.float32)
        if self.normalize:
            image = (image - self.mean) / self.std
        image = image[np.newaxis, :, :]
        label = self.labels[idx]
        ret = self.returns[idx]
        return torch.FloatTensor(image), torch.LongTensor([label])[0], float(ret)

# ============================================================
# Evaluation Function
# ============================================================
def evaluate_model(model, data_loader):
    model.eval()
    all_labels = []
    all_probs = []
    all_preds = []
    all_returns = []
    
    print("Evaluating...")
    with torch.no_grad():
        for batch_idx, (images, labels, returns) in enumerate(data_loader):
            images = images.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = (probs > 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_returns.extend(returns.numpy())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx+1}/{len(data_loader)} batches")
                sys.stdout.flush()
    
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_returns = np.array(all_returns)
    
    # 计算指标
    auc = roc_auc_score(all_labels, all_probs)
    acc = accuracy_score(all_labels, all_preds)
    
    # 计算Sharpe Ratio（原始预测）
    pred_returns = all_returns[all_preds == 1]
    if len(pred_returns) > 0:
        sharpe_original = pred_returns.mean() / pred_returns.std() * np.sqrt(252)
    else:
        sharpe_original = 0.0
    
    # 计算Sharpe Ratio（反向预测）
    pred_returns_reverse = all_returns[all_preds == 0]
    if len(pred_returns_reverse) > 0:
        sharpe_reverse = pred_returns_reverse.mean() / pred_returns_reverse.std() * np.sqrt(252)
    else:
        sharpe_reverse = 0.0
    
    return {
        'auc': auc,
        'accuracy': acc,
        'sharpe_original': sharpe_original,
        'sharpe_reverse': sharpe_reverse,
        'n_pred_up': (all_preds == 1).sum(),
        'n_pred_down': (all_preds == 0).sum(),
        'avg_return_pred_up': pred_returns.mean() if len(pred_returns) > 0 else 0,
        'avg_return_pred_down': pred_returns_reverse.mean() if len(pred_returns_reverse) > 0 else 0,
    }

# ============================================================
# Main
# ============================================================
def main():
    # 找到最佳模型
    model_files = [f for f in os.listdir(MODELS_DIR) if f.startswith('I60_mini_auc_') and f.endswith('.pt')]
    if not model_files:
        print("❌ 错误: 未找到训练好的模型")
        print("请先运行训练脚本: scripts/I60/train_I60_mini.py")
        return
    
    # 选择AUC最高的模型
    model_files.sort(reverse=True)
    model_path = os.path.join(MODELS_DIR, model_files[0])
    
    print(f"Loading model: {model_path}\n")
    
    # 加载模型
    checkpoint = torch.load(model_path, map_location=device)
    train_stats = checkpoint['train_stats']
    
    model = I60_CNN(num_classes=2).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"✓ Model loaded")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Val AUC: {checkpoint['val_auc']:.4f}")
    print(f"  Train stats: mean={train_stats[0]:.2f}, std={train_stats[1]:.2f}\n")
    
    # 加载数据
    images_path = os.path.join(DATA_DIR, 'I60_2018_2019_images.dat')
    labels_path = os.path.join(DATA_DIR, 'I60_2018_2019_R20_labels.feather')
    
    dataset = I60Dataset(images_path, labels_path, normalize=True, train_stats=train_stats)
    data_loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)
    
    # 评估
    print("\n" + "="*70)
    print("Evaluation Results")
    print("="*70 + "\n")
    
    results = evaluate_model(model, data_loader)
    
    print("\n分类指标:")
    print(f"  AUC: {results['auc']:.4f}")
    print(f"  Accuracy: {results['accuracy']:.4f}")
    
    print("\n预测分布:")
    print(f"  预测上涨: {results['n_pred_up']:,} ({results['n_pred_up']/len(dataset)*100:.1f}%)")
    print(f"  预测下跌: {results['n_pred_down']:,} ({results['n_pred_down']/len(dataset)*100:.1f}%)")
    
    print("\n收益分析:")
    print(f"  预测上涨的平均收益: {results['avg_return_pred_up']*100:.4f}%")
    print(f"  预测下跌的平均收益: {results['avg_return_pred_down']*100:.4f}%")
    
    print("\nSharpe Ratio:")
    print(f"  原始预测: {results['sharpe_original']:.4f}")
    print(f"  反向预测: {results['sharpe_reverse']:.4f}")
    
    # 判断是否成功
    print("\n" + "="*70)
    print("验证结果判断")
    print("="*70 + "\n")
    
    success = True
    
    if results['auc'] >= 0.55:
        print("✓ AUC ≥ 0.55: 通过")
    else:
        print(f"✗ AUC < 0.55: 失败 (当前: {results['auc']:.4f})")
        success = False
    
    if results['sharpe_original'] > 0:
        print("✓ Sharpe Ratio > 0: 通过")
    else:
        print(f"✗ Sharpe Ratio ≤ 0: 失败 (当前: {results['sharpe_original']:.4f})")
        success = False
    
    if results['avg_return_pred_up'] > results['avg_return_pred_down']:
        print("✓ 预测方向正确: 通过")
    else:
        print("✗ 预测方向错误: 失败")
        success = False
    
    print("\n" + "="*70)
    if success:
        print("🎉 Mini验证成功！First-Close归一化有效！")
        print("建议: 继续进行全量I60数据生成和训练")
    else:
        print("⚠️ Mini验证未达到预期")
        print("建议: 重新分析问题原因，避免浪费资源进行全量训练")
    print("="*70)
    
    # 保存结果
    results_df = pd.DataFrame([results])
    results_path = os.path.join(RESULTS_DIR, 'I60_mini_evaluation.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\n✓ 结果已保存: {results_path}")
    
    # 与I20对比
    print("\n" + "="*70)
    print("I20 vs I60 对比")
    print("="*70 + "\n")
    
    print("| 指标 | I20 Model 1 | I60 Mini | 改进 |")
    print("|------|-------------|----------|------|")
    print(f"| Test AUC | 0.5263 | {results['auc']:.4f} | {(results['auc']-0.5263)*100:+.2f}% |")
    print(f"| Sharpe (原始) | -0.632 | {results['sharpe_original']:.4f} | {results['sharpe_original']-(-0.632):+.3f} |")
    print(f"| Sharpe (反向) | +14.41 | {results['sharpe_reverse']:.4f} | {results['sharpe_reverse']-14.41:+.2f} |")

if __name__ == '__main__':
    main()



