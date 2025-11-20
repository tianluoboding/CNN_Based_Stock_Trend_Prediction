#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full Market CNN Training - Cluster Version (V100 Optimized)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import os
from datetime import datetime
import time
import sys

# ============================================================
# Configuration
# ============================================================
DATA_DIR = '/u/erdos/csga/yt35/project/img_data/monthly_20d'
MODELS_DIR = '/u/erdos/csga/yt35/project/models'
LOGS_DIR = '/u/erdos/csga/yt35/project/logs'


os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"{'='*70}")
print(f"Full Market CNN Training - V100 Cluster")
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
# Model Architecture
# ============================================================
class PaperCNN_Exact(nn.Module):
    def __init__(self, num_classes=2):
        super(PaperCNN_Exact, self).__init__()
        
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
        
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(256 * 4 * 54, num_classes)
        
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
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

# ============================================================
# MemMap Dataset
# ============================================================
class MemMapImageDataset(Dataset):
    def __init__(self, dat_files, label_files, data_dir, normalize=True, train_stats=None):
        self.images = []
        self.labels = []
        self.file_ranges = []
        cumulative_size = 0
        
        print(f"Loading {len(dat_files)} data files...")
        sys.stdout.flush()
        
        for i, (dat_file, label_file) in enumerate(zip(dat_files, label_files)):
            label_path = os.path.join(data_dir, label_file)
            labels_df = pd.read_feather(label_path)
            n_samples = len(labels_df)
            
            dat_path = os.path.join(data_dir, dat_file)
            images_mmap = np.memmap(dat_path, dtype='uint8', mode='r', shape=(n_samples, 64, 60))
            
            self.images.append(images_mmap)
            self.labels.append(labels_df['Label'].values)
            self.file_ranges.append((cumulative_size, cumulative_size + n_samples))
            cumulative_size += n_samples
            
            print(f"  File {i+1}/{len(dat_files)}: {n_samples:,} samples")
            sys.stdout.flush()
        
        self.total_size = cumulative_size
        print(f"Total: {self.total_size:,} samples\n")
        sys.stdout.flush()
        
        if train_stats is None and normalize:
            print("Computing normalization stats...")
            sys.stdout.flush()
            sample_size = min(10000, len(self.images[0]))
            sample_images = self.images[0][:sample_size].astype(np.float32)
            self.mean = float(sample_images.mean())
            self.std = float(sample_images.std())
            print(f"  Mean: {self.mean:.2f}, Std: {self.std:.2f}\n")
            sys.stdout.flush()
        elif train_stats is not None:
            self.mean, self.std = train_stats
        else:
            self.mean, self.std = 0, 1
        
        self.normalize = normalize
    
    def _find_file_and_local_idx(self, global_idx):
        for file_idx, (start, end) in enumerate(self.file_ranges):
            if start <= global_idx < end:
                return file_idx, global_idx - start
        raise IndexError(f"Index {global_idx} out of range")
    
    def __len__(self):
        return self.total_size
    
    def __getitem__(self, idx):
        file_idx, local_idx = self._find_file_and_local_idx(idx)
        image = self.images[file_idx][local_idx].astype(np.float32)
        if self.normalize:
            image = (image - self.mean) / self.std
        image = image[np.newaxis, :, :]
        label = self.labels[file_idx][local_idx]
        return torch.FloatTensor(image), torch.LongTensor([label])[0]
    
    def get_stats(self):
        return (self.mean, self.std)

# ============================================================
# Training Functions
# ============================================================
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if (batch_idx + 1) % 5000 == 0:
            print(f"    Batch {batch_idx+1}/{len(train_loader)}: Loss={total_loss/(batch_idx+1):.4f}, Acc={100.*correct/total:.2f}%")
            sys.stdout.flush()
    
    return total_loss / len(train_loader), 100. * correct / total

def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return total_loss / len(data_loader), 100. * correct / total, roc_auc_score(all_labels, all_probs)

def train_single_model(model_id, train_loader, val_loader, device, log_file):
    print(f"\n{'='*70}")
    print(f"Training Model {model_id}/5")
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")
    sys.stdout.flush()
    
    model = PaperCNN_Exact(num_classes=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    criterion = nn.CrossEntropyLoss()
    
    best_val_auc = 0
    best_epoch = 0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(1, 101):
        epoch_start = time.time()
        
        print(f"Epoch {epoch}/100 - Training...")
        sys.stdout.flush()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        
        print(f"Epoch {epoch}/100 - Validating...")
        sys.stdout.flush()
        val_loss, val_acc, val_auc = evaluate(model, val_loader, criterion, device)
        
        epoch_time = time.time() - epoch_start
        
        improved = ""
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            improved = "🎯 NEW BEST"
        else:
            patience_counter += 1
        
        log_msg = (f"Epoch {epoch:3d} | {epoch_time:5.1f}s | "
                   f"Train: Loss {train_loss:.4f} Acc {train_acc:5.2f}% | "
                   f"Val: Loss {val_loss:.4f} Acc {val_acc:5.2f}% AUC {val_auc:.4f} | "
                   f"Patience {patience_counter}/5 {improved}")
        
        print(log_msg)
        sys.stdout.flush()
        
        with open(log_file, 'a') as f:
            f.write(log_msg + '\n')
        
        if patience_counter >= 5:
            print(f"Early stopping at epoch {epoch}\n")
            sys.stdout.flush()
            break
    
    model.load_state_dict(best_model_state)
    print(f"Model {model_id} complete: Best AUC {best_val_auc:.4f} at epoch {best_epoch}\n")
    sys.stdout.flush()
    
    return model, best_val_auc

# ============================================================
# Main
# ============================================================
def main():
    TRAIN_DAT = ['I20_1993_1996_images.dat', 'I20_1997_2000_images.dat']
    TRAIN_LABEL = ['I20_1993_1996_R5_labels.feather', 'I20_1997_2000_R5_labels.feather']
    
    print("Loading training dataset...")
    train_dataset = MemMapImageDataset(TRAIN_DAT, TRAIN_LABEL, DATA_DIR, normalize=True)
    train_stats = train_dataset.get_stats()
    
    print("Creating train/val split...")
    train_size = len(train_dataset)
    val_size = int(train_size * 0.3)
    np.random.seed(42)
    val_indices = np.random.choice(train_size, size=val_size, replace=False).tolist()
    train_indices = np.setdiff1d(np.arange(train_size), val_indices).tolist()
    
    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    val_subset = torch.utils.data.Subset(train_dataset, val_indices)
    
    print(f"Train: {len(train_subset):,}, Val: {len(val_subset):,}\n")
    sys.stdout.flush()
    
    # OPTIMIZED: 6 workers for 24-core system
    print("Creating DataLoaders (num_workers=2)...")
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True, 
                             num_workers=2, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_subset, batch_size=128, shuffle=False,
                           num_workers=2, pin_memory=True, persistent_workers=True)
    
    print(f"Batches: Train {len(train_loader)}, Val {len(val_loader)}\n")
    sys.stdout.flush()
    
    log_file = os.path.join(LOGS_DIR, f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    print(f"Log: {log_file}\n")
    sys.stdout.flush()
    
    start_time = time.time()
    all_aucs = []
    
    for model_id in range(1, 6):
        model, auc = train_single_model(model_id, train_loader, val_loader, device, log_file)
        
        model_path = os.path.join(MODELS_DIR, f'model_{model_id}_auc_{auc:.4f}.pt')
        torch.save({'model_state_dict': model.state_dict(), 'best_val_auc': auc, 'train_stats': train_stats}, model_path)
        
        all_aucs.append(auc)
        print(f"Saved: {model_path}")
        print(f"Progress: {model_id}/5 complete\n")
        sys.stdout.flush()
    
    total_time = (time.time() - start_time) / 3600
    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"Time: {total_time:.2f} hours")
    print(f"AUCs: {[f'{a:.4f}' for a in all_aucs]}")
    print(f"Avg: {np.mean(all_aucs):.4f} ± {np.std(all_aucs):.4f}")
    print(f"{'='*70}\n")
    sys.stdout.flush()

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

