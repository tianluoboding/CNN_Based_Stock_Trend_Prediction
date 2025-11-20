#!/usr/bin/env python3
"""
Evaluate Model 1 on Test Set (2001-2019)
使用正确的模型架构和数据文件
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, confusion_matrix, 
    classification_report
)
import sys
import os

# ==================== Configuration ====================
DATA_DIR = '/u/erdos/csga/yt35/project/img_data/monthly_20d'
MODEL_PATH = '/u/erdos/csga/yt35/project/models/model_1_auc_0.6128.pt'
OUTPUT_DIR = '/u/erdos/csga/yt35/project/results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Test set: 2001-2019 (使用实际的文件名)
TEST_FILES = [
    ('I20_2001_2004_images.dat', 'I20_2001_2004_R5_labels.feather'),
    ('I20_2005_2008_images.dat', 'I20_2005_2008_R5_labels.feather'),
    ('I20_2009_2012_images.dat', 'I20_2009_2012_R5_labels.feather'),
    ('I20_2013_2016_images.dat', 'I20_2013_2016_R5_labels.feather'),
    ('I20_2017_2019_images.dat', 'I20_2017_2019_R5_labels.feather'),
]

# ==================== Model Architecture (正确版本) ====================
class PaperCNN_Exact(nn.Module):
    """正确的模型架构 - 从训练脚本复制"""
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

# ==================== Dataset ====================
class MemMapImageDataset(torch.utils.data.Dataset):
    """与训练脚本相同的Dataset类"""
    def __init__(self, dat_files, label_files, data_dir, mean, std):
        self.data_dir = data_dir
        self.mean = mean
        self.std = std
        
        print(f"Loading {len(dat_files)} test data files...")
        sys.stdout.flush()
        
        self.images = []
        self.labels = []
        self.file_ranges = []
        cumulative_size = 0
        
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
        print(f"Total test samples: {self.total_size:,}\n")
        sys.stdout.flush()
    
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
        image = (image - self.mean) / self.std
        image = image[np.newaxis, :, :]
        label = self.labels[file_idx][local_idx]
        return torch.FloatTensor(image), torch.LongTensor([label])[0]

# ==================== Main Evaluation ====================
def evaluate_model():
    print("=" * 70)
    print("Model 1 Evaluation on Test Set (2001-2019)")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    print(f"\nLoading model from: {MODEL_PATH}")
    model = PaperCNN_Exact(num_classes=2).to(device)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    
    train_mean, train_std = checkpoint['train_stats']
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("✓ Model loaded successfully")
    print(f"  Training AUC: {checkpoint['best_val_auc']:.4f}")
    print(f"  Normalization: Mean={train_mean:.2f}, Std={train_std:.2f}")
    
    print("\nLoading test dataset...")
    img_files = [f[0] for f in TEST_FILES]
    label_files = [f[1] for f in TEST_FILES]
    
    test_dataset = MemMapImageDataset(
        img_files, label_files, DATA_DIR, train_mean, train_std
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print("\nRunning inference on test set...")
    sys.stdout.flush()
    
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            
            if (batch_idx + 1) % 100 == 0:
                progress = (batch_idx + 1) / len(test_loader) * 100
                print(f"  Progress: {progress:.1f}% ({batch_idx + 1}/{len(test_loader)} batches)")
                sys.stdout.flush()
    
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    print("✓ Inference complete\n")
    sys.stdout.flush()
    
    print("=" * 70)
    print("CLASSIFICATION METRICS")
    print("=" * 70)
    
    accuracy = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    print(f"\n{'Metric':<20} {'Value':<15}")
    print("-" * 35)
    print(f"{'Accuracy':<20} {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"{'AUC':<20} {auc:.4f}")
    print(f"{'Precision':<20} {precision:.4f}")
    print(f"{'Recall':<20} {recall:.4f}")
    print(f"{'F1 Score':<20} {f1:.4f}")
    
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n{'Confusion Matrix:'}")
    print(f"{'':>12} {'Pred 0':>12} {'Pred 1':>12}")
    print(f"{'Actual 0':<12} {tn:>12,} {fp:>12,}")
    print(f"{'Actual 1':<12} {fn:>12,} {tp:>12,}")
    
    print(f"\n{'Detailed:'}")
    print(f"  True Negatives:  {tn:>10,}")
    print(f"  False Positives: {fp:>10,}")
    print(f"  False Negatives: {fn:>10,}")
    print(f"  True Positives:  {tp:>10,}")
    
    print(f"\n{'Class Distribution:'}")
    n_class0 = np.sum(all_labels == 0)
    n_class1 = np.sum(all_labels == 1)
    print(f"  Class 0: {n_class0:>10,} ({n_class0/len(all_labels)*100:.2f}%)")
    print(f"  Class 1: {n_class1:>10,} ({n_class1/len(all_labels)*100:.2f}%)")
    
    results_df = pd.DataFrame({
        'Metric': ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 
                   'True_Negatives', 'False_Positives', 'False_Negatives', 'True_Positives',
                   'Total_Samples', 'Class_0_Count', 'Class_1_Count'],
        'Value': [accuracy, auc, precision, recall, f1, tn, fp, fn, tp,
                  len(all_labels), n_class0, n_class1]
    })
    results_path = os.path.join(OUTPUT_DIR, 'model1_classification_metrics.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\n✓ Saved metrics to: {results_path}")
    
    predictions_df = pd.DataFrame({
        'true_label': all_labels,
        'predicted_label': all_preds,
        'prob_class1': all_probs
    })
    predictions_path = os.path.join(OUTPUT_DIR, 'model1_predictions.csv')
    predictions_df.to_csv(predictions_path, index=False)
    print(f"✓ Saved predictions to: {predictions_path}")
    
    report = classification_report(all_labels, all_preds, 
                                   target_names=['Class 0 (Down)', 'Class 1 (Up)'])
    report_path = os.path.join(OUTPUT_DIR, 'model1_classification_report.txt')
    with open(report_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("Model 1 Classification Report (Test Set 2001-2019)\n")
        f.write("=" * 70 + "\n\n")
        f.write(report)
        f.write("\n\n" + "=" * 70 + "\n")
        f.write("Confusion Matrix:\n")
        f.write("=" * 70 + "\n")
        f.write(f"{'':>15} {'Predicted 0':>15} {'Predicted 1':>15}\n")
        f.write(f"{'Actual 0':<15} {tn:>15,} {fp:>15,}\n")
        f.write(f"{'Actual 1':<15} {fn:>15,} {tp:>15,}\n")
    print(f"✓ Saved report to: {report_path}")
    
    print("\n" + "=" * 70)
    print("✓ Evaluation complete!")
    print("=" * 70)
    
    return predictions_df

if __name__ == '__main__':
    try:
        predictions_df = evaluate_model()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
