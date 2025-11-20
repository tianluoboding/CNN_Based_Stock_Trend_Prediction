#!/usr/bin/env python3
"""
Evaluate Model 1 on Test Set (2001-2019)
Calculate: Accuracy, AUC, Precision, Recall, F1, Confusion Matrix
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, confusion_matrix, 
    classification_report, roc_curve
)
import sys
import os

# ==================== Configuration ====================
DATA_DIR = '/u/erdos/csga/yt35/project/img_data/monthly_20d'
MODEL_PATH = '/u/erdos/csga/yt35/project/models/model_1_auc_0.6128.pt'
OUTPUT_DIR = '/u/erdos/csga/yt35/project/results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Test set: 2001-2019
TEST_FILES = [
    ('20d_month_has_vb_[20]_ma_2001_images.dat', '20d_month_has_vb_[20]_ma_2001_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2002_images.dat', '20d_month_has_vb_[20]_ma_2002_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2003_images.dat', '20d_month_has_vb_[20]_ma_2003_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2004_images.dat', '20d_month_has_vb_[20]_ma_2004_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2005_images.dat', '20d_month_has_vb_[20]_ma_2005_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2006_images.dat', '20d_month_has_vb_[20]_ma_2006_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2007_images.dat', '20d_month_has_vb_[20]_ma_2007_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2008_images.dat', '20d_month_has_vb_[20]_ma_2008_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2009_images.dat', '20d_month_has_vb_[20]_ma_2009_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2010_images.dat', '20d_month_has_vb_[20]_ma_2010_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2011_images.dat', '20d_month_has_vb_[20]_ma_2011_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2012_images.dat', '20d_month_has_vb_[20]_ma_2012_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2013_images.dat', '20d_month_has_vb_[20]_ma_2013_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2014_images.dat', '20d_month_has_vb_[20]_ma_2014_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2015_images.dat', '20d_month_has_vb_[20]_ma_2015_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2016_images.dat', '20d_month_has_vb_[20]_ma_2016_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2017_images.dat', '20d_month_has_vb_[20]_ma_2017_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2018_images.dat', '20d_month_has_vb_[20]_ma_2018_labels_w_delay.feather'),
    ('20d_month_has_vb_[20]_ma_2019_images.dat', '20d_month_has_vb_[20]_ma_2019_labels_w_delay.feather'),
]

# Normalization stats from training (you should use the same stats from training)
# These should match what was used during training
TRAIN_MEAN = 32.93
TRAIN_STD = 85.52

# ==================== Model Architecture ====================
class PaperCNN_Exact(nn.Module):
    """Exact CNN architecture from the paper"""
    def __init__(self):
        super(PaperCNN_Exact, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.fc1 = nn.Linear(128 * 8 * 7, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 2)
        
        self.leaky_relu = nn.LeakyReLU(0.01)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.leaky_relu(self.bn1(self.conv1(x)))
        x = self.leaky_relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        
        x = self.leaky_relu(self.bn3(self.conv3(x)))
        x = self.leaky_relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        
        x = self.leaky_relu(self.bn5(self.conv5(x)))
        x = self.leaky_relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        
        x = x.view(x.size(0), -1)
        x = self.leaky_relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

# ==================== Dataset ====================
class MemMapImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_files, label_files, data_dir, mean, std):
        self.data_dir = data_dir
        self.mean = mean
        self.std = std
        
        print(f"Loading {len(image_files)} test data files...")
        
        self.all_labels = []
        self.all_indices = []
        self.memmaps = []
        
        cumulative_idx = 0
        for img_file, label_file in zip(image_files, label_files):
            img_path = os.path.join(data_dir, img_file)
            label_path = os.path.join(data_dir, label_file)
            
            labels_df = pd.read_feather(label_path)
            labels = labels_df['Label'].values
            n_samples = len(labels)
            
            memmap = np.memmap(img_path, dtype='uint8', mode='r', 
                              shape=(n_samples, 64, 60))
            
            self.memmaps.append(memmap)
            self.all_labels.append(labels)
            self.all_indices.append((cumulative_idx, cumulative_idx + n_samples, len(self.memmaps) - 1))
            
            cumulative_idx += n_samples
            print(f"  Loaded {img_file}: {n_samples:,} samples")
        
        self.all_labels = np.concatenate(self.all_labels)
        self.total_samples = len(self.all_labels)
        print(f"Total test samples: {self.total_samples:,}")
    
    def __len__(self):
        return self.total_samples
    
    def __getitem__(self, idx):
        for start_idx, end_idx, memmap_idx in self.all_indices:
            if start_idx <= idx < end_idx:
                local_idx = idx - start_idx
                image = self.memmaps[memmap_idx][local_idx].astype('float32')
                break
        
        image = (image - self.mean) / (self.std + 1e-8)
        image = torch.from_numpy(image).unsqueeze(0)
        label = torch.tensor(self.all_labels[idx], dtype=torch.long)
        
        return image, label

# ==================== Main Evaluation ====================
def evaluate_model():
    print("=" * 70)
    print("Model 1 Evaluation on Test Set (2001-2019)")
    print("=" * 70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load model
    print(f"\nLoading model from: {MODEL_PATH}")
    model = PaperCNN_Exact().to(device)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✓ Model loaded successfully")
    
    # Load test dataset
    print("\nLoading test dataset...")
    img_files = [f[0] for f in TEST_FILES]
    label_files = [f[1] for f in TEST_FILES]
    
    test_dataset = MemMapImageDataset(
        img_files, label_files, DATA_DIR, TRAIN_MEAN, TRAIN_STD
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Run inference
    print("\nRunning inference on test set...")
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
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of class 1
            
            if (batch_idx + 1) % 100 == 0:
                progress = (batch_idx + 1) / len(test_loader) * 100
                print(f"  Progress: {progress:.1f}% ({batch_idx + 1}/{len(test_loader)} batches)")
    
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    print("✓ Inference complete")
    
    # Calculate metrics
    print("\n" + "=" * 70)
    print("CLASSIFICATION METRICS")
    print("=" * 70)
    
    accuracy = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    print(f"\n{'Metric':<20} {'Value':<15}")
    print("-" * 35)
    print(f"{'Accuracy':<20} {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"{'AUC':<20} {auc:.4f}")
    print(f"{'Precision':<20} {precision:.4f}")
    print(f"{'Recall':<20} {recall:.4f}")
    print(f"{'F1 Score':<20} {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n{'Confusion Matrix:'}")
    print(f"{'':>12} {'Predicted 0':>12} {'Predicted 1':>12}")
    print(f"{'Actual 0':<12} {tn:>12,} {fp:>12,}")
    print(f"{'Actual 1':<12} {fn:>12,} {tp:>12,}")
    
    print(f"\n{'Detailed Metrics:'}")
    print(f"  True Negatives:  {tn:>10,}")
    print(f"  False Positives: {fp:>10,}")
    print(f"  False Negatives: {fn:>10,}")
    print(f"  True Positives:  {tp:>10,}")
    
    # Class distribution
    print(f"\n{'Class Distribution:'}")
    n_class0 = np.sum(all_labels == 0)
    n_class1 = np.sum(all_labels == 1)
    print(f"  Class 0: {n_class0:>10,} ({n_class0/len(all_labels)*100:.2f}%)")
    print(f"  Class 1: {n_class1:>10,} ({n_class1/len(all_labels)*100:.2f}%)")
    
    # Save detailed results
    results = {
        'metric': ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1', 
                   'True Negatives', 'False Positives', 'False Negatives', 'True Positives'],
        'value': [accuracy, auc, precision, recall, f1, tn, fp, fn, tp]
    }
    results_df = pd.DataFrame(results)
    results_path = os.path.join(OUTPUT_DIR, 'model1_classification_metrics.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\n✓ Saved classification metrics to: {results_path}")
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'true_label': all_labels,
        'predicted_label': all_preds,
        'prob_class1': all_probs
    })
    predictions_path = os.path.join(OUTPUT_DIR, 'model1_predictions.csv')
    predictions_df.to_csv(predictions_path, index=False)
    print(f"✓ Saved predictions to: {predictions_path}")
    
    # Save full classification report
    report = classification_report(all_labels, all_preds, target_names=['Class 0', 'Class 1'])
    report_path = os.path.join(OUTPUT_DIR, 'model1_classification_report.txt')
    with open(report_path, 'w') as f:
        f.write("Classification Report\n")
        f.write("=" * 70 + "\n\n")
        f.write(report)
    print(f"✓ Saved classification report to: {report_path}")
    
    print("\n" + "=" * 70)
    print("✓ Evaluation complete!")
    print("=" * 70)
    
    return predictions_df

if __name__ == '__main__':
    predictions_df = evaluate_model()
