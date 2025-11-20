#!/usr/bin/env python3
import torch
from torch.utils.data import DataLoader, TensorDataset
import time

print("Testing DataLoader workers on cluster...")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

# Create dummy dataset similar to your real data
data = TensorDataset(
    torch.randn(10000, 1, 64, 60),  # Images
    torch.randint(0, 2, (10000,))   # Labels
)

print("Testing different worker counts:\n")
print(f"{'Workers':<10} {'Time (s)':<12} {'Speedup':<10}")
print("-" * 35)

baseline_time = None

for num_workers in [0, 2, 4, 6, 8]:
    loader = DataLoader(
        data, 
        batch_size=128, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Warm up
    for _ in loader:
        break
    
    # Actual test
    start = time.time()
    for batch_idx, (images, labels) in enumerate(loader):
        pass  # Just iterate, don't compute
    elapsed = time.time() - start
    
    if baseline_time is None:
        baseline_time = elapsed
    
    speedup = baseline_time / elapsed
    print(f"{num_workers:<10} {elapsed:<12.2f} {speedup:<10.2f}x")

print("\n✅ Test complete!")
print("\nRecommendation:")
if baseline_time:
    print("Use the worker count with highest speedup (>2x is good)")
    print("For your 24-core system, num_workers=6 or 8 is recommended")
