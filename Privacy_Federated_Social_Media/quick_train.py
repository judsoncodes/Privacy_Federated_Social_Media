#!/usr/bin/env python3
"""
Quick Training Script for DP-SGD Federated Learning Demo

This script creates a smaller subset of the real data for faster training
while maintaining the quality and demonstrating the improvements.
"""

import numpy as np
import os
from process_real_dataset import RealDatasetProcessor

def create_quick_training_data():
    """Create smaller dataset for faster training demonstration"""
    print("🚀 Creating Quick Training Dataset...")
    
    # Load the full processed data
    processor = RealDatasetProcessor(vocab_size=5000, max_length=80)
    texts, labels = processor.load_and_process_dataset("data/train.csv")
    
    if texts is None:
        print("❌ Failed to load dataset")
        return False
    
    # Take a smaller subset for quick training (2000 samples total)
    subset_size = 2000
    indices = np.random.choice(len(texts), subset_size, replace=False)
    
    subset_texts = [texts[i] for i in indices]
    subset_labels = [labels[i] for i in indices]
    
    print(f"📊 Quick dataset: {len(subset_texts)} samples")
    
    # Create tokenizer from subset
    tokenizer = processor.create_tokenizer(subset_texts)
    
    # Split for federated learning (smaller clients)
    client_data, test_data = processor.split_federated(subset_texts, subset_labels, num_clients=5)
    
    # Save the quick training data
    os.makedirs("data/clients", exist_ok=True)
    
    for i, (texts, labels) in enumerate(client_data):
        X = processor.preprocess(texts, tokenizer)
        y = np.array(labels)
        np.savez(f"data/clients/client_{i+1}.npz", X=X, y=y)
        print(f"✅ Quick Client {i+1}: {len(X)} samples")
    
    # Save test data
    X_test = processor.preprocess(test_data[0], tokenizer)
    y_test = np.array(test_data[1])
    np.savez("data/test_data.npz", X=X_test, y=y_test)
    
    # Save tokenizer
    with open("tokenizer.json", "w") as f:
        f.write(tokenizer.to_json())
    
    print(f"✅ Quick training data ready!")
    return True

if __name__ == "__main__":
    create_quick_training_data()