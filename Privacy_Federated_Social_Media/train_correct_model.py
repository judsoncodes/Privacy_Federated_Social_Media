#!/usr/bin/env python3
"""
Correct Model Training Script

This script will properly train the model using your real dataset
to fix the inverted predictions issue.
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from models.model import create_model
import json
import re
from collections import Counter

def clean_text(text):
    """Clean text data"""
    if pd.isna(text) or text == '':
        return ""
    
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def load_and_process_data():
    """Load and process the real dataset correctly"""
    print("📊 Loading real dataset...")
    
    # Load train.csv
    try:
        df = pd.read_csv("data/train.csv", encoding='latin-1', on_bad_lines='skip')
    except:
        df = pd.read_csv("data/train.csv", encoding='utf-8', on_bad_lines='skip')
    
    print(f"✅ Loaded {len(df)} rows")
    
    # Extract and clean texts
    texts = []
    labels = []
    
    for _, row in df.iterrows():
        text = clean_text(row['text'])
        sentiment = str(row['sentiment']).lower().strip()
        
        if len(text) < 5:
            continue
            
        if sentiment == 'positive':
            texts.append(text)
            labels.append(1)  # Positive = 1
        elif sentiment == 'negative':
            texts.append(text)
            labels.append(0)  # Negative = 0
        elif sentiment == 'neutral':
            texts.append(text)
            labels.append(2)  # Neutral = 2
    
    print(f"📊 Processed {len(texts)} samples")
    print(f"   Class distribution: {Counter(labels)}")
    
    return texts, labels

def create_tokenizer_and_sequences(texts, vocab_size=5000, max_length=80):
    """Create tokenizer and convert texts to sequences"""
    print("🔤 Creating tokenizer...")
    
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=max_length, padding='post', truncating='post')
    
    print(f"✅ Tokenizer created with {len(tokenizer.word_index)} words")
    
    return tokenizer, padded

def train_correct_model():
    """Train the model correctly with real data"""
    print("🚀 Training Correct Model with Real Dataset")
    print("=" * 50)
    
    # Load data
    texts, labels = load_and_process_data()
    
    # Create tokenizer and sequences
    tokenizer, X = create_tokenizer_and_sequences(texts)
    y = np.array(labels)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"📊 Training set: {len(X_train)} samples")
    print(f"📊 Test set: {len(X_test)} samples")
    
    # Create model
    print("🏗️ Creating model...")
    model = create_model(vocab_size=5000, max_length=80, num_classes=3)
    
    print("📋 Model Summary:")
    model.summary()
    
    # Train model
    print("🎯 Training model...")
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=5,  # Start with fewer epochs for speed
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    # Evaluate model
    print("📊 Evaluating model...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"✅ Test Accuracy: {test_accuracy:.4f}")
    
    # Test with sample predictions
    print("\n🧪 Testing Sample Predictions:")
    test_samples = [
        ("I love this amazing product!", 1),  # Should be positive
        ("I hate this terrible app!", 0),     # Should be negative
        ("The product is okay", 2),           # Should be neutral
    ]
    
    for text, expected in test_samples:
        # Preprocess
        seq = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=80, padding='post', truncating='post')
        
        # Predict
        pred = model.predict(padded, verbose=0)[0]
        predicted_class = np.argmax(pred)
        confidence = pred[predicted_class]
        
        sentiment_map = {0: "negative", 1: "positive", 2: "neutral"}
        predicted_sentiment = sentiment_map[predicted_class]
        expected_sentiment = sentiment_map[expected]
        
        status = "✅" if predicted_class == expected else "❌"
        print(f"  {status} '{text}' → {predicted_sentiment} ({confidence:.3f}) [Expected: {expected_sentiment}]")
    
    # Save model and tokenizer
    print("\n💾 Saving model and tokenizer...")
    model.save("saved_model/dp_sgd_federated_model.keras")
    
    with open("tokenizer.json", "w") as f:
        f.write(tokenizer.to_json())
    
    print("✅ Model and tokenizer saved successfully!")
    
    return model, tokenizer, test_accuracy

if __name__ == "__main__":
    model, tokenizer, accuracy = train_correct_model()
    print(f"\n🎉 Training Complete! Final Accuracy: {accuracy:.4f}")
    print("🚀 Model is ready for use in the API!")