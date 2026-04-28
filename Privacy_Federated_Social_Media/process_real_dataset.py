#!/usr/bin/env python3
"""
🔥 FINAL IMPROVED Real Dataset Processor for DP-SGD Federated Learning

Features:
✅ Uses real dataset (train.csv)
✅ Supports 3-class sentiment (positive, negative, neutral)
✅ Data augmentation for DP robustness
✅ Non-IID federated split (realistic)
✅ Improved preprocessing
✅ Better sequence length handling
"""

import pandas as pd
import numpy as np
import os
import re
from collections import Counter
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

class RealDatasetProcessor:
    
    def __init__(self, vocab_size=5000, max_length=80):
        self.vocab_size = vocab_size
        self.max_length = max_length

    # -------------------------
    # 🧹 CLEAN TEXT
    # -------------------------
    def clean_text(self, text):
        if pd.isna(text) or text == '':
            return ""

        text = str(text).lower()

        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#(\w+)', r'\1', text)

        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)

        return text.strip()

    # -------------------------
    # 🔁 DATA AUGMENTATION
    # -------------------------
    def augment_text(self, text):
        if np.random.random() < 0.2:
            text = text.replace("good", "nice")
            text = text.replace("bad", "poor")
            text = text.replace("great", "excellent")
        return text

    # -------------------------
    # 📊 LOAD DATA
    # -------------------------
    def load_and_process_dataset(self, path="data/train.csv"):
        print("📊 Loading dataset...")

        df = pd.read_csv(path, encoding='latin-1', on_bad_lines='skip')

        texts = df['text'].astype(str)
        sentiments = df['sentiment'].astype(str)

        cleaned_texts = []
        labels = []

        for text, sentiment in zip(texts, sentiments):
            text = self.clean_text(text)
            text = self.augment_text(text)

            if len(text) < 5:
                continue

            sentiment = sentiment.lower().strip()

            if sentiment == "positive":
                labels.append(1)
                cleaned_texts.append(text)

            elif sentiment == "negative":
                labels.append(0)
                cleaned_texts.append(text)

            elif sentiment == "neutral":
                labels.append(2)
                cleaned_texts.append(text)

        print("📊 Class Distribution:", Counter(labels))
        return cleaned_texts, labels

    # -------------------------
    # 🔤 TOKENIZER
    # -------------------------
    def create_tokenizer(self, texts):
        tokenizer = Tokenizer(num_words=self.vocab_size, oov_token="<OOV>")
        tokenizer.fit_on_texts(texts)
        return tokenizer

    # -------------------------
    # 🔢 PREPROCESS
    # -------------------------
    def preprocess(self, texts, tokenizer):
        sequences = tokenizer.texts_to_sequences(texts)
        return pad_sequences(sequences, maxlen=self.max_length, padding='post')

    # -------------------------
    # 🌍 FEDERATED SPLIT (NON-IID)
    # -------------------------
    def split_federated(self, texts, labels, num_clients=5):

        train_texts, test_texts, train_labels, test_labels = train_test_split(
            texts, labels, test_size=0.2, stratify=labels, random_state=42
        )

        client_data = []

        for i in range(num_clients):

            if i % 2 == 0:
                # positive bias clients
                client_samples = [(t, l) for t, l in zip(train_texts, train_labels) if l == 1]
            else:
                # negative bias clients
                client_samples = [(t, l) for t, l in zip(train_texts, train_labels) if l == 0]

            np.random.shuffle(client_samples)
            client_samples = client_samples[:len(train_texts)//num_clients]

            c_texts = [x[0] for x in client_samples]
            c_labels = [x[1] for x in client_samples]

            client_data.append((c_texts, c_labels))

            print(f"Client {i+1}: {len(c_labels)} samples")

        return client_data, (test_texts, test_labels)

    # -------------------------
    # 💾 SAVE DATA
    # -------------------------
    def save_data(self, client_data, test_data, tokenizer):

        os.makedirs("data/clients", exist_ok=True)

        # Save clients
        for i, (texts, labels) in enumerate(client_data):
            X = self.preprocess(texts, tokenizer)
            y = np.array(labels)

            np.savez(f"data/clients/client_{i+1}.npz", X=X, y=y)

        # Save test
        X_test = self.preprocess(test_data[0], tokenizer)
        y_test = np.array(test_data[1])

        np.savez("data/test_data.npz", X=X_test, y=y_test)

        # Save tokenizer
        with open("tokenizer.json", "w") as f:
            f.write(tokenizer.to_json())

        print("✅ Data saved successfully")

# -------------------------
# 🚀 MAIN
# -------------------------
def main():
    processor = RealDatasetProcessor()

    texts, labels = processor.load_and_process_dataset()

    tokenizer = processor.create_tokenizer(texts)

    client_data, test_data = processor.split_federated(texts, labels)

    processor.save_data(client_data, test_data, tokenizer)

    print("\n🚀 Ready for DP-SGD Training!")

if __name__ == "__main__":
    main()
