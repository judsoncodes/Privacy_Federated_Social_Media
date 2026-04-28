"""
🔥 FINAL MAX PERFORMANCE FEDERATED MODEL 🔥
- Strong convergence (40 rounds)
- DP-SGD privacy
- Evaluation every round
- Best model saving
- Early stopping
"""

import os, json, numpy as np, pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from federated.server import FederatedServer
from federated.client import FederatedClient

# ── CONFIG ─────────────────────────────────────────────
VOCAB_SIZE  = 5000
MAX_LEN     = 60
EMBED_DIM   = 128
NUM_CLASSES = 3

NUM_CLIENTS = 2
ROUNDS      = 40        # 🔥 MAX training
LOCAL_EPOCHS= 5
BATCH_SIZE  = 32

EPSILON     = 2.0       # ⚖️ better accuracy/privacy balance
DELTA       = 1e-5

MODEL_PATH  = "saved_model/best_federated_model.keras"
DATA_PATH   = "data/sentimentdataset.csv"

# ── SENTIMENT LABELS ───────────────────────────────────
POSITIVE_LABELS = {
    'positive','joy','happiness','love','gratitude','optimism','enthusiasm'
}
NEGATIVE_LABELS = {
    'negative','sadness','anger','fear','disgust','anxiety','frustration'
}

def map_sentiment(s):
    s = str(s).strip().lower().replace(' ', '')
    if s in POSITIVE_LABELS: return 1
    if s in NEGATIVE_LABELS: return 0
    return 2

# ── LOAD DATA ─────────────────────────────────────────
def load_data():
    print("📊 Loading dataset...")
    try:
        df = pd.read_csv(DATA_PATH)
    except:
        df = pd.read_csv(DATA_PATH, encoding='latin-1')

    df = df.dropna(subset=['Text', 'Sentiment'])
    df['text']  = df['Text'].astype(str).str.strip()
    df['label'] = df['Sentiment'].apply(map_sentiment)

    print(f"Dataset size: {len(df)}")
    return df['text'].tolist(), df['label'].tolist()

# ── TOKENIZER ─────────────────────────────────────────
def build_tokenizer(texts):
    tok = Tokenizer(num_words=VOCAB_SIZE, oov_token='<OOV>')
    tok.fit_on_texts(texts)

    with open('tokenizer.json', 'w') as f:
        f.write(tok.to_json())

    return tok

def encode(tok, texts):
    seqs = tok.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=MAX_LEN, padding='post')

# ── NON-IID SPLIT ─────────────────────────────────────
def federated_split(X, y):
    print("🌍 Creating non-IID clients...")
    X, y = np.array(X), np.array(y)

    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    idx_neu = np.where(y == 2)[0]

    np.random.shuffle(idx_pos)
    np.random.shuffle(idx_neg)
    np.random.shuffle(idx_neu)

    os.makedirs('data/clients', exist_ok=True)

    for i in range(1, NUM_CLIENTS + 1):
        if i % 2 == 0:
            chosen = np.concatenate([
                idx_pos[:len(idx_pos)//2],
                idx_neg[:len(idx_neg)//4],
                idx_neu[:len(idx_neu)//NUM_CLIENTS]
            ])
        else:
            chosen = np.concatenate([
                idx_pos[:len(idx_pos)//4],
                idx_neg[:len(idx_neg)//2],
                idx_neu[:len(idx_neu)//NUM_CLIENTS]
            ])

        np.random.shuffle(chosen)
        np.savez(f'data/clients/client_{i}.npz', x=X[chosen], y=y[chosen])

    # Test set
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    np.savez('data/test_data.npz', X=X_test, y=y_test)

# ── EVALUATION ────────────────────────────────────────
def evaluate(server):
    data = np.load('data/test_data.npz')
    X_test, y_test = data['X'], data['y']

    loss, acc = server.global_model.evaluate(X_test, y_test, verbose=0)

    print(f"\n📊 Evaluation:")
    print(f"   Accuracy : {acc:.4f}")
    print(f"   Loss     : {loss:.4f}")

    return acc

# ── MAIN TRAINING ─────────────────────────────────────
def main():
    print("🔥 MAX Federated Learning 🔥")
    print("=" * 50)

    # 1. DATA
    texts, labels = load_data()
    tok = build_tokenizer(texts)
    X   = encode(tok, texts)

    federated_split(X, labels)

    # 2. SERVER + CLIENTS
    server = FederatedServer(
        vocab_size=VOCAB_SIZE,
        max_length=MAX_LEN,
        num_classes=NUM_CLASSES
    )

    clients = [
        FederatedClient(
            cid,
            f'data/clients/client_{cid}.npz',
            vocab_size=VOCAB_SIZE,
            max_length=MAX_LEN,
            num_classes=NUM_CLASSES,
            use_dp=True
        )
        for cid in range(1, NUM_CLIENTS + 1)
    ]

    best_acc = 0
    patience = 5
    wait = 0

    # 3. TRAINING LOOP
    for rnd in range(1, ROUNDS + 1):
        print(f"\n🚀 Round {rnd}/{ROUNDS}")

        global_w = server.get_global_weights()
        updates = []

        for c in clients:
            c.set_weights(global_w)

            w, n, stats = c.train(
                epochs=LOCAL_EPOCHS,
                batch_size=BATCH_SIZE
            )

            if n > 0:
                updates.append((w, n, c.client_id, stats))
                eps = stats.get('actual_epsilon', 0)
                print(f"Client {c.client_id}: {n} samples | ε={eps:.3f}")

        if updates:
            server.aggregate_weights(updates)

        # 🔥 Evaluate
        acc = evaluate(server)

        # 🔥 Save best model
        if acc > best_acc:
            best_acc = acc
            wait = 0
            print("💾 Saving BEST model...")
            server.save_model(MODEL_PATH)
        else:
            wait += 1

        # 🔥 Early stopping
        if wait >= patience:
            print("⛔ Early stopping triggered")
            break

    print("\n✅ Training Complete")
    print(f"🏆 Best Accuracy: {best_acc:.4f}")
    print(f"📁 Model saved at: {MODEL_PATH}")

# ── RUN ───────────────────────────────────────────────
if __name__ == "__main__":
    main()