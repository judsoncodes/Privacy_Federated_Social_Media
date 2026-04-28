import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

MODEL_PATH = "saved_model/federated_sentiment_model.keras"
TOKENIZER_PATH = "tokenizer.json"
MAX_LEN = 20

def load_resources():
    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    print(f"Loading tokenizer from {TOKENIZER_PATH}...")
    with open(TOKENIZER_PATH, 'r') as f:
        tokenizer_data = json.load(f)
        tokenizer = tokenizer_from_json(json.dumps(tokenizer_data))
        
    return model, tokenizer

def predict(text, model, tokenizer):
    sequences = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
    
    prediction = model.predict(padded)[0][0]
    sentiment = "positive" if prediction > 0.5 else "negative"
    
    return sentiment, float(prediction)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Federated Model Inference")
    parser.add_argument("text", type=str, help="Text to classify")
    args = parser.parse_args()
    
    try:
        model, tokenizer = load_resources()
        sentiment, probability = predict(args.text, model, tokenizer)
        print(f"\nInput: {args.text}")
        print(f"Sentiment: {sentiment}")
        print(f"Probability: {probability:.4f}")
    except Exception as e:
        print(f"Error: {e}")
