import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import json
import random

# Constants
NUM_CLIENTS = 5
VOCAB_SIZE = 1000
MAX_LEN = 20
SAMPLES_PER_CLIENT = 200
TEST_SAMPLES = 400  # Separate test set

# Synthetic Data Generation
# We will create a simple vocabulary and generate sentences based on positive/negative keywords.

POSITIVE_WORDS = ["love", "great", "awesome", "good", "happy", "best", "like", "wonderful", "amazing", "beautiful", "fan", "fun", "exciting", "excellent", "nice"]
NEGATIVE_WORDS = ["hate", "bad", "terrible", "worst", "sad", "awful", "horrible", "boring", "dislike", "useless", "annoying", "poor", "gross", "messy", "stupid"]
NEUTRAL_WORDS = ["the", "is", "a", "this", "it", "to", "in", "of", "and", "my", "our", "day", "place", "food", "service", "movie", "product", "time", "experience"]

def generate_sentence(label):
    words = []
    # Add some neutral filler words
    for _ in range(random.randint(2, 5)):
        words.append(random.choice(NEUTRAL_WORDS))
    
    # Add sentiment specific words
    if label == 1:
        for _ in range(random.randint(1, 4)):
            words.append(random.choice(POSITIVE_WORDS))
    else:
        for _ in range(random.randint(1, 4)):
            words.append(random.choice(NEGATIVE_WORDS))
            
    random.shuffle(words)
    return " ".join(words)

def main():
    clients_dir = "data/clients"
    os.makedirs(clients_dir, exist_ok=True)

    all_texts = []
    all_labels = []
    
    client_data = []

    print("Generating synthetic data...")
    
    # Generate client training data
    for client_id in range(1, NUM_CLIENTS + 1):
        x_text = []
        y_labels = []
        
        # Simple balanced dataset
        for _ in range(SAMPLES_PER_CLIENT // 2):
            # Positive
            text = generate_sentence(1)
            x_text.append(text)
            y_labels.append(1)
            all_texts.append(text)
            all_labels.append(1)
            
            # Negative
            text = generate_sentence(0)
            x_text.append(text)
            y_labels.append(0)
            all_texts.append(text)
            all_labels.append(0)
        
        # Shuffle
        c = list(zip(x_text, y_labels))
        random.shuffle(c)
        x_text, y_labels = zip(*c)
        
        client_data.append((client_id, x_text, y_labels))

    # Generate separate test data (never seen during training)
    print("Generating separate test data...")
    test_texts = []
    test_labels = []
    
    for _ in range(TEST_SAMPLES // 2):
        # Positive test samples
        text = generate_sentence(1)
        test_texts.append(text)
        test_labels.append(1)
        
        # Negative test samples
        text = generate_sentence(0)
        test_texts.append(text)
        test_labels.append(0)
    
    # Shuffle test data
    test_combined = list(zip(test_texts, test_labels))
    random.shuffle(test_combined)
    test_texts, test_labels = zip(*test_combined)

    # Tokenizer - In a real FL scenario, clients might share a vocab or use hashing.
    # Here, we simulate a global pre-established vocabulary for simplicity.
    # NOTE: In production, this should be replaced with a pre-trained tokenizer
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(all_texts)  # Only fit on training data, not test data
    
    # Save tokenizer config for the backend to use later
    tokenizer_json = tokenizer.to_json()
    with open("tokenizer.json", "w") as f:
        f.write(tokenizer_json)
    print("Tokenizer saved to tokenizer.json")

    # Process and save client training data
    for client_id, x_text, y_labels in client_data:
        sequences = tokenizer.texts_to_sequences(x_text)
        padded = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
        
        x = np.array(padded)
        y = np.array(y_labels)
        
        filename = os.path.join(clients_dir, f"client_{client_id}.npz")
        np.savez(filename, x=x, y=y)
        print(f"Saved {filename}: x shape {x.shape}, y shape {y.shape}")

    # Process and save test data
    test_sequences = tokenizer.texts_to_sequences(test_texts)
    test_padded = pad_sequences(test_sequences, maxlen=MAX_LEN, padding='post', truncating='post')
    
    x_test = np.array(test_padded)
    y_test = np.array(test_labels)
    
    test_filename = "data/test_data.npz"
    np.savez(test_filename, x=x_test, y=y_test)
    print(f"Saved {test_filename}: x shape {x_test.shape}, y shape {y_test.shape}")
    print("Test data is completely separate from training data!")

if __name__ == "__main__":
    main()
