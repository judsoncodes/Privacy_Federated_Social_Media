import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import json
import random

# Enhanced Constants
NUM_CLIENTS = 5
VOCAB_SIZE = 5000  # Increased vocabulary
MAX_LEN = 50       # Longer sequences
SAMPLES_PER_CLIENT = 1000  # More samples per client
TEST_SAMPLES = 2000        # Larger test set

# Enhanced vocabulary with more realistic sentiment patterns
POSITIVE_PATTERNS = [
    # Strong positive
    ["absolutely", "love", "this", "amazing", "product"],
    ["fantastic", "service", "highly", "recommend"],
    ["excellent", "quality", "very", "satisfied"],
    ["outstanding", "performance", "exceeded", "expectations"],
    ["wonderful", "experience", "will", "definitely", "return"],
    
    # Moderate positive  
    ["good", "quality", "nice", "design"],
    ["pretty", "decent", "works", "well"],
    ["satisfied", "with", "the", "purchase"],
    ["reasonable", "price", "good", "value"],
    ["solid", "product", "does", "the", "job"],
    
    # Contextual positive
    ["fast", "delivery", "arrived", "quickly"],
    ["easy", "to", "use", "user", "friendly"],
    ["great", "customer", "support", "helpful"],
    ["beautiful", "design", "looks", "great"],
    ["smooth", "operation", "no", "issues"]
]

NEGATIVE_PATTERNS = [
    # Strong negative
    ["terrible", "quality", "completely", "disappointed"],
    ["awful", "service", "waste", "of", "money"],
    ["horrible", "experience", "never", "again"],
    ["worst", "product", "ever", "bought"],
    ["disgusting", "poor", "quality", "broken"],
    
    # Moderate negative
    ["not", "satisfied", "expected", "better"],
    ["mediocre", "quality", "overpriced"],
    ["disappointing", "results", "not", "recommended"],
    ["poor", "design", "difficult", "to", "use"],
    ["cheap", "materials", "feels", "flimsy"],
    
    # Contextual negative
    ["slow", "delivery", "took", "forever"],
    ["complicated", "setup", "confusing", "instructions"],
    ["broke", "after", "few", "days"],
    ["expensive", "for", "what", "you", "get"],
    ["customer", "service", "unhelpful", "rude"]
]

NEUTRAL_FILLERS = [
    "the", "a", "an", "and", "or", "but", "with", "for", "to", "of", "in", "on", "at",
    "this", "that", "these", "those", "my", "your", "his", "her", "our", "their",
    "i", "you", "he", "she", "we", "they", "it", "me", "him", "her", "us", "them",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "can", "may", "might", "must", "shall", "be", "am", "is", "are", "was", "were",
    "been", "being", "get", "got", "go", "went", "come", "came", "see", "saw",
    "know", "knew", "think", "thought", "say", "said", "tell", "told", "ask", "asked",
    "give", "gave", "take", "took", "make", "made", "put", "let", "help", "work",
    "play", "run", "walk", "talk", "look", "find", "feel", "seem", "become", "leave",
    "product", "service", "company", "business", "store", "shop", "website", "app",
    "item", "thing", "stuff", "order", "purchase", "buy", "sell", "price", "cost",
    "money", "dollar", "cheap", "expensive", "free", "paid", "worth", "value",
    "time", "day", "week", "month", "year", "today", "yesterday", "tomorrow",
    "morning", "afternoon", "evening", "night", "early", "late", "fast", "slow",
    "big", "small", "large", "little", "long", "short", "high", "low", "new", "old"
]

def generate_realistic_sentence(label, min_length=8, max_length=25):
    """Generate more realistic sentences with varied patterns"""
    sentence_words = []
    
    # Choose pattern based on label
    if label == 1:  # Positive
        pattern = random.choice(POSITIVE_PATTERNS)
        # Add some variation
        if random.random() < 0.3:  # 30% chance to add another positive pattern
            pattern = pattern + random.choice(POSITIVE_PATTERNS[:3])
    else:  # Negative
        pattern = random.choice(NEGATIVE_PATTERNS)
        # Add some variation
        if random.random() < 0.3:  # 30% chance to add another negative pattern
            pattern = pattern + random.choice(NEGATIVE_PATTERNS[:3])
    
    # Start with the core pattern
    sentence_words.extend(pattern)
    
    # Add neutral fillers to reach desired length
    target_length = random.randint(min_length, max_length)
    while len(sentence_words) < target_length:
        # Insert fillers at random positions
        insert_pos = random.randint(0, len(sentence_words))
        filler = random.choice(NEUTRAL_FILLERS)
        sentence_words.insert(insert_pos, filler)
    
    # Ensure we don't exceed max length
    if len(sentence_words) > max_length:
        sentence_words = sentence_words[:max_length]
    
    return " ".join(sentence_words)

def create_heterogeneous_client_data(client_id, samples_per_client):
    """Create heterogeneous data distribution for each client"""
    x_text = []
    y_labels = []
    
    # Create different data distributions per client to simulate real federated scenarios
    if client_id == 1:
        # Client 1: Balanced but prefers shorter sentences
        pos_ratio = 0.5
        min_len, max_len = 8, 15
    elif client_id == 2:
        # Client 2: Slightly more positive, longer sentences
        pos_ratio = 0.6
        min_len, max_len = 12, 25
    elif client_id == 3:
        # Client 3: Slightly more negative, medium sentences
        pos_ratio = 0.4
        min_len, max_len = 10, 20
    elif client_id == 4:
        # Client 4: Very balanced, varied lengths
        pos_ratio = 0.5
        min_len, max_len = 8, 25
    else:
        # Client 5: Slightly negative bias, shorter sentences
        pos_ratio = 0.45
        min_len, max_len = 8, 18
    
    # Generate samples
    for _ in range(samples_per_client):
        if random.random() < pos_ratio:
            # Positive sample
            text = generate_realistic_sentence(1, min_len, max_len)
            x_text.append(text)
            y_labels.append(1)
        else:
            # Negative sample
            text = generate_realistic_sentence(0, min_len, max_len)
            x_text.append(text)
            y_labels.append(0)
    
    return x_text, y_labels

def main():
    print("🔄 Generating Enhanced Realistic Dataset for Privacy-Preserving FL")
    print("=" * 70)
    
    clients_dir = "data/clients"
    os.makedirs(clients_dir, exist_ok=True)

    all_texts = []
    all_labels = []
    client_data = []

    print(f"📊 Dataset Configuration:")
    print(f"   Clients: {NUM_CLIENTS}")
    print(f"   Samples per client: {SAMPLES_PER_CLIENT}")
    print(f"   Vocabulary size: {VOCAB_SIZE}")
    print(f"   Max sequence length: {MAX_LEN}")
    print(f"   Test samples: {TEST_SAMPLES}")
    print()
    
    # Generate heterogeneous client data
    print("🏭 Generating client data with realistic heterogeneity...")
    for client_id in range(1, NUM_CLIENTS + 1):
        print(f"   Processing Client {client_id}...")
        
        x_text, y_labels = create_heterogeneous_client_data(client_id, SAMPLES_PER_CLIENT)
        
        # Add to global collection for tokenizer training
        all_texts.extend(x_text)
        all_labels.extend(y_labels)
        
        # Store client data
        client_data.append((client_id, x_text, y_labels))
        
        # Print client statistics
        pos_count = sum(y_labels)
        neg_count = len(y_labels) - pos_count
        avg_length = np.mean([len(text.split()) for text in x_text])
        print(f"     Positive: {pos_count}, Negative: {neg_count}, Avg Length: {avg_length:.1f}")

    # Generate separate test data with balanced distribution
    print(f"\n🧪 Generating separate test dataset...")
    test_texts = []
    test_labels = []
    
    for _ in range(TEST_SAMPLES // 2):
        # Positive test sample
        text = generate_realistic_sentence(1, 10, 20)
        test_texts.append(text)
        test_labels.append(1)
        
        # Negative test sample  
        text = generate_realistic_sentence(0, 10, 20)
        test_texts.append(text)
        test_labels.append(0)
    
    # Shuffle test data
    test_combined = list(zip(test_texts, test_labels))
    random.shuffle(test_combined)
    test_texts, test_labels = zip(*test_combined)
    
    print(f"   Test samples: {len(test_texts)} (balanced)")

    # Create enhanced tokenizer with larger vocabulary
    print(f"\n🔤 Training tokenizer on {len(all_texts)} samples...")
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(all_texts)
    
    # Save tokenizer
    tokenizer_json = tokenizer.to_json()
    with open("tokenizer.json", "w") as f:
        f.write(tokenizer_json)
    print(f"   Tokenizer saved with vocabulary size: {len(tokenizer.word_index)}")

    # Process and save client training data
    print(f"\n💾 Processing and saving client data...")
    for client_id, x_text, y_labels in client_data:
        sequences = tokenizer.texts_to_sequences(x_text)
        padded = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')
        
        x = np.array(padded)
        y = np.array(y_labels)
        
        filename = os.path.join(clients_dir, f"client_{client_id}.npz")
        np.savez(filename, x=x, y=y)
        
        # Calculate statistics
        vocab_coverage = np.mean([len([w for w in seq if w != 0]) for seq in padded])
        print(f"   Client {client_id}: {x.shape} samples, avg tokens: {vocab_coverage:.1f}")

    # Process and save test data
    print(f"\n🧪 Processing test data...")
    test_sequences = tokenizer.texts_to_sequences(test_texts)
    test_padded = pad_sequences(test_sequences, maxlen=MAX_LEN, padding='post', truncating='post')
    
    x_test = np.array(test_padded)
    y_test = np.array(test_labels)
    
    test_filename = "data/test_data.npz"
    np.savez(test_filename, x=x_test, y=y_test)
    
    test_vocab_coverage = np.mean([len([w for w in seq if w != 0]) for seq in test_padded])
    print(f"   Test data: {x_test.shape} samples, avg tokens: {test_vocab_coverage:.1f}")

    # Generate sample texts for verification
    print(f"\n📝 Sample generated texts:")
    print("   Positive examples:")
    for i in range(3):
        pos_sample = generate_realistic_sentence(1, 10, 20)
        print(f"     • {pos_sample}")
    
    print("   Negative examples:")
    for i in range(3):
        neg_sample = generate_realistic_sentence(0, 10, 20)
        print(f"     • {neg_sample}")

    print(f"\n✅ Enhanced dataset generation completed!")
    print(f"   Total training samples: {len(all_texts)}")
    print(f"   Total test samples: {len(test_texts)}")
    print(f"   Vocabulary size: {len(tokenizer.word_index)}")
    print(f"   Max sequence length: {MAX_LEN}")
    print(f"   Files generated:")
    print(f"     • tokenizer.json")
    print(f"     • data/clients/client_1.npz to client_5.npz")
    print(f"     • data/test_data.npz")

if __name__ == "__main__":
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)
    
    main()