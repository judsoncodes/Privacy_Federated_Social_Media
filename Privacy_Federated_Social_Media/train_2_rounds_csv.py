import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
import json
from federated.server import FederatedServer
from federated.client import FederatedClient
from federated.metrics_evaluator import FederatedMetricsEvaluator

def load_and_prepare_data():
    """Load train.csv and prepare data for federated learning"""
    print("📊 Loading train.csv data...")
    
    # Load the CSV file with proper encoding
    try:
        df = pd.read_csv('data/train.csv', encoding='utf-8')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv('data/train.csv', encoding='latin-1')
        except UnicodeDecodeError:
            df = pd.read_csv('data/train.csv', encoding='cp1252')
    
    print(f"Loaded {len(df)} samples from train.csv")
    
    # Clean and prepare the data
    df = df.dropna(subset=['text', 'sentiment'])
    
    # Take a smaller subset for faster training (first 5000 samples)
    df = df.head(5000)
    print(f"Using subset of {len(df)} samples for faster training")
    
    # Map sentiments to numerical labels
    sentiment_map = {'positive': 1, 'negative': 0, 'neutral': 2}
    df['label'] = df['sentiment'].map(sentiment_map)
    
    # Remove any unmapped sentiments
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    
    print(f"After cleaning: {len(df)} samples")
    print(f"Sentiment distribution:")
    print(df['sentiment'].value_counts())
    
    # Prepare texts and labels
    texts = df['text'].astype(str).tolist()
    labels = df['label'].tolist()
    
    return texts, labels

def create_tokenizer_and_sequences(texts, vocab_size=5000, max_length=50):
    """Create tokenizer and convert texts to sequences"""
    print("🔤 Creating tokenizer...")
    
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    
    # Convert texts to sequences
    sequences = tokenizer.texts_to_sequences(texts)
    padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post', truncating='post')
    
    # Save tokenizer
    tokenizer_json = tokenizer.to_json()
    with open('tokenizer.json', 'w') as f:
        f.write(tokenizer_json)
    
    print(f"✅ Tokenizer created with {len(tokenizer.word_index)} words")
    print(f"✅ Sequences padded to length {max_length}")
    
    return tokenizer, padded_sequences

def split_data_federated(sequences, labels, num_clients=5):
    """Split data across federated clients"""
    print(f"🌍 Splitting data across {num_clients} clients...")
    
    # Shuffle data
    indices = np.random.permutation(len(sequences))
    sequences = sequences[indices]
    labels = np.array(labels)[indices]
    
    # Split data
    client_data = []
    samples_per_client = len(sequences) // num_clients
    
    for i in range(num_clients):
        start_idx = i * samples_per_client
        if i == num_clients - 1:  # Last client gets remaining data
            end_idx = len(sequences)
        else:
            end_idx = (i + 1) * samples_per_client
        
        client_sequences = sequences[start_idx:end_idx]
        client_labels = labels[start_idx:end_idx]
        
        # Save client data with correct field names for FederatedClient
        client_file = f'data/clients/client_{i+1}.npz'
        os.makedirs('data/clients', exist_ok=True)
        np.savez(client_file, 
                 x=client_sequences,  # FederatedClient expects 'x'
                 y=client_labels)     # FederatedClient expects 'y'
        
        client_data.append((client_sequences, client_labels))
        print(f"Client {i+1}: {len(client_sequences)} samples")
    
    # Create test data with correct field names
    test_size = len(sequences) // 5
    test_sequences = sequences[-test_size:]
    test_labels = labels[-test_size:]
    
    np.savez('data/test_data.npz', 
             X=test_sequences,  # MetricsEvaluator expects 'X'
             y=test_labels)     # MetricsEvaluator expects 'y'
    
    print(f"✅ Test data: {len(test_sequences)} samples")
    return client_data

def main():
    print("🔒 2-Round Federated Learning with train.csv")
    print("=" * 60)
    
    # Configuration
    config = {
        'privacy': {
            'epsilon': 1.5,        # Moderate privacy for 2 rounds
            'delta': 1e-5, 
            'clip_norm': 1.0,
            'enabled': True
        },
        'training': {
            'rounds': 2,           # Only 2 rounds as requested
            'local_epochs': 2,     # Fewer epochs for speed
            'batch_size': 64,      # Larger batch size for speed
            'clients_per_round': 5 # All clients
        },
        'model': {
            'vocab_size': 5000, 
            'max_length': 50,
            'embedding_dim': 128
        }
    }
    
    privacy_config = config['privacy']
    training_config = config['training']
    model_config = config['model']
    
    print("TRAINING CONFIGURATION:")
    print(f"  Data Source: train.csv")
    print(f"  Rounds: {training_config['rounds']}")
    print(f"  Local Epochs: {training_config['local_epochs']}")
    print(f"  Batch Size: {training_config['batch_size']}")
    print(f"  Privacy: ε={privacy_config['epsilon']}, δ={privacy_config['delta']}")
    print()
    
    # 1. Load and prepare data
    texts, labels = load_and_prepare_data()
    
    # 2. Create tokenizer and sequences
    tokenizer, sequences = create_tokenizer_and_sequences(
        texts, 
        vocab_size=model_config['vocab_size'], 
        max_length=model_config['max_length']
    )
    
    # 3. Split data for federated learning
    client_data = split_data_federated(sequences, labels, num_clients=5)
    
    # 4. Initialize server
    server = FederatedServer(
        vocab_size=model_config['vocab_size'], 
        max_length=model_config['max_length'], 
        num_classes=3  # positive, negative, neutral
    )
    print("✅ Server initialized")
    
    # Initialize metrics evaluator
    evaluator = FederatedMetricsEvaluator()
    print("✅ Metrics evaluator initialized")
    
    # 5. Initialize clients
    clients = []
    for client_id in range(1, 6):
        data_path = f"data/clients/client_{client_id}.npz"
        client = FederatedClient(
            client_id, 
            data_path, 
            vocab_size=model_config['vocab_size'], 
            max_length=model_config['max_length'],
            num_classes=3,
            use_dp=privacy_config['enabled']
        )
        clients.append(client)
    
    print(f"✅ Initialized {len(clients)} clients with DP-SGD")
    
    # 6. 2-Round Federated Training
    print(f"\n🚀 Starting {training_config['rounds']} rounds of federated training with train.csv data...")
    
    for round_num in range(1, training_config['rounds'] + 1):
        print(f"\n--- Round {round_num}/{training_config['rounds']} ---")
        
        # Get global weights
        global_weights = server.get_global_weights()
        
        client_updates = []
        active_clients = []
        
        # Clients train
        for client in clients:
            # Client receives global model
            client.set_weights(global_weights)
            
            # Client trains with DP-SGD
            weights, num_samples, privacy_stats = client.train(
                epochs=training_config['local_epochs'], 
                batch_size=training_config['batch_size']
            )
            
            if num_samples > 0:
                client_updates.append((weights, num_samples, client.client_id, privacy_stats))
                active_clients.append(client)
        
        # Server aggregates
        if client_updates:
            aggregation_result = server.aggregate_weights(client_updates)
            
            if aggregation_result['success']:
                print(f"✅ Round {round_num} completed successfully")
                
                # Evaluate model
                round_metrics = evaluator.evaluate_model(server.global_model, round_num)
                
                # Display privacy status
                privacy_analysis = aggregation_result['privacy_analysis']
                if privacy_analysis.get('dp_protected', False):
                    print(f"   DP-SGD Privacy: avg ε={privacy_analysis['avg_epsilon_spent']:.3f}")
                    print(f"   Privacy Level: {privacy_analysis.get('overall_privacy_level', 'Unknown')}")
            else:
                print(f"❌ Round {round_num} failed: {aggregation_result.get('reason', 'Unknown')}")
        else:
            print(f"❌ Round {round_num}: No client updates received")
    
    # 7. Save Model
    print(f"\n🎯 2-Round Training Complete - Saving Model")
    print("=" * 50)
    
    model_save_path = "saved_model/train_csv_2_rounds_model.keras"
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    server.save_model(model_save_path)
    
    # Final privacy summary
    print(f"\n📋 FINAL PRIVACY SUMMARY:")
    print("-" * 30)
    
    total_epsilon_spent = 0
    clients_with_dp = 0
    
    for client in clients:
        privacy_report = client.get_privacy_report()
        
        if privacy_report.get('privacy_enabled', False):
            clients_with_dp += 1
            epsilon = privacy_report.get('actual_epsilon', 0)
            level = privacy_report.get('privacy_level', 'Unknown')
            
            total_epsilon_spent += epsilon
            print(f"Client {client.client_id}: ε={epsilon:.3f} ({level})")
    
    if clients_with_dp > 0:
        avg_epsilon = total_epsilon_spent / clients_with_dp
        print(f"\nAggregate Metrics:")
        print(f"  Average ε spent: {avg_epsilon:.3f}")
        
        if avg_epsilon <= 1.0:
            privacy_level = "Strong"
        elif avg_epsilon <= 3.0:
            privacy_level = "Moderate"
        else:
            privacy_level = "Weak"
        
        print(f"  Overall Privacy Level: {privacy_level}")
    
    print(f"\n📁 Model saved: {model_save_path}")
    print(f"✅ 2-round federated learning with train.csv completed!")
    
    # Update API to use new model
    print(f"\n💡 To use this model in your API:")
    print(f"   Update MODEL_PATH in api_simple.py to: '{model_save_path}'")

if __name__ == "__main__":
    main()