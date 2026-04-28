import os
import numpy as np
import tensorflow as tf
import yaml
from federated.server import FederatedServer
from federated.client import FederatedClient
from federated.metrics_evaluator import FederatedMetricsEvaluator

def main():
    print("🔒 Quick 3-Round DP-SGD Federated Learning")
    print("=" * 50)
    
    # Quick training configuration
    config = {
        'privacy': {
            'epsilon': 2.0,
            'delta': 1e-5, 
            'clip_norm': 1.5,
            'enabled': True
        },
        'training': {
            'rounds': 3,           # Quick 3 rounds
            'local_epochs': 2,     # Fewer epochs for speed
            'batch_size': 32,      # Larger batches for efficiency
            'clients_per_round': 5 # All clients
        },
        'model': {
            'vocab_size': 5000, 
            'max_length': 50,
            'embedding_dim': 128   # Smaller for speed
        }
    }
    
    privacy_config = config['privacy']
    training_config = config['training']
    model_config = config['model']
    
    print("QUICK TRAINING CONFIGURATION:")
    print(f"  Rounds: {training_config['rounds']}")
    print(f"  Local Epochs: {training_config['local_epochs']}")
    print(f"  Batch Size: {training_config['batch_size']}")
    print(f"  Privacy: ε={privacy_config['epsilon']}, δ={privacy_config['delta']}")
    print()
    
    # Constants
    NUM_CLIENTS = 5
    ROUNDS = training_config['rounds']
    LOCAL_EPOCHS = training_config['local_epochs']
    BATCH_SIZE = training_config['batch_size']
    CLIENT_DATA_DIR = "data/clients"
    MODEL_SAVE_PATH = "saved_model/quick_3_round_model.keras"
    VOCAB_SIZE = model_config['vocab_size']
    MAX_LENGTH = model_config['max_length']
    NUM_CLASSES = 3
    
    # 1. Initialize Server
    server = FederatedServer(vocab_size=VOCAB_SIZE, max_length=MAX_LENGTH, num_classes=NUM_CLASSES)
    print("✅ Server initialized for 3-round training")
    
    # Initialize Metrics Evaluator
    evaluator = FederatedMetricsEvaluator()
    print("✅ Metrics evaluator initialized")

    # 2. Initialize Clients
    clients = []
    for client_id in range(1, NUM_CLIENTS + 1):
        data_path = os.path.join(CLIENT_DATA_DIR, f"client_{client_id}.npz")
        client = FederatedClient(
            client_id, 
            data_path, 
            vocab_size=VOCAB_SIZE, 
            max_length=MAX_LENGTH,
            num_classes=NUM_CLASSES,
            use_dp=privacy_config['enabled']
        )
        clients.append(client)
    
    print(f"✅ Initialized {len(clients)} clients with DP-SGD")
    
    # 3. Quick 3-Round Training
    print(f"\n🚀 Starting {ROUNDS} rounds of quick DP-SGD training...")
    
    for round_num in range(1, ROUNDS + 1):
        print(f"\n--- Round {round_num}/{ROUNDS} ---")
        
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
                epochs=LOCAL_EPOCHS, 
                batch_size=BATCH_SIZE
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
    
    # 4. Save Model
    print(f"\n🎯 3-Round Training Complete - Saving Model")
    print("=" * 50)
    
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    server.save_model(MODEL_SAVE_PATH)
    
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
    
    print(f"\n📁 Model saved: {MODEL_SAVE_PATH}")
    print(f"✅ Quick 3-round DP-SGD training completed!")

if __name__ == "__main__":
    main()