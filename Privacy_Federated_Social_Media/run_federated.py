import os
import numpy as np
import tensorflow as tf
import yaml
from federated.server import FederatedServer
from federated.client import FederatedClient
from federated.metrics_evaluator import FederatedMetricsEvaluator

def load_config(config_path="config/privacy_config.yaml"):
    """Load training and privacy configuration with IMPROVED defaults"""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Config file {config_path} not found, using IMPROVED defaults")
        return {
            'privacy': {
                'epsilon': 2.0,        # IMPROVED: Better balance (was 3.0)
                'delta': 1e-5, 
                'clip_norm': 1.5,      # IMPROVED: Allow larger gradients (was 1.0)
                'enabled': True
            },
            'training': {
                'rounds': 20,          # IMPROVED: More rounds (was 15)
                'local_epochs': 4,     # IMPROVED: More local training (was 3)
                'batch_size': 16,      # IMPROVED: Larger batches (was 8)
                'clients_per_round': 4 # IMPROVED: More clients per round (was 3)
            },
            'model': {
                'vocab_size': 5000, 
                'max_length': 50,
                'embedding_dim': 256   # IMPROVED: Larger embeddings (was 128)
            }
        }

def main():
    print("🔒 TRUE DP-SGD Federated Learning System")
    print("=" * 70)
    
    # Load configuration
    config = load_config()
    privacy_config = config['privacy']
    training_config = config['training']
    model_config = config['model']
    
    # Display configuration
    print("PRIVACY CONFIGURATION (TRUE DP-SGD):")
    print(f"  Differential Privacy: {'Enabled' if privacy_config['enabled'] else 'Disabled'}")
    if privacy_config['enabled']:
        print(f"  Target Epsilon (ε): {privacy_config['epsilon']}")
        print(f"  Delta (δ): {privacy_config['delta']}")
        print(f"  L2 Norm Clip: {privacy_config.get('clip_norm', 1.0)}")
        print(f"  Mechanism: DP-SGD with tensorflow-privacy")
    
    print(f"\nTRAINING CONFIGURATION:")
    print(f"  Federated Rounds: {training_config['rounds']}")
    print(f"  Local Epochs: {training_config['local_epochs']}")
    print(f"  Batch Size: {training_config['batch_size']}")
    print()
    
    # Constants from config
    NUM_CLIENTS = 5
    ROUNDS = training_config['rounds']
    LOCAL_EPOCHS = training_config['local_epochs']
    BATCH_SIZE = training_config['batch_size']
    CLIENT_DATA_DIR = "data/clients"
    MODEL_SAVE_PATH = "saved_model/dp_sgd_federated_model.keras"
    VOCAB_SIZE = model_config['vocab_size']
    MAX_LENGTH = model_config['max_length']
    NUM_CLASSES = model_config.get('num_classes', 3)  # Support 3-class classification
    
    # 1. Initialize Server for DP-SGD
    server = FederatedServer(vocab_size=VOCAB_SIZE, max_length=MAX_LENGTH, num_classes=NUM_CLASSES)
    print("✅ Server initialized for TRUE DP-SGD federated learning (3-class)")
    
    # Initialize Metrics Evaluator
    evaluator = FederatedMetricsEvaluator()
    print("✅ Metrics evaluator initialized")

    # 2. Initialize Clients with TRUE DP-SGD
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
    
    print(f"✅ Initialized {len(clients)} clients with TRUE DP-SGD")
    
    # 3. TRUE DP-SGD Federated Training Loop
    print(f"\n🚀 Starting {ROUNDS} rounds of TRUE DP-SGD federated training...")
    
    for round_num in range(1, ROUNDS + 1):
        print(f"\n--- Round {round_num}/{ROUNDS} ---")
        
        # Get global weights
        global_weights = server.get_global_weights()
        
        client_updates = []
        active_clients = []
        
        # Clients train with TRUE DP-SGD
        for client in clients:
            # Skip clients with exhausted privacy budgets
            if client.privacy_budget_exhausted(threshold=privacy_config['epsilon'] * 1.2):
                print(f"[Client {client.client_id}] Skipping - privacy budget exhausted")
                continue
            
            # Client receives global model
            client.set_weights(global_weights)
            
            # Client trains with TRUE DP-SGD
            weights, num_samples, privacy_stats = client.train(
                epochs=LOCAL_EPOCHS, 
                batch_size=BATCH_SIZE
            )
            
            if num_samples > 0:
                client_updates.append((weights, num_samples, client.client_id, privacy_stats))
                active_clients.append(client)
        
        # Server aggregates DP-SGD protected weights
        if client_updates:
            aggregation_result = server.aggregate_weights(client_updates)
            
            if aggregation_result['success']:
                print(f"✅ Round {round_num} completed successfully")
                
                # Evaluate model after aggregation
                round_metrics = evaluator.evaluate_model(server.global_model, round_num)
                
                # Display DP-SGD privacy analysis
                privacy_analysis = aggregation_result['privacy_analysis']
                if privacy_analysis.get('dp_protected', False):
                    print(f"   DP-SGD Privacy: avg ε={privacy_analysis['avg_epsilon_spent']:.3f}")
                    print(f"   Privacy Level: {privacy_analysis.get('overall_privacy_level', 'Unknown')}")
            else:
                print(f"❌ Round {round_num} failed: {aggregation_result.get('reason', 'Unknown')}")
        else:
            print(f"❌ Round {round_num}: No client updates received")
        
        # Periodic DP-SGD privacy reporting
        if round_num % 5 == 0 or round_num == ROUNDS:
            print(f"\n📊 DP-SGD PRIVACY STATUS REPORT (Round {round_num}):")
            print("-" * 60)
            
            for client in active_clients:
                privacy_report = client.get_privacy_report()
                if privacy_report.get('privacy_enabled', False):
                    epsilon = privacy_report.get('actual_epsilon', 0)
                    level = privacy_report.get('privacy_level', 'Unknown')
                    noise_mult = privacy_report.get('noise_multiplier', 0)
                    print(f"Client {client.client_id}: ε={epsilon:.3f} ({level}), "
                          f"noise_mult={noise_mult:.3f}")
            
            # Server-side DP-SGD analysis
            server_stats = server.get_round_statistics()
            if server_stats.get('privacy_protected', False):
                summary = server_stats['privacy_summary']
                print(f"\nOverall DP-SGD Status: {summary.get('overall_privacy_level', 'Unknown')}")
                print(f"Average ε: {summary.get('epsilon_statistics', {}).get('avg', 0):.3f}")
    
    # 4. Save Final Model with DP-SGD Privacy Audit and Generate Visualizations
    print(f"\n🎯 TRUE DP-SGD Training Complete - Saving Model and Generating Reports")
    print("=" * 70)
    
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    server.save_model(MODEL_SAVE_PATH)
    
    # Generate comprehensive evaluation visualizations
    print(f"\n📊 Generating Evaluation Visualizations...")
    plot_paths = evaluator.generate_visualizations(save_plots=True)
    
    if plot_paths:
        print(f"✅ Generated {len(plot_paths)} visualization plots:")
        for plot_type, path in plot_paths.items():
            print(f"   {plot_type}: {path}")
    
    # Save metrics report with privacy information
    privacy_summary = server._generate_dp_sgd_privacy_summary()
    metrics_report_path = evaluator.save_metrics_report(privacy_info=privacy_summary)
    
    # Print metrics summary
    print(f"\n📋 EVALUATION METRICS SUMMARY:")
    print(evaluator.get_metrics_summary())
    
    # Generate final DP-SGD privacy reports
    print(f"\n📋 FINAL DP-SGD PRIVACY SUMMARY:")
    print("-" * 50)
    
    total_epsilon_spent = 0
    clients_with_dp = 0
    
    for client in clients:
        privacy_report = client.get_privacy_report()
        
        if privacy_report.get('privacy_enabled', False):
            clients_with_dp += 1
            epsilon = privacy_report.get('actual_epsilon', 0)
            level = privacy_report.get('privacy_level', 'Unknown')
            noise_mult = privacy_report.get('noise_multiplier', 0)
            steps = privacy_report.get('total_steps', 0)
            
            total_epsilon_spent += epsilon
            
            print(f"Client {client.client_id}:")
            print(f"  Actual Epsilon: {epsilon:.3f} ({level})")
            print(f"  Noise Multiplier: {noise_mult:.3f}")
            print(f"  Total Steps: {steps}")
    
    if clients_with_dp > 0:
        avg_epsilon = total_epsilon_spent / clients_with_dp
        print(f"\nAggregate DP-SGD Metrics:")
        print(f"  Clients with DP-SGD: {clients_with_dp}/{len(clients)}")
        print(f"  Average ε spent: {avg_epsilon:.3f}")
        
        # Privacy level interpretation
        if avg_epsilon <= 1.0:
            privacy_level = "Strong"
        elif avg_epsilon <= 3.0:
            privacy_level = "Moderate"
        elif avg_epsilon <= 10.0:
            privacy_level = "Weak"
        else:
            privacy_level = "Very Weak"
        
        print(f"  Overall Privacy Level: {privacy_level}")
    
    print(f"\n🔒 TRUE DP-SGD PRIVACY GUARANTEE:")
    print(f"Mathematical guarantee: Rigorous (ε, δ)-differential privacy using DP-SGD")
    print(f"Mechanism: Per-sample gradient clipping + calibrated noise during training")
    print(f"Accounting: RDP-based privacy accounting with tensorflow-privacy")
    print(f"Protection: Individual training samples protected against inference attacks")
    
    print(f"\n📁 FILES GENERATED:")
    print(f"  Model: {MODEL_SAVE_PATH}")
    print(f"  DP-SGD Audit: {MODEL_SAVE_PATH.replace('.keras', '_dp_sgd_privacy_audit.json')}")
    print(f"  DP-SGD Report: {MODEL_SAVE_PATH.replace('.keras', '_dp_sgd_privacy_report.txt')}")
    print(f"  Metrics Report: {metrics_report_path}")
    
    if plot_paths:
        print(f"  Visualization Plots:")
        for plot_type, path in plot_paths.items():
            print(f"    {plot_type}: {path}")
    
    print(f"\n✅ TRUE DP-SGD federated learning with comprehensive evaluation completed!")
    
    # Final recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    if privacy_config['enabled']:
        if avg_epsilon <= 3.0:
            print("  ✅ DP-SGD privacy parameters provide good protection")
        else:
            print("  ⚠️  Consider reducing target epsilon for stronger privacy")
    else:
        print("  ⚠️  DP-SGD was disabled - no privacy protection applied")
    
    # Performance recommendations
    final_performance = evaluator._get_final_performance_summary()
    final_accuracy = final_performance.get('final_accuracy', 0)
    
    if final_accuracy >= 0.8:
        print("  ✅ Model achieved good accuracy")
    elif final_accuracy >= 0.6:
        print("  ⚠️  Model accuracy is moderate - consider more training rounds")
    else:
        print("  ❌ Model accuracy is low - review data quality and model architecture")
    
    print(f"\n🚀 Next steps:")
    print(f"  1. Review visualizations in: evaluation_results/")
    print(f"  2. Run evaluation: python debug_evaluate.py")
    print(f"  3. Start API server: python api_simple.py")
    print(f"  4. Test metrics pipeline: python test_metrics_pipeline.py")

if __name__ == "__main__":
    main()
