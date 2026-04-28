import numpy as np
import tensorflow as tf
from models.model import create_model
import sys
import os

# Add federated directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from federated.dp_sgd_manager import TrueDPSGDManager, create_dp_model_with_optimizer

class FederatedClient:
    """
    FIXED Federated Learning Client with TRUE Differential Privacy using DP-SGD
    
    CRITICAL FIXES:
    1. Removed post-hoc noise addition (WRONG approach)
    2. Integrated DP-SGD directly into training loop (CORRECT approach)
    3. Uses tensorflow-privacy DPKerasOptimizer
    4. Proper RDP privacy accounting
    5. Per-sample gradient clipping during training
    """
    
    def __init__(self, client_id, data_path, vocab_size=5000, max_length=80, 
                 num_classes=3, use_dp=True, privacy_config_path="config/privacy_config.yaml"):
        self.client_id = client_id
        self.data_path = data_path
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.num_classes = num_classes
        self.use_dp = use_dp
        
        # Load data first to get dataset size
        self.x_train = None
        self.y_train = None
        self.load_data()
        
        # Initialize TRUE DP-SGD manager
        if self.use_dp:
            self.dp_manager = TrueDPSGDManager(privacy_config_path)
            print(f"[Client {self.client_id}] TRUE DP-SGD enabled with target "
                  f"ε={self.dp_manager.target_epsilon}, δ={self.dp_manager.target_delta}")
        else:
            self.dp_manager = None
            print(f"[Client {self.client_id}] DP disabled - using regular SGD")
        
        # Create model with DP optimizer
        self.model = None
        self.optimizer = None
        self._create_model_with_dp()
        
        # Training statistics
        self.training_history = []
        self.privacy_history = []
        self.total_steps = 0

    def load_data(self):
        """Load private data from local .npz file"""
        try:
            with np.load(self.data_path) as data:
                # Handle both 'X'/'x' key formats for compatibility
                if 'X' in data:
                    self.x_train = data['X']
                else:
                    self.x_train = data['x']
                self.y_train = data['y']
            print(f"[Client {self.client_id}] Loaded {len(self.x_train)} samples.")
        except Exception as e:
            print(f"[Client {self.client_id}] Error loading data: {e}")
    
    def _create_model_with_dp(self):
        """
        Create model with proper DP-SGD optimizer
        
        MAJOR FIX: DP is now integrated into the optimizer, not applied post-hoc
        """
        if self.x_train is None:
            print(f"[Client {self.client_id}] Cannot create model - no data loaded")
            return
        
        dataset_size = len(self.x_train)
        
        if self.use_dp and self.dp_manager:
            # Create model with DP-SGD optimizer
            self.model, self.optimizer = create_dp_model_with_optimizer(
                self.vocab_size, self.max_length, dataset_size, self.dp_manager
            )
            # Update for 3-class classification if needed
            if self.num_classes == 3:
                # The create_dp_model_with_optimizer should handle this, but ensure correct compilation
                self.model.compile(
                    optimizer=self.optimizer,
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy']
                )
            print(f"[Client {self.client_id}] Model created with DP-SGD optimizer ({self.num_classes}-class)")
        else:
            # Create regular model
            self.model = create_model(self.vocab_size, self.max_length, num_classes=self.num_classes)
            print(f"[Client {self.client_id}] Model created with regular optimizer ({self.num_classes}-class)")

    def set_weights(self, weights):
        """Update local model with global weights"""
        if self.model is not None:
            self.model.set_weights(weights)

    def train(self, epochs=3, batch_size=8):
        """
        Train with TRUE DP-SGD (MAJOR FIX)
        
        BEFORE (WRONG):
        1. Train with model.fit()
        2. Compute weight updates
        3. Add noise to weight updates
        4. Return noisy weights
        
        AFTER (CORRECT):
        1. Train with DP-SGD optimizer that adds noise during each gradient step
        2. Return final weights (already DP-protected)
        3. Compute actual privacy spent using RDP accounting
        """
        if self.x_train is None or self.model is None:
            print(f"[Client {self.client_id}] Cannot train - no data or model")
            return self.model.get_weights() if self.model else [], 0, {}
        
        print(f"[Client {self.client_id}] Training with "
              f"{'TRUE DP-SGD' if self.use_dp else 'regular SGD'} for {epochs} epochs...")
        
        # Calculate steps for privacy accounting
        steps_per_epoch = max(1, len(self.x_train) // batch_size)
        total_steps_this_round = steps_per_epoch * epochs
        
        try:
            # CRITICAL FIX: DP is now applied DURING training, not after
            history = self.model.fit(
                self.x_train, 
                self.y_train,
                epochs=epochs,
                batch_size=batch_size,
                verbose=0,
                validation_split=0.1
            )
            
            # Update step counter for privacy accounting
            self.total_steps += total_steps_this_round
            
            # Get final weights (already DP-protected if using DP-SGD)
            final_weights = self.model.get_weights()
            
            # Compute actual privacy spent using proper RDP accounting
            privacy_stats = {}
            if self.use_dp and self.dp_manager:
                privacy_report = self.dp_manager.get_privacy_report(
                    len(self.x_train), self.total_steps
                )
                
                privacy_stats = {
                    'dp_applied': True,
                    'dp_mechanism': 'DP-SGD with tensorflow-privacy',
                    'actual_epsilon': privacy_report['actual_epsilon'],
                    'actual_delta': privacy_report['actual_delta'],
                    'noise_multiplier': privacy_report['noise_multiplier'],
                    'l2_norm_clip': privacy_report['l2_norm_clip'],
                    'steps_this_round': total_steps_this_round,
                    'total_steps': self.total_steps,
                    'privacy_guarantee': privacy_report['privacy_guarantee'],
                    'privacy_level': privacy_report['privacy_level']
                }
                
                self.privacy_history.append(privacy_stats)
                
                print(f"[Client {self.client_id}] TRUE DP-SGD applied: "
                      f"ε={privacy_stats['actual_epsilon']:.3f}, "
                      f"noise_mult={privacy_stats['noise_multiplier']:.3f}")
            else:
                privacy_stats = {'dp_applied': False, 'reason': 'DP disabled'}
            
            # Store training statistics
            training_stats = {
                'loss': history.history['loss'][-1],
                'accuracy': history.history.get('accuracy', [0])[-1],
                'val_loss': history.history.get('val_loss', [0])[-1],
                'val_accuracy': history.history.get('val_accuracy', [0])[-1],
                'steps_this_round': total_steps_this_round
            }
            self.training_history.append(training_stats)
            
            return final_weights, len(self.x_train), privacy_stats
            
        except Exception as e:
            print(f"[Client {self.client_id}] Training error: {e}")
            return self.model.get_weights(), 0, {'dp_applied': False, 'error': str(e)}
    
    def get_privacy_report(self) -> dict:
        """Generate comprehensive privacy report"""
        if not self.use_dp or not self.dp_manager:
            return {'privacy_enabled': False}
        
        if self.x_train is None:
            return {'privacy_enabled': True, 'error': 'No data loaded'}
        
        # Get current privacy report
        privacy_report = self.dp_manager.get_privacy_report(len(self.x_train), self.total_steps)
        
        # Add client-specific information
        client_report = {
            'client_id': self.client_id,
            'privacy_enabled': True,
            'training_rounds': len(self.privacy_history),
            'data_samples': len(self.x_train),
            'total_steps': self.total_steps,
            **privacy_report
        }
        
        # Add performance metrics
        if self.training_history:
            latest_training = self.training_history[-1]
            client_report['performance_metrics'] = {
                'latest_accuracy': latest_training.get('accuracy', 0),
                'latest_val_accuracy': latest_training.get('val_accuracy', 0),
                'latest_loss': latest_training.get('loss', 0)
            }
        
        return client_report
    
    def get_privacy_spent(self):
        """Get actual privacy spent using proper accounting"""
        if self.use_dp and self.dp_manager and self.x_train is not None:
            epsilon, _ = self.dp_manager.compute_privacy_spent(len(self.x_train), self.total_steps)
            return epsilon
        return 0.0
    
    def privacy_budget_exhausted(self, threshold: float = 10.0) -> bool:
        """Check if privacy budget is exhausted"""
        if not self.use_dp or not self.dp_manager:
            return False
        return self.get_privacy_spent() >= threshold
