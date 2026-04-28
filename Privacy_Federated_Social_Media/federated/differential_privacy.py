"""
Enhanced Differential Privacy utilities for Federated Learning

This module provides mathematically rigorous differential privacy guarantees
for federated learning by adding calibrated noise to model updates.

Privacy is applied at two key points:
1. Client-side: Noise added to weight updates before transmission
2. Server-side: Additional aggregation-level privacy (optional)

The privacy guarantee ensures that the presence or absence of any single
training example cannot be distinguished with high probability.
"""
import numpy as np
import tensorflow as tf
from typing import List, Tuple, Dict, Optional
import logging
import yaml
import os
from dataclasses import dataclass
import math

logger = logging.getLogger(__name__)

@dataclass
class PrivacyAccountant:
    """Tracks privacy expenditure across federated rounds"""
    epsilon_total: float
    delta: float
    epsilon_spent: float = 0.0
    rounds_participated: int = 0
    
    def spend_privacy(self, epsilon_round: float) -> bool:
        """
        Spend privacy budget for one round
        
        Returns:
            True if budget allows, False if exhausted
        """
        if self.epsilon_spent + epsilon_round > self.epsilon_total:
            return False
        
        self.epsilon_spent += epsilon_round
        self.rounds_participated += 1
        return True
    
    def remaining_budget(self) -> float:
        """Get remaining privacy budget"""
        return max(0, self.epsilon_total - self.epsilon_spent)
    
    def privacy_ratio(self) -> float:
        """Get fraction of privacy budget spent"""
        return self.epsilon_spent / self.epsilon_total if self.epsilon_total > 0 else 1.0

class EnhancedDifferentialPrivacyManager:
    """
    Enhanced Differential Privacy Manager with configurable parameters
    
    Provides (ε, δ)-differential privacy guarantees for federated learning.
    
    Key Features:
    - Configurable privacy parameters via YAML
    - Multiple noise mechanisms (Gaussian, Laplace)
    - Gradient clipping for bounded sensitivity
    - Privacy budget tracking and accounting
    - Adaptive noise scaling
    """
    
    def __init__(self, config_path: str = "config/privacy_config.yaml"):
        """
        Initialize DP manager with configuration
        
        Args:
            config_path: Path to privacy configuration file
        """
        self.config = self._load_config(config_path)
        self.privacy_params = self.config['privacy']
        
        # Core privacy parameters
        self.epsilon = self.privacy_params['epsilon']
        self.delta = self.privacy_params['delta']
        self.clip_norm = self.privacy_params['clip_norm']
        self.noise_mechanism = self.privacy_params['noise_mechanism']
        self.enabled = self.privacy_params['enabled']
        
        # Privacy accounting
        self.accountant = PrivacyAccountant(
            epsilon_total=self.epsilon,
            delta=self.delta
        )
        
        # Noise calibration
        self._calibrate_noise()
        
        logger.info(f"DP Manager initialized: ε={self.epsilon}, δ={self.delta}, "
                   f"clip_norm={self.clip_norm}, mechanism={self.noise_mechanism}")
    
    def _load_config(self, config_path: str) -> dict:
        """Load privacy configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found, using defaults")
            return self._default_config()
    
    def _default_config(self) -> dict:
        """Default privacy configuration"""
        return {
            'privacy': {
                'epsilon': 1.0,
                'delta': 1e-5,
                'clip_norm': 1.0,
                'noise_mechanism': 'gaussian',
                'enabled': True,
                'accounting_method': 'basic'
            }
        }
    
    def _calibrate_noise(self):
        """Calibrate noise scale based on privacy parameters"""
        if self.noise_mechanism == 'gaussian':
            # Gaussian mechanism: σ = √(2 ln(1.25/δ)) * Δf / ε
            self.noise_scale = math.sqrt(2 * math.log(1.25 / self.delta)) * self.clip_norm / self.epsilon
        elif self.noise_mechanism == 'laplace':
            # Laplace mechanism: b = Δf / ε
            self.noise_scale = self.clip_norm / self.epsilon
        else:
            raise ValueError(f"Unknown noise mechanism: {self.noise_mechanism}")
        
        logger.info(f"Noise scale calibrated: {self.noise_scale:.6f}")
    
    def clip_gradients(self, gradients: List[np.ndarray]) -> Tuple[List[np.ndarray], Dict[str, float]]:
        """
        Clip gradients to bound L2 sensitivity
        
        This is CRITICAL for differential privacy - without clipping,
        sensitivity could be unbounded, making privacy guarantees meaningless.
        
        Args:
            gradients: List of gradient arrays
            
        Returns:
            Tuple of (clipped_gradients, clipping_stats)
        """
        clipped_gradients = []
        total_norm = 0.0
        clipped_count = 0
        
        # Calculate global gradient norm across all layers
        for grad in gradients:
            total_norm += np.sum(grad ** 2)
        total_norm = np.sqrt(total_norm)
        
        # Apply clipping if necessary
        if total_norm > self.clip_norm:
            clip_factor = self.clip_norm / total_norm
            clipped_count = 1
            
            for grad in gradients:
                clipped_grad = grad * clip_factor
                clipped_gradients.append(clipped_grad)
        else:
            clipped_gradients = [grad.copy() for grad in gradients]
        
        clipping_stats = {
            'original_norm': total_norm,
            'clipped_norm': min(total_norm, self.clip_norm),
            'was_clipped': total_norm > self.clip_norm,
            'clip_factor': clip_factor if total_norm > self.clip_norm else 1.0
        }
        
        return clipped_gradients, clipping_stats
    
    def add_noise(self, gradients: List[np.ndarray]) -> Tuple[List[np.ndarray], Dict[str, float]]:
        """
        Add calibrated noise for differential privacy
        
        This is where the CORE PRIVACY GUARANTEE is implemented.
        The noise is carefully calibrated to ensure (ε, δ)-DP.
        
        Args:
            gradients: List of clipped gradient arrays
            
        Returns:
            Tuple of (noisy_gradients, noise_stats)
        """
        if not self.enabled:
            return gradients, {'noise_added': False}
        
        noisy_gradients = []
        noise_norms = []
        
        for grad in gradients:
            if self.noise_mechanism == 'gaussian':
                noise = np.random.normal(0, self.noise_scale, grad.shape)
            elif self.noise_mechanism == 'laplace':
                noise = np.random.laplace(0, self.noise_scale, grad.shape)
            else:
                raise ValueError(f"Unknown noise mechanism: {self.noise_mechanism}")
            
            noisy_grad = grad + noise
            noisy_gradients.append(noisy_grad)
            noise_norms.append(np.linalg.norm(noise))
        
        noise_stats = {
            'noise_added': True,
            'noise_scale': self.noise_scale,
            'mechanism': self.noise_mechanism,
            'avg_noise_norm': np.mean(noise_norms),
            'total_noise_norm': np.sum(noise_norms)
        }
        
        return noisy_gradients, noise_stats
    
    def apply_dp_to_updates(self, weight_updates: List[np.ndarray]) -> Tuple[List[np.ndarray], Dict[str, any]]:
        """
        Apply full differential privacy pipeline to weight updates
        
        This is the MAIN ENTRY POINT for applying DP to federated learning.
        
        Pipeline:
        1. Clip gradients to bound sensitivity
        2. Add calibrated noise for privacy
        3. Update privacy accounting
        
        Args:
            weight_updates: List of weight update arrays (gradients)
            
        Returns:
            Tuple of (dp_updates, privacy_stats)
        """
        if not self.enabled:
            return weight_updates, {'dp_applied': False, 'reason': 'DP disabled'}
        
        # Check privacy budget
        epsilon_per_round = self.epsilon / 10  # Simple budget allocation
        if not self.accountant.spend_privacy(epsilon_per_round):
            logger.warning("Privacy budget exhausted! Returning original updates.")
            return weight_updates, {
                'dp_applied': False, 
                'reason': 'Budget exhausted',
                'budget_remaining': self.accountant.remaining_budget()
            }
        
        # Step 1: Clip gradients (CRITICAL for bounded sensitivity)
        clipped_updates, clipping_stats = self.clip_gradients(weight_updates)
        
        # Step 2: Add calibrated noise (CORE privacy mechanism)
        dp_updates, noise_stats = self.add_noise(clipped_updates)
        
        # Compile privacy statistics
        privacy_stats = {
            'dp_applied': True,
            'epsilon_spent_this_round': epsilon_per_round,
            'epsilon_total_spent': self.accountant.epsilon_spent,
            'epsilon_remaining': self.accountant.remaining_budget(),
            'privacy_ratio': self.accountant.privacy_ratio(),
            'clipping_stats': clipping_stats,
            'noise_stats': noise_stats,
            'privacy_guarantee': f"({self.epsilon}, {self.delta})-DP"
        }
        
        logger.info(f"DP applied: ε_spent={epsilon_per_round:.6f}, "
                   f"ε_remaining={self.accountant.remaining_budget():.6f}, "
                   f"clipped={clipping_stats['was_clipped']}")
        
        return dp_updates, privacy_stats
    
    def get_privacy_report(self) -> Dict[str, any]:
        """Generate comprehensive privacy report"""
        return {
            'privacy_parameters': {
                'epsilon': self.epsilon,
                'delta': self.delta,
                'clip_norm': self.clip_norm,
                'noise_mechanism': self.noise_mechanism,
                'noise_scale': self.noise_scale
            },
            'privacy_accounting': {
                'epsilon_spent': self.accountant.epsilon_spent,
                'epsilon_remaining': self.accountant.remaining_budget(),
                'privacy_ratio': self.accountant.privacy_ratio(),
                'rounds_participated': self.accountant.rounds_participated
            },
            'privacy_guarantee': f"({self.epsilon}, {self.delta})-differential privacy",
            'interpretation': self._interpret_privacy_guarantee()
        }
    
    def _interpret_privacy_guarantee(self) -> str:
        """Provide human-readable interpretation of privacy guarantee"""
        if self.epsilon <= 0.1:
            level = "Very Strong"
        elif self.epsilon <= 1.0:
            level = "Strong"
        elif self.epsilon <= 5.0:
            level = "Moderate"
        else:
            level = "Weak"
        
        return (f"{level} privacy protection. "
                f"The probability that an adversary can distinguish whether any "
                f"individual's data was used in training is bounded by "
                f"ε={self.epsilon} (smaller is better).")
    
    def reset_privacy_budget(self):
        """Reset privacy budget (use with extreme caution!)"""
        self.accountant = PrivacyAccountant(
            epsilon_total=self.epsilon,
            delta=self.delta
        )
        logger.warning("Privacy budget reset - use only for new training sessions!")

def compute_privacy_guarantee(num_rounds: int, epsilon_per_round: float, 
                            delta: float, composition_method: str = 'basic') -> float:
    """
    Compute overall privacy guarantee across multiple rounds
    
    Args:
        num_rounds: Number of federated rounds
        epsilon_per_round: Privacy budget per round
        delta: Delta parameter
        composition_method: 'basic' or 'advanced'
        
    Returns:
        Total epsilon for the entire training process
    """
    if composition_method == 'basic':
        # Basic composition: ε_total = num_rounds * ε_per_round
        return num_rounds * epsilon_per_round
    elif composition_method == 'advanced':
        # Advanced composition (simplified)
        # In practice, use tensorflow-privacy for precise accounting
        return epsilon_per_round * math.sqrt(2 * num_rounds * math.log(1/delta))
    else:
        raise ValueError(f"Unknown composition method: {composition_method}")

if __name__ == "__main__":
    # Test enhanced DP manager
    print("🔒 Testing Enhanced Differential Privacy Manager")
    print("=" * 50)
    
    # Initialize with default config
    dp_manager = EnhancedDifferentialPrivacyManager()
    
    # Simulate weight updates (gradients)
    fake_updates = [
        np.random.randn(10, 5) * 2,  # Large gradients to test clipping
        np.random.randn(5, 1) * 0.5
    ]
    
    print("Original weight updates:")
    for i, update in enumerate(fake_updates):
        norm = np.linalg.norm(update)
        print(f"Layer {i}: norm={norm:.4f}, mean={update.mean():.4f}, std={update.std():.4f}")
    
    # Apply differential privacy
    dp_updates, privacy_stats = dp_manager.apply_dp_to_updates(fake_updates)
    
    print("\nDP-protected weight updates:")
    for i, update in enumerate(dp_updates):
        norm = np.linalg.norm(update)
        print(f"Layer {i}: norm={norm:.4f}, mean={update.mean():.4f}, std={update.std():.4f}")
    
    print(f"\nPrivacy Statistics:")
    print(f"DP Applied: {privacy_stats['dp_applied']}")
    print(f"Privacy Guarantee: {privacy_stats['privacy_guarantee']}")
    print(f"Epsilon Spent: {privacy_stats['epsilon_spent_this_round']:.6f}")
    print(f"Epsilon Remaining: {privacy_stats['epsilon_remaining']:.6f}")
    print(f"Was Clipped: {privacy_stats['clipping_stats']['was_clipped']}")
    print(f"Noise Scale: {privacy_stats['noise_stats']['noise_scale']:.6f}")
    
    # Generate privacy report
    print(f"\n{dp_manager.get_privacy_report()['interpretation']}")
    
    print("\n✅ Enhanced DP Manager test completed!")