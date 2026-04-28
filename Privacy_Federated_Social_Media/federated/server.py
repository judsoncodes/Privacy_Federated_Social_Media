import numpy as np
from models.model import create_model
import logging
import json
import os
from typing import List, Tuple, Dict, Any
from datetime import datetime

logger = logging.getLogger(__name__)

class FederatedServer:
    """
    Enhanced Federated Server compatible with TRUE DP-SGD clients
    
    COMPATIBILITY FIXES:
    1. Handles weights that are already DP-protected (no additional noise needed)
    2. Proper privacy reporting for DP-SGD mechanism
    3. Tracks actual epsilon values from RDP accounting
    4. Compatible with tensorflow-privacy privacy guarantees
    """
    
    def __init__(self, vocab_size=5000, max_length=80, num_classes=3):
        self.global_model = create_model(vocab_size, max_length, num_classes=num_classes)
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.num_classes = num_classes
        self.max_length = max_length
        self.round_number = 0
        
        # Privacy tracking for DP-SGD
        self.client_privacy_reports = {}  # Store full privacy reports
        self.privacy_audit_log = []       # Detailed privacy audit trail
        
        # Performance tracking
        self.round_performance = []       # Track performance per round
        self.aggregation_stats = []       # Track aggregation statistics
        
        print(f"[Server] Initialized for TRUE DP-SGD federated learning")

    def get_global_weights(self):
        """Returns current global model weights."""
        return self.global_model.get_weights()

    def aggregate_weights(self, client_updates: List[Tuple]) -> Dict[str, Any]:
        """
        Aggregate DP-SGD protected weights from clients
        
        IMPORTANT: Weights received are already DP-protected by DP-SGD.
        No additional noise is needed at the server level.
        
        Args:
            client_updates: List of tuples containing:
                - weights: Already DP-protected weights from DP-SGD
                - num_samples: Number of training samples
                - client_id: Client identifier  
                - privacy_stats: Privacy statistics from TRUE DP-SGD
        """
        self.round_number += 1
        print(f"[Server] Round {self.round_number}: Aggregating TRUE DP-SGD protected "
              f"weights from {len(client_updates)} clients...")
        
        if not client_updates:
            return {'success': False, 'reason': 'No client updates received'}
        
        # Separate components
        weights_list = []
        sample_counts = []
        client_privacy_reports = {}
        
        for update in client_updates:
            if len(update) >= 4:  # New format with privacy stats
                weights, num_samples, client_id, privacy_stats = update[:4]
                weights_list.append(weights)
                sample_counts.append(num_samples)
                
                # Store privacy report from DP-SGD
                if privacy_stats.get('dp_applied', False):
                    self.client_privacy_reports[client_id] = {
                        'actual_epsilon': privacy_stats.get('actual_epsilon', 0),
                        'actual_delta': privacy_stats.get('actual_delta', 0),
                        'noise_multiplier': privacy_stats.get('noise_multiplier', 0),
                        'l2_norm_clip': privacy_stats.get('l2_norm_clip', 0),
                        'total_steps': privacy_stats.get('total_steps', 0),
                        'privacy_guarantee': privacy_stats.get('privacy_guarantee', 'Unknown'),
                        'privacy_level': privacy_stats.get('privacy_level', 'Unknown'),
                        'dp_mechanism': privacy_stats.get('dp_mechanism', 'DP-SGD'),
                        'last_updated': datetime.now().isoformat()
                    }
                    client_privacy_reports[client_id] = privacy_stats
            else:
                # Backward compatibility
                weights, num_samples = update[:2]
                weights_list.append(weights)
                sample_counts.append(num_samples)
        
        # Perform standard federated averaging
        # NOTE: No additional noise needed - weights are already DP-protected
        total_samples = sum(sample_counts)
        avg_weights = [np.zeros_like(w) for w in weights_list[0]]
        
        for weights, num_samples in zip(weights_list, sample_counts):
            weight_ratio = num_samples / total_samples
            for i, layer_weight in enumerate(weights):
                avg_weights[i] += layer_weight * weight_ratio
        
        # Update global model with DP-protected aggregated weights
        self.global_model.set_weights(avg_weights)
        
        # Compile aggregation statistics
        aggregation_stats = {
            'round_number': self.round_number,
            'num_clients': len(client_updates),
            'total_samples': total_samples,
            'avg_samples_per_client': total_samples / len(client_updates),
            'dp_protected_clients': len(client_privacy_reports),
            'timestamp': datetime.now().isoformat()
        }
        
        # Privacy analysis for DP-SGD
        privacy_analysis = self._analyze_dp_sgd_privacy(client_privacy_reports)
        
        # Store round statistics
        self.aggregation_stats.append(aggregation_stats)
        
        # Log privacy audit information
        privacy_audit_entry = {
            'round': self.round_number,
            'timestamp': datetime.now().isoformat(),
            'clients_participated': list(client_privacy_reports.keys()),
            'privacy_reports': dict(self.client_privacy_reports),
            'privacy_analysis': privacy_analysis,
            'dp_mechanism': 'DP-SGD with tensorflow-privacy'
        }
        self.privacy_audit_log.append(privacy_audit_entry)
        
        # Print DP-SGD privacy status
        if client_privacy_reports:
            print(f"[Server] TRUE DP-SGD Privacy Status:")
            print(f"  - Clients with DP-SGD protection: {len(client_privacy_reports)}")
            print(f"  - Average epsilon spent: {privacy_analysis.get('avg_epsilon_spent', 0):.3f}")
            print(f"  - Privacy mechanism: {privacy_analysis.get('dp_mechanism', 'DP-SGD')}")
            
            # Show individual client privacy status
            for client_id, report in self.client_privacy_reports.items():
                epsilon = report.get('actual_epsilon', 0)
                level = report.get('privacy_level', 'Unknown')
                print(f"  - Client {client_id}: ε={epsilon:.3f} ({level})")
        
        print("[Server] Global model updated with DP-SGD protected aggregation.")
        
        return {
            'success': True,
            'aggregation_stats': aggregation_stats,
            'privacy_analysis': privacy_analysis,
            'round_number': self.round_number
        }
    
    def _analyze_dp_sgd_privacy(self, client_privacy_reports: Dict[str, Dict]) -> Dict[str, Any]:
        """Analyze DP-SGD privacy impact across clients"""
        if not client_privacy_reports:
            return {'dp_protected': False}
        
        # Extract DP-SGD metrics
        epsilon_values = []
        noise_multipliers = []
        privacy_levels = []
        
        for client_id, stats in client_privacy_reports.items():
            if stats.get('dp_applied', False):
                epsilon_values.append(stats.get('actual_epsilon', 0))
                noise_multipliers.append(stats.get('noise_multiplier', 0))
                privacy_levels.append(stats.get('privacy_level', 'Unknown'))
        
        if not epsilon_values:
            return {'dp_protected': False}
        
        analysis = {
            'dp_protected': True,
            'dp_mechanism': 'DP-SGD with tensorflow-privacy',
            'total_dp_clients': len(epsilon_values),
            'avg_epsilon_spent': np.mean(epsilon_values),
            'max_epsilon_spent': np.max(epsilon_values),
            'min_epsilon_spent': np.min(epsilon_values),
            'avg_noise_multiplier': np.mean(noise_multipliers),
            'privacy_levels': privacy_levels,
            'overall_privacy_level': self._determine_overall_privacy_level(epsilon_values)
        }
        
        return analysis
    
    def _determine_overall_privacy_level(self, epsilon_values: List[float]) -> str:
        """Determine overall privacy level based on epsilon values"""
        max_epsilon = max(epsilon_values) if epsilon_values else 0
        
        if max_epsilon <= 1.0:
            return "Strong Privacy"
        elif max_epsilon <= 3.0:
            return "Moderate Privacy"
        elif max_epsilon <= 10.0:
            return "Weak Privacy"
        else:
            return "Very Weak Privacy"

    def save_model(self, path):
        """Save model with comprehensive DP-SGD privacy audit"""
        # Save the model
        self.global_model.save(path)
        print(f"[Server] Global model saved to {path}")
        
        # Save comprehensive DP-SGD privacy audit
        privacy_log_path = path.replace('.keras', '_dp_sgd_privacy_audit.json')
        privacy_audit = {
            'model_path': path,
            'training_completed': datetime.now().isoformat(),
            'total_rounds': self.round_number,
            'dp_mechanism': 'DP-SGD with tensorflow-privacy',
            'client_privacy_reports': self.client_privacy_reports,
            'privacy_audit_log': self.privacy_audit_log,
            'aggregation_statistics': self.aggregation_stats,
            'privacy_guarantee_summary': self._generate_dp_sgd_privacy_summary()
        }
        
        with open(privacy_log_path, 'w') as f:
            json.dump(privacy_audit, f, indent=2)
        print(f"[Server] DP-SGD privacy audit saved to {privacy_log_path}")
        
        # Save human-readable privacy report
        report_path = path.replace('.keras', '_dp_sgd_privacy_report.txt')
        with open(report_path, 'w') as f:
            f.write(self.get_privacy_report())
        print(f"[Server] DP-SGD privacy report saved to {report_path}")
    
    def _generate_dp_sgd_privacy_summary(self) -> Dict[str, Any]:
        """Generate summary of DP-SGD privacy guarantees"""
        if not self.client_privacy_reports:
            return {'dp_applied': False}
        
        epsilon_values = [r.get('actual_epsilon', 0) for r in self.client_privacy_reports.values()]
        noise_multipliers = [r.get('noise_multiplier', 0) for r in self.client_privacy_reports.values()]
        
        return {
            'dp_applied': True,
            'total_clients': len(self.client_privacy_reports),
            'dp_mechanism': 'DP-SGD with tensorflow-privacy',
            'epsilon_statistics': {
                'min': min(epsilon_values) if epsilon_values else 0,
                'max': max(epsilon_values) if epsilon_values else 0,
                'avg': np.mean(epsilon_values) if epsilon_values else 0
            },
            'noise_multiplier_statistics': {
                'min': min(noise_multipliers) if noise_multipliers else 0,
                'max': max(noise_multipliers) if noise_multipliers else 0,
                'avg': np.mean(noise_multipliers) if noise_multipliers else 0
            },
            'overall_privacy_level': self._determine_overall_privacy_level(epsilon_values),
            'privacy_interpretation': self._interpret_dp_sgd_privacy(np.mean(epsilon_values) if epsilon_values else 0)
        }
    
    def _interpret_dp_sgd_privacy(self, avg_epsilon: float) -> str:
        """Provide interpretation of DP-SGD privacy level"""
        if avg_epsilon <= 1.0:
            return "Strong Privacy: DP-SGD provides excellent protection against inference attacks"
        elif avg_epsilon <= 3.0:
            return "Moderate Privacy: DP-SGD provides good protection with reasonable utility"
        elif avg_epsilon <= 10.0:
            return "Weak Privacy: DP-SGD provides limited protection, consider reducing epsilon"
        else:
            return "Very Weak Privacy: DP-SGD provides minimal protection, significantly reduce epsilon"
    
    def get_round_statistics(self) -> Dict[str, Any]:
        """Get round statistics including privacy analysis"""
        if not self.aggregation_stats:
            return {'privacy_protected': False}
        
        latest_stats = self.aggregation_stats[-1]
        privacy_summary = self._generate_dp_sgd_privacy_summary()
        
        return {
            'privacy_protected': bool(self.client_privacy_reports),
            'round_number': self.round_number,
            'latest_aggregation': latest_stats,
            'privacy_summary': privacy_summary,
            'total_clients': len(self.client_privacy_reports),
            'dp_mechanism': 'DP-SGD with tensorflow-privacy'
        }

    def get_privacy_report(self) -> str:
        """Generate comprehensive DP-SGD privacy report"""
        if not self.client_privacy_reports:
            return "No DP-SGD privacy information available."
        
        report = []
        report.append("=" * 70)
        report.append("FEDERATED LEARNING WITH DP-SGD PRIVACY REPORT")
        report.append("=" * 70)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Training Rounds: {self.round_number}")
        report.append(f"Total Clients: {len(self.client_privacy_reports)}")
        report.append("")
        
        # DP-SGD privacy summary
        summary = self._generate_dp_sgd_privacy_summary()
        report.append("DP-SGD PRIVACY GUARANTEE SUMMARY:")
        report.append(f"  Mechanism: {summary.get('dp_mechanism', 'Unknown')}")
        report.append(f"  Average Epsilon: {summary.get('epsilon_statistics', {}).get('avg', 0):.3f}")
        report.append(f"  Privacy Level: {summary.get('overall_privacy_level', 'Unknown')}")
        report.append("")
        
        # Per-client DP-SGD status
        report.append("CLIENT DP-SGD PRIVACY STATUS:")
        report.append("-" * 50)
        for client_id, privacy_report in self.client_privacy_reports.items():
            epsilon = privacy_report.get('actual_epsilon', 0)
            level = privacy_report.get('privacy_level', 'Unknown')
            noise_mult = privacy_report.get('noise_multiplier', 0)
            steps = privacy_report.get('total_steps', 0)
            
            report.append(f"  Client {client_id}:")
            report.append(f"    Actual Epsilon: {epsilon:.3f}")
            report.append(f"    Privacy Level: {level}")
            report.append(f"    Noise Multiplier: {noise_mult:.3f}")
            report.append(f"    Training Steps: {steps}")
            report.append("")
        
        # DP-SGD interpretation
        report.append("DP-SGD PRIVACY INTERPRETATION:")
        report.append("-" * 35)
        report.append("DP-SGD provides mathematically rigorous differential privacy by:")
        report.append("• Adding calibrated noise during each gradient step")
        report.append("• Clipping per-sample gradients to bound sensitivity")
        report.append("• Using proper RDP privacy accounting")
        report.append("• Ensuring (ε, δ)-differential privacy guarantees")
        report.append("")
        
        # Recommendations
        avg_epsilon = summary.get('epsilon_statistics', {}).get('avg', 0)
        report.append("RECOMMENDATIONS:")
        report.append("-" * 20)
        if avg_epsilon <= 3.0:
            report.append("✅ DP-SGD privacy parameters are well-configured")
        elif avg_epsilon <= 10.0:
            report.append("⚠️  Consider reducing target epsilon for stronger privacy")
        else:
            report.append("❌ Privacy protection is weak - significantly reduce target epsilon")
        
        report.append("")
        report.append("=" * 70)
        
        return "\n".join(report)
