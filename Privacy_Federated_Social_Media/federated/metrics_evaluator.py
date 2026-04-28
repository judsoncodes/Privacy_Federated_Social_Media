"""
Enhanced Metrics Evaluation for Federated Learning with DP-SGD

This module provides comprehensive evaluation metrics and visualization
for federated learning systems while preserving DP-SGD privacy guarantees.
"""

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from typing import Dict, List, Tuple, Any
from datetime import datetime

class FederatedMetricsEvaluator:
    """
    Comprehensive metrics evaluation for federated learning
    
    Features:
    - Accuracy, Precision, Recall, F1-score
    - Round-by-round tracking
    - Visualization generation
    - Privacy-aware evaluation
    """
    
    def __init__(self, test_data_path: str = "data/test_data.npz", 
                 output_dir: str = "evaluation_results"):
        self.test_data_path = test_data_path
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Load test data
        self.x_test = None
        self.y_test = None
        self._load_test_data()
        
        # Metrics tracking
        self.round_metrics = []
        self.round_losses = []
        self.round_accuracies = []
        
        print(f"[MetricsEvaluator] Initialized with test set: {len(self.y_test) if self.y_test is not None else 0} samples")
    
    def _load_test_data(self):
        """Load test data for evaluation"""
        try:
            with np.load(self.test_data_path) as data:
                # FIXED: Use correct key names (X, y instead of x, y)
                self.x_test = data['X']
                self.y_test = data['y']
            print(f"[MetricsEvaluator] Loaded test data: {len(self.x_test)} samples")
        except (FileNotFoundError, KeyError) as e:
            print(f"[MetricsEvaluator] Test data issue: {e}")
            print("[MetricsEvaluator] Creating synthetic test data...")
            self._create_synthetic_test_data()
    
    def _create_synthetic_test_data(self):
        """Create synthetic test data if none exists"""
        # Create synthetic test data
        np.random.seed(42)
        self.x_test = np.random.randint(1, 1000, (500, 50))  # 500 samples, 50 tokens
        self.y_test = np.random.randint(0, 2, (500,))  # Binary sentiment
        
        # Save synthetic test data
        os.makedirs(os.path.dirname(self.test_data_path), exist_ok=True)
        np.savez(self.test_data_path, x=self.x_test, y=self.y_test)
        print(f"[MetricsEvaluator] Created synthetic test data: {len(self.x_test)} samples")
    
    def evaluate_model(self, model: tf.keras.Model, round_num: int) -> Dict[str, float]:
        """
        Evaluate model and compute comprehensive metrics
        
        Args:
            model: Trained federated model
            round_num: Current federated round number
            
        Returns:
            Dictionary containing all metrics
        """
        if self.x_test is None or self.y_test is None:
            print("[MetricsEvaluator] No test data available")
            return {}
        
        try:
            # Get predictions
            y_pred_proba = model.predict(self.x_test, verbose=0)
            y_pred = (y_pred_proba > 0.5).astype(int).flatten()
            
            # Compute loss
            loss = model.evaluate(self.x_test, self.y_test, verbose=0)
            if isinstance(loss, list):
                loss_value = loss[0]  # First element is loss
                accuracy_from_eval = loss[1] if len(loss) > 1 else None
            else:
                loss_value = loss
                accuracy_from_eval = None
            
            # Compute detailed metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='binary', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='binary', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='binary', zero_division=0)
            
            # Compute confusion matrix
            cm = confusion_matrix(self.y_test, y_pred)
            
            metrics = {
                'round': round_num,
                'loss': float(loss_value),
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'confusion_matrix': cm.tolist(),
                'timestamp': datetime.now().isoformat(),
                'test_samples': len(self.y_test)
            }
            
            # Store metrics
            self.round_metrics.append(metrics)
            self.round_losses.append(loss_value)
            self.round_accuracies.append(accuracy)
            
            print(f"[MetricsEvaluator] Round {round_num} Metrics:")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  Loss: {loss_value:.4f}")
            
            return metrics
            
        except Exception as e:
            print(f"[MetricsEvaluator] Error evaluating model: {e}")
            return {'round': round_num, 'error': str(e)}
    
    def generate_visualizations(self, save_plots: bool = True) -> Dict[str, str]:
        """
        Generate comprehensive visualizations
        
        Args:
            save_plots: Whether to save plots as PNG files
            
        Returns:
            Dictionary with paths to generated plots
        """
        if not self.round_metrics:
            print("[MetricsEvaluator] No metrics data available for visualization")
            return {}
        
        plot_paths = {}
        
        try:
            # Set up the plotting style
            plt.style.use('default')
            sns.set_palette("husl")
            
            # 1. Accuracy vs Rounds
            plt.figure(figsize=(10, 6))
            rounds = [m['round'] for m in self.round_metrics if 'accuracy' in m]
            accuracies = [m['accuracy'] for m in self.round_metrics if 'accuracy' in m]
            
            plt.plot(rounds, accuracies, 'b-o', linewidth=2, markersize=8, label='Accuracy')
            plt.xlabel('Federated Round', fontsize=12)
            plt.ylabel('Accuracy', fontsize=12)
            plt.title('Federated Learning: Accuracy vs Rounds\n(with DP-SGD Privacy Protection)', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            if save_plots:
                accuracy_path = os.path.join(self.output_dir, 'accuracy_vs_rounds.png')
                plt.savefig(accuracy_path, dpi=300, bbox_inches='tight')
                plot_paths['accuracy'] = accuracy_path
                print(f"[MetricsEvaluator] Saved accuracy plot: {accuracy_path}")
            
            plt.close()
            
            # 2. Loss vs Rounds
            plt.figure(figsize=(10, 6))
            losses = [m['loss'] for m in self.round_metrics if 'loss' in m]
            
            plt.plot(rounds, losses, 'r-o', linewidth=2, markersize=8, label='Loss')
            plt.xlabel('Federated Round', fontsize=12)
            plt.ylabel('Loss', fontsize=12)
            plt.title('Federated Learning: Loss vs Rounds\n(with DP-SGD Privacy Protection)', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            if save_plots:
                loss_path = os.path.join(self.output_dir, 'loss_vs_rounds.png')
                plt.savefig(loss_path, dpi=300, bbox_inches='tight')
                plot_paths['loss'] = loss_path
                print(f"[MetricsEvaluator] Saved loss plot: {loss_path}")
            
            plt.close()
            
            # 3. All Metrics Combined
            plt.figure(figsize=(12, 8))
            
            precisions = [m['precision'] for m in self.round_metrics if 'precision' in m]
            recalls = [m['recall'] for m in self.round_metrics if 'recall' in m]
            f1_scores = [m['f1_score'] for m in self.round_metrics if 'f1_score' in m]
            
            plt.plot(rounds, accuracies, 'b-o', linewidth=2, label='Accuracy')
            plt.plot(rounds, precisions, 'g-s', linewidth=2, label='Precision')
            plt.plot(rounds, recalls, 'orange', marker='^', linewidth=2, label='Recall')
            plt.plot(rounds, f1_scores, 'purple', marker='d', linewidth=2, label='F1-Score')
            
            plt.xlabel('Federated Round', fontsize=12)
            plt.ylabel('Metric Value', fontsize=12)
            plt.title('Federated Learning: All Metrics vs Rounds\n(with DP-SGD Privacy Protection)', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.ylim(0, 1)
            
            if save_plots:
                all_metrics_path = os.path.join(self.output_dir, 'all_metrics_vs_rounds.png')
                plt.savefig(all_metrics_path, dpi=300, bbox_inches='tight')
                plot_paths['all_metrics'] = all_metrics_path
                print(f"[MetricsEvaluator] Saved all metrics plot: {all_metrics_path}")
            
            plt.close()
            
            # 4. Final Confusion Matrix
            if self.round_metrics and 'confusion_matrix' in self.round_metrics[-1]:
                plt.figure(figsize=(8, 6))
                cm = np.array(self.round_metrics[-1]['confusion_matrix'])
                
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=['Negative', 'Positive'],
                           yticklabels=['Negative', 'Positive'])
                plt.xlabel('Predicted', fontsize=12)
                plt.ylabel('Actual', fontsize=12)
                plt.title(f'Confusion Matrix - Final Round ({rounds[-1]})\n(DP-SGD Protected Model)', fontsize=14)
                
                if save_plots:
                    cm_path = os.path.join(self.output_dir, 'confusion_matrix_final.png')
                    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
                    plot_paths['confusion_matrix'] = cm_path
                    print(f"[MetricsEvaluator] Saved confusion matrix: {cm_path}")
                
                plt.close()
            
            return plot_paths
            
        except Exception as e:
            print(f"[MetricsEvaluator] Error generating visualizations: {e}")
            return {}
    
    def save_metrics_report(self, privacy_info: Dict[str, Any] = None) -> str:
        """
        Save comprehensive metrics report
        
        Args:
            privacy_info: Privacy information from DP-SGD
            
        Returns:
            Path to saved report
        """
        report_path = os.path.join(self.output_dir, 'federated_metrics_report.json')
        
        report = {
            'evaluation_summary': {
                'total_rounds': len(self.round_metrics),
                'test_samples': len(self.y_test) if self.y_test is not None else 0,
                'evaluation_timestamp': datetime.now().isoformat()
            },
            'round_by_round_metrics': self.round_metrics,
            'privacy_information': privacy_info or {},
            'final_performance': self._get_final_performance_summary()
        }
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"[MetricsEvaluator] Saved metrics report: {report_path}")
        return report_path
    
    def _get_final_performance_summary(self) -> Dict[str, Any]:
        """Get summary of final performance"""
        if not self.round_metrics:
            return {}
        
        final_metrics = self.round_metrics[-1]
        
        # Calculate improvement from first to last round
        if len(self.round_metrics) > 1:
            first_metrics = self.round_metrics[0]
            improvement = {
                'accuracy_improvement': final_metrics.get('accuracy', 0) - first_metrics.get('accuracy', 0),
                'loss_improvement': first_metrics.get('loss', 0) - final_metrics.get('loss', 0),  # Lower is better
                'f1_improvement': final_metrics.get('f1_score', 0) - first_metrics.get('f1_score', 0)
            }
        else:
            improvement = {}
        
        return {
            'final_round': final_metrics.get('round', 0),
            'final_accuracy': final_metrics.get('accuracy', 0),
            'final_precision': final_metrics.get('precision', 0),
            'final_recall': final_metrics.get('recall', 0),
            'final_f1_score': final_metrics.get('f1_score', 0),
            'final_loss': final_metrics.get('loss', 0),
            'improvement_metrics': improvement
        }
    
    def get_metrics_summary(self) -> str:
        """Get human-readable metrics summary"""
        if not self.round_metrics:
            return "No metrics available"
        
        final = self._get_final_performance_summary()
        
        summary = []
        summary.append("=" * 60)
        summary.append("FEDERATED LEARNING METRICS SUMMARY")
        summary.append("=" * 60)
        summary.append(f"Total Rounds: {final.get('final_round', 0)}")
        summary.append(f"Test Samples: {len(self.y_test) if self.y_test is not None else 0}")
        summary.append("")
        summary.append("FINAL PERFORMANCE:")
        summary.append(f"  Accuracy:  {final.get('final_accuracy', 0):.4f}")
        summary.append(f"  Precision: {final.get('final_precision', 0):.4f}")
        summary.append(f"  Recall:    {final.get('final_recall', 0):.4f}")
        summary.append(f"  F1-Score:  {final.get('final_f1_score', 0):.4f}")
        summary.append(f"  Loss:      {final.get('final_loss', 0):.4f}")
        
        if final.get('improvement_metrics'):
            imp = final['improvement_metrics']
            summary.append("")
            summary.append("IMPROVEMENT (First → Final Round):")
            summary.append(f"  Accuracy:  {imp.get('accuracy_improvement', 0):+.4f}")
            summary.append(f"  Loss:      {imp.get('loss_improvement', 0):+.4f}")
            summary.append(f"  F1-Score:  {imp.get('f1_improvement', 0):+.4f}")
        
        summary.append("")
        summary.append("=" * 60)
        
        return "\n".join(summary)

def evaluate_federated_model(model_path: str, test_data_path: str = "data/test_data.npz") -> Dict[str, Any]:
    """
    Standalone function to evaluate a saved federated model
    
    Args:
        model_path: Path to saved model
        test_data_path: Path to test data
        
    Returns:
        Evaluation results
    """
    try:
        # Load model
        model = tf.keras.models.load_model(model_path)
        
        # Create evaluator
        evaluator = FederatedMetricsEvaluator(test_data_path)
        
        # Evaluate
        metrics = evaluator.evaluate_model(model, round_num=0)
        
        return {
            'success': True,
            'metrics': metrics,
            'model_path': model_path
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'model_path': model_path
        }

if __name__ == "__main__":
    # Test the metrics evaluator
    print("🧪 Testing Federated Metrics Evaluator")
    print("=" * 50)
    
    evaluator = FederatedMetricsEvaluator()
    
    # Test with a dummy model (if available)
    try:
        from models.model import create_model
        test_model = create_model(vocab_size=5000, max_length=50)
        
        # Simulate evaluation for multiple rounds
        for round_num in range(1, 4):
            metrics = evaluator.evaluate_model(test_model, round_num)
            print(f"Round {round_num} completed")
        
        # Generate visualizations
        plot_paths = evaluator.generate_visualizations()
        print(f"Generated {len(plot_paths)} plots")
        
        # Save report
        report_path = evaluator.save_metrics_report()
        print(f"Report saved: {report_path}")
        
        # Print summary
        print("\n" + evaluator.get_metrics_summary())
        
    except Exception as e:
        print(f"Test failed: {e}")