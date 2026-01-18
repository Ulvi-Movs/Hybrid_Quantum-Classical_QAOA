#!/usr/bin/env python
"""
Unified Interface for Running Binary Hybrid QAOA on Multiple Datasets.

This script provides a single interface to:
- Run counterfactual generation on multiple datasets
- Toggle between local simulation and real quantum hardware
- Generate multiple counterfactuals per sample
- Save all results, metrics, and visualizations
- Create comprehensive reports

Usage:
    python scripts/run_all_datasets.py --datasets iris wine --use-hardware --n-counterfactuals 3
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Literal
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from qioi.binary_hybrid_model import BinaryHybridQAOACounterfactualModel

# Import dataset loaders
from dataset_loaders import (
    load_moons_dataset,
    load_iris_dataset,
    load_diabetes_dataset,
    load_wine_dataset,
    load_breast_cancer_dataset,
    load_adult_dataset,
    load_german_credit_dataset,
    load_bank_marketing_dataset,
    load_credit_default_dataset,
    load_give_me_credit_dataset,
    load_lending_club_dataset
)

# Import enhanced result saver
from result_saver import ExperimentResultSaver


class UnifiedCounterfactualRunner:
    """Unified interface for running counterfactual generation on multiple datasets."""
    
    def __init__(self, use_hardware=False, quantum_token=None,
                 quantum_channel: Literal['ibm_cloud', 'ibm_quantum_platform'] = 'ibm_cloud',
                 quantum_url=None, quantum_instance=None,
                 n_counterfactuals=1, output_dir='results', visualizations_dir='visualizations'):
        """
        Initialize the unified runner.
        
        Args:
            use_hardware: Whether to use real quantum hardware
            quantum_token: IBM Quantum token (required if use_hardware=True)
            quantum_channel: IBM Quantum channel ('ibm_cloud' for production, 'ibm_quantum_platform' for test)
            quantum_url: Custom IBM Quantum URL (optional, for staging/test environments)
            quantum_instance: IBM Cloud CRN instance (optional, required for IBM Cloud staging)
            n_counterfactuals: Number of counterfactuals to generate per sample
            output_dir: Directory to save results
            visualizations_dir: Directory to save visualizations
        """
        self.use_hardware = use_hardware
        self.quantum_token = quantum_token
        self.quantum_channel = quantum_channel
        self.quantum_url = quantum_url
        self.quantum_instance = quantum_instance
        self.n_counterfactuals = n_counterfactuals
        self.output_dir = Path(output_dir)
        self.visualizations_dir = Path(visualizations_dir)
        
        
        
        # Results storage
        self.all_results = {}
        
        print("=" * 80)
        print("Unified Binary Hybrid QAOA Counterfactual Runner")
        print("=" * 80)
        print(f"Mode: {'Real Quantum Hardware' if use_hardware else 'Local Simulation'}")
        print(f"Counterfactuals per sample: {n_counterfactuals}")
        print(f"Output directory: {self.output_dir}")
        print(f"Visualizations directory: {self.visualizations_dir}")
        print("=" * 80)
    
    def run_dataset(self, dataset_name, n_samples=5):
        """
        Run counterfactual generation on a specific dataset.
        
        Args:
            dataset_name: Name of the dataset
            n_samples: Number of samples to generate counterfactuals for
        
        Returns:
            Dictionary with results
        """
        print(f"\n{'='*80}")
        print(f"Processing Dataset: {dataset_name.upper()}")
        print(f"{'='*80}")
        
        # Create experiment result saver and folder
        result_saver = ExperimentResultSaver(base_output_dir=str(self.output_dir))
        experiment_dir = result_saver.create_experiment_folder(dataset_name)
        
        # Load dataset
        dataset_loader = {
            'moons': load_moons_dataset,
            'iris': load_iris_dataset,
            'diabetes': load_diabetes_dataset,
            'wine': load_wine_dataset,
            'breast_cancer': load_breast_cancer_dataset,
            'adult': load_adult_dataset,
            'german_credit': load_german_credit_dataset,
            'bank_marketing': load_bank_marketing_dataset,
            'credit_default': load_credit_default_dataset,
            'give_me_credit': load_give_me_credit_dataset,
            'lending_club': load_lending_club_dataset
        }
        
        if dataset_name not in dataset_loader:
            print(f"Error: Unknown dataset '{dataset_name}'")
            print(f"Available datasets: {', '.join(dataset_loader.keys())}")
            return None
        
        print(f"Loading {dataset_name} dataset...")
        dataset_info = dataset_loader[dataset_name]()
        
        X_train = dataset_info['X_train']
        X_test = dataset_info['X_test']
        y_train = dataset_info['y_train']
        y_test = dataset_info['y_test']
        classifier = dataset_info['classifier']
        feature_names = dataset_info['feature_names']
        scaler = dataset_info.get('scaler')
        max_abs_value = dataset_info.get('max_abs_value', 1.0)
        
        # Get categorical info if available
        X_train_categorical = dataset_info.get('X_train_categorical', np.zeros((len(X_train), 0), dtype=int))
        X_test_categorical = dataset_info.get('X_test_categorical', np.zeros((len(X_test), 0), dtype=int))
        categorical_dims = dataset_info.get('categorical_dims', [])
        categorical_mappings = dataset_info.get('categorical_mappings', [])  # Get mappings for decoding
        
        print(f"Dataset loaded: {len(X_train)} train, {len(X_test)} test samples")
        print(f"Features: {X_train.shape[1]} continuous, {len(categorical_dims)} categorical")
        
        # Initialize model
        # Use HybridQAOACounterfactualModel for ALL datasets with same configuration
        # This ensures consistent, high-quality results across all datasets
        from qioi.hybrid_model import HybridQAOACounterfactualModel
        
        # Determine backend name based on hardware mode
        if self.use_hardware:
            # For real hardware, let the system auto-select an available backend
            # by not specifying backend_name (it will choose from available ones)
            backend_name = "test_heron" #"test_eagle2" #"ibm_torino"  # Will be auto-selected from available backends
        else:
            backend_name = 'aer_simulator'
        
        # model = HybridQAOACounterfactualModel(
        #     n_continuous_features=X_train.shape[1],
        #     categorical_features_dims=categorical_dims,
        #     n_qaoa_layers=2,
        #     optimizer='cobyla',
        #     max_iter=200,
        #     mixer_strength=1.0,
        #     cost_strength=1.0,
        #     classification_weight=1.5,  # Balanced weight: prioritize validity slightly over distance
        #     classifier=classifier,
        #     refine=True,  # Enable improved two-phase adaptive refinement
        #     use_real_hardware=self.use_hardware,
        #     quantum_url=self.quantum_url,
        #     quantum_token=self.quantum_token,
        #     backend_name=backend_name,
        #     quantum_channel=self.quantum_channel,  # type: ignore
        #     quantum_instance=self.quantum_instance
        # )
        # Note: NO constraints (use_std_constraint, use_boundary_constraint, use_density_constraint,
        # use_pareto_constraint all default to False) - this gives best performance
        # Model uses improved two-phase refinement with adaptive step size (Phase 1: validity search, Phase 2: proximity optimization)
        model = BinaryHybridQAOACounterfactualModel(
            n_continuous_features=X_train.shape[1],
            categorical_features_dims=categorical_dims,
            encoding_type='binary',
            n_qaoa_layers=2,
            optimizer='cobyla',
            max_iter=200,
            mixer_strength=1.0,
            cost_strength=1.0,
            classification_weight=1.5,  # Balanced weight: prioritize validity slightly over distance
            classifier=classifier,
            refine=True,  # Enable improved two-phase adaptive refinement
            use_real_hardware=self.use_hardware,
            quantum_token=self.quantum_token,
            backend_name=backend_name,
        )
        # Fit model
        print("Fitting model...")
        model.fit_classifier(X_train, X_train_categorical, y_train)
        
        # Select samples (MATCH NOTEBOOK: select from TRAINING set, both classes)
        class_0_indices = np.where(y_train == 0)[0][:n_samples]
        class_1_indices = np.where(y_train == 1)[0][:n_samples]
        selected_indices = np.concatenate([class_0_indices, class_1_indices])
        
        X_selected = X_train[selected_indices]
        X_selected_categorical = X_train_categorical[selected_indices] if len(X_train_categorical) > 0 else None
        y_selected = y_train[selected_indices]
        
        # Update n_samples to actual number selected
        n_samples = len(selected_indices)
        
        print(f"\nGenerating counterfactuals for {n_samples} samples...")
        
        # Prepare data structures for new CSV format
        factuals_data = []
        counterfactuals_data = []
        
        # Store results (keep for backward compatibility)
        results = {
            'dataset': dataset_name,
            'n_samples': n_samples,
            'n_counterfactuals': self.n_counterfactuals,
            'use_hardware': self.use_hardware,
            'timestamp': datetime.now().isoformat(),
            'experiment_dir': str(experiment_dir),
            'samples': []
        }
        
        # Generate counterfactuals
        for i in range(n_samples):
            factual_id = i  # Use loop index as factual_id
            print(f"\n{'='*80}")
            print(f"Sample {i+1}/{n_samples}")
            print(f"{'='*80}")
            
            x_continuous = X_selected[i]
            x_categorical = X_selected_categorical[i] if X_selected_categorical is not None else np.array([], dtype=int)
            
            # Original prediction
            if len(categorical_dims) > 0:
                x_full = np.concatenate([x_continuous, x_categorical])
            else:
                x_full = x_continuous
            
            pred_orig = classifier.predict([x_full])[0]
            prob_orig = classifier.predict_proba([x_full])[0]
            
            print(f"Original: Class {pred_orig}, Prob {prob_orig[pred_orig]:.4f}")
            
            # Add factual to factuals_data for CSV export
            factuals_data.append({
                'factual_id': factual_id,
                'original_index': int(selected_indices[i]),
                'continuous': x_continuous.tolist(),
                'categorical': x_categorical.tolist() if len(x_categorical) > 0 else [],
                'prediction': int(pred_orig),
                'probability': float(prob_orig[pred_orig])
            })
            
            # Generate multiple counterfactuals
            counterfactuals = []
            for cf_idx in range(self.n_counterfactuals):
                print(f"\nGenerating counterfactual {cf_idx+1}/{self.n_counterfactuals}...")
                
                # CRITICAL: Use target_class=None to automatically flip to opposite class
                # (matches test_moons_exact_notebook.py line 76)
                cf_continuous, cf_categorical = model.generate_counterfactual(
                    x_continuous, x_categorical, target_class=None
                )
                
                # Prediction for counterfactual
                if len(categorical_dims) > 0:
                    cf_full = np.concatenate([cf_continuous, cf_categorical])
                else:
                    cf_full = cf_continuous
                
                pred_cf = classifier.predict([cf_full])[0]
                prob_cf = classifier.predict_proba([cf_full])[0]
                
                is_valid = pred_cf != pred_orig
                distance = np.linalg.norm(x_continuous - cf_continuous)
                
                print(f"CF: Class {pred_cf}, Prob {prob_cf[pred_cf]:.4f}, Valid: {is_valid}, Distance: {distance:.4f}")
                
                # Add to counterfactuals list (for backward compatibility)
                counterfactuals.append({
                    'continuous': cf_continuous.tolist(),
                    'categorical': cf_categorical.tolist() if len(cf_categorical) > 0 else [],
                    'prediction': int(pred_cf),
                    'probability': float(prob_cf[pred_cf]),
                    'is_valid': bool(is_valid),
                    'distance': float(distance)
                })
                
                # Add to counterfactuals_data for CSV export
                counterfactuals_data.append({
                    'factual_id': factual_id,
                    'cf_index': cf_idx,
                    'continuous': cf_continuous.tolist(),
                    'categorical': cf_categorical.tolist() if len(cf_categorical) > 0 else [],
                    'prediction': int(pred_cf),
                    'probability': float(prob_cf[pred_cf]),
                    'is_valid': bool(is_valid),
                    'distance': float(distance)
                })
            
            # Store sample results
            results['samples'].append({
                'index': int(selected_indices[i]),
                'original': {
                    'continuous': x_continuous.tolist(),
                    'categorical': x_categorical.tolist() if len(x_categorical) > 0 else [],
                    'prediction': int(pred_orig),
                    'probability': float(prob_orig[pred_orig])
                },
                'counterfactuals': counterfactuals
            })
        
        # Calculate metrics
        results['metrics'] = self._calculate_metrics(results)
        
        # Save using new enhanced result saving system
        print(f"\n{'='*80}")
        print("Saving Results...")
        print(f"{'='*80}")
        # Create directories
        self.output_dir.mkdir(exist_ok=True)
        self.visualizations_dir.mkdir(exist_ok=True)
        result_saver.save_factuals(factuals_data, feature_names, categorical_mappings)
        result_saver.save_counterfactuals(counterfactuals_data, feature_names, categorical_mappings)
        result_saver.save_metrics(results['metrics'])
        result_saver.save_visualization(dataset_name, X_train, y_train,
                                       factuals_data, counterfactuals_data,
                                       self.use_hardware)
        
        # Print summary
        summary = result_saver.get_experiment_summary()
        print(f"\n✅ Experiment complete!")
        print(f"📁 Results saved to: {summary['experiment_dir']}")
        print(f"   - Factuals CSV: {summary['files']['factuals']}")
        print(f"   - Counterfactuals CSV: {summary['files']['counterfactuals']}")
        print(f"   - Metrics JSON: {summary['files']['metrics']}")
        print(f"   - Plots: {summary['files']['plots_dir']}")
        
        # Store in all results
        self.all_results[dataset_name] = results
        
        return results
    
    def _calculate_metrics(self, results):
        """Calculate aggregate metrics from results."""
        all_valid = []
        all_distances = []
        
        for sample in results['samples']:
            for cf in sample['counterfactuals']:
                all_valid.append(cf['is_valid'])
                all_distances.append(cf['distance'])
        
        validity = np.mean(all_valid) if all_valid else 0.0
        avg_distance = np.mean(all_distances) if all_distances else 0.0
        
        return {
            'validity': float(validity),
            'average_distance': float(avg_distance),
            'total_counterfactuals': len(all_valid),
            'successful_counterfactuals': int(sum(all_valid))
        }
    
    
    def create_summary_report(self):
        """Create a summary report of all results."""
        if not self.all_results:
            print("No results to summarize")
            return
        
        print("\n" + "="*80)
        print("SUMMARY REPORT")
        print("="*80)
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'use_hardware': self.use_hardware,
            'n_counterfactuals': self.n_counterfactuals,
            'datasets': {}
        }
        
        for dataset_name, results in self.all_results.items():
            metrics = results['metrics']
            summary['datasets'][dataset_name] = metrics
            
            print(f"\n{dataset_name.upper()}:")
            print(f"  Validity: {metrics['validity']:.1%}")
            print(f"  Average Distance: {metrics['average_distance']:.4f}")
            print(f"  Successful: {metrics['successful_counterfactuals']}/{metrics['total_counterfactuals']}")
        
        # Save summary
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = self.output_dir / f"summary_report_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\nSummary report saved to: {filename}")
        print("="*80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Run Binary Hybrid QAOA on multiple datasets')
    
    parser.add_argument('--datasets', nargs='+',
                       choices=['moons', 'iris', 'diabetes', 'wine', 'breast_cancer', 'adult',
                               'german_credit', 'bank_marketing', 'credit_default',
                               'give_me_credit', 'lending_club'],
                       default=['iris', 'wine'],
                       help='Datasets to run (default: iris wine)')
    
    parser.add_argument('--use-hardware', action='store_true',
                       help='Use real quantum hardware instead of simulation')
    
    parser.add_argument('--quantum-token', type=str,
                       help='IBM Quantum token (required if --use-hardware is set)')
    
    parser.add_argument('--quantum-channel', type=str, default='ibm_cloud',
                       choices=['ibm_cloud', 'ibm_quantum_platform'],
                       help='IBM Quantum channel: ibm_cloud (production), ibm_quantum_platform (test/staging)')
    
    parser.add_argument('--quantum-url', type=str,
                       help='Custom IBM Quantum URL (optional, for staging/test environments)')
    
    parser.add_argument('--quantum-instance', type=str,
                       help='IBM Cloud CRN instance (optional, required for IBM Cloud staging)')
    
    parser.add_argument('--n-counterfactuals', type=int, default=1,
                       help='Number of counterfactuals to generate per sample (default: 1)')
    
    parser.add_argument('--n-samples', type=int, default=5,
                       help='Number of samples to process per dataset (default: 5)')
    
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Directory to save results (default: results)')
    
    parser.add_argument('--visualizations-dir', type=str, default='visualizations',
                       help='Directory to save visualizations (default: visualizations)')
    
    args = parser.parse_args()
    
    # Validate
    if args.use_hardware and not args.quantum_token:
        parser.error("--quantum-token is required when --use-hardware is set")
    
    # Create runner
    runner = UnifiedCounterfactualRunner(
        use_hardware=args.use_hardware,
        quantum_token=args.quantum_token,
        quantum_channel=args.quantum_channel,  # type: ignore
        quantum_url=args.quantum_url,
        quantum_instance=args.quantum_instance,
        n_counterfactuals=args.n_counterfactuals,
        output_dir=args.output_dir,
        visualizations_dir=args.visualizations_dir
    )
    
    # Run on each dataset
    for dataset_name in args.datasets:
        try:
            runner.run_dataset(dataset_name, n_samples=args.n_samples)
        except Exception as e:
            print(f"\nError processing {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Create summary
    runner.create_summary_report()
    
    print("\n" + "="*80)
    print("ALL PROCESSING COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()

# Made with Bob