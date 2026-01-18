#!/usr/bin/env python
"""
Binary Hybrid QAOA Counterfactual Generation on Moons Dataset (Local Simulation).

This script demonstrates counterfactual generation using the Binary Hybrid QAOA model
on the synthetic Moons dataset with local quantum simulation.

Dataset: Moons (2 continuous features)
Complexity: Easy
Model: BinaryHybridQAOACounterfactualModel
Hardware: Local Simulation (Qiskit Aer)

Usage:
    python scripts/run_moons_hybrid_qaoa_local.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA

from qioi.binary_hybrid_model import BinaryHybridQAOACounterfactualModel


def main():
    """Main execution function."""
    print("="*80)
    print("Binary Hybrid QAOA Counterfactual Generation - Moons Dataset")
    print("="*80)
    print("Mode: Local Simulation")
    print("Dataset: Moons (2 continuous features)")
    print("="*80)
    
    # ========================================
    # 1. Load and Prepare Dataset
    # ========================================
    print("\n1. Loading Moons dataset...")
    
    # Generate synthetic moons data
    X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]} continuous")
    print(f"Classes: {len(np.unique(y_train))}")
    
    # ========================================
    # 2. Train Classifier
    # ========================================
    print("\n2. Training Random Forest classifier...")
    
    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(X_train, y_train)
    
    train_accuracy = classifier.score(X_train, y_train)
    test_accuracy = classifier.score(X_test, y_test)
    
    print(f"Training accuracy: {train_accuracy:.3f}")
    print(f"Test accuracy: {test_accuracy:.3f}")
    
    # ========================================
    # 3. Initialize Binary Hybrid QAOA Model
    # ========================================
    print("\n3. Initializing Binary Hybrid QAOA model...")
    
    model = BinaryHybridQAOACounterfactualModel(
        n_continuous_features=X_train.shape[1],
        categorical_features_dims=[],  # No categorical features
        n_qaoa_layers=2,
        optimizer='cobyla',
        max_iter=100,
        use_std_constraint=True,
        use_boundary_constraint=True,
        classifier=classifier,
        refine=True,
        use_real_hardware=False  # Local simulation
    )
    
    print("Model initialized with:")
    print(f"  - QAOA layers: 2")
    print(f"  - Optimizer: COBYLA")
    print(f"  - Max iterations: 100")
    print(f"  - Constraints: STD + Boundary")
    print(f"  - Classical refinement: Enabled")
    
    # ========================================
    # 4. Fit Model
    # ========================================
    print("\n4. Fitting model to training data...")
    
    # No categorical features for Moons
    X_train_categorical = np.zeros((len(X_train), 0), dtype=int)
    
    model.fit_classifier(X_train, X_train_categorical, y_train)
    print("Model fitted successfully")
    
    # ========================================
    # 5. Generate Counterfactuals
    # ========================================
    print("\n5. Generating counterfactuals...")
    
    # Select samples from class 1 to flip to class 0
    class_1_indices = np.where(y_test == 1)[0]
    n_samples = min(5, len(class_1_indices))
    test_indices = np.random.choice(class_1_indices, n_samples, replace=False)
    
    X_selected = X_test[test_indices]
    y_selected = y_test[test_indices]
    
    print(f"Selected {n_samples} samples from class 1")
    
    # Store results
    results = {
        'originals': [],
        'counterfactuals': [],
        'predictions_orig': [],
        'predictions_cf': [],
        'distances': [],
        'valid': []
    }
    
    for i in range(n_samples):
        print(f"\n{'='*80}")
        print(f"Sample {i+1}/{n_samples}")
        print(f"{'='*80}")
        
        x_continuous = X_selected[i]
        x_categorical = np.array([], dtype=int)  # No categorical features
        
        # Original prediction
        pred_orig = classifier.predict([x_continuous])[0]
        prob_orig = classifier.predict_proba([x_continuous])[0]
        
        print(f"Original:")
        print(f"  Features: {x_continuous}")
        print(f"  Prediction: Class {pred_orig}")
        print(f"  Probability: {prob_orig[pred_orig]:.4f}")
        
        # Generate counterfactual
        print("\nGenerating counterfactual...")
        cf_continuous, cf_categorical = model.generate_counterfactual(
            x_continuous, x_categorical, target_class=0
        )
        
        # Counterfactual prediction
        pred_cf = classifier.predict([cf_continuous])[0]
        prob_cf = classifier.predict_proba([cf_continuous])[0]
        
        print(f"\nCounterfactual:")
        print(f"  Features: {cf_continuous}")
        print(f"  Prediction: Class {pred_cf}")
        print(f"  Probability: {prob_cf[pred_cf]:.4f}")
        
        # Calculate metrics
        distance = np.linalg.norm(x_continuous - cf_continuous)
        is_valid = pred_cf != pred_orig
        
        print(f"\nMetrics:")
        print(f"  Distance (L2): {distance:.4f}")
        print(f"  Valid (flipped class): {is_valid}")
        
        # Feature changes
        print(f"\nFeature Changes:")
        feature_names = ['Feature 1', 'Feature 2']
        for j, name in enumerate(feature_names):
            change = cf_continuous[j] - x_continuous[j]
            print(f"  {name}: {x_continuous[j]:.4f} -> {cf_continuous[j]:.4f} (Δ={change:+.4f})")
        
        # Store results
        results['originals'].append(x_continuous)
        results['counterfactuals'].append(cf_continuous)
        results['predictions_orig'].append(pred_orig)
        results['predictions_cf'].append(pred_cf)
        results['distances'].append(distance)
        results['valid'].append(is_valid)
    
    # ========================================
    # 6. Summary Statistics
    # ========================================
    print(f"\n{'='*80}")
    print("SUMMARY STATISTICS")
    print(f"{'='*80}")
    
    validity = np.mean(results['valid'])
    avg_distance = np.mean(results['distances'])
    
    print(f"Validity (% flipped): {validity:.1%}")
    print(f"Average Distance: {avg_distance:.4f}")
    print(f"Successful counterfactuals: {sum(results['valid'])}/{n_samples}")
    
    # ========================================
    # 7. Visualization
    # ========================================
    print(f"\n{'='*80}")
    print("Creating visualization...")
    print(f"{'='*80}")
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Plot training data
    ax.scatter(X_train[y_train==0, 0], X_train[y_train==0, 1],
               c='lightblue', alpha=0.3, s=50, label='Class 0 (train)')
    ax.scatter(X_train[y_train==1, 0], X_train[y_train==1, 1],
               c='lightcoral', alpha=0.3, s=50, label='Class 1 (train)')
    
    # Plot originals and counterfactuals
    for i in range(n_samples):
        orig = results['originals'][i]
        cf = results['counterfactuals'][i]
        is_valid = results['valid'][i]
        
        # Original
        ax.scatter(orig[0], orig[1], c='red', s=200, marker='o',
                  edgecolors='black', linewidths=2,
                  label='Original' if i == 0 else '', zorder=5)
        
        # Counterfactual
        cf_color = 'green' if is_valid else 'orange'
        cf_label = 'Valid CF' if is_valid and i == 0 else 'Invalid CF' if not is_valid and i == 0 else ''
        ax.scatter(cf[0], cf[1], c=cf_color, s=150, marker='*',
                  edgecolors='black', linewidths=1.5,
                  label=cf_label, zorder=5, alpha=0.7)
        
        # Arrow
        ax.arrow(orig[0], orig[1], cf[0] - orig[0], cf[1] - orig[1],
                head_width=0.1, head_length=0.1, fc='gray', ec='gray',
                alpha=0.3, zorder=4)
    
    ax.set_xlabel('Feature 1 (standardized)', fontsize=12)
    ax.set_ylabel('Feature 2 (standardized)', fontsize=12)
    ax.set_title('Moons Dataset: Binary Hybrid QAOA Counterfactuals (Local Simulation)',
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('moons_hybrid_qaoa_counterfactuals.png', dpi=300, bbox_inches='tight')
    print("Visualization saved as 'moons_hybrid_qaoa_counterfactuals.png'")
    
    plt.show()
    
    print(f"\n{'='*80}")
    print("PROCESSING COMPLETE!")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

# Made with Bob