#!/usr/bin/env python
"""
Wine dataset with Binary Hybrid QAOA Counterfactual Model (Local Simulation).
This uses the BinaryHybridQAOACounterfactualModel which is better suited for
datasets with more features than the basic QIOI model.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from qioi.binary_hybrid_model import BinaryHybridQAOACounterfactualModel


def load_wine_binary_dataset(test_size=0.3, random_state=42):
    """Load Wine dataset and convert to binary classification."""
    wine = load_wine()
    X = wine.data
    y = wine.target
    feature_names = wine.feature_names
    
    # Convert to binary: class 0 vs rest
    y_binary = (y == 0).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=test_size, random_state=random_state, stratify=y_binary
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Normalize to [-1, 1]
    max_abs_value = np.max(np.abs(X_train_scaled))
    X_train_scaled = X_train_scaled / max_abs_value
    X_test_scaled = X_test_scaled / max_abs_value
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names, max_abs_value


def print_feature_comparison(x_original, x_counterfactual, feature_names, scaler, max_abs_value):
    """Print feature comparison."""
    print("\nFeature Comparison:")
    print("-" * 80)
    print(f"{'Feature':<30} {'Original':>15} {'Counterfactual':>15} {'Change':>15}")
    print("-" * 80)
    
    for i, feature_name in enumerate(feature_names):
        orig_val = x_original[i] * max_abs_value * scaler.scale_[i] + scaler.mean_[i]
        cf_val = x_counterfactual[i] * max_abs_value * scaler.scale_[i] + scaler.mean_[i]
        change = cf_val - orig_val
        print(f"{feature_name:<30} {orig_val:>15.2f} {cf_val:>15.2f} {change:>+15.2f}")
    print("-" * 80)


def main():
    """Run Binary Hybrid QAOA model on Wine dataset (local simulation)."""
    print("=" * 80)
    print("Wine Dataset - Binary Hybrid QAOA Counterfactual Model (Local Simulation)")
    print("=" * 80)
    
    print("\nDataset Information:")
    print("- 13 continuous features (chemical properties)")
    print("- Binary classification: Class 0 vs Classes 1&2")
    print("- Using BinaryHybridQAOACounterfactualModel (better for complex datasets)")
    print("- Running on LOCAL SIMULATOR (not real quantum hardware)")
    
    print("\nLoading Wine dataset...")
    X_train, X_test, y_train, y_test, scaler, feature_names, max_abs_value = load_wine_binary_dataset()
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Class distribution: {np.bincount(y_train)} (train), {np.bincount(y_test)} (test)")
    
    # Train classifier
    print("\nTraining Random Forest classifier...")
    classifier = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    classifier.fit(X_train, y_train)
    
    train_score = classifier.score(X_train, y_train)
    test_score = classifier.score(X_test, y_test)
    print(f"Classifier accuracy: train={train_score:.4f}, test={test_score:.4f}")
    
    # Initialize Binary Hybrid QAOA model
    print("\nInitializing Binary Hybrid QAOA model...")
    print("Parameters:")
    print("  - n_continuous_features: 13 (all features are continuous)")
    print("  - categorical_features_dims: [] (no categorical features)")
    print("  - n_qaoa_layers: 2")
    print("  - max_iter: 100")
    print("  - refine: True (local search refinement enabled)")
    
    hybrid_model = BinaryHybridQAOACounterfactualModel(
        n_continuous_features=13,
        categorical_features_dims=[],  # No categorical features in Wine dataset
        n_qaoa_layers=2,
        optimizer='cobyla',
        max_iter=100,
        mixer_strength=1.0,
        cost_strength=1.0,
        use_std_constraint=True,
        use_boundary_constraint=True,
        classifier=classifier,
        refine=True  # Enable local search refinement
    )
    
    # Fit the model (compute statistics)
    print("\nFitting model (computing data statistics)...")
    # For BinaryHybridQAOACounterfactualModel, we need to pass continuous and categorical separately
    # Since all features are continuous, categorical is empty
    X_train_categorical = np.zeros((len(X_train), 0), dtype=int)
    hybrid_model.fit_classifier(X_train, X_train_categorical, y_train)
    
    # Select test samples from class 1
    class_1_indices = np.where(y_test == 1)[0]
    n_samples = min(5, len(class_1_indices))
    test_indices = np.random.choice(class_1_indices, n_samples, replace=False)
    
    X_selected = X_test[test_indices]
    y_selected = y_test[test_indices]
    
    print(f"\nGenerating {n_samples} counterfactuals for class 1 samples...")
    print("Target: Flip from class 1 to class 0")
    
    X_counterfactual = []
    success_count = 0
    
    for i, x in enumerate(X_selected):
        print(f"\n{'='*80}")
        print(f"Sample {i+1}/{n_samples}")
        print(f"{'='*80}")
        
        # Get original prediction
        pred_orig = classifier.predict([x])[0]
        prob_orig = classifier.predict_proba([x])[0]
        print(f"Original: Class {pred_orig}, Probability {prob_orig[pred_orig]:.4f}")
        
        # Generate counterfactual
        print("Generating counterfactual...")
        # For BinaryHybridQAOACounterfactualModel, pass continuous and empty categorical
        x_categorical = np.array([], dtype=int)
        cf_continuous, cf_categorical = hybrid_model.generate_counterfactual(
            x, x_categorical, target_class=0
        )
        
        X_counterfactual.append(cf_continuous)
        
        # Get counterfactual prediction
        pred_cf = classifier.predict([cf_continuous])[0]
        prob_cf = classifier.predict_proba([cf_continuous])[0]
        print(f"Counterfactual: Class {pred_cf}, Probability {prob_cf[pred_cf]:.4f}")
        
        # Check success
        if pred_cf != pred_orig:
            print("✓ SUCCESS: Class flipped!")
            success_count += 1
        else:
            print("✗ FAILED: Class not flipped")
        
        # Calculate distance
        distance = np.linalg.norm(x - cf_continuous)
        print(f"L2 Distance: {distance:.4f}")
        
        # Print feature comparison
        print_feature_comparison(x, cf_continuous, feature_names, scaler, max_abs_value)
    
    X_counterfactual = np.array(X_counterfactual)
    
    # Evaluation
    print("\n" + "="*80)
    print("Overall Results:")
    print("="*80)
    
    validity = success_count / n_samples
    distances = [np.linalg.norm(X_selected[i] - X_counterfactual[i]) for i in range(n_samples)]
    avg_distance = np.mean(distances)
    
    # Calculate sparsity (number of features changed)
    sparsity_values = []
    for i in range(n_samples):
        changed = np.sum(np.abs(X_selected[i] - X_counterfactual[i]) > 0.01)
        sparsity_values.append(changed)
    avg_sparsity = np.mean(sparsity_values)
    
    print(f"\nValidity: {validity:.1%} ({success_count}/{n_samples} successful)")
    print(f"Average Distance: {avg_distance:.4f}")
    print(f"Average Sparsity: {avg_sparsity:.1f} features changed")
    
    # Interpretation
    print("\nInterpretation:")
    if validity >= 0.8:
        print("✓ Excellent validity - most counterfactuals successfully flip the class")
    elif validity >= 0.6:
        print("✓ Good validity - majority of counterfactuals flip the class")
    elif validity >= 0.4:
        print("⚠ Fair validity - some counterfactuals flip the class")
    else:
        print("✗ Poor validity - few counterfactuals flip the class")
    
    if avg_distance <= 1.0:
        print("✓ Excellent proximity - counterfactuals are very close to originals")
    elif avg_distance <= 2.0:
        print("✓ Good proximity - counterfactuals are reasonably close")
    else:
        print("⚠ Fair proximity - counterfactuals require larger changes")
    
    if avg_sparsity <= 5:
        print("✓ Excellent sparsity - few features need to change")
    elif avg_sparsity <= 8:
        print("✓ Good sparsity - moderate number of features change")
    else:
        print("⚠ Fair sparsity - many features need to change")
    
    # Visualization
    print("\nCreating visualization...")
    from sklearn.decomposition import PCA
    
    # PCA for visualization
    all_data = np.vstack([X_train, X_test, X_selected, X_counterfactual])
    pca = PCA(n_components=2)
    all_data_2d = pca.fit_transform(all_data)
    
    n_train = len(X_train)
    n_test = len(X_test)
    n_selected = len(X_selected)
    
    X_train_2d = all_data_2d[:n_train]
    X_test_2d = all_data_2d[n_train:n_train+n_test]
    X_selected_2d = all_data_2d[n_train+n_test:n_train+n_test+n_selected]
    X_counterfactual_2d = all_data_2d[n_train+n_test+n_selected:]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Plot training data
    ax.scatter(X_train_2d[y_train==0, 0], X_train_2d[y_train==0, 1], 
               c='lightblue', alpha=0.3, s=50, label='Class 0 (train)')
    ax.scatter(X_train_2d[y_train==1, 0], X_train_2d[y_train==1, 1], 
               c='lightcoral', alpha=0.3, s=50, label='Class 1 (train)')
    
    # Plot counterfactuals
    for i in range(len(X_selected_2d)):
        pred_orig = classifier.predict([X_selected[i]])[0]
        pred_cf = classifier.predict([X_counterfactual[i]])[0]
        is_valid = pred_cf != pred_orig
        
        cf_color = 'green' if is_valid else 'orange'
        cf_label = 'Valid CF' if is_valid and i == 0 else 'Invalid CF' if not is_valid and i == 0 else ''
        
        ax.scatter(X_selected_2d[i, 0], X_selected_2d[i, 1], 
                  c='red', s=200, marker='o', edgecolors='black', linewidths=2,
                  label='Original' if i == 0 else '', zorder=5)
        ax.scatter(X_counterfactual_2d[i, 0], X_counterfactual_2d[i, 1], 
                  c=cf_color, s=200, marker='*', edgecolors='black', linewidths=2,
                  label=cf_label, zorder=5)
        ax.arrow(X_selected_2d[i, 0], X_selected_2d[i, 1],
                X_counterfactual_2d[i, 0] - X_selected_2d[i, 0],
                X_counterfactual_2d[i, 1] - X_selected_2d[i, 1],
                head_width=0.1, head_length=0.1, fc='gray', ec='gray', alpha=0.5, zorder=4)
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    ax.set_title('Wine Dataset: Binary Hybrid QAOA Counterfactuals (Local Simulation)', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('wine_hybrid_qaoa_local_counterfactuals.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'wine_hybrid_qaoa_local_counterfactuals.png'")
    
    print("\n" + "="*80)
    print("Done!")
    print("="*80)
    print("\nNote: This used LOCAL SIMULATION. For real quantum hardware,")
    print("see examples/adult_dataset_binary_hybrid_qaoa_real_hardware.py")


if __name__ == "__main__":
    main()

# Made with Bob