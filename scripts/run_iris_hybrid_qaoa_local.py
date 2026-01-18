#!/usr/bin/env python
"""
Iris Dataset with Binary Hybrid QAOA Counterfactual Model (Local Simulation).
The Iris dataset has 4 continuous features and 3 classes (converted to binary).
This is a good intermediate complexity dataset.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from qioi.binary_hybrid_model import BinaryHybridQAOACounterfactualModel


def load_iris_binary_dataset(test_size=0.3, random_state=42):
    """Load Iris dataset and convert to binary classification."""
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    
    # Convert to binary: class 0 (setosa) vs classes 1&2 (versicolor & virginica)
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
    """Run Binary Hybrid QAOA model on Iris dataset (local simulation)."""
    print("=" * 80)
    print("Iris Dataset - Binary Hybrid QAOA Counterfactual Model (Local Simulation)")
    print("=" * 80)
    
    print("\nDataset Information:")
    print("- 4 continuous features (sepal/petal length/width)")
    print("- Binary classification: Setosa (0) vs Others (1&2)")
    print("- Total samples: 150")
    print("- Using BinaryHybridQAOACounterfactualModel")
    print("- Running on LOCAL SIMULATOR")
    
    print("\nLoading Iris dataset...")
    X_train, X_test, y_train, y_test, scaler, feature_names, max_abs_value = load_iris_binary_dataset()
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Class distribution: {np.bincount(y_train)} (train), {np.bincount(y_test)} (test)")
    
    # Train classifier
    print("\nTraining Random Forest classifier...")
    classifier = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    classifier.fit(X_train, y_train)
    
    train_score = classifier.score(X_train, y_train)
    test_score = classifier.score(X_test, y_test)
    print(f"Classifier accuracy: train={train_score:.4f}, test={test_score:.4f}")
    
    # Initialize Binary Hybrid QAOA model
    print("\nInitializing Binary Hybrid QAOA model...")
    print("Parameters:")
    print("  - n_continuous_features: 4")
    print("  - categorical_features_dims: [] (no categorical)")
    print("  - n_qaoa_layers: 2")
    print("  - max_iter: 100")
    print("  - refine: True")
    
    hybrid_model = BinaryHybridQAOACounterfactualModel(
        n_continuous_features=4,
        categorical_features_dims=[],
        n_qaoa_layers=2,
        optimizer='cobyla',
        max_iter=100,
        mixer_strength=1.0,
        cost_strength=1.0,
        use_std_constraint=True,
        use_boundary_constraint=True,
        classifier=classifier,
        refine=True
    )
    
    # Fit the model
    print("\nFitting model...")
    X_train_categorical = np.zeros((len(X_train), 0), dtype=int)
    hybrid_model.fit_classifier(X_train, X_train_categorical, y_train)
    
    # Select test samples from class 1 (non-setosa)
    class_1_indices = np.where(y_test == 1)[0]
    n_samples = min(5, len(class_1_indices))
    test_indices = np.random.choice(class_1_indices, n_samples, replace=False)
    
    X_selected = X_test[test_indices]
    y_selected = y_test[test_indices]
    
    print(f"\nGenerating {n_samples} counterfactuals for non-setosa samples...")
    print("Target: Flip from class 1 (non-setosa) to class 0 (setosa)")
    
    X_counterfactual = []
    success_count = 0
    
    for i, x in enumerate(X_selected):
        print(f"\n{'='*80}")
        print(f"Sample {i+1}/{n_samples}")
        print(f"{'='*80}")
        
        pred_orig = classifier.predict([x])[0]
        prob_orig = classifier.predict_proba([x])[0]
        print(f"Original: Class {pred_orig}, Probability {prob_orig[pred_orig]:.4f}")
        
        print("Generating counterfactual...")
        x_categorical = np.array([], dtype=int)
        cf_continuous, cf_categorical = hybrid_model.generate_counterfactual(
            x, x_categorical, target_class=0
        )
        
        X_counterfactual.append(cf_continuous)
        
        pred_cf = classifier.predict([cf_continuous])[0]
        prob_cf = classifier.predict_proba([cf_continuous])[0]
        print(f"Counterfactual: Class {pred_cf}, Probability {prob_cf[pred_cf]:.4f}")
        
        if pred_cf != pred_orig:
            print("✓ SUCCESS: Class flipped!")
            success_count += 1
        else:
            print("✗ FAILED: Class not flipped")
        
        distance = np.linalg.norm(x - cf_continuous)
        print(f"L2 Distance: {distance:.4f}")
        
        print_feature_comparison(x, cf_continuous, feature_names, scaler, max_abs_value)
    
    X_counterfactual = np.array(X_counterfactual)
    
    # Evaluation
    print("\n" + "="*80)
    print("Overall Results:")
    print("="*80)
    
    validity = success_count / n_samples
    distances = [np.linalg.norm(X_selected[i] - X_counterfactual[i]) for i in range(n_samples)]
    avg_distance = np.mean(distances)
    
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
        print("✓ Excellent validity")
    elif validity >= 0.6:
        print("✓ Good validity")
    else:
        print("⚠ Fair validity")
    
    if avg_distance <= 0.5:
        print("✓ Excellent proximity")
    elif avg_distance <= 1.0:
        print("✓ Good proximity")
    else:
        print("⚠ Fair proximity")
    
    if avg_sparsity <= 2:
        print("✓ Excellent sparsity")
    elif avg_sparsity <= 3:
        print("✓ Good sparsity")
    else:
        print("⚠ Fair sparsity")
    
    # Visualization
    print("\nCreating visualization...")
    from sklearn.decomposition import PCA
    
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
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    ax.scatter(X_train_2d[y_train==0, 0], X_train_2d[y_train==0, 1], 
               c='lightblue', alpha=0.3, s=50, label='Setosa (train)')
    ax.scatter(X_train_2d[y_train==1, 0], X_train_2d[y_train==1, 1], 
               c='lightcoral', alpha=0.3, s=50, label='Non-Setosa (train)')
    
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
    ax.set_title('Iris Dataset: Binary Hybrid QAOA Counterfactuals', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('iris_hybrid_qaoa_local_counterfactuals.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'iris_hybrid_qaoa_local_counterfactuals.png'")
    
    print("\n" + "="*80)
    print("Done!")
    print("="*80)


if __name__ == "__main__":
    main()

# Made with Bob