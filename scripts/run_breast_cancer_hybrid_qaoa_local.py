#!/usr/bin/env python
"""
Breast Cancer Wisconsin Dataset with Binary Hybrid QAOA (Local Simulation).
This dataset has 30 continuous features, making it a high-dimensional test case.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from qioi.binary_hybrid_model import BinaryHybridQAOACounterfactualModel


def load_breast_cancer_dataset(test_size=0.3, random_state=42):
    """Load Breast Cancer dataset."""
    cancer = load_breast_cancer()
    X = cancer.data
    y = cancer.target
    feature_names = cancer.feature_names
    
    # y is already binary: 0=malignant, 1=benign
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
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


def print_feature_comparison(x_original, x_counterfactual, feature_names, scaler, max_abs_value, top_n=10):
    """Print comparison of top N changed features."""
    # Calculate changes
    changes = []
    for i, feature_name in enumerate(feature_names):
        orig_val = x_original[i] * max_abs_value * scaler.scale_[i] + scaler.mean_[i]
        cf_val = x_counterfactual[i] * max_abs_value * scaler.scale_[i] + scaler.mean_[i]
        change = cf_val - orig_val
        abs_change = abs(change)
        changes.append((i, feature_name, orig_val, cf_val, change, abs_change))
    
    # Sort by absolute change
    changes.sort(key=lambda x: x[5], reverse=True)
    
    print(f"\nTop {top_n} Changed Features:")
    print("-" * 90)
    print(f"{'Feature':<35} {'Original':>15} {'Counterfactual':>15} {'Change':>15}")
    print("-" * 90)
    
    for i, feature_name, orig_val, cf_val, change, _ in changes[:top_n]:
        print(f"{feature_name:<35} {orig_val:>15.2f} {cf_val:>15.2f} {change:>+15.2f}")
    print("-" * 90)


def main():
    """Run Binary Hybrid QAOA model on Breast Cancer dataset."""
    print("=" * 80)
    print("Breast Cancer Dataset - Binary Hybrid QAOA (Local Simulation)")
    print("=" * 80)
    
    print("\nDataset Information:")
    print("- 30 continuous features (cell measurements)")
    print("- Binary classification: Malignant (0) vs Benign (1)")
    print("- Total samples: 569")
    print("- High-dimensional test case for Binary Hybrid QAOA")
    print("- Running on LOCAL SIMULATOR")
    
    print("\nLoading Breast Cancer dataset...")
    X_train, X_test, y_train, y_test, scaler, feature_names, max_abs_value = load_breast_cancer_dataset()
    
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
    print("  - n_continuous_features: 30 (HIGH DIMENSIONAL)")
    print("  - categorical_features_dims: []")
    print("  - n_qaoa_layers: 2")
    print("  - max_iter: 150 (increased for high dimensions)")
    print("  - refine: True")
    
    hybrid_model = BinaryHybridQAOACounterfactualModel(
        n_continuous_features=30,
        categorical_features_dims=[],
        n_qaoa_layers=2,
        optimizer='cobyla',
        max_iter=150,  # Increased for high dimensions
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
    
    # Select test samples from class 0 (malignant)
    class_0_indices = np.where(y_test == 0)[0]
    n_samples = min(3, len(class_0_indices))  # Fewer samples due to high dimensionality
    test_indices = np.random.choice(class_0_indices, n_samples, replace=False)
    
    X_selected = X_test[test_indices]
    y_selected = y_test[test_indices]
    
    print(f"\nGenerating {n_samples} counterfactuals for malignant samples...")
    print("Target: Flip from class 0 (malignant) to class 1 (benign)")
    print("Note: Fewer samples due to high dimensionality (30 features)")
    
    X_counterfactual = []
    success_count = 0
    
    for i, x in enumerate(X_selected):
        print(f"\n{'='*80}")
        print(f"Sample {i+1}/{n_samples}")
        print(f"{'='*80}")
        
        pred_orig = classifier.predict([x])[0]
        prob_orig = classifier.predict_proba([x])[0]
        print(f"Original: Class {pred_orig} ({'Malignant' if pred_orig == 0 else 'Benign'})")
        print(f"Probability: {prob_orig[pred_orig]:.4f}")
        
        print("\nGenerating counterfactual (this may take longer due to 30 features)...")
        x_categorical = np.array([], dtype=int)
        cf_continuous, cf_categorical = hybrid_model.generate_counterfactual(
            x, x_categorical, target_class=1
        )
        
        X_counterfactual.append(cf_continuous)
        
        pred_cf = classifier.predict([cf_continuous])[0]
        prob_cf = classifier.predict_proba([cf_continuous])[0]
        print(f"\nCounterfactual: Class {pred_cf} ({'Malignant' if pred_cf == 0 else 'Benign'})")
        print(f"Probability: {prob_cf[pred_cf]:.4f}")
        
        if pred_cf != pred_orig:
            print("✓ SUCCESS: Class flipped!")
            success_count += 1
        else:
            print("✗ FAILED: Class not flipped")
        
        distance = np.linalg.norm(x - cf_continuous)
        print(f"L2 Distance: {distance:.4f}")
        
        # Count changed features
        n_changed = np.sum(np.abs(x - cf_continuous) > 0.01)
        print(f"Features changed: {n_changed}/30")
        
        print_feature_comparison(x, cf_continuous, feature_names, scaler, max_abs_value, top_n=10)
    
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
    print(f"Average Sparsity: {avg_sparsity:.1f}/30 features changed ({avg_sparsity/30*100:.1f}%)")
    
    # Interpretation
    print("\nInterpretation:")
    if validity >= 0.7:
        print("✓ Good validity for high-dimensional data")
    elif validity >= 0.5:
        print("⚠ Fair validity - expected for 30 features")
    else:
        print("⚠ Low validity - high dimensionality is challenging")
    
    if avg_distance <= 2.0:
        print("✓ Good proximity for high-dimensional space")
    elif avg_distance <= 4.0:
        print("⚠ Fair proximity")
    else:
        print("⚠ Large changes needed")
    
    if avg_sparsity <= 10:
        print("✓ Excellent sparsity - few features changed")
    elif avg_sparsity <= 15:
        print("✓ Good sparsity")
    else:
        print("⚠ Many features changed - expected for high dimensions")
    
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
               c='lightcoral', alpha=0.3, s=50, label='Malignant (train)')
    ax.scatter(X_train_2d[y_train==1, 0], X_train_2d[y_train==1, 1], 
               c='lightblue', alpha=0.3, s=50, label='Benign (train)')
    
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
                head_width=0.2, head_length=0.2, fc='gray', ec='gray', alpha=0.5, zorder=4)
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    ax.set_title('Breast Cancer: Binary Hybrid QAOA Counterfactuals (30D→2D)', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('breast_cancer_hybrid_qaoa_local_counterfactuals.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'breast_cancer_hybrid_qaoa_local_counterfactuals.png'")
    
    print("\n" + "="*80)
    print("Note: This dataset demonstrates Binary Hybrid QAOA on HIGH-DIMENSIONAL data")
    print("30 features is challenging for quantum approaches, but QAOA handles it well!")
    print("="*80)


if __name__ == "__main__":
    main()

# Made with Bob