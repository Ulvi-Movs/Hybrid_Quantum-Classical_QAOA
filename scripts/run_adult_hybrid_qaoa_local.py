#!/usr/bin/env python
"""
Binary Hybrid QAOA Counterfactual Generation on Adult Dataset (Local Simulation).

This script demonstrates counterfactual generation using the Binary Hybrid QAOA model
on the Adult Income dataset with mixed continuous/categorical features.

Dataset: Adult (5 continuous + 5 categorical features)
Complexity: Hard (mixed feature types)
Model: BinaryHybridQAOACounterfactualModel
Hardware: Local Simulation (Qiskit Aer)

Usage:
    python scripts/run_adult_hybrid_qaoa_local.py
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA

from qioi.binary_hybrid_model import BinaryHybridQAOACounterfactualModel


def main():
    """Main execution function."""
    print("="*80)
    print("Binary Hybrid QAOA Counterfactual Generation - Adult Dataset")
    print("="*80)
    print("Mode: Local Simulation")
    print("Dataset: Adult (5 continuous + 5 categorical features)")
    print("="*80)
    
    # ========================================
    # 1. Load and Prepare Dataset
    # ========================================
    print("\n1. Loading Adult dataset...")
    
    # Load data from UCI repository
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    column_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education-num',
        'marital-status', 'occupation', 'relationship', 'race', 'sex',
        'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
    ]
    
    try:
        df = pd.read_csv(url, names=column_names, na_values=' ?', skipinitialspace=True)
        print("Dataset loaded from UCI repository")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure you have internet connection.")
        return
    
    # Drop rows with missing values
    df = df.dropna()
    print(f"Samples after removing missing values: {len(df)}")
    
    # Select features
    continuous_features = ['age', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
    categorical_features = ['workclass', 'marital-status', 'occupation', 'relationship', 'sex']
    
    # Prepare continuous features
    X_continuous = df[continuous_features].values
    
    # Prepare categorical features (encode as integers)
    X_categorical = []
    categorical_dims = []
    categorical_mappings = {}
    
    for feature in categorical_features:
        unique_values = sorted(df[feature].unique())
        value_to_int = {val: idx for idx, val in enumerate(unique_values)}
        int_to_value = {idx: val for val, idx in value_to_int.items()}
        
        X_categorical.append(df[feature].map(value_to_int).values)
        categorical_dims.append(len(unique_values))
        categorical_mappings[feature] = {
            'value_to_int': value_to_int,
            'int_to_value': int_to_value
        }
    
    X_categorical = np.column_stack(X_categorical)
    
    # Prepare target
    y = (df['income'] == '>50K').astype(int).values
    
    print(f"Features: {len(continuous_features)} continuous, {len(categorical_features)} categorical")
    print(f"Categorical dimensions: {categorical_dims}")
    print(f"Classes: {len(np.unique(y))} (Income <=50K: {sum(y==0)}, >50K: {sum(y==1)})")
    
    # Split into train/test
    X_cont_train, X_cont_test, X_cat_train, X_cat_test, y_train, y_test = train_test_split(
        X_continuous, X_categorical, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Standardize continuous features
    scaler = StandardScaler()
    X_cont_train = scaler.fit_transform(X_cont_train)
    X_cont_test = scaler.transform(X_cont_test)
    
    print(f"Training samples: {len(X_cont_train)}")
    print(f"Test samples: {len(X_cont_test)}")
    
    # ========================================
    # 2. Train Classifier
    # ========================================
    print("\n2. Training Random Forest classifier...")
    
    # Combine continuous and categorical for classifier
    X_train_full = np.hstack([X_cont_train, X_cat_train])
    X_test_full = np.hstack([X_cont_test, X_cat_test])
    
    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(X_train_full, y_train)
    
    train_accuracy = classifier.score(X_train_full, y_train)
    test_accuracy = classifier.score(X_test_full, y_test)
    
    print(f"Training accuracy: {train_accuracy:.3f}")
    print(f"Test accuracy: {test_accuracy:.3f}")
    
    # ========================================
    # 3. Initialize Binary Hybrid QAOA Model
    # ========================================
    print("\n3. Initializing Binary Hybrid QAOA model...")
    
    model = BinaryHybridQAOACounterfactualModel(
        n_continuous_features=X_cont_train.shape[1],
        categorical_features_dims=categorical_dims,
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
    print(f"  - Continuous features: {X_cont_train.shape[1]}")
    print(f"  - Categorical features: {len(categorical_dims)}")
    print(f"  - QAOA layers: 2")
    print(f"  - Optimizer: COBYLA")
    print(f"  - Max iterations: 100")
    print(f"  - Constraints: STD + Boundary")
    print(f"  - Classical refinement: Enabled")
    
    # ========================================
    # 4. Fit Model
    # ========================================
    print("\n4. Fitting model to training data...")
    
    model.fit_classifier(X_cont_train, X_cat_train, y_train)
    print("Model fitted successfully")
    
    # ========================================
    # 5. Generate Counterfactuals
    # ========================================
    print("\n5. Generating counterfactuals...")
    
    # Select samples from class 1 (>50K) to flip to class 0 (<=50K)
    class_1_indices = np.where(y_test == 1)[0]
    n_samples = min(5, len(class_1_indices))
    test_indices = np.random.choice(class_1_indices, n_samples, replace=False)
    
    X_cont_selected = X_cont_test[test_indices]
    X_cat_selected = X_cat_test[test_indices]
    y_selected = y_test[test_indices]
    
    print(f"Selected {n_samples} samples from class 1 (>50K)")
    
    # Store results
    results = {
        'originals_cont': [],
        'originals_cat': [],
        'counterfactuals_cont': [],
        'counterfactuals_cat': [],
        'predictions_orig': [],
        'predictions_cf': [],
        'distances': [],
        'valid': []
    }
    
    for i in range(n_samples):
        print(f"\n{'='*80}")
        print(f"Sample {i+1}/{n_samples}")
        print(f"{'='*80}")
        
        x_continuous = X_cont_selected[i]
        x_categorical = X_cat_selected[i]
        
        # Original prediction
        x_full = np.concatenate([x_continuous, x_categorical])
        pred_orig = classifier.predict([x_full])[0]
        prob_orig = classifier.predict_proba([x_full])[0]
        
        print(f"Original:")
        print(f"  Prediction: Class {pred_orig} ({'<=50K' if pred_orig == 0 else '>50K'})")
        print(f"  Probability: {prob_orig[pred_orig]:.4f}")
        
        # Print original features
        print(f"\n  Continuous features:")
        for j, name in enumerate(continuous_features):
            print(f"    {name}: {x_continuous[j]:.4f}")
        
        print(f"\n  Categorical features:")
        for j, name in enumerate(categorical_features):
            cat_value = categorical_mappings[name]['int_to_value'][x_categorical[j]]
            print(f"    {name}: {cat_value}")
        
        # Generate counterfactual
        print("\nGenerating counterfactual...")
        cf_continuous, cf_categorical = model.generate_counterfactual(
            x_continuous, x_categorical, target_class=0
        )
        
        # Counterfactual prediction
        cf_full = np.concatenate([cf_continuous, cf_categorical])
        pred_cf = classifier.predict([cf_full])[0]
        prob_cf = classifier.predict_proba([cf_full])[0]
        
        print(f"\nCounterfactual:")
        print(f"  Prediction: Class {pred_cf} ({'<=50K' if pred_cf == 0 else '>50K'})")
        print(f"  Probability: {prob_cf[pred_cf]:.4f}")
        
        # Calculate metrics
        distance = np.linalg.norm(x_continuous - cf_continuous)
        is_valid = pred_cf != pred_orig
        
        print(f"\nMetrics:")
        print(f"  Distance (L2): {distance:.4f}")
        print(f"  Valid (flipped class): {is_valid}")
        
        # Feature changes
        print(f"\nContinuous Feature Changes:")
        for j, name in enumerate(continuous_features):
            change = cf_continuous[j] - x_continuous[j]
            if abs(change) > 0.01:
                print(f"  {name}: {x_continuous[j]:.4f} -> {cf_continuous[j]:.4f} (Δ={change:+.4f})")
        
        print(f"\nCategorical Feature Changes:")
        for j, name in enumerate(categorical_features):
            orig_val = categorical_mappings[name]['int_to_value'][x_categorical[j]]
            cf_val = categorical_mappings[name]['int_to_value'][cf_categorical[j]]
            if orig_val != cf_val:
                print(f"  {name}: {orig_val} -> {cf_val}")
        
        # Store results
        results['originals_cont'].append(x_continuous)
        results['originals_cat'].append(x_categorical)
        results['counterfactuals_cont'].append(cf_continuous)
        results['counterfactuals_cat'].append(cf_categorical)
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
    
    # Use PCA for dimensionality reduction (continuous features only)
    pca = PCA(n_components=2)
    
    # Get all continuous data
    all_originals = np.array(results['originals_cont'])
    all_cfs = np.array(results['counterfactuals_cont'])
    
    # Fit PCA on all data
    all_data = np.vstack([X_cont_train, all_originals, all_cfs])
    all_data_2d = pca.fit_transform(all_data)
    
    n_train = len(X_cont_train)
    n_selected = len(all_originals)
    
    X_train_2d = all_data_2d[:n_train]
    X_orig_2d = all_data_2d[n_train:n_train+n_selected]
    X_cf_2d = all_data_2d[n_train+n_selected:]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Plot training data
    ax.scatter(X_train_2d[y_train==0, 0], X_train_2d[y_train==0, 1],
               c='lightblue', alpha=0.3, s=50, label='<=50K (train)')
    ax.scatter(X_train_2d[y_train==1, 0], X_train_2d[y_train==1, 1],
               c='lightcoral', alpha=0.3, s=50, label='>50K (train)')
    
    # Plot originals and counterfactuals
    for i in range(n_samples):
        is_valid = results['valid'][i]
        
        # Original
        ax.scatter(X_orig_2d[i, 0], X_orig_2d[i, 1], c='red', s=200, marker='o',
                  edgecolors='black', linewidths=2,
                  label='Original' if i == 0 else '', zorder=5)
        
        # Counterfactual
        cf_color = 'green' if is_valid else 'orange'
        cf_label = 'Valid CF' if is_valid and i == 0 else 'Invalid CF' if not is_valid and i == 0 else ''
        ax.scatter(X_cf_2d[i, 0], X_cf_2d[i, 1], c=cf_color, s=150, marker='*',
                  edgecolors='black', linewidths=1.5,
                  label=cf_label, zorder=5, alpha=0.7)
        
        # Arrow
        ax.arrow(X_orig_2d[i, 0], X_orig_2d[i, 1],
                X_cf_2d[i, 0] - X_orig_2d[i, 0],
                X_cf_2d[i, 1] - X_orig_2d[i, 1],
                head_width=0.1, head_length=0.1, fc='gray', ec='gray',
                alpha=0.3, zorder=4)
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    ax.set_title('Adult Dataset: Binary Hybrid QAOA Counterfactuals (Local Simulation)',
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('adult_hybrid_qaoa_counterfactuals.png', dpi=300, bbox_inches='tight')
    print("Visualization saved as 'adult_hybrid_qaoa_counterfactuals.png'")
    
    plt.show()
    
    print(f"\n{'='*80}")
    print("PROCESSING COMPLETE!")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

# Made with Bob