"""
Evaluation and visualization utilities for QIOI counterfactuals.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, pairwise_distances


def evaluate_counterfactuals(X_factual, X_counterfactual, y_factual, classifier):
    """
    Evaluate the quality of generated counterfactuals.
    
    Args:
        X_factual: Original factual points
        X_counterfactual: Generated counterfactual points
        y_factual: Original labels
        classifier: Classifier used for prediction
        
    Returns:
        metrics: Dictionary of evaluation metrics
    """
    # Predict classes for counterfactuals
    y_counterfactual = classifier.predict(X_counterfactual)
    
    # Calculate metrics
    metrics = {}
    
    # 1. Validity: percentage of counterfactuals that changed the predicted class
    metrics['validity'] = np.mean(y_factual != y_counterfactual)
    
    # 2. Proximity: average L2 distance between factual and counterfactual
    metrics['proximity'] = np.mean(np.sqrt(np.sum((X_factual - X_counterfactual) ** 2, axis=1)))
    
    # 3. Sparsity: average number of features changed
    # Using a threshold to determine if a feature has changed
    threshold = 0.01
    changed_features = np.abs(X_factual - X_counterfactual) > threshold
    metrics['sparsity'] = np.mean(np.sum(changed_features, axis=1))
    
    return metrics


def plot_counterfactuals(X_factual, X_counterfactual, y_factual, classifier, feature_names=None):
    """
    Visualize counterfactuals in a 2D feature space.
    
    Args:
        X_factual: Original factual points
        X_counterfactual: Generated counterfactual points
        y_factual: Original labels
        classifier: Classifier used for prediction
        feature_names: Names of the features (optional)
    """
    if X_factual.shape[1] > 2:
        print("Warning: Only the first two dimensions will be plotted")
        X_factual_2d = X_factual[:, :2]
        X_counterfactual_2d = X_counterfactual[:, :2]
    else:
        X_factual_2d = X_factual
        X_counterfactual_2d = X_counterfactual
    
    # Predict classes for counterfactuals
    y_counterfactual = classifier.predict(X_counterfactual)
    
    # Create a meshgrid for decision boundary visualization
    h = 0.02  # step size in the mesh
    x_min, x_max = X_factual_2d[:, 0].min() - 1, X_factual_2d[:, 0].max() + 1
    y_min, y_max = X_factual_2d[:, 1].min() - 1, X_factual_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # Predict class labels for the meshgrid
    if X_factual.shape[1] > 2:
        # For higher dimensions, we need to pad with zeros
        padding = np.zeros((xx.ravel().shape[0], X_factual.shape[1] - 2))
        mesh_points = np.c_[xx.ravel(), yy.ravel(), padding]
    else:
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
    
    Z = classifier.predict(mesh_points)
    Z = Z.reshape(xx.shape)
    
    # Plot the decision boundary
    plt.figure(figsize=(12, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    
    # Plot factual points
    plt.scatter(X_factual_2d[:, 0], X_factual_2d[:, 1], c=y_factual, 
                cmap=plt.cm.coolwarm, edgecolors='k', marker='o', s=100, label='Factual')
    
    # Plot counterfactual points
    plt.scatter(X_counterfactual_2d[:, 0], X_counterfactual_2d[:, 1], c=y_counterfactual, 
                cmap=plt.cm.coolwarm, edgecolors='k', marker='x', s=100, label='Counterfactual')
    
    # Connect factual-counterfactual pairs with arrows
    for i in range(len(X_factual_2d)):
        plt.arrow(X_factual_2d[i, 0], X_factual_2d[i, 1], 
                  X_counterfactual_2d[i, 0] - X_factual_2d[i, 0], 
                  X_counterfactual_2d[i, 1] - X_factual_2d[i, 1],
                  color='black', alpha=0.5, width=0.005, head_width=0.025)
    
    # Set labels and title
    if feature_names and len(feature_names) >= 2:
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
    else:
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
    
    plt.title('Factual vs Counterfactual Examples')
    plt.legend()
    plt.tight_layout()
    
    return plt.gcf()

# Made with Bob
