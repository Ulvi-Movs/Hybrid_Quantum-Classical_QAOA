"""
Visualization utilities for QIOI counterfactuals.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def visualize_counterfactual(X_train, y_train, x_factual, x_counterfactual, classifier, 
                            feature_names=None):
    """
    Create an enhanced visualization of counterfactuals with:
    - Full dataset with reduced opacity
    - Highlighted factual points with distinct colors by class
    - Line connecting factual to counterfactual
    - Highlighted counterfactual point
    - Probability information
    """
    plt.figure(figsize=(12, 8))
    
    # Set feature names if not provided
    if feature_names is None:
        feature_names = [f'Feature {i+1}' for i in range(X_train.shape[1])]
    
    # Define colors for classes
    colors = {0: 'blue', 1: 'red'}
    
    # Plot decision boundary
    h = 0.02
    x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
    y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.2, cmap=plt.cm.coolwarm)
    
    # Plot the entire dataset with reduced opacity
    for class_label in np.unique(y_train):
        idx = y_train == class_label
        plt.scatter(X_train[idx, 0], X_train[idx, 1], 
                   color=colors[class_label],
                   alpha=0.2,
                   edgecolors='none',
                   label=f'Class {class_label} (background)')
    
    # Get predictions
    factual_class = classifier.predict([x_factual])[0]
    cf_class = classifier.predict([x_counterfactual])[0]
    cf_probs = classifier.predict_proba([x_counterfactual])[0]
    
    # Plot the factual point with explicit color based on class
    plt.scatter(x_factual[0], x_factual[1], 
               color=colors[factual_class],
               s=200, marker='o', edgecolors='black', linewidth=2,
               label=f'Factual (Class {factual_class})')
    
    # Plot the counterfactual point with explicit color based on class
    plt.scatter(x_counterfactual[0], x_counterfactual[1], 
               color=colors[cf_class],
               s=200, marker='*', edgecolors='black', linewidth=2,
               label=f'Counterfactual (Class {cf_class})')
    
    # Draw a line connecting factual and counterfactual
    plt.plot([x_factual[0], x_counterfactual[0]], 
             [x_factual[1], x_counterfactual[1]], 
             'k--', linewidth=1.5)
    
    # Add probability annotation
    plt.annotate(f'P(class={cf_class})={cf_probs[cf_class]:.2f}',
                xy=(x_counterfactual[0], x_counterfactual[1]),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7))
    
    plt.title('Counterfactual Explanation')
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.legend()
    plt.grid(alpha=0.3)
    
    return plt.gcf()


def visualize_multiple_counterfactuals(X_train, y_train, X_factual, X_counterfactual, classifier, 
                                      feature_names=None):
    """
    Visualize multiple counterfactuals in a single plot with:
    - Full dataset with reduced opacity
    - Highlighted factual points with distinct colors by class
    - Lines connecting factuals to counterfactuals
    - Highlighted counterfactual points
    - Probability information
    """
    plt.figure(figsize=(12, 8))
    
    # Set feature names if not provided
    if feature_names is None:
        feature_names = [f'Feature {i+1}' for i in range(X_train.shape[1])]
    
    # Define colors for classes
    colors = {0: 'blue', 1: 'red'}
    
    # Plot decision boundary
    h = 0.02
    x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
    y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.2, cmap=plt.cm.coolwarm)
    
    # Plot the entire dataset with reduced opacity
    for class_label in np.unique(y_train):
        idx = y_train == class_label
        plt.scatter(X_train[idx, 0], X_train[idx, 1], 
                   color=colors[class_label],
                   alpha=0.2,
                   edgecolors='none',
                   label=f'Class {class_label} (background)')
    
    # Plot each factual-counterfactual pair
    for i in range(len(X_factual)):
        x_fact = X_factual[i]
        x_cf = X_counterfactual[i]
        
        # Get predictions
        fact_class = classifier.predict([x_fact])[0]
        cf_class = classifier.predict([x_cf])[0]
        cf_prob = classifier.predict_proba([x_cf])[0][cf_class]
        
        # Plot factual point with explicit color based on class
        plt.scatter(x_fact[0], x_fact[1], 
                   color=colors[fact_class],
                   s=150, marker='o', edgecolors='black', linewidth=1.5)
        
        # Plot counterfactual point with explicit color based on class
        plt.scatter(x_cf[0], x_cf[1], 
                   color=colors[cf_class],
                   s=150, marker='*', edgecolors='black', linewidth=1.5)
        
        # Draw connecting line
        plt.plot([x_fact[0], x_cf[0]], [x_fact[1], x_cf[1]], 'k--', linewidth=1)
        
        # Add probability annotation
        plt.annotate(f'P(class={cf_class})={cf_prob:.2f}',
                    xy=(x_cf[0], x_cf[1]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.2', fc='yellow', alpha=0.7))
    
    # Add legend elements manually for clarity
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[0], 
               markersize=10, label=f'Class 0'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[1], 
               markersize=10, label=f'Class 1'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='w', 
               markeredgecolor='black', markersize=10, label='Factual'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='w', 
               markeredgecolor='black', markersize=10, label='Counterfactual'),
    ]
    
    plt.legend(handles=legend_elements)
    plt.title('Multiple Counterfactual Explanations')
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.grid(alpha=0.3)
    
    return plt.gcf()


def visualize_multiple_counterfactuals_per_factual(X_train, y_train, factual_points, 
                                                  counterfactuals_list, classifier, 
                                                  feature_names=None):
    """
    Visualize multiple counterfactuals for each factual point.
    
    Args:
        X_train: Training data
        y_train: Training labels
        factual_points: List of factual points
        counterfactuals_list: List of arrays, where each array contains multiple 
                             counterfactuals for the corresponding factual point
        classifier: Trained classifier
        feature_names: Names of features
    """
    plt.figure(figsize=(12, 8))
    
    # Set feature names if not provided
    if feature_names is None:
        feature_names = [f'Feature {i+1}' for i in range(X_train.shape[1])]
    
    # Define colors for classes
    colors = {0: 'blue', 1: 'red'}
    
    # Plot decision boundary
    h = 0.02
    x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
    y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.2, cmap=plt.cm.coolwarm)
    
    # Plot the entire dataset with reduced opacity
    for class_label in np.unique(y_train):
        idx = y_train == class_label
        plt.scatter(X_train[idx, 0], X_train[idx, 1], 
                   color=colors[class_label],
                   alpha=0.2,
                   edgecolors='none',
                   label=f'Class {class_label} (background)')
    
    # Plot each factual point and its multiple counterfactuals
    for i, (x_fact, counterfactuals) in enumerate(zip(factual_points, counterfactuals_list)):
        fact_class = classifier.predict([x_fact])[0]
        
        # Plot factual point
        plt.scatter(x_fact[0], x_fact[1], 
                   color=colors[fact_class],
                   s=150, marker='o', edgecolors='black', linewidth=1.5)
        
        # Plot each counterfactual for this factual point
        for j, x_cf in enumerate(counterfactuals):
            cf_class = classifier.predict([x_cf])[0]
            cf_prob = classifier.predict_proba([x_cf])[0][cf_class]
            
            # Plot counterfactual
            plt.scatter(x_cf[0], x_cf[1], 
                       color=colors[cf_class],
                       s=100, marker='*', edgecolors='black', linewidth=1)
            
            # Draw connecting line
            plt.plot([x_fact[0], x_cf[0]], [x_fact[1], x_cf[1]], 
                    'k--', linewidth=0.8, alpha=0.6)
            
            # Add probability annotation
            plt.annotate(f'P={cf_prob:.2f}',
                        xy=(x_cf[0], x_cf[1]),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8,
                        bbox=dict(boxstyle='round,pad=0.2', fc='yellow', alpha=0.7))
    
    # Add legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[0], 
               markersize=10, label=f'Class 0'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[1], 
               markersize=10, label=f'Class 1'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='w', 
               markeredgecolor='black', markersize=10, label='Factual'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='w', 
               markeredgecolor='black', markersize=10, label='Counterfactual'),
    ]
    
    plt.legend(handles=legend_elements)
    plt.title('Multiple Counterfactuals per Factual Point')
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.grid(alpha=0.3)
    
    return plt.gcf()

# Made with Bob
