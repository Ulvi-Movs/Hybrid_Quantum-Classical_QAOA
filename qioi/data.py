"""
Data loading and preprocessing utilities.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_moons_dataset(n_samples=1000, noise=0.1, random_state=42):
    """
    Load the moons dataset.
    
    Args:
        n_samples: Number of samples to generate
        noise: Standard deviation of Gaussian noise added to the data
        random_state: Random seed for reproducibility
        
    Returns:
        X: Features
        y: Labels
    """
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    return X, y


def preprocess_data(X, y, test_size=0.2, random_state=42):
    """
    Preprocess the data by scaling features and splitting into train/test sets.
    
    Args:
        X: Features
        y: Labels
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        X_train: Training features
        X_test: Testing features
        y_train: Training labels
        y_test: Testing labels
        scaler: Fitted StandardScaler
    """
    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test, scaler


def encode_features_for_qioi(X, n_qubits=None):
    """
    Encode features for input to QIOI model.
    
    Args:
        X: Features to encode
        n_qubits: Number of qubits to use (default: inferred from data)
        
    Returns:
        encoded_features: Features encoded for quantum circuit
    """
    if n_qubits is None:
        n_qubits = X.shape[1]
    
    # Ensure features are in range [-π, π] for rotation gates
    # This is a simple normalization, more sophisticated encoding can be implemented
    X_min, X_max = X.min(axis=0), X.max(axis=0)
    X_normalized = 2 * np.pi * (X - X_min) / (X_max - X_min) - np.pi
    
    return X_normalized

# Made with Bob
