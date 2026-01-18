# QIOI Usage Guide

This guide provides detailed instructions on how to use the QIOI (Quantum Input-Output Interpretable) framework for generating counterfactual explanations.

## Table of Contents

1. [Basic Concepts](#basic-concepts)
2. [Getting Started](#getting-started)
3. [Data Preparation](#data-preparation)
4. [Model Configuration](#model-configuration)
5. [Generating Counterfactuals](#generating-counterfactuals)
6. [Working with Constraints](#working-with-constraints)
7. [Multiple Counterfactuals](#multiple-counterfactuals)
8. [Evaluation and Visualization](#evaluation-and-visualization)
9. [Best Practices](#best-practices)

## Basic Concepts

### What are Counterfactual Explanations?

Counterfactual explanations provide insights into what changes would be needed to an input to achieve a different output from a model. For example, if a loan application is rejected, a counterfactual explanation might be: "If your income was $5,000 higher, your loan would have been approved."

### QIOI Approach

QIOI uses quantum computing to generate counterfactuals through:

1. **Quantum Encoding**: Mapping input features to quantum states
2. **QAOA Optimization**: Using quantum approximate optimization to find counterfactuals
3. **Hybrid Processing**: Combining quantum and classical computation for efficiency
4. **Constraint Handling**: Ensuring counterfactuals are realistic and actionable

## Getting Started

### Basic Workflow

The typical workflow for using QIOI involves:

1. Preparing your data
2. Configuring the QIOI model
3. Generating counterfactuals
4. Evaluating and visualizing results

### Minimal Example

```python
import numpy as np
from qioi import HybridQAOACounterfactualModel
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load and preprocess data
X, y = make_moons(n_samples=500, noise=0.1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize the model
model = HybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[],
    n_qaoa_layers=2
)

# Fit the classifier component
model.fit_classifier(X_train, np.array([]), y_train)

# Generate a counterfactual for a test instance
x_factual = X_test[0]
x_counterfactual, _ = model.generate_counterfactual(x_factual, np.array([]))

print(f"Factual: {x_factual}")
print(f"Counterfactual: {x_counterfactual}")
```

## Data Preparation

### Handling Continuous Features

Continuous features should be normalized (typically to the range [-1, 1]) before being used with QIOI:

```python
from sklearn.preprocessing import MinMaxScaler

# Scale to [-1, 1]
scaler = MinMaxScaler(feature_range=(-1, 1))
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### Handling Categorical Features

Categorical features should be encoded as integers starting from 0:

```python
from sklearn.preprocessing import OrdinalEncoder

# For categorical features
encoder = OrdinalEncoder()
X_cat_train = encoder.fit_transform(X_cat_train)
X_cat_test = encoder.transform(X_cat_test)

# Specify dimensions for each categorical feature
categorical_features_dims = [len(encoder.categories_[i]) for i in range(len(encoder.categories_))]
```

### Splitting Continuous and Categorical Features

QIOI handles continuous and categorical features separately:

```python
# Assuming first 2 features are continuous and next 3 are categorical
X_continuous_train = X_train[:, :2]
X_categorical_train = X_train[:, 2:5]

X_continuous_test = X_test[:, :2]
X_categorical_test = X_test[:, 2:5]
```

## Model Configuration

### Basic Configuration

```python
model = HybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[3, 4, 2],  # Dimensions of each categorical feature
    n_qaoa_layers=2,                      # Number of QAOA layers
    optimizer='cobyla',                   # Optimization algorithm
    max_iter=100                          # Maximum iterations
)
```

### Advanced Configuration

```python
model = HybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[3, 4, 2],
    n_qaoa_layers=3,
    optimizer='cobyla',
    max_iter=200,
    mixer_strength=1.5,                   # Strength of mixer Hamiltonian
    cost_strength=2.0,                    # Strength of cost Hamiltonian
    use_std_constraint=True,              # Use standard deviation constraint
    use_boundary_constraint=True,         # Use boundary constraint
    use_density_constraint=True,          # Use density constraint
    use_pareto_constraint=False,          # Use Pareto front optimization
    std_weight=2.0,                       # Weight for std constraint
    boundary_weight=1.0,                  # Weight for boundary constraint
    density_weight=1.5,                   # Weight for density constraint
    n_stds=2.0,                           # Number of std deviations for constraint
    refine=True                           # Use local search refinement
)
```

### Using a Custom Classifier

You can use any scikit-learn compatible classifier:

```python
from sklearn.ensemble import RandomForestClassifier

# Create and train your classifier
classifier = RandomForestClassifier()
classifier.fit(X_train, y_train)

# Use it in the QIOI model
model = HybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[],
    classifier=classifier
)
```

## Generating Counterfactuals

### Basic Counterfactual Generation

```python
# Generate a counterfactual for a single instance
x_factual_continuous = X_continuous_test[0]
x_factual_categorical = X_categorical_test[0]

x_cf_continuous, x_cf_categorical = model.generate_counterfactual(
    x_factual_continuous, 
    x_factual_categorical
)
```

### Specifying Target Class

```python
# Generate a counterfactual with a specific target class
x_cf_continuous, x_cf_categorical = model.generate_counterfactual(
    x_factual_continuous, 
    x_factual_categorical,
    target_class=1  # Specify the desired output class
)
```

## Working with Constraints

QIOI supports several constraints to ensure counterfactuals are realistic:

### Standard Deviation Constraint

Ensures counterfactuals are within a certain number of standard deviations from the mean:

```python
model = HybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[],
    use_std_constraint=True,
    std_weight=2.0,
    n_stds=2.0  # Stay within 2 standard deviations
)
```

### Boundary Constraint

Ensures counterfactuals stay within the min/max bounds of the training data:

```python
model = HybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[],
    use_boundary_constraint=True,
    boundary_weight=1.0
)
```

### Density Constraint

Ensures counterfactuals are in high-density regions of the data distribution:

```python
model = HybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[],
    use_density_constraint=True,
    density_weight=1.5
)
```

### Pareto Front Optimization

Optimizes for multiple objectives simultaneously:

```python
model = HybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[],
    use_pareto_constraint=True
)

# Generate counterfactual
x_cf_continuous, x_cf_categorical = model.generate_counterfactual(
    x_factual_continuous, 
    x_factual_categorical
)

# Get the Pareto front of solutions
pareto_front = model.get_pareto_front()
```

## Multiple Counterfactuals

Generate multiple diverse counterfactuals for a single instance:

```python
# Generate 5 counterfactuals
counterfactuals_continuous, counterfactuals_categorical = model.generate_multiple_counterfactuals(
    x_factual_continuous,
    x_factual_categorical,
    n_counterfactuals=5
)

# Process each counterfactual
for i, (cf_continuous, cf_categorical) in enumerate(zip(counterfactuals_continuous, counterfactuals_categorical)):
    print(f"Counterfactual {i+1}:")
    print(f"  Continuous features: {cf_continuous}")
    print(f"  Categorical features: {cf_categorical}")
```

## Evaluation and Visualization

### Evaluating Counterfactual Quality

```python
from qioi.evaluation import evaluate_counterfactuals

# Evaluate a single counterfactual
metrics = evaluate_counterfactuals(
    [x_factual_continuous],  # List of factual instances
    [x_cf_continuous],       # List of counterfactual instances
    [y_factual],             # List of factual labels
    model.classifier         # Classifier
)

print("Evaluation metrics:")
for metric, value in metrics.items():
    print(f"  {metric}: {value:.4f}")
```

### Visualizing Counterfactuals

```python
from qioi.visualization import plot_counterfactuals

# Plot counterfactuals for 2D data
plot_counterfactuals(
    [x_factual_continuous],  # List of factual instances
    [x_cf_continuous],       # List of counterfactual instances
    [y_factual],             # List of factual labels
    model.classifier         # Classifier
)
```

## Best Practices

1. **Start Simple**: Begin with a simple model configuration and gradually add constraints
2. **Normalize Data**: Always normalize continuous features to the range [-1, 1]
3. **Tune Parameters**: Experiment with different values for `mixer_strength`, `cost_strength`, and constraint weights
4. **Use Refinement**: Enable the `refine` option for better counterfactuals
5. **Evaluate Quality**: Always evaluate counterfactuals using the provided metrics
6. **Generate Multiple**: Generate multiple counterfactuals to provide diverse options
7. **Hardware Considerations**: For large feature spaces, use simulation first before trying real quantum hardware

## Next Steps

- Check out the [Examples](../examples/README.md) for more detailed usage examples
- See the [API Reference](../api/README.md) for detailed information on all classes and methods
- Explore [Advanced Usage](../advanced/README.md) for more complex scenarios
- Learn about [Hardware Integration](../hardware/README.md) for running on real quantum hardware