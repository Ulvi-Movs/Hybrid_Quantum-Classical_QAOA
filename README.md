# Hybrid Quantum-Classical QAOA for Counterfactual Explanations

A quantum computing framework for generating counterfactual explanations on tabular data using **Binary Hybrid QAOA** (Quantum Approximate Optimization Algorithm).

## 🎯 Overview

This project implements a hybrid quantum-classical approach to generate counterfactual explanations that help interpret machine learning models. Counterfactual explanations answer: "What would need to change about an input to get a different output from a model?"

### Key Features

- **Binary Hybrid QAOA**: State-of-the-art quantum-classical hybrid architecture
- **Multiple Dataset Support**: 6 benchmark datasets (Moons, Iris, Diabetes, Wine, Breast Cancer, Adult)
- **Unified Interface**: Single command to run experiments on all datasets
- **Hardware Toggle**: Switch between local simulation and real IBM Quantum hardware
- **Constraint Handling**: Ensures counterfactuals remain within realistic data distributions
- **Comprehensive Evaluation**: Validity, proximity, and sparsity metrics
- **Visualization Tools**: PCA-based 2D visualizations

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Hybrid_Quantum-Classical_QAOA.git
cd Hybrid_Quantum-Classical_QAOA

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Basic Usage

```bash
# Run on simple datasets (local simulation)
python scripts/run_all_datasets.py --datasets iris wine

# Generate multiple counterfactuals per sample
python scripts/run_all_datasets.py --datasets moons --n-counterfactuals 3

# Use real quantum hardware (requires IBM Quantum account)
python scripts/run_all_datasets.py \
    --datasets iris \
    --use-hardware \
    --quantum-token YOUR_IBM_QUANTUM_TOKEN
```

### Python API

```python
from qioi.binary_hybrid_model import BinaryHybridQAOACounterfactualModel
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Load and preprocess data
X, y = make_moons(n_samples=500, noise=0.1, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train classifier
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)

# Initialize Binary Hybrid QAOA model
model = BinaryHybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[],
    n_qaoa_layers=2,
    optimizer='cobyla',
    max_iter=100,
    classifier=classifier,
    refine=True,
    use_real_hardware=False
)

# Fit model
model.fit_classifier(X_train, np.zeros((len(X_train), 0), dtype=int), y_train)

# Generate counterfactual
x_factual = X_test[0]
x_counterfactual, _ = model.generate_counterfactual(
    x_factual, 
    np.array([], dtype=int),
    target_class=0
)

print(f"Original: {x_factual}")
print(f"Counterfactual: {x_counterfactual}")
```

## 📊 Supported Datasets

| Dataset | Features | Complexity | Expected Validity | Use Case |
|---------|----------|------------|-------------------|----------|
| **Moons** | 2 continuous | Easy | >90% | Testing & validation |
| **Iris** | 4 continuous | Easy | >85% | Proof of concept |
| **Diabetes** | 8 continuous | Medium | 70-85% | Healthcare |
| **Wine** | 13 continuous | Medium-Hard | 60-75% | Quality control |
| **Breast Cancer** | 30 continuous | Hard | 50-70% | Medical diagnosis |
| **Adult** | 5 cont + 5 cat | Very Hard | 40-60% | Fairness analysis |

## 📁 Project Structure

```
Hybrid_Quantum-Classical_QAOA/
├── qioi/                          # Core package
│   ├── __init__.py
│   ├── binary_hybrid_model.py     # Binary Hybrid QAOA implementation ⭐
│   ├── hybrid_model.py            # Hybrid quantum-classical model
│   ├── hybrid_quantum_circuit.py  # Hybrid quantum circuit
│   ├── quantum_hardware.py        # IBM Quantum hardware interface
│   ├── data.py                    # Data utilities
│   ├── evaluation.py              # Evaluation metrics
│   └── visualization.py           # Visualization tools
├── scripts/                       # Executable scripts
│   ├── run_all_datasets.py        # Unified interface ⭐
│   ├── dataset_loaders.py         # Dataset loading utilities
│   └── run_*_hybrid_qaoa_local.py # Individual dataset runners
├── docs/                          # Documentation
│   ├── installation/              # Installation guides
│   ├── usage/                     # Usage guides
│   ├── HYBRID_QAOA_TECHNICAL_REFERENCE.md
│   ├── QIOI_VS_BINARY_HYBRID_QAOA.md
│   ├── DATASET_COMPARISON.md
│   └── UNIFIED_INTERFACE_GUIDE.md
├── examples/                      # Example notebooks
│   ├── qaoa_moons_example.ipynb
│   └── adult_dataset_binary_hybrid_qaoa_simple.ipynb
├── tests/                         # Unit tests
├── requirements.txt               # Python dependencies
├── setup.py                       # Package setup
├── LICENSE                        # MIT License
└── README.md                      # This file
```

## 📚 Documentation

- **[Installation Guide](docs/installation/README.md)** - Detailed installation instructions
- **[Usage Guide](docs/usage/README.md)** - Complete usage documentation
- **[Technical Reference](docs/HYBRID_QAOA_TECHNICAL_REFERENCE.md)** - Technical details
- **[Dataset Comparison](docs/DATASET_COMPARISON.md)** - Comparison of all datasets
- **[Unified Interface Guide](docs/UNIFIED_INTERFACE_GUIDE.md)** - Using the unified interface

## 🔬 Why Quantum Computing?

This framework leverages quantum computing to:

1. **Efficiently explore solution space** through quantum superposition
2. **Generate diverse counterfactuals** with quantum mixers
3. **Handle mixed feature types** (continuous + categorical)
4. **Incorporate constraints** to ensure realistic counterfactuals

## ⚡ Performance Expectations

### Local Simulation

| Dataset | Time per Sample | Validity |
|---------|----------------|----------|
| Moons | 30-40s | >90% |
| Iris | 40-50s | >85% |
| Diabetes | 60-80s | 70-85% |
| Wine | 90-120s | 60-75% |
| Breast Cancer | 180-300s | 50-70% |
| Adult | 120-180s | 40-60% |

### Real Quantum Hardware

Significantly slower due to queue times (30-120 minutes per dataset).

## 🛠️ Advanced Usage

### Parameter Tuning

```python
model = BinaryHybridQAOACounterfactualModel(
    n_continuous_features=X.shape[1],
    categorical_features_dims=[],
    n_qaoa_layers=3,              # More layers = better quality, slower
    optimizer='cobyla',            # Options: cobyla, powell, nelder-mead
    max_iter=200,                 # More iterations = better convergence
    use_std_constraint=True,      # Enforce statistical constraints
    use_boundary_constraint=True, # Keep within data bounds
    refine=True,                  # Enable classical refinement
    use_real_hardware=False
)
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📖 Citation

If you use this framework in your research, please cite:

```bibtex
@software{hybrid_qaoa_2025,
  title = {Hybrid Quantum-Classical QAOA for Counterfactual Explanations},
  author = {Your Name},
  year = {2025},
  version = {1.0.0},
  url = {https://github.com/yourusername/Hybrid_Quantum-Classical_QAOA}
}
```

## 🙏 Acknowledgments

- Qiskit team for the quantum computing framework
- IBM Quantum for hardware access
- Counterfactual explanation research community
- scikit-learn for machine learning utilities

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [your.email@example.com](mailto:your.email@example.com).

---

**Version**: 1.0.0 | **License**: MIT | **Focus**: Binary Hybrid QAOA