# QIOI Installation Guide

This guide provides detailed instructions for installing the QIOI (Quantum Input-Output Interpretable) framework for counterfactual generation.

## Prerequisites

Before installing QIOI, ensure you have the following prerequisites:

- Python 3.8 or higher
- pip (Python package installer)
- Git (for cloning the repository)
- Basic knowledge of quantum computing concepts (helpful but not required)

### Hardware Requirements

- **For Simulation**: A standard computer with at least 8GB RAM
- **For Real Quantum Hardware**: An IBM Quantum account with access token

## Installation Methods

### Method 1: Standard Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/qioi.git
   cd qioi
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Install the package in development mode:
   ```bash
   pip install -e .
   ```

### Method 2: Using Virtual Environment (Recommended)

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/qioi.git
   cd qioi
   ```

2. Create a virtual environment:
   ```bash
   # Using venv
   python -m venv .venv
   
   # Activate the virtual environment
   # On Windows
   .venv\Scripts\activate
   # On macOS/Linux
   source .venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Install the package in development mode:
   ```bash
   pip install -e .
   ```

### Method 3: Using Conda

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/qioi.git
   cd qioi
   ```

2. Create a conda environment:
   ```bash
   conda create -n qioi python=3.9
   conda activate qioi
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Install the package in development mode:
   ```bash
   pip install -e .
   ```

## Dependencies

QIOI depends on the following Python packages:

- **qiskit**: Core quantum computing framework
- **qiskit-aer**: Quantum circuit simulator
- **qiskit-optimization**: Optimization tools for quantum algorithms
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning utilities
- **matplotlib**: Visualization
- **pandas**: Data manipulation

For real quantum hardware access:
- **qiskit-ibm-runtime**: Interface to IBM Quantum hardware

## Setting Up IBM Quantum Access

To use real quantum hardware, you need to set up access to IBM Quantum:

1. Create an IBM Quantum account at [quantum-computing.ibm.com](https://quantum-computing.ibm.com/)
2. Generate an API token from your account dashboard
3. Use the token in your code:

```python
from qioi import HybridQAOACounterfactualModel

# Initialize with real hardware
model = HybridQAOACounterfactualModel(
    n_continuous_features=2,
    categorical_features_dims=[],
    use_real_hardware=True,
    quantum_token="YOUR_IBM_QUANTUM_TOKEN",
    backend_name="ibm_nairobi"  # or another available backend
)
```

## Verifying Installation

To verify that QIOI is installed correctly, run the following Python code:

```python
import qioi
print(f"QIOI version: {qioi.__version__}")

# Try importing key components
from qioi import HybridQAOACounterfactualModel
from qioi.quantum_hardware import QuantumHardwareBackend

print("QIOI installation successful!")
```

## Troubleshooting

### Common Issues

1. **ImportError: No module named 'qioi'**
   - Ensure you've installed the package with `pip install -e .`
   - Check that you're in the correct Python environment

2. **ImportError: No module named 'qiskit'**
   - Ensure you've installed the requirements with `pip install -r requirements.txt`

3. **Error connecting to IBM Quantum**
   - Verify your token is correct
   - Check your internet connection
   - Ensure the qiskit-ibm-runtime package is installed

4. **Memory errors during simulation**
   - Reduce the number of qubits or circuit complexity
   - Use a machine with more RAM

### Getting Help

If you encounter issues not covered here:

1. Check the [GitHub Issues](https://github.com/yourusername/qioi/issues) for similar problems
2. Open a new issue with details about your problem
3. Contact the maintainers directly

## Next Steps

After installation, check out:

- [Usage Guide](../usage/README.md) for basic usage instructions
- [Examples](../examples/README.md) for example notebooks and scripts
- [API Reference](../api/README.md) for detailed API documentation