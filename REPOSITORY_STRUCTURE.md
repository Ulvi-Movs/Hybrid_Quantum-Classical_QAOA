# Repository Structure

This document describes the clean structure of the QIOCE (QAOA-inspired Optimization for Counterfactual Explanation) repository for publication.

## 📁 Directory Structure

```
Hybrid_Quantum-Classical_QAOA/
├── qioi/                          # Core Python package
│   ├── __init__.py                # Package initialization
│   ├── binary_hybrid_model.py     # Binary QIOCE implementation (main)
│   ├── hybrid_model.py            # QIOCE quantum-classical model
│   ├── hybrid_quantum_circuit.py  # Quantum circuit construction
│   ├── quantum_hardware.py        # IBM Quantum hardware interface
│   ├── data.py                    # Data loading and preprocessing utilities
│   ├── evaluation.py              # Evaluation metrics (validity, proximity, sparsity)
│   └── visualization.py           # Visualization tools (PCA plots, etc.)
│
├── scripts/                       # Executable scripts
│   ├── dataset_loaders.py         # Dataset loading utilities for all 6 datasets
│   ├── run_all_datasets.py        # Unified interface to run all datasets
│   ├── run_moons_hybrid_qaoa_local.py      # Moons dataset runner
│   ├── run_iris_hybrid_qaoa_local.py       # Iris dataset runner
│   ├── run_diabetes_hybrid_qaoa_local.py   # Diabetes dataset runner
│   ├── run_wine_hybrid_qaoa_local.py       # Wine dataset runner
│   ├── run_breast_cancer_hybrid_qaoa_local.py  # Breast Cancer runner
│   └── run_adult_hybrid_qaoa_local.py      # Adult dataset runner
│
├── docs/                          # Documentation
│   ├── installation/
│   │   └── README.md              # Installation instructions
│   ├── usage/
│   │   └── README.md              # Usage guide
│   ├── HYBRID_QAOA_TECHNICAL_REFERENCE.md  # Technical details
│   ├── QIOI_VS_BINARY_HYBRID_QAOA.md       # Architecture comparison
│   ├── DATASET_COMPARISON.md               # Dataset characteristics
│   ├── UNIFIED_INTERFACE_GUIDE.md          # Unified interface guide
│   ├── COMPLETE_WORKFLOW_DETAILED.md       # Complete workflow
│   └── PUBLICATION_READY_METHODOLOGY.md    # Methodology for publication
│
├── examples/                      # Example notebooks and scripts
│   ├── qaoa_moons_example.ipynb              # Basic example with Moons
│   └── adult_dataset_binary_hybrid_qaoa_simple.ipynb  # Adult dataset example
│
├── tests/                         # Unit tests (empty, ready for contributions)
│
├── requirements.txt               # Python dependencies
├── setup.py                       # Package installation setup
├── LICENSE                        # MIT License
├── .gitignore                     # Git ignore patterns
├── README.md                      # Main documentation
└── REPOSITORY_STRUCTURE.md        # This file

```

## 🎯 What's Included

### Core Package (`qioi/`)
- **Complete implementation** of Hybrid QAOA for counterfactual generation
- All necessary utilities for data processing, evaluation, and visualization
- Hardware interface for IBM Quantum computers

### Scripts (`scripts/`)
- **6 dataset runners**: Moons, Iris, Diabetes, Wine, Breast Cancer, Adult
- **Unified interface**: Run all datasets with a single command
- **Dataset loaders**: Standardized loading for all benchmark datasets

### Documentation (`docs/`)
- Installation and usage guides
- Technical reference documentation
- Dataset comparison and methodology
- Complete workflow documentation

### Examples (`examples/`)
- Jupyter notebooks demonstrating basic usage
- Simple and advanced examples


## 📦 Package Installation

Users can install the package in two ways:

### Development Mode
```bash
pip install -e .
```

### Standard Installation
```bash
pip install .
```

## 🔬 Running Experiments

### Quick Start
```bash
# Single dataset
python scripts/run_moons_hybrid_qaoa_local.py

# Multiple datasets
python scripts/run_all_datasets.py --datasets iris wine
```

### With Real Quantum Hardware
```bash
python scripts/run_all_datasets.py \
    --datasets iris \
    --use-hardware \
    --quantum-token YOUR_IBM_QUANTUM_TOKEN
```

## 📊 Expected Outputs

When running experiments, the following directories will be created automatically:

- `results/` - JSON files with counterfactual results
- `visualizations/` - PNG plots showing counterfactuals

These are excluded from version control via `.gitignore`.

## 🤝 Contributing

This is a clean, publication-ready repository. Contributions are welcome:

1. Fork the repository
2. Create a feature branch
3. Add tests in the `tests/` directory
4. Submit a pull request

## 📄 License

MIT License - See [LICENSE](LICENSE) file for details.

---

**Note**: This repository contains only the essential code and documentation needed for publication and reproducibility. All experimental results, intermediate files, and development artifacts have been excluded to maintain clarity and focus.