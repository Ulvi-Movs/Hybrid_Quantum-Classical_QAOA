# Unified Interface Guide

## Overview

The unified interface (`scripts/run_all_datasets.py`) provides a single entry point for running Binary Hybrid QAOA counterfactual generation across multiple datasets with consistent configuration and output.

## Features

✅ **Multiple Dataset Support**: Run on 6 different datasets with a single command  
✅ **Hardware Toggle**: Switch between local simulation and real quantum hardware  
✅ **Multiple Counterfactuals**: Generate multiple counterfactuals per sample  
✅ **Automatic Results Saving**: JSON files with metrics and examples  
✅ **Visualization Generation**: PCA-based 2D visualizations for all datasets  
✅ **Summary Reports**: Aggregate statistics across all datasets  

## Quick Start

### Basic Usage (Local Simulation)

```bash
# Run on Iris and Wine datasets (default)
python scripts/run_all_datasets.py

# Run on specific datasets
python scripts/run_all_datasets.py --datasets moons iris diabetes

# Generate multiple counterfactuals per sample
python scripts/run_all_datasets.py --datasets wine --n-counterfactuals 3

# Process more samples
python scripts/run_all_datasets.py --datasets iris --n-samples 10
```

### Real Quantum Hardware

```bash
# Run on real IBM Quantum hardware
python scripts/run_all_datasets.py \
    --datasets iris wine \
    --use-hardware \
    --quantum-token YOUR_IBM_QUANTUM_TOKEN
```

## Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--datasets` | list | `['iris', 'wine']` | Datasets to run (choices: moons, iris, diabetes, wine, breast_cancer, adult) |
| `--use-hardware` | flag | `False` | Use real quantum hardware instead of simulation |
| `--quantum-token` | str | `None` | IBM Quantum token (required if --use-hardware is set) |
| `--n-counterfactuals` | int | `1` | Number of counterfactuals to generate per sample |
| `--n-samples` | int | `5` | Number of samples to process per dataset |
| `--output-dir` | str | `'results'` | Directory to save results |
| `--visualizations-dir` | str | `'visualizations'` | Directory to save visualizations |

## Supported Datasets

### 1. Moons (Easy)
- **Features**: 2 continuous
- **Complexity**: Easy (synthetic, well-separated)
- **Use Case**: Testing and validation
- **Expected Validity**: >90%

```bash
python scripts/run_all_datasets.py --datasets moons
```

### 2. Iris (Easy)
- **Features**: 4 continuous
- **Complexity**: Easy (low-dimensional, clear patterns)
- **Use Case**: Proof of concept
- **Expected Validity**: >85%

```bash
python scripts/run_all_datasets.py --datasets iris
```

### 3. Diabetes (Medium)
- **Features**: 8 continuous
- **Complexity**: Medium (moderate dimensionality)
- **Use Case**: Healthcare applications
- **Expected Validity**: 70-85%

```bash
python scripts/run_all_datasets.py --datasets diabetes
```

### 4. Wine (Medium-Hard)
- **Features**: 13 continuous
- **Complexity**: Medium-Hard (high dimensionality)
- **Use Case**: Quality control
- **Expected Validity**: 60-75%

```bash
python scripts/run_all_datasets.py --datasets wine
```

### 5. Breast Cancer (Hard)
- **Features**: 30 continuous
- **Complexity**: Hard (very high dimensionality)
- **Use Case**: Medical diagnosis
- **Expected Validity**: 50-70%

```bash
python scripts/run_all_datasets.py --datasets breast_cancer
```

### 6. Adult (Very Hard)
- **Features**: 5 continuous + 5 categorical
- **Complexity**: Very Hard (mixed feature types)
- **Use Case**: Fairness and bias analysis
- **Expected Validity**: 40-60%

```bash
python scripts/run_all_datasets.py --datasets adult
```

## Output Structure

### Results Directory

```
results/
├── iris_results_20250109_153000.json
├── wine_results_20250109_153500.json
├── diabetes_results_20250109_154000.json
└── summary_report_20250109_154500.json
```

### Visualizations Directory

```
visualizations/
├── iris_visualization_20250109_153000.png
├── wine_visualization_20250109_153500.png
└── diabetes_visualization_20250109_154000.png
```

## Result File Format

Each dataset result file contains:

```json
{
  "dataset": "iris",
  "n_samples": 5,
  "n_counterfactuals": 1,
  "use_hardware": false,
  "timestamp": "2025-01-09T15:30:00.000Z",
  "samples": [
    {
      "index": 42,
      "original": {
        "continuous": [0.5, -0.3, 1.2, 0.8],
        "categorical": [],
        "prediction": 1,
        "probability": 0.95
      },
      "counterfactuals": [
        {
          "continuous": [0.3, -0.5, 0.9, 0.6],
          "categorical": [],
          "prediction": 0,
          "probability": 0.87,
          "is_valid": true,
          "distance": 0.42
        }
      ]
    }
  ],
  "metrics": {
    "validity": 0.8,
    "average_distance": 0.45,
    "total_counterfactuals": 5,
    "successful_counterfactuals": 4
  }
}
```

## Summary Report Format

```json
{
  "timestamp": "2025-01-09T15:45:00.000Z",
  "use_hardware": false,
  "n_counterfactuals": 1,
  "datasets": {
    "iris": {
      "validity": 0.85,
      "average_distance": 0.42,
      "total_counterfactuals": 5,
      "successful_counterfactuals": 4
    },
    "wine": {
      "validity": 0.65,
      "average_distance": 0.58,
      "total_counterfactuals": 5,
      "successful_counterfactuals": 3
    }
  }
}
```

## Advanced Usage Examples

### 1. Comprehensive Evaluation

Run all datasets with multiple counterfactuals:

```bash
python scripts/run_all_datasets.py \
    --datasets moons iris diabetes wine breast_cancer adult \
    --n-counterfactuals 3 \
    --n-samples 10 \
    --output-dir results/comprehensive \
    --visualizations-dir visualizations/comprehensive
```

### 2. Quick Test

Fast test on easy datasets:

```bash
python scripts/run_all_datasets.py \
    --datasets moons iris \
    --n-samples 3 \
    --n-counterfactuals 1
```

### 3. Production Run with Real Hardware

```bash
python scripts/run_all_datasets.py \
    --datasets iris wine \
    --use-hardware \
    --quantum-token YOUR_TOKEN \
    --n-counterfactuals 5 \
    --n-samples 20 \
    --output-dir results/production \
    --visualizations-dir visualizations/production
```

### 4. Fairness Analysis on Adult Dataset

```bash
python scripts/run_all_datasets.py \
    --datasets adult \
    --n-counterfactuals 10 \
    --n-samples 50 \
    --output-dir results/fairness \
    --visualizations-dir visualizations/fairness
```

## Individual Dataset Scripts

For more control, you can also run individual dataset scripts:

```bash
# Moons dataset
python scripts/run_moons_hybrid_qaoa_local.py

# Iris dataset
python scripts/run_iris_hybrid_qaoa_local.py

# Diabetes dataset
python scripts/run_diabetes_hybrid_qaoa_local.py

# Wine dataset
python scripts/run_wine_hybrid_qaoa_local.py

# Breast Cancer dataset
python scripts/run_breast_cancer_hybrid_qaoa_local.py

# Adult dataset
python scripts/run_adult_hybrid_qaoa_local.py
```

## Performance Expectations

### Local Simulation

| Dataset | Samples | Counterfactuals | Time (approx) |
|---------|---------|-----------------|---------------|
| Moons | 5 | 1 | 2-3 min |
| Iris | 5 | 1 | 3-4 min |
| Diabetes | 5 | 1 | 5-7 min |
| Wine | 5 | 1 | 8-12 min |
| Breast Cancer | 5 | 1 | 15-25 min |
| Adult | 5 | 1 | 10-15 min |

### Real Quantum Hardware

**Note**: Real hardware is significantly slower due to queue times and circuit execution.

| Dataset | Samples | Counterfactuals | Time (approx) |
|---------|---------|-----------------|---------------|
| Moons | 5 | 1 | 30-60 min |
| Iris | 5 | 1 | 45-90 min |
| Diabetes | 5 | 1 | 60-120 min |

## Troubleshooting

### Issue: Import Error for dataset_loaders

**Solution**: Ensure you're running from the project root directory:

```bash
cd /path/to/QIOI
python scripts/run_all_datasets.py
```

### Issue: Adult Dataset Download Fails

**Solution**: Check internet connection or provide local data file:

```python
# Modify dataset_loaders.py to use local file
df = pd.read_csv('path/to/adult.data', names=column_names, ...)
```

### Issue: Out of Memory

**Solution**: Reduce number of samples or counterfactuals:

```bash
python scripts/run_all_datasets.py \
    --datasets iris \
    --n-samples 3 \
    --n-counterfactuals 1
```

### Issue: Quantum Hardware Token Invalid

**Solution**: Verify your IBM Quantum token:

1. Go to https://quantum.ibm.com/
2. Navigate to Account Settings
3. Copy your API token
4. Use it with `--quantum-token`

## Best Practices

### 1. Start Small

Begin with easy datasets and few samples:

```bash
python scripts/run_all_datasets.py --datasets moons --n-samples 3
```

### 2. Validate Results

Check validity rates in summary report:
- >80%: Excellent
- 60-80%: Good
- 40-60%: Acceptable
- <40%: May need parameter tuning

### 3. Use Multiple Counterfactuals

For robust analysis, generate multiple counterfactuals:

```bash
python scripts/run_all_datasets.py --n-counterfactuals 5
```

### 4. Save Results Systematically

Use descriptive output directories:

```bash
python scripts/run_all_datasets.py \
    --output-dir results/experiment_001 \
    --visualizations-dir visualizations/experiment_001
```

### 5. Monitor Resource Usage

For large-scale runs, monitor memory and CPU:

```bash
# Linux/Mac
top -p $(pgrep -f run_all_datasets.py)

# Or use htop for better visualization
htop
```

## Integration with Other Tools

### Load Results in Python

```python
import json

# Load results
with open('results/iris_results_20250109_153000.json', 'r') as f:
    results = json.load(f)

# Access metrics
print(f"Validity: {results['metrics']['validity']:.1%}")

# Access samples
for sample in results['samples']:
    print(f"Original: {sample['original']['prediction']}")
    for cf in sample['counterfactuals']:
        print(f"  CF: {cf['prediction']}, Valid: {cf['is_valid']}")
```

### Analyze Summary Report

```python
import json
import pandas as pd

# Load summary
with open('results/summary_report_20250109_154500.json', 'r') as f:
    summary = json.load(f)

# Create DataFrame
df = pd.DataFrame(summary['datasets']).T
print(df)

# Plot comparison
df['validity'].plot(kind='bar', title='Validity by Dataset')
```

## Next Steps

1. **Experiment with Parameters**: Try different QAOA layers, optimizers, and iterations
2. **Custom Datasets**: Add your own datasets to `dataset_loaders.py`
3. **Advanced Analysis**: Use results for fairness, robustness, or interpretability studies
4. **Real Hardware**: Test on IBM Quantum hardware for production use

## Support

For issues or questions:
- Check the [Dataset Comparison Guide](DATASET_COMPARISON.md)
- Review [Technical Comparison](QIOI_VS_BINARY_HYBRID_QAOA.md)
- Open an issue on GitHub

---

**Made with Bob** 🤖
