# Dataset Comparison for Binary Hybrid QAOA Counterfactual Generation

## Overview

This document provides a comprehensive comparison of all datasets available for testing the Binary Hybrid QAOA counterfactual generation model. Each dataset presents different challenges and characteristics.

---

## Quick Reference Table

| Dataset | Features | Samples | Type | Complexity | Script |
|---------|----------|---------|------|------------|--------|
| **Moons** | 2 | 100-500 | Continuous | ⭐ Simple | `qaoa_moons_example.ipynb` |
| **Iris** | 4 | 150 | Continuous | ⭐⭐ Easy | `run_iris_hybrid_qaoa_local.py` |
| **Diabetes** | 8 | 442 | Continuous | ⭐⭐⭐ Medium | `run_diabetes_hybrid_qaoa_local.py` |
| **Wine** | 13 | 178 | Continuous | ⭐⭐⭐⭐ Medium-Hard | `run_wine_hybrid_qaoa_local.py` |
| **Adult** | 14+ | 32,561 | Mixed | ⭐⭐⭐⭐⭐ Hard | `adult_dataset_binary_hybrid_qaoa_*.py` |
| **Breast Cancer** | 30 | 569 | Continuous | ⭐⭐⭐⭐⭐ Very Hard | `run_breast_cancer_hybrid_qaoa_local.py` |

---

## Detailed Dataset Descriptions

### 1. Moons Dataset

**Characteristics:**
- **Features**: 2 continuous (x, y coordinates)
- **Samples**: 100-500 (configurable)
- **Classes**: 2 (binary)
- **Type**: Synthetic, non-linear decision boundary
- **Complexity**: ⭐ Simple

**Use Case:**
- Educational purposes
- Algorithm validation
- Quick prototyping
- Visualization (2D, no PCA needed)

**Expected Performance:**
- **Validity**: 90-100%
- **Proximity**: 0.2-0.5
- **Sparsity**: 1-2 features

**Advantages:**
- ✅ Fast execution
- ✅ Easy to visualize
- ✅ Perfect for learning
- ✅ Non-linear boundary tests QAOA

**Limitations:**
- ❌ Too simple for real applications
- ❌ Doesn't test high-dimensional capabilities
- ❌ No categorical features

**Script**: `examples/qaoa_moons_example.ipynb`

---

### 2. Iris Dataset

**Characteristics:**
- **Features**: 4 continuous (sepal/petal measurements)
- **Samples**: 150
- **Classes**: 3 (converted to binary: Setosa vs Others)
- **Type**: Real botanical data
- **Complexity**: ⭐⭐ Easy

**Features:**
1. Sepal length (cm)
2. Sepal width (cm)
3. Petal length (cm)
4. Petal width (cm)

**Use Case:**
- Intermediate complexity testing
- Biological/botanical applications
- Multi-class to binary conversion example
- Good balance of simplicity and realism

**Expected Performance:**
- **Validity**: 80-90%
- **Proximity**: 0.5-1.0
- **Sparsity**: 2-3 features

**Advantages:**
- ✅ Classic ML dataset
- ✅ Well-understood
- ✅ Real-world data
- ✅ Good for benchmarking

**Limitations:**
- ❌ Small sample size
- ❌ Only 4 features
- ❌ No categorical features
- ❌ Classes are well-separated

**Script**: `scripts/run_iris_hybrid_qaoa_local.py`

---

### 3. Diabetes Dataset

**Characteristics:**
- **Features**: 8 continuous (medical measurements)
- **Samples**: 442
- **Classes**: 2 (converted from regression: low/high progression)
- **Type**: Real medical data
- **Complexity**: ⭐⭐⭐ Medium

**Features:**
1. Age
2. Sex
3. Body mass index (BMI)
4. Average blood pressure
5. S1 (serum measurement)
6. S2 (serum measurement)
7. S3 (serum measurement)
8. S4 (serum measurement)

**Use Case:**
- Medical/healthcare applications
- Medium-dimensional testing
- Regression-to-classification conversion
- Realistic feature interactions

**Expected Performance:**
- **Validity**: 70-85%
- **Proximity**: 1.0-2.0
- **Sparsity**: 4-6 features

**Advantages:**
- ✅ Real medical data
- ✅ Medium complexity
- ✅ Good sample size
- ✅ Realistic for healthcare AI

**Limitations:**
- ❌ Originally regression problem
- ❌ No categorical features
- ❌ Binary conversion is artificial

**Script**: `scripts/run_diabetes_hybrid_qaoa_local.py`

---

### 4. Wine Dataset

**Characteristics:**
- **Features**: 13 continuous (chemical properties)
- **Samples**: 178
- **Classes**: 3 (converted to binary: Cultivar 1 vs Others)
- **Type**: Real chemical analysis data
- **Complexity**: ⭐⭐⭐⭐ Medium-Hard

**Features:**
1. Alcohol
2. Malic acid
3. Ash
4. Alcalinity of ash
5. Magnesium
6. Total phenols
7. Flavanoids
8. Nonflavanoid phenols
9. Proanthocyanins
10. Color intensity
11. Hue
12. OD280/OD315 of diluted wines
13. Proline

**Use Case:**
- Chemical/analytical applications
- Higher-dimensional testing
- Quality control scenarios
- Feature importance analysis

**Expected Performance:**
- **Validity**: 60-80%
- **Proximity**: 1.0-2.5
- **Sparsity**: 5-8 features

**Advantages:**
- ✅ Real chemical data
- ✅ Many features (13)
- ✅ Tests scalability
- ✅ Domain-specific (wine quality)

**Limitations:**
- ❌ Small sample size (178)
- ❌ No categorical features
- ❌ Challenging for quantum approaches

**Script**: `scripts/run_wine_hybrid_qaoa_local.py`

---

### 5. Adult (Census Income) Dataset

**Characteristics:**
- **Features**: 14+ (6 continuous, 8 categorical)
- **Samples**: 32,561 (training), 16,281 (test)
- **Classes**: 2 (income ≤50K vs >50K)
- **Type**: Real census data
- **Complexity**: ⭐⭐⭐⭐⭐ Hard

**Continuous Features:**
1. Age
2. fnlwgt (final weight)
3. education-num
4. capital-gain
5. capital-loss
6. hours-per-week

**Categorical Features:**
1. Workclass (9 categories)
2. Education (16 categories)
3. Marital-status (7 categories)
4. Occupation (15 categories)
5. Relationship (6 categories)
6. Race (5 categories)
7. Sex (2 categories)
8. Native-country (42 categories)

**Use Case:**
- Socioeconomic applications
- Fairness in AI
- Mixed feature types (continuous + categorical)
- Large-scale testing
- Real-world complexity

**Expected Performance:**
- **Validity**: 60-75%
- **Proximity**: 2.0-4.0
- **Sparsity**: 8-12 features

**Advantages:**
- ✅ Large dataset
- ✅ Mixed feature types
- ✅ Real-world complexity
- ✅ Well-studied in ML
- ✅ Tests binary encoding

**Limitations:**
- ❌ Many categorical features
- ❌ Requires binary encoding
- ❌ Computationally expensive
- ❌ Ethical considerations

**Scripts**: 
- `examples/adult_dataset_binary_hybrid_qaoa_simple.ipynb`
- `examples/adult_dataset_binary_hybrid_qaoa_full.py`
- `examples/adult_dataset_binary_hybrid_qaoa_real_hardware.py`

---

### 6. Breast Cancer Wisconsin Dataset

**Characteristics:**
- **Features**: 30 continuous (cell measurements)
- **Samples**: 569
- **Classes**: 2 (malignant vs benign)
- **Type**: Real medical imaging data
- **Complexity**: ⭐⭐⭐⭐⭐ Very Hard

**Feature Groups** (10 measurements × 3 statistics):
1. **Radius** (mean, SE, worst)
2. **Texture** (mean, SE, worst)
3. **Perimeter** (mean, SE, worst)
4. **Area** (mean, SE, worst)
5. **Smoothness** (mean, SE, worst)
6. **Compactness** (mean, SE, worst)
7. **Concavity** (mean, SE, worst)
8. **Concave points** (mean, SE, worst)
9. **Symmetry** (mean, SE, worst)
10. **Fractal dimension** (mean, SE, worst)

**Use Case:**
- Medical diagnosis
- High-dimensional testing
- Feature correlation analysis
- Extreme scalability test

**Expected Performance:**
- **Validity**: 50-70%
- **Proximity**: 2.0-5.0
- **Sparsity**: 10-20 features

**Advantages:**
- ✅ Real medical data
- ✅ High-dimensional (30 features)
- ✅ Tests limits of QAOA
- ✅ Important application domain
- ✅ Good sample size

**Limitations:**
- ❌ Very high dimensional
- ❌ Computationally expensive
- ❌ Many correlated features
- ❌ Challenging for quantum approaches

**Script**: `scripts/run_breast_cancer_hybrid_qaoa_local.py`

---

## Performance Comparison

### Validity (% of successful class flips)

```
Moons:          ████████████████████ 90-100%
Iris:           ██████████████████   80-90%
Diabetes:       ████████████████     70-85%
Wine:           ██████████████       60-80%
Adult:          █████████████        60-75%
Breast Cancer:  ███████████          50-70%
```

### Proximity (Average L2 distance)

```
Moons:          ▓ 0.2-0.5
Iris:           ▓▓ 0.5-1.0
Diabetes:       ▓▓▓▓ 1.0-2.0
Wine:           ▓▓▓▓▓ 1.0-2.5
Adult:          ▓▓▓▓▓▓▓▓ 2.0-4.0
Breast Cancer:  ▓▓▓▓▓▓▓▓▓▓ 2.0-5.0
```

### Computational Cost (Relative)

```
Moons:          ⚡ Very Fast
Iris:           ⚡⚡ Fast
Diabetes:       ⚡⚡⚡ Medium
Wine:           ⚡⚡⚡⚡ Medium-Slow
Adult:          ⚡⚡⚡⚡⚡ Slow
Breast Cancer:  ⚡⚡⚡⚡⚡⚡ Very Slow
```

---

## Recommendations by Use Case

### Learning & Education
**Recommended**: Moons, Iris
- Start with Moons for basic understanding
- Move to Iris for slightly more complexity
- Both are fast and easy to visualize

### Research & Benchmarking
**Recommended**: Iris, Diabetes, Wine
- Good range of complexities
- Well-known in ML community
- Comparable to other papers

### Real-World Applications
**Recommended**: Adult, Breast Cancer
- Realistic complexity
- Mixed feature types (Adult)
- High-dimensional (Breast Cancer)
- Actual application domains

### Algorithm Development
**Recommended**: All datasets
- Use Moons for quick iteration
- Use Wine/Diabetes for medium testing
- Use Breast Cancer for stress testing
- Use Adult for mixed features

---

## Dataset Selection Guide

### Choose **Moons** if you want:
- ✅ Quick results
- ✅ Easy visualization
- ✅ Learning/teaching
- ✅ Algorithm validation

### Choose **Iris** if you want:
- ✅ Classic ML benchmark
- ✅ Botanical application
- ✅ 4-feature complexity
- ✅ Fast execution

### Choose **Diabetes** if you want:
- ✅ Medical application
- ✅ Medium complexity (8 features)
- ✅ Realistic healthcare scenario
- ✅ Good sample size

### Choose **Wine** if you want:
- ✅ Chemical/analytical application
- ✅ Higher complexity (13 features)
- ✅ Quality control scenario
- ✅ Feature importance testing

### Choose **Adult** if you want:
- ✅ Mixed feature types
- ✅ Large dataset
- ✅ Socioeconomic application
- ✅ Binary encoding testing
- ✅ Real-world complexity

### Choose **Breast Cancer** if you want:
- ✅ Medical diagnosis application
- ✅ High-dimensional testing (30 features)
- ✅ Stress test for QAOA
- ✅ Feature correlation analysis

---

## Running the Scripts

### Basic Usage

```bash
# Simple datasets (fast)
python scripts/run_iris_hybrid_qaoa_local.py
python scripts/run_diabetes_hybrid_qaoa_local.py

# Medium complexity
python scripts/run_wine_hybrid_qaoa_local.py

# High complexity (slower)
python scripts/run_breast_cancer_hybrid_qaoa_local.py

# Mixed features (requires more setup)
python examples/adult_dataset_binary_hybrid_qaoa_full.py
```

### Jupyter Notebooks

```bash
# Interactive exploration
jupyter notebook examples/qaoa_moons_example.ipynb
jupyter notebook examples/adult_dataset_binary_hybrid_qaoa_simple.ipynb
```

---

## Tips for Best Results

### For All Datasets:
1. **Increase QAOA layers** for better expressiveness (2-4 layers)
2. **Increase max_iter** for better convergence (100-300)
3. **Enable refinement** for validity guarantee
4. **Use constraints** for realistic counterfactuals

### For High-Dimensional Datasets (Wine, Breast Cancer):
1. **Reduce features** using feature selection if possible
2. **Increase max_iter** significantly (200-500)
3. **Use stronger classifiers** (Random Forest with more trees)
4. **Expect lower validity** (50-70% is good for 30 features)

### For Mixed-Feature Datasets (Adult):
1. **Use binary encoding** for categorical features
2. **Careful feature selection** to reduce qubit count
3. **Balance continuous and categorical** features
4. **Test with subset** of categories first

---

## Conclusion

The Binary Hybrid QAOA model works across a wide range of datasets, from simple 2-feature synthetic data to complex 30-feature real-world medical data. Performance degrades gracefully with increasing dimensionality, making it suitable for practical applications.

**Key Takeaway**: Start simple (Moons, Iris), validate on medium complexity (Diabetes, Wine), and deploy on real-world data (Adult, Breast Cancer).

---

*Last updated: 2025-11-09*
*Part of the Binary Hybrid QAOA Counterfactual Generation project*