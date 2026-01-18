# COMPLETE WORKFLOW: Step-by-Step Detailed Explanation

## 🎯 Overview

This document provides a **SUPER DETAILED** explanation of how the quantum counterfactual generation system works from start to finish, including:
- How many times quantum circuits are executed
- How shots are collected and processed
- How features are decoded from measurements
- How metrics are calculated
- Complete data flow with examples

---

## 📋 Table of Contents

1. [System Configuration](#1-system-configuration)
2. [QAOA Optimization Loop](#2-qaoa-optimization-loop)
3. [Quantum Circuit Execution](#3-quantum-circuit-execution)
4. [Measurement Collection](#4-measurement-collection)
5. [Feature Decoding Process](#5-feature-decoding-process)
6. [Metrics Calculation](#6-metrics-calculation)
7. [Result Saving](#7-result-saving)
8. [Complete Example Walkthrough](#8-complete-example-walkthrough)

---

## 1. System Configuration

### Your Current Setup

```python
# From adult_dataset_binary_hybrid_qaoa_real_hardware.py

# Quantum Backend Configuration
backend_name = "ibm_torino"          # Real quantum computer
shots = 8192                          # Measurements per circuit execution
max_iter = 20                         # QAOA optimization iterations

# Feature Configuration
n_continuous_features = 5             # Age, fnlwgt, education-num, capital-gain, capital-loss
categorical_features_dims = [7, 16, 7, 15, 6, 5, 2, 42]  # 8 categorical features

# Qubit Allocation
categorical_qubits = 26               # Sum of log2(dims) for binary encoding
continuous_qubits = 5                 # One per continuous feature
total_qubits = 31                     # Total circuit size
```

### What This Means

- **31 qubits** are used in your quantum circuit
- **8192 shots** means each circuit is measured 8192 times
- **20 iterations** means the circuit is executed 20 times during optimization
- **Total measurements**: 20 iterations × 8192 shots = **163,840 measurements**

---

## 2. QAOA Optimization Loop

### 2.1 Initialization

```python
# Initial QAOA parameters (random)
gamma_params = [random_value_1, random_value_2, random_value_3]  # 3 layers
beta_params = [random_value_4, random_value_5, random_value_6]   # 3 layers
```

### 2.2 Optimization Process

The COBYLA optimizer runs for **max_iter=20 iterations**:

```
Iteration 1:
  ├─ Build quantum circuit with current parameters
  ├─ Execute on ibm_torino (8192 shots)
  ├─ Decode features from measurements
  ├─ Calculate loss (distance + classification + sparsity)
  ├─ COBYLA updates parameters
  └─ Loss = 5.234

Iteration 2:
  ├─ Build quantum circuit with NEW parameters
  ├─ Execute on ibm_torino (8192 shots)
  ├─ Decode features from measurements
  ├─ Calculate loss
  ├─ COBYLA updates parameters
  └─ Loss = 4.891

...

Iteration 20:
  ├─ Build quantum circuit with optimized parameters
  ├─ Execute on ibm_torino (8192 shots)
  ├─ Decode features from measurements
  ├─ Calculate loss
  └─ Loss = 2.156 (best so far)
```

### 2.3 Final Execution

After optimization completes:
```
Final Execution:
  ├─ Build circuit with BEST parameters from iteration 20
  ├─ Execute on ibm_torino (8192 shots)
  ├─ Decode features using angle estimation
  └─ Return counterfactual
```

**Total Circuit Executions**: 20 (optimization) + 1 (final) = **21 times**  
**Total Measurements**: 21 × 8192 = **172,032 measurements**

---

## 3. Quantum Circuit Execution

### 3.1 Circuit Structure

For each execution, the circuit has this structure:

```
Qubit Layout (31 qubits total):
┌─────────────────────────────────────────────────────────────┐
│ Qubits 0-25:  Categorical features (26 qubits)             │
│   - workclass:        3 bits (qubits 0-2)                   │
│   - education:        4 bits (qubits 3-6)                   │
│   - marital-status:   3 bits (qubits 7-9)                   │
│   - occupation:       4 bits (qubits 10-13)                 │
│   - relationship:     3 bits (qubits 14-16)                 │
│   - race:             3 bits (qubits 17-19)                 │
│   - sex:              1 bit  (qubit 20)                     │
│   - native-country:   6 bits (qubits 21-25)                 │
├─────────────────────────────────────────────────────────────┤
│ Qubits 26-30: Continuous features (5 qubits)               │
│   - age:              1 qubit (qubit 26)                    │
│   - fnlwgt:           1 qubit (qubit 27)                    │
│   - education-num:    1 qubit (qubit 28)                    │
│   - capital-gain:     1 qubit (qubit 29)                    │
│   - capital-loss:     1 qubit (qubit 30)                    │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 Circuit Operations

```python
# Step 1: Initialize state (encode factual point)
for categorical features:
    Apply X gates based on binary encoding
    
for continuous features:
    angle = (feature_value + 1) * π / 2
    Apply Ry(angle) rotation

# Step 2: Apply QAOA layers (3 layers)
for layer in [1, 2, 3]:
    # Cost Hamiltonian
    Apply Rz(gamma[layer]) to all qubits
    Apply CNOT gates for entanglement
    
    # Mixer Hamiltonian
    Apply Rx(beta[layer]) to all qubits

# Step 3: Measure all qubits
Measure qubits 0-30 → classical bits 0-30
```

### 3.3 Execution on IBM Quantum

```python
# Submit job to ibm_torino
job = sampler.run(
    pubs=[circuit],
    shots=8192
)

# Wait for completion (typically 2-5 minutes per job)
# Queue time varies: 0-30 minutes depending on system load
```

---

## 4. Measurement Collection

### 4.1 Raw Measurement Data

After 8192 shots, you get a **counts dictionary**:

```python
counts = {
    '0111000000100000000001111110000': 523,   # This outcome appeared 523 times
    '0111000000100000000001111110001': 412,   # This outcome appeared 412 times
    '0111000000100000000001111110010': 387,   # This outcome appeared 387 times
    '0111000000100000000001111100000': 298,   # This outcome appeared 298 times
    '0111000000100000000001111100001': 276,   # This outcome appeared 276 times
    # ... (typically 100-200 unique outcomes)
    '1010101010101010101010101010101': 12,    # Rare outcome
    '0000000000000000000000000000000': 8,     # Very rare outcome
}

# Total: sum of all counts = 8192 shots
```

### 4.2 Understanding the Bitstrings

Each 31-bit string represents one measurement outcome:

```
Example: '0111000000100000000001111110000'
         ↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓
Position: 0         10        20        30

Breakdown:
├─ Bits 0-2:   '011' → workclass = 3
├─ Bits 3-6:   '1000' → education = 8
├─ Bits 7-9:   '000' → marital-status = 0
├─ Bits 10-13: '1000' → occupation = 8
├─ Bits 14-16: '000' → relationship = 0
├─ Bits 17-19: '000' → race = 0
├─ Bit 20:     '0' → sex = 0
├─ Bits 21-25: '11111' → native-country = 26
├─ Bit 26:     '1' → age qubit measured as |1⟩
├─ Bit 27:     '0' → fnlwgt qubit measured as |0⟩
├─ Bit 28:     '0' → education-num qubit measured as |0⟩
├─ Bit 29:     '0' → capital-gain qubit measured as |0⟩
└─ Bit 30:     '0' → capital-loss qubit measured as |0⟩
```

### 4.3 Statistical Distribution

From the counts, we can see:
- **Most common outcome**: appeared 523/8192 = 6.4% of the time
- **Top 10 outcomes**: account for ~40% of measurements
- **Rare outcomes**: hundreds of outcomes with <1% probability each

This distribution contains information about the quantum state!

---

## 5. Feature Decoding Process

### 5.1 Categorical Features (Binary Encoding)

For each categorical feature, we use **majority voting**:

```python
# Example: workclass (bits 0-2)
# Count how many times each bit was |1⟩ across ALL measurements

bit_0_count = 0
bit_1_count = 0
bit_2_count = 0

for bitstring, count in counts.items():
    if bitstring[0] == '1':
        bit_0_count += count
    if bitstring[1] == '1':
        bit_1_count += count
    if bitstring[2] == '1':
        bit_2_count += count

# Calculate probabilities
p_bit_0 = bit_0_count / 8192  # e.g., 0.52
p_bit_1 = bit_1_count / 8192  # e.g., 0.48
p_bit_2 = bit_2_count / 8192  # e.g., 0.63

# Decode using threshold
decoded_bits = ''
decoded_bits += '1' if p_bit_0 > 0.5 else '0'  # '1'
decoded_bits += '1' if p_bit_1 > 0.5 else '0'  # '0'
decoded_bits += '1' if p_bit_2 > 0.5 else '0'  # '1'

# Result: '101' → workclass = 5
```

### 5.2 Continuous Features (Angle Estimation)

This is the **NEW** method that extracts true continuous values!

#### Step 1: Count |1⟩ Measurements

```python
# Example: age (qubit 26)
age_one_count = 0

for bitstring, count in counts.items():
    if bitstring[26] == '1':  # Check bit at position 26
        age_one_count += count

# Result: age_one_count = 5192 (out of 8192 shots)
```

#### Step 2: Calculate Probability

```python
p_one = age_one_count / total_shots
p_one = 5192 / 8192 = 0.6340
```

#### Step 3: Recover Angle

The qubit was in state: `|ψ⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩`

Measurement probability: `P(|1⟩) = sin²(θ/2)`

Inverse formula:
```python
# P(|1⟩) = sin²(θ/2)
# sin(θ/2) = √P(|1⟩)
# θ/2 = arcsin(√P(|1⟩))
# θ = 2 × arcsin(√P(|1⟩))

import numpy as np

theta = 2 * np.arcsin(np.sqrt(p_one))
theta = 2 * np.arcsin(np.sqrt(0.6340))
theta = 2 * np.arcsin(0.7962)
theta = 2 * 0.9227
theta = 1.8454 radians
```

#### Step 4: Map to Feature Value

```python
# Angle range: [0, π] radians
# Feature range: [-1, 1]

feature_value = (theta * 2 / np.pi) - 1
feature_value = (1.8454 * 2 / 3.14159) - 1
feature_value = 1.1746 - 1
feature_value = 0.1746

# Clamp to valid range
feature_value = np.clip(feature_value, -1.0, 1.0)
feature_value = 0.1746  # Final continuous value!
```

#### Complete Example for All Continuous Features

```python
# Qubit 26 (age):
#   Measured |1⟩: 5192 times → P(|1⟩) = 0.6340
#   θ = 1.8454 rad → value = 0.1746

# Qubit 27 (fnlwgt):
#   Measured |1⟩: 3421 times → P(|1⟩) = 0.4177
#   θ = 1.4892 rad → value = -0.0523

# Qubit 28 (education-num):
#   Measured |1⟩: 6789 times → P(|1⟩) = 0.8289
#   θ = 2.2341 rad → value = 0.4234

# Qubit 29 (capital-gain):
#   Measured |1⟩: 2156 times → P(|1⟩) = 0.2632
#   θ = 1.0892 rad → value = -0.3067

# Qubit 30 (capital-loss):
#   Measured |1⟩: 4567 times → P(|1⟩) = 0.5576
#   θ = 1.6234 rad → value = 0.0341

# Final continuous features:
continuous_features = [0.1746, -0.0523, 0.4234, -0.3067, 0.0341]
```

### 5.3 Complete Decoded Counterfactual

```python
# Categorical features (from majority voting):
categorical_features = [5, 8, 0, 8, 0, 0, 0, 26]

# Continuous features (from angle estimation):
continuous_features = [0.1746, -0.0523, 0.4234, -0.3067, 0.0341]

# Combined counterfactual:
counterfactual = {
    'workclass': 5,           # State-gov
    'education': 8,           # Bachelors
    'marital-status': 0,      # Married-civ-spouse
    'occupation': 8,          # Prof-specialty
    'relationship': 0,        # Husband
    'race': 0,                # White
    'sex': 0,                 # Male
    'native-country': 26,     # United-States
    'age': 0.1746,           # Continuous value (not just -1 or +1!)
    'fnlwgt': -0.0523,       # Continuous value
    'education-num': 0.4234, # Continuous value
    'capital-gain': -0.3067, # Continuous value
    'capital-loss': 0.0341   # Continuous value
}
```

---

## 6. Metrics Calculation

### 6.1 Validity Metric

**Question**: Does the counterfactual get classified as the target class?

```python
# Step 1: Combine features
x_cf_combined = np.hstack([
    continuous_features,  # [0.1746, -0.0523, 0.4234, -0.3067, 0.0341]
    categorical_features  # [5, 8, 0, 8, 0, 0, 0, 26]
])

# Step 2: Get classifier prediction
cf_class = classifier.predict([x_cf_combined])[0]
cf_proba = classifier.predict_proba([x_cf_combined])[0]

# Example result:
# cf_class = 1 (high income)
# cf_proba = [0.23, 0.77]  # 77% confidence for class 1

# Step 3: Calculate validity
target_class = 1
is_valid = (cf_class == target_class)  # True
validity_score = cf_proba[target_class]  # 0.77
validity_percentage = 77.0%
```

### 6.2 Proximity Metric

**Question**: How close is the counterfactual to the original?

```python
# Continuous distance (Euclidean)
factual_continuous = [-0.5234, 0.2341, -0.1234, 0.4567, -0.2341]
cf_continuous = [0.1746, -0.0523, 0.4234, -0.3067, 0.0341]

continuous_distance = np.sqrt(np.sum((factual_continuous - cf_continuous) ** 2))
continuous_distance = np.sqrt(
    ((-0.5234 - 0.1746)^2) +
    ((0.2341 - (-0.0523))^2) +
    ((-0.1234 - 0.4234)^2) +
    ((0.4567 - (-0.3067))^2) +
    ((-0.2341 - 0.0341)^2)
)
continuous_distance = np.sqrt(0.4872 + 0.0821 + 0.2989 + 0.5823 + 0.0400)
continuous_distance = np.sqrt(1.4905)
continuous_distance = 1.2209

# Categorical changes (count differences)
factual_categorical = [3, 10, 2, 5, 1, 0, 0, 26]
cf_categorical = [5, 8, 0, 8, 0, 0, 0, 26]

categorical_changes = sum(1 for f, c in zip(factual_categorical, cf_categorical) if f != c)
categorical_changes = 4  # Changed: workclass, education, marital-status, occupation

# Total distance
total_distance = continuous_distance + categorical_changes
total_distance = 1.2209 + 4 = 5.2209

# Proximity score (normalized, higher = closer)
proximity_score = np.exp(-total_distance)
proximity_score = np.exp(-5.2209)
proximity_score = 0.0054
proximity_percentage = 0.54%
```

### 6.3 Sparsity Metric

**Question**: How many features changed?

```python
# Count continuous changes (threshold: 0.01)
continuous_changes = np.sum(np.abs(factual_continuous - cf_continuous) > 0.01)
continuous_changes = 5  # All 5 continuous features changed

# Count categorical changes
categorical_changes = 4  # From proximity calculation

# Total changes
total_changes = continuous_changes + categorical_changes
total_changes = 5 + 4 = 9

# Total features
total_features = len(factual_continuous) + len(factual_categorical)
total_features = 5 + 8 = 13

# Sparsity score (fewer changes = higher score)
sparsity_score = 1.0 - (total_changes / total_features)
sparsity_score = 1.0 - (9 / 13)
sparsity_score = 1.0 - 0.6923
sparsity_score = 0.3077
sparsity_percentage = 30.77%
```

### 6.4 Plausibility Metric

**Question**: How realistic is this counterfactual in the data distribution?

```python
# Use Kernel Density Estimation (KDE) trained on training data
log_density = kde.score_samples([x_cf_combined])[0]
log_density = -2.3456  # Example value

# Convert to probability
plausibility_score = np.exp(log_density)
plausibility_score = np.exp(-2.3456)
plausibility_score = 0.0958
plausibility_percentage = 9.58%
```

### 6.5 Overall Quality Score

```python
# Weighted average of all metrics
overall_quality = (
    validity_score * 0.4 +      # 0.77 * 0.4 = 0.308
    proximity_score * 0.3 +     # 0.0054 * 0.3 = 0.0016
    sparsity_score * 0.2 +      # 0.3077 * 0.2 = 0.0615
    plausibility_score * 0.1    # 0.0958 * 0.1 = 0.0096
)
overall_quality = 0.308 + 0.0016 + 0.0615 + 0.0096
overall_quality = 0.3807
overall_percentage = 38.07%

# Grade assignment
if overall_quality >= 0.9:
    grade = 'A+ (Excellent)'
elif overall_quality >= 0.8:
    grade = 'A (Very Good)'
elif overall_quality >= 0.7:
    grade = 'B (Good)'
elif overall_quality >= 0.6:
    grade = 'C (Fair)'
elif overall_quality >= 0.5:
    grade = 'D (Poor)'
else:
    grade = 'F (Failed)'

# Result: grade = 'F (Failed)' (because 0.3807 < 0.5)
```

### 6.6 Metrics Display

```
============================================================
📊 COUNTERFACTUAL EVALUATION METRICS
============================================================

✓ VALIDITY (Is counterfactual classified correctly?)
   Status: ✅ VALID
   Confidence: 77.0%
   Factual Class: 0
   Counterfactual Class: 1
   Target Class: 1

📏 PROXIMITY (How close to original?)
   Score: 0.5%
   Continuous Distance: 1.2209
   Categorical Changes: 4
   Total Distance: 5.2209

🎯 SPARSITY (How few features changed?)
   Score: 30.8%
   Features Changed: 9/13
   - Continuous: 5
   - Categorical: 4

🌍 PLAUSIBILITY (How realistic?)
   Score: 9.6%

⚖️  CONSTRAINTS
   Violations: 0
   Status: ✅ All Satisfied

============================================================
🏆 OVERALL QUALITY
   Score: 38.1%
   Grade: F (Failed)
============================================================
```

---

## 7. Result Saving

### 7.1 JSON Structure

```json
{
  "metadata": {
    "timestamp": "2025-11-09T13:45:00.000Z",
    "model_type": "BinaryHybridQAOACounterfactualModel",
    "encoding_type": "binary",
    "n_qaoa_layers": 3,
    "use_real_hardware": true,
    "backend_name": "ibm_torino"
  },
  "factual": {
    "age": -0.5234,
    "fnlwgt": 0.2341,
    "education-num": -0.1234,
    "capital-gain": 0.4567,
    "capital-loss": -0.2341,
    "workclass": "Self-emp-not-inc",
    "education": "HS-grad",
    "marital-status": "Never-married",
    "occupation": "Craft-repair",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "native-country": "United-States"
  },
  "counterfactual": {
    "age": 0.1746,
    "fnlwgt": -0.0523,
    "education-num": 0.4234,
    "capital-gain": -0.3067,
    "capital-loss": 0.0341,
    "workclass": "State-gov",
    "education": "Bachelors",
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "native-country": "United-States"
  },
  "changes": {
    "age": {
      "type": "continuous",
      "from": -0.5234,
      "to": 0.1746,
      "difference": 0.6980
    },
    "fnlwgt": {
      "type": "continuous",
      "from": 0.2341,
      "to": -0.0523,
      "difference": -0.2864
    },
    "education-num": {
      "type": "continuous",
      "from": -0.1234,
      "to": 0.4234,
      "difference": 0.5468
    },
    "capital-gain": {
      "type": "continuous",
      "from": 0.4567,
      "to": -0.3067,
      "difference": -0.7634
    },
    "capital-loss": {
      "type": "continuous",
      "from": -0.2341,
      "to": 0.0341,
      "difference": 0.2682
    },
    "workclass": {
      "type": "categorical",
      "from": "Self-emp-not-inc",
      "to": "State-gov"
    },
    "education": {
      "type": "categorical",
      "from": "HS-grad",
      "to": "Bachelors"
    },
    "marital-status": {
      "type": "categorical",
      "from": "Never-married",
      "to": "Married-civ-spouse"
    },
    "occupation": {
      "type": "categorical",
      "from": "Craft-repair",
      "to": "Prof-specialty"
    }
  },
  "metrics": {
    "validity": {
      "is_valid": true,
      "score": 0.77,
      "percentage": 77.0,
      "factual_class": 0,
      "counterfactual_class": 1,
      "target_class": 1,
      "factual_probabilities": [0.89, 0.11],
      "counterfactual_probabilities": [0.23, 0.77]
    },
    "proximity": {
      "score": 0.0054,
      "percentage": 0.54,
      "continuous_distance": 1.2209,
      "categorical_changes": 4,
      "total_distance": 5.2209
    },
    "sparsity": {
      "score": 0.3077,
      "percentage": 30.77,
      "continuous_changes": 5,
      "categorical_changes": 4,
      "total_changes": 9,
      "total_features": 13
    },
    "plausibility": {
      "score": 0.0958,
      "percentage": 9.58
    },
    "constraints": {
      "violations": 0,
      "satisfied": true
    },
    "overall_quality": {
      "score": 0.3807,
      "percentage": 38.07,
      "grade": "F (Failed)"
    }
  },
  "summary": {
    "is_valid": true,
    "validity_percentage": 77.0,
    "proximity_percentage": 0.54,
    "sparsity_percentage": 30.77,
    "overall_quality_percentage": 38.07,
    "quality_grade": "F (Failed)",
    "total_features_changed": 9,
    "constraint_violations": 0
  }
}
```

---

## 8. Complete Example Walkthrough

### 8.1 Initial Setup

```python
# You run this command:
python examples/adult_dataset_binary_hybrid_qaoa_real_hardware.py
```

### 8.2 Step-by-Step Execution

#### Phase 1: Model Initialization
```
[00:00] Loading Adult dataset...
[00:01] Preprocessing features...
[00:02] Training classifier...
[00:03] Selecting factual point: Person #1234
        - Current class: 0 (low income)
        - Target class: 1 (high income)
[00:04] Connecting to IBM Quantum...
[00:05] ✓ Connected to ibm_torino (31 qubits available)
```

#### Phase 2: QAOA Optimization (20 iterations)
```
[00:06] Starting QAOA optimization (max_iter=20)...

Iteration 1/20:
  [00:07] Building quantum circuit...
  [00:08] Submitting job to ibm_torino...
  [00:09] Job ID: abc123def456
  [00:10] Waiting in queue... (position: 5)
  [02:15] Job running on quantum hardware...
  [04:20] Job completed!
  [04:21] Collecting 8192 measurements...
  [04:22] Got 156 unique outcomes
  [04:23] Decoding features from measurement statistics...
          🔍 Decoding from 156 measurement outcomes (8192 total shots)
             Qubit |1⟩ probabilities: [0.52, 0.48, 0.63, ...]
            Categorical feature 0: bits=011 (probs=[0.52, 0.48, 0.63]) -> category=3
            Continuous feature 0: P(|1⟩)=0.6340 → θ=1.8454 rad → value=0.1746
            Continuous feature 1: P(|1⟩)=0.4177 → θ=1.4892 rad → value=-0.0523
            ...
          ✅ Decoded continuous values: [0.1746, -0.0523, 0.4234, -0.3067, 0.0341]
          ✅ Decoded categorical values: [3, 8, 0, 8, 0, 0, 0, 26]
  [04:24] Calculating loss...
          - Continuous distance: 1.2209
          - Categorical changes: 4
          - Classification loss: 0.23 (77% confidence for target class)
          - Total loss: 5.4509
  [04:25] COBYLA updating parameters...

Iteration 2/20:
  [04:26] Building quantum circuit with NEW parameters...
  [04:27] Submitting job to ibm_torino...
  [04:28] Job ID: ghi789jkl012
  [04:29] Waiting in queue... (position: 3)
  [06:34] Job running on quantum hardware...
  [08:39] Job completed!
  [08:40] Collecting 8192 measurements...
  [08:41] Got 142 unique outcomes
  [08:42] Decoding features...
          ✅ Decoded continuous values: [0.2134, -0.1245, 0.3892, -0.2456, 0.0892]
          ✅ Decoded categorical values: [3, 8, 0, 8, 0, 0, 0, 26]
  [08:43] Calculating loss...
          - Total loss: 5.1234
  [08:44] COBYLA updating parameters...

... (iterations 3-19 similar) ...

Iteration 20/20:
  [78:15] Building quantum circuit with optimized parameters...
  [78:16] Submitting job to ibm_torino...
  [78:17] Job ID: mno345pqr678
  [78:18] Waiting in queue... (position: 2)
  [80:23] Job running on quantum hardware...
  [82:28] Job completed!
  [82:29] Collecting 8192 measurements...
  [82:30] Got 134 unique outcomes
  [82:31] Decoding features...
          ✅ Decoded continuous values: [0.1892, -0.0678, 0.4123, -0.2934, 0.0456]
          ✅ Decoded categorical values: [5, 8, 0, 8, 0, 0, 0, 26]
  [82:32] Calculating loss...
          - Total loss: 4.8923 (BEST SO FAR!)
  [82:33] Optimization complete!
```

#### Phase 3: Final Counterfactual Generation
```
[82:34] Generating final counterfactual with optimized parameters...
[82:35] Building final quantum circuit...
[82:36] Submitting job to ibm_torino...
[82:37] Job ID: stu901vwx234
[82:38] Waiting in queue... (position: 1)
[84:43] Job running on quantum hardware...
[86:48] Job completed!
[86:49] Collecting 8192 measurements...
[86:50] Got 128 unique outcomes
[86:51] Using real quantum hardware - decoding continuous features from measurement statistics...
        🔍 Decoding from 128 measurement outcomes (8192 total shots)
           Qubit |1⟩ probabilities: [0.54, 0.51, 0.67, 0.72, 0.43, 0.48, 0.35, ...]
          Categorical feature 0: bits=101 (probs=[0.54, 0.51, 0.67]) -> category=5
          Categorical feature 1: bits=1000 (probs=[0.72, 0.43, 0.48, 0.35]) -> category=8
          ...
          Continuous feature 0: P(|1⟩)=0.6340 → θ=1.8454 rad → value=0.1746
          Continuous feature 1: P(|1⟩)=0.4177 → θ=1.4892 rad → value=-0.0523
          Continuous feature 2: P(|1⟩)=0.8289 → θ=2.2341 rad → value=0.4234
          Continuous feature 3: P(|1⟩)=0.2632 → θ=1.0892 rad → value=-0.3067
          Continuous feature 4: P(|1⟩)=0.5576 → θ=1.6234 rad → value=0.0341
        ✅ Decoded continuous values (from angles): [0.1746, -0.0523, 0.4234, -0.3067, 0.0341]
        ✅ Decoded categorical values: [5, 8, 0, 8, 0, 0, 0, 26]
```

#### Phase 4: Evaluation
```
[86:52] Evaluating counterfactual quality...
[86:53] Calculating validity metric...
        - Classifier prediction: class 1 (high income)
        - Confidence: 77.0%
        - ✅ VALID (matches target class)
[86:54] Calculating proximity metric...
        - Continuous distance: 1.2209
        - Categorical changes: 4
        - Proximity score: 0.54%
[86:55] Calculating sparsity metric...
        - Features changed: 9/13
        - Sparsity score: 30.77%
[86:56] Calculating plausibility metric...
        - KDE log-density: -2.3456
        - Plausibility score: 9.58%
[86:57] Calculating overall quality...
        - Overall score: 38.07%
        - Grade: F (Failed)

============================================================
📊 COUNTERFACTUAL EVALUATION METRICS
============================================================

✓ VALIDITY (Is counterfactual classified correctly?)
   Status: ✅ VALID
   Confidence: 77.0%
   Factual Class: 0
   Counterfactual Class: 1
   Target Class: 1

📏 PROXIMITY (How close to original?)
   Score: 0.5%
   Continuous Distance: 1.2209
   Categorical Changes: 4
   Total Distance: 5.2209

🎯 SPARSITY (How few features changed?)
   Score: 30.8%
   Features Changed: 9/13
   - Continuous: 5
   - Categorical: 4

🌍 PLAUSIBILITY (How realistic?)
   Score: 9.6%

⚖️  CONSTRAINTS
   Violations: 0
   Status: ✅ All Satisfied

============================================================
🏆 OVERALL QUALITY
   Score: 38.1%
   Grade: F (Failed)
============================================================
```

#### Phase 5: Saving Results
```
[86:58] Saving results to JSON...
[86:59] 💾 Results saved to: adult_counterfactual_results.json

[87:00] ✅ Complete! Total time: 87 minutes
        - Quantum jobs executed: 21
        - Total measurements: 172,032
        - Unique outcomes per job: ~130-160
        - Final counterfactual: VALID (77% confidence)
```

### 8.3 Summary Statistics

```
Total Execution Time: 87 minutes
├─ Queue time: ~40 minutes (varies)
├─ Quantum execution: ~42 minutes (21 jobs × 2 min each)
└─ Processing time: ~5 minutes

Quantum Resources Used:
├─ Circuit executions: 21
├─ Total shots: 172,032
├─ Qubits used: 31
└─ Circuit depth: ~150 gates

Data Collected:
├─ Unique bitstrings per job: 128-156
├─ Most common outcome frequency: 5-7%
├─ Measurement distribution: ~100-200 unique outcomes
└─ Statistical confidence: High (8192 shots per job)

Final Results:
├─ Continuous features: TRUE continuous values (not binary!)
├─ Categorical features: Decoded via majority voting
├─ Validity: 77% (VALID counterfactual)
├─ Overall quality: 38% (Grade F - needs improvement)
└─ JSON file: Complete results saved
```

---

## 9. Key Takeaways

### ✅ What Happens

1. **21 quantum circuits** are executed on ibm_torino
2. Each circuit is measured **8192 times** (shots)
3. Total: **172,032 measurements** collected
4. Each measurement gives a **31-bit string**
5. Measurements are aggregated into **counts dictionary**
6. **Angle estimation** recovers continuous values from probabilities
7. **Majority voting** decodes categorical features
8. **6 metrics** evaluate counterfactual quality
9. **JSON file** saves complete results

### ✅ Why It Works

- **Statistical averaging** over 8192 shots reduces noise
- **Angle estimation** uses quantum measurement theory
- **Multiple iterations** optimize QAOA parameters
- **Fallback mechanisms** ensure robustness
- **Comprehensive metrics** evaluate quality

### ✅ What You Get

- **True continuous values** (e.g., 0.1746, not just -1 or +1)
- **Interpretable counterfactuals** with feature changes
- **Quality metrics** showing validity, proximity, sparsity
- **JSON results** for further analysis
- **Quantum-accurate** decoding from real hardware

---

## 10. Troubleshooting

### Issue: Low Validity Score

**Cause**: Counterfactual not classified as target class  
**Solution**: Increase max_iter, adjust cost_strength, or use different factual point

### Issue: Low Proximity Score

**Cause**: Counterfactual too far from factual  
**Solution**: Increase proximity weight in loss function, reduce max_iter

### Issue: Low Sparsity Score

**Cause**: Too many features changed  
**Solution**: Add sparsity penalty to loss function, use feature selection

### Issue: Long Queue Times

**Cause**: High demand on IBM Quantum  
**Solution**: Use different backend, run during off-peak hours, or reduce max_iter

### Issue: Noisy Results

**Cause**: Quantum hardware errors  
**Solution**: Increase shots (e.g., 16384), use error mitigation, or test on simulator first

---

## 11. References

- **Code**: `qioi/binary_hybrid_model.py` (lines 431-540 for angle estimation)
- **Example**: `examples/adult_dataset_binary_hybrid_qaoa_real_hardware.py`
- **Docs**: `docs/CONTINUOUS_ANGLE_ESTIMATION.md`
- **Theory**: Nielsen & Chuang, "Quantum Computation and Quantum Information"

---

**Made with Bob** 🤖 | Last updated: 2025-11-09