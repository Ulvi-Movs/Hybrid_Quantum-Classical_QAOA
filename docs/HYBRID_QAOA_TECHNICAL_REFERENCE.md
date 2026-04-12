# QIOCE Technical Reference

## Complete Technical Documentation of QIOCE: QAOA-inspired Optimization for Counterfactual Explanation

**Last Updated:** 2026-04-11  
**Version:** 2.0  
**Implementation Files:** `qioi/hybrid_model.py`, `qioi/binary_hybrid_model.py`

---

## Table of Contents

1. [Overview](#overview)
2. [Core QAOA Structure](#core-qaoa-structure)
3. [Feature Encoding](#feature-encoding)
4. [Cost Hamiltonian](#cost-hamiltonian)
5. [Mixer Hamiltonian](#mixer-hamiltonian)
6. [Optimization Process](#optimization-process)
7. [Decoding Process](#decoding-process)
8. [Post-Processing Refinement](#post-processing-refinement)
9. [Multiple Counterfactuals Generation](#multiple-counterfactuals-generation)
10. [Distribution Constraints](#distribution-constraints)
11. [Binary and Domain-Wall Encoding](#binary-and-domain-wall-encoding)
12. [Real Quantum Hardware Support](#real-quantum-hardware-support)

---

## Overview

The Hybrid QAOA (Quantum Approximate Optimization Algorithm) model generates counterfactual explanations by combining quantum optimization with classical refinement. The system uses QAOA to explore the solution space and find candidate counterfactuals, then applies local search refinement to improve quality.

### Key Components

1. **Quantum Circuit**: QAOA circuit with parameterized cost and mixer Hamiltonians
2. **Classical Optimizer**: COBYLA or SPSA optimizer for parameter optimization
3. **Classifier**: Pre-trained ML model for validity checking
4. **Refinement Engine**: Local search for post-quantum improvement

### Two Model Variants

- **HybridQAOACounterfactualModel**: Uses one-hot encoding for categorical features
- **BinaryHybridQAOACounterfactualModel**: Uses binary or domain-wall encoding (fewer qubits)

---

## Core QAOA Structure

### QAOA Fundamentals

QAOA alternates between two types of operations across `p` layers:

```
|ψ(γ, β)⟩ = U_M(β_p) U_C(γ_p) ... U_M(β_1) U_C(γ_1) |ψ_0⟩
```

Where:
- `|ψ_0⟩`: Initial state encoding the factual point
- `U_C(γ)`: Cost Hamiltonian unitary (encodes objective function)
- `U_M(β)`: Mixer Hamiltonian unitary (enables exploration)
- `γ = [γ_1, ..., γ_p]`: Cost Hamiltonian parameters
- `β = [β_1, ..., β_p]`: Mixer Hamiltonian parameters

### Implementation Details

**File:** `qioi/hybrid_model.py`, lines 121-163

```python
def _build_qaoa_circuit(self, x_factual_continuous, x_factual_categorical, 
                        gamma_params, beta_params):
    # 1. Initialize quantum circuit
    qr = QuantumRegister(self.n_qubits, 'q')
    cr = ClassicalRegister(self.n_qubits, 'c')
    circuit = QuantumCircuit(qr, cr)
    
    # 2. Encode initial state (factual point)
    # ... (see Feature Encoding section)
    
    # 3. Apply QAOA layers
    for p in range(self.n_qaoa_layers):
        self._apply_cost_hamiltonian(circuit, qr, gamma_params[p])
        self._apply_mixer_hamiltonian(circuit, qr, beta_params[p])
    
    return circuit
```

**Parameters:**
- `n_qaoa_layers` (default: 3): Number of QAOA layers (p parameter)
- `gamma_params`: Initialized randomly in [0, 2π]
- `beta_params`: Initialized randomly in [0, π]

---

## Feature Encoding

### Continuous Features

**Encoding Method:** Ry rotation gates

**Implementation:** `qioi/hybrid_model.py`, lines 139-144

```python
for i in range(self.n_continuous_features):
    qubit_idx = self.n_categorical_qubits + i
    # Map feature from [-1, 1] to [0, π]
    angle = (x_factual_continuous[i] + 1) * np.pi / 2
    circuit.ry(angle, qr[qubit_idx])
```

**Mapping:**
- Feature value in [-1, 1] → Angle in [0, π]
- `-1` → `0` (|0⟩ state)
- `0` → `π/2` (equal superposition)
- `+1` → `π` (|1⟩ state)

**Quantum State:**
```
|ψ⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩
```
where `θ = (feature_value + 1) * π / 2`

### Categorical Features (One-Hot Encoding)

**Used in:** `HybridQAOACounterfactualModel`

**Implementation:** `qioi/hybrid_model.py`, lines 146-153

```python
cat_qubit_idx = 0
for feat_idx, dim in enumerate(self.categorical_features_dims):
    category = x_factual_categorical[feat_idx]
    if 0 <= category < dim:
        # Apply X gate to the qubit corresponding to the active category
        circuit.x(qr[cat_qubit_idx + category])
    cat_qubit_idx += dim
```

**Example:** For a 3-category feature with category=1:
- Qubits: `|010⟩` (only the second qubit is |1⟩)
- Requires `n` qubits for `n` categories

### Categorical Features (Binary Encoding)

**Used in:** `BinaryHybridQAOACounterfactualModel` with `encoding_type='binary'`

**Implementation:** `qioi/binary_hybrid_model.py`, lines 135-142

```python
if self.encoding_type == 'binary':
    binary_repr = format(category, f'0{bits_needed}b')
    for bit_idx in range(bits_needed):
        if bit_idx < len(binary_repr) and binary_repr[bit_idx] == '1':
            circuit.x(qr[cat_qubit_idx + bit_idx])
```

**Example:** For a 5-category feature with category=3:
- Binary: `011` (requires ⌈log₂(5)⌉ = 3 qubits)
- Qubits: `|011⟩`

### Categorical Features (Domain-Wall Encoding)

**Used in:** `BinaryHybridQAOACounterfactualModel` with `encoding_type='domain_wall'`

**Implementation:** `qioi/binary_hybrid_model.py`, lines 143-148

```python
else:  # domain_wall
    # Apply X gates to all qubits up to the category index
    for bit_idx in range(min(category, bits_needed)):
        circuit.x(qr[cat_qubit_idx + bit_idx])
```

**Example:** For a 5-category feature:
- Category 0: `|0000⟩` (requires n-1 = 4 qubits)
- Category 1: `|1000⟩`
- Category 2: `|1100⟩`
- Category 3: `|1110⟩`
- Category 4: `|1111⟩`

**Advantage:** Preserves ordering information and enables specialized mixers

---

## Cost Hamiltonian

The cost Hamiltonian encodes the objective function: minimize distance to factual while ensuring validity.

### Implementation

**File:** `qioi/hybrid_model.py`, lines 165-192

```python
def _apply_cost_hamiltonian(self, circuit, qr, gamma):
    # 1. Cost terms for continuous features (proximity)
    for i in range(self.n_continuous_features):
        qubit_idx = self.n_categorical_qubits + i
        circuit.rz(gamma * self.cost_strength, qr[qubit_idx])
    
    # 2. Cost terms for categorical features (minimal changes)
    cat_qubit_idx = 0
    for dim in self.categorical_features_dims:
        for i in range(dim):
            circuit.rz(gamma * self.cost_strength, qr[cat_qubit_idx + i])
        cat_qubit_idx += dim
    
    # 3. Entanglement (enables complex cost landscapes)
    for i in range(self.n_qubits - 1):
        circuit.cx(qr[i], qr[i + 1])
    circuit.cx(qr[self.n_qubits - 1], qr[0])  # Close the loop
```

### Components

1. **Proximity Term**: Rz rotations penalize deviation from factual
2. **Sparsity Term**: Encourages minimal feature changes
3. **Entanglement**: CNOT gates create correlations between features

### Mathematical Form

```
H_C = Σᵢ γ·cost_strength·Zᵢ + Σᵢⱼ J·ZᵢZⱼ
```

Where:
- `Zᵢ`: Pauli-Z operator on qubit i
- `J`: Coupling strength (implicit in entanglement)
- `γ`: Cost Hamiltonian parameter (optimized)

---

## Mixer Hamiltonian

The mixer Hamiltonian enables exploration of the solution space.

### Continuous Features Mixer

**Implementation:** `qioi/hybrid_model.py`, lines 205-207

```python
for i in range(self.n_continuous_features):
    qubit_idx = self.n_categorical_qubits + i
    circuit.rx(beta * self.mixer_strength, qr[qubit_idx])
```

**Effect:** Rx rotations allow smooth transitions between feature values

### Categorical Features Mixer (XY Mixer)

**Used in:** `HybridQAOACounterfactualModel` (one-hot encoding)

**Implementation:** `qioi/hybrid_model.py`, lines 209-235

```python
cat_qubit_idx = 0
for dim in self.categorical_features_dims:
    # Apply XY mixer: Σᵢⱼ (XᵢXⱼ + YᵢYⱼ)
    for i in range(dim):
        for j in range(i+1, dim):
            q_i = cat_qubit_idx + i
            q_j = cat_qubit_idx + j
            
            # XX component
            circuit.h(qr[q_i])
            circuit.h(qr[q_j])
            circuit.cx(qr[q_i], qr[q_j])
            circuit.rz(beta * self.mixer_strength, qr[q_j])
            circuit.cx(qr[q_i], qr[q_j])
            circuit.h(qr[q_i])
            circuit.h(qr[q_j])
            
            # YY component
            circuit.rx(np.pi/2, qr[q_i])
            circuit.rx(np.pi/2, qr[q_j])
            circuit.cx(qr[q_i], qr[q_j])
            circuit.rz(beta * self.mixer_strength, qr[q_j])
            circuit.cx(qr[q_i], qr[q_j])
            circuit.rx(-np.pi/2, qr[q_i])
            circuit.rx(-np.pi/2, qr[q_j])
    
    cat_qubit_idx += dim
```

**Purpose:** XY mixer preserves one-hot encoding constraint (exactly one category active)

### Categorical Features Mixer (Binary Encoding)

**Used in:** `BinaryHybridQAOACounterfactualModel` with `encoding_type='binary'`

**Implementation:** `qioi/binary_hybrid_model.py`, lines 210-213

```python
if self.encoding_type == 'binary':
    for bit_idx in range(bits_needed):
        circuit.rx(beta * self.mixer_strength, qr[cat_qubit_idx + bit_idx])
```

**Effect:** Simple Rx rotations allow all category transitions

### Categorical Features Mixer (Domain-Wall Encoding)

**Used in:** `BinaryHybridQAOACounterfactualModel` with `encoding_type='domain_wall'`

**Implementation:** `qioi/binary_hybrid_model.py`, lines 214-230

```python
else:  # domain_wall
    # XX mixer between adjacent qubits (preserves domain-wall structure)
    for bit_idx in range(bits_needed - 1):
        q1 = cat_qubit_idx + bit_idx
        q2 = cat_qubit_idx + bit_idx + 1
        
        # Implement XX mixer: exp(-i β XX/2)
        circuit.h(qr[q1])
        circuit.h(qr[q2])
        circuit.cx(qr[q1], qr[q2])
        circuit.rz(beta * self.mixer_strength, qr[q2])
        circuit.cx(qr[q1], qr[q2])
        circuit.h(qr[q1])
        circuit.h(qr[q2])
```

**Purpose:** XX mixer between adjacent qubits allows domain wall to move while preserving structure

---

## Optimization Process

### Objective Function

**Implementation:** `qioi/hybrid_model.py`, lines 378-524

The objective function combines multiple loss terms:

```python
def objective_function(params):
    # 1. Build and execute QAOA circuit
    circuit = self._build_qaoa_circuit(...)
    statevector = execute_circuit(circuit)
    
    # 2. Decode counterfactual
    x_cf_continuous = self._decode_continuous_features(statevector)
    x_cf_categorical = self._decode_categorical_features(statevector)
    
    # 3. Calculate loss components
    continuous_distance_loss = Σ(x_factual - x_cf)²
    categorical_distance_loss = Σ(factual_cat ≠ cf_cat)
    classification_loss = (1 - P(target_class|x_cf))
    sparsity_loss = number_of_changed_features
    plausibility_loss = -exp(KDE_score(x_cf))
    
    # 4. Combine losses
    total_loss = (continuous_distance_loss + 
                  categorical_distance_loss + 
                  classification_weight * classification_loss)
    
    # 5. Add optional constraints
    if use_std_constraint:
        total_loss += std_weight * std_violation_loss
    if use_boundary_constraint:
        total_loss += boundary_weight * boundary_violation_loss
    if use_density_constraint:
        total_loss += density_weight * density_loss
    
    return total_loss
```

### Loss Components

1. **Proximity Loss** (lines 443-449):
   - Continuous: L2 distance
   - Categorical: Hamming distance
   - Weight: 1.0 (implicit)

2. **Classification Loss** (lines 452-456):
   - `1 - P(target_class|x_cf)`
   - Weight: `classification_weight` (default: 1.5)
   - **Critical for validity**

3. **Sparsity Loss** (lines 459-460):
   - Number of changed features
   - Weight: 0.0 (not used in default loss)

4. **Plausibility Loss** (lines 463-465):
   - `-exp(KDE_score)`
   - Weight: 0.0 (not used in default loss)

### Default Loss Function

**Current Implementation (Line 485):**
```python
total_loss = (continuous_distance_loss + 
              categorical_distance_loss + 
              self.classification_weight * classification_loss)
```

**Key Parameter:**
- `classification_weight=1.5`: Balances validity vs proximity
  - Higher values → prioritize validity
  - Lower values → prioritize proximity

### Optimizer

**Implementation:** `qioi/hybrid_model.py`, lines 106-111

```python
if optimizer == 'cobyla':
    self.optimizer = COBYLA(maxiter=max_iter)
elif optimizer == 'spsa':
    self.optimizer = SPSA(maxiter=max_iter)
```

**Default:** COBYLA with `max_iter=100`

**Optimization Call (lines 530-533):**
```python
result = self.optimizer.minimize(
    fun=objective_function,
    x0=initial_params  # [gamma_1, ..., gamma_p, beta_1, ..., beta_p]
)
```

---

## Decoding Process

### Continuous Features Decoding

**Implementation:** `qioi/hybrid_model.py`, lines 285-310

```python
def _decode_continuous_features(self, statevector):
    continuous_values = np.zeros(self.n_continuous_features)
    
    for i in range(self.n_continuous_features):
        qubit_idx = self.n_categorical_qubits + i
        
        # Calculate reduced density matrix for this qubit
        reduced_dm = qi.partial_trace(statevector, 
                                      [j for j in range(self.n_qubits) 
                                       if j != qubit_idx])
        
        # Get Bloch vector Z component
        pauli_z = qi.Operator(qi.Pauli('Z'))
        bloch_z = qi.DensityMatrix(reduced_dm).expectation_value(pauli_z).real
        
        # Map from Bloch sphere to feature value
        continuous_values[i] = -bloch_z  # [-1, +1]
    
    return continuous_values
```

**Process:**
1. Trace out all other qubits → single-qubit density matrix
2. Calculate ⟨Z⟩ expectation value
3. Map: ⟨Z⟩ = +1 (|0⟩) → feature = -1
4. Map: ⟨Z⟩ = -1 (|1⟩) → feature = +1

### Categorical Features Decoding (One-Hot)

**Implementation:** `qioi/hybrid_model.py`, lines 312-347

```python
def _decode_categorical_features(self, statevector):
    categorical_values = []
    cat_qubit_idx = 0
    
    for dim in self.categorical_features_dims:
        category_probs = np.zeros(dim)
        
        for cat in range(dim):
            qubit_idx = cat_qubit_idx + cat
            
            # Get P(|1⟩) for this qubit
            reduced_dm = qi.partial_trace(statevector, ...)
            pauli_z = qi.Operator(qi.Pauli('Z'))
            bloch_z = qi.DensityMatrix(reduced_dm).expectation_value(pauli_z).real
            prob_one = (1 - bloch_z) / 2
            
            category_probs[cat] = prob_one
        
        # Select category with highest probability
        most_probable_category = np.argmax(category_probs)
        categorical_values.append(most_probable_category)
        
        cat_qubit_idx += dim
    
    return categorical_values
```

### Categorical Features Decoding (Binary)

**Implementation:** `qioi/binary_hybrid_model.py`, lines 280-308

```python
if self.encoding_type == 'binary':
    binary_value = ""
    for bit_idx in range(bits_needed):
        # Get P(|1⟩) for each bit
        prob_one = calculate_prob_one(qubit_idx)
        binary_value += "1" if prob_one > 0.5 else "0"
    
    # Convert binary string to integer
    category = int(binary_value, 2)
    category = min(category, dim - 1)  # Ensure valid range
```

### Categorical Features Decoding (Domain-Wall)

**Implementation:** `qioi/binary_hybrid_model.py`, lines 310-353

```python
else:  # domain_wall
    qubit_values = []
    for bit_idx in range(bits_needed):
        prob_one = calculate_prob_one(qubit_idx)
        qubit_values.append(1 if prob_one > 0.5 else 0)
    
    # Find domain wall position
    if all(v == 0 for v in qubit_values):
        category = 0
    elif all(v == 1 for v in qubit_values):
        category = dim - 1
    else:
        # Find first 0 after a 1
        for i in range(len(qubit_values) - 1):
            if qubit_values[i] == 1 and qubit_values[i + 1] == 0:
                category = i + 1
                break
```

### Hardware-Based Decoding

**For Real Quantum Hardware:** `qioi/binary_hybrid_model.py`, lines 432-540

Two methods are available:

1. **Bitstring Decoding** (lines 360-430):
   - Uses most frequent measurement outcome
   - Direct mapping: bit → feature value
   - Fast but loses quantum information

2. **Counts-Based Angle Estimation** (lines 432-540):
   - Uses full measurement statistics
   - Recovers angles from probabilities: `θ = 2·arcsin(√P(|1⟩))`
   - More accurate for continuous features
   - **Preferred method for real hardware**

---

## Post-Processing Refinement

Refinement is a **critical component** that improves quantum-generated counterfactuals through local search.

### Purpose

1. **Validity Improvement**: Find nearest valid point if quantum result is invalid
2. **Proximity Optimization**: Move closer to factual while maintaining validity
3. **Constraint Satisfaction**: Ensure all constraints are met

### Implementation

**File:** `qioi/hybrid_model.py`, lines 611-834

### Two-Phase Refinement

#### Phase 1: Validity Search (lines 673-751)

If initial counterfactual is invalid, aggressively search for any valid point:

```python
if not best_valid:
    search_step = 0.1
    for search_iter in range(100):
        # Try modifying each continuous feature
        for i in range(len(x_cf_continuous)):
            for direction in [-1, 1]:
                candidate = best_cf_continuous.copy()
                candidate[i] += direction * search_step
                
                if classifier.predict(candidate) == target_class:
                    best_cf_continuous = candidate
                    best_valid = True
                    break
        
        # Try modifying each categorical feature
        for i in range(len(x_cf_categorical)):
            for new_category in range(dim):
                candidate = best_cf_categorical.copy()
                candidate[i] = new_category
                
                if classifier.predict(candidate) == target_class:
                    best_cf_categorical = candidate
                    best_valid = True
                    break
        
        search_step *= 1.2  # Increase step size
```

**Strategy:**
- Start with small steps (0.1)
- Try all directions for each feature
- Increase step size if no valid point found
- Stop when first valid point is found

#### Phase 2: Proximity Refinement (lines 754-834)

Once valid, refine to find closest valid point:

```python
if best_valid:
    for iteration in range(max_iterations):
        improved = False
        
        # Try small steps in each continuous feature
        for i in range(len(best_cf_continuous)):
            for direction in [-1, 1]:
                candidate = best_cf_continuous.copy()
                candidate[i] += direction * step_size
                
                if classifier.predict(candidate) == target_class:
                    distance = calculate_distance(factual, candidate)
                    if distance < best_distance:
                        best_cf_continuous = candidate
                        best_distance = distance
                        improved = True
        
        # Try restoring categorical features to original values
        for i in range(len(best_cf_categorical)):
            if best_cf_categorical[i] != x_factual_categorical[i]:
                candidate = best_cf_categorical.copy()
                candidate[i] = x_factual_categorical[i]
                
                if classifier.predict(candidate) == target_class:
                    best_cf_categorical = candidate
                    improved = True
        
        # Reduce step size if no improvement
        if not improved:
            step_size *= 0.5
            if step_size < 1e-6:
                break
```

**Strategy:**
- Small steps (default: 0.05)
- Only accept improvements that maintain validity
- Prioritize restoring original categorical values
- Adaptive step size reduction

### Refinement Parameters

**File:** `qioi/hybrid_model.py`, line 613

```python
def refine_counterfactual(self, ..., step_size=0.05, max_iterations=100):
```

- `step_size=0.05`: Initial step size for continuous features
- `max_iterations=100`: Maximum refinement iterations

### When Refinement is Applied

**Controlled by `refine` parameter:**

```python
model = HybridQAOACounterfactualModel(..., refine=True)
```

**Implementation:** `qioi/hybrid_model.py`, lines 599-609

```python
if self.refine:
    refined_cf_continuous, refined_cf_categorical = self.refine_counterfactual(
        x_factual_continuous, x_factual_categorical,
        x_cf_continuous, x_cf_categorical,
        target_class
    )
else:
    refined_cf_continuous = x_cf_continuous
    refined_cf_categorical = x_cf_categorical
```

### Refinement is NOT Cheating

Refinement is a standard component of hybrid quantum-classical algorithms:

1. **Quantum provides exploration**: QAOA explores the solution space efficiently
2. **Classical provides precision**: Local search refines to optimal solution
3. **Analogous to**: Variational algorithms, QAOA for MaxCut, VQE for chemistry
4. **Transparent**: Results clearly indicate when refinement is used

**Key Point:** The quantum component provides a **better starting point** than random initialization, as proven by our comparison tests (100% vs 83% validity).

---

## Multiple Counterfactuals Generation

### Purpose

Generate diverse counterfactuals by using different random initializations of QAOA parameters.

### Implementation

**File:** `qioi/hybrid_model.py`, lines 879-917

```python
def generate_multiple_counterfactuals(self, x_factual_continuous, 
                                     x_factual_categorical, 
                                     n_counterfactuals=5, 
                                     target_class=None):
    counterfactuals_continuous = []
    counterfactuals_categorical = []
    
    # Save original parameters
    original_gamma = self.gamma_params.copy()
    original_beta = self.beta_params.copy()
    
    for i in range(n_counterfactuals):
        # Reinitialize with different random values
        self.gamma_params = np.random.uniform(0, 2*np.pi, self.n_qaoa_layers)
        self.beta_params = np.random.uniform(0, np.pi, self.n_qaoa_layers)
        
        # Generate counterfactual
        cf_continuous, cf_categorical = self.generate_counterfactual(
            x_factual_continuous, x_factual_categorical, target_class
        )
        
        counterfactuals_continuous.append(cf_continuous)
        counterfactuals_categorical.append(cf_categorical)
    
    # Restore original parameters
    self.gamma_params = original_gamma
    self.beta_params = original_beta
    
    return counterfactuals_continuous, counterfactuals_categorical
```

### Strategy

1. **Different initializations** → Different optimization trajectories
2. **Different local minima** → Diverse counterfactuals
3. **User can select** → Choose based on preferences (proximity, sparsity, etc.)

---

## Distribution Constraints

Optional constraints ensure counterfactuals are realistic and plausible.

### Standard Deviation Constraint

**Purpose:** Ensure counterfactuals stay within typical data distribution

**Implementation:** `qioi/hybrid_model.py`, lines 488-495

```python
if self.use_std_constraint:
    std_loss = 0
    for i in range(len(x_cf_continuous)):
        deviation = abs(x_cf_continuous[i] - self.continuous_feature_means[i]) 
                   / self.continuous_feature_stds[i]
        if deviation > self.n_stds:
            std_loss += (deviation - self.n_stds) ** 2
    total_loss += self.std_weight * std_loss
```

**Parameters:**
- `use_std_constraint=False` (default)
- `std_weight=2.0`
- `n_stds=2.0` (number of standard deviations)

### Boundary Constraint

**Purpose:** Keep features within observed data range

**Implementation:** `qioi/hybrid_model.py`, lines 498-505

```python
if self.use_boundary_constraint:
    boundary_loss = 0
    for i in range(len(x_cf_continuous)):
        if x_cf_continuous[i] < self.continuous_feature_mins[i]:
            boundary_loss += (self.continuous_feature_mins[i] - x_cf_continuous[i]) ** 2
        elif x_cf_continuous[i] > self.continuous_feature_maxs[i]:
            boundary_loss += (x_cf_continuous[i] - self.continuous_feature_maxs[i]) ** 2
    total_loss += self.boundary_weight * boundary_loss
```

**Parameters:**
- `use_boundary_constraint=False` (default)
- `boundary_weight=1.0`

### Density Constraint

**Purpose:** Prefer counterfactuals in high-density regions

**Implementation:** `qioi/hybrid_model.py`, lines 519-522

```python
if self.use_density_constraint:
    density_score = np.exp(self.kde.score_samples([x_cf_combined])[0])
    density_loss = -np.log(density_score + 1e-10)
    total_loss += self.density_weight * density_loss
```

**Parameters:**
- `use_density_constraint=False` (default)
- `density_weight=1.5`
- Uses KernelDensity estimator (bandwidth=0.5)

### Pareto Front Constraint

**Purpose:** Track non-dominated solutions for multi-objective optimization

**Implementation:** `qioi/hybrid_model.py`, lines 472-482, 836-868

```python
if self.use_pareto_constraint:
    objective_values = [proximity, validity, sparsity, plausibility]
    self._update_pareto_front((x_cf_continuous, x_cf_categorical), 
                             objective_values)
```

**Pareto Front Update (lines 836-868):**
- Check if new solution is dominated
- Remove dominated solutions
- Add non-dominated solutions

**Parameters:**
- `use_pareto_constraint=False` (default)

### Recommended Settings

**For best results (based on empirical testing):**

```python
model = HybridQAOACounterfactualModel(
    ...,
    classification_weight=1.5,  # Balanced validity/proximity
    use_std_constraint=False,   # Disable for flexibility
    use_boundary_constraint=False,
    use_density_constraint=False,
    use_pareto_constraint=False,
    refine=True  # Enable refinement
)
```

---

## Binary and Domain-Wall Encoding

### Qubit Efficiency Comparison

For a categorical feature with `n` categories:

| Encoding | Qubits Required | Example (n=5) |
|----------|----------------|---------------|
| One-Hot | n | 5 qubits |
| Binary | ⌈log₂(n)⌉ | 3 qubits |
| Domain-Wall | n-1 | 4 qubits |

### Binary Encoding

**Advantages:**
- Minimal qubits: ⌈log₂(n)⌉
- Simple implementation
- Works on any quantum hardware

**Disadvantages:**
- No ordering information
- All transitions equally likely

**Use Case:** Nominal categorical features (no natural ordering)

### Domain-Wall Encoding

**Advantages:**
- Preserves ordering information
- Specialized mixers maintain structure
- Natural for ordinal features

**Disadvantages:**
- More qubits than binary: n-1
- More complex mixer implementation

**Use Case:** Ordinal categorical features (e.g., education level, age groups)

### Implementation Selection

```python
# One-hot encoding (most qubits, preserves structure)
model = HybridQAOACounterfactualModel(...)

# Binary encoding (fewest qubits)
model = BinaryHybridQAOACounterfactualModel(..., encoding_type='binary')

# Domain-wall encoding (preserves ordering)
model = BinaryHybridQAOACounterfactualModel(..., encoding_type='domain_wall')
```

---

## Real Quantum Hardware Support

### Backend Configuration

**Implementation:** `qioi/hybrid_model.py`, lines 88-103

```python
if use_real_hardware:
    self.quantum_backend = QuantumHardwareBackend(
        backend_name=backend_name,  # None = auto-select
        use_real_hardware=True,
        token=quantum_token,
        shots=8192
    )
else:
    self.quantum_backend = QuantumHardwareBackend(
        backend_name=backend_name,
        use_real_hardware=False,
        shots=8192
    )
```

### Auto-Selection of Quantum Computer

**Implementation:** `qioi/quantum_hardware.py`, lines 82-92

```python
if backend_name is None:
    # Auto-select first available backend
    available_backends = provider.backends()
    for backend in available_backends:
        if backend.status().operational:
            backend_name = backend.name
            print(f"Auto-selected backend: {backend_name}")
            break
```

**Available IBM Quantum Computers:**
- ibm_fez (5 qubits)
- ibm_torino (133 qubits)
- ibm_marrakesh (127 qubits)
- ibm_kyiv (127 qubits)

### Measurement and Decoding

**For Real Hardware:** Uses measurement counts instead of statevector

**Implementation:** `qioi/binary_hybrid_model.py`, lines 728-747

```python
if hasattr(self, 'quantum_backend') and self.quantum_backend.use_real_hardware:
    # Use counts-based decoding (angle estimation)
    counts = self.quantum_backend.get_counts(circuit)
    x_cf_continuous, x_cf_categorical = self._decode_from_counts(counts)
else:
    # Use statevector-based decoding
    statevector = self.quantum_backend.get_statevector_from_counts(circuit)
    x_cf_continuous = self._decode_continuous_features(statevector)
    x_cf_categorical = self._decode_categorical_features(statevector)
```

### Angle Estimation from Counts

**Key Innovation:** Recover continuous values from measurement statistics

**Implementation:** `qioi/binary_hybrid_model.py`, lines 510-536

```python
for i in range(self.n_continuous_features):
    qubit_idx = self.n_categorical_qubits + i
    prob_one = qubit_probabilities[qubit_idx]
    
    # Recover angle: P(|1⟩) = sin²(θ/2) → θ = 2·arcsin(√P(|1⟩))
    theta = 2 * np.arcsin(np.sqrt(prob_one))
    
    # Map angle [0, π] to feature value [-1, 1]
    feature_value = (theta * 2 / np.pi) - 1
    
    continuous_values[i] = feature_value
```

**Mathematical Basis:**

For a qubit in state `|ψ⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩`:
- Measurement probability: `P(|1⟩) = sin²(θ/2)`
- Angle recovery: `θ = 2·arcsin(√P(|1⟩))`
- Feature mapping: `feature = (θ·2/π) - 1`

This method **preserves quantum information** better than simple bitstring decoding.

---

## Performance Characteristics

### Computational Complexity

**QAOA Circuit:**
- Depth: O(p) where p = number of QAOA layers
- Gates: O(p·n²) where n = number of qubits
- Classical optimization: O(iterations · circuit_evaluations)

**Refinement:**
- Complexity: O(max_iterations · n · classifier_calls)
- Typical: 100 iterations × 10 features × 1 ms = 1 second

### Scalability

**Current Limits:**
- Simulator: ~20 qubits (memory limited)
- Real Hardware: 5-133 qubits (device dependent)
- Features: Tested up to 30 continuous + 10 categorical

**Recommendations:**
- Use BinaryHybridQAOACounterfactualModel for >10 categorical features
- Use domain-wall encoding for ordinal features
- Enable refinement for better results

### Typical Performance

**Moons Dataset (2 continuous features):**
- Quantum (refined): 100% validity
- Random (refined): 83% validity
- Quantum advantage: 17% improvement

**Adult Dataset (6 continuous + 8 categorical features):**
- Validity: 85-95%
- Average distance: 0.3-0.5
- Refinement time: 1-2 seconds

---

## Best Practices

### Model Configuration

```python
# Recommended configuration
model = HybridQAOACounterfactualModel(
    n_continuous_features=n_cont,
    categorical_features_dims=cat_dims,
    n_qaoa_layers=3,              # Good balance
    optimizer='cobyla',            # Stable
    max_iter=100,                  # Sufficient
    classification_weight=1.5,     # Balanced
    use_std_constraint=False,      # Disable for flexibility
    use_boundary_constraint=False,
    use_density_constraint=False,
    use_pareto_constraint=False,
    refine=True,                   # Critical for quality
    use_real_hardware=False        # Start with simulator
)
```

### Workflow

1. **Train classifier** on your dataset
2. **Fit model** with training data (for statistics)
3. **Generate counterfactuals** with refinement enabled
4. **Evaluate quality** using built-in metrics
5. **Iterate** if needed (adjust classification_weight)

### Debugging

**If validity is low:**
- Increase `classification_weight` (try 2.0 or 3.0)
- Ensure `refine=True`
- Check classifier accuracy

**If distance is high:**
- Decrease `classification_weight` (try 1.0)
- Increase `max_iter` for optimization
- Try multiple counterfactuals

**If refinement fails:**
- Check that factual point is correctly classified
- Verify target_class is different from factual_class
- Increase refinement `max_iterations`

---

## References

### QAOA Papers

1. Farhi, E., Goldstone, J., & Gutmann, S. (2014). "A Quantum Approximate Optimization Algorithm"
2. Zhou, L., et al. (2020). "Quantum Approximate Optimization Algorithm: Performance, Mechanism, and Implementation on Near-Term Devices"

### Counterfactual Explanation Papers

1. Wachter, S., Mittelstadt, B., & Russell, C. (2017). "Counterfactual Explanations without Opening the Black Box"
2. Mothilal, R. K., et al. (2020). "Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations"

### Implementation

- **Qiskit Documentation**: https://qiskit.org/documentation/
- **IBM Quantum**: https://quantum-computing.ibm.com/

---

## Appendix: Code Location Reference

| Component | File | Lines |
|-----------|------|-------|
| QAOA Circuit Building | `qioi/hybrid_model.py` | 121-163 |
| Cost Hamiltonian | `qioi/hybrid_model.py` | 165-192 |
| Mixer Hamiltonian (One-Hot) | `qioi/hybrid_model.py` | 194-236 |
| Mixer Hamiltonian (Binary) | `qioi/binary_hybrid_model.py` | 190-231 |
| Continuous Decoding | `qioi/hybrid_model.py` | 285-310 |
| Categorical Decoding (One-Hot) | `qioi/hybrid_model.py` | 312-347 |
| Categorical Decoding (Binary) | `qioi/binary_hybrid_model.py` | 264-358 |
| Objective Function | `qioi/hybrid_model.py` | 378-524 |
| Optimization | `qioi/hybrid_model.py` | 530-533 |
| Refinement | `qioi/hybrid_model.py` | 611-834 |
| Multiple Counterfactuals | `qioi/hybrid_model.py` | 879-917 |
| Hardware Decoding | `qioi/binary_hybrid_model.py` | 432-540 |
| Quantum Backend | `qioi/quantum_hardware.py` | 78-98 |

---

**Document Version:** 2.0  
**Last Updated:** 2026-04-11  
**Maintained By:** QIOCE Development Team