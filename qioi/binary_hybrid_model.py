"""
Binary/Domain-Wall-encoded Hybrid QAOA-based QIOI model implementation for counterfactual generation.
"""

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator as Aer
from qiskit.quantum_info import Statevector
from qiskit_optimization.optimizers import COBYLA, SPSA
from sklearn.base import BaseEstimator
from sklearn.neighbors import KernelDensity
import qiskit.quantum_info as qi

from .hybrid_model import HybridQAOACounterfactualModel


class BinaryHybridQAOACounterfactualModel(HybridQAOACounterfactualModel):
    """
    Binary/Domain-Wall-encoded Hybrid QAOA-based model for generating counterfactuals.
    This model uses either binary or domain-wall encoding for categorical features, which reduces the number of qubits needed.
    
    Binary encoding: Uses log2(n) qubits to represent n categories
    Domain-wall encoding: Uses n-1 qubits to represent n categories, where the position of the domain wall (transition from 0 to 1) indicates the category
    """
    
    def __init__(self, n_continuous_features, categorical_features_dims, n_qaoa_layers=3,
                 optimizer='cobyla', max_iter=100, mixer_strength=1.0, cost_strength=1.0,
                 classification_weight=3.0, use_std_constraint=False, use_boundary_constraint=False,
                 use_density_constraint=False, use_pareto_constraint=False, std_weight=2.0,
                 boundary_weight=1.0, density_weight=1.5, n_stds=2.0, classifier=None, refine=False,
                 use_two_step_optimization=True, step2_max_iter=50,
                 encoding_type='binary', use_real_hardware=False, quantum_token=None, backend_name='aer_simulator'):
        """
        Initialize the hybrid QAOA counterfactual model with binary or domain-wall encoding.
        
        Args:
            n_continuous_features: Number of continuous input features
            categorical_features_dims: List of dimensions for each categorical feature
            n_qaoa_layers: Number of QAOA layers (p parameter in QAOA)
            optimizer: Optimization algorithm ('cobyla' or 'spsa')
            max_iter: Maximum number of optimization iterations (Step 1)
            mixer_strength: Strength parameter for the mixer Hamiltonians
            cost_strength: Strength parameter for the cost Hamiltonian
            use_std_constraint: Whether to use standard deviation constraint
            use_boundary_constraint: Whether to use boundary constraint
            use_density_constraint: Whether to use density-based constraint
            use_pareto_constraint: Whether to use Pareto front constraint for multi-objective optimization
            std_weight: Weight for standard deviation constraint
            boundary_weight: Weight for boundary constraint
            density_weight: Weight for density constraint
            n_stds: Number of standard deviations for constraint
            classifier: Pre-trained classifier
            refine: Whether to use local search refinement
            use_two_step_optimization: Whether to use two-step optimization (Step 1: validity, Step 2: quality)
            step2_max_iter: Maximum iterations for Step 2 optimization
            encoding_type: Type of encoding for categorical features ('binary' or 'domain_wall')
        """
        # Call the parent class constructor
        super().__init__(
            n_continuous_features=n_continuous_features,
            categorical_features_dims=categorical_features_dims,
            n_qaoa_layers=n_qaoa_layers,
            optimizer=optimizer,
            max_iter=max_iter,
            mixer_strength=mixer_strength,
            cost_strength=cost_strength,
            classification_weight=classification_weight,
            use_std_constraint=use_std_constraint,
            use_boundary_constraint=use_boundary_constraint,
            use_density_constraint=use_density_constraint,
            use_pareto_constraint=use_pareto_constraint,
            std_weight=std_weight,
            boundary_weight=boundary_weight,
            density_weight=density_weight,
            n_stds=n_stds,
            classifier=classifier,
            refine=refine,
            use_two_step_optimization=use_two_step_optimization,
            step2_max_iter=step2_max_iter,
            use_real_hardware=use_real_hardware,
            quantum_token=quantum_token,
            backend_name=backend_name
        )
        
        # Store the encoding type
        self.encoding_type = encoding_type
        if encoding_type not in ['binary', 'domain_wall']:
            raise ValueError("encoding_type must be either 'binary' or 'domain_wall'")
        
        # Calculate the number of qubits needed based on the encoding type
        self.bits_per_feature = []
        self.n_categorical_qubits = 0
        
        for dim in categorical_features_dims:
            if encoding_type == 'binary':
                # Binary encoding: log2(dim) bits
                bits_needed = int(np.ceil(np.log2(dim)))
            else:  # domain_wall
                # Domain-wall encoding: dim-1 bits
                bits_needed = dim - 1
                
            self.bits_per_feature.append(bits_needed)
            self.n_categorical_qubits += bits_needed
            
        # Update the total number of qubits
        self.n_qubits = self.n_categorical_qubits + self.n_continuous_features
        
    def _build_qaoa_circuit(self, x_factual_continuous, x_factual_categorical, gamma_params, beta_params):
        """
        Build a QAOA circuit for counterfactual generation with binary or domain-wall encoding for categorical features.
        
        Args:
            x_factual_continuous: Continuous features of the factual point
            x_factual_categorical: Categorical features of the factual point
            gamma_params: Parameters for cost Hamiltonian
            beta_params: Parameters for mixer Hamiltonian
            
        Returns:
            QuantumCircuit: The constructed QAOA circuit
        """
        qr = QuantumRegister(self.n_qubits, 'q')
        cr = ClassicalRegister(self.n_qubits, 'c')
        circuit = QuantumCircuit(qr, cr)
        
        # 1. Prepare initial state
        # For continuous features: Encode using Ry rotations
        for i in range(self.n_continuous_features):
            qubit_idx = self.n_categorical_qubits + i
            # Map feature from [-1, 1] to [0, π]
            angle = (x_factual_continuous[i] + 1) * np.pi / 2
            circuit.ry(angle, qr[qubit_idx])
        
        # For categorical features: Use the specified encoding
        cat_qubit_idx = 0
        for feat_idx, dim in enumerate(self.categorical_features_dims):
            category = int(x_factual_categorical[feat_idx])
            bits_needed = self.bits_per_feature[feat_idx]
            
            if self.encoding_type == 'binary':
                # Binary encoding: Convert category to binary representation
                binary_repr = format(category, f'0{bits_needed}b')
                
                # Apply X gates to qubits corresponding to 1s in the binary representation
                for bit_idx in range(bits_needed):
                    if bit_idx < len(binary_repr) and binary_repr[bit_idx] == '1':
                        circuit.x(qr[cat_qubit_idx + bit_idx])
            else:  # domain_wall
                # Domain-wall encoding: Apply X gates to all qubits up to the category index
                # For category k, qubits 0 to k-1 are set to 1 (domain wall at position k)
                for bit_idx in range(min(category, bits_needed)):
                    circuit.x(qr[cat_qubit_idx + bit_idx])
                    
            cat_qubit_idx += bits_needed
        
        # 2. Apply QAOA layers
        for p in range(self.n_qaoa_layers):
            # Apply cost Hamiltonian
            self._apply_cost_hamiltonian(circuit, qr, gamma_params[p])
            
            # Apply mixer Hamiltonian
            self._apply_mixer_hamiltonian(circuit, qr, beta_params[p])
        
        return circuit
    
    def _apply_cost_hamiltonian(self, circuit, qr, gamma):
        """
        Apply the cost Hamiltonian for the QAOA circuit.
        The cost Hamiltonian encodes the objective function (distance + classification).
        
        Args:
            circuit: Quantum circuit to modify
            qr: Quantum register
            gamma: Cost Hamiltonian parameter
        """
        # 1. Cost terms for continuous features (encourage proximity to factual)
        for i in range(self.n_continuous_features):
            qubit_idx = self.n_categorical_qubits + i
            # Apply Rz rotation proportional to gamma
            circuit.rz(gamma * self.cost_strength, qr[qubit_idx])
        
        # 2. Cost terms for categorical features (encourage minimal changes)
        cat_qubit_idx = 0
        for bits_needed in self.bits_per_feature:
            # Apply cost to each qubit in the representation
            for bit_idx in range(bits_needed):
                circuit.rz(gamma * self.cost_strength, qr[cat_qubit_idx + bit_idx])
            cat_qubit_idx += bits_needed
        
        # 3. Add entanglement between qubits to enable complex cost landscapes
        for i in range(self.n_qubits - 1):
            circuit.cx(qr[i], qr[i + 1])
        circuit.cx(qr[self.n_qubits - 1], qr[0])  # Close the loop
    
    def _apply_mixer_hamiltonian(self, circuit, qr, beta):
        """
        Apply the mixer Hamiltonian for the QAOA circuit.
        The mixer depends on the encoding type:
        - For binary encoding: simple X rotations for all qubits
        - For domain-wall encoding: specialized mixers that flip adjacent domain walls
        
        Args:
            circuit: Quantum circuit to modify
            qr: Quantum register
            beta: Mixer Hamiltonian parameter
        """
        # 1. Mixer for continuous features (simple X rotations)
        for i in range(self.n_continuous_features):
            qubit_idx = self.n_categorical_qubits + i
            circuit.rx(beta * self.mixer_strength, qr[qubit_idx])
        
        # 2. Mixer for categorical features (depends on encoding)
        cat_qubit_idx = 0
        for feat_idx, bits_needed in enumerate(self.bits_per_feature):
            if self.encoding_type == 'binary':
                # Binary encoding: simple X rotations
                for bit_idx in range(bits_needed):
                    circuit.rx(beta * self.mixer_strength, qr[cat_qubit_idx + bit_idx])
            else:  # domain_wall
                # Domain-wall encoding: specialized mixers that flip adjacent domain walls
                # This preserves the domain-wall structure (at most one 0->1 transition)
                for bit_idx in range(bits_needed - 1):
                    # Apply XX mixer between adjacent qubits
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
                    
            cat_qubit_idx += bits_needed
    
    def _decode_continuous_features(self, statevector):
        """
        Decode continuous features from the statevector.
        
        Args:
            statevector: Quantum state vector
            
        Returns:
            continuous_values: Array of continuous feature values
        """
        continuous_values = np.zeros(self.n_continuous_features)
        
        for i in range(self.n_continuous_features):
            qubit_idx = self.n_categorical_qubits + i
            
            # Calculate reduced density matrix for this qubit
            reduced_dm = qi.partial_trace(statevector, [j for j in range(self.n_qubits) if j != qubit_idx])
            
            # Get Bloch vector components using a safer approach
            # Create a 2x2 Pauli Z matrix
            pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
            
            # Calculate expectation value directly
            dm_matrix = reduced_dm.data
            bloch_z = np.real(np.trace(dm_matrix @ pauli_z))
            
            # Map from Bloch sphere Z component to feature value in [-1, 1]
            continuous_values[i] = -bloch_z  # -1 (|0⟩) to +1 (|1⟩)
        
        return continuous_values
    
    def _decode_categorical_features(self, statevector):
        """
        Decode categorical features from the statevector using the specified encoding.
        
        Args:
            statevector: Quantum state vector
            
        Returns:
            categorical_values: List of most probable category for each categorical feature
        """
        categorical_values = []
        cat_qubit_idx = 0
        
        for feat_idx, dim in enumerate(self.categorical_features_dims):
            bits_needed = self.bits_per_feature[feat_idx]
            
            if self.encoding_type == 'binary':
                # Binary encoding: Decode binary representation
                binary_value = ""
                
                # Determine the most probable binary value for each qubit
                for bit_idx in range(bits_needed):
                    qubit_idx = cat_qubit_idx + bit_idx
                    
                    # Get the probability of this qubit being in state |1⟩
                    reduced_dm = qi.partial_trace(statevector, [j for j in range(self.n_qubits) if j != qubit_idx])
                    
                    # Create a 2x2 Pauli Z matrix
                    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
                    
                    # Calculate expectation value directly
                    dm_matrix = reduced_dm.data
                    bloch_z = np.real(np.trace(dm_matrix @ pauli_z))
                    
                    prob_one = (1 - bloch_z) / 2
                    
                    # Add the most probable bit value to the binary string
                    binary_value += "1" if prob_one > 0.5 else "0"
                
                # Convert binary string to integer
                category = int(binary_value, 2)
                
                # Ensure the category is within the valid range
                if category >= dim:
                    category = dim - 1
                    
            else:  # domain_wall
                # Domain-wall encoding: Find the position of the domain wall (0->1 transition)
                qubit_values = []
                
                # Get the most probable value for each qubit
                for bit_idx in range(bits_needed):
                    qubit_idx = cat_qubit_idx + bit_idx
                    
                    # Get the probability of this qubit being in state |1⟩
                    reduced_dm = qi.partial_trace(statevector, [j for j in range(self.n_qubits) if j != qubit_idx])
                    
                    # Create a 2x2 Pauli Z matrix
                    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
                    
                    # Calculate expectation value directly
                    dm_matrix = reduced_dm.data
                    bloch_z = np.real(np.trace(dm_matrix @ pauli_z))
                    
                    prob_one = (1 - bloch_z) / 2
                    
                    # Determine the most probable value
                    qubit_values.append(1 if prob_one > 0.5 else 0)
                
                # Find the position of the domain wall (0->1 transition)
                # If all qubits are 0, category is 0
                # If all qubits are 1, category is dim-1
                # Otherwise, category is the position of the first 0 after a 1
                if all(v == 0 for v in qubit_values):
                    category = 0
                elif all(v == 1 for v in qubit_values):
                    category = dim - 1
                else:
                    # Find the first 0 after a 1
                    for i in range(len(qubit_values) - 1):
                        if qubit_values[i] == 1 and qubit_values[i + 1] == 0:
                            category = i + 1
                            break
                    else:
                        # If no transition found, count the number of 1s
                        category = sum(qubit_values)
                        
                # Ensure the category is within the valid range
                if category >= dim:
                    category = dim - 1
                
            categorical_values.append(category)
            cat_qubit_idx += bits_needed
        
        return np.array(categorical_values) #categorical_values
    
    def _decode_from_bitstring(self, bitstring):
        """
        Decode features directly from a measurement bitstring.
        This is used when running on real hardware where we get measurement outcomes.
        
        Args:
            bitstring: Binary string from measurement (e.g., '01000010000')
            
        Returns:
            tuple: (continuous_values, categorical_values)
                - continuous_values: Array of continuous feature values in [-1, 1]
                - categorical_values: List of categorical feature indices
        """
        # Clean the bitstring (remove spaces and non-binary characters)
        clean_bitstring = ''.join(c for c in bitstring if c in '01')
        
        original_length = len(clean_bitstring)
        
        # Qiskit returns bitstrings in reverse order and may pad with extra bits
        # We need to take the rightmost n_qubits bits
        if len(clean_bitstring) != self.n_qubits:
            if len(clean_bitstring) > self.n_qubits:
                # Take the rightmost bits (most significant in Qiskit's convention)
                clean_bitstring = clean_bitstring[-self.n_qubits:]
                print(f"⚠️  Bitstring length mismatch: got {original_length} bits, expected {self.n_qubits}")
                print(f"   Truncating to rightmost {self.n_qubits} bits")
            else:
                # Pad with zeros on the left
                clean_bitstring = clean_bitstring.zfill(self.n_qubits)
                print(f"⚠️  Bitstring too short: got {original_length} bits, expected {self.n_qubits}")
                print(f"   Padding with zeros to {self.n_qubits} bits")
        
        print(f"\n🔍 Decoding bitstring: {clean_bitstring}")
        print(f"   Original length: {original_length} bits")
        print(f"   Expected qubits: {self.n_qubits}")
        print(f"   Categorical qubits: {self.n_categorical_qubits}")
        print(f"   Continuous qubits: {self.n_continuous_features}")
        
        # Decode categorical features (first part of bitstring)
        categorical_values = []
        cat_qubit_idx = 0
        
        for feat_idx, dim in enumerate(self.categorical_features_dims):
            bits_needed = self.bits_per_feature[feat_idx]
            feature_bits = clean_bitstring[cat_qubit_idx:cat_qubit_idx + bits_needed]
            
            if self.encoding_type == 'binary':
                # Convert binary string to integer
                category = int(feature_bits, 2)
                # Ensure within valid range
                category = min(category, dim - 1)
                print(f"  Categorical feature {feat_idx}: bits={feature_bits} -> category={category} (max={dim-1})")
            else:  # domain_wall
                # Count number of 1s (domain wall position)
                category = sum(int(b) for b in feature_bits)
                category = min(category, dim - 1)
                print(f"  Categorical feature {feat_idx}: bits={feature_bits} -> category={category} (domain-wall, max={dim-1})")
            
            categorical_values.append(category)
            cat_qubit_idx += bits_needed
        
        # Decode continuous features (last part of bitstring)
        continuous_values = np.zeros(self.n_continuous_features)
        for i in range(self.n_continuous_features):
            qubit_idx = self.n_categorical_qubits + i
            bit = int(clean_bitstring[qubit_idx])
            # Map bit to feature value: 0 -> -1, 1 -> +1
            continuous_values[i] = 2 * bit - 1
            print(f"  Continuous feature {i}: bit={bit} -> value={continuous_values[i]}")
        
        return continuous_values, categorical_values
    
    def _decode_from_counts(self, counts):
        """
        Decode features from measurement counts by estimating angles from probabilities.
        This method uses the full measurement statistics to recover continuous values.
        
        For a qubit in state |ψ⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩:
        - P(|1⟩) = sin²(θ/2)
        - Therefore: θ = 2 * arcsin(√P(|1⟩))
        - Feature value = (θ * 2 / π) - 1  (maps [0, π] to [-1, 1])
        
        Args:
            counts: Dictionary of measurement counts {bitstring: count}
            
        Returns:
            tuple: (continuous_values, categorical_values)
                - continuous_values: Array of continuous feature values in [-1, 1]
                - categorical_values: List of categorical feature indices
        """
        if not counts:
            raise ValueError("No measurement counts available")
        
        total_shots = sum(counts.values())
        print(f"\n🔍 Decoding from {len(counts)} measurement outcomes ({total_shots} total shots)")
        
        # Initialize probability arrays for each qubit
        qubit_one_counts = np.zeros(self.n_qubits)
        
        # Count how many times each qubit was measured as |1⟩
        for bitstring, count in counts.items():
            # Clean the bitstring
            clean_bitstring = ''.join(c for c in bitstring if c in '01')
            
            # Handle length mismatch
            if len(clean_bitstring) != self.n_qubits:
                if len(clean_bitstring) > self.n_qubits:
                    clean_bitstring = clean_bitstring[-self.n_qubits:]
                else:
                    clean_bitstring = clean_bitstring.zfill(self.n_qubits)
            
            # Count |1⟩ measurements for each qubit
            for qubit_idx in range(self.n_qubits):
                if clean_bitstring[qubit_idx] == '1':
                    qubit_one_counts[qubit_idx] += count
        
        # Calculate probabilities
        qubit_probabilities = qubit_one_counts / total_shots
        
        print(f"   Qubit |1⟩ probabilities: {qubit_probabilities}")
        
        # Decode categorical features (use majority voting from probabilities)
        categorical_values = []
        cat_qubit_idx = 0
        
        for feat_idx, dim in enumerate(self.categorical_features_dims):
            bits_needed = self.bits_per_feature[feat_idx]
            
            if self.encoding_type == 'binary':
                # Binary encoding: use probability > 0.5 as threshold
                binary_value = ""
                for bit_idx in range(bits_needed):
                    qubit_idx = cat_qubit_idx + bit_idx
                    prob_one = qubit_probabilities[qubit_idx]
                    binary_value += "1" if prob_one > 0.5 else "0"
                
                category = int(binary_value, 2)
                category = min(category, dim - 1)
                print(f"  Categorical feature {feat_idx}: bits={binary_value} (probs={qubit_probabilities[cat_qubit_idx:cat_qubit_idx+bits_needed]}) -> category={category} (max={dim-1})")
                
            else:  # domain_wall
                # Domain-wall encoding: count number of qubits with P(|1⟩) > 0.5
                category = sum(1 for bit_idx in range(bits_needed)
                             if qubit_probabilities[cat_qubit_idx + bit_idx] > 0.5)
                category = min(category, dim - 1)
                print(f"  Categorical feature {feat_idx}: probs={qubit_probabilities[cat_qubit_idx:cat_qubit_idx+bits_needed]} -> category={category} (domain-wall, max={dim-1})")
            
            categorical_values.append(category)
            cat_qubit_idx += bits_needed
        
        # Decode continuous features using angle estimation
        continuous_values = np.zeros(self.n_continuous_features)
        
        for i in range(self.n_continuous_features):
            qubit_idx = self.n_categorical_qubits + i
            prob_one = qubit_probabilities[qubit_idx]
            
            # Clamp probability to valid range [0, 1]
            prob_one = np.clip(prob_one, 0.0, 1.0)
            
            # Recover angle from probability: P(|1⟩) = sin²(θ/2)
            # Therefore: θ = 2 * arcsin(√P(|1⟩))
            try:
                theta = 2 * np.arcsin(np.sqrt(prob_one))
            except:
                # Fallback if numerical issues
                theta = np.pi * prob_one  # Linear approximation
            
            # Map angle [0, π] to feature value [-1, 1]
            feature_value = (theta * 2 / np.pi) - 1
            
            # Clamp to valid range
            feature_value = np.clip(feature_value, -1.0, 1.0)
            
            continuous_values[i] = feature_value
            print(f"  Continuous feature {i}: P(|1⟩)={prob_one:.4f} -> θ={theta:.4f} rad -> value={feature_value:.4f}")
        
        print(f"\n✅ Decoded continuous values (from angles): {continuous_values}")
        print(f"✅ Decoded categorical values: {categorical_values}")
        
        return continuous_values, categorical_values
    
    def generate_counterfactual(self, x_factual_continuous, x_factual_categorical, target_class=None):
        """
        Generate a counterfactual example for the given factual point using QAOA.
        This override uses direct bitstring decoding when running on real quantum hardware.
        
        Args:
            x_factual_continuous: The continuous features of the factual point
            x_factual_categorical: The categorical features of the factual point (as indices)
            target_class: Target class for the counterfactual (if None, use opposite class)
            
        Returns:
            x_counterfactual_continuous, x_counterfactual_categorical: The generated counterfactual
        """
        if self.classifier is None:
            raise ValueError("Classifier must be fitted before generating counterfactuals")
            
        # Combine features for classifier prediction
        if len(x_factual_categorical) == 0:
            # No categorical features
            x_factual_combined = x_factual_continuous
        else:
            # Combine continuous and categorical features
            x_factual_combined = np.hstack([x_factual_continuous, x_factual_categorical])
        
        # Determine target class if not specified
        if target_class is None:
            factual_class = self.classifier.predict([x_factual_combined])[0]
            target_class = 1 - factual_class  # Assuming binary classification
            
        # Define the objective function for QAOA parameter optimization
        def objective_function(params):
            # Split parameters into gamma and beta
            n_params = len(params)
            gamma_params = params[:n_params//2]
            beta_params = params[n_params//2:]
            
            # Build QAOA circuit with these parameters
            circuit = self._build_qaoa_circuit(
                x_factual_continuous,
                x_factual_categorical,
                gamma_params,
                beta_params
            )
            
            # Decode features based on whether we're using real hardware
            if hasattr(self, 'quantum_backend') and self.quantum_backend.use_real_hardware:
                # For real hardware: use counts-based decoding to estimate angles
                try:
                    counts = self.quantum_backend.get_counts(circuit)
                    x_cf_continuous, x_cf_categorical = self._decode_from_counts(counts)
                except Exception as e:
                    print(f"Warning: Error decoding from counts: {e}")
                    print("Falling back to bitstring-based decoding...")
                    try:
                        most_frequent_bitstring = self.quantum_backend.get_most_frequent_bitstring(circuit)
                        x_cf_continuous, x_cf_categorical = self._decode_from_bitstring(most_frequent_bitstring)
                    except Exception as e2:
                        print(f"Warning: Error decoding from bitstring: {e2}")
                        print("Falling back to statevector-based decoding...")
                        statevector = self.quantum_backend.get_statevector_from_counts(circuit)
                        x_cf_continuous = self._decode_continuous_features(statevector)
                        x_cf_categorical = self._decode_categorical_features(statevector)
            else:
                # For simulator: use statevector-based decoding
                statevector = self.quantum_backend.get_statevector_from_counts(circuit)
                x_cf_continuous = self._decode_continuous_features(statevector)
                x_cf_categorical = self._decode_categorical_features(statevector)
            
            # Combine features for classifier prediction
            if len(x_cf_categorical) == 0:
                # No categorical features
                x_cf_combined = x_cf_continuous
            else:
                # Combine continuous and categorical features
                x_cf_combined = np.hstack([x_cf_continuous, x_cf_categorical])
            
            # Calculate the loss (same as parent class)
            # 1. Distance loss for continuous features (proximity)
            continuous_distance_loss = np.sum((x_factual_continuous - x_cf_continuous) ** 2)
            
            # 2. Distance loss for categorical features
            categorical_distance_loss = 0
            for i, (fact_cat, cf_cat) in enumerate(zip(x_factual_categorical, x_cf_categorical)):
                if fact_cat != cf_cat:
                    categorical_distance_loss += 1
            
            # 3. Classification loss (validity)
            if self.classifier is not None:
                cf_class_prob = self.classifier.predict_proba([x_cf_combined])[0][target_class]
                classification_loss = 1 - cf_class_prob
            else:
                classification_loss = 0.0
                
            # 4. Sparsity loss
            sparsity_loss = np.sum(np.abs(x_factual_continuous - x_cf_continuous) > 0.01)
            sparsity_loss += categorical_distance_loss
            
            # 5. Plausibility loss
            plausibility_loss = 0.0
            if hasattr(self, 'kde') and self.kde is not None:
                plausibility_loss = -np.exp(self.kde.score_samples([x_cf_combined])[0])
            
            # Store objective values for Pareto front tracking
            objective_values = [continuous_distance_loss + categorical_distance_loss,
                               classification_loss, sparsity_loss, plausibility_loss]
            
            # Combined loss with optional constraints
            if self.use_pareto_constraint:
                total_loss = (continuous_distance_loss + categorical_distance_loss +
                             3 * classification_loss +
                             0.5 * sparsity_loss +
                             0.5 * plausibility_loss)
                self._update_pareto_front((x_cf_continuous, x_cf_categorical), objective_values)
            else:
                total_loss = continuous_distance_loss + categorical_distance_loss + 3 * classification_loss
            
            # Add constraints (same as parent class)
            if self.use_std_constraint and self.continuous_feature_means is not None:
                std_loss = 0
                for i in range(len(x_cf_continuous)):
                    deviation = abs(x_cf_continuous[i] - self.continuous_feature_means[i]) / self.continuous_feature_stds[i]
                    if deviation > self.n_stds:
                        std_loss += (deviation - self.n_stds) ** 2
                total_loss += self.std_weight * std_loss
            
            if self.use_boundary_constraint and self.continuous_feature_mins is not None:
                boundary_loss = 0
                for i in range(len(x_cf_continuous)):
                    if x_cf_continuous[i] < self.continuous_feature_mins[i]:
                        boundary_loss += (self.continuous_feature_mins[i] - x_cf_continuous[i]) ** 2
                    elif x_cf_continuous[i] > self.continuous_feature_maxs[i]:
                        boundary_loss += (x_cf_continuous[i] - self.continuous_feature_maxs[i]) ** 2
                total_loss += self.boundary_weight * boundary_loss
            
            if self.use_std_constraint and self.categorical_feature_probs is not None:
                cat_prob_loss = 0
                for i, cat in enumerate(x_cf_categorical):
                    if 0 <= cat < len(self.categorical_feature_probs[i]):
                        cat_prob = self.categorical_feature_probs[i][int(cat)]
                        if cat_prob < 0.05:
                            cat_prob_loss += (0.05 - cat_prob) ** 2
                total_loss += self.std_weight * cat_prob_loss
            
            if self.use_density_constraint and self.kde is not None:
                density_score = np.exp(self.kde.score_samples([x_cf_combined])[0])
                density_loss = -np.log(density_score + 1e-10)
                total_loss += self.density_weight * density_loss
            
            return total_loss
            
        # Combine gamma and beta parameters for optimization
        initial_params = np.append(self.gamma_params, self.beta_params)
        
        # Run the optimization with bounds (only L-BFGS-B supports bounds)
        print("Optimizing QAOA parameters...")
        if self.optimizer_name == 'l_bfgs_b':
            # Use scipy's minimize with L-BFGS-B method
            from scipy.optimize import minimize
            result = minimize(
                fun=objective_function,
                x0=initial_params,
                method='L-BFGS-B',
                bounds=self.optimizer_bounds,
                options={'maxiter': self.max_iter}
            )
        else:
            result = self.optimizer.minimize(
                fun=objective_function,
                x0=initial_params
            )
        
        # Get the optimized parameters
        if hasattr(result, 'x'):
            optimized_params = np.array(result.x)
        else:
            optimized_params = np.array(result)
            
        # Split the parameters
        n_params = len(optimized_params)
        half_params = n_params//2
        optimized_gamma = optimized_params[:half_params]
        optimized_beta = optimized_params[half_params:]
        
        # Save the optimized parameters
        self.gamma_params = optimized_gamma
        self.beta_params = optimized_beta
        
        # Generate the final counterfactual using the optimized parameters
        print("Generating final counterfactual with optimized parameters...")
        circuit = self._build_qaoa_circuit(
            x_factual_continuous,
            x_factual_categorical,
            optimized_gamma,
            optimized_beta
        )
        
        # Decode the final counterfactual
        if hasattr(self, 'quantum_backend') and self.quantum_backend.use_real_hardware:
            # For real hardware: use counts-based decoding to estimate angles from probabilities
            print("Using real quantum hardware - decoding continuous features from measurement statistics...")
            try:
                counts = self.quantum_backend.get_counts(circuit)
                print(f"Got {len(counts)} unique measurement outcomes from {sum(counts.values())} shots")
                x_cf_continuous, x_cf_categorical = self._decode_from_counts(counts)
            except Exception as e:
                print(f"Warning: Error decoding from counts: {e}")
                print("Falling back to bitstring-based decoding...")
                try:
                    most_frequent_bitstring = self.quantum_backend.get_most_frequent_bitstring(circuit)
                    print(f"Most frequent bitstring: {most_frequent_bitstring}")
                    x_cf_continuous, x_cf_categorical = self._decode_from_bitstring(most_frequent_bitstring)
                except Exception as e2:
                    print(f"Warning: Error decoding from bitstring: {e2}")
                    print("Falling back to statevector-based decoding...")
                    statevector = self.quantum_backend.get_statevector_from_counts(circuit)
                    x_cf_continuous = self._decode_continuous_features(statevector)
                    x_cf_categorical = self._decode_categorical_features(statevector)
        else:
            # For simulator: use statevector-based decoding
            print("Using simulator - decoding from statevector...")
            statevector = self.quantum_backend.get_statevector_from_counts(circuit)
            x_cf_continuous = self._decode_continuous_features(statevector)
            x_cf_categorical = self._decode_categorical_features(statevector)
        
        # Apply refinement if enabled
        if self.refine:
            print("Applying local search refinement...")
            refined_cf_continuous, refined_cf_categorical = self.refine_counterfactual(
                x_factual_continuous, x_factual_categorical,
                x_cf_continuous, x_cf_categorical,
                target_class
            )
        else:
            refined_cf_continuous = x_cf_continuous
            refined_cf_categorical = x_cf_categorical
        
        return refined_cf_continuous, refined_cf_categorical
    
    def evaluate_counterfactual(self, x_factual_continuous, x_factual_categorical,
                                x_cf_continuous, x_cf_categorical, target_class=None, display=True):
        """
        Evaluate the quality of a counterfactual explanation with comprehensive metrics.
        
        Args:
            x_factual_continuous: Continuous features of the factual point
            x_factual_categorical: Categorical features of the factual point
            x_cf_continuous: Continuous features of the counterfactual
            x_cf_categorical: Categorical features of the counterfactual
            target_class: Target class for the counterfactual
            display: Whether to print the metrics to console
            
        Returns:
            dict: Dictionary containing all evaluation metrics
        """
        # Combine features
        if len(x_factual_categorical) == 0:
            x_factual_combined = x_factual_continuous
            x_cf_combined = x_cf_continuous
        else:
            x_factual_combined = np.hstack([x_factual_continuous, x_factual_categorical])
            x_cf_combined = np.hstack([x_cf_continuous, x_cf_categorical])
        
        # Get predictions
        if self.classifier is not None:
            factual_class = self.classifier.predict([x_factual_combined])[0]
            cf_class = self.classifier.predict([x_cf_combined])[0]
            factual_proba = self.classifier.predict_proba([x_factual_combined])[0]
            cf_proba = self.classifier.predict_proba([x_cf_combined])[0]
        else:
            factual_class = 0
            cf_class = 1
            factual_proba = [1.0, 0.0]
            cf_proba = [0.0, 1.0]
        
        # Determine target class if not specified
        if target_class is None:
            target_class = 1 - factual_class
        
        # 1. Validity: Is the counterfactual classified as the target class?
        is_valid = (cf_class == target_class)
        validity_score = cf_proba[target_class]
        
        # 2. Proximity: Distance from factual to counterfactual
        continuous_distance = np.sqrt(np.sum((x_factual_continuous - x_cf_continuous) ** 2))
        categorical_changes = sum(1 for f, c in zip(x_factual_categorical, x_cf_categorical) if f != c)
        total_distance = continuous_distance + categorical_changes
        
        # Normalize proximity to [0, 1] where 1 is closest
        proximity_score = np.exp(-total_distance)
        
        # 3. Sparsity: Number of features changed
        continuous_changes = np.sum(np.abs(x_factual_continuous - x_cf_continuous) > 0.01)
        total_changes = continuous_changes + categorical_changes
        total_features = len(x_factual_continuous) + len(x_factual_categorical)
        
        # Sparsity score: fewer changes = higher score
        sparsity_score = 1.0 - (total_changes / total_features) if total_features > 0 else 1.0
        
        # 4. Plausibility: How likely is this point in the data distribution?
        if hasattr(self, 'kde') and self.kde is not None:
            log_density = self.kde.score_samples([x_cf_combined])[0]
            plausibility_score = np.exp(log_density)
        else:
            plausibility_score = None
        
        # 5. Constraint satisfaction
        constraint_violations = 0
        
        if self.use_std_constraint and self.continuous_feature_means is not None:
            for i in range(len(x_cf_continuous)):
                deviation = abs(x_cf_continuous[i] - self.continuous_feature_means[i]) / self.continuous_feature_stds[i]
                if deviation > self.n_stds:
                    constraint_violations += 1
        
        if self.use_boundary_constraint and self.continuous_feature_mins is not None:
            for i in range(len(x_cf_continuous)):
                if x_cf_continuous[i] < self.continuous_feature_mins[i] or x_cf_continuous[i] > self.continuous_feature_maxs[i]:
                    constraint_violations += 1
        
        # Overall quality score (weighted average)
        quality_components = [
            validity_score * 0.4,
            proximity_score * 0.3,
            sparsity_score * 0.2,
        ]
        
        if plausibility_score is not None:
            quality_components.append(plausibility_score * 0.1)
        
        overall_quality = sum(quality_components)
        
        # Compile metrics
        metrics = {
            'validity': {
                'is_valid': bool(is_valid),
                'score': float(validity_score),
                'percentage': float(validity_score * 100),
                'factual_class': int(factual_class),
                'counterfactual_class': int(cf_class),
                'target_class': int(target_class),
                'factual_probabilities': [float(p) for p in factual_proba],
                'counterfactual_probabilities': [float(p) for p in cf_proba]
            },
            'proximity': {
                'score': float(proximity_score),
                'percentage': float(proximity_score * 100),
                'continuous_distance': float(continuous_distance),
                'categorical_changes': int(categorical_changes),
                'total_distance': float(total_distance)
            },
            'sparsity': {
                'score': float(sparsity_score),
                'percentage': float(sparsity_score * 100),
                'continuous_changes': int(continuous_changes),
                'categorical_changes': int(categorical_changes),
                'total_changes': int(total_changes),
                'total_features': int(total_features)
            },
            'plausibility': {
                'score': float(plausibility_score) if plausibility_score is not None else None,
                'percentage': float(plausibility_score * 100) if plausibility_score is not None else None
            },
            'constraints': {
                'violations': int(constraint_violations),
                'satisfied': constraint_violations == 0
            },
            'overall_quality': {
                'score': float(overall_quality),
                'percentage': float(overall_quality * 100),
                'grade': self._get_quality_grade(overall_quality)
            }
        }
        
        # Display metrics if requested
        if display:
            self._display_metrics(metrics)
        
        return metrics
    
    def _get_quality_grade(self, score):
        """Convert quality score to letter grade."""
        if score >= 0.9:
            return 'A+ (Excellent)'
        elif score >= 0.8:
            return 'A (Very Good)'
        elif score >= 0.7:
            return 'B (Good)'
        elif score >= 0.6:
            return 'C (Fair)'
        elif score >= 0.5:
            return 'D (Poor)'
        else:
            return 'F (Failed)'
    
    def _display_metrics(self, metrics):
        """Display metrics in a formatted way."""
        print("\n" + "="*60)
        print("📊 COUNTERFACTUAL EVALUATION METRICS")
        print("="*60)
        
        # Validity
        print("\n✓ VALIDITY (Is counterfactual classified correctly?)")
        print(f"   Status: {'✅ VALID' if metrics['validity']['is_valid'] else '❌ INVALID'}")
        print(f"   Confidence: {metrics['validity']['percentage']:.1f}%")
        print(f"   Factual Class: {metrics['validity']['factual_class']}")
        print(f"   Counterfactual Class: {metrics['validity']['counterfactual_class']}")
        print(f"   Target Class: {metrics['validity']['target_class']}")
        
        # Proximity
        print("\n📏 PROXIMITY (How close to original?)")
        print(f"   Score: {metrics['proximity']['percentage']:.1f}%")
        print(f"   Continuous Distance: {metrics['proximity']['continuous_distance']:.4f}")
        print(f"   Categorical Changes: {metrics['proximity']['categorical_changes']}")
        print(f"   Total Distance: {metrics['proximity']['total_distance']:.4f}")
        
        # Sparsity
        print("\n🎯 SPARSITY (How few features changed?)")
        print(f"   Score: {metrics['sparsity']['percentage']:.1f}%")
        print(f"   Features Changed: {metrics['sparsity']['total_changes']}/{metrics['sparsity']['total_features']}")
        print(f"   - Continuous: {metrics['sparsity']['continuous_changes']}")
        print(f"   - Categorical: {metrics['sparsity']['categorical_changes']}")
        
        # Plausibility
        if metrics['plausibility']['score'] is not None:
            print("\n🌍 PLAUSIBILITY (How realistic?)")
            print(f"   Score: {metrics['plausibility']['percentage']:.1f}%")
        
        # Constraints
        print("\n⚖️  CONSTRAINTS")
        print(f"   Violations: {metrics['constraints']['violations']}")
        print(f"   Status: {'✅ All Satisfied' if metrics['constraints']['satisfied'] else '⚠️  Some Violated'}")
        
        # Overall Quality
        print("\n" + "="*60)
        print("🏆 OVERALL QUALITY")
        print(f"   Score: {metrics['overall_quality']['percentage']:.1f}%")
        print(f"   Grade: {metrics['overall_quality']['grade']}")
        print("="*60 + "\n")
    
    def save_counterfactual_results(self, x_factual_continuous, x_factual_categorical,
                                   x_cf_continuous, x_cf_categorical,
                                   metrics, filename='counterfactual_results.json',
                                   feature_names_continuous=None, feature_names_categorical=None,
                                   categorical_mappings=None):
        """
        Save counterfactual results to a JSON file with all metrics and features.
        
        Args:
            x_factual_continuous: Continuous features of the factual point
            x_factual_categorical: Categorical features of the factual point
            x_cf_continuous: Continuous features of the counterfactual
            x_cf_categorical: Categorical features of the counterfactual
            metrics: Evaluation metrics dictionary (from evaluate_counterfactual)
            filename: Output filename (default: 'counterfactual_results.json')
            feature_names_continuous: Names of continuous features (optional)
            feature_names_categorical: Names of categorical features (optional)
            categorical_mappings: Dict mapping feature names to {category_name: index} (optional)
            
        Returns:
            str: Path to the saved file
        """
        import json
        from datetime import datetime
        
        # Prepare feature names
        if feature_names_continuous is None:
            feature_names_continuous = [f'continuous_{i}' for i in range(len(x_factual_continuous))]
        if feature_names_categorical is None:
            feature_names_categorical = [f'categorical_{i}' for i in range(len(x_factual_categorical))]
        
        # Build factual features
        factual_features = {}
        for i, name in enumerate(feature_names_continuous):
            factual_features[name] = float(x_factual_continuous[i])
        
        for i, name in enumerate(feature_names_categorical):
            cat_idx = int(x_factual_categorical[i])
            if categorical_mappings and name in categorical_mappings:
                # Find category name from mapping
                cat_name = None
                for k, v in categorical_mappings[name].items():
                    if v == cat_idx:
                        cat_name = k
                        break
                factual_features[name] = cat_name if cat_name else cat_idx
            else:
                factual_features[name] = cat_idx
        
        # Build counterfactual features
        counterfactual_features = {}
        for i, name in enumerate(feature_names_continuous):
            counterfactual_features[name] = float(x_cf_continuous[i])
        
        for i, name in enumerate(feature_names_categorical):
            cat_idx = int(x_cf_categorical[i])
            if categorical_mappings and name in categorical_mappings:
                # Find category name from mapping
                cat_name = None
                for k, v in categorical_mappings[name].items():
                    if v == cat_idx:
                        cat_name = k
                        break
                counterfactual_features[name] = cat_name if cat_name else cat_idx
            else:
                counterfactual_features[name] = cat_idx
        
        # Build changes summary
        changes = {}
        for i, name in enumerate(feature_names_continuous):
            diff = float(x_cf_continuous[i] - x_factual_continuous[i])
            if abs(diff) > 0.01:
                changes[name] = {
                    'type': 'continuous',
                    'from': float(x_factual_continuous[i]),
                    'to': float(x_cf_continuous[i]),
                    'difference': diff
                }
        
        for i, name in enumerate(feature_names_categorical):
            if x_factual_categorical[i] != x_cf_categorical[i]:
                fact_idx = int(x_factual_categorical[i])
                cf_idx = int(x_cf_categorical[i])
                
                if categorical_mappings and name in categorical_mappings:
                    fact_name = None
                    cf_name = None
                    for k, v in categorical_mappings[name].items():
                        if v == fact_idx:
                            fact_name = k
                        if v == cf_idx:
                            cf_name = k
                    changes[name] = {
                        'type': 'categorical',
                        'from': fact_name if fact_name else fact_idx,
                        'to': cf_name if cf_name else cf_idx
                    }
                else:
                    changes[name] = {
                        'type': 'categorical',
                        'from': fact_idx,
                        'to': cf_idx
                    }
        
        # Compile full results
        results = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'model_type': 'BinaryHybridQAOACounterfactualModel',
                'encoding_type': self.encoding_type,
                'n_qaoa_layers': self.n_qaoa_layers,
                'use_real_hardware': self.quantum_backend.use_real_hardware if hasattr(self, 'quantum_backend') else False,
                'backend_name': self.quantum_backend.backend_name if hasattr(self, 'quantum_backend') else 'unknown'
            },
            'factual': factual_features,
            'counterfactual': counterfactual_features,
            'changes': changes,
            'metrics': metrics,
            'summary': {
                'is_valid': metrics['validity']['is_valid'],
                'validity_percentage': metrics['validity']['percentage'],
                'proximity_percentage': metrics['proximity']['percentage'],
                'sparsity_percentage': metrics['sparsity']['percentage'],
                'overall_quality_percentage': metrics['overall_quality']['percentage'],
                'quality_grade': metrics['overall_quality']['grade'],
                'total_features_changed': metrics['sparsity']['total_changes'],
                'constraint_violations': metrics['constraints']['violations']
            }
        }
        
        # Save to file
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Results saved to: {filename}")
        
        return filename

# Made with Bob
