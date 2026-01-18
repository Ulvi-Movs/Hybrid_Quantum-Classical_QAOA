"""
Hybrid quantum circuit implementation for QIOI model with mixers for categorical features.
"""

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
import qiskit.quantum_info as qi


class HybridQIOICircuit:
    """
    Hybrid quantum circuit for QIOI model that uses mixers for categorical features
    and parameterized rotations for continuous features.
    """
    
    def __init__(self, n_continuous_features, categorical_features_dims, n_layers=2, mixer_strength=1.0):
        """
        Initialize the hybrid QIOI circuit.
        
        Args:
            n_continuous_features: Number of continuous input features
            categorical_features_dims: List of dimensions for each categorical feature
                                      (e.g., [3, 2] for two categorical features with 3 and 2 categories)
            n_layers: Number of ansatz layers
            mixer_strength: Strength parameter for the mixer Hamiltonians
        """
        self.n_continuous_features = n_continuous_features
        self.categorical_features_dims = categorical_features_dims
        self.n_layers = n_layers
        self.mixer_strength = mixer_strength
        
        # Calculate total number of qubits needed
        self.n_categorical_qubits = sum(categorical_features_dims)
        self.n_continuous_qubits = n_continuous_features
        self.n_qubits = self.n_categorical_qubits + self.n_continuous_qubits
        
        # Create parameters for the circuit
        self.continuous_input_params = [Parameter(f'x_cont_{i}') for i in range(n_continuous_features)]
        self.categorical_input_params = [Parameter(f'x_cat_{i}') for i in range(self.n_categorical_qubits)]
        
        # Weight parameters for continuous features (3 per qubit per layer: rx, ry, rz)
        self.continuous_weight_params = [Parameter(f'w_cont_{i}') for i in range(n_continuous_features * n_layers * 3)]
        
        # Weight parameters for categorical features (1 per mixer per layer)
        self.categorical_weight_params = [Parameter(f'w_cat_{i}') for i in range(len(categorical_features_dims) * n_layers)]
        
        # Build the circuit
        self.circuit = self._build_circuit()
        
    def _build_circuit(self):
        """
        Build the hybrid QIOI quantum circuit.
        
        Returns:
            QuantumCircuit: The constructed circuit
        """
        qr = QuantumRegister(self.n_qubits, 'q')
        cr = ClassicalRegister(self.n_qubits, 'c')
        circuit = QuantumCircuit(qr, cr)
        
        # Track qubit indices for categorical and continuous features
        cat_qubit_idx = 0
        cont_qubit_idx = self.n_categorical_qubits
        
        # Encode categorical features (one-hot encoding)
        # For each categorical feature, we'll set one qubit to |1⟩ based on the category
        for dim in self.categorical_features_dims:
            # Initialize all qubits for this categorical feature to |0⟩
            for i in range(dim):
                # We'll apply X gates selectively during parameter binding
                pass
            cat_qubit_idx += dim
        
        # Encode continuous features using Ry rotations
        for i in range(self.n_continuous_features):
            circuit.ry(self.continuous_input_params[i], qr[cont_qubit_idx + i])
        
        # Apply QIOI ansatz layers
        cont_param_idx = 0
        cat_param_idx = 0
        cat_qubit_idx = 0
        
        for l in range(self.n_layers):
            # 1. Apply operations for continuous features
            for i in range(self.n_continuous_features):
                qubit_idx = self.n_categorical_qubits + i
                circuit.rx(self.continuous_weight_params[cont_param_idx], qr[qubit_idx])
                cont_param_idx += 1
                circuit.ry(self.continuous_weight_params[cont_param_idx], qr[qubit_idx])
                cont_param_idx += 1
                circuit.rz(self.continuous_weight_params[cont_param_idx], qr[qubit_idx])
                cont_param_idx += 1
            
            # 2. Apply mixer Hamiltonians for categorical features
            for dim_idx, dim in enumerate(self.categorical_features_dims):
                # Apply XY mixer for this categorical feature
                # XY mixer allows transitions between different categorical states
                # while preserving the one-hot encoding constraint
                mixer_param = self.categorical_weight_params[cat_param_idx]
                cat_param_idx += 1
                
                # Apply XY mixer: sum_i,j (X_i X_j + Y_i Y_j)
                for i in range(dim):
                    for j in range(i+1, dim):
                        q_i = cat_qubit_idx + i
                        q_j = cat_qubit_idx + j
                        
                        # XX component
                        circuit.h(qr[q_i])
                        circuit.h(qr[q_j])
                        circuit.cx(qr[q_i], qr[q_j])
                        circuit.rz(mixer_param * self.mixer_strength, qr[q_j])
                        circuit.cx(qr[q_i], qr[q_j])
                        circuit.h(qr[q_i])
                        circuit.h(qr[q_j])
                        
                        # YY component
                        circuit.rx(np.pi/2, qr[q_i])
                        circuit.rx(np.pi/2, qr[q_j])
                        circuit.cx(qr[q_i], qr[q_j])
                        circuit.rz(mixer_param * self.mixer_strength, qr[q_j])
                        circuit.cx(qr[q_i], qr[q_j])
                        circuit.rx(-np.pi/2, qr[q_i])
                        circuit.rx(-np.pi/2, qr[q_j])
                
                cat_qubit_idx += dim
            
            # Reset cat_qubit_idx for the next layer
            cat_qubit_idx = 0
            
            # 3. Entanglement between all qubits
            for i in range(self.n_qubits - 1):
                circuit.cx(qr[i], qr[i + 1])
            circuit.cx(qr[self.n_qubits - 1], qr[0])  # Close the loop
        
        return circuit
    
    def bind_parameters(self, x_continuous, x_categorical, weights_continuous, weights_categorical):
        """
        Bind parameters to the circuit.
        
        Args:
            x_continuous: Continuous input features
            x_categorical: Categorical input features (list of category indices)
            weights_continuous: Weight parameters for continuous features
            weights_categorical: Weight parameters for categorical features
            
        Returns:
            QuantumCircuit: Circuit with bound parameters
        """
        param_dict = {}
        
        # Bind continuous input parameters
        for i in range(self.n_continuous_features):
            param_dict[self.continuous_input_params[i]] = x_continuous[i]
        
        # Bind categorical input parameters (not used directly in the circuit)
        # We'll handle categorical encoding separately
        
        # Bind weight parameters for continuous features
        for i in range(len(self.continuous_weight_params)):
            param_dict[self.continuous_weight_params[i]] = weights_continuous[i]
        
        # Bind weight parameters for categorical features
        for i in range(len(self.categorical_weight_params)):
            param_dict[self.categorical_weight_params[i]] = weights_categorical[i]
        
        # Get the bound circuit
        bound_circuit = self.circuit.assign_parameters(param_dict)
        
        # Now handle categorical encoding by applying X gates to the appropriate qubits
        cat_qubit_idx = 0
        for feat_idx, dim in enumerate(self.categorical_features_dims):
            category = x_categorical[feat_idx]
            if 0 <= category < dim:  # Ensure valid category
                # Apply X gate to the qubit corresponding to the active category
                bound_circuit.x(cat_qubit_idx + category)
            cat_qubit_idx += dim
        
        return bound_circuit
    
    def get_bloch_angles(self, statevector):
        """
        Extract Bloch sphere angles from the statevector.
        
        Args:
            statevector: Quantum state vector
            
        Returns:
            angles: Array of theta and phi angles for each qubit
        """
        n_qubits = int(np.log2(len(statevector)))
        angles = np.zeros((n_qubits, 2))  # [theta, phi] for each qubit
        
        for i in range(n_qubits):
            # Calculate reduced density matrix for this qubit
            reduced_dm = qi.partial_trace(statevector, [j for j in range(n_qubits) if j != i])
            
            # Get Bloch vector components
            # Convert Pauli operators to proper Operator objects
            pauli_x = qi.Operator(qi.Pauli('X'))
            pauli_y = qi.Operator(qi.Pauli('Y'))
            pauli_z = qi.Operator(qi.Pauli('Z'))
            
            bloch_x = qi.DensityMatrix(reduced_dm).expectation_value(pauli_x).real
            bloch_y = qi.DensityMatrix(reduced_dm).expectation_value(pauli_y).real
            bloch_z = qi.DensityMatrix(reduced_dm).expectation_value(pauli_z).real
            
            # Extract theta and phi from Bloch vector
            # theta: angle from +z axis (0 to π)
            # phi: azimuthal angle in x-y plane (0 to 2π)
            theta = np.arccos(bloch_z)
            phi = np.arctan2(bloch_y, bloch_x)
            
            angles[i] = [theta, phi]
        
        return angles
    
    def decode_categorical_features(self, statevector):
        """
        Decode categorical features from the statevector.
        
        Args:
            statevector: Quantum state vector
            
        Returns:
            categorical_values: List of most probable category for each categorical feature
        """
        categorical_values = []
        cat_qubit_idx = 0
        
        for dim in self.categorical_features_dims:
            # Calculate probabilities for each category
            category_probs = np.zeros(dim)
            
            for cat in range(dim):
                # Calculate probability of this category being active
                qubit_idx = cat_qubit_idx + cat
                
                # Get the probability of this qubit being in state |1⟩
                # by calculating the expectation value of (1-Z)/2
                reduced_dm = qi.partial_trace(statevector, [j for j in range(self.n_qubits) if j != qubit_idx])
                pauli_z = qi.Operator(qi.Pauli('Z'))
                bloch_z = qi.DensityMatrix(reduced_dm).expectation_value(pauli_z).real
                prob_one = (1 - bloch_z) / 2
                
                category_probs[cat] = prob_one
            
            # Select the category with highest probability
            most_probable_category = np.argmax(category_probs)
            categorical_values.append(most_probable_category)
            
            cat_qubit_idx += dim
        
        return categorical_values
    
    def decode_continuous_features(self, statevector):
        """
        Decode continuous features from the statevector.
        
        Args:
            statevector: Quantum state vector
            
        Returns:
            continuous_values: Array of continuous feature values
        """
        angles = self.get_bloch_angles(statevector)
        
        # Extract continuous feature values from the angles of the corresponding qubits
        continuous_values = np.zeros(self.n_continuous_features)
        
        for i in range(self.n_continuous_features):
            qubit_idx = self.n_categorical_qubits + i
            theta = angles[qubit_idx][0]
            
            # Map theta from [0, π] to [-1, 1]
            continuous_values[i] = 2 * theta / np.pi - 1
        
        return continuous_values

# Made with Bob
