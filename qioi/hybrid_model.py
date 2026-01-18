"""
Hybrid QAOA-based QIOI model implementation for counterfactual generation.
"""

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator as Aer
from qiskit.quantum_info import Statevector
from qiskit_optimization.optimizers import COBYLA, SPSA
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.neighbors import KernelDensity
import qiskit.quantum_info as qi
from typing import Literal, Optional

from .hybrid_quantum_circuit import HybridQIOICircuit
from .quantum_hardware import QuantumHardwareBackend


class HybridQAOACounterfactualModel:
    """
    Hybrid QAOA-based model for generating counterfactuals with mixers for categorical features.
    This model follows the Quantum Approximate Optimization Algorithm (QAOA) structure
    with cost and mixer Hamiltonians.
    """
    
    def __init__(self, n_continuous_features, categorical_features_dims, n_qaoa_layers=3,
                 optimizer='cobyla', max_iter=100, mixer_strength=1.0, cost_strength=1.0,
                 use_std_constraint=False, use_boundary_constraint=False, use_density_constraint=False,
                 use_pareto_constraint=False, std_weight=2.0, boundary_weight=1.0, density_weight=1.5,
                 classification_weight=1.5, n_stds=2.0, classifier=None, refine=False,
                 use_two_step_optimization=True, step2_max_iter=50,
                 use_real_hardware=False, quantum_token=None,
                 backend_name='aer_simulator', quantum_channel: Literal['ibm_cloud', 'ibm_quantum_platform'] = 'ibm_cloud',
                 quantum_url: Optional[str] = None, quantum_instance: Optional[str] = None):
        """
        Initialize the hybrid QAOA counterfactual model.
        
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
            step2_max_iter: Maximum iterations for Step 2 optimization (quality improvement)
            quantum_channel: IBM Quantum channel ('ibm_cloud' for production, 'ibm_quantum' for test)
        """
        self.n_continuous_features = n_continuous_features
        self.categorical_features_dims = categorical_features_dims
        self.n_qaoa_layers = n_qaoa_layers
        self.optimizer_name = optimizer
        self.max_iter = max_iter
        self.mixer_strength = mixer_strength
        self.cost_strength = cost_strength
        self.classifier = classifier
        
        # Constraint parameters
        self.use_std_constraint = use_std_constraint
        self.use_boundary_constraint = use_boundary_constraint
        self.use_density_constraint = use_density_constraint
        self.use_pareto_constraint = use_pareto_constraint
        self.std_weight = std_weight
        self.boundary_weight = boundary_weight
        self.density_weight = density_weight
        self.classification_weight = classification_weight
        self.n_stds = n_stds
        self.refine = refine
        
        # Two-step optimization parameters
        self.use_two_step_optimization = use_two_step_optimization
        self.step2_max_iter = step2_max_iter
        
        # Parameter learning control - DIRECTION-SPECIFIC
        self.parameters_frozen = False  # Flag to freeze parameters during inference
        self.parameters_trained = False  # Flag to track if parameters have been trained
        
        # Direction-specific parameters: separate for 0→1 and 1→0
        # These will be initialized after n_qaoa_layers is known
        self.parameters_trained_0to1 = False  # Track if 0→1 parameters are trained
        self.parameters_trained_1to0 = False  # Track if 1→0 parameters are trained
        
        # Pareto front tracking
        self.pareto_front = []
        self.pareto_front_scores = []
        
        # Calculate total number of qubits needed
        self.n_categorical_qubits = sum(categorical_features_dims)
        self.n_continuous_qubits = n_continuous_features
        self.n_qubits = self.n_categorical_qubits + self.n_continuous_qubits
        
        # Initialize QAOA parameters (gamma for cost, beta for mixer)
        # Keep old parameters for backward compatibility
        self.gamma_params = np.random.uniform(0, 2*np.pi, n_qaoa_layers)  # Cost Hamiltonian angles
        self.beta_params = np.random.uniform(0, np.pi, n_qaoa_layers)     # Mixer Hamiltonian angles
        
        # Initialize direction-specific parameters (always initialize to avoid None)
        self.gamma_params_0to1 = np.random.uniform(0, 2*np.pi, n_qaoa_layers)
        self.beta_params_0to1 = np.random.uniform(0, np.pi, n_qaoa_layers)
        self.gamma_params_1to0 = np.random.uniform(0, 2*np.pi, n_qaoa_layers)
        self.beta_params_1to0 = np.random.uniform(0, np.pi, n_qaoa_layers)
        
        # Set up quantum backend
        if use_real_hardware:
            self.quantum_backend = QuantumHardwareBackend(
                backend_name=backend_name,
                use_real_hardware=True,
                token=quantum_token,
                channel=quantum_channel,  # type: ignore
                url=quantum_url,
                instance=quantum_instance,
                shots=8192
            )
            print(f"Using real quantum hardware backend: {backend_name}")
        else:
            self.quantum_backend = QuantumHardwareBackend(
                backend_name=backend_name,
                use_real_hardware=False,
                channel=quantum_channel,  # type: ignore
                url=quantum_url,
                instance=quantum_instance,
                shots=8192
            )
            print(f"Using quantum simulator backend: {backend_name}")
        
        # Initialize optimizer with parameter bounds
        # Bounds: gamma ∈ [0, 2π], beta ∈ [0, π]
        self.optimizer_bounds = [(0, 2*np.pi)] * n_qaoa_layers + [(0, np.pi)] * n_qaoa_layers
        
        if optimizer == 'cobyla':
            self.optimizer = COBYLA(maxiter=max_iter)
            self.use_scipy_optimizer = False
            print("⚠️  Warning: COBYLA doesn't support bounds. Consider using 'l_bfgs_b' for bounded optimization.")
        elif optimizer == 'spsa':
            self.optimizer = SPSA(maxiter=max_iter)
            self.use_scipy_optimizer = False
            print("⚠️  Warning: SPSA doesn't support bounds. Consider using 'l_bfgs_b' for bounded optimization.")
        elif optimizer == 'l_bfgs_b':
            self.optimizer = None  # Will use scipy.optimize.minimize directly
            self.use_scipy_optimizer = True
            print("✅ Using L-BFGS-B optimizer with parameter bounds to prevent accumulation.")
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer}. Use 'cobyla', 'spsa', or 'l_bfgs_b'")
            
        # Data distribution statistics (to be set during fit)
        self.continuous_feature_means = None
        self.continuous_feature_stds = None
        self.continuous_feature_mins = None
        self.continuous_feature_maxs = None
        self.categorical_feature_probs = None
        self.kde = None
        
    def _build_qaoa_circuit(self, x_factual_continuous, x_factual_categorical, gamma_params, beta_params):
        """
        Build a QAOA circuit for counterfactual generation.
        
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
        
        # For categorical features: One-hot encoding
        cat_qubit_idx = 0
        for feat_idx, dim in enumerate(self.categorical_features_dims):
            category = x_factual_categorical[feat_idx]
            if 0 <= category < dim:  # Ensure valid category
                # Apply X gate to the qubit corresponding to the active category
                circuit.x(qr[cat_qubit_idx + category])
            cat_qubit_idx += dim
        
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
        for dim in self.categorical_features_dims:
            # Apply cost to each qubit in the categorical feature
            for i in range(dim):
                circuit.rz(gamma * self.cost_strength, qr[cat_qubit_idx + i])
            cat_qubit_idx += dim
        
        # 3. Add entanglement between continuous features
        # With the fixed partial trace, this provides correlation without causing identical features
        for i in range(self.n_continuous_features - 1):
            qubit_idx = self.n_categorical_qubits + i
            circuit.cx(qr[qubit_idx], qr[qubit_idx + 1])
        
        # 4. Add entanglement within categorical feature groups
        cat_qubit_idx = 0
        for dim in self.categorical_features_dims:
            # Entangle qubits within each categorical feature (preserves one-hot structure)
            for i in range(dim - 1):
                circuit.cx(qr[cat_qubit_idx + i], qr[cat_qubit_idx + i + 1])
            cat_qubit_idx += dim
    
    def _apply_mixer_hamiltonian(self, circuit, qr, beta):
        """
        Apply the mixer Hamiltonian for the QAOA circuit.
        The mixer allows exploration of the solution space.
        
        Args:
            circuit: Quantum circuit to modify
            qr: Quantum register
            beta: Mixer Hamiltonian parameter
        """
        # 1. Mixer for continuous features (simple X rotations)
        for i in range(self.n_continuous_features):
            qubit_idx = self.n_categorical_qubits + i
            circuit.rx(beta * self.mixer_strength, qr[qubit_idx])
        
        # 2. XY mixers for categorical features (preserves one-hot encoding)
        cat_qubit_idx = 0
        for dim in self.categorical_features_dims:
            # Apply XY mixer: sum_i,j (X_i X_j + Y_i Y_j)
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
    
    def fit_classifier(self, X_continuous, X_categorical, y):
        """
        Fit a classifier to determine class boundaries and compute data statistics.
        
        Args:
            X_continuous: Continuous training features
            X_categorical: Categorical training features
            y: Training labels
        """
        if not self.classifier:
            print("Using default classifier: Logistic Regression")
            from sklearn.linear_model import LogisticRegression
            self.classifier = LogisticRegression()
        
        # Combine features for classifier training
        if X_categorical.size == 0:
            # No categorical features, just use continuous features
            X_combined = X_continuous
        else:
            # Combine continuous and categorical features
            X_combined = np.hstack([X_continuous, X_categorical])
        self.classifier.fit(X_combined, y)
        
        # Compute data distribution statistics if using constraints
        if self.use_std_constraint or self.use_boundary_constraint or self.use_density_constraint:
            # Statistics for continuous features
            self.continuous_feature_means = np.mean(X_continuous, axis=0)
            self.continuous_feature_stds = np.std(X_continuous, axis=0)
            self.continuous_feature_mins = np.min(X_continuous, axis=0)
            self.continuous_feature_maxs = np.max(X_continuous, axis=0)
            
            # Statistics for categorical features (probability of each category)
            self.categorical_feature_probs = []
            for i, dim in enumerate(self.categorical_features_dims):
                category_counts = np.zeros(dim)
                for category in X_categorical[:, i]:
                    if 0 <= category < dim:
                        category_counts[int(category)] += 1
                category_probs = category_counts / np.sum(category_counts)
                self.categorical_feature_probs.append(category_probs)
            
            if self.use_density_constraint:
                self.kde = KernelDensity(bandwidth=0.5)
                self.kde.fit(X_combined)
        
        return self
    def train_qaoa_parameters(self, X_continuous_train, X_categorical_train, y_train, 
                             n_samples=None, target_class=None):
        """
        Train QAOA parameters on training set by generating counterfactuals.
        
        This method learns optimal QAOA parameters (gamma and beta) by generating
        counterfactuals for a subset of training samples. The parameters evolve
        through transfer learning across samples.
        
        Args:
            X_continuous_train: Training continuous features
            X_categorical_train: Training categorical features  
            y_train: Training labels
            n_samples: Number of training samples to use (default: min(50, len(X_train)))
            target_class: Target class for counterfactuals (default: opposite of factual)
            
        Returns:
            self: Returns self for method chaining
        """
        if self.parameters_frozen:
            raise ValueError("Cannot train parameters when they are frozen. Call unfreeze_parameters() first.")
        
        if self.classifier is None:
            raise ValueError("Classifier must be fitted before training QAOA parameters")
        
        print("\n" + "="*80)
        print("TRAINING QAOA PARAMETERS")
        print("="*80)
        
        # Determine number of samples
        if n_samples is None:
            n_samples = min(50, len(X_continuous_train))
        
        print(f"Training on {n_samples} samples from training set")
        print(f"Initial parameters:")
        print(f"  Gamma: {self.gamma_params}")
        print(f"  Beta: {self.beta_params}")
        
        # Select random training samples
        indices = np.random.choice(len(X_continuous_train), n_samples, replace=False)
        
        successful_training = 0
        for i, idx in enumerate(indices):
            x_continuous = X_continuous_train[idx]
            x_categorical = X_categorical_train[idx] if len(X_categorical_train) > 0 else np.array([])
            y_factual = y_train[idx]
            
            # Determine target class
            if target_class is None:
                target = 1 - y_factual  # Flip class
            else:
                target = target_class
            
            if (i + 1) % 10 == 0:
                print(f"  Training sample {i+1}/{n_samples}...")
            
            try:
                # Generate counterfactual (parameters will update)
                cf_continuous, cf_categorical = self.generate_counterfactual(
                    x_continuous, x_categorical, target_class=target
                )
                successful_training += 1
            except Exception as e:
                print(f"  Warning: Failed to generate counterfactual for sample {i+1}: {e}")
                continue
        
        print(f"\n✅ Parameter training complete!")
        print(f"  Successful: {successful_training}/{n_samples}")
        print(f"  Final parameters:")
        print(f"    Gamma: {self.gamma_params}")
        print(f"    Beta: {self.beta_params}")
        
        self.parameters_trained = True
        print("="*80)
        

    def train_qaoa_parameters_bidirectional(self, X_continuous_train, X_categorical_train, y_train, 
                                           n_samples_per_direction=None):
        """
        Train QAOA parameters for BOTH directions (0→1 and 1→0) separately.
        
        This method trains two sets of parameters:
        - gamma_params_0to1, beta_params_0to1: For flipping class 0 to class 1
        - gamma_params_1to0, beta_params_1to0: For flipping class 1 to class 0
        
        Args:
            X_continuous_train: Training continuous features
            X_categorical_train: Training categorical features  
            y_train: Training labels
            n_samples_per_direction: Number of samples to use per direction (default: all available)
            
        Returns:
            dict: Statistics for both directions
        """
        if self.parameters_frozen:
            raise ValueError("Cannot train parameters when they are frozen. Call unfreeze_parameters() first.")
        
        if self.classifier is None:
            raise ValueError("Classifier must be fitted before training QAOA parameters")
        
        print("\n" + "="*80)
        print("TRAINING BIDIRECTIONAL QAOA PARAMETERS")
        print("="*80)
        
        # Separate samples by class
        class_0_indices = np.where(y_train == 0)[0]
        class_1_indices = np.where(y_train == 1)[0]
        
        print(f"Class 0 samples: {len(class_0_indices)}")
        print(f"Class 1 samples: {len(class_1_indices)}")
        
        # Determine samples per direction
        if n_samples_per_direction is None:
            n_samples_0to1 = len(class_0_indices)
            n_samples_1to0 = len(class_1_indices)
        else:
            n_samples_0to1 = min(n_samples_per_direction, len(class_0_indices))
            n_samples_1to0 = min(n_samples_per_direction, len(class_1_indices))
        
        results = {
            '0to1': {'n_samples': n_samples_0to1, 'successful': 0},
            '1to0': {'n_samples': n_samples_1to0, 'successful': 0}
        }
        
        # ========== TRAIN 0→1 PARAMETERS ==========
        print(f"\n{'='*80}")
        print(f"DIRECTION 1/2: Training 0→1 parameters")
        print(f"{'='*80}")
        print(f"Training on {n_samples_0to1} samples from class 0")
        print(f"Initial parameters:")
        print(f"  Gamma: {self.gamma_params_0to1}")
        print(f"  Beta: {self.beta_params_0to1}")
        
        # Set current parameters to 0→1
        self.gamma_params = self.gamma_params_0to1.copy()
        self.beta_params = self.beta_params_0to1.copy()
        
        # Select samples from class 0
        selected_indices_0 = np.random.choice(class_0_indices, n_samples_0to1, replace=False)
        
        for i, idx in enumerate(selected_indices_0):
            x_continuous = X_continuous_train[idx]
            x_categorical = X_categorical_train[idx] if len(X_categorical_train) > 0 else np.array([])
            
            # if (i + 1) % 10 == 0 or i == 0:
            #     print(f"  Sample {i+1}/{n_samples_0to1}: Class 0 → 1")
            print(f"  Sample {i+1}/{n_samples_0to1}: Class 0 → 1")
            
            try:
                # Generate counterfactual (parameters will update)
                cf_continuous, cf_categorical = self.generate_counterfactual(
                    x_continuous, x_categorical, target_class=1
                )
                results['0to1']['successful'] += 1
            except Exception as e:
                if i < 5:  # Only print first few errors
                    print(f"  Warning: Failed for sample {i+1}: {e}")
                continue
        
        # Save trained 0→1 parameters
        self.gamma_params_0to1 = self.gamma_params.copy()
        self.beta_params_0to1 = self.beta_params.copy()
        self.parameters_trained_0to1 = True
        
        print(f"\n✅ 0→1 training complete!")
        print(f"  Successful: {results['0to1']['successful']}/{n_samples_0to1}")
        print(f"  Final 0→1 parameters:")
        print(f"    Gamma: {self.gamma_params_0to1}")
        print(f"    Beta: {self.beta_params_0to1}")
        
        # ========== TRAIN 1→0 PARAMETERS ==========
        print(f"\n{'='*80}")
        print(f"DIRECTION 2/2: Training 1→0 parameters")
        print(f"{'='*80}")
        print(f"Training on {n_samples_1to0} samples from class 1")
        print(f"Initial parameters:")
        print(f"  Gamma: {self.gamma_params_1to0}")
        print(f"  Beta: {self.beta_params_1to0}")
        
        # Set current parameters to 1→0
        self.gamma_params = self.gamma_params_1to0.copy()
        self.beta_params = self.beta_params_1to0.copy()
        
        # Select samples from class 1
        selected_indices_1 = np.random.choice(class_1_indices, n_samples_1to0, replace=False)
        
        for i, idx in enumerate(selected_indices_1):
            x_continuous = X_continuous_train[idx]
            x_categorical = X_categorical_train[idx] if len(X_categorical_train) > 0 else np.array([])
            
            # if (i + 1) % 10 == 0 or i == 0:
            #     print(f"  Sample {i+1}/{n_samples_1to0}: Class 1 → 0")
            print(f"  Sample {i+1}/{n_samples_1to0}: Class 1 → 0")
            
            try:
                # Generate counterfactual (parameters will update)
                cf_continuous, cf_categorical = self.generate_counterfactual(
                    x_continuous, x_categorical, target_class=0
                )
                results['1to0']['successful'] += 1
            except Exception as e:
                if i < 5:  # Only print first few errors
                    print(f"  Warning: Failed for sample {i+1}: {e}")
                continue
        
        # Save trained 1→0 parameters
        self.gamma_params_1to0 = self.gamma_params.copy()
        self.beta_params_1to0 = self.beta_params.copy()
        self.parameters_trained_1to0 = True
        
        print(f"\n✅ 1→0 training complete!")
        print(f"  Successful: {results['1to0']['successful']}/{n_samples_1to0}")
        print(f"  Final 1→0 parameters:")
        print(f"    Gamma: {self.gamma_params_1to0}")
        print(f"    Beta: {self.beta_params_1to0}")
        
        # Mark overall training as complete
        self.parameters_trained = True
        
        print(f"\n{'='*80}")
        print("✅ BIDIRECTIONAL TRAINING COMPLETE!")
        print(f"{'='*80}")
        print(f"0→1: {results['0to1']['successful']}/{results['0to1']['n_samples']} successful")
        print(f"1→0: {results['1to0']['successful']}/{results['1to0']['n_samples']} successful")
        print(f"{'='*80}")
        
        return results
        return self
    
    def freeze_parameters(self):
        """
        Freeze QAOA parameters to prevent updates during inference.
        
        Call this after training parameters on the training set to ensure
        parameters don't change when generating counterfactuals on test set.
        """
        if not self.parameters_trained:
            print("⚠️  Warning: Freezing parameters before training. Consider calling train_qaoa_parameters() first.")
        
        self.parameters_frozen = True
        print(f"\n🔒 Parameters FROZEN")
        print(f"   Gamma: {self.gamma_params}")
        print(f"   Beta: {self.beta_params}")
        print(f"   Parameters will NOT update during inference")
        
        return self
    
    def unfreeze_parameters(self):
        """
        Unfreeze QAOA parameters to allow updates.
        
        Use this if you want to continue training or fine-tuning parameters.
        """
        self.parameters_frozen = False
        print(f"\n🔓 Parameters UNFROZEN")
        print(f"   Parameters will update during counterfactual generation")
        
        return self
    
    def save_parameters(self, filepath):
        """
        Save learned QAOA parameters to disk.
        Saves both unidirectional and bidirectional parameters.
        
        Args:
            filepath: Path to save parameters (will be saved as .npz file)
        """
        np.savez(filepath,
                gamma=self.gamma_params,
                beta=self.beta_params,
                parameters_trained=self.parameters_trained,
                parameters_frozen=self.parameters_frozen,
                # Bidirectional parameters
                gamma_params_0to1=self.gamma_params_0to1,
                beta_params_0to1=self.beta_params_0to1,
                gamma_params_1to0=self.gamma_params_1to0,
                beta_params_1to0=self.beta_params_1to0,
                parameters_trained_0to1=self.parameters_trained_0to1,
                parameters_trained_1to0=self.parameters_trained_1to0)
        print(f"\n💾 Parameters saved to: {filepath}")
        print(f"   Saved both unidirectional and bidirectional parameters")
        
        return self
    
    def load_parameters(self, filepath):
        """
        Load learned QAOA parameters from disk.
        Loads both unidirectional and bidirectional parameters if available.
        
        Args:
            filepath: Path to load parameters from (.npz file)
        """
        data = np.load(filepath)
        
        # Load bidirectional parameters if available
        if 'gamma_params_0to1' in data:
            # BIDIRECTIONAL MODE: Only use direction-specific parameters
            self.gamma_params_0to1 = data['gamma_params_0to1']
            self.beta_params_0to1 = data['beta_params_0to1']
            self.gamma_params_1to0 = data['gamma_params_1to0']
            self.beta_params_1to0 = data['beta_params_1to0']
            self.parameters_trained_0to1 = bool(data['parameters_trained_0to1'])
            self.parameters_trained_1to0 = bool(data['parameters_trained_1to0'])
            
            # Set default parameters to 0→1 (will be switched per counterfactual)
            self.gamma_params = self.gamma_params_0to1.copy()
            self.beta_params = self.beta_params_0to1.copy()
            self.parameters_trained = True
            
            print(f"\n📂 Bidirectional parameters loaded from: {filepath}")
            print(f"   0→1 Gamma: {self.gamma_params_0to1}")
            print(f"   0→1 Beta: {self.beta_params_0to1}")
            print(f"   1→0 Gamma: {self.gamma_params_1to0}")
            print(f"   1→0 Beta: {self.beta_params_1to0}")
            print(f"   ⚠️  Parameters will be switched automatically based on direction")
        else:
            # UNIDIRECTIONAL MODE: Use legacy parameters
            self.gamma_params = data['gamma']
            self.beta_params = data['beta']
            self.parameters_trained = bool(data['parameters_trained'])
            print(f"\n📂 Parameters loaded from: {filepath}")
            print(f"   Gamma: {self.gamma_params}")
            print(f"   Beta: {self.beta_params}")
        
        # Load frozen status (but don't apply it yet - will be set by freeze_parameters())
        self.parameters_frozen = bool(data['parameters_frozen'])
        print(f"   Trained: {self.parameters_trained}")
        print(f"   Frozen status in file: {self.parameters_frozen}")
        
        return self

    def get_parameters_for_direction(self, source_class, target_class):
        """
        Get the appropriate QAOA parameters based on flip direction.
        
        Args:
            source_class: Original class (0 or 1)
            target_class: Target class (0 or 1)
            
        Returns:
            tuple: (gamma_params, beta_params) for the specified direction
        """
        if source_class == 0 and target_class == 1:
            # Use 0→1 parameters if trained, otherwise return the direction-specific initialization
            if self.parameters_trained_0to1:
                print("✅ Using trained 0→1 parameters")
                return self.gamma_params_0to1, self.beta_params_0to1
            else:
                print("⚠️  Using untrained 0→1 parameters (will be trained)")
                return self.gamma_params_0to1, self.beta_params_0to1
        elif source_class == 1 and target_class == 0:
            # Use 1→0 parameters if trained, otherwise return the direction-specific initialization
            if self.parameters_trained_1to0:
                print("✅ Using trained 1→0 parameters")
                return self.gamma_params_1to0, self.beta_params_1to0
            else:
                print("⚠️  Using untrained 1→0 parameters (will be trained)")
                return self.gamma_params_1to0, self.beta_params_1to0
        
        # Fallback: return current gamma/beta params (for backward compatibility with non-directional use)
        print("⚠️  Using legacy parameters (non-directional mode)")
        return self.gamma_params, self.beta_params
    
    def set_parameters_for_direction(self, source_class, target_class):
        """
        Set current QAOA parameters based on flip direction.
        This is called before generating a counterfactual to use the right parameters.
        
        Args:
            source_class: Original class (0 or 1)
            target_class: Target class (0 or 1)
        """
        gamma, beta = self.get_parameters_for_direction(source_class, target_class)
        self.gamma_params = gamma.copy()
        self.beta_params = beta.copy()
    
    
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
            # Trace out all qubits EXCEPT the one we want to measure
            reduced_dm = qi.partial_trace(statevector, [j for j in range(self.n_qubits) if j != qubit_idx])
            
            # Get Bloch vector components
            pauli_z = qi.Operator(qi.Pauli('Z'))
            bloch_z = qi.DensityMatrix(reduced_dm).expectation_value(pauli_z).real
            
            # Map from Bloch sphere Z component to feature value in [-1, 1]
            continuous_values[i] = -bloch_z  # -1 (|0⟩) to +1 (|1⟩)
        
        return continuous_values
    
    def _decode_categorical_features(self, statevector):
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
                # Trace out all qubits EXCEPT the one we want to measure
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
        
    def generate_counterfactual(self, x_factual_continuous, x_factual_categorical, target_class=None):
        """
        Generate a counterfactual example for the given factual point using QAOA.
        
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
        else:
            factual_class = self.classifier.predict([x_factual_combined])[0]
        
        # Set direction-specific parameters ONLY during inference (when frozen)
        # During training, parameters should evolve naturally without being reset
        if self.parameters_frozen:
            self.set_parameters_for_direction(factual_class, target_class)
            print(f"\n🎯 Direction-specific parameters selected: {factual_class}→{target_class}")
            print(f"   Gamma params (first 3): {self.gamma_params[:3]}")
            print(f"   Beta params (first 3): {self.beta_params[:3]}")
        else:
            print(f"\n🎯 Training mode: Using current evolving parameters for {factual_class}→{target_class}")
            print(f"   Current gamma (first 3): {self.gamma_params[:3]}")
            print(f"   Current beta (first 3): {self.beta_params[:3]}")
            
        # PERIODIC QUANTUM SAMPLING: Use quantum hardware every 30th iteration + final 2
        use_hardware_for_optimization = False
        original_backend = None  # Initialize to avoid type errors
        quantum_sampling_interval = 30  # Use quantum hardware every 30 iterations
        iteration_counter = [0]  # Use list to allow modification in nested function
        
        if hasattr(self, 'quantum_backend'):
            backend = self.quantum_backend
            assert backend is not None, "quantum_backend should not be None"
            if backend.use_real_hardware:
                print("\n🔄 Periodic Quantum Sampling Mode:")
                print(f"   • Quantum hardware every {quantum_sampling_interval} iterations")
                print(f"   • Final 2 iterations on quantum hardware")
                print(f"   • All other iterations on simulator (fast)")
                # Temporarily disable hardware for optimization
                original_backend = backend
                delattr(self, 'quantum_backend')
                use_hardware_for_optimization = True
        
        # Define the objective function for QAOA parameter optimization
        def objective_function(params):
            iteration_counter[0] += 1
            current_iteration = iteration_counter[0]
            
            # Determine if this iteration should use quantum hardware
            use_quantum_this_iteration = False
            if use_hardware_for_optimization and original_backend is not None:
                # Check if this is a periodic sampling iteration (30, 60, 90, etc.)
                is_periodic = (current_iteration % quantum_sampling_interval == 0)
                # Check if this is one of the final 2 iterations (approximate based on max_iter)
                is_final = (current_iteration >= self.max_iter - 1)
                
                if is_periodic or is_final:
                    use_quantum_this_iteration = True
                    # Temporarily restore quantum backend for this iteration
                    self.quantum_backend = original_backend
                    if is_periodic:
                        print(f"   🔵 Iteration {current_iteration}: Using quantum hardware (periodic sampling)")
                    else:
                        print(f"   🔵 Iteration {current_iteration}: Using quantum hardware (final iterations)")
            # Split parameters into gamma and beta
            n_params = len(params)
            gamma_params = params[:n_params//2]
            beta_params = params[n_params//2:]
            
            # Debug: Print parameters being used in first iteration
            if current_iteration == 1:
                print(f"   📊 Step 1 Iteration 1 - Parameters being used:")
                print(f"      Gamma (first 3): {gamma_params[:3]}")
                print(f"      Beta (first 3): {beta_params[:3]}")
            
            # Build QAOA circuit with these parameters
            circuit = self._build_qaoa_circuit(
                x_factual_continuous,
                x_factual_categorical,
                gamma_params,
                beta_params
            )
            
            # Execute the circuit and get the statevector
            # IMPORTANT: Always use direct statevector simulation during optimization
            # to preserve phase information. Only use quantum backend for final evaluation.
            try:
                # Try to use statevector simulation first
                statevector = Statevector.from_instruction(circuit)
            except (MemoryError, ValueError) as e:
                # If memory error occurs, fall back to sampling
                print(f"Warning: Statevector simulation failed with error: {e}")
                print("Falling back to sampling-based simulation...")
                
                # Set up the circuit for measurement
                for i in range(self.n_qubits):
                    circuit.measure(i, i)
                
                # Run the circuit with shots
                simulator = Aer(method='automatic')
                job = simulator.run(circuit, shots=8192)
                result = job.result()
                counts = result.get_counts(circuit)
                
                # Create a mock statevector from the counts
                # This is an approximation based on measurement statistics
                mock_sv = np.zeros(2**self.n_qubits, dtype=complex)
                total_shots = sum(counts.values())
                
                for bitstring, count in counts.items():
                    # Convert bitstring to index
                    idx = int(bitstring, 2)
                    # Set amplitude based on probability
                    mock_sv[idx] = np.sqrt(count / total_shots)
                
                statevector = Statevector(mock_sv)
            
            # Decode continuous and categorical features from the statevector
            x_cf_continuous = self._decode_continuous_features(statevector)
            x_cf_categorical = self._decode_categorical_features(statevector)
            
            # Combine features for classifier prediction
            if len(x_cf_categorical) == 0:
                # No categorical features
                x_cf_combined = x_cf_continuous
            else:
                # Combine continuous and categorical features
                x_cf_combined = np.hstack([x_cf_continuous, x_cf_categorical])
            
            # Calculate the loss
            # Calculate individual objective components
            # 1. Distance loss for continuous features (proximity)
            continuous_distance_raw = np.sum((x_factual_continuous - x_cf_continuous) ** 2)
            
            # Normalize distance to [0, 1] range
            # Maximum possible distance: each feature can change by ~2 (from -1 to +1 in standardized space)
            max_distance = 4.0 * len(x_factual_continuous)  # 2² per feature
            continuous_distance_loss = continuous_distance_raw / max_distance if max_distance > 0 else 0
            
            # 2. Distance loss for categorical features (using one-hot encoding distance)
            categorical_distance_loss = 0
            for i, (fact_cat, cf_cat) in enumerate(zip(x_factual_categorical, x_cf_categorical)):
                if fact_cat != cf_cat:
                    categorical_distance_loss += 1  # Add 1 for each different category
            
            # Normalize categorical distance
            if len(x_factual_categorical) > 0:
                categorical_distance_loss = categorical_distance_loss / len(x_factual_categorical)
            
            # 3. Classification loss (counterfactual should be classified as target_class) (validity)
            # This is the MOST IMPORTANT component - must be valid!
            if self.classifier is not None:
                cf_class_prob = self.classifier.predict_proba([x_cf_combined])[0][target_class]
                # Add hard penalty for invalid counterfactuals (prob < 0.5)
                if cf_class_prob < 0.5:
                    # Strong penalty that increases as we get further from valid
                    classification_loss = 2.0 + (0.5 - cf_class_prob) * 4.0
                else:
                    # Small penalty to encourage high confidence
                    classification_loss = (1 - cf_class_prob) * 0.5
            else:
                classification_loss = 0.0
                
            # 4. Sparsity loss (number of features changed)
            sparsity_loss = np.sum(np.abs(x_factual_continuous - x_cf_continuous) > 0.01)
            sparsity_loss += categorical_distance_loss * len(x_factual_categorical)  # Add categorical changes
            # Normalize sparsity
            total_features = len(x_factual_continuous) + len(x_factual_categorical)
            sparsity_loss = sparsity_loss / total_features if total_features > 0 else 0
            
            # 5. Plausibility loss (based on data distribution)
            plausibility_loss = 0.0
            if hasattr(self, 'kde') and self.kde is not None:
                plausibility_loss = -np.exp(self.kde.score_samples([x_cf_combined])[0])
            
            # Store objective values for Pareto front tracking (use raw distance for tracking)
            objective_values = [continuous_distance_raw + categorical_distance_loss * len(x_factual_categorical),
                               classification_loss, sparsity_loss, plausibility_loss]
            
            # Combined loss with optional constraints
            if self.use_pareto_constraint:
                # For Pareto optimization, we track non-dominated solutions
                # but still need a scalar objective for the optimizer
                # We use a weighted sum of objectives as a scalarization
                total_loss = (continuous_distance_loss + categorical_distance_loss +
                             5.0 * classification_loss +  # Increased weight for validity
                             0.3 * sparsity_loss +
                             0.3 * plausibility_loss)
                
                # Track this solution for Pareto front
                self._update_pareto_front((x_cf_continuous, x_cf_categorical), objective_values)
            else:
                # Standard weighted sum approach with normalized components
                # Priority: Validity (5.0) > Distance (1.0) > Sparsity (0.2)
                total_loss = (continuous_distance_loss +
                             categorical_distance_loss +
                             5.0 * classification_loss +  # Strong emphasis on validity
                             0.2 * sparsity_loss)  # Mild preference for sparse changes
            
            # Add standard deviation constraint for continuous features if enabled
            if self.use_std_constraint and self.continuous_feature_means is not None and self.continuous_feature_stds is not None:
                std_loss = 0
                for i in range(len(x_cf_continuous)):
                    # Penalize points that are more than n standard deviations away
                    deviation = abs(x_cf_continuous[i] - self.continuous_feature_means[i]) / self.continuous_feature_stds[i]
                    if deviation > self.n_stds:
                        std_loss += (deviation - self.n_stds) ** 2
                total_loss += self.std_weight * std_loss
            
            # Add boundary constraint for continuous features if enabled
            if self.use_boundary_constraint and self.continuous_feature_mins is not None and self.continuous_feature_maxs is not None:
                boundary_loss = 0
                for i in range(len(x_cf_continuous)):
                    if x_cf_continuous[i] < self.continuous_feature_mins[i]:
                        boundary_loss += (self.continuous_feature_mins[i] - x_cf_continuous[i]) ** 2
                    elif x_cf_continuous[i] > self.continuous_feature_maxs[i]:
                        boundary_loss += (x_cf_continuous[i] - self.continuous_feature_maxs[i]) ** 2
                total_loss += self.boundary_weight * boundary_loss
            
            # Add probability-based constraint for categorical features
            if self.use_std_constraint and self.categorical_feature_probs is not None:
                cat_prob_loss = 0
                for i, cat in enumerate(x_cf_categorical):
                    if 0 <= cat < len(self.categorical_feature_probs[i]):
                        # Penalize categories with very low probability
                        cat_prob = self.categorical_feature_probs[i][int(cat)]
                        if cat_prob < 0.05:  # Threshold for "rare" categories
                            cat_prob_loss += (0.05 - cat_prob) ** 2
                total_loss += self.std_weight * cat_prob_loss
            
            # Add density-based constraint if enabled
            if self.use_density_constraint and self.kde is not None:
                density_score = np.exp(self.kde.score_samples([x_cf_combined])[0])
                density_loss = -np.log(density_score + 1e-10)  # Prevent log(0)
                total_loss += self.density_weight * density_loss
            
            return total_loss
            
        # Store original parameters if frozen (for reset after optimization)
        #TODO I think problem can be here
        if self.parameters_frozen:
            self._original_gamma = self.gamma_params.copy()
            self._original_beta = self.beta_params.copy()
            print(f"\n🔧 Step 1 Optimization (Inference Mode):")
            print(f"   Using trained parameters as initialization")
            print(f"   Parameters will be optimized but NOT saved")
        else:
            self._original_gamma = None
            self._original_beta = None
            print(f"\n🔧 Step 1 Optimization (Training Mode):")
            print(f"   Parameters will be optimized AND saved")
        
        # ALWAYS run optimization (even when frozen)
        # Combine gamma and beta parameters for optimization
        initial_params = np.append(self.gamma_params, self.beta_params)
        print(f"   Initial gamma (first 3): {self.gamma_params[:3]}")
        print(f"   Initial beta (first 3): {self.beta_params[:3]}")
        
        # Run the optimization with bounds (only L-BFGS-B supports bounds)
        if self.optimizer_name == 'l_bfgs_b':
            # Use scipy's minimize with L-BFGS-B method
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
        
        print(f"   Optimized gamma (first 3): {optimized_gamma[:3]}")
        print(f"   Optimized beta (first 3): {optimized_beta[:3]}")
        
        # Save the optimized parameters for future use (LEARNABLE PARAMETERS)
        # Only save if NOT frozen (training mode)
        if not self.parameters_frozen:
            # Training mode: Save optimized parameters for next sample
            self.gamma_params = optimized_gamma
            self.beta_params = optimized_beta
            
            # Also save to direction-specific parameters
            if factual_class == 0 and target_class == 1:
                self.gamma_params_0to1 = optimized_gamma.copy()
                self.beta_params_0to1 = optimized_beta.copy()
                self.parameters_trained_0to1 = True
                print(f"\n✅ Step 1 Complete: Validity optimization finished")
                print(f"   Parameters saved for 0→1 direction (transfer learning)")
            elif factual_class == 1 and target_class == 0:
                self.gamma_params_1to0 = optimized_gamma.copy()
                self.beta_params_1to0 = optimized_beta.copy()
                self.parameters_trained_1to0 = True
                print(f"\n✅ Step 1 Complete: Validity optimization finished")
                print(f"   Parameters saved for 1→0 direction (transfer learning)")
            else:
                print(f"\n✅ Step 1 Complete: Validity optimization finished")
                print(f"   Parameters saved for next counterfactual (transfer learning)")
        else:
            print(f"\n✅ Step 1 Complete: Validity optimization finished")
            print(f"   Parameters FROZEN - not updated (inference mode)")
        
        # TWO-STEP OPTIMIZATION: Step 2 - Quality improvement
        if self.use_two_step_optimization:
            print(f"\n🔄 Starting Step 2: Quality optimization (proximity/sparsity)")
            print(f"   Using Step 1 parameters as initialization")
            print(f"   Max iterations: {self.step2_max_iter}")
            
            # Reset iteration counter for Step 2
            iteration_counter[0] = 0
            
            # Define Step 2 objective function (focuses on quality, not validity)
            def objective_function_step2(params):
                iteration_counter[0] += 1
                current_iteration = iteration_counter[0]
                
                # Determine if this iteration should use quantum hardware
                use_quantum_this_iteration = False
                if use_hardware_for_optimization and original_backend is not None:
                    is_periodic = (current_iteration % quantum_sampling_interval == 0)
                    is_final = (current_iteration >= self.step2_max_iter - 1)
                    
                    if is_periodic or is_final:
                        use_quantum_this_iteration = True
                        self.quantum_backend = original_backend
                        if is_periodic:
                            print(f"   🔵 Step 2 Iteration {current_iteration}: Using quantum hardware (periodic)")
                        else:
                            print(f"   🔵 Step 2 Iteration {current_iteration}: Using quantum hardware (final)")
                
                # Split parameters into gamma and beta
                n_params = len(params)
                gamma_params = params[:n_params//2]
                beta_params = params[n_params//2:]
                
                # Debug: Print parameters being used in first iteration
                if current_iteration == 1:
                    print(f"   📊 Step 2 Iteration 1 - Parameters being used:")
                    print(f"      Gamma (first 3): {gamma_params[:3]}")
                    print(f"      Beta (first 3): {beta_params[:3]}")
                
                # Build QAOA circuit with these parameters
                circuit = self._build_qaoa_circuit(
                    x_factual_continuous,
                    x_factual_categorical,
                    gamma_params,
                    beta_params
                )
                
                # Execute the circuit and get the statevector
                if hasattr(self, 'quantum_backend'):
                    backend = self.quantum_backend
                    assert backend is not None, "quantum_backend should not be None"
                    statevector = backend.get_statevector_from_counts(circuit)
                    if use_hardware_for_optimization:
                        delattr(self, 'quantum_backend')
                else:
                    try:
                        statevector = Statevector.from_instruction(circuit)
                    except (MemoryError, ValueError) as e:
                        print(f"Warning: Statevector simulation failed: {e}")
                        print("Falling back to sampling...")
                        
                        for i in range(self.n_qubits):
                            circuit.measure(i, i)
                        
                        simulator = Aer(method='automatic')
                        job = simulator.run(circuit, shots=8192)
                        result = job.result()
                        counts = result.get_counts(circuit)
                        
                        mock_sv = np.zeros(2**self.n_qubits, dtype=complex)
                        total_shots = sum(counts.values())
                        
                        for bitstring, count in counts.items():
                            idx = int(bitstring, 2)
                            mock_sv[idx] = np.sqrt(count / total_shots)
                        
                        statevector = Statevector(mock_sv)
                
                # Decode features
                x_cf_continuous = self._decode_continuous_features(statevector)
                x_cf_categorical = self._decode_categorical_features(statevector)
                
                # Combine features
                if len(x_cf_categorical) == 0:
                    x_cf_combined = x_cf_continuous
                else:
                    x_cf_combined = np.hstack([x_cf_continuous, x_cf_categorical])
                
                # Step 2: Focus on QUALITY (proximity + sparsity), not validity
                # Assume validity is already achieved from Step 1
                
                # 1. Distance loss (proximity)
                continuous_distance_loss = np.sum((x_factual_continuous - x_cf_continuous) ** 2)
                
                # 2. Categorical distance
                categorical_distance_loss = 0
                for i, (fact_cat, cf_cat) in enumerate(zip(x_factual_categorical, x_cf_categorical)):
                    if fact_cat != cf_cat:
                        categorical_distance_loss += 1
                
                # 3. Sparsity loss (minimize number of changes)
                sparsity_loss = np.sum(np.abs(x_factual_continuous - x_cf_continuous) > 0.01)
                sparsity_loss += categorical_distance_loss
                
                # 4. Plausibility loss
                plausibility_loss = 0.0
                if hasattr(self, 'kde') and self.kde is not None:
                    plausibility_loss = -np.exp(self.kde.score_samples([x_cf_combined])[0])
                
                # Step 2 objective: Minimize distance + sparsity + plausibility
                # NO classification loss (we assume validity from Step 1)
                total_loss = (continuous_distance_loss + categorical_distance_loss +
                             0.5 * sparsity_loss +
                             0.3 * plausibility_loss)
                
                # Add constraints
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
                
                if self.use_density_constraint and self.kde is not None:
                    density_score = np.exp(self.kde.score_samples([x_cf_combined])[0])
                    density_loss = -np.log(density_score + 1e-10)
                    total_loss += self.density_weight * density_loss
                
                return total_loss
            
            # Run Step 2 optimization with reduced iterations
            # Use Step 1 optimized parameters as initialization
            step2_initial_params = np.append(optimized_gamma, optimized_beta)
            print(f"\n🔧 Step 2 Optimization Starting:")
            print(f"   Initial gamma (first 3): {optimized_gamma[:3]}")
            print(f"   Initial beta (first 3): {optimized_beta[:3]}")
            
            # Run Step 2 with bounds if using L-BFGS-B
            if self.optimizer_name == 'l_bfgs_b':
                # Use scipy's minimize with L-BFGS-B method
                result_step2 = minimize(
                    fun=objective_function_step2,
                    x0=step2_initial_params,
                    method='L-BFGS-B',
                    bounds=self.optimizer_bounds,
                    options={'maxiter': self.step2_max_iter}
                )
            else:
                # Use Qiskit optimizers
                if self.optimizer_name == 'cobyla':
                    step2_optimizer = COBYLA(maxiter=self.step2_max_iter)
                else:
                    step2_optimizer = SPSA(maxiter=self.step2_max_iter)
                
                result_step2 = step2_optimizer.minimize(
                    fun=objective_function_step2,
                    x0=step2_initial_params
                )
            
            # Get Step 2 optimized parameters
            if hasattr(result_step2, 'x'):
                step2_optimized_params = np.array(result_step2.x)
            else:
                step2_optimized_params = np.array(result_step2)
            
            # Split parameters
            n_params = len(step2_optimized_params)
            half_params = n_params//2
            optimized_gamma = step2_optimized_params[:half_params]
            optimized_beta = step2_optimized_params[half_params:]
            
            # Update saved parameters with Step 2 results (LEARNABLE)
            if not self.parameters_frozen:
                # Save to both current parameters and direction-specific parameters
                self.gamma_params = optimized_gamma
                self.beta_params = optimized_beta
                
                # Also save to direction-specific parameters
                if factual_class == 0 and target_class == 1:
                    self.gamma_params_0to1 = optimized_gamma.copy()
                    self.beta_params_0to1 = optimized_beta.copy()
                    print(f"\n✅ Step 2 Complete: Quality optimization finished")
                    print(f"   Total Step 2 iterations: {iteration_counter[0]}")
                    print(f"   Final parameters saved for 0→1 direction")
                elif factual_class == 1 and target_class == 0:
                    self.gamma_params_1to0 = optimized_gamma.copy()
                    self.beta_params_1to0 = optimized_beta.copy()
                    print(f"\n✅ Step 2 Complete: Quality optimization finished")
                    print(f"   Total Step 2 iterations: {iteration_counter[0]}")
                    print(f"   Final parameters saved for 1→0 direction")
                else:
                    print(f"\n✅ Step 2 Complete: Quality optimization finished")
                    print(f"   Total Step 2 iterations: {iteration_counter[0]}")
                    print(f"   Final parameters saved for next counterfactual")
            else:
                print(f"\n✅ Step 2 Complete: Quality optimization finished")
                print(f"   Total Step 2 iterations: {iteration_counter[0]}")
                print(f"   Parameters FROZEN - not updated (inference mode)")
        
        # PERIODIC QUANTUM SAMPLING: Restore backend for final evaluation
        if use_hardware_for_optimization and original_backend is not None:
            print(f"\n✅ Optimization complete with periodic quantum sampling!")
            print(f"   Total iterations: {iteration_counter[0]}")
            quantum_iterations = (iteration_counter[0] // quantum_sampling_interval) + 2  # periodic + final 2
            print(f"   Quantum hardware used: ~{quantum_iterations} times")
            print(f"   Simulator used: ~{iteration_counter[0] - quantum_iterations} times")
            print(f"🚀 Final evaluation on quantum hardware with optimized parameters...")
            # Restore the quantum hardware backend for final evaluation
            # Line 607 - Before final evaluation
            if use_hardware_for_optimization and original_backend is not None:
                self.quantum_backend = original_backend
            # CLEAR CACHE to force fresh quantum hardware execution
            self.quantum_backend.circuit_results_cache.clear()

            self.quantum_backend = original_backend
        
        # Generate the counterfactual using the optimized parameters
        circuit = self._build_qaoa_circuit(
            x_factual_continuous,
            x_factual_categorical,
            optimized_gamma,
            optimized_beta
        )
        
        # Execute the circuit and get the statevector
        # IMPORTANT: Always use direct statevector simulation to preserve phase information
        # Only use quantum backend if explicitly running on real hardware
        use_real_hw = hasattr(self, 'quantum_backend') and self.quantum_backend.use_real_hardware
        
        if use_real_hw:
            # Only use quantum backend for REAL hardware execution
            backend = self.quantum_backend
            print(f"\n🔍 Final evaluation on REAL quantum hardware...")
            print(f"   Backend: {backend.backend_name}")
            statevector = backend.get_statevector_from_counts(circuit)
            print(f"   ✅ Real hardware execution complete!")
        else:
            # Use direct statevector simulation (preserves phases)
            try:
                # Try to use statevector simulation first
                statevector = Statevector.from_instruction(circuit)
            except (MemoryError, ValueError) as e:
                # If memory error occurs, fall back to sampling
                print(f"Warning: Statevector simulation failed with error: {e}")
                print("Falling back to sampling-based simulation...")
                
                # Set up the circuit for measurement
                for i in range(self.n_qubits):
                    circuit.measure(i, i)
                
                # Run the circuit with shots
                simulator = Aer(method='automatic')
                job = simulator.run(circuit, shots=8192)
                result = job.result()
                counts = result.get_counts(circuit)
                
                # Create a mock statevector from the counts
                # This is an approximation based on measurement statistics
                mock_sv = np.zeros(2**self.n_qubits, dtype=complex)
                total_shots = sum(counts.values())
                
                for bitstring, count in counts.items():
                    # Convert bitstring to index
                    idx = int(bitstring, 2)
                    # Set amplitude based on probability
                    mock_sv[idx] = np.sqrt(count / total_shots)
                
                statevector = Statevector(mock_sv)
        
        # Decode the counterfactual
        x_cf_continuous = self._decode_continuous_features(statevector)
        x_cf_categorical = self._decode_categorical_features(statevector)
        if self.refine:
            # Apply local search refinement to improve the counterfactual
            refined_cf_continuous, refined_cf_categorical = self.refine_counterfactual(
                x_factual_continuous, x_factual_categorical,
                x_cf_continuous, x_cf_categorical,
                target_class
            )
        else:
            refined_cf_continuous = x_cf_continuous
            refined_cf_categorical = x_cf_categorical
        
        # Reset parameters to trained values if frozen (inference mode)
        if self.parameters_frozen and self._original_gamma is not None:
            self.gamma_params = self._original_gamma
            self.beta_params = self._original_beta
            print(f"\n🔄 Parameters reset to trained values for next sample")
        
        return refined_cf_continuous, refined_cf_categorical
        
    def refine_counterfactual(self, x_factual_continuous, x_factual_categorical,
                             x_cf_continuous, x_cf_categorical, target_class,
                             step_size=0.1, max_iterations=100):
        """
        Refine a counterfactual using two-phase local search with adaptive step size.
        
        Phase 1: Aggressive search to find ANY valid counterfactual (if needed)
        Phase 2: Fine-tuning to find the CLOSEST valid counterfactual
        
        Both phases use adaptive step size that adjusts based on progress.
        
        Args:
            x_factual_continuous: The continuous features of the factual point
            x_factual_categorical: The categorical features of the factual point
            x_cf_continuous: The continuous features of the initial counterfactual
            x_cf_categorical: The categorical features of the initial counterfactual
            target_class: Target class for the counterfactual
            step_size: Initial step size for local search (default: 0.1)
            max_iterations: Maximum number of iterations per phase (default: 100)
            
        Returns:
            refined_cf_continuous, refined_cf_categorical: The refined counterfactual
        """
        # Combine features for classifier prediction
        if len(x_factual_categorical) == 0:
            # No categorical features
            x_factual_combined = x_factual_continuous
        else:
            # Combine continuous and categorical features
            x_factual_combined = np.hstack([x_factual_continuous, x_factual_categorical])
        
        # Get factual class
        if self.classifier is not None:
            factual_class = self.classifier.predict([x_factual_combined])[0]
        else:
            factual_class = 0  # Default if no classifier
        
        # Ensure target class is different from factual class
        if target_class == factual_class:
            print("Warning: Target class is the same as factual class. Using opposite class.")
            target_class = 1 - factual_class  # Assuming binary classification
        
        # Start with quantum-generated counterfactual
        best_cf_continuous = x_cf_continuous.copy()
        best_cf_categorical = x_cf_categorical.copy()
        if len(best_cf_categorical) == 0:
            # No categorical features
            best_combined = best_cf_continuous
        else:
            # Combine continuous and categorical features
            best_combined = np.hstack([best_cf_continuous, best_cf_categorical])
        
        # Calculate initial distance
        continuous_distance = np.sum((x_factual_continuous - best_cf_continuous) ** 2)
        categorical_distance = sum(1 for a, b in zip(x_factual_categorical, best_cf_categorical) if a != b)
        best_distance = continuous_distance + categorical_distance
        
        best_valid = False
        
        # Check if initial counterfactual is already valid (has the target class)
        if self.classifier is not None:
            initial_class = self.classifier.predict([best_combined])[0]
        else:
            initial_class = target_class  # Assume valid if no classifier
        if initial_class == target_class:
            print("Initial counterfactual is already valid. Skipping Phase 1...")
            best_valid = True
        else:
            print("Initial counterfactual is not valid. Starting Phase 1: Validity Search...")
            
            # PHASE 1: Aggressive search to find ANY valid counterfactual
            # Uses adaptive step size that increases if stuck
            search_step = 0.1
            for search_iter in range(max_iterations):
                # 1. Try modifying continuous features
                for i in range(len(x_cf_continuous)):
                    for direction in [-1, 1]:
                        candidate_continuous = best_cf_continuous.copy()
                        candidate_continuous[i] += direction * search_step
                        if len(best_cf_categorical) == 0:
                            # No categorical features
                            candidate_combined = candidate_continuous
                        else:
                            # Combine continuous and categorical features
                            candidate_combined = np.hstack([candidate_continuous, best_cf_categorical])
                        if self.classifier is not None:
                            candidate_class = self.classifier.predict([candidate_combined])[0]
                        else:
                            candidate_class = target_class  # Assume valid if no classifier
                        
                        if candidate_class == target_class:
                            best_cf_continuous = candidate_continuous.copy()
                            best_combined = candidate_combined.copy()
                            continuous_distance = np.sum((x_factual_continuous - best_cf_continuous) ** 2)
                            best_distance = continuous_distance + categorical_distance
                            best_valid = True
                            print(f"Found valid counterfactual at search iteration {search_iter} (continuous feature)")
                            break
                    
                    if best_valid:
                        break
                
                if best_valid:
                    break
                
                # 2. Try modifying categorical features
                for i in range(len(x_cf_categorical)):
                    dim = self.categorical_features_dims[i]
                    current_category = int(best_cf_categorical[i])
                    
                    for new_category in range(dim):
                        if new_category != current_category:
                            candidate_categorical = best_cf_categorical.copy()
                            candidate_categorical[i] = new_category
                            if len(candidate_categorical) == 0:
                                # No categorical features
                                candidate_combined = best_cf_continuous
                            else:
                                # Combine continuous and categorical features
                                candidate_combined = np.hstack([best_cf_continuous, candidate_categorical])
                            if self.classifier is not None:
                                candidate_class = self.classifier.predict([candidate_combined])[0]
                            else:
                                candidate_class = target_class  # Assume valid if no classifier
                            
                            if candidate_class == target_class:
                                best_cf_categorical = candidate_categorical.copy()
                                best_combined = candidate_combined.copy()
                                categorical_distance = sum(1 for a, b in zip(x_factual_categorical, best_cf_categorical) if a != b)
                                best_distance = continuous_distance + categorical_distance
                                best_valid = True
                                print(f"Found valid counterfactual at search iteration {search_iter} (categorical feature)")
                                break
                    
                    if best_valid:
                        break
                
                if best_valid:
                    print(f"  Phase 1: Found valid counterfactual at iteration {search_iter}")
                    break
                
                # Adaptive step size: increase every 20 iterations if no valid point found
                if search_iter > 0 and search_iter % 20 == 0:
                    search_step *= 1.5
                    search_step = min(search_step, 0.5)  # Cap at 0.5
                    if search_iter % 40 == 0:  # Print less frequently
                        print(f"  Phase 1 iteration {search_iter}: Increasing step size to {search_step:.3f}")
            
            if not best_valid:
                print("Warning: Phase 1 could not find valid counterfactual")
                # Return the original counterfactual if we couldn't find a valid one
                return x_cf_continuous, x_cf_categorical
        
        # PHASE 2: Refine the counterfactual to find the CLOSEST valid one
        if best_valid:
            print("Starting Phase 2: Proximity Optimization...")
            refine_step = 0.05  # Start with smaller step for fine-tuning
            for iteration in range(max_iterations):
                improved = False
                
                # 1. Try small steps in each continuous feature
                for i in range(len(best_cf_continuous)):
                    for direction in [-1, 1]:
                        # Create candidate with small step
                        candidate_continuous = best_cf_continuous.copy()
                        candidate_continuous[i] += direction * refine_step
                        if len(best_cf_categorical) == 0:
                            # No categorical features
                            candidate_combined = candidate_continuous
                        else:
                            # Combine continuous and categorical features
                            candidate_combined = np.hstack([candidate_continuous, best_cf_categorical])
                        
                        # Check if valid (has target class)
                        if self.classifier is not None:
                            candidate_class = self.classifier.predict([candidate_combined])[0]
                        else:
                            candidate_class = target_class  # Assume valid if no classifier
                        
                        if candidate_class == target_class:
                            # Calculate distance
                            continuous_distance = np.sum((x_factual_continuous - candidate_continuous) ** 2)
                            total_distance = continuous_distance + categorical_distance
                            
                            if total_distance < best_distance:
                                best_distance = total_distance
                                best_cf_continuous = candidate_continuous.copy()
                                best_combined = candidate_combined.copy()
                                improved = True
                                if iteration % 10 == 0:
                                    print(f"Iteration {iteration}: Found better counterfactual with distance {best_distance:.6f}")
                
                # 2. Try changing each categorical feature back to its original value if possible
                for i in range(len(best_cf_categorical)):
                    if best_cf_categorical[i] != x_factual_categorical[i]:
                        candidate_categorical = best_cf_categorical.copy()
                        candidate_categorical[i] = x_factual_categorical[i]
                        if len(candidate_categorical) == 0:
                            # No categorical features
                            candidate_combined = best_cf_continuous
                        else:
                            # Combine continuous and categorical features
                            candidate_combined = np.hstack([best_cf_continuous, candidate_categorical])
                        
                        # Check if valid (has target class)
                        if self.classifier is not None:
                            candidate_class = self.classifier.predict([candidate_combined])[0]
                        else:
                            candidate_class = target_class  # Assume valid if no classifier
                        
                        if candidate_class == target_class:
                            # This would reduce categorical distance by 1
                            new_categorical_distance = categorical_distance - 1
                            total_distance = continuous_distance + new_categorical_distance
                            
                            if total_distance < best_distance:
                                best_distance = total_distance
                                best_cf_categorical = candidate_categorical.copy()
                                categorical_distance = new_categorical_distance
                                best_combined = candidate_combined.copy()
                                improved = True
                                if iteration % 10 == 0:
                                    print(f"Iteration {iteration}: Restored categorical feature to original value")
                
                # If no improvement, reduce step size
                if not improved:
                    step_size *= 0.5
                    if step_size < 1e-6:
                        print(f"Refinement converged after {iteration+1} iterations")
                        break
            
            print(f"Refinement successful. Final distance: {best_distance:.6f}")
            return best_cf_continuous, best_cf_categorical
        else:
            print("Warning: Using original counterfactual as no valid refinement was found")
            return x_cf_continuous, x_cf_categorical
        
    def _update_pareto_front(self, counterfactual, objective_values):
        """
        Update the Pareto front with a new counterfactual solution.
        
        Args:
            counterfactual: The counterfactual solution (continuous and categorical features)
            objective_values: List of objective values [proximity, validity, sparsity, plausibility]
        """
        # Check if this solution is dominated by any solution in the Pareto front
        is_dominated = False
        
        # List of solutions in the current Pareto front that are dominated by the new solution
        dominated_indices = []
        
        for i, (_, existing_scores) in enumerate(zip(self.pareto_front, self.pareto_front_scores)):
            # Check if the new solution is dominated by an existing solution
            if all(existing_scores[j] <= objective_values[j] for j in range(len(objective_values))):
                is_dominated = True
                break
                
            # Check if the new solution dominates an existing solution
            if all(objective_values[j] <= existing_scores[j] for j in range(len(objective_values))):
                dominated_indices.append(i)
        
        # If the new solution is not dominated, add it to the Pareto front
        if not is_dominated:
            # Remove solutions that are dominated by the new solution
            self.pareto_front = [sol for i, sol in enumerate(self.pareto_front) if i not in dominated_indices]
            self.pareto_front_scores = [scores for i, scores in enumerate(self.pareto_front_scores) if i not in dominated_indices]
            
            # Add the new solution to the Pareto front
            self.pareto_front.append(counterfactual)
            self.pareto_front_scores.append(objective_values)
    
    def get_pareto_front(self):
        """
        Get the current Pareto front of non-dominated solutions.
        
        Returns:
            List of counterfactuals on the Pareto front
        """
        return self.pareto_front
        
    def generate_multiple_counterfactuals(self, x_factual_continuous, x_factual_categorical, n_counterfactuals=5, target_class=None):
        """
        Generate multiple counterfactuals for a single factual point by using
        different random initializations.
        
        Args:
            x_factual_continuous: The continuous features of the factual point
            x_factual_categorical: The categorical features of the factual point
            n_counterfactuals: Number of counterfactuals to generate
            target_class: Target class (if None, use opposite class)
            
        Returns:
            List of counterfactuals (continuous and categorical features)
        """
        counterfactuals_continuous = []
        counterfactuals_categorical = []
        
        # Save original parameters to restore later
        original_gamma = self.gamma_params.copy() if hasattr(self.gamma_params, 'copy') else np.array(self.gamma_params)
        original_beta = self.beta_params.copy() if hasattr(self.beta_params, 'copy') else np.array(self.beta_params)
        
        for i in range(n_counterfactuals):
            # Reinitialize parameters with different random values for each run
            self.gamma_params = np.random.uniform(0, 2*np.pi, self.n_qaoa_layers)
            self.beta_params = np.random.uniform(0, np.pi, self.n_qaoa_layers)
            
            # Generate a counterfactual with these parameters
            cf_continuous, cf_categorical = self.generate_counterfactual(
                x_factual_continuous, x_factual_categorical, target_class
            )
            
            counterfactuals_continuous.append(cf_continuous)
            counterfactuals_categorical.append(cf_categorical)
        
        # Restore original parameters
        self.gamma_params = original_gamma
        self.beta_params = original_beta
        
        return counterfactuals_continuous, counterfactuals_categorical

# Made with Bob
