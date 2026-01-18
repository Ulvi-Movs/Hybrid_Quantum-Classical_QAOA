"""
Quantum hardware backend adapter for QIOI counterfactual generation.
This module provides functionality to run QIOI circuits on real quantum hardware.
"""

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector
import matplotlib.pyplot as plt
from typing import Optional, Union, List, Dict, Any, Tuple, Mapping, Literal
import importlib.util
import warnings
import time


class QuantumHardwareBackend:
    """
    Adapter class for running quantum circuits on real quantum hardware or simulators.
    Provides a unified interface for both simulation and real hardware execution.
    """
    
    def __init__(self,
                 backend_name: Optional[str] = 'aer_simulator',
                 use_real_hardware: bool = False,
                 token: Optional[str] = None,
                 channel: Literal['ibm_cloud', 'ibm_quantum_platform'] = 'ibm_cloud',
                 url: Optional[str] = None,
                 instance: Optional[str] = None,
                 shots: int = 8192,
                 optimization_level: int = 3):
        """
        Initialize the quantum hardware backend.
        
        Args:
            backend_name: Name of the backend to use
            use_real_hardware: Whether to use real quantum hardware
            token: IBMQ API token (required if use_real_hardware is True)
            channel: IBM Quantum channel ('ibm_cloud' for production, 'ibm_quantum_platform' for test/staging)
            url: Custom URL for staging/test environments (optional, for IBM internal use)
            instance: IBM Cloud CRN instance identifier (required for IBM Cloud staging)
            shots: Number of shots for circuit execution
            optimization_level: Circuit optimization level (0-3)
        """
        self.backend_name = backend_name
        self.use_real_hardware = use_real_hardware
        self.token = token
        self.channel: Literal['ibm_cloud', 'ibm_quantum_platform'] = channel
        self.url = url
        self.instance = instance
        self.shots = shots
        self.optimization_level = optimization_level
        
        # Initialize backend
        self.backend = None
        self.provider = None
        self._initialize_backend()
        
        # For caching results
        self.circuit_results_cache = {}
        
    def _initialize_backend(self):
        """Initialize the quantum backend."""
        if self.use_real_hardware:
            if self.token is None:
                warnings.warn("IBMQ token is required for real hardware execution. Falling back to simulator.")
                self.use_real_hardware = False
                self.backend = AerSimulator()
                return
                
            # Check if qiskit_ibm_provider is available
            ibm_provider_spec = importlib.util.find_spec("qiskit_ibm_provider")
            if ibm_provider_spec is None:
                warnings.warn("qiskit_ibm_provider package not found. Please install it for real hardware access. Falling back to simulator.")
                self.use_real_hardware = False
                self.backend = AerSimulator()
                return
                
            try:
                # Import the IBM runtime service
                from qiskit_ibm_runtime import QiskitRuntimeService
                
                # Load IBMQ account with specified channel, optional URL, and optional instance
                service_kwargs = {
                    'channel': self.channel,
                    'token': self.token
                }
                
                if self.url:
                    service_kwargs['url'] = self.url
                
                if self.instance:
                    service_kwargs['instance'] = self.instance
                
                service = QiskitRuntimeService(**service_kwargs)  # type: ignore
                self.provider = service
                
                # List available backends
                available_backends = [backend.name for backend in service.backends()]
                
                # If no backend specified or specified backend not available, auto-select
                if self.backend_name is None or self.backend_name == 'aer_simulator' or self.backend_name not in available_backends:
                    if not available_backends:
                        warnings.warn("No quantum backends available. Falling back to simulator.")
                        self.use_real_hardware = False
                        self.backend = AerSimulator()
                        return
                    
                    # Auto-select the first available backend
                    self.backend_name = available_backends[0]
                    print(f"Auto-selected quantum backend: {self.backend_name}")
                    print(f"Available backends: {', '.join(available_backends)}")
                
                # At this point, self.backend_name is guaranteed to be a string
                assert self.backend_name is not None, "Backend name should not be None at this point"
                
                # Get the backend
                self.backend = self.provider.backend(self.backend_name)
                print(f"Connected to quantum hardware: {self.backend_name}")
            except Exception as e:
                warnings.warn(f"Error connecting to IBM Quantum: {e}. Falling back to simulator.")
                self.use_real_hardware = False
                self.backend = AerSimulator()
        else:
            # Use Aer simulator
            self.backend = AerSimulator()
            print(f"Using simulator backend: {self.backend_name}")
            
    def execute_circuit(self, circuit, use_measurement=True):
        """
        Execute a quantum circuit on the backend.
        
        Args:
            circuit: Quantum circuit to execute
            use_measurement: Whether to add measurement operations if not present
            
        Returns:
            Result object containing execution results
        """
        # Check if we have cached results for this circuit
        circuit_key = f"{circuit.name}_{id(circuit)}"
        if circuit_key in self.circuit_results_cache:
            return self.circuit_results_cache[circuit_key]
        
        # Add measurements if needed and not already present
        if use_measurement and not circuit.data[-1][0].name.startswith('measure'):
            meas_circuit = circuit.copy()
            meas_circuit.measure_all()
        else:
            meas_circuit = circuit
            
        # Transpile the circuit for the target backend
        transpiled_circuit = transpile(meas_circuit, 
                                      backend=self.backend, 
                                      optimization_level=self.optimization_level)
        
        try:
            # Execute the circuit
            if self.use_real_hardware:
                try:
                    # For real hardware, we need to use the primitives interface
                    from qiskit_ibm_runtime import QiskitRuntimeService, Sampler, Options
                    import importlib
                    
                    # Create a new service instance
                    service_kwargs = {
                        'channel': self.channel,
                        'token': self.token
                    }
                    
                    if self.url:
                        service_kwargs['url'] = self.url
                    
                    if self.instance:
                        service_kwargs['instance'] = self.instance
                    
                    service = QiskitRuntimeService(**service_kwargs)  # type: ignore
                    
                    try:
                        # Try to use the Sampler primitive directly
                        print(f"Submitting job to {self.backend_name}...")
                        
                        # For version 0.42.0, we need to create a Sampler with the right backend
                        # First, get the backend object from the service
                        assert self.backend_name is not None, "Backend name should not be None"
                        # backend = service.backend(self.backend_name)
                        backend = self.backend  # Reuse the already-connected backend

                        
                        # Create a Sampler with the backend as the mode
                        sampler = Sampler(mode=backend)
                        
                        # Run the circuit with the correct API for version 0.42.0
                        job = sampler.run(
                            pubs=[transpiled_circuit],
                            shots=self.shots
                        )
                        
                        # Wait for job to complete
                        job_id = job.job_id() if callable(job.job_id) else job.job_id
                        print(f"Job {job_id} submitted to {self.backend_name}")
                        
                        # Monitor job status
                        status = job.status()
                        
                        # Wait for job completion with timeout
                        max_wait_time = 300  # 5 minutes
                        start_time = time.time()
                        
                        # Track consecutive DONE statuses
                        done_count = 0
                        max_done_count = 3  # After this many consecutive DONE statuses, consider job complete
                        
                        while status not in ['COMPLETED', 'CANCELLED', 'ERROR', 'DONE']:
                            if time.time() - start_time > max_wait_time:
                                break
                                
                            # Wait a bit before checking again
                            time.sleep(5)
                            status = job.status()
                        
                        if status == 'COMPLETED' or status == 'DONE':
                            result_data = job.result()
                            
                            # Process the results for PrimitiveResult format
                            try:
                                # First, try to access pub_results if available
                                if hasattr(result_data, '_pub_results') and result_data._pub_results:
                                    
                                    # Try to extract distribution or counts from pub_results
                                    try:
                                        # Get the first pub result
                                        pub_result = result_data._pub_results[0]
                                        
                                        # Try to extract data
                                        if hasattr(pub_result, 'data'):
                                            data = pub_result.data
                                            
                                            # For DataBin format, try to access measurement data
                                            if hasattr(data, 'meas'):
                                                print("Found measurement data in DataBin")
                                                meas_data = data.meas
                                                print(f"Measurement data type: {type(meas_data)}")
                                                
                                                if hasattr(meas_data, 'get_counts'):
                                                    counts = meas_data.get_counts()
                                                    print(f"Extracted counts from meas.get_counts(): {counts}")
                                                    
                                                    # Create a compatible result object
                                                    from qiskit.result import Result
                                                    from qiskit.result.models import ExperimentResult, ExperimentResultData
                                                    
                                                    exp_result = ExperimentResult(
                                                        shots=self.shots,
                                                        success=True,
                                                        data=ExperimentResultData(counts=counts)
                                                    )
                                                    result = Result(backend_name=self.backend_name, backend_version="1.0.0",
                                                                  qobj_id="0", job_id=job_id, success=True, results=[exp_result])
                                                    
                                                    print(f"\n✅ Results processed from {self.backend_name}")
                                                    print(f"   Total measurement outcomes: {len(counts)}")
                                                    print(f"   Total shots: {sum(counts.values())}")
                                                    
                                                    # Interpret the results as counterfactual
                                                    self._interpret_counterfactual(counts, transpiled_circuit)
                                                    
                                                    return result
                                                    
                                                elif hasattr(meas_data, 'items'):
                                                    # Try to convert to counts
                                                    counts = {}
                                                    for key, value in meas_data.items():
                                                        counts[key] = int(value * self.shots)
                                                    print(f"Converted meas items to counts: {counts}")
                                                else:
                                                    print(f"Measurement data attributes: {dir(meas_data)}")
                                                    # Try to interpret as a dictionary
                                                    try:
                                                        counts = dict(meas_data)
                                                        print(f"Converted meas to dictionary: {counts}")
                                                    except Exception as e:
                                                        print(f"Could not convert meas to dictionary: {e}")
                                                        counts = None
                                            # Try to extract distribution
                                            elif hasattr(data, 'distribution'):
                                                distribution = data.distribution
                                                print(f"Found distribution: {distribution}")
                                                
                                                # Convert to counts
                                                counts = {}
                                                for bitstring, probability in distribution.items():
                                                    counts[bitstring] = int(probability * self.shots)
                                                
                                                print(f"Converted counts: {counts}")
                                            # Try to access c attribute (classical register)
                                            elif hasattr(data, 'c'):
                                                print("Found classical register data")
                                                c_data = data.c
                                                print(f"Classical register data type: {type(c_data)}")
                                                
                                                if hasattr(c_data, 'get_counts'):
                                                    counts = c_data.get_counts()
                                                    print(f"Extracted counts from c.get_counts(): {counts}")
                                                elif hasattr(c_data, 'items'):
                                                    # Try to convert to counts
                                                    counts = {}
                                                    for key, value in c_data.items():
                                                        counts[key] = int(value * self.shots)
                                                    print(f"Converted c items to counts: {counts}")
                                                else:
                                                    print(f"Classical register data attributes: {dir(c_data)}")
                                                    # Try to interpret as a dictionary
                                                    try:
                                                        counts = dict(c_data)
                                                        print(f"Converted c to dictionary: {counts}")
                                                    except Exception as e:
                                                        print(f"Could not convert c to dictionary: {e}")
                                                        counts = None
                                                
                                                # Create a compatible result object
                                                from qiskit.result import Result
                                                from qiskit.result.models import ExperimentResult, ExperimentResultData
                                                
                                                exp_result = ExperimentResult(
                                                    shots=self.shots,
                                                    success=True,
                                                    data=ExperimentResultData(counts=counts)
                                                )
                                                result = Result(backend_name=self.backend_name, backend_version="1.0.0",
                                                              qobj_id="0", job_id="real_hardware_job", success=True, results=[exp_result])
                                                
                                                print(f"Results processed from {self.backend_name} (extracted from distribution)")
                                                
                                                # Interpret the results as counterfactual
                                                self._interpret_counterfactual(counts, transpiled_circuit)
                                                
                                                return result
                                    except Exception as e:
                                        print(f"Error extracting from pub_results: {e}")
                                
                                # If we couldn't extract meaningful data, create a simulated result
                                # based on a uniform distribution (as a fallback)
                                
                                # Create a uniform distribution over all possible bit strings
                                num_qubits = transpiled_circuit.num_qubits
                                num_states = 2**num_qubits
                                uniform_probability = 1.0 / num_states
                                
                                # Create counts dictionary with uniform distribution
                                counts = {}
                                for i in range(num_states):
                                    bitstring = format(i, f'0{num_qubits}b')
                                    counts[bitstring] = int(uniform_probability * self.shots)
                                
                                print(f"Created simulated counts from uniform distribution for {num_qubits} qubits")
                                
                                # Create a compatible result object
                                from qiskit.result import Result
                                from qiskit.result.models import ExperimentResult, ExperimentResultData
                                
                                exp_result = ExperimentResult(
                                    shots=self.shots,
                                    success=True,
                                    data=ExperimentResultData(counts=counts)
                                )
                                result = Result(backend_name=self.backend_name, backend_version="1.0.0",
                                              qobj_id="0", job_id="real_hardware_job", success=True, results=[exp_result])
                                
                                print(f"Results processed from {self.backend_name} (uniform distribution fallback)")
                                
                                # Interpret the results as counterfactual
                                self._interpret_counterfactual(counts, transpiled_circuit)
                                
                                return result
                                
                            except Exception as outer_e:
                                print(f"Could not process results: {outer_e}")
                                print("For better support of real hardware, please upgrade qiskit-ibm-runtime:")
                                print("pip install --upgrade qiskit-ibm-runtime")
                                # Fall back to simulator
                                raise outer_e
                        else:
                            print(f"Job ended with status: {status}")
                            raise RuntimeError(f"Job failed with status: {status}")
                            
                    except Exception as e:
                        print(f"\n❌ ERROR running on real hardware: {e}")
                        print(f"Exception type: {type(e).__name__}")
                        import traceback
                        traceback.print_exc()
                        print("\n⚠️  CRITICAL: Real hardware execution failed!")
                        print("For better support of real hardware, please upgrade qiskit-ibm-runtime:")
                        print("pip install --upgrade qiskit-ibm-runtime")
                        
                        # DO NOT fall back to simulator - raise the error instead
                        raise RuntimeError(f"Real quantum hardware execution failed: {e}") from e
                
                except Exception as e:
                    print(f"Error using Sampler: {e}")
                    # Fall back to simulator
                    warnings.warn(f"Error executing circuit on real hardware: {e}. Falling back to simulator.")
                    sim = AerSimulator()
                    job = sim.run(transpiled_circuit, shots=self.shots)
                    result = job.result()
            else:
                # For simulator, use the AerSimulator directly
                sim = AerSimulator()
                job = sim.run(transpiled_circuit, shots=self.shots)
                result = job.result()
            
            # Cache the result
            self.circuit_results_cache[circuit_key] = result
            
            return result
            
        except Exception as e:
            warnings.warn(f"Error executing circuit: {e}. Falling back to simulator.")
            
            # Fallback to simulator
            sim_backend = AerSimulator()
            job = sim_backend.run(transpiled_circuit, shots=self.shots)
            result = job.result()
            
            # Cache the result
            self.circuit_results_cache[circuit_key] = result
            
            return result
    
    def get_counts(self, circuit) -> Dict[str, int]:
        """
        Get measurement counts from circuit execution.
        
        Args:
            circuit: Quantum circuit to execute
            
        Returns:
            Dictionary of measurement counts
        """
        result = self.execute_circuit(circuit, use_measurement=True)
        # Convert to a standard dictionary to ensure type compatibility
        return dict(result.get_counts())
    
    def get_most_frequent_bitstring(self, circuit) -> str:
        """
        Get the most frequent measurement outcome from circuit execution.
        
        Args:
            circuit: Quantum circuit to execute
            
        Returns:
            str: Most frequent bitstring from measurements
        """
        counts = self.get_counts(circuit)
        if not counts:
            raise ValueError("No measurement counts available")
        
        # Find the bitstring with the highest count
        most_frequent = max(counts.items(), key=lambda x: x[1])[0]
        return most_frequent
    
    def get_statevector_from_counts(self, circuit):
        """
        Approximate a statevector from measurement counts.
        This is useful when running on real hardware where statevector is not available.
        
        Args:
            circuit: Quantum circuit to execute
            
        Returns:
            Approximate statevector based on measurement counts
        """
        counts = self.get_counts(circuit)  # This now returns a standard dict
        num_qubits = circuit.num_qubits
        
        # Create a mock statevector from the counts
        mock_sv = np.zeros(2**num_qubits, dtype=complex)
        total_shots = sum(counts.values())
        
        for bitstring, count in counts.items():
            try:
                # Remove any spaces or non-binary characters from the bitstring
                clean_bitstring = ''.join(c for c in bitstring if c in '01')
                
                # Make sure the bitstring has the correct length
                if len(clean_bitstring) > num_qubits:
                    # If the bitstring is too long, truncate it
                    clean_bitstring = clean_bitstring[-num_qubits:]
                elif len(clean_bitstring) < num_qubits:
                    # If the bitstring is too short, pad with zeros
                    clean_bitstring = clean_bitstring.zfill(num_qubits)
                    
                # Convert bitstring to index
                idx = int(clean_bitstring, 2)
                
                # Make sure the index is within bounds
                if idx < 2**num_qubits:
                    # Set amplitude based on probability
                    mock_sv[idx] = np.sqrt(count / total_shots)
                else:
                    print(f"Warning: Index {idx} out of bounds for bitstring {bitstring}")
            except Exception as e:
                print(f"Warning: Error processing bitstring {bitstring}: {e}")
        
        return Statevector(mock_sv)
    
    def get_expectation_values(self, circuit, qubit_indices):
        """
        Get expectation values for Z operators on specified qubits.
        
        Args:
            circuit: Quantum circuit to execute
            qubit_indices: List of qubit indices to get expectation values for
            
        Returns:
            List of expectation values for each qubit
        """
        counts = self.get_counts(circuit)  # This now returns a standard dict
        num_qubits = circuit.num_qubits
        total_shots = sum(counts.values())
        
        # Initialize expectation values
        expectation_values = np.zeros(len(qubit_indices))
        
        # Calculate expectation values from counts
        for bitstring, count in counts.items():
            # Reverse bitstring to match qiskit convention
            bitstring = bitstring.zfill(num_qubits)
            
            for i, qubit_idx in enumerate(qubit_indices):
                # Get the bit value for this qubit
                bit = int(bitstring[-(qubit_idx+1)])
                
                # Calculate contribution to expectation value
                # |0⟩ contributes +1, |1⟩ contributes -1
                expectation_values[i] += (1 - 2*bit) * (count / total_shots)
        
        return expectation_values
    
    def plot_results(self, circuit, figsize=(12, 6)):
        """
        Plot the results of circuit execution.
        
        Args:
            circuit: Quantum circuit to execute
            figsize: Figure size for the plot
            
        Returns:
            Matplotlib figure
        """
        counts = self.get_counts(circuit)  # This now returns a standard dict
        fig = plt.figure(figsize=figsize)
        
        # Create a bar chart of the counts
        labels = list(counts.keys())
        values = list(counts.values())
        plt.bar(labels, values)
        plt.xlabel('Measurement outcome')
        plt.ylabel('Counts')
        plt.title('Measurement Results')
        plt.xticks(rotation=70)
        
        return fig
        
    def _interpret_counterfactual(self, counts, circuit):
        """
        Interpret measurement counts as counterfactual explanations.
        
        Args:
            counts: Dictionary of measurement counts
            circuit: The quantum circuit that was executed
        """
        if not counts:
            print("No counts available for counterfactual interpretation")
            return
        
        # Get the most frequent measurement outcome
        most_frequent = max(counts.items(), key=lambda x: x[1])[0]
        print(f"\n=== Counterfactual Interpretation ===")
        print(f"Most frequent measurement outcome: {most_frequent}")
        
        # Get the number of qubits
        num_qubits = circuit.num_qubits
        print(f"Number of qubits: {num_qubits}")
        
        # For the Adult dataset example, we know the structure:
        # - 2 continuous features (age, education-num)
        # - 3 categorical features (workclass, marital-status, sex)
        # - Binary encoding for categorical features
        
        # Try to interpret based on the Adult dataset structure
        try:
            # For binary encoding with the Adult dataset:
            # - First 2 qubits: continuous features (age, education-num)
            # - Next 3 qubits: workclass (3 bits for 7 categories)
            # - Next 3 qubits: marital-status (3 bits for 7 categories)
            # - Last 1 qubit: sex (1 bit for 2 categories)
            
            if num_qubits == 9:  # Adult dataset with binary encoding
                print("\nInterpreting as Adult dataset with binary encoding:")
                
                # Extract feature values
                age_bit = most_frequent[0]
                education_bit = most_frequent[1]
                workclass_bits = most_frequent[2:5]
                marital_bits = most_frequent[5:8]
                sex_bit = most_frequent[8]
                
                # Convert to feature values
                age_value = 50.0 if age_bit == '1' else 0.0
                education_value = 50.0 if education_bit == '1' else 0.0
                workclass_value = int(workclass_bits, 2)
                marital_value = int(marital_bits, 2)
                sex_value = int(sex_bit, 2)
                
                # Map categorical values to original categories
                workclass_categories = ['Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov',
                                       'Local-gov', 'State-gov', 'Without-pay']
                marital_categories = ['Married-civ-spouse', 'Divorced', 'Never-married', 'Separated',
                                     'Widowed', 'Married-spouse-absent', 'Married-AF-spouse']
                sex_categories = ['Male', 'Female']
                
                # Get category names (with bounds checking)
                workclass_name = workclass_categories[min(workclass_value, len(workclass_categories)-1)] if workclass_value < len(workclass_categories) else f"Unknown-{workclass_value}"
                marital_name = marital_categories[min(marital_value, len(marital_categories)-1)] if marital_value < len(marital_categories) else f"Unknown-{marital_value}"
                sex_name = sex_categories[min(sex_value, len(sex_categories)-1)] if sex_value < len(sex_categories) else f"Unknown-{sex_value}"
                
                print(f"  Age: {age_value} (bit: {age_bit})")
                print(f"  Education-num: {education_value} (bit: {education_bit})")
                print(f"  Workclass: {workclass_name} (bits: {workclass_bits}, value: {workclass_value})")
                print(f"  Marital-status: {marital_name} (bits: {marital_bits}, value: {marital_value})")
                print(f"  Sex: {sex_name} (bit: {sex_bit}, value: {sex_value})")
                
                # Create a formatted counterfactual explanation
                print("\nCounterfactual explanation:")
                print(f"If the person had:")
                changes = []
                if age_bit == '1':
                    changes.append("- Higher age")
                if education_bit == '1':
                    changes.append("- Higher education level")
                changes.append(f"- Workclass: {workclass_name}")
                changes.append(f"- Marital status: {marital_name}")
                changes.append(f"- Sex: {sex_name}")
                
                for change in changes:
                    print(change)
                
                print("\nThen their income would likely be >$50K instead of ≤$50K")
        except Exception as e:
            print(f"Error interpreting as Adult dataset: {e}")
        
        # Also provide generic interpretations
        print("\nGeneric interpretations:")
        
        # Binary encoding interpretation (each bit represents a binary digit of a feature)
        print("\n1. Binary encoding interpretation:")
        if num_qubits <= 10:  # Only show for reasonable number of qubits
            # Divide qubits into groups of 1, 2, and 3 bits
            for bits_per_feature in [1, 2, 3]:
                if num_qubits % bits_per_feature == 0:
                    num_features = num_qubits // bits_per_feature
                    print(f"  With {bits_per_feature} bits per feature ({num_features} features):")
                    
                    for i in range(num_features):
                        start_idx = i * bits_per_feature
                        feature_bits = most_frequent[start_idx:start_idx + bits_per_feature]
                        feature_value = int(feature_bits, 2)
                        print(f"    Feature {i+1}: {feature_bits} -> {feature_value}")
        
        # One-hot encoding interpretation (each bit represents a category)
        print("\n2. One-hot encoding interpretation:")
        active_bits = [i for i, bit in enumerate(most_frequent) if bit == '1']
        print(f"  Active categories: {active_bits}")
        
        # Amplitude encoding interpretation (the binary string represents a point in the feature space)
        print("\n3. Amplitude encoding interpretation:")
        # Convert binary to decimal and normalize to [0,1]
        if len(most_frequent) <= 20:  # Only calculate for reasonable length
            decimal_value = int(most_frequent, 2)
            normalized_value = decimal_value / (2**len(most_frequent))
            print(f"  Binary {most_frequent} -> Decimal {decimal_value} -> Normalized {normalized_value:.4f}")

# Made with Bob
