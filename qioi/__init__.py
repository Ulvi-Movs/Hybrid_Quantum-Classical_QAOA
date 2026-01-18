"""
Binary Hybrid QAOA: Quantum Approximate Optimization Algorithm for Counterfactual Generation.

This package provides quantum-classical hybrid approaches for generating counterfactual
explanations using QAOA (Quantum Approximate Optimization Algorithm).
"""

__version__ = '0.2.0'

# Import main components for easier access
from .hybrid_model import HybridQAOACounterfactualModel
from .hybrid_model_classaware import ClassAwareHybridQAOACounterfactualModel
from .binary_hybrid_model import BinaryHybridQAOACounterfactualModel
from .quantum_hardware import QuantumHardwareBackend
from .visualization import (
    visualize_counterfactual,
    visualize_multiple_counterfactuals,
    visualize_multiple_counterfactuals_per_factual
)

# Supported features
__features__ = {
    'binary_encoding': True,
    'hybrid_qaoa': True,
    'class_aware_counterfactuals': True,  # NEW: Class-specific distribution constraints
    'quantum_hardware': True,
    'constraint_handling': True,
    'local_refinement': True
}

__all__ = [
    'HybridQAOACounterfactualModel',
    'ClassAwareHybridQAOACounterfactualModel',  # NEW: True counterfactuals with class-specific KDE
    'BinaryHybridQAOACounterfactualModel',
    'QuantumHardwareBackend',
    'visualize_counterfactual',
    'visualize_multiple_counterfactuals',
    'visualize_multiple_counterfactuals_per_factual'
]

# Made with Bob
