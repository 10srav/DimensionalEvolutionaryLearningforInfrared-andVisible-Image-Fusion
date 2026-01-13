"""
Mutation Operators for Genetic Algorithm

Introduces random variations to explore the solution space.
"""

import numpy as np
from typing import Tuple
from .population import Individual


class GaussianMutation:
    """
    Gaussian Mutation.
    
    Adds Gaussian noise to genes with specified probability.
    As described in the DCEvo paper with Pm = 0.1.
    
    Args:
        probability (float): Probability of mutating each individual
        sigma (float): Standard deviation of Gaussian noise
        gene_probability (float): Probability of mutating each gene
    """
    
    def __init__(
        self,
        probability: float = 0.1,
        sigma: float = 0.1,
        gene_probability: float = 0.2
    ):
        self.probability = probability
        self.sigma = sigma
        self.gene_probability = gene_probability
    
    def mutate(
        self,
        individual: Individual,
        bounds: Tuple[float, float] = (0.0, 1.0)
    ) -> Individual:
        """
        Apply Gaussian mutation.
        
        Args:
            individual: Individual to mutate
            bounds: (min, max) bounds for gene values
            
        Returns:
            Mutated individual
        """
        mutant = individual.copy()
        
        if np.random.random() > self.probability:
            return mutant
        
        # Mutate each gene with some probability
        for i in range(len(mutant.genes)):
            if np.random.random() < self.gene_probability:
                noise = np.random.normal(0, self.sigma)
                mutant.genes[i] = np.clip(
                    mutant.genes[i] + noise,
                    bounds[0],
                    bounds[1]
                )
        
        mutant.fitness = None  # Reset fitness
        return mutant


class UniformMutation:
    """
    Uniform Mutation.
    
    Replaces genes with random values from uniform distribution.
    """
    
    def __init__(
        self,
        probability: float = 0.1,
        gene_probability: float = 0.1
    ):
        self.probability = probability
        self.gene_probability = gene_probability
    
    def mutate(
        self,
        individual: Individual,
        bounds: Tuple[float, float] = (0.0, 1.0)
    ) -> Individual:
        """Apply uniform mutation."""
        mutant = individual.copy()
        
        if np.random.random() > self.probability:
            return mutant
        
        for i in range(len(mutant.genes)):
            if np.random.random() < self.gene_probability:
                mutant.genes[i] = np.random.uniform(bounds[0], bounds[1])
        
        mutant.fitness = None
        return mutant


class PolynomialMutation:
    """
    Polynomial Mutation.
    
    Commonly used in multi-objective optimization.
    Creates mutations that are more likely to be close to parent values.
    
    Args:
        probability (float): Mutation probability per individual
        eta (float): Distribution index (higher = smaller mutations)
    """
    
    def __init__(self, probability: float = 0.1, eta: float = 20):
        self.probability = probability
        self.eta = eta
    
    def mutate(
        self,
        individual: Individual,
        bounds: Tuple[float, float] = (0.0, 1.0)
    ) -> Individual:
        """Apply polynomial mutation."""
        mutant = individual.copy()
        
        for i in range(len(mutant.genes)):
            if np.random.random() > 1.0 / len(mutant.genes):
                continue
            
            y = mutant.genes[i]
            lb, ub = bounds
            
            delta1 = (y - lb) / (ub - lb + 1e-14)
            delta2 = (ub - y) / (ub - lb + 1e-14)
            
            u = np.random.random()
            
            if u < 0.5:
                xy = 1.0 - delta1
                val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (self.eta + 1))
                deltaq = val ** (1.0 / (self.eta + 1)) - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (self.eta + 1))
                deltaq = 1.0 - val ** (1.0 / (self.eta + 1))
            
            mutant.genes[i] = np.clip(y + deltaq * (ub - lb), lb, ub)
        
        mutant.fitness = None
        return mutant


class AdaptiveMutation:
    """
    Adaptive Mutation.
    
    Adjusts mutation strength based on generation progress.
    Higher mutation early on, decreasing over generations.
    """
    
    def __init__(
        self,
        initial_sigma: float = 0.2,
        final_sigma: float = 0.01,
        probability: float = 0.1
    ):
        self.initial_sigma = initial_sigma
        self.final_sigma = final_sigma
        self.probability = probability
        self.current_generation = 0
        self.max_generations = 100
    
    def set_generation(self, gen: int, max_gen: int):
        """Update current generation for adaptive sigma."""
        self.current_generation = gen
        self.max_generations = max_gen
    
    @property
    def sigma(self) -> float:
        """Get current sigma based on generation progress."""
        progress = self.current_generation / max(self.max_generations, 1)
        return self.initial_sigma - progress * (self.initial_sigma - self.final_sigma)
    
    def mutate(
        self,
        individual: Individual,
        bounds: Tuple[float, float] = (0.0, 1.0)
    ) -> Individual:
        """Apply adaptive Gaussian mutation."""
        mutant = individual.copy()
        
        if np.random.random() > self.probability:
            return mutant
        
        for i in range(len(mutant.genes)):
            noise = np.random.normal(0, self.sigma)
            mutant.genes[i] = np.clip(
                mutant.genes[i] + noise,
                bounds[0],
                bounds[1]
            )
        
        mutant.fitness = None
        return mutant


class NonUniformMutation:
    """
    Non-Uniform Mutation.
    
    Mutation magnitude decreases non-linearly with generations.
    """
    
    def __init__(self, probability: float = 0.1, b: float = 5.0):
        """
        Args:
            probability: Mutation probability
            b: Shape parameter (higher = faster decrease)
        """
        self.probability = probability
        self.b = b
        self.current_generation = 0
        self.max_generations = 100
    
    def set_generation(self, gen: int, max_gen: int):
        """Update generation info."""
        self.current_generation = gen
        self.max_generations = max_gen
    
    def _delta(self, t: int, T: int, y: float) -> float:
        """Compute mutation delta."""
        r = np.random.random()
        return y * (1 - r ** ((1 - t / T) ** self.b))
    
    def mutate(
        self,
        individual: Individual,
        bounds: Tuple[float, float] = (0.0, 1.0)
    ) -> Individual:
        """Apply non-uniform mutation."""
        mutant = individual.copy()
        
        for i in range(len(mutant.genes)):
            if np.random.random() > self.probability:
                continue
            
            y = mutant.genes[i]
            lb, ub = bounds
            
            if np.random.random() < 0.5:
                delta = self._delta(
                    self.current_generation, self.max_generations, ub - y
                )
                mutant.genes[i] = y + delta
            else:
                delta = self._delta(
                    self.current_generation, self.max_generations, y - lb
                )
                mutant.genes[i] = y - delta
            
            mutant.genes[i] = np.clip(mutant.genes[i], lb, ub)
        
        mutant.fitness = None
        return mutant
