"""
Crossover Operators for Genetic Algorithm

Combines genes from parent individuals to create offspring.
"""

import numpy as np
from typing import List, Tuple
from .population import Individual


class SinglePointCrossover:
    """
    Single-Point Crossover.
    
    Selects a random point and swaps genes after that point
    between two parents.
    """
    
    def __init__(self, probability: float = 0.8):
        """
        Args:
            probability: Probability of performing crossover
        """
        self.probability = probability
    
    def crossover(
        self,
        parent1: Individual,
        parent2: Individual
    ) -> Tuple[Individual, Individual]:
        """
        Perform single-point crossover.
        
        Args:
            parent1: First parent
            parent2: Second parent
            
        Returns:
            Two offspring individuals
        """
        if np.random.random() > self.probability:
            return parent1.copy(), parent2.copy()
        
        gene_length = len(parent1.genes)
        
        # Random crossover point
        point = np.random.randint(1, gene_length)
        
        # Create offspring
        child1_genes = np.concatenate([
            parent1.genes[:point],
            parent2.genes[point:]
        ])
        child2_genes = np.concatenate([
            parent2.genes[:point],
            parent1.genes[point:]
        ])
        
        return (
            Individual(genes=child1_genes),
            Individual(genes=child2_genes)
        )


class TwoPointCrossover:
    """
    Two-Point Crossover.
    
    Selects two random points and swaps the segment between them.
    """
    
    def __init__(self, probability: float = 0.8):
        self.probability = probability
    
    def crossover(
        self,
        parent1: Individual,
        parent2: Individual
    ) -> Tuple[Individual, Individual]:
        """Perform two-point crossover."""
        if np.random.random() > self.probability:
            return parent1.copy(), parent2.copy()
        
        gene_length = len(parent1.genes)
        
        # Two random crossover points
        points = sorted(np.random.choice(range(1, gene_length), size=2, replace=False))
        point1, point2 = points
        
        # Create offspring
        child1_genes = parent1.genes.copy()
        child2_genes = parent2.genes.copy()
        
        child1_genes[point1:point2] = parent2.genes[point1:point2]
        child2_genes[point1:point2] = parent1.genes[point1:point2]
        
        return (
            Individual(genes=child1_genes),
            Individual(genes=child2_genes)
        )


class UniformCrossover:
    """
    Uniform Crossover.
    
    Each gene has independent probability of coming from either parent.
    """
    
    def __init__(self, probability: float = 0.8, swap_probability: float = 0.5):
        """
        Args:
            probability: Probability of performing crossover
            swap_probability: Probability of swapping each gene
        """
        self.probability = probability
        self.swap_probability = swap_probability
    
    def crossover(
        self,
        parent1: Individual,
        parent2: Individual
    ) -> Tuple[Individual, Individual]:
        """Perform uniform crossover."""
        if np.random.random() > self.probability:
            return parent1.copy(), parent2.copy()
        
        gene_length = len(parent1.genes)
        
        # Random mask for each gene
        mask = np.random.random(gene_length) < self.swap_probability
        
        # Create offspring
        child1_genes = np.where(mask, parent2.genes, parent1.genes)
        child2_genes = np.where(mask, parent1.genes, parent2.genes)
        
        return (
            Individual(genes=child1_genes),
            Individual(genes=child2_genes)
        )


class BlendCrossover:
    """
    Blend Crossover (BLX-α).
    
    Creates offspring by blending parent genes with some extension.
    Good for continuous optimization problems.
    """
    
    def __init__(self, probability: float = 0.8, alpha: float = 0.5):
        """
        Args:
            probability: Probability of performing crossover
            alpha: Blend extension factor
        """
        self.probability = probability
        self.alpha = alpha
    
    def crossover(
        self,
        parent1: Individual,
        parent2: Individual,
        bounds: Tuple[float, float] = (0.0, 1.0)
    ) -> Tuple[Individual, Individual]:
        """Perform blend crossover."""
        if np.random.random() > self.probability:
            return parent1.copy(), parent2.copy()
        
        gene_length = len(parent1.genes)
        
        # For each gene, blend between parents with extension
        child1_genes = np.zeros(gene_length, dtype=np.float32)
        child2_genes = np.zeros(gene_length, dtype=np.float32)
        
        for i in range(gene_length):
            g1, g2 = parent1.genes[i], parent2.genes[i]
            diff = abs(g2 - g1)
            low = min(g1, g2) - self.alpha * diff
            high = max(g1, g2) + self.alpha * diff
            
            # Clip to bounds
            low = max(low, bounds[0])
            high = min(high, bounds[1])
            
            child1_genes[i] = np.random.uniform(low, high)
            child2_genes[i] = np.random.uniform(low, high)
        
        return (
            Individual(genes=child1_genes),
            Individual(genes=child2_genes)
        )


class SimulatedBinaryCrossover:
    """
    Simulated Binary Crossover (SBX).
    
    Mimics single-point crossover behavior for continuous variables.
    Commonly used in evolutionary multi-objective optimization.
    """
    
    def __init__(self, probability: float = 0.8, eta: float = 20):
        """
        Args:
            probability: Crossover probability
            eta: Distribution index (higher = more similar to parents)
        """
        self.probability = probability
        self.eta = eta
    
    def crossover(
        self,
        parent1: Individual,
        parent2: Individual,
        bounds: Tuple[float, float] = (0.0, 1.0)
    ) -> Tuple[Individual, Individual]:
        """Perform SBX crossover."""
        if np.random.random() > self.probability:
            return parent1.copy(), parent2.copy()
        
        gene_length = len(parent1.genes)
        child1_genes = parent1.genes.copy()
        child2_genes = parent2.genes.copy()
        
        for i in range(gene_length):
            if np.random.random() < 0.5:  # Only cross some genes
                continue
                
            if abs(parent1.genes[i] - parent2.genes[i]) < 1e-14:
                continue
            
            y1 = min(parent1.genes[i], parent2.genes[i])
            y2 = max(parent1.genes[i], parent2.genes[i])
            
            # Calculate beta
            u = np.random.random()
            beta = 1.0 + (2.0 * (y1 - bounds[0]) / (y2 - y1 + 1e-14))
            alpha = 2.0 - beta ** (-(self.eta + 1))
            
            if u <= 1.0 / alpha:
                betaq = (u * alpha) ** (1.0 / (self.eta + 1))
            else:
                betaq = (1.0 / (2.0 - u * alpha)) ** (1.0 / (self.eta + 1))
            
            c1 = 0.5 * ((y1 + y2) - betaq * (y2 - y1))
            c2 = 0.5 * ((y1 + y2) + betaq * (y2 - y1))
            
            c1 = np.clip(c1, bounds[0], bounds[1])
            c2 = np.clip(c2, bounds[0], bounds[1])
            
            if np.random.random() < 0.5:
                child1_genes[i] = c1
                child2_genes[i] = c2
            else:
                child1_genes[i] = c2
                child2_genes[i] = c1
        
        return (
            Individual(genes=child1_genes),
            Individual(genes=child2_genes)
        )
