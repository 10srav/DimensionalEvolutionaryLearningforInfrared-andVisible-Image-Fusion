"""
Population Management for Genetic Algorithm

Manages individuals and their fitness values.
"""

import numpy as np
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass, field


@dataclass
class Individual:
    """
    Individual in the population.
    
    Represents a set of loss coefficients and their fitness.
    
    Attributes:
        genes: Array of coefficient values
        fitness: Fitness score (negative loss = higher fitness)
        generation: Generation this individual was created
    """
    genes: np.ndarray
    fitness: float = None
    generation: int = 0
    
    def __post_init__(self):
        if isinstance(self.genes, list):
            self.genes = np.array(self.genes, dtype=np.float32)
    
    def copy(self) -> 'Individual':
        """Create a copy of this individual."""
        return Individual(
            genes=self.genes.copy(),
            fitness=self.fitness,
            generation=self.generation
        )
    
    def to_dict(self, names: List[str] = None) -> dict:
        """Convert genes to named dictionary."""
        if names is None:
            names = [f'coef_{i}' for i in range(len(self.genes))]
        return {name: float(value) for name, value in zip(names, self.genes)}


class Population:
    """
    Population of individuals for genetic algorithm.
    
    Manages a collection of individuals, their evaluation,
    and provides utility methods for selection and evolution.
    
    Args:
        size (int): Population size
        gene_length (int): Number of genes per individual
        bounds (tuple): (min, max) bounds for gene values
        gene_names (list): Optional names for each gene
    """
    
    def __init__(
        self,
        size: int = 5,
        gene_length: int = 7,
        bounds: Tuple[float, float] = (0.0, 1.0),
        gene_names: List[str] = None
    ):
        self.size = size
        self.gene_length = gene_length
        self.bounds = bounds
        self.individuals: List[Individual] = []
        self.generation = 0
        
        if gene_names is None:
            gene_names = [
                'alpha_ssim', 'alpha_deco', 'alpha_grad', 'alpha_int',
                'beta_cls', 'beta_box', 'beta_dfl'
            ][:gene_length]
        self.gene_names = gene_names
    
    def initialize_random(self, seed: int = None):
        """Initialize population with random individuals."""
        if seed is not None:
            np.random.seed(seed)
        
        self.individuals = []
        for _ in range(self.size):
            genes = np.random.uniform(
                self.bounds[0], self.bounds[1], self.gene_length
            ).astype(np.float32)
            self.individuals.append(Individual(genes=genes, generation=0))
    
    def initialize_with_prior(
        self,
        prior_means: np.ndarray,
        prior_std: float = 0.2,
        seed: int = None
    ):
        """Initialize around prior mean values."""
        if seed is not None:
            np.random.seed(seed)
        
        self.individuals = []
        for _ in range(self.size):
            genes = prior_means + np.random.randn(self.gene_length) * prior_std
            genes = np.clip(genes, self.bounds[0], self.bounds[1]).astype(np.float32)
            self.individuals.append(Individual(genes=genes, generation=0))
    
    def evaluate(self, eval_fn: Callable[[np.ndarray], float]):
        """
        Evaluate fitness for all individuals.
        
        Args:
            eval_fn: Function that takes genes and returns loss value
        """
        for ind in self.individuals:
            if ind.fitness is None:
                loss = eval_fn(ind.genes)
                # Fitness is negative loss (lower loss = higher fitness)
                ind.fitness = -loss
    
    def get_best(self) -> Individual:
        """Get individual with highest fitness."""
        return max(self.individuals, key=lambda x: x.fitness if x.fitness is not None else float('-inf'))
    
    def get_worst(self) -> Individual:
        """Get individual with lowest fitness."""
        return min(self.individuals, key=lambda x: x.fitness if x.fitness is not None else float('inf'))
    
    def get_sorted(self, descending: bool = True) -> List[Individual]:
        """Get individuals sorted by fitness."""
        return sorted(
            self.individuals,
            key=lambda x: x.fitness if x.fitness is not None else float('-inf'),
            reverse=descending
        )
    
    def get_statistics(self) -> dict:
        """Get population statistics."""
        fitnesses = [ind.fitness for ind in self.individuals if ind.fitness is not None]
        if not fitnesses:
            return {'best': None, 'worst': None, 'mean': None, 'std': None}
        
        return {
            'best': max(fitnesses),
            'worst': min(fitnesses),
            'mean': np.mean(fitnesses),
            'std': np.std(fitnesses),
            'generation': self.generation
        }
    
    def add_individual(self, individual: Individual):
        """Add individual to population."""
        individual.generation = self.generation
        self.individuals.append(individual)
    
    def replace_worst(self, new_individual: Individual):
        """Replace worst individual with new one."""
        worst_idx = min(
            range(len(self.individuals)),
            key=lambda i: self.individuals[i].fitness if self.individuals[i].fitness is not None else float('inf')
        )
        self.individuals[worst_idx] = new_individual
    
    def next_generation(self, new_individuals: List[Individual]):
        """Set new generation of individuals."""
        self.individuals = new_individuals
        self.generation += 1
        for ind in self.individuals:
            ind.generation = self.generation
    
    def to_dict_list(self) -> List[dict]:
        """Convert all individuals to dictionaries."""
        return [ind.to_dict(self.gene_names) for ind in self.individuals]


class ElitePool:
    """
    Maintains a pool of elite individuals across generations.
    
    Keeps track of best solutions found throughout evolution.
    """
    
    def __init__(self, max_size: int = 10):
        self.max_size = max_size
        self.elites: List[Individual] = []
    
    def update(self, population: Population):
        """Update elite pool with best from population."""
        best = population.get_best()
        if best.fitness is not None:
            self.elites.append(best.copy())
            # Keep only top individuals
            self.elites = sorted(
                self.elites,
                key=lambda x: x.fitness,
                reverse=True
            )[:self.max_size]
    
    def get_best(self) -> Optional[Individual]:
        """Get best individual from elite pool."""
        return self.elites[0] if self.elites else None
    
    def get_all(self) -> List[Individual]:
        """Get all elite individuals."""
        return self.elites.copy()
