"""
Genetic Algorithm for Loss Coefficient Optimization

Main GA implementation as described in Algorithm 1 of DCEvo paper.

Optimizes 7 coefficients [α1, α2, α3, α4, β1, β2, β3] for the loss:
L_total = α1*L_SSIM + α2*L_deco + α3*L_grad + α4*L_int + β1*L_cls + β2*L_box + β3*L_dfl

Uses:
- Population-based search
- Roulette wheel selection
- Single-point crossover
- Gaussian mutation with Pm = 0.1
- Fitness = -loss (lower loss = higher fitness)
"""

import numpy as np
from typing import Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import logging

from .population import Population, Individual, ElitePool
from .selection import RouletteWheelSelection, ElitistSelection
from .crossover import SinglePointCrossover, BlendCrossover
from .mutation import GaussianMutation, AdaptiveMutation


@dataclass
class GAConfig:
    """Configuration for Genetic Algorithm."""
    population_size: int = 5
    num_generations: int = 5
    mutation_probability: float = 0.1
    mutation_sigma: float = 0.1
    crossover_probability: float = 0.8
    coefficient_bounds: Tuple[float, float] = (0.0, 1.0)
    num_elite: int = 1
    seed: Optional[int] = None
    
    # Coefficient names
    gene_names: List[str] = field(default_factory=lambda: [
        'alpha_ssim', 'alpha_deco', 'alpha_grad', 'alpha_int',
        'beta_cls', 'beta_box', 'beta_dfl'
    ])


class LossCoeffGA:
    """
    Genetic Algorithm for optimizing loss function coefficients.
    
    Implements Algorithm 1 from the DCEvo paper:
    1. Initialize random population
    2. Evaluate fitness (based on loss values)
    3. Selection (roulette wheel)
    4. Crossover
    5. Mutation
    6. Repeat until max generations
    
    Args:
        config: GA configuration
        evaluate_fn: Function that takes coefficients and returns loss value
    """
    
    def __init__(
        self,
        config: GAConfig = None,
        evaluate_fn: Callable[[np.ndarray], float] = None
    ):
        if config is None:
            config = GAConfig()
        
        self.config = config
        self.evaluate_fn = evaluate_fn
        
        # Initialize population
        self.population = Population(
            size=config.population_size,
            gene_length=len(config.gene_names),
            bounds=config.coefficient_bounds,
            gene_names=config.gene_names
        )
        
        # Initialize operators
        self.selection = ElitistSelection(
            n_elite=config.num_elite,
            base_selection=RouletteWheelSelection()
        )
        self.crossover = SinglePointCrossover(probability=config.crossover_probability)
        self.mutation = GaussianMutation(
            probability=config.mutation_probability,
            sigma=config.mutation_sigma
        )
        
        # Elite pool for best solutions
        self.elite_pool = ElitePool(max_size=5)
        
        # History tracking
        self.history: List[Dict] = []
        
        self.logger = logging.getLogger(__name__)
    
    def initialize(
        self,
        prior_coefficients: Dict[str, float] = None,
        seed: int = None
    ):
        """
        Initialize population.
        
        Args:
            prior_coefficients: Optional initial coefficient values to center around
            seed: Random seed for reproducibility
        """
        if seed is not None or self.config.seed is not None:
            np.random.seed(seed or self.config.seed)
        
        if prior_coefficients is not None:
            # Initialize around prior values
            prior_array = np.array([
                prior_coefficients.get(name, 0.5)
                for name in self.config.gene_names
            ], dtype=np.float32)
            self.population.initialize_with_prior(prior_array, prior_std=0.2)
        else:
            self.population.initialize_random()
        
        self.logger.info(f"Initialized population with {self.config.population_size} individuals")
    
    def evaluate_population(self):
        """Evaluate fitness for all individuals in population."""
        if self.evaluate_fn is None:
            raise ValueError("evaluate_fn must be set before evaluation")
        
        for ind in self.population.individuals:
            if ind.fitness is None:
                coeff_dict = ind.to_dict(self.config.gene_names)
                loss = self.evaluate_fn(coeff_dict)
                ind.fitness = -loss  # Negative because we want to maximize fitness
                
                self.logger.debug(f"Evaluated individual: loss={loss:.6f}, fitness={ind.fitness:.6f}")
    
    def evolve_one_generation(self) -> Dict:
        """
        Perform one generation of evolution.
        
        Returns:
            Statistics for this generation
        """
        # Select parents
        parents = self.selection.select(
            self.population.individuals,
            self.config.population_size
        )
        
        # Create offspring through crossover
        offspring = []
        for i in range(0, len(parents) - 1, 2):
            child1, child2 = self.crossover.crossover(parents[i], parents[i + 1])
            offspring.extend([child1, child2])
        
        # Handle odd population size
        if len(offspring) < self.config.population_size:
            offspring.append(parents[-1].copy())
        
        # Apply mutation
        mutated_offspring = []
        for ind in offspring[:self.config.population_size]:
            mutated = self.mutation.mutate(ind, self.config.coefficient_bounds)
            mutated_offspring.append(mutated)
        
        # Update population
        self.population.next_generation(mutated_offspring)
        
        # Evaluate new generation
        self.evaluate_population()
        
        # Update elite pool
        self.elite_pool.update(self.population)
        
        # Get statistics
        stats = self.population.get_statistics()
        stats['best_coefficients'] = self.get_best_coefficients()
        
        self.history.append(stats)
        
        return stats
    
    def run(
        self,
        num_generations: int = None,
        callback: Callable[[int, Dict], None] = None
    ) -> Tuple[Dict[str, float], List[Dict]]:
        """
        Run the full genetic algorithm.
        
        Args:
            num_generations: Override number of generations
            callback: Optional callback(generation, stats) called each generation
            
        Returns:
            Tuple of (best_coefficients, history)
        """
        if num_generations is None:
            num_generations = self.config.num_generations
        
        # Initialize if not already done
        if not self.population.individuals:
            self.initialize()
        
        # Initial evaluation
        self.evaluate_population()
        self.elite_pool.update(self.population)
        
        initial_stats = self.population.get_statistics()
        initial_stats['best_coefficients'] = self.get_best_coefficients()
        self.history = [initial_stats]
        
        self.logger.info(f"Starting GA with {num_generations} generations")
        self.logger.info(f"Initial best fitness: {initial_stats['best']:.6f}")
        
        # Evolution loop
        for gen in range(num_generations):
            stats = self.evolve_one_generation()
            
            self.logger.info(
                f"Generation {gen + 1}/{num_generations}: "
                f"best={stats['best']:.6f}, mean={stats['mean']:.6f}"
            )
            
            if callback is not None:
                callback(gen + 1, stats)
        
        best_coeffs = self.get_best_coefficients()
        self.logger.info(f"GA complete. Best coefficients: {best_coeffs}")
        
        return best_coeffs, self.history
    
    def get_best_coefficients(self) -> Dict[str, float]:
        """Get best coefficient values found."""
        best = self.elite_pool.get_best()
        if best is None:
            best = self.population.get_best()
        
        if best is None:
            return {name: 0.5 for name in self.config.gene_names}
        
        return best.to_dict(self.config.gene_names)
    
    def get_history(self) -> List[Dict]:
        """Get evolution history."""
        return self.history


class GeneticAlgorithm:
    """
    General-purpose Genetic Algorithm class.
    
    More flexible than LossCoeffGA, can be used for various optimization problems.
    """
    
    def __init__(
        self,
        gene_length: int,
        bounds: Tuple[float, float] = (0.0, 1.0),
        population_size: int = 20,
        selection_method: str = 'tournament',
        crossover_method: str = 'blend',
        mutation_method: str = 'gaussian',
        elite_fraction: float = 0.1
    ):
        self.gene_length = gene_length
        self.bounds = bounds
        self.population_size = population_size
        self.elite_fraction = elite_fraction
        
        self.population = Population(
            size=population_size,
            gene_length=gene_length,
            bounds=bounds
        )
        
        # Set up operators
        from .selection import TournamentSelection
        
        if selection_method == 'tournament':
            self.selection = TournamentSelection(tournament_size=3)
        else:
            self.selection = RouletteWheelSelection()
        
        if crossover_method == 'blend':
            self.crossover = BlendCrossover(probability=0.9, alpha=0.5)
        else:
            self.crossover = SinglePointCrossover(probability=0.8)
        
        if mutation_method == 'adaptive':
            self.mutation = AdaptiveMutation(
                initial_sigma=0.2, final_sigma=0.01, probability=0.2
            )
        else:
            self.mutation = GaussianMutation(probability=0.1, sigma=0.1)
        
        self.history = []
    
    def optimize(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        max_generations: int = 100,
        target_fitness: float = None,
        verbose: bool = True
    ) -> Tuple[np.ndarray, float]:
        """
        Run optimization.
        
        Args:
            fitness_fn: Function to maximize
            max_generations: Maximum generations
            target_fitness: Stop if reached
            verbose: Print progress
            
        Returns:
            Tuple of (best_genes, best_fitness)
        """
        self.population.initialize_random()
        
        # Set max generations for adaptive mutation
        if hasattr(self.mutation, 'set_generation'):
            self.mutation.set_generation(0, max_generations)
        
        # Evaluate initial population
        self.population.evaluate(fitness_fn)
        
        for gen in range(max_generations):
            if hasattr(self.mutation, 'set_generation'):
                self.mutation.set_generation(gen, max_generations)
            
            # Keep elites
            n_elite = max(1, int(self.population_size * self.elite_fraction))
            elites = self.population.get_sorted()[:n_elite]
            
            # Selection
            parents = self.selection.select(
                self.population.individuals,
                self.population_size - n_elite
            )
            
            # Crossover and mutation
            offspring = []
            for i in range(0, len(parents) - 1, 2):
                c1, c2 = self.crossover.crossover(parents[i], parents[i + 1])
                c1 = self.mutation.mutate(c1, self.bounds)
                c2 = self.mutation.mutate(c2, self.bounds)
                offspring.extend([c1, c2])
            
            # Combine elites and offspring
            new_pop = [e.copy() for e in elites] + offspring[:self.population_size - n_elite]
            self.population.individuals = new_pop
            self.population.generation = gen + 1
            
            # Evaluate
            self.population.evaluate(fitness_fn)
            
            stats = self.population.get_statistics()
            self.history.append(stats)
            
            if verbose and (gen + 1) % 10 == 0:
                print(f"Gen {gen + 1}: best={stats['best']:.6f}, mean={stats['mean']:.6f}")
            
            if target_fitness is not None and stats['best'] >= target_fitness:
                if verbose:
                    print(f"Target fitness reached at generation {gen + 1}")
                break
        
        best = self.population.get_best()
        return best.genes, best.fitness


# Convenience function for quick optimization
def optimize_loss_coefficients(
    evaluate_fn: Callable[[Dict[str, float]], float],
    population_size: int = 5,
    num_generations: int = 5,
    initial_coefficients: Dict[str, float] = None,
    seed: int = None
) -> Tuple[Dict[str, float], List[Dict]]:
    """
    Convenience function to optimize loss coefficients.
    
    Args:
        evaluate_fn: Function that takes coefficient dict and returns loss
        population_size: Population size
        num_generations: Number of generations
        initial_coefficients: Optional initial values
        seed: Random seed
        
    Returns:
        Tuple of (best_coefficients, evolution_history)
        
    Example:
        def evaluate(coeffs):
            # Run training/validation and return loss
            loss = train_one_epoch(model, coeffs)
            return loss
        
        best_coeffs, history = optimize_loss_coefficients(
            evaluate, population_size=5, num_generations=5
        )
    """
    config = GAConfig(
        population_size=population_size,
        num_generations=num_generations,
        seed=seed
    )
    
    # Wrapper to convert dict-based evaluate_fn to array-based
    def array_evaluate(genes: np.ndarray) -> float:
        coeff_dict = dict(zip(config.gene_names, genes))
        return evaluate_fn(coeff_dict)
    
    ga = LossCoeffGA(config=config, evaluate_fn=evaluate_fn)
    ga.initialize(prior_coefficients=initial_coefficients, seed=seed)
    
    return ga.run()
