"""
Selection Strategies for Genetic Algorithm

Implements roulette wheel and tournament selection.
"""

import numpy as np
from typing import List
from .population import Individual


class RouletteWheelSelection:
    """
    Roulette Wheel Selection (Fitness Proportionate Selection).
    
    Probability of selection is proportional to fitness.
    Higher fitness individuals have higher probability of being selected.
    
    As described in Algorithm 1 of the DCEvo paper.
    """
    
    def __init__(self, with_replacement: bool = True):
        self.with_replacement = with_replacement
    
    def select(
        self,
        individuals: List[Individual],
        n_select: int
    ) -> List[Individual]:
        """
        Select individuals using roulette wheel.
        
        Args:
            individuals: List of individuals to select from
            n_select: Number of individuals to select
            
        Returns:
            List of selected individuals
        """
        # Get fitness values (ensure positive for roulette wheel)
        fitnesses = np.array([
            ind.fitness if ind.fitness is not None else 0.0
            for ind in individuals
        ])
        
        # Shift to positive if necessary
        min_fit = fitnesses.min()
        if min_fit < 0:
            fitnesses = fitnesses - min_fit + 1e-6
        else:
            fitnesses = fitnesses + 1e-6  # Avoid zero probabilities
        
        # Compute selection probabilities
        total_fitness = fitnesses.sum()
        probabilities = fitnesses / total_fitness
        
        # Select individuals
        selected = []
        indices = np.arange(len(individuals))
        
        for _ in range(n_select):
            # Spin the roulette wheel
            r = np.random.random()
            cumsum = 0.0
            selected_idx = 0
            
            for idx, prob in enumerate(probabilities):
                cumsum += prob
                if r <= cumsum:
                    selected_idx = idx
                    break
            
            selected.append(individuals[selected_idx].copy())
            
            if not self.with_replacement:
                # Remove selected individual
                mask = indices != selected_idx
                indices = indices[mask]
                probabilities = probabilities[mask]
                if probabilities.sum() > 0:
                    probabilities = probabilities / probabilities.sum()
        
        return selected


class TournamentSelection:
    """
    Tournament Selection.
    
    Randomly selects k individuals and returns the fittest.
    Simple and effective selection method.
    
    Args:
        tournament_size (int): Number of individuals in each tournament
    """
    
    def __init__(self, tournament_size: int = 3):
        self.tournament_size = tournament_size
    
    def select(
        self,
        individuals: List[Individual],
        n_select: int
    ) -> List[Individual]:
        """
        Select individuals using tournament selection.
        
        Args:
            individuals: List of individuals to select from
            n_select: Number of individuals to select
            
        Returns:
            List of selected individuals
        """
        selected = []
        
        for _ in range(n_select):
            # Randomly sample tournament participants
            tournament_indices = np.random.choice(
                len(individuals),
                size=min(self.tournament_size, len(individuals)),
                replace=False
            )
            
            # Find winner (highest fitness)
            tournament = [individuals[i] for i in tournament_indices]
            winner = max(
                tournament,
                key=lambda x: x.fitness if x.fitness is not None else float('-inf')
            )
            
            selected.append(winner.copy())
        
        return selected


class RankSelection:
    """
    Rank-based Selection.
    
    Selection probability based on rank rather than raw fitness.
    More robust to fitness scaling issues.
    """
    
    def __init__(self, selection_pressure: float = 2.0):
        """
        Args:
            selection_pressure: Higher values favor top individuals more
        """
        self.selection_pressure = selection_pressure
    
    def select(
        self,
        individuals: List[Individual],
        n_select: int
    ) -> List[Individual]:
        """Select based on rank."""
        n = len(individuals)
        
        # Sort by fitness (descending)
        sorted_inds = sorted(
            individuals,
            key=lambda x: x.fitness if x.fitness is not None else float('-inf'),
            reverse=True
        )
        
        # Compute rank-based probabilities
        # Linear ranking: p(i) = (2 - s)/n + 2*i*(s-1)/(n*(n-1))
        s = self.selection_pressure
        ranks = np.arange(n) + 1  # 1 to n, where 1 is best
        
        probabilities = (2 - s) / n + 2 * (n - ranks) * (s - 1) / (n * (n - 1))
        probabilities = probabilities / probabilities.sum()
        
        # Select
        selected_indices = np.random.choice(
            n, size=n_select, p=probabilities, replace=True
        )
        
        return [sorted_inds[i].copy() for i in selected_indices]


class ElitistSelection:
    """
    Elitist Selection.
    
    Always keeps the top k individuals in the next generation.
    Combined with another selection method for remaining slots.
    """
    
    def __init__(self, n_elite: int = 1, base_selection=None):
        """
        Args:
            n_elite: Number of elite individuals to preserve
            base_selection: Selection method for non-elite slots
        """
        self.n_elite = n_elite
        self.base_selection = base_selection or RouletteWheelSelection()
    
    def select(
        self,
        individuals: List[Individual],
        n_select: int
    ) -> List[Individual]:
        """Select with elitism."""
        # Get elite individuals
        sorted_inds = sorted(
            individuals,
            key=lambda x: x.fitness if x.fitness is not None else float('-inf'),
            reverse=True
        )
        
        n_elite = min(self.n_elite, n_select, len(individuals))
        elites = [ind.copy() for ind in sorted_inds[:n_elite]]
        
        # Select remaining with base method
        n_remaining = n_select - n_elite
        if n_remaining > 0:
            remaining = self.base_selection.select(individuals, n_remaining)
            return elites + remaining
        
        return elites
