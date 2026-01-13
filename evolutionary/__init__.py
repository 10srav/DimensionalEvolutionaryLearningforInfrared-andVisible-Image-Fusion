# DCEvo Evolutionary Learning Package
"""
Evolutionary Algorithm for optimizing loss coefficients.

Components:
- Genetic Algorithm framework
- Population management
- Selection strategies (roulette wheel)
- Crossover and mutation operators
"""

from .genetic_algorithm import LossCoeffGA, GeneticAlgorithm, GAConfig
from .population import Population, Individual
from .selection import RouletteWheelSelection, TournamentSelection
from .crossover import SinglePointCrossover, UniformCrossover
from .mutation import GaussianMutation, UniformMutation

__all__ = [
    'LossCoeffGA',
    'GeneticAlgorithm',
    'Population',
    'Individual',
    'RouletteWheelSelection',
    'TournamentSelection',
    'SinglePointCrossover',
    'UniformCrossover',
    'GaussianMutation',
    'UniformMutation',
]
