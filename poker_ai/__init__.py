"""
Top-level package for the poker AI project.

This package exposes the main building blocks:

- Card and deck utilities
- Feature calculator for postflop situations
- Abstraction manager for clustering states into buckets
- Optimized MCCFR trainer for strategy learning
"""

from .cards import Card, create_deck, SUITS, RANKS, DECK, RANK_MAP
from .features import PotentialAwareCalculator
from .abstraction import FixedAbstractionManager
from .mccfr import Action, GameState, OptimizedMCCFRTrainer

__all__ = [
    "Card",
    "create_deck",
    "SUITS",
    "RANKS",
    "DECK",
    "RANK_MAP",
    "PotentialAwareCalculator",
    "FixedAbstractionManager",
    "Action",
    "GameState",
    "OptimizedMCCFRTrainer",
]


