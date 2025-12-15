from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import List, Dict, Tuple

SUITS = ["h", "d", "c", "s"]  # Hearts, Diamonds, Clubs, Spades
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]

DECK: List[str] = [r + s for r in RANKS for s in SUITS]
RANK_MAP: Dict[str, int] = {rank: i for i, rank in enumerate(RANKS)}


@dataclass(frozen=True)
class Card:
    """
    Represents a single playing card with rank and suit.

    Attributes:
        rank (str): The rank of the card ('2' through 'A')
        suit (str): The suit of the card ('h', 'd', 'c', 's')
    """

    rank: str
    suit: str

    def __post_init__(self) -> None:
        if self.rank not in RANKS:
            raise ValueError(f"Invalid rank: {self.rank}. Must be one of {RANKS}")
        if self.suit not in SUITS:
            raise ValueError(f"Invalid suit: {self.suit}. Must be one of {SUITS}")

    def __str__(self) -> str:
        return f"{self.rank}{self.suit}"


def create_deck() -> List[Card]:
    """Creates a standard 52-card deck."""
    return [Card(rank, suit) for rank in RANKS for suit in SUITS]


def get_hand_bucket(hand: List[Card]) -> str:
    """
    Determines the preflop bucket for a given two-card hand.

    Args:
        hand: A list containing exactly two Card objects.

    Returns:
        The name of the preflop bucket (e.g., 'AA', 'AKs', 'KQo').
    """
    if len(hand) != 2:
        raise ValueError("Hand must consist of exactly two cards.")

    # Sort cards by rank (higher rank first)
    sorted_hand = sorted(hand, key=lambda card: RANKS.index(card.rank), reverse=True)
    card1, card2 = sorted_hand

    if card1.rank == card2.rank:
        return f"{card1.rank}{card2.rank}"  # Pocket pair
    elif card1.suit == card2.suit:
        return f"{card1.rank}{card2.rank}s"  # Suited
    else:
        return f"{card1.rank}{card2.rank}o"  # Offsuit


def generate_preflop_buckets() -> Dict[str, List[Tuple[Card, Card]]]:
    """
    Generate all 169 standard preflop buckets and map them to 2‑card combinations.
    This is essentially the logic from your preflop bucketing demo.
    """
    deck = create_deck()
    all_possible_hands = list(itertools.combinations(deck, 2))

    preflop_buckets: Dict[str, List[Tuple[Card, Card]]] = {}
    for hand in all_possible_hands:
        bucket_name = get_hand_bucket(list(hand))
        preflop_buckets.setdefault(bucket_name, []).append(hand)

    return preflop_buckets


if __name__ == "__main__":
    # Simple sanity check mirroring the notebook demo
    buckets = generate_preflop_buckets()
    assert len(buckets) == 169, f"Expected 169 buckets, got {len(buckets)}"
    print("Successfully generated all 169 preflop buckets.")


