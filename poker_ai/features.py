import random
from typing import Dict, List, Tuple

import numpy as np
from phevaluator import evaluate_cards

from .cards import SUITS, RANKS, DECK, RANK_MAP


class PotentialAwareCalculator:
    """
    Fixed version of your sophisticated calculator.

    This corresponds to the finalized version in your notebook that:
    - Uses an equity Monte‑Carlo simulation
    - Computes flush/straight potential
    - Adds made‑hand, backdoor, board texture, and nut strength features
    """

    def __init__(self) -> None:
        self.cache: Dict[Tuple[str, ...], List[float]] = {}
        print("PotentialAwareCalculator initialized.")

    def _calculate_current_equity(
        self, hand: List[str], board: List[str], remaining_deck: List[str], num_sims: int = 200
    ) -> float:
        """Reduced sims for performance but still meaningful."""
        wins = 0.0
        cards_to_draw = 2 + (5 - len(board))

        if len(remaining_deck) < cards_to_draw:
            return 0.0

        for _ in range(num_sims):
            try:
                samples = random.sample(remaining_deck, cards_to_draw)
                opp_hand, board_runout = samples[:2], samples[2:]
                final_board = board + board_runout

                player_rank = evaluate_cards(*hand, *final_board)
                opp_rank = evaluate_cards(*opp_hand, *final_board)

                if player_rank < opp_rank:
                    wins += 1.0
                elif player_rank == opp_rank:
                    wins += 0.5
            except (ValueError, IndexError):
                continue
        return wins / num_sims if num_sims > 0 else 0.0

    def _has_straight_in_ranks(self, rank_set: set) -> bool:
        """Your original straight detection."""
        if len(rank_set) < 5:
            return False

        # Ace‑low straight A‑2‑3‑4‑5
        if all(x in rank_set for x in [12, 0, 1, 2, 3]):
            return True

        sorted_ranks = sorted(list(rank_set), reverse=True)
        for i in range(len(sorted_ranks) - 4):
            if sorted_ranks[i] - sorted_ranks[i + 4] == 4:
                return True
        return False

    def _calculate_straight_outs(self, hand_and_board: List[str]) -> int:
        """Your enhanced straight outs calculation."""
        if len(hand_and_board) < 3:
            return 0

        ranks_idx = [RANK_MAP[c[0]] for c in hand_and_board]
        rank_set = set(ranks_idx)
        straight_out_cards = set()

        for missing_rank_idx in range(13):
            if missing_rank_idx not in rank_set:
                test_ranks = rank_set | {missing_rank_idx}
                if self._has_straight_in_ranks(test_ranks):
                    completing_rank_str = RANKS[missing_rank_idx]
                    for suit in SUITS:
                        card = completing_rank_str + suit
                        if card not in hand_and_board:
                            straight_out_cards.add(card)
        return len(straight_out_cards)

    def _calculate_potential(
        self, hand: List[str], board: List[str], remaining_deck: List[str]
    ) -> Tuple[float, float]:
        """Your potential calculation with the enhanced straight logic."""
        if len(board) == 5:
            return 0.0, 0.0

        hand_and_board = hand + board

        # Flush potential
        suit_counts = {s: sum(1 for c in hand_and_board if c[1] == s) for s in SUITS}
        flush_potential = 0.0
        flush_draw_suit = next((s for s, count in suit_counts.items() if count == 4), None)

        if flush_draw_suit:
            flush_outs = 13 - suit_counts[flush_draw_suit]
            if len(board) == 3:
                p_miss_turn = (len(remaining_deck) - flush_outs) / len(remaining_deck)
                p_miss_river = (len(remaining_deck) - 1 - flush_outs) / (len(remaining_deck) - 1)
                flush_potential = 1 - (p_miss_turn * p_miss_river)
            elif len(board) == 4:
                flush_potential = flush_outs / len(remaining_deck)

        # Straight potential using your enhanced method
        straight_potential = 0.0
        hand_and_board_eval = hand_and_board.copy()
        current_rank = evaluate_cards(*hand_and_board_eval)
        if current_rank > 1609:
            num_straight_outs = self._calculate_straight_outs(hand_and_board)
            if num_straight_outs > 0:
                if len(board) == 3:
                    p_miss_turn = (len(remaining_deck) - num_straight_outs) / len(remaining_deck)
                    p_miss_river = (len(remaining_deck) - 1 - num_straight_outs) / (
                        len(remaining_deck) - 1
                    )
                    straight_potential = 1 - (p_miss_turn * p_miss_river)
                elif len(board) == 4:
                    straight_potential = num_straight_outs / len(remaining_deck)

        return flush_potential, straight_potential

    def _calculate_made_hand_potential(
        self, hand: List[str], board: List[str], remaining_deck: List[str]
    ) -> float:
        """Your made hand potential - properly implemented."""
        hand_and_board = hand + board
        player_rank = evaluate_cards(*hand_and_board)

        is_one_pair = 3003 <= player_rank <= 6185
        is_two_pair = 1610 <= player_rank <= 3002

        outs = 0

        if is_one_pair:
            if hand[0][0] == hand[1][0]:  # Pocket pair
                board_ranks = [c[0] for c in board]
                if hand[0][0] not in board_ranks:
                    outs = 2  # Set outs
                else:
                    remaining_ranks = set(board_ranks) - {hand[0][0]}
                    outs = len(remaining_ranks) * 3
            else:
                outs = 5  # Standard improvement outs
        elif is_two_pair:
            outs = 4  # Full house outs
        elif 1610 > player_rank >= 167:  # Trips or better
            outs = 7  # Boat/quads outs

        # Convert to probability
        if outs > 0 and len(remaining_deck) > 0:
            if len(board) == 3:  # Flop
                prob = 1 - ((len(remaining_deck) - outs) / len(remaining_deck)) * (
                    (len(remaining_deck) - 1 - outs) / (len(remaining_deck) - 1)
                )
            else:  # Turn
                prob = outs / len(remaining_deck)
            return min(1.0, prob)

        return 0.0

    def _calculate_backdoor_potential(self, hand: List[str], board: List[str]) -> float:
        """Your backdoor potential calculation."""
        if len(board) != 3:
            return 0.0

        hand_and_board = hand + board

        # Backdoor flush
        suit_counts = {s: sum(1 for c in hand_and_board if c[1] == s) for s in SUITS}
        backdoor_flush = 0.0
        for suit, count in suit_counts.items():
            if count == 3:  # Need runner-runner
                backdoor_flush = 0.04  # Approximate probability
                break

        # Backdoor straight
        ranks = set(RANK_MAP[c[0]] for c in hand_and_board)
        backdoor_straight = 0.0
        if len(ranks) >= 3:
            backdoor_straight = 0.02

        return max(backdoor_flush, backdoor_straight)

    def _calculate_board_texture(self, board: List[str]) -> Tuple[float, float]:
        """Your board texture calculation."""
        if len(board) < 3:
            return 0.0, 0.0

        # Board suitedness
        board_suits = {card[1] for card in board}
        if len(board_suits) == 1:
            board_suitedness = 1.0  # Monotone
        elif len(board_suits) == 2:
            board_suitedness = 0.5  # Two-tone
        else:
            board_suitedness = 0.0  # Rainbow

        # Board connectivity
        board_ranks_idx = sorted([RANK_MAP[c[0]] for c in board])
        max_span = board_ranks_idx[-1] - board_ranks_idx[0]
        normalized_span = max_span / 12.0
        board_connectivity = 1.0 - normalized_span

        return board_suitedness, board_connectivity

    def _is_nut_hand(self, hand: List[str], board: List[str]) -> float:
        """Your nut hand detection - optimized."""
        hand_and_board = hand + board
        player_rank = evaluate_cards(*hand_and_board)

        # Quick checks for obvious nuts
        if player_rank <= 10:  # Straight flush
            return 1.0
        if player_rank <= 166:  # Four of a kind
            return 0.9
        if player_rank <= 322:  # Full house
            return 0.8
        if player_rank <= 1609:  # Flush or straight
            return 0.7

        # For other hands, use rank-based approximation
        return min(1.0, (7463 - player_rank) / 7463)

    def calculate_feature_vector(self, hand: List[str], board: List[str]) -> List[float]:
        """
        Main feature vector calculation method.

        Returns a vector of 8 features:
        [equity, flush_potential, straight_potential, made_hand_potential,
         board_suitedness, board_connectivity, backdoor_potential, nut_strength]
        """
        cache_key = tuple(sorted(hand + board))
        if cache_key in self.cache:
            return self.cache[cache_key]

        known_cards = hand + board
        remaining_deck = [card for card in DECK if card not in known_cards]

        if len(remaining_deck) < 2:
            return [0.5] * 8

        try:
            equity = self._calculate_current_equity(hand, board, remaining_deck)
            flush_pot, straight_pot = self._calculate_potential(hand, board, remaining_deck)
            made_hand_pot = self._calculate_made_hand_potential(hand, board, remaining_deck)
            board_suit, board_conn = self._calculate_board_texture(board)
            backdoor_pot = self._calculate_backdoor_potential(hand, board)
            nut_strength = self._is_nut_hand(hand, board)

            feature_vector = [
                equity,  # Current winning probability
                flush_pot,  # Flush potential
                straight_pot,  # Straight potential
                made_hand_pot,  # Made hand improvement potential
                board_suit,  # Board suitedness
                board_conn,  # Board connectivity
                backdoor_pot,  # Backdoor potential
                nut_strength,  # Relative hand strength
            ]

            # Validate and clamp values
            feature_vector = [max(0.0, min(1.0, float(x))) for x in feature_vector]

            self.cache[cache_key] = feature_vector
            return feature_vector

        except Exception as e:  # pragma: no cover - safety fallback
            print(f"Error in feature calculation: {e}")
            return [0.5] * 8


