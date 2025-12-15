import pickle
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import DefaultDict, Dict, List, Tuple
from collections import defaultdict

from phevaluator import evaluate_cards

from .cards import DECK, RANKS
from .abstraction import FixedAbstractionManager


class Action(Enum):
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"


@dataclass
class GameState:
    """
    Represents the complete state of a poker game.
    Mirrors the final version in your notebook.
    """

    players: List[int]
    current_player: int
    pot_size: float
    street: str  # 'preflop', 'flop', 'turn', 'river'
    board: List[str]  # Community cards
    hands: Dict[int, List[str]]  # Player hole cards
    bets: Dict[int, float]  # Current round bets
    total_bets: Dict[int, float]  # Total bets across all rounds
    action_history: List[Tuple[int, Action, float]] = field(default_factory=list)
    is_terminal: bool = False

    def copy(self) -> "GameState":
        """Create a deep copy of the game state."""
        return GameState(
            players=self.players.copy(),
            current_player=self.current_player,
            pot_size=self.pot_size,
            street=self.street,
            board=self.board.copy(),
            hands={k: v.copy() for k, v in self.hands.items()},
            bets=self.bets.copy(),
            total_bets=self.total_bets.copy(),
            action_history=self.action_history.copy(),
            is_terminal=self.is_terminal,
        )


class OptimizedMCCFRTrainer:
    """
    Fixed version of your MCCFR trainer with performance optimizations.

    This is based on the "OptimizedMCCFRTrainer" towards the end of your notebook,
    including recursion depth limits, simplified action space, and compact info states.
    """

    def __init__(self, abstraction_manager: FixedAbstractionManager | None = None, initial_stack: float = 1000.0):
        print("Initializing Optimized MCCFR Trainer...")

        if abstraction_manager is None:
            self.abstraction_manager = FixedAbstractionManager(n_clusters_per_round=20)
            print("Training abstraction models...")
            # Use a moderate number of samples by default
            self.abstraction_manager.train_all_postflop_models(n_samples_per_round=5000)
        else:
            self.abstraction_manager = abstraction_manager

        self.initial_stack = initial_stack

        # CFR data structures
        self.regret_sum: DefaultDict[str, DefaultDict[Tuple[Action, float], float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self.strategy_sum: DefaultDict[str, DefaultDict[Tuple[Action, float], float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self.policy: DefaultDict[str, DefaultDict[Tuple[Action, float], float]] = defaultdict(
            lambda: defaultdict(float)
        )

        self.iteration_count = 0
        self.strategy_updates = 0

        # Recursion depth tracking
        self.max_recursion_depth = 15
        self.current_depth = 0

        # Initialize preflop buckets
        self._initialize_preflop_buckets()

        print("Optimized MCCFR Trainer initialized successfully.")

    # ---------------------------
    # Preflop abstraction
    # ---------------------------

    def _initialize_preflop_buckets(self) -> None:
        """Simplified preflop bucketing for testing."""
        self.preflop_buckets: Dict[str, int] = {}

        # Simplified bucketing - just a few categories
        premium_hands = ["AA", "KK", "QQ", "AK"]
        strong_hands = ["JJ", "TT", "AQ", "AJ"]

        bucket_id = 60
        for hand in premium_hands:
            self.preflop_buckets[hand] = bucket_id
        bucket_id += 1

        for hand in strong_hands:
            self.preflop_buckets[hand] = bucket_id

    def get_preflop_bucket(self, hand: List[str]) -> int:
        """Simplified preflop bucketing."""
        ranks = sorted([card[0] for card in hand], key=lambda x: RANKS.index(x), reverse=True)
        suits = [card[1] for card in hand]

        if ranks[0] == ranks[1]:
            hand_str = ranks[0] + ranks[0]
        else:
            suited = "s" if suits[0] == suits[1] else "o"
            hand_str = "".join(ranks) + suited

        return self.preflop_buckets.get(hand_str, 79)

    # ---------------------------
    # Information state & actions
    # ---------------------------

    def get_info_state(self, state: GameState, player_id: int) -> str:
        """Simplified information state to prevent explosion."""
        hand = state.hands[player_id]
        board = state.board

        # Get bucket ID
        if state.street == "preflop":
            bucket_id = self.get_preflop_bucket(hand)
        else:
            bucket_id = self.abstraction_manager.get_postflop_bucket(hand, board)

        # Include only essential info
        recent_actions = state.action_history[-3:] if len(state.action_history) > 3 else state.action_history
        action_str = "".join([f"{a.value[0]}" for _, a, _ in recent_actions])

        pot_ratio = min(9, int(state.pot_size / 10))  # Discretize pot size

        info_state = f"B{bucket_id}S{state.street[0]}A{action_str}P{pot_ratio}"
        return info_state

    def get_legal_actions(self, state: GameState, player_id: int) -> List[Tuple[Action, float]]:
        """Simplified action space to prevent explosion."""
        actions: List[Tuple[Action, float]] = []
        to_call = max(state.bets.values()) - state.bets.get(player_id, 0.0)
        stack_size = self.initial_stack - state.total_bets.get(player_id, 0.0)

        # Always allow fold if facing a bet
        if to_call > 0:
            actions.append((Action.FOLD, 0.0))

        # Check/Call
        if to_call == 0:
            actions.append((Action.CHECK, 0.0))
        else:
            if to_call <= stack_size:
                actions.append((Action.CALL, float(to_call)))

        # Only 2 bet sizes instead of 5
        pot_bet = state.pot_size
        min_bet = max(to_call * 2, pot_bet * 0.5) if to_call > 0 else pot_bet * 0.5

        if pot_bet <= stack_size and pot_bet >= min_bet:
            if to_call == 0:
                actions.append((Action.BET, float(pot_bet)))
            else:
                actions.append((Action.RAISE, float(pot_bet)))

        # All‑in as second option
        if stack_size > pot_bet and stack_size >= min_bet:
            if to_call == 0:
                actions.append((Action.BET, float(stack_size)))
            else:
                actions.append((Action.RAISE, float(stack_size)))

        return actions if actions else [(Action.FOLD, 0.0)]

    def get_strategy(
        self, info_state: str, legal_actions: List[Tuple[Action, float]]
    ) -> Dict[Tuple[Action, float], float]:
        """Regret‑matching strategy."""
        strategy: Dict[Tuple[Action, float], float] = {}

        # Calculate regret sum for normalization
        regret_sum_val = 0.0
        for action_tuple in legal_actions:
            regret_value = self.regret_sum[info_state].get(action_tuple, 0.0)
            regret_sum_val += max(0.0, regret_value)

        # Generate strategy based on regret matching
        if regret_sum_val > 0:
            for action_tuple in legal_actions:
                regret_value = self.regret_sum[info_state].get(action_tuple, 0.0)
                strategy[action_tuple] = max(0.0, regret_value) / regret_sum_val
        else:
            # Uniform strategy if no positive regrets
            uniform_prob = 1.0 / len(legal_actions)
            for action_tuple in legal_actions:
                strategy[action_tuple] = uniform_prob

        return strategy

    # ---------------------------
    # Training loop
    # ---------------------------

    def train(self, num_iterations: int = 1000) -> None:
        """Training loop with timeout protection."""
        print(f"\n=== Starting Optimized MCCFR Training for {num_iterations} iterations ===")
        start_time = time.time()

        for i in range(num_iterations):
            self.iteration_count += 1

            # Progress reporting
            if (i + 1) % 100 == 0:
                elapsed = time.time() - start_time
                print(
                    f"Iteration {i+1}/{num_iterations} | "
                    f"Time: {elapsed:.1f}s | "
                    f"States: {len(self.regret_sum)}"
                )

            try:
                # Reset depth counter for each iteration
                self.current_depth = 0
                self._run_mccfr_iteration()

                # Timeout protection
                if time.time() - start_time > 300:  # 5 minute timeout
                    print(f"Training timeout after {i+1} iterations")
                    break

            except RecursionError:
                print(f"Recursion limit hit at iteration {i+1}")
                continue
            except Exception as e:
                print(f"Error in iteration {i+1}: {e}")
                continue

            if i % 50 == 0:
                self._update_average_strategy()

        total_time = time.time() - start_time
        print(f"Training complete! Total time: {total_time:.1f}s")
        print(f"Final policy contains {len(self.policy)} information states")

    def _run_mccfr_iteration(self) -> None:
        """Run MCCFR for both players from a fresh initial state."""
        initial_state = self._create_simple_game_state()

        for player_id in [0, 1]:
            self.current_depth = 0
            try:
                self._mccfr_recursive(initial_state, player_id, 1.0, 1.0)
            except Exception:
                continue

    def _create_simple_game_state(self) -> GameState:
        """Simplified initial preflop game state."""
        deck = DECK.copy()
        random.shuffle(deck)

        hands = {0: deck[:2], 1: deck[2:4]}

        state = GameState(
            players=[0, 1],
            current_player=0,
            pot_size=3.0,
            street="preflop",
            board=[],
            hands=hands,
            bets={0: 1.0, 1: 2.0},  # SB/BB
            total_bets={0: 1.0, 1: 2.0},
            action_history=[],
        )

        return state

    def _mccfr_recursive(
        self,
        state: GameState,
        traversing_player: int,
        pi_player: float,
        pi_opponent: float,
    ) -> float:
        """Recursive MCCFR algorithm with depth limits."""

        # Depth protection
        self.current_depth += 1
        if self.current_depth > self.max_recursion_depth:
            self.current_depth -= 1
            return self._get_utility(state, traversing_player)

        # Terminal state check
        if state.is_terminal:
            self.current_depth -= 1
            return self._get_utility(state, traversing_player)

        # Simple safeguard against very long sequences
        if len(state.action_history) > 10:
            self.current_depth -= 1
            return self._get_utility(state, traversing_player)

        current_player = state.current_player
        info_state = self.get_info_state(state, current_player)
        legal_actions = self.get_legal_actions(state, current_player)

        if not legal_actions:
            self.current_depth -= 1
            return self._get_utility(state, traversing_player)

        strategy = self.get_strategy(info_state, legal_actions)

        # Calculate utilities for each action
        action_utilities: Dict[Tuple[Action, float], float] = {}
        for action, amount in legal_actions:
            try:
                new_state = self._apply_action(state, action, amount)

                if current_player == traversing_player:
                    action_utilities[(action, amount)] = self._mccfr_recursive(
                        new_state, traversing_player, pi_player * strategy[(action, amount)], pi_opponent
                    )
                else:
                    action_utilities[(action, amount)] = self._mccfr_recursive(
                        new_state, traversing_player, pi_player, pi_opponent * strategy[(action, amount)]
                    )
            except Exception:
                action_utilities[(action, amount)] = 0.0

        # Node utility
        node_utility = sum(
            strategy[(action, amount)] * action_utilities[(action, amount)]
            for action, amount in legal_actions
        )

        # Update regrets for traversing player
        if current_player == traversing_player:
            for action, amount in legal_actions:
                regret = action_utilities[(action, amount)] - node_utility
                self.regret_sum[info_state][(action, amount)] += pi_opponent * regret

        self.current_depth -= 1
        return node_utility

    # ---------------------------
    # Game dynamics helpers
    # ---------------------------

    def _apply_action(self, state: GameState, action: Action, amount: float) -> GameState:
        """Apply an action to create a new game state."""
        new_state = state.copy()

        player_id = state.current_player

        # Apply the action
        if action == Action.FOLD:
            new_state.is_terminal = True
            if player_id in new_state.players:
                new_state.players.remove(player_id)
        elif action == Action.CHECK:
            pass
        elif action == Action.CALL:
            call_amount = max(state.bets.values()) - state.bets.get(player_id, 0.0)
            new_state.bets[player_id] += call_amount
            new_state.total_bets[player_id] += call_amount
            new_state.pot_size += call_amount
        elif action in [Action.BET, Action.RAISE]:
            new_state.bets[player_id] += amount
            new_state.total_bets[player_id] += amount
            new_state.pot_size += amount

        # Add to history
        new_state.action_history.append((player_id, action, amount))

        # Advance game
        if not new_state.is_terminal:
            new_state.current_player = 1 - player_id

            # Simple completion checks to advance street
            if len(new_state.action_history) >= 4:
                new_state = self._try_advance_street(new_state)
            elif action in [Action.CHECK, Action.CALL] and len(new_state.action_history) >= 2:
                last_two = new_state.action_history[-2:]
                if all(act in [Action.CHECK, Action.CALL] for _, act, _ in last_two):
                    new_state = self._try_advance_street(new_state)

        return new_state

    def _try_advance_street(self, state: GameState) -> GameState:
        """Advance to the next street if appropriate."""
        street_map = {
            "preflop": ("flop", 3),
            "flop": ("turn", 4),
            "turn": ("river", 5),
            "river": ("terminal", 5),
        }

        if state.street in street_map:
            next_street, target_board_size = street_map[state.street]

            if next_street == "terminal":
                state.is_terminal = True
            else:
                # Deal cards to reach target board size
                cards_needed = target_board_size - len(state.board)
                if cards_needed > 0:
                    used_cards = set()
                    for hand in state.hands.values():
                        used_cards.update(hand)
                    used_cards.update(state.board)

                    available_cards = [c for c in DECK if c not in used_cards]
                    random.shuffle(available_cards)

                    new_cards = available_cards[:cards_needed]
                    state.board.extend(new_cards)

                state.street = next_street
                state.bets = {p: 0.0 for p in state.players}
                state.current_player = 0

        return state

    def _get_utility(self, state: GameState, player_id: int) -> float:
        """Simplified utility calculation."""
        if player_id not in state.players:
            return -state.total_bets.get(player_id, 0.0)

        if len(state.players) == 1:
            return state.pot_size - state.total_bets.get(player_id, 0.0)

        # Simple showdown when board is sufficiently developed
        if len(state.board) >= 3:
            try:
                player_hand = state.hands[player_id] + state.board
                if len(player_hand) >= 5:
                    player_rank = evaluate_cards(*player_hand)

                    best_opponent_rank = float("inf")
                    for opp_id in state.players:
                        if opp_id != player_id:
                            opp_hand = state.hands[opp_id] + state.board
                            if len(opp_hand) >= 5:
                                opp_rank = evaluate_cards(*opp_hand)
                                best_opponent_rank = min(best_opponent_rank, opp_rank)

                    if best_opponent_rank == float("inf"):
                        return state.pot_size - state.total_bets.get(player_id, 0.0)

                    if player_rank < best_opponent_rank:
                        return state.pot_size - state.total_bets.get(player_id, 0.0)
                    elif player_rank == best_opponent_rank:
                        return (state.pot_size / len(state.players)) - state.total_bets.get(player_id, 0.0)
                    else:
                        return -state.total_bets.get(player_id, 0.0)
            except Exception:
                pass

        # Fallback: random outcome
        random_outcome = random.choice([1, -1])
        return random_outcome * (state.pot_size / 2.0) - state.total_bets.get(player_id, 0.0)

    # ---------------------------
    # Strategy aggregation
    # ---------------------------

    def _update_average_strategy(self) -> None:
        """Update the average strategy from cumulative regrets."""
        for info_state in self.regret_sum:
            actions = list(self.regret_sum[info_state].keys())
            strategy = self.get_strategy(info_state, actions)

            for action in strategy:
                self.strategy_sum[info_state][action] += strategy[action]

        self.strategy_updates += 1

    def get_final_policy(self) -> Dict[str, Dict[str, float]]:
        """Return the final average policy as a serializable dict."""
        final_policy: Dict[str, Dict[str, float]] = {}

        for info_state in self.strategy_sum:
            total_sum = sum(self.strategy_sum[info_state].values())
            if total_sum > 0:
                final_policy[info_state] = {
                    str(action): prob / total_sum for action, prob in self.strategy_sum[info_state].items()
                }
            else:
                actions = list(self.strategy_sum[info_state].keys())
                uniform_prob = 1.0 / len(actions) if actions else 1.0
                final_policy[info_state] = {str(action): uniform_prob for action in actions}

        return final_policy

    def save_policy(self, filepath: str) -> None:
        """Save a compact view of the learned policy."""
        policy_data = {
            "final_policy": self.get_final_policy(),
            "iteration_count": self.iteration_count,
            "regret_states": len(self.regret_sum),
        }

        with open(filepath, "wb") as f:
            pickle.dump(policy_data, f)
        print(f"Policy saved to {filepath}")


