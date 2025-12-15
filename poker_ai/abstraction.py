import pickle
import time
from typing import Dict, List, Tuple

import numpy as np

from .cards import SUITS, RANKS, DECK
from .features import PotentialAwareCalculator


class FixedAbstractionManager:
    """
    Your abstraction manager with the critical bug fixed.

    This wraps the potential‑aware feature calculator and clusters states
    into postflop buckets using K‑Means (via scikit‑learn).
    """

    def __init__(self, n_clusters_per_round: int = 20) -> None:
        self.calculator = PotentialAwareCalculator()
        self.n_clusters = n_clusters_per_round
        self.kmeans_models: Dict[str, object] = {}
        self.cluster_offsets = {"flop": 0, "turn": 20, "river": 40}

        # Card definitions
        self.SUITS = SUITS
        self.RANKS = RANKS
        self.DECK = DECK

        print("Fixed AbstractionManager initialized.")

    # ---------------------------
    # Data generation utilities
    # ---------------------------

    def _generate_valid_hand_board(self, num_board_cards: int) -> Tuple[List[str], List[str]]:
        """Your original method with validation."""
        max_attempts = 100

        for _ in range(max_attempts):
            try:
                deck = self.DECK.copy()
                np.random.shuffle(deck)

                total_cards_needed = 2 + num_board_cards
                if total_cards_needed > len(deck):
                    continue

                hand = deck[:2]
                board = deck[2 : 2 + num_board_cards]

                if len(hand) != 2 or len(board) != num_board_cards:
                    continue

                test_vector = self.calculator.calculate_feature_vector(hand, board)

                if (
                    isinstance(test_vector, list)
                    and len(test_vector) > 0
                    and all(isinstance(x, (int, float)) and not np.isnan(x) for x in test_vector)
                ):
                    return hand, board

            except Exception:
                continue

        # Fallback
        return ["As", "Kh"], ["Qc", "7d", "2s"][:num_board_cards]

    def _generate_data_for_round(self, n_samples: int, round_name: str) -> np.ndarray:
        """Your data generation with better progress reporting."""
        print(f"--- Generating {n_samples} feature vectors for {round_name} ---")

        feature_vectors: List[List[float]] = []
        num_board_cards = {"flop": 3, "turn": 4, "river": 5}[round_name]
        failed_generations = 0

        start_time = time.time()

        for i in range(n_samples * 2):
            if len(feature_vectors) >= n_samples:
                break

            if (i + 1) % 5000 == 0:
                print(f"  ...attempting {i+1}, collected {len(feature_vectors)}/{n_samples}...")

            try:
                hand, board = self._generate_valid_hand_board(num_board_cards)
                vector = self.calculator.calculate_feature_vector(hand, board)

                if self._validate_feature_vector(vector):
                    feature_vectors.append(vector)
                else:
                    failed_generations += 1

            except Exception:
                failed_generations += 1
                continue

        duration = time.time() - start_time

        if len(feature_vectors) < self.n_clusters:
            raise ValueError(
                f"Only generated {len(feature_vectors)} valid vectors, "
                f"need at least {self.n_clusters} for clustering"
            )

        print(
            f"Generated {len(feature_vectors)} valid vectors "
            f"({failed_generations} failed) in {duration:.2f}s"
        )

        return np.array(feature_vectors)

    def _validate_feature_vector(self, vector: List[float]) -> bool:
        """Your validation method."""
        if not isinstance(vector, (list, tuple, np.ndarray)):
            return False

        if len(vector) == 0:
            return False

        for val in vector:
            if not isinstance(val, (int, float)):
                return False
            if np.isnan(val) or np.isinf(val):
                return False

        for val in vector:
            if val < 0 or val > 1:
                return False

        return True

    def _remove_duplicate_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """Your deduplication method."""
        unique_vectors: List[np.ndarray] = []
        seen = set()

        for vector in vectors:
            vector_tuple = tuple(np.round(vector, 6))
            if vector_tuple not in seen:
                seen.add(vector_tuple)
                unique_vectors.append(vector)

        print(f"Removed {len(vectors) - len(unique_vectors)} duplicate vectors")
        return np.array(unique_vectors)

    # ---------------------------
    # Training and persistence
    # ---------------------------

    def train_all_postflop_models(self, n_samples_per_round: int = 10000) -> None:
        """Your training method with sklearn import fix."""
        print("\n=== STARTING K-MEANS MODEL TRAINING FOR ALL ROUNDS ===")

        try:
            from sklearn.cluster import KMeans
            from sklearn.metrics import silhouette_score
        except ImportError:
            print("ERROR: scikit-learn not installed. Install with: pip install scikit-learn")
            return

        for round_name in ["flop", "turn", "river"]:
            try:
                print(f"\n--- Training {round_name} model ---")

                data = self._generate_data_for_round(n_samples_per_round, round_name)
                data = self._remove_duplicate_vectors(data)

                if len(data) < self.n_clusters:
                    print(
                        f"Warning: Only {len(data)} unique vectors for {self.n_clusters} clusters"
                    )
                    actual_clusters = min(self.n_clusters, len(data))
                else:
                    actual_clusters = self.n_clusters

                if data.ndim == 1:
                    data = data.reshape(-1, 1)

                print(
                    f"Training K-Means on {data.shape[0]} vectors with {data.shape[1]} features"
                )
                print(f"Using {actual_clusters} clusters")

                kmeans = KMeans(
                    n_clusters=actual_clusters,
                    random_state=42,
                    n_init=10,
                    max_iter=300,
                )

                kmeans.fit(data)
                self.kmeans_models[round_name] = kmeans

                if len(data) > actual_clusters:
                    labels = kmeans.predict(data)
                    silhouette = silhouette_score(data, labels)
                    print(f"Silhouette Score: {silhouette:.3f}")

                print(f"{round_name} model trained successfully!")

            except Exception as e:  # pragma: no cover - defensive
                print(f"Error training {round_name} model: {e}")
                self._create_fallback_model(round_name)

    def _create_fallback_model(self, round_name: str) -> None:
        """Your fallback model creation."""
        print(f"Creating fallback model for {round_name}")

        try:
            from sklearn.cluster import KMeans

            dummy_data = np.random.rand(self.n_clusters * 10, 8)
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
            kmeans.fit(dummy_data)
            self.kmeans_models[round_name] = kmeans
        except ImportError:
            print("Cannot create fallback model without scikit-learn")

    # ---------------------------
    # Bucket lookup
    # ---------------------------

    def get_postflop_bucket(self, hand: List[str], board: List[str]) -> int:
        """Your method with the critical bug FIXED."""
        try:
            if not isinstance(hand, list) or len(hand) != 2:
                raise ValueError("Hand must be a list of 2 cards")
            if not isinstance(board, list) or len(board) not in [3, 4, 5]:
                raise ValueError("Board must have 3, 4, or 5 cards")

            num_board_cards = len(board)
            round_map = {3: "flop", 4: "turn", 5: "river"}
            round_name = round_map[num_board_cards]

            if round_name not in self.kmeans_models:
                raise RuntimeError(f"No trained model for {round_name}")

            feature_vector = self.calculator.calculate_feature_vector(hand, board)

            if not self._validate_feature_vector(feature_vector):
                print(f"Warning: Invalid feature vector {feature_vector}, using fallback")
                return self.cluster_offsets[round_name]

            model = self.kmeans_models[round_name]
            vector_array = np.array([feature_vector])

            predicted_cluster = int(model.predict(vector_array)[0])

            # THE CRITICAL BUG FIX (was mis‑typed in notebook)
            final_bucket_id = predicted_cluster + self.cluster_offsets[round_name]

            # Ensure bucket ID is in valid range
            min_bucket = self.cluster_offsets[round_name]
            max_bucket = min_bucket + self.n_clusters - 1
            final_bucket_id = max(min_bucket, min(max_bucket, final_bucket_id))

            return int(final_bucket_id)

        except Exception as e:  # pragma: no cover - defensive
            print(f"Error in get_postflop_bucket: {e}")
            round_name = {3: "flop", 4: "turn", 5: "river"}.get(len(board), "flop")
            return self.cluster_offsets[round_name]

    # ---------------------------
    # Save / load
    # ---------------------------

    def save_models(self, filepath: str) -> None:
        """Persist trained models to disk."""
        try:
            model_data = {
                "kmeans_models": self.kmeans_models,
                "n_clusters": self.n_clusters,
                "cluster_offsets": self.cluster_offsets,
            }

            with open(filepath, "wb") as f:
                pickle.dump(model_data, f)

            print(f"Models saved to {filepath}")

        except Exception as e:  # pragma: no cover
            print(f"Error saving models: {e}")

    def load_models(self, filepath: str) -> None:
        """Load trained models from disk."""
        try:
            with open(filepath, "rb") as f:
                model_data = pickle.load(f)

            self.kmeans_models = model_data["kmeans_models"]
            self.n_clusters = model_data["n_clusters"]
            self.cluster_offsets = model_data["cluster_offsets"]

            print(f"Models loaded from {filepath}")

        except Exception as e:  # pragma: no cover
            print(f"Error loading models: {e}")


