"""
Simple entry script to train the optimized MCCFR poker agent.

This corresponds to the example usage blocks from your notebook, but now lives
as a clean Python script that can be run from the command line:

    python train_cfr.py
"""

from poker_ai import FixedAbstractionManager, OptimizedMCCFRTrainer


def main() -> None:
    print("=== Poker AI: Optimized MCCFR Trainer ===")

    # Initialize abstraction manager (or load pre-trained models if available)
    manager = FixedAbstractionManager(n_clusters_per_round=10)

    # In a real project you might call manager.load_models(...) here instead
    manager.train_all_postflop_models(n_samples_per_round=1000)

    # Initialize trainer
    trainer = OptimizedMCCFRTrainer(manager)

    # Train the policy (keep this modest so it's runnable on most machines)
    trainer.train(num_iterations=2000)

    # Save learned policy
    trainer.save_policy("optimized_cfr_policy.pkl")

    final_policy = trainer.get_final_policy()
    print("\nTraining Results:")
    print(f"- Information states learned: {len(final_policy)}")
    print(f"- Total iterations: {trainer.iteration_count}")
    print(f"- Strategy updates: {trainer.strategy_updates}")


if __name__ == "__main__":
    main()


