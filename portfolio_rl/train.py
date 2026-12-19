"""Clean training entrypoint.

Legacy exploratory training has been removed. Use this wrapper for optional
cost-aware RL training hooks; fair OOS evaluation lives in evaluate_oos.py.
"""
from train_rl import main


if __name__ == "__main__":
    main()

