"""Clean evaluation entrypoint.

The old demo/calibrated evaluation has been removed. This wrapper runs the
leakage-free walk-forward evaluator.
"""
from evaluate_oos import main


if __name__ == "__main__":
    main()

