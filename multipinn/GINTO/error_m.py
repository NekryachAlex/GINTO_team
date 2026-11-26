"""Compatibility entry point: use evaluate.py for the extended domain.

Usage: python GINTO/error_m.py PATH_TO_CHECKPOINT [--split test|train|all]
Physics diagnostics do not estimate error against a reference solution.
"""
from evaluate import main

if __name__ == '__main__':
    main()
