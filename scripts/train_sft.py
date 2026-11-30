#!/usr/bin/env python3
"""Preserve the SFT training entry point."""

if __package__:
    from .train_recommender import main
else:
    from train_recommender import main


if __name__ == "__main__":
    main()
