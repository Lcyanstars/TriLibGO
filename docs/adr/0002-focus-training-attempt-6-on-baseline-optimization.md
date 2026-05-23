# Focus training attempt 6 on baseline optimization

Training attempt 5 did not show observable tactical behavior on a side-3 board, but the next attempt will not add capture reward or capture-specific auxiliary losses yet. Training attempt 6 will first optimize the clean AlphaZero-style baseline so we can diagnose rules correctness, search quality, target quality, model capacity, replay quality, and observable play without changing the learning objective.
