"""Simplest possible opponent: plays a random legal move. Used for tests and as a baseline."""

from __future__ import annotations

import random

import chess

from engines.base import Engine, EngineError


class RandomEngine(Engine):
    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def get_move(self, board: chess.Board) -> str:
        moves = sorted(board.legal_moves, key=lambda m: m.uci())
        if not moves:
            raise EngineError("No legal moves: the game is already over.")
        return self._rng.choice(moves).uci()
