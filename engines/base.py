"""Shared contract for EVERY AI engine (LLM, Stockfish, custom model, random).

Rules for each engine:
  - get_move(board) receives the current chess.Board (move history is in board.move_stack).
  - It returns ONE legal move in UCI format, e.g. "e2e4" or "e7e8q".
  - It must NOT modify the board it is given (the core calls board.push).
  - Problems the user has to see (wrong API key, missing model file, ...) are raised as
    EngineError with a message the UI can show as is.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import chess


class EngineError(Exception):
    """Error whose message is safe and meant to be shown to the user in the UI."""


class Engine(ABC):
    name: str = "engine"

    @abstractmethod
    def get_move(self, board: chess.Board) -> str:
        """Return one legal move (UCI) for the position `board`."""

    def close(self) -> None:
        """Release resources (Stockfish process, connections, ...). Default: nothing."""

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
