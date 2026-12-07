"""Try the LLM engine against a random bot, without the UI.

The API key is read from the environment / .env file (see .env.example), NOT from a
command-line argument, so it does not end up in the shell history.

Examples:
    python scripts/llm_vs_random.py --provider gemini
    python scripts/llm_vs_random.py --provider gpt --model gpt-5.4-mini --games 2 --max-plies 40
    python scripts/llm_vs_random.py --provider custom        # uses LLM_BASE_URL + LLM_MODEL from .env

Each game is saved as a PGN file in logs/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402
import chess.pgn  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from engines.base import EngineError  # noqa: E402
from engines.llm_engine import REASONING_EFFORTS, create_llm_engine  # noqa: E402
from engines.random_engine import RandomEngine  # noqa: E402

KEY_ENV = {"gpt": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "custom": "LLM_API_KEY"}


def play_game(llm, opponent, llm_is_white: bool, max_plies: int) -> chess.pgn.Game:
    board = chess.Board()
    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
            llm_turn = (board.turn == chess.WHITE) == llm_is_white
            engine = llm if llm_turn else opponent
            move = chess.Move.from_uci(engine.get_move(board))
            san = board.san(move)
            if llm_turn:
                s = llm.last_stats
                notes = []
                if s.invalid_replies:
                    notes.append(f"{len(s.invalid_replies)} rejected")
                if s.transient_errors:
                    notes.append(f"{len(s.transient_errors)} transient errors")
                if s.fallback_used:
                    notes.append("RANDOM FALLBACK")
                extra = f"  [{', '.join(notes)}]" if notes else ""
                print(f"  {board.ply() + 1:>3}. LLM    {san:<8} {s.latency_s:5.2f}s{extra}")
            else:
                print(f"  {board.ply() + 1:>3}. random {san}")
            board.push(move)
        stopped = None
    except EngineError as exc:
        stopped = exc

    game = chess.pgn.Game.from_board(board)
    outcome = board.outcome(claim_draw=True)
    game.headers["Result"] = outcome.result() if outcome else "*"
    game.headers["White"] = llm.name if llm_is_white else "random"
    game.headers["Black"] = "random" if llm_is_white else llm.name
    game.headers["Date"] = dt.date.today().strftime("%Y.%m.%d")
    if outcome:
        reason = outcome.termination.name.lower()
    elif stopped:
        reason = f"stopped: {stopped}"
    else:
        reason = f"stopped after {max_plies} plies"
    game.headers["Termination"] = reason
    print(f"  Result: {game.headers['Result']} ({reason})")
    if stopped:
        game.headers["EngineError"] = str(stopped)
    return game


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=sorted(KEY_ENV), default="gemini")
    parser.add_argument("--model", help="model name (empty = preset default / LLM_MODEL)")
    parser.add_argument("--base-url", help="for the custom provider (empty = LLM_BASE_URL)")
    parser.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORTS,
        help="thinking level (empty = LLM_REASONING_EFFORT, else the model default). "
        "Thinking models can spend 20-60 s per chess move; 'none' answers in about 1 s.",
    )
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=60, help="half-move limit per game (keeps cost down)")
    parser.add_argument("--llm-color", choices=["white", "black", "alternate"], default="alternate")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true", help="show detailed logs (rejected replies, ...)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR, format="    %(message)s")
    for noisy in ("httpx", "httpx2", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    load_dotenv(ROOT / ".env")

    api_key = os.getenv(KEY_ENV[args.provider], "")
    model = args.model or (os.getenv("LLM_MODEL") if args.provider == "custom" else None)
    base_url = args.base_url or (os.getenv("LLM_BASE_URL") if args.provider == "custom" else None)

    effort = args.reasoning_effort or os.getenv("LLM_REASONING_EFFORT", "")

    try:
        llm = create_llm_engine(args.provider, api_key, model=model, base_url=base_url, reasoning_effort=effort)
    except EngineError as exc:
        print(f"Configuration incomplete: {exc} (set {KEY_ENV[args.provider]} in .env)")
        return 2

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    opponent = RandomEngine(seed=args.seed)
    print(f"Engine: {llm.name}  |  opponent: random  |  {args.games} game(s), max {args.max_plies} plies\n")

    exit_code = 0
    try:
        for i in range(args.games):
            llm_is_white = args.llm_color == "white" or (args.llm_color == "alternate" and i % 2 == 0)
            print(f"Game {i + 1}: LLM plays {'White' if llm_is_white else 'Black'}")
            game = play_game(llm, opponent, llm_is_white, args.max_plies)
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            path = logs / f"{args.provider}-vs-random-{stamp}-g{i + 1}.pgn"
            path.write_text(str(game) + "\n", encoding="utf-8")
            print(f"  PGN saved: {path.relative_to(ROOT)}\n")
            if "EngineError" in game.headers:
                exit_code = 2
                break
    finally:
        print("Summary:", llm.summary())
        llm.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
