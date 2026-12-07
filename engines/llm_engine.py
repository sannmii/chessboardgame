"""LLM opponent over any OpenAI-compatible Chat Completions API.

One engine for every provider that speaks the OpenAI Chat Completions format:
  - "gpt"    : official OpenAI API
  - "gemini" : Google Gemini through its OpenAI-compatible endpoint
  - "custom" : any other endpoint (own gateway, OpenRouter, ...) -> base_url and model are required

Usage (from the UI / core):

    from engines.llm_engine import create_llm_engine
    engine = create_llm_engine("gemini", api_key=key_from_ui)
    engine = create_llm_engine("custom", api_key=key, base_url="https://host/v1", model="model-name")
    uci = engine.get_move(board)       # e.g. "e2e4", always legal
    engine.last_stats                  # latency, API calls, fallback, errors

One move:
  1. Send the FEN, the move history and the LIST OF LEGAL MOVES to the model.
  2. Extract exactly one move from the reply (UCI or SAN) and check it against board.legal_moves.
  3. Illegal / unreadable reply -> ask again with a correction (at most `max_attempts` API calls).
  4. Transient error (timeout, network, rate limit, 5xx) -> wait briefly and try again.
  5. Still nothing -> fallback to a random legal move, flagged with `fallback_used=True`,
     so the game never gets stuck.
  6. Errors the user must fix (wrong API key, unknown model, no credit, bad base URL)
     -> EngineError with a message that can be shown in the UI as is.

The API key is only handed to the SDK client: it is never stored on the engine and never logged.
"""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import chess
import openai

from engines.base import Engine, EngineError

log = logging.getLogger(__name__)

# Provider presets: (base_url, default model). Defaults are fast, cheap models; check current names at
# https://developers.openai.com/api/docs/models and https://ai.google.dev/gemini-api/docs/models
PROVIDERS: dict[str, tuple[str | None, str | None]] = {
    "gpt": (None, "gpt-5.4-mini"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.6-flash"),
    "custom": (None, None),
}

SYSTEM_PROMPT = (
    "You are a strong chess player. You are given a chess position and the complete list of "
    "legal moves. Choose the best move from that list. Reply with exactly one line in the form "
    "'MOVE: <uci>' (for example 'MOVE: e2e4') and nothing else."
)

# Thinking/reasoning level offered in the UI ("default" = do not send the parameter).
# Measured with deepseek-v4.1-flash on one chess move: none ~0.4 s, low ~22 s, default (thinking) ~49 s.
# "none" is fast but plays weaker; higher levels play better but are slow.
REASONING_EFFORTS = ("default", "none", "minimal", "low", "medium", "high")
# Per-request timeout that fits each level (seconds).
REASONING_TIMEOUTS = {"default": 90.0, "none": 20.0, "minimal": 30.0, "low": 60.0, "medium": 120.0, "high": 180.0}

# After this many turns in a row where every attempt was rate limited, stop with an EngineError
# instead of silently playing random moves (e.g. an exhausted daily quota).
MAX_RATE_LIMITED_TURNS = 3

_RESERVED_PARAMS = {"model", "messages"}
_UCI_RE = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?", re.IGNORECASE)
_BARE_SQUARE_RE = re.compile(r"[a-h][1-8]")
# "MOVE: e2e4", "**MOVE:** e2e4", "MOVE: `d2d4`", "MOVE: 1. e4" -> captures the move token
_MARKER_RE = re.compile(r"\bMOVE\b[*_`\s]*[:=][\s*_`\"']*(?:\d+\.+\s*)?([^\s*_`\"']+)", re.IGNORECASE)
_STRIP_CHARS = "`*_\"'.,;:!?()[]{}<>"


class _TransientError(Exception):
    """Temporary failure worth retrying (timeout, network, rate limit, 5xx)."""

    def __init__(self, message: str, *, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited


@dataclass
class MoveStats:
    """Record of one AI turn. Used by the UI (warnings) and by QA (engine comparison)."""

    engine: str
    model: str
    fen: str
    move: str | None = None
    api_calls: int = 0
    invalid_replies: list[str] = field(default_factory=list)
    transient_errors: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    fallback_used: bool = False


@dataclass
class MoveHint:
    """A suggested move for the human player. Draw it as an arrow from uci[:2] to uci[2:4]."""

    uci: str
    san: str
    reason: str


# --------------------------------------------------------------------------- prompt


def format_history(board: chess.Board) -> str:
    """Numbered SAN move history, e.g. '1. e4 e5 2. Nf3'."""
    replay = board.root()
    parts: list[str] = []
    for mv in board.move_stack:
        if replay.turn == chess.WHITE:
            parts.append(f"{replay.fullmove_number}. {replay.san(mv)}")
        elif not parts:  # custom start position with Black to move
            parts.append(f"{replay.fullmove_number}... {replay.san(mv)}")
        else:
            parts.append(replay.san(mv))
        replay.push(mv)
    return " ".join(parts)


def _legal_moves_text(board: chess.Board) -> str:
    moves = sorted(board.legal_moves, key=lambda m: m.uci())
    return ", ".join(f"{m.uci()} ({board.san(m)})" for m in moves)


def build_prompt(board: chess.Board) -> str:
    side = "White" if board.turn == chess.WHITE else "Black"
    history = format_history(board) or "(none, this is the first move)"
    return (
        f"You are playing {side}.\n"
        f"Position (FEN): {board.fen()}\n"
        f"Moves so far: {history}\n"
        f"Your legal moves (UCI with SAN in brackets): {_legal_moves_text(board)}\n\n"
        "Pick the strongest move from the list. Reply with exactly: MOVE: <uci>"
    )


MOVE_FORMAT = "MOVE: <uci>"
HINT_FORMAT = "MOVE: <uci>\nREASON: <one or two short sentences>"

HINT_SYSTEM_PROMPT = (
    "You are a friendly chess coach. You are given a chess position and the complete list of legal "
    "moves for the player to move. Suggest the best move from that list and explain in one or two "
    "short sentences, simple enough for a beginner, why it is good. Reply in exactly this format:\n"
    + HINT_FORMAT
)


def build_hint_prompt(board: chess.Board, language: str = "English") -> str:
    side = "White" if board.turn == chess.WHITE else "Black"
    history = format_history(board) or "(none, this is the first move)"
    return (
        f"The player to move is {side}.\n"
        f"Position (FEN): {board.fen()}\n"
        f"Moves so far: {history}\n"
        f"Legal moves (UCI with SAN in brackets): {_legal_moves_text(board)}\n\n"
        f"Suggest the strongest move and explain it in {language}. Reply with exactly:\n"
        f"MOVE: <uci>\nREASON: <one or two short sentences in {language}>"
    )


def build_correction(reply: str, reason: str, board: chess.Board, reply_format: str = MOVE_FORMAT) -> str:
    snippet = " ".join(reply.split())[:80] or "(empty reply)"
    legal = ", ".join(sorted(m.uci() for m in board.legal_moves))
    return (
        f"Your reply '{snippet}' was rejected: {reason}. "
        f"Choose exactly one move from this list: {legal}\n"
        f"Reply with exactly:\n{reply_format}"
    )


_REASON_RE = re.compile(r"\bREASON\b[*_\s]*[:=]", re.IGNORECASE)


def split_reason(reply: str) -> tuple[str, str]:
    """Split a reply into (move part, explanation). The explanation is '' when there is no REASON line."""
    found = _REASON_RE.search(reply or "")
    if not found:
        return reply or "", ""
    reason = reply[found.end():].strip().strip("*_`\"' ")
    return reply[: found.start()], " ".join(reason.split())


# --------------------------------------------------------------------------- parsing


def _clean_token(token: str) -> str:
    tok = token.strip(_STRIP_CHARS)
    tok = re.sub(r"^\d+\.+", "", tok)  # drop move numbers: "12.Nf3" / "12...Nf3"
    return "" if tok.isdigit() else tok  # a lone move number ("1.") is not a move


def _token_to_move(token: str, board: chess.Board, *, allow_bare_pawn: bool) -> chess.Move | None:
    """Return the legal move a token stands for, or None. Never raises."""
    tok = _clean_token(token)
    if not tok:
        return None
    if _UCI_RE.fullmatch(tok):
        uci = tok.lower()
        # parse_uci checks legality and normalises king-takes-rook castling (e1h1 -> e1g1)
        for candidate in (uci, uci + "q") if len(uci) == 4 else (uci,):  # missing promotion piece -> queen
            try:
                return board.parse_uci(candidate)
            except ValueError:
                continue
        return None
    if not allow_bare_pawn and _BARE_SQUARE_RE.fullmatch(tok):
        return None  # "bishop to c4" must not become the pawn move c2c4
    tok = tok.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    try:
        move = board.parse_san(tok)
    except ValueError:
        return None
    return move if move and move in board.legal_moves else None  # null move ("--", "0000") is falsy


def parse_move(reply: str, board: chess.Board) -> tuple[chess.Move | None, str]:
    """Find exactly one legal move in the model's reply. Returns (move, reason_if_rejected)."""
    text = (reply or "").strip()
    if not text:
        return None, "the reply was empty"

    markers = _MARKER_RE.findall(text)
    if markers:  # the requested "MOVE: <move>" format
        moves = {m for m in (_token_to_move(t, board, allow_bare_pawn=True) for t in markers) if m}
        if len(moves) == 1:
            return moves.pop(), ""
        if len(moves) > 1:
            return None, "it gives more than one move"
        return None, f"'{_clean_token(markers[-1])}' is not a legal move in this position"

    tokens = [t for t in text.split() if _clean_token(t)]
    found: list[chess.Move] = []
    for token in tokens:
        # a bare square ("e4") only counts when it is the whole reply
        move = _token_to_move(token, board, allow_bare_pawn=len(tokens) == 1)
        if move is not None and move not in found:
            found.append(move)
    if len(found) == 1:
        return found[0], ""
    if not found:
        return None, "it does not contain a legal move"
    return None, "it mentions more than one move"


# --------------------------------------------------------------------------- API helpers


def _error_detail(exc: openai.APIStatusError) -> str:
    """Error message from the response body.
    OpenAI: {"message": ...}; Gemini: [{"error": {"message": ...}}]; some servers: plain string."""
    body = exc.body
    if isinstance(body, str) and body.strip():
        return body.strip()
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, str) and err.strip():
            return err.strip()
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return str(exc.message)


def _translate_api_error(exc: openai.OpenAIError, provider: str, model: str | None = None) -> Exception:
    """Map an SDK error to _TransientError (worth retrying) or EngineError (the user must act)."""
    if isinstance(exc, openai.AuthenticationError):
        return EngineError(f"{provider} rejected the API key: wrong, expired or revoked.")
    if isinstance(exc, openai.PermissionDeniedError):
        return EngineError(f"This {provider} API key may not use model '{model}'.")
    if isinstance(exc, openai.NotFoundError):
        target = f"Model '{model}' or the" if model else "The"
        return EngineError(f"{target} {provider} endpoint was not found.")
    if isinstance(exc, openai.RateLimitError):
        if getattr(exc, "code", None) == "insufficient_quota":
            return EngineError(f"{provider} quota/credit is used up. Top up or use another key.")
        return _TransientError(f"{provider} rate limit (429)", rate_limited=True)
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return _TransientError(f"{provider} timeout/connection error: {type(exc).__name__}")
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code >= 500 or exc.status_code in (408, 409):
            return _TransientError(f"{provider} server error {exc.status_code}")
        detail = _error_detail(exc)
        if "api key" in detail.lower():  # Gemini answers 400 (not 401) for a bad key
            return EngineError(f"{provider} rejected the API key: wrong or no access.")
        return EngineError(f"{provider} rejected the request ({exc.status_code}): {detail[:200]}")
    return EngineError(f"{provider} request failed: {exc}")


def _reply_text(resp) -> str:
    """Text of the first choice. Handles content given as a list of parts and missing messages."""
    choices = getattr(resp, "choices", None)
    if not isinstance(choices, list):
        raise EngineError(
            "The endpoint did not answer in Chat Completions format. Check the base URL "
            "(it usually ends with /v1)."
        )
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, list):  # [{"type": "text", "text": "..."}]
        parts = [p.get("text") if isinstance(p, dict) else getattr(p, "text", None) for p in content]
        content = " ".join(p for p in parts if isinstance(p, str))
    return content if isinstance(content, str) else ""


def _check_base_url(base_url: str | None) -> None:
    if base_url is None:
        return
    try:
        parsed = urlparse(base_url)
        parsed.port  # raises ValueError for an out-of-range port
    except ValueError:
        parsed = None
    if parsed is None or parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise EngineError(f"Invalid base URL: {base_url!r} (example: https://host/v1).")


# --------------------------------------------------------------------------- engine


class LLMEngine(Engine):
    """Chess engine backed by an OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str | None = None,
        provider: str = "custom",
        extra_params: dict | None = None,
        max_attempts: int = 3,
        timeout_s: float = 20.0,
        backoff_s: float = 1.5,
        seed: int | None = None,
        client=None,
    ) -> None:
        """extra_params are passed to chat.completions.create, e.g. {"temperature": 0.2}
        or {"reasoning_effort": "low"} (only if the model/endpoint supports it)."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if not model or not model.strip():
            raise EngineError("No LLM model name given.")
        reserved = _RESERVED_PARAMS & set(extra_params or {})
        if reserved:
            raise EngineError(f"extra_params may not set {', '.join(sorted(reserved))}.")
        self.provider = provider
        self.model = model.strip()
        self.name = f"{provider}:{self.model}"
        self.extra_params = dict(extra_params or {})
        self.max_attempts = max_attempts
        self.timeout_s = timeout_s
        self.backoff_s = backoff_s
        self._rng = random.Random(seed)
        self._rate_limited_turns = 0
        self.last_stats: MoveStats | None = None
        self.last_hint_stats: MoveStats | None = None
        self.history: list[MoveStats] = []
        if client is None:
            if not api_key or not api_key.strip():
                raise EngineError(f"No API key given for {provider}.")
            base_url = (base_url or "").strip() or None
            _check_base_url(base_url)
            client = openai.OpenAI(
                api_key=api_key.strip(),
                base_url=base_url,
                timeout=timeout_s,
                max_retries=0,  # retries are handled in get_move()
            )
        self._client = client

    # ---------------------------------------------------------------- API call

    def _ask(self, messages: list[dict[str, str]], system: str = SYSTEM_PROMPT) -> str:
        """One Chat Completions call. SDK errors become _TransientError or EngineError."""
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, *messages],
                **self.extra_params,
            )
        except TypeError as exc:  # unknown keyword in extra_params
            raise EngineError(f"Invalid extra parameters for {self.provider}: {exc}") from None
        except openai.OpenAIError as exc:
            raise _translate_api_error(exc, self.provider, self.model) from None
        return _reply_text(resp)

    # ---------------------------------------------------------------- main loop

    def _query_move(
        self, board: chess.Board, prompt: str, system: str, reply_format: str, stats: MoveStats
    ) -> tuple[chess.Move | None, str, int]:
        """Ask until the reply holds one legal move, at most max_attempts calls.
        Returns (move or None, last reply text, number of rate-limited calls)."""
        legal = set(board.legal_moves)
        messages = [{"role": "user", "content": prompt}]
        reply = ""
        rate_limited_calls = 0
        for attempt in range(1, self.max_attempts + 1):
            stats.api_calls += 1
            try:
                reply = self._ask(messages, system)
            except _TransientError as exc:
                stats.transient_errors.append(str(exc))
                rate_limited_calls += exc.rate_limited
                log.warning("%s: transient error (attempt %d): %s", self.name, attempt, exc)
                if attempt < self.max_attempts:
                    time.sleep(self.backoff_s * attempt)
                continue

            move, reason = parse_move(split_reason(reply)[0], board)
            if move is not None and move in legal:
                return move, reply, rate_limited_calls
            stats.invalid_replies.append(reply[:200])
            log.info("%s: reply rejected (%s): %r", self.name, reason, reply[:80])
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": build_correction(reply, reason, board, reply_format)})
        return None, reply, rate_limited_calls

    def get_move(self, board: chess.Board) -> str:
        legal = list(board.legal_moves)
        if not legal:
            raise EngineError("No legal moves: the game is already over.")

        stats = MoveStats(engine=self.provider, model=self.model, fen=board.fen())
        started = time.perf_counter()

        try:
            move, _, rate_limited_calls = self._query_move(
                board, build_prompt(board), SYSTEM_PROMPT, MOVE_FORMAT, stats
            )

            if rate_limited_calls == self.max_attempts:
                self._rate_limited_turns += 1
                if self._rate_limited_turns >= MAX_RATE_LIMITED_TURNS:
                    raise EngineError(
                        f"{self.provider} keeps refusing requests (rate limit or quota used up). "
                        "Wait a moment or use another API key."
                    )
            else:
                self._rate_limited_turns = 0

            if move is None:
                move = self._rng.choice(sorted(legal, key=lambda m: m.uci()))
                stats.fallback_used = True
                log.warning("%s: no valid move from the model, random fallback %s", self.name, move.uci())
            stats.move = move.uci()
        finally:
            stats.latency_s = round(time.perf_counter() - started, 3)
            self.last_stats = stats
            self.history.append(stats)

        return stats.move

    def suggest_move(self, board: chess.Board, language: str = "English") -> MoveHint | None:
        """Hint for a human player: the suggested move plus a short explanation in `language`.

        Returns None when the model gives no valid move this time. A hint never falls back to a
        random move, because a random suggestion would mislead the player. Problems the user has to
        fix raise EngineError, like get_move. Hints are not counted in history/summary().
        """
        if not any(board.legal_moves):
            raise EngineError("No legal moves: the game is already over.")
        stats = MoveStats(engine=self.provider, model=self.model, fen=board.fen())
        started = time.perf_counter()
        try:
            move, reply, _ = self._query_move(
                board, build_hint_prompt(board, language), HINT_SYSTEM_PROMPT, HINT_FORMAT, stats
            )
            stats.move = move.uci() if move else None
        finally:
            stats.latency_s = round(time.perf_counter() - started, 3)
            self.last_hint_stats = stats
        if move is None:
            return None
        return MoveHint(uci=move.uci(), san=board.san(move), reason=split_reason(reply)[1][:400])

    def summary(self) -> dict[str, float | int]:
        """Totals over all turns (for QA / reports). `failed` = turns that ended with an EngineError."""
        done = [s for s in self.history if s.move is not None]
        summary: dict[str, float | int] = {
            "moves": len(done),
            "failed": len(self.history) - len(done),
            "api_calls": sum(s.api_calls for s in self.history),
            "invalid_replies": sum(len(s.invalid_replies) for s in self.history),
            "transient_errors": sum(len(s.transient_errors) for s in self.history),
            "fallbacks": sum(s.fallback_used for s in done),
        }
        if done:
            summary["avg_latency_s"] = round(sum(s.latency_s for s in done) / len(done), 3)
            summary["max_latency_s"] = max(s.latency_s for s in done)
        return summary

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()


def _resolve_provider(provider: str, base_url: str | None) -> tuple[str, str | None, str | None]:
    """Return (provider_key, base_url, default_model) from a provider name and an optional base URL."""
    key = provider.strip().lower()
    if key == "openai":
        key = "gpt"
    if key not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider: {provider!r} (choose {', '.join(PROVIDERS)})")
    default_url, default_model = PROVIDERS[key]
    url = (base_url or "").strip() or default_url
    if key == "custom" and not url:
        raise EngineError("No base URL given for the custom endpoint (example: https://host/v1).")
    return key, url, default_model


def list_models(provider: str, api_key: str, base_url: str | None = None, *, timeout_s: float = 15.0,
                client=None) -> list[str]:
    """Model ids the endpoint offers (GET /models), sorted, for the UI's model dropdown.

    Raises EngineError with a UI-ready message if the key, URL or network is wrong.
    """
    key, url, _ = _resolve_provider(provider, base_url)
    own_client = client is None
    if own_client:
        if not api_key or not api_key.strip():
            raise EngineError(f"No API key given for {key}.")
        _check_base_url(url)
        client = openai.OpenAI(api_key=api_key.strip(), base_url=url, timeout=timeout_s, max_retries=0)
    try:
        ids = {str(m.id) for m in client.models.list()}
    except openai.OpenAIError as exc:
        err = _translate_api_error(exc, key)
        if isinstance(err, _TransientError):
            err = EngineError(f"Could not load the model list from {key} ({err}). Try again.")
        raise err from None
    finally:
        if own_client:
            client.close()
    # Gemini lists ids as "models/gemini-..."; chat requests use the bare name.
    return sorted({i.removeprefix("models/") for i in ids if i})


def create_llm_engine(
    provider: str,
    api_key: str,
    model: str | None = None,
    base_url: str | None = None,
    reasoning_effort: str | None = None,
    **kwargs,
) -> LLMEngine:
    """Entry point for the UI. provider: 'gpt', 'gemini' or 'custom' (base_url and model required).
    An empty model/base_url means the preset default.

    reasoning_effort: one of REASONING_EFFORTS (the UI's "Thinking" dropdown). Empty or "default"
    sends nothing, so the model uses its own default. Unless timeout_s is given, the request
    timeout follows the level (REASONING_TIMEOUTS), because thinking models are slow on chess.
    """
    key, url, default_model = _resolve_provider(provider, base_url)

    effort = (reasoning_effort or "").strip().lower() or "default"
    if effort not in REASONING_EFFORTS:
        raise EngineError(f"Unknown thinking level {reasoning_effort!r} (choose {', '.join(REASONING_EFFORTS)}).")
    if effort != "default":
        kwargs["extra_params"] = {**(kwargs.get("extra_params") or {}), "reasoning_effort": effort}
    kwargs.setdefault("timeout_s", REASONING_TIMEOUTS[effort])

    return LLMEngine(api_key, (model or "").strip() or default_model or "", base_url=url, provider=key, **kwargs)
