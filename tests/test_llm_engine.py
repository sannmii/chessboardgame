"""LLM engine tests: no API key and no cost.

- Most tests use a fake client that returns scripted replies / raises scripted errors.
- The integration tests run a fake OpenAI-compatible HTTP server on localhost, so the real
  openai SDK path (base_url, HTTP, JSON parsing, status codes) is exercised too.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import chess
import httpx2
import openai
import pytest

from engines.base import EngineError
from engines.llm_engine import (
    MAX_RATE_LIMITED_TURNS,
    PROVIDERS,
    REASONING_TIMEOUTS,
    LLMEngine,
    MoveHint,
    build_prompt,
    create_llm_engine,
    format_history,
    list_models,
    parse_move,
    split_reason,
)
from engines.random_engine import RandomEngine

_REQ = httpx2.Request("POST", "http://test/v1/chat/completions")
CASTLING_FEN = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"


def _status_error(cls, status: int, message: str = "error", body=None):
    return cls(message, response=httpx2.Response(status, request=_REQ), body=body)


def _completion(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class FakeClient:
    """Mimics client.chat.completions.create; each call consumes the next item of `replies`.
    Items: str (reply text), an exception (raised), or any other object (returned as the response)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return _completion(item) if isinstance(item, str) else item


def make_engine(replies, **kwargs) -> tuple[LLMEngine, FakeClient]:
    client = FakeClient(replies)
    kwargs.setdefault("backoff_s", 0)
    return LLMEngine("unused", "test-model", provider="gpt", client=client, seed=1, **kwargs), client


# --------------------------------------------------------------------------- valid replies


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("MOVE: e2e4", "e2e4"),
        ("e2e4", "e2e4"),
        ("e4", "e2e4"),  # a bare square is fine when it is the whole reply
        ("1. e4", "e2e4"),
        ("MOVE: Nf3", "g1f3"),  # SAN is accepted
        ("MOVE: E2E4", "e2e4"),
        ("**MOVE: `d2d4`**", "d2d4"),  # markdown
        ("**MOVE:** e2e4", "e2e4"),  # bold label
        ("MOVE: 1. e4", "e2e4"),  # move number after the marker
        ("I'll play e2e4 because it controls the center.", "e2e4"),
        ("I play Nf3 to develop.", "g1f3"),
    ],
)
def test_valid_replies_are_accepted(reply, expected):
    engine, client = make_engine([reply])
    board = chess.Board()
    fen_before = board.fen()

    assert engine.get_move(board) == expected
    assert board.fen() == fen_before  # board is not modified
    assert engine.last_stats.api_calls == 1
    assert engine.last_stats.fallback_used is False
    assert len(client.calls) == 1


def test_promotion_without_piece_letter_becomes_queen():
    board = chess.Board("8/4P3/8/8/8/8/k7/4K3 w - - 0 1")
    engine, _ = make_engine(["MOVE: e7e8"])
    assert engine.get_move(board) == "e7e8q"


@pytest.mark.parametrize("reply", ["MOVE: O-O", "MOVE: 0-0", "MOVE: e1g1", "MOVE: e1h1"])
def test_castling_notations_return_standard_uci(reply):
    engine, _ = make_engine([reply])
    assert engine.get_move(chess.Board(CASTLING_FEN)) == "e1g1"


# --------------------------------------------------------------------------- rejected replies


@pytest.mark.parametrize(
    "reply",
    [
        "e4 or d4",  # two moves
        "Knight to f3.",  # bare square in prose must not become the pawn move f2f3
        "I will develop my bishop to c4",
        "MOVE: --",  # null move
        "MOVE: 0000",
        "MOVE: e2e2",  # same square: used to crash
        "I keep e4e4 in mind",
        "MOVE: e2e4\nAlternative move: d2d4",  # two different markers
    ],
)
def test_bad_replies_are_rejected_without_crashing(reply):
    move, reason = parse_move(reply, chess.Board())
    assert move is None and reason


def test_marker_needs_word_boundary():
    # "Remove:" is not a MOVE marker, so the reply is scanned and the single UCI move is found
    move, _ = parse_move("Remove: nothing, play e2e4", chess.Board())
    assert move == chess.Move.from_uci("e2e4")


def test_illegal_reply_triggers_retry_with_correction():
    engine, client = make_engine(["MOVE: e2e5", "MOVE: d2d4"])
    assert engine.get_move(chess.Board()) == "d2d4"

    stats = engine.last_stats
    assert stats.api_calls == 2
    assert stats.invalid_replies == ["MOVE: e2e5"]
    second = client.calls[1]["messages"]
    assert second[-2] == {"role": "assistant", "content": "MOVE: e2e5"}
    assert "rejected" in second[-1]["content"] and "e2e4" in second[-1]["content"]


def test_garbage_three_times_falls_back_to_random_legal_move():
    engine, client = make_engine(["hello", "", "MOVE: --"])
    board = chess.Board()
    move = engine.get_move(board)

    assert chess.Move.from_uci(move) in board.legal_moves
    assert engine.last_stats.fallback_used is True
    assert engine.last_stats.api_calls == 3
    assert len(client.calls) == 3


# --------------------------------------------------------------------------- hints for the human player


def test_hint_returns_move_and_reason_without_touching_game_stats():
    engine, client = make_engine(["MOVE: g1f3\nREASON: Develops a knight and controls the center."])
    board = chess.Board()
    hint = engine.suggest_move(board, language="Indonesian")

    assert hint == MoveHint(uci="g1f3", san="Nf3", reason="Develops a knight and controls the center.")
    assert board.move_stack == []
    assert engine.history == [] and engine.last_stats is None  # hints are not AI moves
    assert engine.last_hint_stats.api_calls == 1
    call = client.calls[0]["messages"]
    assert "chess coach" in call[0]["content"]
    assert "explain it in Indonesian" in call[1]["content"]


def test_hint_reason_mentioning_other_moves_does_not_confuse_the_move():
    reply = "**MOVE:** e2e4\n**REASON:** Better than d2d4 here; the move: Nf3 can come later."
    engine, _ = make_engine([reply])
    hint = engine.suggest_move(chess.Board())
    assert hint.uci == "e2e4"
    assert hint.reason.startswith("Better than d2d4 here")


def test_hint_without_reason_line_still_gives_the_move():
    engine, _ = make_engine(["MOVE: d2d4"])
    hint = engine.suggest_move(chess.Board())
    assert hint.uci == "d2d4" and hint.reason == ""


def test_hint_retry_uses_hint_format():
    engine, client = make_engine(["MOVE: e2e5\nREASON: x", "MOVE: e2e4\nREASON: Takes the center."])
    assert engine.suggest_move(chess.Board()).uci == "e2e4"
    assert "REASON:" in client.calls[1]["messages"][-1]["content"]


def test_hint_never_falls_back_to_a_random_move():
    engine, _ = make_engine(["no idea", "", "MOVE: --"])
    assert engine.suggest_move(chess.Board()) is None
    assert engine.last_hint_stats.api_calls == 3


def test_hint_user_facing_error_raises():
    engine, _ = make_engine([_status_error(openai.AuthenticationError, 401)])
    with pytest.raises(EngineError, match="rejected the API key"):
        engine.suggest_move(chess.Board())


def test_split_reason():
    assert split_reason("MOVE: e2e4\nReason = it  is\n good") == ("MOVE: e2e4\n", "it is good")
    assert split_reason("MOVE: e2e4") == ("MOVE: e2e4", "")


# --------------------------------------------------------------------------- response shapes


@pytest.mark.parametrize(
    "response, expected",
    [
        (_completion([{"type": "text", "text": "MOVE: e2e4"}]), "e2e4"),  # content as list of parts
        (SimpleNamespace(choices=[SimpleNamespace(message=None)]), None),  # no message
        (SimpleNamespace(choices=[SimpleNamespace()]), None),  # choice without message attribute
        (SimpleNamespace(choices=[]), None),  # empty choices
    ],
)
def test_unusual_response_shapes_do_not_crash(response, expected):
    engine, _ = make_engine([response, response, response])
    board = chess.Board()
    move = engine.get_move(board)
    if expected:
        assert move == expected
    else:
        assert chess.Move.from_uci(move) in board.legal_moves and engine.last_stats.fallback_used


@pytest.mark.parametrize("response", [SimpleNamespace(text="<html>"), {"error": "x"}, ["x"]])
def test_non_chat_response_raises_clear_error(response):
    engine, _ = make_engine([response])
    with pytest.raises(EngineError, match="Chat Completions format"):
        engine.get_move(chess.Board())


# --------------------------------------------------------------------------- API errors


def test_transient_error_then_success():
    engine, _ = make_engine([openai.APITimeoutError(request=_REQ), "MOVE: e2e4"])
    assert engine.get_move(chess.Board()) == "e2e4"
    assert len(engine.last_stats.transient_errors) == 1


@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(request=_REQ),
        _status_error(openai.RateLimitError, 429, "slow down"),
        _status_error(openai.InternalServerError, 500),
        _status_error(openai.APIStatusError, 408),
    ],
)
def test_persistent_transient_errors_fall_back(error):
    engine, _ = make_engine([error, error, error])
    board = chess.Board()
    move = engine.get_move(board)
    assert chess.Move.from_uci(move) in board.legal_moves
    assert engine.last_stats.fallback_used is True
    assert len(engine.last_stats.transient_errors) == 3


def test_repeated_rate_limited_turns_raise():
    error = _status_error(openai.RateLimitError, 429, "Error code: 429",
                          body=[{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}])
    engine, _ = make_engine([error] * 3 * MAX_RATE_LIMITED_TURNS)
    board = chess.Board()
    for _ in range(MAX_RATE_LIMITED_TURNS - 1):
        engine.get_move(board)  # random fallback, game continues
    with pytest.raises(EngineError, match="rate limit or quota"):
        engine.get_move(board)


def test_rate_limit_counter_resets_after_a_good_turn():
    error = _status_error(openai.RateLimitError, 429)
    replies = [error] * 3 * (MAX_RATE_LIMITED_TURNS - 1) + ["MOVE: e2e4"] + [error] * 3
    engine, _ = make_engine(replies)
    board = chess.Board()
    for _ in range(MAX_RATE_LIMITED_TURNS + 1):
        engine.get_move(board)  # never raises: the good turn reset the counter


@pytest.mark.parametrize(
    "error, text",
    [
        (_status_error(openai.AuthenticationError, 401), "rejected the API key"),
        (_status_error(openai.PermissionDeniedError, 403), "may not use model"),
        (_status_error(openai.NotFoundError, 404), "not found"),
        (_status_error(openai.RateLimitError, 429, body={"code": "insufficient_quota"}), "quota/credit"),
        (_status_error(openai.BadRequestError, 400, "API key not valid. Please pass a valid API key."),
         "rejected the API key"),
        # real Gemini shape (OpenAI-compatible endpoint): list body, generic message
        (_status_error(openai.BadRequestError, 400, "Error code: 400",
                       body=[{"error": {"code": 400, "message": "Please pass a valid API key",
                                        "status": "INVALID_ARGUMENT"}}]),
         "rejected the API key"),
        (_status_error(openai.BadRequestError, 400, "Error code: 400", body={"message": "max_tokens too large"}),
         "max_tokens too large"),
        (_status_error(openai.BadRequestError, 400, "Error code: 400", body="Invalid API key"),
         "rejected the API key"),  # plain-string error body
    ],
)
def test_user_facing_errors_raise_engine_error(error, text):
    engine, client = make_engine([error, "MOVE: e2e4"])
    with pytest.raises(EngineError, match=text):
        engine.get_move(chess.Board())
    assert len(client.calls) == 1  # not retried: the user has to act
    assert engine.last_stats.move is None


def test_no_legal_moves_raises():
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert mated.is_checkmate()
    engine, client = make_engine([])
    with pytest.raises(EngineError):
        engine.get_move(mated)
    assert client.calls == []


# --------------------------------------------------------------------------- prompt & configuration


def test_prompt_contains_fen_history_and_legal_moves():
    board = chess.Board()
    for san in ["e4", "e5", "Nf3"]:
        board.push_san(san)
    assert format_history(board) == "1. e4 e5 2. Nf3"

    prompt = build_prompt(board)
    assert board.fen() in prompt
    assert "You are playing Black" in prompt
    assert "b8c6 (Nc6)" in prompt
    assert "1. e4 e5 2. Nf3" in prompt


def test_system_prompt_model_and_extra_params_are_sent():
    engine, client = make_engine(["MOVE: e2e4"], extra_params={"temperature": 0.2})
    engine.get_move(chess.Board())
    call = client.calls[0]
    assert call["model"] == "test-model"
    assert call["temperature"] == 0.2
    assert call["messages"][0]["role"] == "system"


def test_bad_extra_params_raise_engine_error():
    with pytest.raises(EngineError, match="may not set"):
        make_engine([], extra_params={"model": "x"})
    engine = create_llm_engine("gpt", "fake-key", extra_params={"not_a_real_param": 1})
    with pytest.raises(EngineError, match="Invalid extra parameters"):
        engine.get_move(chess.Board())


def test_summary_aggregates_moves():
    engine, _ = make_engine(["MOVE: e2e4", "nope", "MOVE: d2d4"])
    board = chess.Board()
    board.push_uci(engine.get_move(board))
    board.push_uci("e7e5")
    engine.get_move(board)
    s = engine.summary()
    assert s["moves"] == 2 and s["api_calls"] == 3 and s["invalid_replies"] == 1 and s["fallbacks"] == 0
    assert s["failed"] == 0


def test_summary_counts_failed_turns_separately():
    engine, _ = make_engine([_status_error(openai.AuthenticationError, 401)])
    with pytest.raises(EngineError):
        engine.get_move(chess.Board())
    s = engine.summary()
    assert s["moves"] == 0 and s["failed"] == 1 and "avg_latency_s" not in s


def test_factory_presets_and_validation():
    gemini = create_llm_engine("gemini", "fake-key")
    assert gemini.model == PROVIDERS["gemini"][1]
    assert "generativelanguage.googleapis.com" in str(gemini._client.base_url)

    gpt = create_llm_engine("OpenAI", "fake-key", model="my-model")
    assert gpt.provider == "gpt" and gpt.model == "my-model"

    custom = create_llm_engine("custom", "k", model="m", base_url="http://localhost:9/v1")
    assert "localhost:9" in str(custom._client.base_url)

    with pytest.raises(EngineError):
        create_llm_engine("custom", "k", model="m")  # base_url required
    with pytest.raises(EngineError):
        create_llm_engine("custom", "k", base_url="http://x/v1")  # model required
    with pytest.raises(EngineError):
        create_llm_engine("gpt", "   ")  # empty key
    with pytest.raises(ValueError):
        create_llm_engine("claude-web", "k")


@pytest.mark.parametrize("effort, sent, timeout", [
    (None, None, REASONING_TIMEOUTS["default"]),
    ("", None, REASONING_TIMEOUTS["default"]),
    ("default", None, REASONING_TIMEOUTS["default"]),
    ("none", "none", 20.0),
    ("HIGH", "high", REASONING_TIMEOUTS["high"]),
])
def test_reasoning_effort_sets_param_and_timeout(effort, sent, timeout):
    engine = create_llm_engine("custom", "k", model="m", base_url="http://localhost:9/v1", reasoning_effort=effort,
                               extra_params={"temperature": 0.1})
    assert engine.extra_params.get("reasoning_effort") == sent
    assert engine.extra_params["temperature"] == 0.1  # other extra params are kept
    assert engine.timeout_s == timeout


def test_explicit_timeout_wins_and_bad_effort_raises():
    engine = create_llm_engine("gpt", "k", reasoning_effort="high", timeout_s=5)
    assert engine.timeout_s == 5
    with pytest.raises(EngineError, match="Unknown thinking level"):
        create_llm_engine("gpt", "k", reasoning_effort="turbo")


def test_reasoning_effort_reaches_the_server(fake_server):
    with create_llm_engine("custom", "k", model="m", base_url=fake_server["base_url"], reasoning_effort="none") as engine:
        engine.get_move(chess.Board())
        assert fake_server["requests"][0]["body"]["reasoning_effort"] == "none"


@pytest.mark.parametrize("url", ["http://[::1/v1", "ftp://host/v1", "http://host:99999/v1", "host/v1", "https://"])
def test_bad_base_url_raises_engine_error(url):
    with pytest.raises(EngineError, match="Invalid base URL"):
        create_llm_engine("custom", "k", model="m", base_url=url)


def test_api_key_not_stored_on_engine():
    secret = "sk-SUPERSECRET-123"
    engine = create_llm_engine("gpt", secret)
    for name, value in vars(engine).items():
        if name != "_client":
            assert secret not in repr(value)
    assert secret not in repr(engine)


def test_random_engine_returns_legal_move_without_mutating():
    board = chess.Board()
    move = RandomEngine(seed=3).get_move(board)
    assert chess.Move.from_uci(move) in board.legal_moves
    assert board.move_stack == []


# --------------------------------------------------------------------------- integration: fake OpenAI-compatible server


@pytest.fixture
def fake_server():
    """Fake Chat Completions server on localhost. Set state["status"] / state["content"] per test."""
    state = {"status": 200, "content": "MOVE: e2e4", "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802  (GET /v1/models)
            state["requests"].append({"path": self.path, "auth": self.headers.get("Authorization"), "body": None})
            if state["status"] != 200:
                self._send_json(state["status"], {"error": {"message": "Incorrect API key provided"}})
                return
            models = [{"id": i, "object": "model", "created": 0, "owned_by": "x"}
                      for i in ("models/gemini-3.6-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash", "a-model")]
            self._send_json(200, {"object": "list", "data": models})

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            if "raw" in state:  # e.g. an HTML page: base_url points at a website, not an API
                data = state["raw"].encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if state["status"] == 200:
                payload = {
                    "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": state["content"]}}],
                }
            else:
                payload = {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error",
                                     "code": "invalid_api_key"}}
            data = json.dumps(payload).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["base_url"] = f"http://127.0.0.1:{server.server_port}/v1"
    yield state
    server.shutdown()
    server.server_close()


def test_real_sdk_against_openai_compatible_server(fake_server):
    with create_llm_engine("custom", "test-key", model="chess-model", base_url=fake_server["base_url"]) as engine:
        assert engine.get_move(chess.Board()) == "e2e4"

    req = fake_server["requests"][0]
    assert req["path"] == "/v1/chat/completions"
    assert req["auth"] == "Bearer test-key"
    assert req["body"]["model"] == "chess-model"
    assert req["body"]["messages"][0]["role"] == "system"


def test_real_sdk_list_content_parts(fake_server):
    fake_server["content"] = [{"type": "text", "text": "MOVE: d2d4"}]
    with create_llm_engine("custom", "k", model="m", base_url=fake_server["base_url"]) as engine:
        assert engine.get_move(chess.Board()) == "d2d4"


def test_list_models_for_dropdown(fake_server):
    models = list_models("custom", "test-key", base_url=fake_server["base_url"])
    # sorted, de-duplicated, Gemini's "models/" prefix removed
    assert models == ["a-model", "deepseek-v4.1-flash", "gemini-3.6-flash"]
    req = fake_server["requests"][0]
    assert req["path"] == "/v1/models" and req["auth"] == "Bearer test-key"


def test_list_models_wrong_key(fake_server):
    fake_server["status"] = 401
    with pytest.raises(EngineError, match="rejected the API key"):
        list_models("custom", "wrong", base_url=fake_server["base_url"])


def test_list_models_unreachable_and_bad_input():
    with pytest.raises(EngineError, match="Could not load the model list"):
        list_models("custom", "k", base_url="http://127.0.0.1:9/v1", timeout_s=2)
    with pytest.raises(EngineError, match="No API key"):
        list_models("gpt", "")
    with pytest.raises(EngineError, match="Invalid base URL"):
        list_models("custom", "k", base_url="ftp://x/v1")


def test_real_sdk_html_page_gives_clear_error(fake_server):
    fake_server["raw"] = "<html><body>Welcome to my website</body></html>"
    with create_llm_engine("custom", "k", model="m", base_url=fake_server["base_url"]) as engine:
        with pytest.raises(EngineError, match="Chat Completions format"):
            engine.get_move(chess.Board())


def test_real_sdk_wrong_key_gives_clear_error(fake_server):
    fake_server["status"] = 401
    with create_llm_engine("custom", "wrong-key", model="m", base_url=fake_server["base_url"]) as engine:
        with pytest.raises(EngineError, match="rejected the API key"):
            engine.get_move(chess.Board())
        assert len(fake_server["requests"]) == 1
