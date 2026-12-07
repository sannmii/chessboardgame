# AI engines: shared contract

Every engine (LLM, Stockfish, custom model, random) follows `engines/base.py`:

```python
move_uci = engine.get_move(board)   # board: chess.Board, returns e.g. "e2e4" (always legal)
board.push_uci(move_uci)            # the core plays the move; engines never modify the board
engine.close()                      # when the game is over
```

Problems the user has to see are raised as `EngineError`. The UI only needs to catch this one
error type and show `str(e)`.

## LLM engine: `engines/llm_engine.py`

Everything goes through **OpenAI-compatible Chat Completions**.

| provider | Endpoint | Default model | Required in the UI |
|---|---|---|---|
| `gpt` | Official OpenAI API | `gpt-5.4-mini` | API key |
| `gemini` | Google's OpenAI-compatible endpoint | `gemini-3.6-flash` | API key |
| `custom` | Any endpoint | (none) | API key, base URL, model name |

### Lobby flow (picking the model)

1. `.env` holds only keys and URLs (`LLM_API_KEY`, `LLM_BASE_URL`, ...). There is no need to write the model name there.
2. Lobby dropdown **Opponent**: `Stockfish` / `Custom AI` / `LLM (OpenAI-compatible)`.
3. When LLM is chosen, fill the **Model** dropdown from the endpoint with `list_models(...)`. It reads
   `GET /v1/models` and returns every model the key can use, so new models show up without code changes.
4. The player picks the model and the **Thinking** level, then presses Start.

```python
import os
from engines.base import EngineError
from engines.llm_engine import REASONING_EFFORTS, create_llm_engine, list_models

def load_models(provider, api_key, base_url):          # e.g. a "🔄 Load models" button
    try:
        models = list_models(provider, api_key or os.getenv("LLM_API_KEY", ""), base_url or os.getenv("LLM_BASE_URL"))
    except EngineError as e:
        gr.Warning(str(e)); return gr.update()
    return gr.update(choices=models, value=models[0] if models else None)

model = gr.Dropdown(label="Model", allow_custom_value=True)   # custom value: the user can still type a name
thinking = gr.Dropdown(list(REASONING_EFFORTS), value="none", label="AI thinking level")
```

### Using it from the Gradio UI

```python
from engines.base import EngineError
from engines.llm_engine import create_llm_engine

# when "Start" is pressed in the lobby
try:
    engine = create_llm_engine(provider, api_key, model=model or None, base_url=base_url or None,
                               reasoning_effort=thinking_level)   # see "Thinking" below
except EngineError as e:
    gr.Warning(str(e))          # e.g. "No API key given for gemini."

# on the AI's turn
try:
    uci = engine.get_move(board)
except EngineError as e:        # wrong key, no credit, unknown model, repeated rate limits
    gr.Warning(str(e)); return
board.push_uci(uci)
if engine.last_stats.fallback_used:
    gr.Info("The AI did not give a valid move, a random move was played.")
```

### "Thinking" setting in the lobby

Thinking/reasoning models write a long chain of thought before every chess move. Measured with
`deepseek-v4.1-flash` on one move:

| Thinking level | Time per move | Play strength |
|---|---|---|
| `none` | ~0.4–1.5 s | weaker (can hang pieces) |
| `low` | ~22 s | better |
| `default` (model's own, thinking on) | ~49 s | best, too slow for a live game |

Add a dropdown in the lobby and pass its value to the factory. The request timeout follows the level
automatically.

```python
from engines.llm_engine import REASONING_EFFORTS, create_llm_engine

thinking = gr.Dropdown(list(REASONING_EFFORTS), value="none", label="AI thinking level")
...
engine = create_llm_engine(provider, api_key, model=model, base_url=base_url, reasoning_effort=thinking_value)
```

If a model does not support `reasoning_effort`, the endpoint answers with an error that is raised
as `EngineError`. Choose `default` for that model; `default` sends nothing.

### Notes

- With thinking `none`, one move takes about 1–2 s. With thinking on it takes much longer. Show "AI is thinking…".
- LLM calls only wait on the network, so their Gradio event can safely use a high `concurrency_limit`.
- Pass the API key from the UI straight to `create_llm_engine`. Never save it to a file or write it to a log.

### Move hints for the human player

A "💡 Hint" button gives the human player a suggested move plus a short explanation. The explanation
can be in any language.

```python
import chess, chess.svg

# separate engine for hints; "low" thinking: ~10 s, much more reliable than "none"
hint_engine = create_llm_engine(provider, api_key, model=model, base_url=base_url, reasoning_effort="low")

def on_hint(board):
    try:
        hint = hint_engine.suggest_move(board, language="Indonesian")
    except EngineError as e:
        gr.Warning(str(e)); return gr.update(), ""
    if hint is None:                      # the model gave no valid move this time
        return gr.update(), "No hint right now, try again."
    arrow = chess.svg.Arrow(chess.parse_square(hint.uci[:2]), chess.parse_square(hint.uci[2:4]))
    return chess.svg.board(board, arrows=[arrow]), f"💡 {hint.san}: {hint.reason}"
```

- `suggest_move` returns `MoveHint(uci, san, reason)` or `None`. It never plays a move and never
  suggests a random move.
- Hints are not counted in `history` / `summary()`. Their stats are in `engine.last_hint_stats`.
- Quality depends on the thinking level. Measured on the same position with `deepseek-v4.1-flash`:
  with `none` (~1 s) the model suggested Qxh5, which loses the queen to Rxh5. With `low` (~11 s) it
  found dxc5, which wins a knight. Use `low` or higher for hints.

### Stats for QA

- `engine.last_stats` records one turn: `latency_s`, `api_calls`, `invalid_replies`, `transient_errors`, `fallback_used`.
- `engine.summary()` totals every turn: `moves`, `failed`, `avg_latency_s`, `api_calls`, `fallbacks`, and so on.

### Trying it without the UI

```bash
cp .env.example .env              # fill in GEMINI_API_KEY / OPENAI_API_KEY
python scripts/llm_vs_random.py --provider gemini --max-plies 40
python -m pytest                  # tests: no API key, no cost
```
