# Chess Board Game: modular chess with AI opponents

A Python + Gradio chess game with three modes and interchangeable AI engines.

- **Modes:** Player vs Player, Player vs AI, AI vs AI
- **Engines:** LLM (GPT / Gemini / any OpenAI-compatible endpoint), Stockfish, and a custom model trained by the team

Every engine follows one contract (`engines/base.py`): `get_move(board) -> "e2e4"`.
The UI and the core never need to know which engine is playing. See [`engines/README.md`](engines/README.md).

## Project layout

```
app.py                      # Gradio UI: lobby, board, move log          (task 1)
core/                       # game state, turns, game-over detection     (task 1)
engines/
  base.py                   # shared Engine contract + EngineError
  random_engine.py          # random-move bot (tests / baseline)
  llm_engine.py             # GPT / Gemini / OpenAI-compatible LLMs      (task 2) ✅
  custom_ai.py              # team-trained model                         (task 3)
  stockfish_engine.py       # Stockfish over UCI                         (task 4)
training/                   # dataset prep + training scripts, run on Colab (task 3)
scripts/llm_vs_random.py    # try the LLM engine without the UI
tests/                      # pytest, no API keys needed
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env              # put API keys here; .env is never committed
python -m pytest
```

## Team rules

- Work on your own branch, e.g. `robin/llm-engine`, and merge into `main` through a pull request.
- Never commit API keys, `.env`, datasets or Stockfish binaries (see `.gitignore`).
- Large datasets and model files go on the shared Google Drive. Code and small models go here.
