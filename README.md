# TokenInsight — GPT-2 Inference Engine (C) with Visualization Frontend

A from-scratch GPT-2 forward-pass inference engine written in C, cross-checked
against a NumPy reference implementation, served through a lightweight Python
backend and visualized in the browser (token probabilities, attention heatmaps,
generation timeline).

## Project Structure

```
c_engine/       C implementation of the GPT-2 forward pass
  src/          attention, matmul, layernorm, mlp, transformer, weights, utils
  include/      corresponding headers
  Makefile      build targets: all / run / app / clean

backend/        Lightweight HTTP server (stdlib only, no framework)
  app.py        serves /generate and /step endpoints, plus the static frontend
  inference.py  calls the compiled C engine and the NumPy reference engine
  tokenizer.py  GPT-2 BPE tokenizer (uses tokenizer_assets/vocab.json + merges.txt)

frontend/       UI for exploring generations
  index.html, app.js, style.css   vanilla JS entry point
  src/                            React components (AttentionHeatmap,
                                  ProbabilitiesChart, GenerationTimeline, etc.)

tests/
  compare.py            compares C engine output against the NumPy reference
  numpy_reference/      pure NumPy GPT-2 implementation used as the source of truth
  test_vectors/         sample tokenized inputs for testing

scripts/
  export_weights.py     exports/prepares GPT-2 weights for the C engine
  benchmark.py          performance benchmarking

data/
  sample_inputs.txt     example prompts
```

## How it works

1. A prompt is tokenized using a GPT-2 BPE tokenizer (`backend/tokenizer.py`).
2. The token sequence is passed to the compiled C engine (`c_engine/build/engine`),
   which runs the transformer forward pass (attention, MLP, layernorm) and returns
   the next-token logits, attention weights, and timing info.
3. The same tokens are independently run through a NumPy reference implementation
   (`tests/numpy_reference/gpt2_numpy.py`) so the two outputs can be cross-checked.
4. The backend (`backend/app.py`) exposes this over a simple JSON API and serves
   the frontend, which renders the generated tokens, top-k probabilities, an
   attention heatmap, and a timeline of the generation process.

## Running it

```bash
# 1. Build the C engine
cd c_engine
make

# 2. Provide GPT-2 weights (see scripts/export_weights.py)

# 3. Start the backend (serves the frontend too)
make app
# or: cd backend && PORT=5001 python3 app.py

# 4. Open http://127.0.0.1:5001 in your browser
```

## Notes

- Weights are not included in this repo — export them locally with
  `scripts/export_weights.py` before running.
- `tests/compare.py` is used to validate the C engine's numerical output against
  the NumPy reference implementation.
