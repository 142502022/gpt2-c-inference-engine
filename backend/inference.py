import subprocess
import json
import os

# ── Paths ────────────────────────────────────────────────────
ENGINE_PATH  = os.path.join(os.path.dirname(__file__), "../c_engine/build/engine")
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "../weights")
TOKENS_FILE  = os.path.join(os.path.dirname(__file__), "tokens.txt")
NUMPY_SCRIPT = os.path.join(os.path.dirname(__file__), "../tests/numpy_reference/gpt2_numpy.py")


# ── Normalise tokens ─────────────────────────────────────────
def normalize_tokens(tokens):
    clean = []
    for t in tokens:
        if isinstance(t, dict):
            clean.append(int(t.get("id", t.get("token", 0))))
        else:
            clean.append(int(t))
    return clean


# ── Write tokens to file ─────────────────────────────────────
def write_tokens(tokens):
    tokens = normalize_tokens(tokens)
    with open(TOKENS_FILE, "w") as f:
        f.write(" ".join(map(str, tokens)))


# ── C engine ─────────────────────────────────────────────────
def call_c_engine(tokens):
    tokens = normalize_tokens(tokens)
    write_tokens(tokens)

    cmd = [ENGINE_PATH, WEIGHTS_PATH, TOKENS_FILE, "4"]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        raise RuntimeError("C engine timeout")

    if proc.returncode != 0:
        raise RuntimeError(f"C engine failed:\n{proc.stderr}")

    lines = proc.stdout.strip().splitlines()
    if len(lines) < 2:
        raise RuntimeError(f"Unexpected C output:\n{proc.stdout}")

    try:
        next_token = int(lines[0])
    except ValueError:
        raise RuntimeError(f"Invalid token line: {lines[0]}")

    c_time = None
    attn_heads = 0
    attn_t = 0
    attn_rows = {}
    for line in lines:
        if line.startswith("C_TIME:"):
            try:
                c_time = float(line.split(":", 1)[1])
            except ValueError:
                pass
        elif line.startswith("ATTN_HEADS:"):
            try:
                attn_heads = int(line.split(":", 1)[1])
            except ValueError:
                pass
        elif line.startswith("ATTN_T:"):
            try:
                attn_t = int(line.split(":", 1)[1])
            except ValueError:
                pass
        elif line.startswith("ATTN_HEAD:"):
            try:
                prefix, values = line.split(":", 1)
                parts = values.split()
                head_idx = int(parts[0])
                flat = [float(v) for v in parts[1:]]
                attn_rows[head_idx] = flat
            except (ValueError, IndexError):
                pass

    if c_time is None:
        raise RuntimeError(f"C_TIME not found in:\n{proc.stdout}")

    attention = None
    if attn_heads > 0 and attn_t > 0:
        heads = []
        for h in range(attn_heads):
            flat = attn_rows.get(h, [])
            if len(flat) == attn_t * attn_t:
                heads.append([
                    flat[r * attn_t:(r + 1) * attn_t]
                    for r in range(attn_t)
                ])
        if heads:
            attention = {"heads": heads, "seq_len": attn_t}

    return next_token, c_time, attention


# ── Python (NumPy) engine ────────────────────────────────────
def call_python_engine(tokens):
    tokens = normalize_tokens(tokens)
    write_tokens(tokens)

    cmd = ["python3", NUMPY_SCRIPT, WEIGHTS_PATH, TOKENS_FILE]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    if proc.returncode != 0:
        raise RuntimeError(f"Python engine failed:\n{proc.stderr}")

    output = proc.stdout.strip()

    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        raise RuntimeError(f"Invalid JSON from Python engine:\n{output}")

    next_token = data.get("next_token")
    py_time    = data.get("python_time")
    logits     = data.get("logits")

    if next_token is None or py_time is None or logits is None:
        raise RuntimeError(f"Missing fields in Python output: {data}")

    return int(next_token), float(py_time), logits
