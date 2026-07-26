import numpy as np
import json
import sys
import time

# ── Constants ────────────────────────────────────────────────
VOCAB_SIZE  = 50257
D_MODEL     = 768
N_LAYERS    = 12
D_FF        = 3072
MAX_SEQ_LEN = 1024
N_HEADS     = 12


# ── Binary loader ────────────────────────────────────────────
def load_bin(path, shape):
    arr = np.fromfile(path, dtype=np.float32)
    return arr.reshape(shape)


# ── Weight loader ────────────────────────────────────────────
def load_weights(wdir):
    w = {}
    w["wte"]   = load_bin(f"{wdir}/wte.bin",   (VOCAB_SIZE, D_MODEL))
    w["wpe"]   = load_bin(f"{wdir}/wpe.bin",   (MAX_SEQ_LEN, D_MODEL))
    w["lnf_w"] = load_bin(f"{wdir}/lnf_w.bin", (D_MODEL,))
    w["lnf_b"] = load_bin(f"{wdir}/lnf_b.bin", (D_MODEL,))

    w["layers"] = []
    for i in range(N_LAYERS):
        p = f"{wdir}/layer_{i}"
        layer = {
            "ln1_w": load_bin(f"{p}_ln1_w.bin", (D_MODEL,)),
            "ln1_b": load_bin(f"{p}_ln1_b.bin", (D_MODEL,)),
            "ln2_w": load_bin(f"{p}_ln2_w.bin", (D_MODEL,)),
            "ln2_b": load_bin(f"{p}_ln2_b.bin", (D_MODEL,)),
            "Wqkv":  load_bin(f"{p}_Wqkv.bin",  (D_MODEL, 3 * D_MODEL)),
            "bqkv":  load_bin(f"{p}_bqkv.bin",  (3 * D_MODEL,)),
            "Wo":    load_bin(f"{p}_Wo.bin",     (D_MODEL, D_MODEL)),
            "bo":    load_bin(f"{p}_bo.bin",     (D_MODEL,)),
            "W1":    load_bin(f"{p}_W1.bin",     (D_MODEL, D_FF)),
            "b1":    load_bin(f"{p}_b1.bin",     (D_FF,)),
            "W2":    load_bin(f"{p}_W2.bin",     (D_FF, D_MODEL)),
            "b2":    load_bin(f"{p}_b2.bin",     (D_MODEL,)),
        }
        w["layers"].append(layer)
    return w


# ── Token file loader ────────────────────────────────────────
def load_tokens(path):
    with open(path, "r") as f:
        content = f.read().strip()
    clean = []
    for t in content.split():
        if t.startswith("{"):
            raise ValueError(f"tokens.txt contains dict-like data: {t}")
        clean.append(int(t))
    return clean


# ── LayerNorm ────────────────────────────────────────────────
def layernorm(x, w, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var  = x.var(axis=-1,  keepdims=True)
    return w * (x - mean) / np.sqrt(var + eps) + b


# ── GELU ─────────────────────────────────────────────────────
def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


# ── Attention ────────────────────────────────────────────────
def attention(X, layer):
    T, C = X.shape
    dh   = C // N_HEADS

    # QKV projection
    QKV = X @ layer["Wqkv"] + layer["bqkv"]          # (T, 3C)
    Q, K, V = np.split(QKV, 3, axis=-1)               # each (T, C)

    # Reshape into heads: (n_heads, T, dh)
    Q = Q.reshape(T, N_HEADS, dh).transpose(1, 0, 2)
    K = K.reshape(T, N_HEADS, dh).transpose(1, 0, 2)
    V = V.reshape(T, N_HEADS, dh).transpose(1, 0, 2)

    # Scaled dot-product attention
    scale  = 1.0 / np.sqrt(dh)
    scores = Q @ K.transpose(0, 2, 1) * scale         # (n_heads, T, T)

    # Causal mask
    mask   = np.triu(np.full((T, T), -1e10), k=1)
    scores = scores + mask

    # Softmax
    scores = scores - scores.max(axis=-1, keepdims=True)
    scores = np.exp(scores)
    scores = scores / scores.sum(axis=-1, keepdims=True)

    # Z = A @ V → (n_heads, T, dh)
    Z = scores @ V

    # Merge heads → (T, C)
    Z = Z.transpose(1, 0, 2).reshape(T, C)

    # Output projection
    return Z @ layer["Wo"] + layer["bo"]


# ── MLP ──────────────────────────────────────────────────────
def mlp(X, layer):
    H = gelu(X @ layer["W1"] + layer["b1"])
    return H @ layer["W2"] + layer["b2"]


# ── Full forward pass ────────────────────────────────────────
def forward(w, tokens):
    """
    w      : weights dict
    tokens : list[int], length T
    returns: logits (VOCAB_SIZE,) for the last position
    """
    T = len(tokens)

    tok_ids = np.array(tokens, dtype=np.int32)
    pos_ids = np.arange(T, dtype=np.int32)
    X = (w["wte"][tok_ids] + w["wpe"][pos_ids]).astype(np.float32)

    for layer in w["layers"]:
        X1 = layernorm(X,  layer["ln1_w"], layer["ln1_b"])
        X  = X + attention(X1, layer)
        X2 = layernorm(X,  layer["ln2_w"], layer["ln2_b"])
        X  = X + mlp(X2, layer)

    X = layernorm(X, w["lnf_w"], w["lnf_b"])

    logits_all = X @ w["wte"].T                        # (T, VOCAB_SIZE)
    return logits_all[-1]                              # (VOCAB_SIZE,)


# ── Entry point ──────────────────────────────────────────────
def main():
    if len(sys.argv) < 3:
        print(json.dumps({"error": "Usage: gpt2_numpy.py <weights_dir> <tokens_file>"}))
        sys.exit(1)

    weights_dir = sys.argv[1]
    tokens_file = sys.argv[2]

    start = time.time()                               

    w      = load_weights(weights_dir)
    tokens = load_tokens(tokens_file)

    
    tokens = [int(t["id"]) if isinstance(t, dict) else int(t) for t in tokens]

    print("TOKENS DEBUG:", tokens[:10], file=sys.stderr)
    logits     = forward(w, tokens)                   
    next_token = int(np.argmax(logits))               

    end = time.time()

    print(json.dumps({
        "next_token":  next_token,
        "python_time": float(end - start),
        "logits":      logits.tolist()
    }))


if __name__ == "__main__":
    main()