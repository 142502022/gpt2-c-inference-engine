from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote
import json
import math
import mimetypes
import os
import time

from inference import call_c_engine, call_python_engine
from tokenizer import encode, decode_token

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "../frontend"))


def softmax(values):
    values = [float(v) for v in values]
    max_value = max(values)
    exps = [math.exp(v - max_value) for v in values]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


def get_top_k(logits, k=5):
    probs = softmax(logits)
    top_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:k]
    return [{"token": int(i), "prob": float(probs[i])} for i in top_indices]


def token_objects(token_ids):
    return [
        {"id": int(token_id), "text": decode_token(int(token_id))}
        for token_id in token_ids
    ]


def attach_attention_tokens(attention, token_ids):
    if not attention:
        return None
    return {
        "seq_len": attention.get("seq_len", len(token_ids)),
        "heads": attention.get("heads", []),
        "tokens": token_objects(token_ids),
    }


def generate_response(data):
    start = time.time()
    text = data.get("text", "")
    tokens = encode(text)[:32]

    return {
        "tokens": token_objects(tokens),
        "timing": {
            "python_time": 0.0,
            "c_time": 0.0,
            "total": round(time.time() - start, 6),
        },
    }


def step_response(data):
    tokens = data.get("tokens", [])
    tokens = [int(t.get("id", t.get("token", 0))) if isinstance(t, dict) else int(t) for t in tokens]

    if not tokens:
        return {"error": "No tokens provided"}, 400

    py_token, py_time, logits = call_python_engine(tokens)
    c_token, c_time, attention = call_c_engine(tokens)

    if py_token != c_token:
        print(f"WARNING: py={py_token} vs c={c_token}")

    top_k = get_top_k(logits, k=5)

    return {
        "next_token": c_token,
        "next_text": decode_token(c_token),
        "top_k": [
            {
                "token": item["token"],
                "text": decode_token(item["token"]),
                "prob": item["prob"],
            }
            for item in top_k
        ],
        "attention": attach_attention_tokens(attention, tokens),
        "timing": {
            "python_time": round(py_time, 6),
            "c_time": round(c_time, 6),
            "total": round(py_time + c_time, 6),
        },
    }


class TokenInsightHandler(BaseHTTPRequestHandler):
    server_version = "TokenInsightHTTP/1.0"

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text, status=500):
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw_body.decode("utf-8") or "{}")

            if self.path == "/generate":
                self.send_json(generate_response(data))
            elif self.path == "/step":
                result = step_response(data)
                if isinstance(result, tuple):
                    payload, status = result
                    self.send_json(payload, status)
                else:
                    self.send_json(result)
            else:
                self.send_json({"error": "Not found"}, 404)
        except Exception as exc:
            self.send_json({"error": str(exc)}, 500)

    def do_GET(self):
        path = unquote(self.path.split("?", 1)[0])
        if path in ("/", "/ui"):
            path = "/index.html"

        rel_path = path.lstrip("/")
        file_path = os.path.abspath(os.path.join(FRONTEND_DIR, rel_path))

        if not file_path.startswith(FRONTEND_DIR) or not os.path.isfile(file_path):
            self.send_text("Not found", 404)
            return

        content_type = mimetypes.guess_type(file_path)[0] or "application/octet-stream"
        with open(file_path, "rb") as file:
            body = file.read()

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    server = ThreadingHTTPServer(("127.0.0.1", port), TokenInsightHandler)
    print(f"TokenInsight running at http://127.0.0.1:{port}")
    print("Press Ctrl+C to stop")
    server.serve_forever()
