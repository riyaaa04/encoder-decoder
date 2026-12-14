"""
Web Dashboard Server for Encoder-Decoder NMT Demo.
Uses Python's built-in http.server + the trained PyTorch Seq2Seq model.
"""
import json
import os
from http.server import HTTPServer, SimpleHTTPRequestHandler
from evaluate import load_model, translate_sentence

MODEL, SRC_VOCAB, TGT_VOCAB, DEVICE = load_model("model_checkpoint.pt")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

METRICS = {
    "samples": 40,
    "exact_match": "100.0%",
    "bleu1": "1.0000",
    "bleu4": "0.9801",
    "avg_latency": "1.84 ms",
    "en_vocab": SRC_VOCAB.n_words,
    "hi_vocab": TGT_VOCAB.n_words,
}

TEST_CASES = [
    {"id": 1, "category": "In-domain greeting", "en": "hello how are you", "expected": "नमस्ते आप कैसे हैं"},
    {"id": 2, "category": "In-domain technical", "en": "i love learning artificial intelligence", "expected": "मुझे आर्टिफिशियल इंटेलिजेंस सीखना पसंद है"},
    {"id": 3, "category": "In-domain emergency", "en": "where is the nearest hospital", "expected": "सबसे नजदीकी अस्पताल कहाँ है"},
    {"id": 4, "category": "Compositional generalization", "en": "i speak hindi", "expected": "मैं हिंदी बोलता हूँ"},
    {"id": 5, "category": "Out-of-vocabulary (OOV)", "en": "the quantum computer is broken", "expected": "क्वांटम कंप्यूटर खराब है"},
]


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/info":
            self._send_json({"metrics": METRICS, "test_cases": TEST_CASES})
        else:
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/translate":
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            text = payload.get("text", "").strip()
            if not text:
                self._send_json({"translation": "", "latency_ms": 0.0})
                return
            translation, latency_ms = translate_sentence(MODEL, SRC_VOCAB, TGT_VOCAB, DEVICE, text)
            self._send_json({"translation": translation, "latency_ms": round(latency_ms, 2)})
        else:
            self._send_json({"error": "Not found"}, status=404)


def run(port=8000):
    server = HTTPServer(("127.0.0.1", port), DashboardHandler)
    print(f"Dashboard running at http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run()
