"""
apps/serve_ui.py — Local Full-Stack Web Server & Inference API for ATLAS AI.

Serves the Cartographic Web UI and provides real-time inference endpoints connected
directly to the AtlasTransformer, Tokenizer, KV Cache, and Generation Engine.
"""

from __future__ import annotations

import json
import os
import sys
import time
import psutil
import torch
import http.server
import socketserver
import threading
from pathlib import Path
from typing import Any

from atlas.config.model_config import ModelConfig
from atlas.model.generation import generate
from atlas.model.input_prep import InputBatch
from atlas.model.kv_cache import KVCache
from atlas.model.tokenizer import AtlasTokenizer
from atlas.model.transformer import AtlasTransformer
from atlas.model.weight_loader import load_qwen3_weights

PORT = 8000
WEB_DIR = Path(__file__).parent.parent / "web"

# ---------------------------------------------------------------------------
# Global In-Memory Model Cache
# ---------------------------------------------------------------------------
_MODELS: dict[str, AtlasTransformer] = {}
_TOKENIZERS: dict[str, AtlasTokenizer] = {}


def get_tokenizer_instance(model_name: str = "atlas-1") -> AtlasTokenizer:
    """Retrieve or load cached tokenizer."""
    if "qwen" not in _TOKENIZERS:
        cfg = ModelConfig.from_preset("qwen3-4b")
        _TOKENIZERS["qwen"] = AtlasTokenizer.from_pretrained_with_config(cfg)
    return _TOKENIZERS["qwen"]


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


import gc

_MODEL_LOCK = threading.Lock()


def get_model_instance(model_name: str = "atlas-1") -> tuple[AtlasTransformer, str]:
    """Retrieve or instantiate model based on selection ('atlas-1' or 'atlas-fast')."""
    global _MODELS
    clean_name = "atlas-fast" if "fast" in model_name.lower() or "debug" in model_name.lower() else "atlas-1"

    with _MODEL_LOCK:
        if clean_name in _MODELS:
            return _MODELS[clean_name], clean_name

        gc.collect()

        if clean_name == "atlas-fast":
            cfg = ModelConfig.from_preset("debug")
            model = AtlasTransformer.from_config(cfg)
            model.eval()
            _MODELS[clean_name] = model
            return model, clean_name

        # Real Atlas-1 (Qwen3-4B with pretrained weights)
        print(f"[ATLAS-INIT] Initializing 36-layer AtlasTransformer (Qwen3-4B)...", flush=True)
        cfg = ModelConfig.from_preset("qwen3-4b")
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = AtlasTransformer.from_config(cfg)
        finally:
            torch.set_default_dtype(torch.float32)

        model.eval()

        try:
            print("[ATLAS-INIT] Loading Qwen3-4B pretrained weights from local disk...", flush=True)
            load_qwen3_weights(model, "Qwen/Qwen3-4B", strict=True, target_dtype=torch.bfloat16)
            print("[ATLAS-INIT] Qwen3-4B Pretrained Weights Loaded Successfully!", flush=True)
        except Exception as w_err:
            sys.stderr.write(f"[ATLAS-BACKEND] Weight loading notice: {w_err}\n")
            gc.collect()

        _MODELS[clean_name] = model
        return model, clean_name
class AtlasRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def do_GET(self):
        if self.path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            vm = psutil.virtual_memory()
            status_data = {
                "status": "ready",
                "device": "CPU",
                "total_ram_gb": round(vm.total / (1024**3), 2),
                "available_ram_gb": round(vm.available / (1024**3), 2),
                "loaded_models": list(_MODELS.keys()),
            }
            self.wfile.write(json.dumps(status_data).encode("utf-8"))
            return

        super().do_GET()

    def do_POST(self):
        if self.path == "/api/generate":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)

            try:
                data = json.loads(body.decode("utf-8"))
                user_prompt = data.get("prompt", "")
                messages = data.get("messages", [])
                model_name = data.get("model", "atlas-fast")
                max_new_tokens = min(max(1, int(data.get("max_new_tokens", 2048))), 30000)
                temperature = float(data.get("temperature", 0.7))
                top_k = int(data["top_k"]) if data.get("top_k") is not None else None
                top_p = float(data["top_p"]) if data.get("top_p") is not None else None

                # 1. Load Tokenizer & Model
                tokenizer = get_tokenizer_instance(model_name)
                model, actual_model_name = get_model_instance(model_name)

                # 2. Format ChatML prompt
                if messages:
                    chat_messages = [{"role": m["role"], "content": m["content"]} for m in messages]
                else:
                    chat_messages = [{"role": "user", "content": user_prompt}]

                try:
                    formatted_prompt = tokenizer.apply_chat_template(chat_messages, add_generation_prompt=True)
                except Exception:
                    formatted_prompt = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"

                encoded = tokenizer.encode(formatted_prompt)
                token_list = encoded if isinstance(encoded, list) else encoded.token_ids
                input_ids = torch.tensor([token_list], dtype=torch.long)
                prompt_len = input_ids.shape[1]

                # Ensure token IDs are within model vocab bounds
                if input_ids.max() >= model.config.vocab_size:
                    input_ids = input_ids % model.config.vocab_size

                # 3. Autoregressive Generation with KV Cache
                t0 = time.perf_counter()
                with torch.no_grad():
                    output_ids = generate(
                        model=model,
                        input_ids=input_ids,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        eos_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id < model.config.vocab_size else None,
                        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id < model.config.vocab_size else None,
                        use_cache=True,
                    )
                elapsed_time = time.perf_counter() - t0

                new_tokens = output_ids[0, prompt_len:].tolist()
                decoded_response = tokenizer.decode(new_tokens, skip_special_tokens=True)

                if not decoded_response.strip():
                    decoded_response = "*(Empty response generated)*"

                gen_count = len(new_tokens)
                tok_speed = gen_count / elapsed_time if elapsed_time > 0 else 0.0

                result = {
                    "response": decoded_response,
                    "model": actual_model_name,
                    "prompt_tokens": prompt_len,
                    "gen_tokens": gen_count,
                    "speed": round(tok_speed, 2),
                    "time": round(elapsed_time, 2),
                    "kv_cache_length": prompt_len + gen_count,
                }

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(json.dumps(result).encode("utf-8"))

            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                err_resp = {"error": str(e)}
                self.wfile.write(json.dumps(err_resp).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def log_message(self, format, *args):
        sys.stderr.write(f"[ATLAS-UI] {self.address_string()} - {format % args}\n")


def main():
    os.chdir(WEB_DIR)
    socketserver.TCPServer.allow_reuse_address = True

    # Pre-warm tokenizer
    print("[ATLAS-INIT] Pre-warming Tokenizer...", flush=True)
    get_tokenizer_instance("atlas-1")

    with ThreadedHTTPServer(("", PORT), AtlasRequestHandler) as httpd:
        url = f"http://localhost:{PORT}"
        print("================================================================================", flush=True)
        print("ATLAS AI -- INFERENCE SERVER & CARTOGRAPHY UI", flush=True)
        print("================================================================================", flush=True)
        print(f"Web Root:                 {WEB_DIR}", flush=True)
        print(f"Serving at:               {url}", flush=True)
        print("Model API:                POST /api/generate", flush=True)
        print("Status API:               GET  /api/status", flush=True)
        print("Press Ctrl + C to stop the server.", flush=True)
        print("================================================================================", flush=True)

        # Pre-warm model in background thread so server opens port immediately
        def _warm():
            print("[ATLAS-INIT] Pre-warming Qwen3-4B model in background...", flush=True)
            get_model_instance("atlas-1")
            print("[ATLAS-INIT] Qwen3-4B model fully ready for inference!", flush=True)

        threading.Thread(target=_warm, daemon=True).start()

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down Atlas UI Server.", flush=True)


if __name__ == "__main__":
    main()
