#!/usr/bin/env python3
"""H3 Studio — servidor Python (GPU / Kaggle / Colab / Local).

Serve a interface React compilada em ../dist (quando disponível) + API completa do MiniMax-H3.

    python python/server.py              # http://127.0.0.1:7860
    H3_ENGINE=demo python python/server.py
"""
import base64
import hmac
import json
import math
import mimetypes
import os
import queue
import re
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import engine as engine_mod

TOKEN = os.environ.get("H3_TOKEN", "")
CORS_ORIGIN = os.environ.get("H3_CORS_ORIGIN", "*")

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
DIST = REPO_ROOT / "dist"
OUT = Path(os.environ.get("H3_OUTPUT_DIR") or (ROOT / "outputs")).resolve()
UP = Path(os.environ.get("H3_INPUT_DIR") or (ROOT / "uploads")).resolve()
STATIC = ROOT / "static"
HISTORY = OUT / "history.json"
PREFS = OUT / "preferences.json"
MAX_BODY = 1024 * 1024 * 1024  # 1 GB

OUT.mkdir(parents=True, exist_ok=True)
UP.mkdir(parents=True, exist_ok=True)

ENGINE = engine_mod.make_engine()
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
QUEUE: "queue.Queue[str]" = queue.Queue()


def load_history():
    try:
        return json.loads(HISTORY.read_text("utf-8"))
    except Exception:
        return []


HIST = load_history()


def save_history():
    HISTORY.write_text(json.dumps(HIST, ensure_ascii=False, indent=1), "utf-8")


def load_preferences():
    try:
        data = json.loads(PREFS.read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


PREFS_DATA = load_preferences()


def save_preferences():
    PREFS.write_text(json.dumps(PREFS_DATA, ensure_ascii=False, indent=1), "utf-8")


def save_upload(data_url: str, name: str, job_id: str) -> str:
    m = re.match(r"data:([^;,]+)?(;base64)?,(.*)$", data_url, re.S)
    if not m:
        raise ValueError("arquivo inválido")
    raw = base64.b64decode(m.group(3))
    ext = Path(name or "").suffix.lower() or (mimetypes.guess_extension(m.group(1) or "") or ".bin")
    ext = re.sub(r"[^.a-z0-9]", "", ext)[:8] or ".bin"
    path = UP / f"{job_id}_{uuid.uuid4().hex[:6]}{ext}"
    path.write_bytes(raw)
    return str(path)


def kind_of(name: str, mime: str) -> str:
    n = (name or "").lower()
    if (mime or "").startswith("video") or n.endswith((".mp4", ".mov", ".webm", ".mkv")):
        return "video"
    if (mime or "").startswith("audio") or n.endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg")):
        return "audio"
    return "image"


def worker():
    while True:
        jid = QUEUE.get()
        job = JOBS.get(jid)
        if not job or job.get("status") == "cancelled":
            continue
        job["status"], job["started"] = "running", time.time()

        def progress(frac, msg):
            job["progress"], job["message"] = round(float(frac), 3), msg

        try:
            res = ENGINE.run(job, OUT, progress)
            finished = time.time()
            entry = {
                "id": jid,
                "created": job["created"],
                "took": round(finished - job["started"], 1),
                "params": job["params"],
                **res,
            }
            with LOCK:
                HIST.insert(0, entry)
                save_history()
            job.update(status="done", progress=1.0, message="pronto", result=res, finished=finished)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job.update(status="error", error=f"{type(e).__name__}: {e}", finished=time.time())


threading.Thread(target=worker, daemon=True).start()


def public(job):
    keys = ("id", "status", "progress", "message", "error", "result", "created", "started", "finished", "params")
    out = {k: job.get(k) for k in keys}
    out["queue_position"] = None
    if job["status"] == "queued":
        waiting = [j for j in list(JOBS.values()) if j["status"] == "queued"]
        waiting.sort(key=lambda j: j["created"])
        out["queue_position"] = next((index for index, item in enumerate(waiting, 1) if item["id"] == job["id"]), None)
    return out


def public_jobs():
    items = list(JOBS.values())
    running = [j for j in items if j["status"] == "running"]
    queued = sorted((j for j in items if j["status"] == "queued"), key=lambda j: j["created"])
    finished = sorted(
        (j for j in items if j["status"] in ("done", "error", "cancelled")),
        key=lambda j: j.get("finished") or j.get("created") or 0,
        reverse=True,
    )[:40]
    return [public(j) for j in (running + queued + finished)]


def number(data, name, minimum, maximum, *, integer=False, default=None):
    value = data.get(name)
    if value is None:
        return default
    if (type(value) not in (int, float) or not minimum <= value <= maximum
            or not math.isfinite(value) or (integer and int(value) != value)):
        raise ValueError(f"{name} deve estar entre {minimum} e {maximum}.")
    return int(value) if integer else value


def generation_options(data, mode):
    samples = number(data, "samples", 1, 4, integer=True, default=1)
    steps = number(data, "steps", 1, 150, integer=True)
    guidance = number(data, "guidance", 0, 30)
    if ENGINE.name == "h3" and mode != "image" and guidance not in (None, 1):
        raise ValueError("O vídeo H3 é destilado e usa CFG fixo em 1.")
    if data.get("sampler") not in (None, "euler", "res_multistep", "h3-euler"):
        raise ValueError("Sampler incompatível com H3.")
    loras = data.get("loras", [])
    if not loras and data.get("lora"):
        loras = [{"source": data["lora"], "scale": data.get("lora_scale")}]
    if not isinstance(loras, list) or len(loras) > 4:
        raise ValueError("Use até quatro LoRAs por geração.")
    validated_loras = []
    for lora in loras:
        if not isinstance(lora, dict) or not isinstance(lora.get("source"), str) or not 1 <= len(lora["source"]) <= 512:
            raise ValueError("Informe um arquivo LoRA válido.")
        validated_loras.append({"source": lora["source"].strip(), "scale": number(lora, "scale", 0, 2, default=1)})
    if validated_loras and (ENGINE.name != "h3" or mode == "image"):
        raise ValueError("LoRAs H3 estão disponíveis somente nos modos de vídeo do motor H3.")
    model = data.get("model")
    if model is not None and not isinstance(model, str):
        raise ValueError("Checkpoint inválido.")
    if ENGINE.name == "h3" and mode != "image":
        catalog = ENGINE.catalog()
        model = model or catalog["defaultModel"]
        if model and not any(item["id"] == model and mode in item["modes"] for item in catalog["models"]):
            raise ValueError("Selecione um checkpoint compatível com o modo escolhido.")
    return samples, {
        "seed": number(data, "seed", -1, 2147483647, integer=True),
        "steps": steps, "guidance": guidance, "loras": validated_loras, "model": model,
        "sampler": data.get("sampler"),
        "video_shift": number(data, "video_shift", 0.1, 100),
        "audio_shift": number(data, "audio_shift", 0.1, 100),
    }


def media_signature(path, expires):
    return hmac.digest(TOKEN.encode(), f"{path}:{expires}".encode(), "sha256").hex()


class Handler(BaseHTTPRequestHandler):
    server_version = "H3Studio/0.3"

    def log_message(self, fmt, *args):
        pass

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", CORS_ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, *, download=False):
        if not path.is_file():
            return self._json({"error": "não encontrado"}, 404)
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                else:
                    start = max(size - int(m.group(2)), 0)
                if start > end or start >= size:
                    self.send_response(416)
                    self._cors_headers()
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                code = 206
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(code)
        self._cors_headers()
        self.send_header("Content-Type", ctype)
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _auth(self) -> bool:
        if not TOKEN:
            return True
        same = lambda a, b: hmac.compare_digest(a.encode(), b.encode())  # noqa: E731
        auth_hdr = self.headers.get("Authorization") or ""
        if auth_hdr.startswith("Bearer ") and same(auth_hdr[7:].strip(), TOKEN):
            return True
        u = urlparse(self.path)
        params = parse_qs(u.query)
        if self.command in ("GET", "HEAD") and re.fullmatch(r"/outputs/[a-f0-9]+\.(mp4|png)", u.path):
            expires = params.get("expires", [""])[0]
            signature = params.get("signature", [""])[0]
            if re.fullmatch(r"\d{1,12}", expires) and int(expires) >= time.time() and same(signature, media_signature(u.path, expires)):
                return True
        jar = {}
        for part in (self.headers.get("Cookie") or "").split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                jar[k.strip()] = v.strip()
        if same(jar.get("h3t", ""), TOKEN):
            return True
        if same((parse_qs(u.query).get("token") or [""])[0], TOKEN):
            self.send_response(302)
            self._cors_headers()
            self.send_header("Set-Cookie", f"h3t={TOKEN}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000")
            self.send_header("Location", u.path or "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        self._json({"error": "acesso negado: abra o link completo com ?token=..."}, 401)
        return False

    @staticmethod
    def _safe(base: Path, rel: str):
        p = (base / rel).resolve()
        return p if base.resolve() in p.parents else None

    def do_GET(self):
        if not self._auth():
            return
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            if (DIST / "index.html").is_file():
                return self._file(DIST / "index.html")
            if (STATIC / "index.html").is_file():
                return self._file(STATIC / "index.html")
            return self._json({"service": "H3 Studio Engine", "engine": ENGINE.name})
        if path.startswith("/outputs/"):
            p = self._safe(OUT, path[len("/outputs/"):])
            download = parse_qs(urlparse(self.path).query).get("download") == ["1"]
            if not p or not re.fullmatch(r"[a-f0-9]+\.(mp4|png)", p.name):
                return self._json({"error": "negado"}, 403)
            return self._file(p, download=download)
        if path == "/api/status":
            return self._json({
                "engine": ENGINE.name,
                "description": ENGINE.description,
                "repo": getattr(ENGINE, "repo", None),
                "offload": getattr(ENGINE, "offload", None),
                "catalog": ENGINE.catalog() if ENGINE.name == "h3" else None,
                "busy": any(j["status"] in ("queued", "running") for j in JOBS.values()),
                "bridgeMode": "direct",
            })
        if path == "/api/python-kit":
            spec = [
                ("server.py", ROOT / "server.py", "Servidor Local / Ponte H3", "Servidor HTTP puro com fila, histórico, CORS e autenticação."),
                ("engine.py", ROOT / "engine.py", "Motor MiniMax-H3 (Wan2GP Tensor-Parallel)", "Motor INT8 ConvRot + Qwen3-VL GGUF com Tensor Parallel para t2va, fl2va e ref2va."),
                ("requirements.txt", ROOT / "requirements.txt", "Dependências Python", "Bibliotecas necessárias na máquina com GPU."),
                ("README.md", REPO_ROOT / "README.md", "Guia do Repositório", "Instruções para GitHub e Kaggle."),
            ]
            items = []
            for fname, fpath, title, summary in spec:
                content = fpath.read_text("utf-8") if fpath.is_file() else ""
                items.append({"filename": fname, "title": title, "summary": summary, "content": content})
            return self._json(items)
        if path == "/api/notebook/download":
            nb = REPO_ROOT / "notebooks" / "H3_Studio_Kaggle_Colab.ipynb"
            if not nb.is_file():
                return self._json({"error": "notebook não encontrado"}, 404)
            return self._file(nb)
        if path == "/api/history":
            expires = str(int(time.time()) + 3600)
            entries = []
            with LOCK:
                for entry in HIST:
                    media = f"/outputs/{entry['file']}"
                    if TOKEN and self.headers.get("Authorization", "").startswith("Bearer "):
                        media += f"?expires={expires}&signature={media_signature(media, expires)}"
                    entries.append({**entry, "mediaPath": media})
            return self._json(entries)
        if path == "/api/preferences":
            with LOCK:
                return self._json(dict(PREFS_DATA))
        if path == "/api/jobs":
            return self._json(public_jobs())
        m = re.match(r"/api/jobs/([a-f0-9]+)$", path)
        if m:
            job = JOBS.get(m.group(1))
            return self._json(public(job)) if job else self._json({"error": "job não existe"}, 404)

        # Serve arquivos estáticos do build React (../dist/*) e SPA fallback
        if DIST.is_dir():
            rel = path.lstrip("/")
            candidate = self._safe(DIST, rel) if rel else None
            if candidate and candidate.is_file():
                return self._file(candidate)
            if not path.startswith("/api/") and (DIST / "index.html").is_file():
                return self._file(DIST / "index.html")

        self._json({"error": "rota inexistente"}, 404)

    def do_POST(self):
        if not self._auth():
            return
        if urlparse(self.path).path != "/api/generate":
            return self._json({"error": "rota inexistente"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._json({"error": "corpo inválido ou grande demais"}, 413)
            data = json.loads(self.rfile.read(n))
            mode = data.get("mode")
            if mode not in ("t2va", "fl2va", "ref2va", "image"):
                return self._json({"error": "modo inválido"}, 400)
            prompt = (data.get("prompt") or "").strip()
            if not prompt:
                return self._json({"error": "escreva um prompt"}, 400)
            if ENGINE.name == "h3" and mode == "image" and not ENGINE.image_repo:
                raise ValueError("Este motor não tem um pipeline de imagem configurado.")
            samples, options = generation_options(data, mode)

            jid = uuid.uuid4().hex[:12]
            files = {}
            if data.get("image"):
                files["image"] = save_upload(data["image"]["data"], data["image"].get("name"), jid)
            if data.get("last_image"):
                files["last_image"] = save_upload(data["last_image"]["data"], data["last_image"].get("name"), jid)
            refs = []
            for r in data.get("refs") or []:
                refs.append({
                    "kind": kind_of(r.get("name"), r.get("type")),
                    "name": r.get("name"),
                    "path": save_upload(r["data"], r.get("name"), jid),
                })
            if refs:
                files["refs"] = refs

            params = {
                "mode": mode,
                "prompt": prompt,
                "seconds": number(data, "seconds", 3, 15),
                "width": number(data, "width", 64, 2048, integer=True),
                "height": number(data, "height", 64, 2048, integer=True),
                **options,
                "uploads": [Path(v).name for k, v in files.items() if isinstance(v, str)]
                + [r["name"] for r in refs],
            }
            job = {
                "id": jid,
                "status": "queued",
                "progress": 0.0,
                "message": "na fila",
                "created": time.time(),
                "params": params,
                "files": files,
            }
            ids = [jid] + [uuid.uuid4().hex[:12] for _ in range(samples - 1)]
            for index, job_id in enumerate(ids):
                sample_params = {**params, "samples": samples, "sample_index": index + 1}
                if params["seed"] is not None and params["seed"] >= 0:
                    sample_params["seed"] = (params["seed"] + index) % 2147483648
                JOBS[job_id] = {**job, "id": job_id, "params": sample_params}
                QUEUE.put(job_id)
            self._json({"id": jid, "ids": ids})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    def do_PUT(self):
        if not self._auth():
            return
        if urlparse(self.path).path != "/api/preferences":
            return self._json({"error": "rota inexistente"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 262144:
                return self._json({"error": "preferências inválidas"}, 400)
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                return self._json({"error": "formato inválido"}, 400)
            with LOCK:
                for key in ("appearance", "draft"):
                    if key in data and isinstance(data[key], dict):
                        PREFS_DATA[key] = data[key]
                save_preferences()
                return self._json(dict(PREFS_DATA))
        except Exception as e:  # noqa: BLE001
            self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    def do_DELETE(self):
        if not self._auth():
            return
        req_path = urlparse(self.path).path
        m_job = re.match(r"/api/jobs/([a-f0-9]+)$", req_path)
        if m_job:
            jid = m_job.group(1)
            job = JOBS.get(jid)
            if not job:
                return self._json({"error": "job não existe"}, 404)
            if job["status"] == "running":
                return self._json({"error": "Esta geração já está em execução e não pode ser removida."}, 409)
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["message"] = "cancelado"
                job["finished"] = time.time()
                return self._json({"ok": True, "cancelled": True, "job": public(job)})
            JOBS.pop(jid, None)
            return self._json({"ok": True, "removed": True})

        m = re.match(r"/api/history/([a-f0-9]+)$", req_path)
        if not m:
            return self._json({"error": "rota inexistente"}, 404)
        with LOCK:
            for i, e in enumerate(HIST):
                if e["id"] == m.group(1):
                    (OUT / e["file"]).unlink(missing_ok=True)
                    HIST.pop(i)
                    save_history()
                    break
        self._json({"ok": True})


def main():
    host = os.environ.get("H3_HOST", "127.0.0.1")
    port = int(os.environ.get("H3_PORT", "7860"))
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"H3 Studio [{ENGINE.name}] em http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
