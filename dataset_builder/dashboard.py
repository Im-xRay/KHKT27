"""Live localhost web dashboard to run and monitor KHKT27 dataset_builder/pipeline.py."""

from __future__ import annotations

import argparse
import html
import json
import mimetypes
import subprocess
import sys
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load_cfg(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def resolve_dirs(cfg: dict[str, Any], anchor: Path) -> tuple[Path, Path, Path]:
    paths_cfg = cfg.get("paths", {})
    out = []
    for key, default in (("raw_dir", "output/raw"), ("clean_dir", "output/clean"), ("trash_dir", "output/trash")):
        p = Path(paths_cfg.get(key, default))
        if not p.is_absolute():
            p = anchor / p
        p.mkdir(parents=True, exist_ok=True)
        out.append(p)
    return out[0], out[1], out[2]


class PipelineRunner:
    """Thread-safe subprocess runner and live state tracker for pipeline.py."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path.resolve()
        self.cfg = load_cfg(self.config_path)
        self.raw_dir, self.clean_dir, self.trash_dir = resolve_dirs(self.cfg, self.config_path.parent)
        self.lock = threading.Lock()
        self.process: subprocess.Popen[str] | None = None
        self.logs: deque[str] = deque(maxlen=250)
        self.status_text = "Sẵn sàng"
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.last_exit_code: int | None = None
        self.last_command: list[str] = []

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(
        self,
        classes: list[str] | None = None,
        skip_crawl: bool = False,
        clean_output: bool = False,
        max_num: int | None = None,
    ) -> tuple[bool, str]:
        with self.lock:
            if self.is_running():
                return False, "Pipeline đang chạy sẵn rồi."

            cmd = [sys.executable, "-u", str(BASE_DIR / "pipeline.py"), "--config", str(self.config_path)]
            if classes:
                cmd.extend(["--classes", *classes])
            if skip_crawl:
                cmd.append("--skip-crawl")
            if clean_output:
                cmd.append("--clean-output")
            if max_num is not None:
                cmd.extend(["--max-num", str(max_num)])

            self.logs.clear()
            self.logs.append(f"$ {' '.join(cmd)}")
            self.started_at = time.time()
            self.finished_at = None
            self.last_exit_code = None
            self.last_command = cmd
            self.status_text = "Đang chạy pipeline..."

            self.process = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR.parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            threading.Thread(target=self._pump_output, args=(self.process,), daemon=True).start()
            return True, "Đã khởi chạy pipeline."

    def stop(self) -> tuple[bool, str]:
        with self.lock:
            if not self.is_running() or self.process is None:
                return False, "Không có tiến trình nào đang chạy."
            self.process.terminate()
            self.logs.append("[DASHBOARD] Đã gửi tín hiệu dừng tiến trình.")
            self.status_text = "Đang dừng..."
            return True, "Đã gửi yêu cầu dừng."

    def _pump_output(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is not None:
            for line in proc.stdout:
                clean_line = line.rstrip("\r\n")
                if clean_line:
                    with self.lock:
                        self.logs.append(clean_line)
        code = proc.wait()
        with self.lock:
            self.last_exit_code = code
            self.finished_at = time.time()
            self.status_text = "Hoàn tất" if code == 0 else f"Kết thúc với mã lỗi {code}"
            self.logs.append(f"[DASHBOARD] Tiến trình kết thúc (exit code={code}).")

    def snapshot(self) -> dict[str, Any]:
        classes_data = []
        totals = {"raw": 0, "clean": 0, "trash": 0}
        for cls in self.cfg.get("classes", []):
            name = str(cls["name"])
            raw_n = sum(1 for p in (self.raw_dir / name).glob("*") if p.is_file()) if (self.raw_dir / name).exists() else 0
            clean_n = sum(1 for p in (self.clean_dir / name).glob("*") if p.is_file()) if (self.clean_dir / name).exists() else 0
            trash_n = sum(1 for p in (self.trash_dir / name).glob("*") if p.is_file()) if (self.trash_dir / name).exists() else 0
            totals["raw"] += raw_n
            totals["clean"] += clean_n
            totals["trash"] += trash_n
            classes_data.append(
                {
                    "id": cls.get("id"),
                    "name": name,
                    "bin": cls.get("bin", ""),
                    "raw": raw_n,
                    "clean": clean_n,
                    "trash": trash_n,
                }
            )

        with self.lock:
            running = self.is_running()
            elapsed = None
            if self.started_at is not None:
                end_t = time.time() if running else (self.finished_at or time.time())
                elapsed = round(end_t - self.started_at, 1)
            return {
                "running": running,
                "status_text": self.status_text,
                "elapsed_sec": elapsed,
                "exit_code": self.last_exit_code,
                "clip_model": f"{self.cfg.get('clip_filter', {}).get('model_name')} ({self.cfg.get('clip_filter', {}).get('pretrained')})",
                "totals": totals,
                "classes": classes_data,
                "logs": list(self.logs),
            }


DASHBOARD_HTML = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>KHKT27 Dataset Pipeline Monitor</title>
  <style>
    :root {
      --bg: #0b1220; --card: #121b2e; --border: #22304d; --text: #e2e8f0;
      --muted: #94a3b8; --green: #10b981; --amber: #f59e0b; --red: #ef4444; --blue: #3b82f6;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
    .wrap { max-width: 1280px; margin: 0 auto; padding: 20px; }
    .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 18px; }
    .title h1 { margin: 0; font-size: 22px; }
    .title p { margin: 4px 0 0; color: var(--muted); font-size: 13px; }
    .badge { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px; font-size: 13px; font-weight: 600; background: #1e293b; border: 1px solid var(--border); }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--muted); }
    .dot.run { background: var(--green); box-shadow: 0 0 8px var(--green); animation: pulse 1.2s infinite; }
    @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .card .lbl { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
    .card .val { font-size: 26px; font-weight: 700; margin-top: 6px; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 16px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
    button { border: 0; border-radius: 8px; padding: 9px 14px; font-weight: 600; cursor: pointer; font-size: 13px; color: #fff; background: var(--blue); }
    button.green { background: var(--green); }
    button.amber { background: var(--amber); color: #111827; }
    button.red { background: var(--red); }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    select { background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px; }
    .grid2 { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 16px; margin-bottom: 16px; }
    @media (max-width: 960px) { .grid2 { grid-template-columns: 1fr; } }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .panel h2 { margin: 0 0 10px; font-size: 15px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-weight: 600; }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
    tr.active-row { background: rgba(59, 130, 246, 0.14); }
    tr.clickable { cursor: pointer; }
    tr.clickable:hover { background: rgba(255, 255, 255, 0.04); }
    .pill { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .pill.unripe { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
    .pill.ripe { background: rgba(16, 185, 129, 0.2); color: #34d399; }
    .pill.diseased { background: rgba(239, 68, 68, 0.2); color: #f87171; }
    .logs { background: #070b14; border: 1px solid var(--border); border-radius: 8px; padding: 10px; height: 470px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; line-height: 1.45; white-space: pre-wrap; color: #cbd5e1; }
    .gallery-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }
    .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(135px, 1fr)); gap: 10px; }
    .thumb { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
    .thumb img { width: 100%; height: 115px; object-fit: cover; display: block; }
    .thumb .cap { padding: 4px 6px; font-size: 11px; color: var(--muted); text-align: center; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="title">
      <h1>KHKT27 Dataset Builder — Localhost Monitor</h1>
      <p id="clipInfo">CLIP Model: ...</p>
    </div>
    <div class="badge"><span id="statusDot" class="dot"></span><span id="statusText">Đang tải...</span></div>
  </div>

  <div class="cards">
    <div class="card"><div class="lbl">Đang chờ lọc (Raw)</div><div class="val" id="totRaw">0</div></div>
    <div class="card"><div class="lbl">Ảnh sạch đạt chuẩn (Clean)</div><div class="val" style="color:var(--green)" id="totClean">0</div></div>
    <div class="card"><div class="lbl">Ảnh bị loại (Trash)</div><div class="val" style="color:var(--amber)" id="totTrash">0</div></div>
    <div class="card"><div class="lbl">Thời gian chạy</div><div class="val" id="elapsed">-</div></div>
  </div>

  <div class="controls">
    <button id="btnRunAll" class="green" onclick="startJob({clean_output:false})">Cào bổ sung 15 lớp</button>
    <button id="btnRecrawlAll" class="amber" onclick="startJob({clean_output:true})">Xóa & Cào mới toàn bộ 15 lớp</button>
    <button id="btnSkipCrawl" onclick="startJob({skip_crawl:true})">Chỉ lọc lại CLIP (--skip-crawl)</button>
    <button id="btnStop" class="red" onclick="stopJob()" disabled>Dừng tiến trình</button>
  </div>

  <div class="grid2">
    <div class="panel">
      <h2>Tiến độ 15 lớp (bấm vào lớp để xem ảnh)</h2>
      <table>
        <thead><tr><th>Class</th><th>Bin</th><th class="num">Raw</th><th class="num">Clean</th><th class="num">Trash</th></tr></thead>
        <tbody id="clsBody"></tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Live Pipeline Logs</h2>
      <div id="logBox" class="logs"></div>
    </div>
  </div>

  <div class="panel">
    <div class="gallery-head">
      <h2 id="galTitle">Xem trước ảnh: mango_unripe (clean)</h2>
      <div style="display:flex;gap:8px;align-items:center;">
        <select id="galClass" onchange="loadGallery()"></select>
        <select id="galFolder" onchange="loadGallery()">
          <option value="clean">clean (Đạt chuẩn)</option>
          <option value="trash">trash (Bị loại)</option>
          <option value="raw">raw (Đang chờ)</option>
        </select>
      </div>
    </div>
    <div id="gallery" class="gallery"></div>
  </div>
</div>

<script>
let selectedClass = 'mango_unripe';
let initializedSelect = false;

async function startJob(opts) {
  const res = await fetch('/api/start', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(opts)
  });
  const data = await res.json();
  if (!data.ok) alert(data.message);
  await refresh();
}

async function stopJob() {
  await fetch('/api/stop', {method: 'POST'});
  await refresh();
}

function selectClass(name) {
  selectedClass = name;
  document.getElementById('galClass').value = name;
  loadGallery();
  refresh();
}

async function loadGallery() {
  const cls = document.getElementById('galClass').value || selectedClass;
  const folder = document.getElementById('galFolder').value || 'clean';
  selectedClass = cls;
  document.getElementById('galTitle').textContent = `Xem trước ảnh: ${cls} (${folder})`;
  const res = await fetch(`/api/images?folder=${encodeURIComponent(folder)}&class=${encodeURIComponent(cls)}&limit=24`);
  const data = await res.json();
  const gal = document.getElementById('gallery');
  if (!data.files.length) {
    gal.innerHTML = '<div style="color:#94a3b8;font-size:13px;">Chưa có ảnh trong thư mục này.</div>';
    return;
  }
  gal.innerHTML = data.files.map(f =>
    `<div class="thumb"><img loading="lazy" src="/images/${encodeURIComponent(folder)}/${encodeURIComponent(cls)}/${encodeURIComponent(f)}"/><div class="cap">${f}</div></div>`
  ).join('');
}

async function refresh() {
  const res = await fetch('/api/status');
  const d = await res.json();
  document.getElementById('clipInfo').textContent = `CLIP Model: ${d.clip_model} · Cập nhật tự động mỗi 1.5s`;
  document.getElementById('statusText').textContent = d.status_text;
  document.getElementById('statusDot').className = 'dot' + (d.running ? ' run' : '');
  document.getElementById('totRaw').textContent = d.totals.raw;
  document.getElementById('totClean').textContent = d.totals.clean;
  document.getElementById('totTrash').textContent = d.totals.trash;
  document.getElementById('elapsed').textContent = d.elapsed_sec !== null ? `${d.elapsed_sec}s` : '-';

  ['btnRunAll','btnRecrawlAll','btnSkipCrawl'].forEach(id => document.getElementById(id).disabled = d.running);
  document.getElementById('btnStop').disabled = !d.running;

  if (!initializedSelect && d.classes.length) {
    const sel = document.getElementById('galClass');
    sel.innerHTML = d.classes.map(c => `<option value="${c.name}">${c.name}</option>`).join('');
    sel.value = selectedClass;
    initializedSelect = true;
    loadGallery();
  }

  const tbody = document.getElementById('clsBody');
  tbody.innerHTML = d.classes.map(c => `
    <tr class="clickable ${c.name === selectedClass ? 'active-row' : ''}" onclick="selectClass('${c.name}')">
      <td>${c.name}</td>
      <td><span class="pill ${c.bin}">${c.bin}</span></td>
      <td class="num">${c.raw}</td>
      <td class="num" style="color:var(--green);font-weight:600">${c.clean}</td>
      <td class="num" style="color:var(--amber)">${c.trash}</td>
    </tr>
  `).join('');

  const logBox = document.getElementById('logBox');
  const atBottom = logBox.scrollTop + logBox.clientHeight >= logBox.scrollHeight - 25;
  logBox.textContent = d.logs.join('\\n');
  if (atBottom) logBox.scrollTop = logBox.scrollHeight;
}

refresh();
setInterval(refresh, 1500);
</script>
</body>
</html>
"""


def make_handler(runner: PipelineRunner) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], code: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                self._send_json(runner.snapshot())
                return

            if parsed.path == "/api/images":
                qs = parse_qs(parsed.query)
                folder = (qs.get("folder") or ["clean"])[0]
                cls_name = (qs.get("class") or [""])[0]
                limit = int((qs.get("limit") or ["24"])[0])
                folder_map = {"raw": runner.raw_dir, "clean": runner.clean_dir, "trash": runner.trash_dir}
                base = folder_map.get(folder)
                if base is None or "/" in cls_name or "\\" in cls_name or ".." in cls_name:
                    self._send_json({"files": []})
                    return
                target_dir = base / cls_name
                if not target_dir.is_dir():
                    self._send_json({"files": []})
                    return
                files = sorted(
                    p.name for p in target_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                )[:limit]
                self._send_json({"files": files})
                return

            if parsed.path.startswith("/images/"):
                parts = parsed.path[len("/images/"):].split("/")
                if len(parts) != 3 or any(".." in part or "\\" in part for part in parts):
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                folder, cls_name, filename = parts
                folder_map = {"raw": runner.raw_dir, "clean": runner.clean_dir, "trash": runner.trash_dir}
                base = folder_map.get(folder)
                if base is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                file_path = (base / cls_name / filename).resolve()
                if not file_path.is_file() or not str(file_path).startswith(str(base.resolve())):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                mime, _ = mimetypes.guess_type(str(file_path))
                data = file_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime or "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                body = {}

            if parsed.path == "/api/start":
                ok, msg = runner.start(
                    classes=body.get("classes"),
                    skip_crawl=bool(body.get("skip_crawl", False)),
                    clean_output=bool(body.get("clean_output", False)),
                    max_num=body.get("max_num"),
                )
                self._send_json({"ok": ok, "message": html.escape(msg)})
                return

            if parsed.path == "/api/stop":
                ok, msg = runner.stop()
                self._send_json({"ok": ok, "message": msg})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Localhost web monitor for KHKT27 dataset_builder.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    parser.add_argument("--autostart", action="store_true", help="Automatically start pipeline on server launch")
    parser.add_argument("--classes", nargs="+", help="Optional classes passed when --autostart is enabled")
    parser.add_argument("--clean-output", action="store_true", help="Pass --clean-output when --autostart is enabled")
    args = parser.parse_args()

    runner = PipelineRunner(args.config)
    if args.autostart:
        runner.start(classes=args.classes, clean_output=args.clean_output)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(runner))
    print(f"KHKT27 Dashboard đang chạy tại: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐang tắt dashboard...")
        runner.stop()
        server.server_close()


if __name__ == "__main__":
    main()
