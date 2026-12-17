"""3D 回放的本地网页服务（代替 python -m http.server）：提供 viewer/ 下的页面，外加标注接口。
  GET  /api/notes?map=<地图>   → viewer/notes/<地图>.json（没有就是 []）
  POST /api/notes?map=<地图>   → {"add": 标注} 加一条 / {"del": 编号} 删一条，返回最新整份列表；旧文件备份成 .bak
只接受本机（127.0.0.1）的写入。用法：python viewer_server.py [端口，默认 8765]"""
import http.server
import json
import os
import re
import shutil
import sys
import threading
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
VIEWER = os.path.join(HERE, "viewer")
NOTES = os.path.join(VIEWER, "notes")
LOCK = threading.Lock()


def notes_path(q):
    m = (urllib.parse.parse_qs(q).get("map") or [""])[0]
    if not re.fullmatch(r"[\w.\-\[\]]+", m):
        return None
    return os.path.join(NOTES, m + ".json")


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=VIEWER, **kw)

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/notes":
            p = notes_path(u.query)
            if not p:
                return self._json(400, {"error": "地图名不对"})
            try:
                return self._json(200, json.load(open(p, encoding="utf-8")))
            except FileNotFoundError:
                return self._json(200, [])
        return super().do_GET()

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/api/notes":
            return self._json(404, {"error": "没有这个接口"})
        if self.client_address[0] not in ("127.0.0.1", "::1"):
            return self._json(403, {"error": "只能在本机标注"})
        p = notes_path(u.query)
        if not p:
            return self._json(400, {"error": "地图名不对"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            assert isinstance(req, dict) and ("add" in req or "del" in req)
        except Exception:
            return self._json(400, {"error": "请求要是 {add: 标注} 或 {del: 编号}"})
        with LOCK:   # 逐条增删（几个页面同时开着也不会互相覆盖）
            try:
                data = json.load(open(p, encoding="utf-8"))
            except FileNotFoundError:
                data = []
            if "add" in req:
                assert isinstance(req["add"], dict)
                data = [x for x in data if x.get("id") != req["add"].get("id")] + [req["add"]]
            else:
                data = [x for x in data if x.get("id") != req["del"]]
            self._write(p, data)
        return self._json(200, data)

    def _write(self, p, data):
        os.makedirs(NOTES, exist_ok=True)
        if os.path.exists(p):
            shutil.copyfile(p, p + ".bak")
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
