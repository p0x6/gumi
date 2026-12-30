"""A tiny local stand-in for the Hugging Face hub, enough for `huggingface_hub` itself to
download from it (HF_ENDPOINT=http://127.0.0.1:PORT), so the beta's real download path runs in
the tests although huggingface.co cannot be reached from the test machine.

    hub = FakeHub({"org/name": "/path/to/folder"}).start()
    hub.url            http://127.0.0.1:PORT
    hub.served         {file name: bytes of content sent}        (what a Mac really downloaded)
    hub.requests       [(method, path, Range header or None)]
    hub.cut_after = N  every GET of a weight file is cut after N bytes, once per file (to test resuming)
    hub.rate = B       bytes per second per connection (0 = unlimited)

Serves:  GET /api/models/<repo>[/revision/<rev>]            (siblings with size and sha256)
         HEAD|GET /<repo>/resolve/<rev>/<path>              (ETag, X-Repo-Commit, Range -> 206)
This is NOT the hub's full API: only what huggingface_hub 0.2x-2.x asks for when fetching
single files of a public model repository.
"""
import hashlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

COMMIT = "0123456789abcdef0123456789abcdef01234567"


class FakeHub:
    def __init__(self, repos):
        self.repos = {k: os.path.abspath(v) for k, v in repos.items()}
        self.served = {}
        self.requests = []
        self.cut_after = 0
        self.rate = 0
        self._cut_done = set()
        self._sha = {}
        self.lock = threading.Lock()
        self.httpd = None

    # ---- content
    def files(self, repo):
        root = self.repos[repo]
        out = []
        for d, _, fs in os.walk(root):
            for f in fs:
                p = os.path.join(d, f)
                out.append(os.path.relpath(p, root).replace(os.sep, "/"))
        return sorted(out)

    def sha256(self, path):
        st = os.stat(path)
        key = (path, st.st_size, st.st_mtime_ns)
        if key not in self._sha:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
            self._sha[key] = h.hexdigest()
        return self._sha[key]

    def start(self):
        hub = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            def _route(self):
                path = unquote(urlparse(self.path).path)
                with hub.lock:
                    hub.requests.append((self.command, path, self.headers.get("Range")))
                for repo, root in hub.repos.items():
                    api = "/api/models/" + repo
                    if path == api or path.startswith(api + "/revision/"):
                        sib = []
                        for name in hub.files(repo):
                            p = os.path.join(root, name)
                            e = {"rfilename": name, "size": os.path.getsize(p)}
                            if name.endswith(".safetensors"):
                                e["lfs"] = {"sha256": hub.sha256(p), "size": os.path.getsize(p), "pointerSize": 135}
                            sib.append(e)
                        return self._json(200, {"id": repo, "modelId": repo, "sha": COMMIT, "private": False,
                                                "tags": [], "siblings": sib})
                    pre = "/" + repo + "/resolve/"
                    if path.startswith(pre):
                        name = path[len(pre):].split("/", 1)[1]
                        p = os.path.normpath(os.path.join(root, name))
                        if not p.startswith(root + os.sep) or not os.path.isfile(p):
                            return self._json(404, {"error": "Entry not found"})
                        return self._file(repo, name, p)
                return self._json(404, {"error": "Repository not found"})

            def _file(self, repo, name, p):
                size = os.path.getsize(p)
                start, end = 0, size - 1
                rng = self.headers.get("Range")
                code = 200
                if rng and rng.startswith("bytes="):
                    a, _, b = rng[6:].partition("-")
                    start = int(a) if a else max(0, size - int(b))
                    end = min(size - 1, int(b)) if (a and b) else size - 1
                    code = 206
                    if start >= size:
                        self.send_response(416)
                        self.send_header("Content-Range", "bytes */%d" % size)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                n = end - start + 1
                self.send_response(code)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(n))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("ETag", '"%s"' % hub.sha256(p))
                self.send_header("X-Repo-Commit", COMMIT)
                if code == 206:
                    self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
                self.end_headers()
                if self.command == "HEAD":
                    return
                cut = 0
                with hub.lock:
                    if hub.cut_after and name.endswith(".safetensors") and name not in hub._cut_done and n > hub.cut_after:
                        hub._cut_done.add(name)
                        cut = hub.cut_after
                sent = 0
                with open(p, "rb") as f:
                    f.seek(start)
                    while sent < n:
                        blk = f.read(min(65536, n - sent))
                        if not blk:
                            break
                        if cut and sent + len(blk) > cut:
                            blk = blk[:cut - sent]
                        try:
                            self.wfile.write(blk)
                        except OSError:
                            break
                        sent += len(blk)
                        with hub.lock:
                            hub.served[name] = hub.served.get(name, 0) + len(blk)
                        if hub.rate:
                            time.sleep(len(blk) / hub.rate)
                        if cut and sent >= cut:
                            self.wfile.flush()
                            self.connection.close()          # the connection drops in the middle of the file
                            self.close_connection = True
                            return

            do_GET = do_HEAD = _route

        class Srv(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.httpd = Srv(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d" % self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
