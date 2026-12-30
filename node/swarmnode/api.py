"""The OpenAI-compatible HTTP endpoint (standard library only).

    POST /v1/chat/completions     stream: true (server-sent events) or one JSON answer
    GET  /v1/models
    GET  /health

Honoured request fields: messages, max_tokens / max_completion_tokens, temperature, top_p, stop,
seed, stream, stream_options.include_usage; and one extension, `enable_thinking` (default false).
Not supported in the beta (answered with a 400 that says so): n > 1, tools / functions,
response_format, logprobs.  Unknown fields are ignored.

Several answers are generated at once (4 unless `./swarm up --max-conversations N` says
otherwise), interleaved through the same Macs.  Requests beyond that wait in line (up to 4);
beyond that the answer is 429 with a message.  No capacity (not enough memory, a Mac missing)
is a 503 whose message says exactly what is missing.

Which conversation a request belongs to (its computed state is kept for the follow-up):
the `X-Swarm-Session` header, else the body's `user` field (the OpenAI field for "who is
this"), else whichever kept conversation it continues or shares the longest prefix with
(Service._pick has the exact rule).  Two requests with the same id are answered one after the
other; two without an id never share state unless one continues the other.

Listens on 127.0.0.1 unless told otherwise.  With an API key set, requests need
`Authorization: Bearer <key>`.  Nothing about a request is logged.
"""
import hmac
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .service import Busy

DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 1024
KEEPALIVE_S = 5.0           # a stream with nothing to say gets a comment line this often


class _Bad(Exception):
    def __init__(self, status, message, kind="invalid_request_error", code=None):
        super().__init__(message)
        self.status, self.message, self.kind, self.code = status, message, kind, code


def parse_request(body):
    """OpenAI chat-completions body -> (messages, opts, stream, include_usage).  Raises _Bad."""
    if not isinstance(body, dict):
        raise _Bad(400, "the request body must be a JSON object")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) and "role" in m for m in msgs):
        raise _Bad(400, "`messages` must be a non-empty list of {role, content} objects")
    if body.get("n") not in (None, 1):
        raise _Bad(400, "n > 1 is not supported: the swarm produces one answer per request")
    if body.get("tools") or body.get("functions"):
        raise _Bad(400, "tools / function calling are not supported in the beta")
    if body.get("logprobs"):
        raise _Bad(400, "logprobs are not supported in the beta")
    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") not in (None, "text"):
        raise _Bad(400, "response_format other than text is not supported in the beta")

    def num(key, lo, hi, default, cast=float):
        v = body.get(key)
        if v is None:
            return default
        try:
            v = cast(v)
        except (TypeError, ValueError):
            raise _Bad(400, "`%s` must be a number" % key)
        if not lo <= v <= hi:
            raise _Bad(400, "`%s` must be between %s and %s" % (key, lo, hi))
        return v
    mt = body.get("max_completion_tokens", body.get("max_tokens"))
    body = dict(body, max_tokens=mt)
    stop = body.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    if stop is not None and not (isinstance(stop, list) and all(isinstance(s, str) for s in stop) and len(stop) <= 8):
        raise _Bad(400, "`stop` must be a string or a list of up to 8 strings")
    opts = dict(max_tokens=num("max_tokens", 1, 1 << 20, DEFAULT_MAX_TOKENS, int),
                temperature=num("temperature", 0.0, 2.0, DEFAULT_TEMPERATURE),
                top_p=num("top_p", 0.0, 1.0, DEFAULT_TOP_P), stop=stop,
                seed=num("seed", -(1 << 62), 1 << 62, None, int),
                thinking=(bool(body.get("enable_thinking") or (body.get("chat_template_kwargs") or {}).get("enable_thinking"))
                          if ("enable_thinking" in body or "chat_template_kwargs" in body) else None),
                return_ids=bool(body.get("swarm_return_ids")))
    u = body.get("user")
    if u is not None and not isinstance(u, (str, int)):
        raise _Bad(400, "`user` must be a string")
    opts["session"] = None if u in (None, "") else str(u)
    if opts["top_p"] <= 0:
        opts["top_p"] = 1.0
    so = body.get("stream_options") or {}
    return msgs, opts, bool(body.get("stream")), bool(so.get("include_usage"))


def make_server(svc, host="127.0.0.1", port=8080, api_key=None):
    model_id = svc.model["id"]

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "swarm"

        def log_message(self, *a):          # nothing about requests is logged
            pass

        def _json(self, status, obj, extra=None):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _err(self, status, message, kind="invalid_request_error", code=None, extra=None):
            self._json(status, {"error": {"message": message, "type": kind, "param": None, "code": code}}, extra)

        def _auth(self):
            if not api_key:
                return True
            got = self.headers.get("Authorization", "")
            if hmac.compare_digest(got.encode(), ("Bearer " + api_key).encode()):
                return True
            self._err(401, "missing or wrong API key (send `Authorization: Bearer <key>`)", "authentication_error",
                      "invalid_api_key")
            return False

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/health" or path == "":
                st = svc.status()
                return self._json(200, {"status": "ok" if st["serving"] else "unavailable", "model": model_id,
                                        "serving": st["serving"], "plan": st["plan"], "problem": st["problem"]})
            if not self._auth():
                return
            if path == "/v1/models":
                return self._json(200, {"object": "list", "data": [
                    {"id": model_id, "object": "model", "created": int(svc.started), "owned_by": "swarm"}]})
            if path.startswith("/v1/models/"):
                if path.split("/v1/models/", 1)[1] == model_id:
                    return self._json(200, {"id": model_id, "object": "model", "created": int(svc.started),
                                            "owned_by": "swarm"})
                return self._err(404, "no such model; this swarm serves %s" % model_id, code="model_not_found")
            self._err(404, "unknown path %s (this endpoint has /v1/chat/completions and /v1/models)" % path)

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = 0
            raw = self.rfile.read(n) if 0 < n <= 64 * 1024 * 1024 else b""
            if not self._auth():
                return
            if path != "/v1/chat/completions":
                return self._err(404, "unknown path %s (this endpoint has /v1/chat/completions and /v1/models)" % path)
            try:
                try:
                    body = json.loads(raw or b"null")
                except ValueError:
                    raise _Bad(400, "the request body is not valid JSON")
                msgs, opts, stream, usage = parse_request(body)
                session = self.headers.get("X-Swarm-Session") or opts.pop("session", None)
                opts.pop("session", None)
                try:
                    job = svc.chat(msgs, opts, session=session, origin="api", via="api")
                except Busy as e:
                    raise _Bad(429, str(e), "rate_limit_error", "busy")
                except ValueError as e:
                    raise _Bad(400, str(e))
            except _Bad as e:
                return self._err(e.status, e.message, e.kind, e.code,
                                 {"Retry-After": "5"} if e.status == 429 else None)
            rid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            if stream:
                self._stream(job, rid, created, usage)
            else:
                self._whole(job, rid, created)

        def _usage(self, res):
            return {"prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    "prompt_tokens_details": {"cached_tokens": res["reused_tokens"]}}

        def _extra(self, res):
            x = {"tokens_per_second": res["tok_s"], "first_token_seconds": res["first_token_s"],
                 "recoveries": res["recoveries"], "seed": res["seed"], "timing": res.get("timing"),
                 "conversation": res.get("conversation"), "concurrent": res.get("concurrent")}
            if "frames_per_token" in res:
                x["frames_per_token"] = res["frames_per_token"]
            if "ids" in res:
                x.update(token_ids=res["ids"], prompt_token_ids=res["prompt_ids"], worker_steps=res.get("worker_steps"))
            return x

        def _whole(self, job, rid, created):
            res = err = None
            for kind, data in job.events():
                if kind == "done":
                    res = data
                elif kind == "error":
                    err = data
            if err is not None:
                return self._err(503, err, "server_error", "swarm_unavailable")
            fin = "stop" if res["finish"] in ("stop", "cancelled") else "length"
            self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": model_id,
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": res["text"]},
                                          "finish_reason": fin, "logprobs": None}],
                             "usage": self._usage(res), "swarm": self._extra(res)})

        def _stream(self, job, rid, created, usage):
            started = [False]

            def chunk(delta, finish=None, **extra):
                d = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}]}
                d.update(extra)
                return d

            def send(obj):
                data = ("data: %s\n\n" % (obj if isinstance(obj, str) else json.dumps(obj))).encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()

            def head():
                if not started[0]:
                    started[0] = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    send(chunk({"role": "assistant", "content": ""}))
            try:
                for kind, data in job.events(keepalive=KEEPALIVE_S):
                    if kind == "keepalive" and started[0]:
                        self.wfile.write(b"e\r\n: keep-alive\n\n\r\n")
                        self.wfile.flush()
                    elif kind == "text":
                        head()
                        send(chunk({"content": data}))
                    elif kind == "note":
                        head()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(data.encode()) + 4, b": " + data.replace("\n", " ").encode() + b"\n\n"))
                        self.wfile.flush()             # an SSE comment: clients ignore it, a person sees it
                    elif kind == "error":
                        if not started[0]:
                            return self._err(503, data, "server_error", "swarm_unavailable")
                        send({"error": {"message": data, "type": "server_error", "code": "swarm_unavailable"}})
                        break
                    elif kind == "done":
                        head()
                        fin = "stop" if data["finish"] in ("stop", "cancelled") else "length"
                        send(chunk({}, fin, swarm=self._extra(data)))
                        if usage:
                            u = chunk({}, None, usage=self._usage(data))
                            u["choices"] = []
                            send(u)
                send("[DONE]")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                job.cancel.set()                        # the client went away: stop generating for it
                self.close_connection = True

    class Srv(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = Srv((host, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True, name="api").start()
    return srv
