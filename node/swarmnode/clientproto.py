"""What a client (./swarm chat, ./swarm status) says to the coordinator on its node port.

First frame from the client:  {"t": "client", "op": ...}
    op "status"                       -> {"t": "status", "data": {...}}
    op "reset" [, session]            -> {"t": "ok"}        (forget that conversation, or every idle one)
    op "chat", messages, opts [, session]   (session: any string naming the conversation, so that
                                         its state is kept apart from other people's)
                                      -> {"t": "note", "text"}*  {"t": "piece", "text"}*  then
                                         {"t": "done", ...numbers...} or {"t": "error", "message"}

In secure mode `status` is answered to any enrolled Mac; `chat` and `reset` only to a device
with the client or coordinator role in the founder's signed role list.
"""
import threading

from . import home, netio

home.add_paths()
from swarmchain import wire                                # noqa: E402

OPT_KEYS = ("max_tokens", "temperature", "top_p", "seed", "stop", "thinking", "return_ids")


def serve(svc, sock, device, h):
    try:
        op = h.get("op")
        if op == "status":
            wire.send_msg(sock, {"t": "status", "data": svc.status()})
            return
        if not svc.net.has_role(device, "client", "coordinator"):
            wire.send_msg(sock, {"t": "error", "message":
                                 "this Mac (%s) may not use the swarm for chat: it does not have the client role. "
                                 "On the first Mac run: ./swarm role %s worker,client" % (device, device)})
            return
        if op == "reset":
            svc.reset(h.get("session"))
            wire.send_msg(sock, {"t": "ok"})
            return
        if op != "chat":
            wire.send_msg(sock, {"t": "error", "message": "unknown request"})
            return
        opts = {k: h[k] for k in OPT_KEYS if h.get(k) is not None}
        try:
            job = svc.chat(h.get("messages"), opts, prompt_ids=h.get("prompt_ids"), session=h.get("session"),
                           origin=device, via="chat")
        except Exception as e:
            wire.send_msg(sock, {"t": "error", "message": str(e)})
            return

        def watch():                         # the client hung up: stop generating for it
            try:
                while True:
                    m, _ = wire.recv_msg(sock)
                    if m.get("t") == "cancel":
                        break
            except Exception:
                pass
            job.cancel.set()
        threading.Thread(target=watch, daemon=True).start()
        for kind, data in job.events():
            try:
                if kind == "text":
                    wire.send_msg(sock, {"t": "piece", "text": data})
                elif kind == "note":
                    wire.send_msg(sock, {"t": "note", "text": data})
                elif kind == "error":
                    wire.send_msg(sock, {"t": "error", "message": data})
                elif kind == "done":
                    wire.send_msg(sock, dict(data, t="done"))
            except OSError:
                job.cancel.set()
    except Exception:
        pass
    finally:
        netio.close(sock)
