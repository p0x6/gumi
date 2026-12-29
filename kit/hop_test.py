#!/usr/bin/env python3
"""Measure the delay of one "hop" between two Macs.

A hop here is what one model slice sends the next for every token: a message
of about 16 KB. The receiver replies with a tiny acknowledgement, so the time
measured is one 16 KB message one way plus a few bytes back.

Three streams run side by side so they see the same network conditions:
  tcp          one long-lived TCP connection (messages queue behind a stall)
  udp          the message split into datagrams, no recovery
  udp+parity   the same plus one XOR parity datagram (survives one lost datagram)

Works with no internet: over Thunderbolt, Ethernet or Wi-Fi. Which link is
tested is decided by which address of the other Mac you connect to.

On Mac A:   python3 hop_test.py listen
On Mac B:   python3 hop_test.py run --to <address printed by Mac A>

Uses only the Python standard library.
"""
import argparse
import csv
import json
import os
import platform
import queue
import re
import socket
import struct
import subprocess
import sys
import threading
import time

PORT = 47600
MAGIC, ACK_MAGIC = b"SWRM", b"SWAK"
UDP_HDR = struct.Struct("!4sBQHH")      # magic, stream, seq, index, total
UDP_ACK = struct.Struct("!4sBQ")        # magic, stream, seq
TCP_HDR = struct.Struct("!IQ")          # payload length, seq
TCP_ACK = struct.Struct("!Q")
CHUNK = 1200                            # bytes of payload per datagram
STREAMS = {0: "tcp", 1: "udp", 2: "udp+parity"}


# ---------------------------------------------------------------- system info

def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def port_names():
    """Map device names (en0, bridge0) to macOS port names (Wi-Fi, Thunderbolt Bridge)."""
    names, port = {}, None
    for line in sh(["networksetup", "-listallhardwareports"]).splitlines():
        if line.startswith("Hardware Port:"):
            port = line.split(":", 1)[1].strip()
        elif line.startswith("Device:") and port:
            names[line.split(":", 1)[1].strip()] = port
    return names


def local_addresses():
    """List (device, port name, IPv4 address) for every active interface."""
    names, out, dev = port_names(), [], None
    for line in sh(["ifconfig"]).splitlines():
        m = re.match(r"^(\w+):", line)
        if m:
            dev = m.group(1)
        m = re.search(r"\binet (\d+\.\d+\.\d+\.\d+)", line)
        if m and dev and not m.group(1).startswith("127."):
            out.append((dev, names.get(dev, "unknown"), m.group(1)))
    return out


def link_to(host):
    """Which interface this Mac uses to reach `host`, and its port name."""
    dev = ""
    for line in sh(["route", "-n", "get", host]).splitlines():
        if "interface:" in line:
            dev = line.split(":", 1)[1].strip()
    return dev, port_names().get(dev, "unknown")


def awdl_active():
    """AWDL (AirDrop/AirPlay radio) makes Wi-Fi hop channels and can add stalls."""
    out = sh(["ifconfig", "awdl0"])
    if not out:
        return None
    return "status: active" in out


# -------------------------------------------------------------------- listener

def serve_tcp(conn):
    try:
        # macOS raises "Invalid argument" here if the other side has already
        # hung up (a probe, or a run that was stopped at once): not an error.
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while True:
            hdr = recv_exact(conn, TCP_HDR.size)
            if hdr is None:
                return
            length, seq = TCP_HDR.unpack(hdr)
            if recv_exact(conn, length) is None:
                return
            conn.sendall(TCP_ACK.pack(seq))
    except OSError:
        pass
    finally:
        conn.close()


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            return None
        buf += part
    return bytes(buf)


def serve_udp(sock):
    partial, last_prune = {}, time.monotonic()
    while True:
        data, addr = sock.recvfrom(65535)
        if len(data) < UDP_HDR.size:
            continue
        magic, stream, seq, idx, total = UDP_HDR.unpack_from(data)
        if magic != MAGIC:
            continue
        key = (addr, stream, seq)
        entry = partial.get(key)
        if entry is None:
            entry = partial[key] = [set(), time.monotonic(), False]
        got, _, done = entry
        got.add(idx)
        # plain stream needs every data chunk; parity stream needs any `total`
        # of the total + 1 datagrams
        complete = (len(got) >= total) if stream == 2 else (len([i for i in got if i < total]) == total)
        if complete and not done:
            entry[2] = True
            sock.sendto(UDP_ACK.pack(ACK_MAGIC, stream, seq), addr)
        now = time.monotonic()
        if now - last_prune > 5:
            for k in [k for k, v in partial.items() if now - v[1] > 5]:
                del partial[k]
            last_prune = now


def listen(args):
    tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    tcp.bind(("0.0.0.0", args.port))
    tcp.listen(8)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    udp.bind(("0.0.0.0", args.port))
    threading.Thread(target=serve_udp, args=(udp,), daemon=True).start()

    print(f"Listening on port {args.port}. On the other Mac run one of:\n")
    addrs = local_addresses()
    for dev, name, ip in addrs:
        print(f"  python3 hop_test.py run --to {ip:<16} # tests the {name} link ({dev})")
    if not addrs:
        print("  python3 hop_test.py run --to <this Mac's IP address>")
    print("\nmacOS may ask to allow incoming connections: choose Allow. Ctrl-C to stop.")
    try:
        while True:
            conn, _ = tcp.accept()
            threading.Thread(target=serve_tcp, args=(conn,), daemon=True).start()
    except KeyboardInterrupt:
        print("\nstopped")


# ---------------------------------------------------------------------- client

def percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, int(round(q / 100.0 * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def summarize(name, sent, acked, hedge_ms):
    """sent/acked: lists of times in seconds (None where missing)."""
    rtts, lost, late_run, worst_run = [], 0, 0, 0
    for s, a in zip(sent, acked):
        if s is None:
            continue
        if a is None:
            lost += 1
            late_run += 1
        else:
            r = (a - s) * 1000.0
            rtts.append(r)
            late_run = late_run + 1 if r > hedge_ms else 0
        worst_run = max(worst_run, late_run)
    n = len(rtts) + lost
    rs = sorted(rtts)
    out = {
        "stream": name, "sent": n, "acked": len(rtts), "lost": lost,
        "loss_pct": round(100.0 * lost / n, 3) if n else None,
        "worst_run_of_late_messages": worst_run,
    }
    for q in (50, 90, 95, 99, 99.9):
        v = percentile(rs, q)
        out[f"p{q}_ms"] = round(v, 3) if v is not None else None
    out["max_ms"] = round(rs[-1], 3) if rs else None
    for limit in (hedge_ms, 50, 100, 200):
        late = sum(1 for r in rtts if r > limit) + lost
        out[f"pct_over_{limit:g}ms"] = round(100.0 * late / n, 3) if n else None
    return out


def run(args):
    count = int(args.seconds * args.rate)
    payload = os.urandom(args.size)
    chunks = [payload[i:i + CHUNK] for i in range(0, len(payload), CHUNK)]
    total = len(chunks)
    parity = bytearray(CHUNK)
    for c in chunks:
        for i, b in enumerate(c):
            parity[i] ^= b
    parity = bytes(parity)

    sent = {s: [None] * count for s in STREAMS}
    acked = {s: [None] * count for s in STREAMS}
    t0 = time.perf_counter()
    stop = threading.Event()

    tcp = socket.create_connection((args.to, args.port), timeout=10)
    tcp.settimeout(None)
    tcp.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.connect((args.to, args.port))
    udp.settimeout(0.5)

    tcp_queue = queue.Queue()

    def tcp_sender():
        # A message is timed from when it was DUE, so time spent queued behind
        # a stalled message counts, as it would for a real chain.
        while True:
            item = tcp_queue.get()
            if item is None:
                return
            try:
                tcp.sendall(TCP_HDR.pack(len(payload), item) + payload)
            except OSError:
                return

    def tcp_reader():
        while True:
            try:
                data = recv_exact(tcp, TCP_ACK.size)
            except OSError:
                return
            if data is None:
                return
            seq = TCP_ACK.unpack(data)[0]
            if seq < count:
                acked[0][seq] = time.perf_counter() - t0

    def udp_reader():
        while not stop.is_set():
            try:
                data = udp.recv(64)
            except socket.timeout:
                continue
            except OSError:
                return
            if len(data) < UDP_ACK.size:
                continue
            magic, stream, seq = UDP_ACK.unpack_from(data)
            if magic == ACK_MAGIC and stream in (1, 2) and seq < count and acked[stream][seq] is None:
                acked[stream][seq] = time.perf_counter() - t0

    threads = [threading.Thread(target=f, daemon=True) for f in (tcp_sender, tcp_reader, udp_reader)]
    for t in threads:
        t.start()

    dev, link = link_to(args.to)
    print(f"Testing the {link} link ({dev or 'unknown interface'}) to {args.to}: "
          f"{args.size} bytes at {args.rate:g} per second for {args.seconds:g} s")
    interval = 1.0 / args.rate
    next_report = 10.0
    try:
        for seq in range(count):
            due = seq * interval
            while True:
                now = time.perf_counter() - t0
                if now >= due:
                    break
                time.sleep(min(0.002, due - now))
            sent[0][seq] = due
            tcp_queue.put(seq)
            for stream in (1, 2):
                sent[stream][seq] = time.perf_counter() - t0
                try:
                    for i, c in enumerate(chunks):
                        udp.send(UDP_HDR.pack(MAGIC, stream, seq, i, total) + c)
                    if stream == 2:
                        udp.send(UDP_HDR.pack(MAGIC, stream, seq, total, total) + parity)
                except OSError:
                    pass                      # counted as lost
            if now >= next_report:
                done = sum(1 for a in acked[0][:seq] if a is not None)
                print(f"  {now:6.0f} s  tcp acknowledged {done}/{seq}", flush=True)
                next_report += max(10.0, args.seconds / 20)
    except KeyboardInterrupt:
        print("\ninterrupted: summarizing what was sent so far")
    time.sleep(1.5)                           # let stragglers arrive
    stop.set()
    tcp_queue.put(None)

    results = [summarize(STREAMS[s], sent[s], acked[s], args.hedge_ms) for s in STREAMS]
    info = {
        "to": args.to, "interface": dev, "link": link, "awdl_active": awdl_active(),
        "size_bytes": args.size, "rate_hz": args.rate, "seconds": args.seconds,
        "hedge_ms": args.hedge_ms, "host": platform.node(), "macos": platform.mac_ver()[0],
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "label": args.label,
    }

    cols = ["stream", "sent", "loss_pct", "p50_ms", "p90_ms", "p95_ms", "p99_ms", "p99.9_ms",
            "max_ms", f"pct_over_{args.hedge_ms:g}ms", "pct_over_200ms", "worst_run_of_late_messages"]
    heads = ["stream", "sent", "lost%", "p50", "p90", "p95", "p99", "p99.9", "max",
             f">{args.hedge_ms:g}ms%", ">200ms%", "worst late run"]
    print("\nDelay per message in milliseconds")
    print("  ".join(f"{h:>11}" for h in heads))
    for r in results:
        print("  ".join(f"{str(r.get(c)):>11}" for c in cols))
    print(f"\nLink: {link}   AWDL active: {info['awdl_active']}")

    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, "hop-" + time.strftime("%Y%m%d-%H%M%S") + "-" +
                        re.sub(r"[^A-Za-z0-9]+", "-", args.label or link or "link").strip("-"))
    with open(stem + ".json", "w") as f:
        json.dump({"info": info, "results": results}, f, indent=2)
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "seq", "sent_s", "delay_ms"])
        for s, name in STREAMS.items():
            for seq in range(count):
                if sent[s][seq] is None:
                    continue
                a = acked[s][seq]
                w.writerow([name, seq, f"{sent[s][seq]:.6f}",
                            "" if a is None else f"{(a - sent[s][seq]) * 1000:.3f}"])
    print(f"Saved {stem}.json and .csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("listen", help="run on the first Mac")
    a.add_argument("--port", type=int, default=PORT)
    b = sub.add_parser("run", help="run on the second Mac")
    b.add_argument("--to", required=True, help="address printed by the listening Mac")
    b.add_argument("--port", type=int, default=PORT)
    b.add_argument("--seconds", type=float, default=600)
    b.add_argument("--rate", type=float, default=30, help="messages per second")
    b.add_argument("--size", type=int, default=16384, help="bytes per message")
    b.add_argument("--hedge-ms", type=float, default=30, help="delay counted as late")
    b.add_argument("--label", default="", help="name for this run, e.g. wifi-office-10am")
    b.add_argument("--out", default="~/swarm-results")
    args = ap.parse_args()
    listen(args) if args.cmd == "listen" else run(args)


if __name__ == "__main__":
    main()
