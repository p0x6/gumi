#!/bin/sh
# The same run as cli_demo.sh, but over mutual TLS and with the direct worker-to-worker data path.
# A throw-away private network is made first (needs the `openssl` command): a founder, seven
# worker devices, one coordinator device and one device that is NOT used in the chain.  Every
# process gets its own certificate.  Then: kill -9 the primary of slice 1 after 2 seconds, and at
# the end show that a process without a certificate is refused by a worker.
# Run from the prototype/ directory:  sh examples/cli_demo_secure.sh
set -e
PYTHON="${PYTHON:-python3}"
NET="$(mktemp -d "${TMPDIR:-/tmp}/swarmdemo.XXXXXX")"
PIDS=""
trap 'kill -9 $PIDS 2>/dev/null; rm -rf "$NET"' EXIT
echo ">>> creating a private network and enrolling 8 devices in $NET" >&2
$PYTHON -m swarmchain mknet "$NET/net" --names w1,w2,w3,w4,w5,w6,w9,coord > "$NET/devices.txt"
W="$PYTHON -m swarmchain worker --host 127.0.0.1 --hop-delay-ms 20 --network swarmdemo"
$W --port 7201 --layers 0:4 --net-home "$NET/net/w1" > /dev/null & PIDS="$PIDS $!"
$W --port 7202 --layers 4:8 --net-home "$NET/net/w2" > /dev/null & P2=$!; PIDS="$PIDS $P2"
$W --port 7203 --layers 8:12 --net-home "$NET/net/w3" > /dev/null & PIDS="$PIDS $!"
$W --port 7204 --layers 0:4 --standby --net-home "$NET/net/w4" > /dev/null & PIDS="$PIDS $!"
$W --port 7205 --layers 4:8 --standby --net-home "$NET/net/w5" > /dev/null & PIDS="$PIDS $!"
$W --port 7206 --layers 8:12 --standby --net-home "$NET/net/w6" > /dev/null & PIDS="$PIDS $!"
$W --port 7209 --load-delay-ms 500 --net-home "$NET/net/w9" > /dev/null & PIDS="$PIDS $!"
sleep 2.5
( sleep 2; echo ">>> kill -9 primary of slice 1 (pid $P2)" >&2; kill -9 $P2 ) &
# Secure mode pins every worker: each address carries the device id expected there
# (mknet printed "name device-id home" per device).  Only "coord" holds the coordinator role.
id() { awk -v n="$1" '$1 == n { print $2 }' "$NET/devices.txt"; }
$PYTHON -m swarmchain run \
    --chain "$(id w1)@127.0.0.1:7201,$(id w2)@127.0.0.1:7202,$(id w3)@127.0.0.1:7203" \
    --standby "$(id w4)@127.0.0.1:7204,$(id w5)@127.0.0.1:7205,$(id w6)@127.0.0.1:7206" \
    --spare "$(id w9)@127.0.0.1:7209" \
    --net-home "$NET/net/coord" --network swarmdemo --direct \
    --shadow --hedge --prompt "hello swarm" --max-tokens 60 --check "$@"
echo ">>> an ENROLLED device without the coordinator role (w6's identity) tries to run a chain:" >&2
if $PYTHON -m swarmchain run \
    --chain "$(id w1)@127.0.0.1:7201,$(id w5)@127.0.0.1:7205,$(id w3)@127.0.0.1:7203" \
    --net-home "$NET/net/w6" --network swarmdemo --hello-s 2 \
    --prompt "hello swarm" --max-tokens 5 --quiet > /dev/null 2>"$NET/role.err"; then
    echo ">>> UNEXPECTED: the workers obeyed a device that is not a coordinator" >&2; exit 1
else
    echo ">>> refused, as it should be: $(tail -1 "$NET/role.err" | cut -c1-160)" >&2
fi
echo ">>> now the same command WITHOUT a certificate (plain TCP) against the same workers:" >&2
if $PYTHON -m swarmchain run --chain 127.0.0.1:7201,127.0.0.1:7205,127.0.0.1:7203 \
    --prompt "hello swarm" --max-tokens 5 --quiet > /dev/null 2>"$NET/plain.err"; then
    echo ">>> UNEXPECTED: the workers served a process with no certificate" >&2; exit 1
else
    echo ">>> refused, as it should be: $(tail -1 "$NET/plain.err")" >&2
fi
