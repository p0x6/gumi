#!/bin/sh
# Everything through the CLI on one machine: 3 slices, 3 standbys, 1 floating spare, a slow fake
# network (20 ms per hop) so there is time to kill a worker by hand, then kill -9 the primary of
# slice 1 after 2 seconds.  Run from the proto/ directory:  sh examples/cli_demo.sh
set -e
PYTHON="${PYTHON:-python3}"
W="$PYTHON -m swarmchain worker --host 127.0.0.1 --hop-delay-ms 20"
$W --port 7101 --layers 0:4 > /dev/null & P1=$!
$W --port 7102 --layers 4:8 > /dev/null & P2=$!
$W --port 7103 --layers 8:12 > /dev/null & P3=$!
$W --port 7104 --layers 0:4 --standby > /dev/null & S1=$!
$W --port 7105 --layers 4:8 --standby > /dev/null & S2=$!
$W --port 7106 --layers 8:12 --standby > /dev/null & S3=$!
$W --port 7109 --load-delay-ms 500 > /dev/null & SP=$!
trap 'kill -9 $P1 $P2 $P3 $S1 $S2 $S3 $SP 2>/dev/null' EXIT
sleep 1.5
( sleep 2; echo ">>> kill -9 primary of slice 1 (pid $P2)" >&2; kill -9 $P2 ) &
$PYTHON -m swarmchain run --chain 127.0.0.1:7101,127.0.0.1:7102,127.0.0.1:7103 \
    --standby 127.0.0.1:7104,127.0.0.1:7105,127.0.0.1:7106 --spare 127.0.0.1:7109 \
    --shadow --hedge --prompt "hello swarm" --max-tokens 60 --check "$@"
