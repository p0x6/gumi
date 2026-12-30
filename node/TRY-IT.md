# Try it: Wi-Fi off and on, with two Macs

About 20 minutes. Use two Macs that nobody is working on. **Mac A** is the one that created the
network, **Mac B** the one that joined. Nothing here can damage anything: the worst that happens is
that an answer stops and the model is loaded again.

## Before you start

1. Both Macs: plugged in, lid open, connected by Wi-Fi only (no Ethernet or Thunderbolt cable between them).
2. Both Macs run this version. Start `./swarm up` on A, then on B.
3. On A, in a second window: `./swarm health`. Wait until both Macs say `healthy`. The column
   "gone after" should say 15.0 s for B. If it says 9.0 s, B thinks it may be leaving (battery?): plug it in.
4. On A, save the starting point: `./swarm health --json > ~/Desktop/before.json`

## How to switch Wi-Fi off for an exact time

Type this **on Mac B itself**, not over the network. It switches Wi-Fi off and on again by itself:

    S=3; networksetup -setairportpower en0 off; sleep $S; networksetup -setairportpower en0 on

(If macOS does not allow it, use the Wi-Fi menu and count.) Change `S=3` to 10 or 30 for the other tests. If it says en0 is not a Wi-Fi interface, look up the
right name with `networksetup -listallhardwareports`. After "on", macOS needs a few more seconds to
rejoin, so B is really away longer than the number. Note roughly how long.

## Part 1: during an answer

On A run `./swarm chat` and ask for something long ("Tell me a very long story"). While the text is
running, switch B's Wi-Fi off. Do this once each for 3, 10 and 30 s. Between tests wait until
`./swarm health` says `healthy` for both.

| Wi-Fi off | what you should see on A |
|---|---|
| 3 s | the text stops, `[reconnecting to ...]` appears once, then the text goes on where it stopped. No "Laying the model out again" |
| 10 s | the same, if B is back within 15 s of going away. If macOS takes longer to rejoin: as for 30 s |
| 30 s | after about 15 s A gives up on B. If A can hold the whole model alone, it loads it and goes on. If not, a message says that the remaining Macs cannot hold the model. Once B is back, wait for `healthy`; the next question works |

## Part 2: while nothing is happening

Leave the chat window open after an answer. **Wait at least 30 seconds without asking anything.**
Then switch B's Wi-Fi off, again once each for 3, 10 and 30 s.

| Wi-Fi off | what you should see |
|---|---|
| 3 s, 10 s | nothing in the chat. `./swarm health` shows B as `suspect` for a moment, then `healthy`; "Layouts rebuilt" does not go up. The next question is answered normally |
| 30 s | B is shown as `gone`, later as `healthy` again; "Layouts rebuilt" may go up. The next question works |

## What to paste back

From Mac A, after each part:

    ./swarm health --json
    ./swarm history

And in a few words, for each of the six tests: did the text go on, roughly how many seconds did it
stop, and any message you saw. Neither command prints questions or answers.

## Back to the old behaviour

If something is wrong, stop `./swarm up` on A with Ctrl-C and start it like this:

    ./swarm up --old-timeouts

Only Mac A needs it; B can stay as it is. It lasts until the next start without `--old-timeouts`.
If you have time, repeat the test that went wrong this way and say whether it differs.
