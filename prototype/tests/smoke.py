import sys, time, signal
sys.path.insert(0, "/home/claude/swarm/proto")
from swarmchain.harness import Fleet
from swarmchain.coordinator import Coordinator, Cfg
from swarmchain.engine import reference_generate
f = Fleet()
L = [(0,4),(4,8),(8,12)]
ws = f.spawn_many(L + L + [None])
for kw in (dict(), dict(shadow=True), dict(shadow=True, hedge=True), dict(shadow=True, hedge=True, log="neighbour")):
    co = Coordinator([w.addr for w in ws[:3]], [w.addr for w in ws[3:6]], [ws[6].addr], Cfg(**kw))
    co.start([1,2,3]); t=time.time()
    out = co.generate(200)
    dt = time.time()-t
    print(kw, out == reference_generate([1,2,3], 200), "%.0f tok/s" % (200/dt), co.stats)
    co.close()
f.close()
