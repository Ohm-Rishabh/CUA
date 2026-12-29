"""Timing of the final decision after a burst of 3 observation-only uploads. No UI."""
import argparse
import json
from pathlib import Path
from time import monotonic
from .bench import Delay
from .link import Link
from .loop import stats
from .codec import CLICK,require
from .pipeline import Upload
from .race import controls
from .policy import decide

ROOT=Path(__file__).parent

def measure(connection,delay,overlap,rounds=12):
    link=Delay(connection,delay) if delay else connection
    s=Upload(link,window=4)
    frames=list(controls(4*rounds));elapsed=[];barrier=[]
    for i in range(rounds):
        start=monotonic()
        for name,img,_,_ in frames[i*4:i*4+3]:s.put('app',img,name,owned=True)
        current=frames[i*4+3][1];t=monotonic()
        r=s.action_barrier('app',current,overlap=overlap,owned=True)
        end=monotonic();require(r.code==CLICK and (r.x,r.y)==decide(current),'incorrect decision')
        elapsed.append((end-start)*1e3);barrier.append((end-t)*1e3)
    assert s.acked==rounds*3 and not s.inflight
    return {'delay_floor_ms':delay,'overlap':overlap,'verified_observations':s.acked,'correct_decisions':rounds,
            'burst_ms':stats(elapsed),'decision_ms':stats(barrier),'recoveries':s.recoveries}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    out=[]
    with Link('child') as link:
        link.ping()
        for ms in ([0,5] if args.smoke else [0,10,40,80]):
            for overlap in [False,True]:
                r=measure(link,ms,overlap,2 if args.smoke else 12);out.append(r)
                print(ms,overlap,r['decision_ms'],flush=True)
    (ROOT/'results'/('barriers-smoke.json' if args.smoke else 'barriers.json')).write_text(json.dumps(out,indent=2))
