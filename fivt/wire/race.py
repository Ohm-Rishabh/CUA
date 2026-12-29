"""Exact, paired replay for multiple bases and short-lived opposite deltas."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from replay import sequence
from .codec import ACT, VERIFY, CLICK, ACK, HEADER, require
from .receiver import Sessions
from .loop import stats,RoundTrip
from .bench import viewport
from .reuse import References
from .test_policy import button,board,GREEN,GRAY
from .policy import decide

ROOT=Path(__file__).parent

class Loopback:
    def __init__(self):self.endpoint=Sessions();self.decoded=None
    def call(self,p):
        r=self.endpoint.reply(p);s=HEADER.unpack_from(p)[5];self.decoded=self.endpoint.sessions[s].cache.canvas
        return r


def controls(count=100):
    rng=np.random.default_rng(7003);last=-1
    for i in range(count):
        img=board();target=int(rng.choice([j for j in range(4) if j!=last]));last=target
        for j in range(4):button(img,(8+102*(j%2))*2,(24+72*(j//2))*2,188,128,GREEN if target==j else GRAY)
        for b in range(7):img[9:23,15+12*b:21+12*b]=255 if i&(1<<b) else 0
        yield str(i),img.copy(),[],None


def stress(count=60):
    rng=np.random.default_rng(414);pic=rng.integers(0,256,(540,960,4),np.uint8);pic[:,:,3]=255
    for i in range(count):
        # Constant motion over a textured photo; not one of a small set of recurring screens.
        img=pic.copy();x=5+(i*47)%640;img[100:350,x:x+300]=[210,170,0,255]
        yield str(i),img,[],None


def measure(frames,mode,op):
    link=Loopback();single=RoundTrip(link,'move');multi=References(link);rows=[]
    for label,im,dirty,_ in frames:
        hint=viewport(im,dirty)
        t=perf_counter()
        if mode=='single':a=single.send(im,op,owned=True,viewport=hint);r=single.rows[-1]
        else:a=multi.send(0,im,op,owned=True,viewport=hint);r=multi.rows[-1]
        end=perf_counter();require(np.array_equal(im,link.decoded),'bad cache')
        if op==ACT:require(a.code==CLICK and (a.x,a.y)==decide(im),'wrong model result')
        else:require(a.code==ACK,'unexpected policy call')
        rows.append({'event':label,'size':r['bytes'],'kind':r['kind'],'ms':(end-t)*1e3})
    return dict(bytes=sum(r['size'] for r in rows),keyframes=sum(r['kind']==1 for r in rows),
                latency=stats([r['ms'] for r in rows]),packet=stats([r['size'] for r in rows]),rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');args=p.parse_args()
    out={}
    for key,trace,op in [('controls',controls,ACT),('photo',stress,VERIFY),('desktop',sequence,VERIFY)]:
        if args.smoke and key=='desktop':continue
        frames=list(trace(10) if args.smoke else trace());out[key]={}
        for mode in ('single','multi'):
            m=measure(frames,mode,op);out[key][mode]=m
            print(key,mode,m['bytes'],m['keyframes'],m['latency'],m['packet']['p50'],flush=True)
        del frames
    (ROOT/'results'/('race-smoke.json' if args.smoke else 'race.json')).write_text(json.dumps(out,indent=2))
