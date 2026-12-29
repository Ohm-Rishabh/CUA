"""Multiple exact references using the existing FVT1 protocol.

Each cached base is an independent ordinary FVT1 stream. The sketch ranks
candidates only, never determines equality. Wire order is the frame order, not
stream sequence. Model features must be invalidated on a change of stream ID.
"""
from collections import OrderedDict
from time import perf_counter
import numpy as np
from .codec import VERIFY, RESYNC, KEY, require
from .sender import Sender


class References:
    def __init__(self, link, capacity=4, threshold=.035, tile=64):
        require(1<=capacity<=4,'receiver retains at most four streams')
        self.link=link;self.capacity=capacity;self.threshold=threshold;self.tile=tile
        self.refs=OrderedDict();self.counter=0;self.recoveries=0;self.rows=[]
    @staticmethod
    def sketch(im):
        h,w=im.shape[:2]
        sy,sx=max(1,h//48),max(1,w//72)
        return np.ascontiguousarray(im[sy//2::sy,sx//2::sx]).view(np.uint32).ravel().copy()
    def choose(self,surface,im,sketch,viewport):
        options=[]
        for i,(source,s,prior) in self.refs.items():
            if source==surface and s.ref is not None and s.ref.shape==im.shape:
                options.append((np.count_nonzero(sketch!=prior)/len(prior),i))
        if not options:return None,False
        # Ties prefer the most recently used entry. For scrolls favor a fresh motion estimate.
        score,best=min(reversed(options),key=lambda p:p[0]);current=options[-1][1]
        if score<self.threshold:return best,False
        if viewport is not None and viewport[2]*viewport[3]<im.shape[0]*im.shape[1]*.95:return current,False
        return best,True
    def send(self,surface,im,op=VERIFY,*,viewport=None,owned=False):
        start=perf_counter();sketch=self.sketch(im);i,novel=self.choose(surface,im,sketch,viewport)
        if i is None:
            s=Sender('move',self.tile);p=s.prepare(im,op,owned=owned)
        else:
            _,s,_=self.refs[i]
            # Try a delta first even on apparent scene changes. Don't seed a new
            # stream just because a textured background has several disjoint edits.
            p=s.prepare(im,op,viewport=viewport,owned=owned)
            if novel and self.capacity>1 and (p.kind==KEY or (len(self.refs)<self.capacity and im.nbytes<=2**20 and len(p.data)>300)):
                candidate=Sender('move',self.tile);k=candidate.prepare(p.image,op,owned=True)
                if p.kind==KEY or len(k.data)<=3*len(p.data):
                    # Unsent trial; restore sender to the last ACK. No bytes sent from that stream.
                    s.seq=s.base;s.pending=None
                    i=None;s=candidate;p=k
        cold=i is None
        if cold:
            if len(self.refs)>=self.capacity:self.refs.popitem(last=False)
            self.counter+=1;i=self.counter
        else:self.refs.pop(i)
        for _ in range(2):
            t=perf_counter();ack=s.acknowledge(self.link.call(p.data));end=perf_counter()
            self.rows.append(dict(slot=i,cold=cold,seq=p.number,kind=p.kind,rects=p.rects,code=ack.code,
                                  decode_ms=ack.decode_us/1000,model_ms=ack.model_us/1000,other_ms=1e3*(end-t)-(ack.decode_us+ack.model_us)/1000,bytes=len(p.data)+4,encode_ms=1e3*(t-start),rpc_ms=1e3*(end-t),total_ms=1e3*(end-start)))
            if ack.code!=RESYNC:
                self.refs[i]=(surface,s,sketch)
                return ack
            self.recoveries+=1;p=s.prepare(p.image,op,owned=True)
        raise RuntimeError('reference reset failed')
