import unittest
import numpy as np
from .codec import ACT,CLICK,VERIFY,Invalid
from .sender import Sender
from .receiver import Sessions
from .pipeline import Upload
from .reuse import References
from .test_streaming import MemoryLink
from .test_wire import image
from .race import controls,stress
from .policy import decide

class Reconstruction(unittest.TestCase):
    def test_restart_foreign_and_collision(self):
        link=MemoryLink();m=References(link);a=image()
        m.sketch=lambda im:np.zeros(5,np.uint32)
        for i in range(14):
            a[75,i*2,0]^=3
            if i==5:link.service=Sessions()
            r=m.send('x',a,ACT);self.assertEqual(r.code,CLICK)
            np.testing.assert_array_equal(link.service.sessions[r.stream].cache.canvas,a)
        self.assertEqual(m.recoveries,1)
        b=m.send('different surface',a,ACT);self.assertNotEqual(b.stream,r.stream)
    def test_model_damage_is_relative_to_last_call(self):
        # An adapter consuming only damage must not miss an unobserved VERIFY frame
        # or mistake a delta relative to an older matching window for a temporal delta.
        cache=np.zeros_like(image());calls=[]
        def incremental(obs):
            for x,y,w,h in obs.damage:cache[y:y+h,x:x+w]=obs.pixels[y:y+h,x:x+w]
            np.testing.assert_array_equal(cache,obs.pixels);calls.append(obs.stream)
            return decide(cache)
        link=MemoryLink();link.service=Sessions(incremental);m=References(link)
        for i,(_,im,_,_) in enumerate(controls(60)):
            r=m.send(0,im,VERIFY if i%7==1 else ACT)
            if i%7!=1:self.assertEqual((r.x,r.y),decide(im))
        self.assertGreater(len(set(calls)),1)
        s=Sender();a=image()
        for i,op in enumerate((ACT,VERIFY,ACT,ACT)):
            a[i,i,0]^=1;s.acknowledge(link.call(s.prepare(a,op).data))
    def test_keyframe_churn(self):
        link=MemoryLink();m=References(link)
        for _,a,_,_ in stress(10):m.send('x',a)
        self.assertEqual(sum(r['cold'] for r in m.rows),1)
    def test_action_inflight_recovery(self):
        for fault in range(2,6):
            for separate in [False,True]:
                link=MemoryLink(fault);p=Upload(link);a=image()
                for i in range(4):
                    a[i,2,0]^=1;p.put('a',a,i)
                b=a.copy();b[-1,-1,2]^=8
                result=p.action_barrier('b' if separate else 'a',b,overlap=True)
                self.assertEqual(result.code,CLICK);self.assertEqual((result.x,result.y),decide(b))
                self.assertFalse(link.data);self.assertEqual(p.acked,4)
                np.testing.assert_array_equal(link.service.sessions[result.stream].cache.canvas,b)
    def test_out_of_order_and_expiry(self):
        link=MemoryLink();p=Upload(link);a=image();p.put(1,a,0);p.put(1,a,1);link.data.reverse()
        with self.assertRaises(Invalid):p.action_barrier(1,a,overlap=True)
        with self.assertRaises(Invalid):Upload(MemoryLink()).action_barrier(1,a,overlap=True,max_age_ms=0)

if __name__=='__main__':unittest.main()
