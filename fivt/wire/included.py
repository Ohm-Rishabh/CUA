"""Private SSH runner for the already provisioned, included Lor Computer. Never creates a VM."""
import argparse
import hashlib
import io
import json
import shlex
import subprocess
import sys
import zipfile
from time import monotonic

from .link import ROOT, Link
from .loop import panel, stats, traces
from .bench import stream

INCLUDED='36ace135-ccdc-4a8d-9a12-c4e9768a600a'


def package():
    # Explicit allowlist. The zip never includes screen samples, results, environment or keys.
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('wire/__init__.py','')
        for name in ['policy.py','codec.py','receiver.py']:
            z.write(ROOT/name,'wire/'+name)
        z.writestr('__main__.py','import sys\nfrom wire.receiver import serve,Sessions\nserve(sys.stdin.buffer,sys.stdout.buffer,Sessions())\n')
    return data.getvalue()


class Included(Link):
    def __init__(self,local):
        super().__init__('local-package' if local else 'included-ssh',INCLUDED)
        self.local=local
    def __enter__(self):
        bundle=package()
        # Bundle first, ping after startup; no read-ahead from the data stream.
        script=f'''import hashlib,os,sys,tempfile,subprocess
with tempfile.TemporaryDirectory(prefix='fivt-') as td:
    b=bytearray()
    while len(b)<{len(bundle)}:
        chunk=os.read(0,{len(bundle)}-len(b))
        if not chunk:sys.exit('truncated receiver bundle')
        b.extend(chunk)
    if hashlib.sha256(b).hexdigest()!={hashlib.sha256(bundle).hexdigest()!r}:sys.exit('receiver bundle mismatch')
    filename=os.path.join(td,'receiver.pyz')
    with open(filename,'xb') as f:f.write(b)
    sys.exit(subprocess.call([sys.executable,'-I','-u',filename],cwd=td))'''
        if self.local:cmd=[sys.executable,'-I','-c',script]
        else:cmd=['lor','ssh',self.vm,'--','exec "$HOME/skydive-bench/.venv/bin/python" -I -c '+shlex.quote(script)]
        self.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=ROOT.parent)
        try:self.p.stdin.write(bundle);self.p.stdin.flush()
        except Exception:
            self.__exit__();raise
        return self


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-package',action='store_true',help='use exactly the same packaged entry point locally with no SSH')
    p.add_argument('--rounds',type=int,default=12);p.add_argument('--quick',action='store_true')
    args=p.parse_args();result={};root=ROOT/'results';root.mkdir(exist_ok=True)
    path=root/('local-package.json' if args.local_package else 'included-ssh.json')
    def save():
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(path)
    t=monotonic()
    with Included(args.local_package) as link:
        link.ping();result.update(link=link.mode,started_ms=1000*(monotonic()-t),ping_ms=stats([link.ping() for _ in range(12)]));save()
        print(result,flush=True)
        if args.rounds:
            result['panel']=panel(link,args.rounds,'move');save()
        if not args.quick:
            for mode in ['zstd','move']:
                result[mode]=traces(link,mode,False);save()
        from replay import sequence
        frames=list(sequence());result['windows']=[]
        for n in [1,4]:
            trial=stream(frames,link,window=n,mux=True);result['windows'].append(trial);print(trial,flush=True);save()
    print('Saved',path)
    if args.rounds and not result['panel']['ok']:raise SystemExit('Panel did not complete; see status in results.')

if __name__=='__main__':main()
