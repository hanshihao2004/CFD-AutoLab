from pathlib import Path
import sys,os
for flag,key in [('--run-id','CFD_MULTI_RE_RUN_ID'),('--protocol','CFD_MULTI_RE_PROTOCOL')]:
    if flag in sys.argv:
        i=sys.argv.index(flag)
        if i+1>=len(sys.argv):raise SystemExit(flag+' requires a value')
        os.environ[key]=sys.argv[i+1];del sys.argv[i:i+2]
sys.path.insert(0,str(Path(__file__).parent/'multi_re'))
from benchmark import main
if __name__=='__main__': main()
