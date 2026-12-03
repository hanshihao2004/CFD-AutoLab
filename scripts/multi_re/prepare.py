import argparse,json
from common import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','full'],default='pilot');p.add_argument('--benchmark',action='store_true');a=p.parse_args();c=protocol()
    values=c['pilot']['train']+c['pilot']['validation'] if a.phase=='pilot' else c['split']['train']+c['split']['validation']
    if a.benchmark:values=c['pilot']['benchmark'] if a.phase=='pilot' else c['split']['interpolation']+c['split']['extrapolation']
    records=[prepare_one(r,allow_benchmark=a.benchmark) for r in sorted(set(values))]
    writejson(DATA/(a.phase+('_benchmark' if a.benchmark else '_development')+'_manifest.json'),records)
    print(json.dumps(records,indent=2))
if __name__=='__main__':main()
