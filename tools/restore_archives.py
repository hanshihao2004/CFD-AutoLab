from pathlib import Path
import json,hashlib,shutil,argparse
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();m=json.loads((a.directory/'archive_manifest.json').read_text())
for bundle in m['bundles']:
    target=a.directory/bundle['archive'];total=hashlib.sha256()
    for part in bundle['parts']:
        path=a.directory/part['file'];h=hashlib.sha256()
        with path.open('rb') as source:
            for block in iter(lambda:source.read(1024*1024),b''):h.update(block)
        assert path.stat().st_size==part['bytes'] and h.hexdigest()==part['sha256'],path
    with target.open('xb') as dest:
        for part in bundle['parts']:
            with (a.directory/part['file']).open('rb') as source:
                for block in iter(lambda:source.read(1024*1024),b''):dest.write(block);total.update(block)
    assert total.hexdigest()==bundle['sha256'],target
    print('Verified',target)
print('Extract each verified tar.gz into a new directory; preserve your existing project.')
