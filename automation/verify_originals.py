#!/usr/bin/env python3
"""Read-only comparison with the pre-development inventory."""
from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parent
manifest=json.loads((root/'inspection/original_sha256.json').read_text())
changed=[]
for name,expected in manifest.items():
    path=root.parent/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        changed.append(name)
report=dict(checked=len(manifest),changed_or_missing=changed,passed=not changed)
print(json.dumps(report,indent=2))
sys.exit(bool(changed))
