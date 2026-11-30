"""Reconstruct known STOP intervals from the audited cache's source filenames."""
from pathlib import Path
import os,re,json

def intervals():
    root=Path(os.environ.get('NESY_DATA_ROOT',Path(__file__).resolve().parents[3]/'passing_robot_prototype'))
    rows=json.loads((root/'robust_day2/source_manifest.json').read_text())
    names={Path(r['video']).name for r in rows if r['cat'].startswith('new_')}
    if len(names)!=16:
        raise ValueError('Expected all 16 Day 2 STOP clip filenames to protect validation contexts')
    result={x:[] for x in ['102202','104953']}
    for name in sorted(names):
        times=re.findall(r'(\d+)m(\d+)s',name)
        start,end=[60*int(m)+int(s) for m,s in times[:2]]
        result['104953' if name.startswith('104953-') else '102202'].append((start,end,name))
    return result
