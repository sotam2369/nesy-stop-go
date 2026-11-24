import argparse,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,default=Path('weights'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(a.output,'w:gz') as t:
    for path in sorted(a.weights.iterdir()):
        if path.is_file() and path.suffix in ['.pt','.json','.md']:t.add(path,arcname='weights/'+path.name)
print(a.output)
