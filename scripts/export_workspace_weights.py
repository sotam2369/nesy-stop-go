"""One-time export for this experiment; the installed runtime never reads the workspace."""
import argparse, hashlib, json, shutil
from pathlib import Path
import torch

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resnet', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for source, name in [(a.workspace/'final_version_v2/model.pt', 'concepts.pt'), (a.workspace/'curb_seam_refinement/curb_model.pt', 'curb.pt')]:
        ck = torch.load(source, map_location='cpu', weights_only=False)
        torch.save({'format_version': 1, 'state': ck['state']}, a.output/name)
    shutil.copyfile(a.resnet, a.output/'resnet18.pt')
    shutil.copyfile(a.workspace/'yolo_signal_full_960_gpu/weights/best.pt', a.output/'detector.pt')
    files = {}
    for path in sorted(a.output.glob('*.pt')):
        files[path.name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size}
    (a.output/'manifest.json').write_text(json.dumps({'format_version': 1, 'files': files, 'source_model_sha256': hashlib.sha256((a.workspace/'final_version_v2/model.pt').read_bytes()).hexdigest(), 'camera': 'Single c2 camera, November 2026 experiment; depth scale is camera/domain specific.'}, indent=2)+'\n')
    print(json.dumps(files, indent=2))
if __name__ == '__main__':
    main()
