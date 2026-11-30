"""Reproduce the selected all-data adaptation; export without deploying by default."""
from pathlib import Path
import argparse,subprocess,sys,shutil,json,hashlib,os
import torch
REPO=Path(__file__).resolve().parents[2];R=Path(os.environ.get('NESY_DATA_ROOT',REPO.parent/'passing_robot_prototype'));O=R/'robust_day2'

def export_stabilized(snapshot, anchor, output):
    output.mkdir(parents=True,exist_ok=True)
    for p in (REPO/'weights').iterdir():
        if p.is_file():shutil.copy2(p,output/p.name)
    ck=torch.load(snapshot,map_location='cpu',weights_only=False)
    for name,key in [('concepts.pt','model'),('curb.pt','curb')]:
        old=torch.load(anchor/name,map_location='cpu',weights_only=True)['state'];new=ck[key];state={}
        for k,v in old.items():
            adapt=(key=='curb' or k.startswith(('curb.','white_line_head.','looking_at_crossing.')))
            state[k]=.5*v+.5*new[k] if adapt and v.is_floating_point() else v
        torch.save({'format_version':1,'state':state},output/name)
    manifest=json.loads((anchor/'manifest.json').read_text())
    for name in ['concepts.pt','curb.pt']:manifest['files'][name]={'bytes':(output/name).stat().st_size,'sha256':hashlib.sha256((output/name).read_bytes()).hexdigest()}
    manifest['training_update']={'base_commit':'a855d73','method':'Three training views: clean, geometric/photometric, ground-shadow. Layer4 visual adaptation with frozen fusion heads, BN statistics and signal/relevance/depth branches; EMA 0.99.','items':5815,'Day2_GO_training_frames':0,'validation_scope':'Six Day2 clips excluded during recipe validation; included only in fixed-epoch all-data refit. Validation recipe results are not held-out results for the final fit.','deployment_stabilization':'50% compatible-parameter average with a855d73 for curb/white-line/crossing branches; signal color, relevance, depth_context and depth student retained exactly. One runtime model.','seed':20261202,'epochs':5,'schedule_epochs':30,'runtime_architecture_changed':False}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return output

def main():
    p=argparse.ArgumentParser();p.add_argument('--reuse-completed',action='store_true');p.add_argument('--deploy',action='store_true');a=p.parse_args([x for x in sys.argv[1:] if x!='--robust-layer4'])
    if not a.reuse_completed:
        subprocess.run([sys.executable,str(Path(__file__).with_name('train.py')),'--name','full_combined','--init','baseline_seed2','--seed','20261202','--cache-name','combined_cache.pt','--train-map','layer3_combined.npy','--epochs','5','--schedule-epochs','30','--encoder-lr','1e-5','--head-lr','1e-4','--l2sp','.5','--new-weight','3','--stop-weight','2','--ema','.99','--freeze-fusion','--full'],check=True)
    out=export_stabilized(O/'full_combined.pt',O/'anchor_a855',O/'reproduced_weights')
    from nesy_stop_go.features import Perception
    perc=Perception(out,device='cuda',verify=True,signal_tiles=True)
    if a.deploy:
        audit=json.loads((O/'final_native_audit.json').read_text())
        for rec in ['102202','104953']:
            if audit['results'][rec+':GO']['fraction']<.98:raise RuntimeError('GO audit gate failed')
        # Never reuse an audit from different weights.
        expected=audit.get('weights_sha256',{});actual={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.pt')}
        if not expected or expected!=actual:raise RuntimeError('Run final_native_audit.py on these exact exported weights first')
        for rec,minimum in [('102202',1.),('104953',123/126)]:
            if audit['results'][rec+':STOP']['fraction']<minimum:raise RuntimeError('STOP audit gate failed')
        for name in ['concepts.pt','curb.pt','manifest.json']:
            tmp=REPO/'weights'/('.next_'+name);shutil.copy2(out/name,tmp);os.replace(tmp,REPO/'weights'/name)
        Perception(REPO/'weights',device='cuda',verify=True,signal_tiles=True)
    print(out)
if __name__=='__main__':main()
