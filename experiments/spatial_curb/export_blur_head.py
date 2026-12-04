"""Export a selected blur-trained head without changing other runtime weights."""
from pathlib import Path
import argparse,hashlib,json,shutil,torch
from train_spatial import SpatialCurbResidual

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--base-weights',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True);a=ap.parse_args();torch.set_num_threads(4)
 if a.base_weights.resolve()==a.output_dir.resolve():ap.error('Export to a separate bundle before native validation')
 ck=torch.load(a.checkpoint,weights_only=False,map_location='cpu')
 if not ck['blur_selected']['clean_gate_pass']:raise ValueError('Candidate did not preserve clean group counts')
 a.output_dir.mkdir(parents=True,exist_ok=True)
 for source in a.base_weights.iterdir():
  if source.is_file():shutil.copy2(source,a.output_dir/source.name)
 head=SpatialCurbResidual(768).eval();head.load_state_dict(ck['spatial']);example=torch.randn(1,2,384,14,20);traced=torch.jit.trace(head,example);target=a.output_dir/'curb_spatial.pt';traced.save(str(target))
 with torch.inference_mode():
  for _ in range(3):
   sample=torch.randn_like(example)
   if not torch.allclose(head(sample),traced(sample),atol=1e-5,rtol=1e-5):raise RuntimeError('Export parity failed')
 manifest=json.loads((a.base_weights/'manifest.json').read_text());manifest['files']['curb_spatial.pt']={'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()};manifest['blur_training']={'method':'Label-independent paired blur + unchanged STOP/GO supervision + clean-teacher concept consistency','training_items':ck['blur_training_items'],'config':ck['blur_config'],'selected':ck['blur_selected'],'new_videos_2_used_for_training':False};sp=manifest['spatial_curb'];sp['base_selected']=sp.get('base_selected',sp['selected']);sp['base_config']=sp.get('base_config',sp['config']);sp['selected']=ck['blur_selected']['conditions']['clean'];sp['config']=ck['blur_config'];manifest['training_update']={'method':'Blur-robust spatial curb concept continuation','full_data_refit':False,'report':'docs/BLUR_ROBUSTNESS.md'};(a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Exported',a.output_dir,'Native-video validation is required before deployment.')
if __name__=='__main__':main()
