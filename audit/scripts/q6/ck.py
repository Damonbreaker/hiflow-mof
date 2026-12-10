import torch,sys,json
sys.path.insert(0,'/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/after_break/ablation_32_seq_phys_chunk_cfm')
b=torch.load('/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/release_repo/hiflow-mof/checkpoints/shcf.pt',map_location='cpu',weights_only=False)
print({k:(v if not isinstance(v,dict) else '<dict>') for k,v in b.items() if k!='state_dict'})
print(json.dumps(b.get('cfg'),indent=1))
sd=b['state_dict'];print('params(state_dict float)',sum(v.numel() for v in sd.values() if v.is_floating_point()))
from seq_flow import SeqPhysFlow,FlowConfig
for h,l in [(128,4),(192,6)]:
  m=SeqPhysFlow(FlowConfig(hidden=h,layers=l));print(h,l,sum(p.numel() for p in m.parameters()))
