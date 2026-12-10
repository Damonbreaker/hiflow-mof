import sys,torch,math
sys.path.insert(0,'/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/after_break/ablation_32_seq_phys_chunk_cfm')
sys.path.insert(0,'/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/after_break/paper_artifacts')
from seq_flow import SeqPhysFlow
torch.manual_seed(0)
b=torch.load('/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/release_repo/hiflow-mof/checkpoints/shcf.pt',map_location='cpu',weights_only=False)
m=SeqPhysFlow.load_bundle('/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/release_repo/hiflow-mof/checkpoints/shcf.pt').eval()
B,N=1,30
z=torch.randint(1,30,(B,N));x=torch.randn(B,N,3)*2.5
halo=torch.zeros(B,N,dtype=torch.bool);halo[:,20:]=True;valid=torch.ones(B,N,dtype=torch.bool)
k=torch.tensor([1]);t=torch.tensor([0.4]);y=torch.tensor([0.3])
v=m.net(z,x,halo,valid,k,t,y)
q,_=torch.linalg.qr(torch.randn(3,3));
v2=m.net(z,x@q.T+5.0,halo,valid,k,t,y)
print('equiv err',(v2-v@q.T).abs().max().item(),'halo v max',v[0,20:].abs().max().item())
# projection test
import importlib; 
sys.modules['ase']  # stub
import ast
src=open('/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/after_break/paper_artifacts/ablation_hardflow_ab32.py').read()
tree=ast.parse(src);fn=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='project_min_dist'][0]
ns={'torch':torch};exec(compile(ast.Module([fn],[]),'p','exec'),ns);project_min_dist=ns['project_min_dist']
xx=torch.tensor([[[0,0,0],[0.5,0,0],[3,0,0]]],dtype=torch.float32)
act=torch.tensor([[True,True,False]]);val=torch.ones(1,3,dtype=torch.bool)
yy=project_min_dist(xx,act,val,d_min=0.85)
print('active-active 0.5A pair ->',(yy[0,0]-yy[0,1]).norm().item())
xx=torch.tensor([[[0,0,0],[0.5,0,0],[3,0,0]]],dtype=torch.float32)
act=torch.tensor([[True,False,False]])
yy=project_min_dist(xx,act,val,d_min=0.85);print('active-halo 0.5A pair ->',(yy[0,0]-yy[0,1]).norm().item())
