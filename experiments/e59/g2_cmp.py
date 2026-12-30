import sys, numpy as np, torch
ROOT='/home/bigattichouse/workspace/morsel'; sys.path.insert(0, ROOT)
import importlib.util
sp = importlib.util.spec_from_file_location('tmg', ROOT + '/scripts/train_morse_gemma.py'); tmg = importlib.util.module_from_spec(sp); sp.loader.exec_module(tmg)
S=sys.argv[1]; torch.set_num_threads(4)
st = torch.load(ROOT + '/runs/g2/checkpoint.pt', map_location='cpu', weights_only=False)
body, norm, embed, head, cfg = tmg.load_model(ROOT + '/../model/morsel-gemma-270m', 'cpu', torch.float32)
m = tmg.Interface(body, norm, embed, head, 8.0); m.load_state_dict(st['body']); m.eval()
ids=[int(x) for x in open(S+'/p0.txt').read().split()]
with torch.no_grad(): r=m.scores(m.through_body(m.look_up(torch.tensor([ids]))))[0].numpy()
q=np.fromfile(S+'/p0_q3.f32',np.float32).reshape(-1,4)
print(r.shape,q.shape)
n=min(len(r),len(q)); r=r[:n]; q=q[:n]
for i in [0,1,2,5,10,20,40,80]: print(i, np.round(r[i],2), np.round(q[i],2))
print('argmax agree', (r.argmax(1)==q.argmax(1)).mean(), 'max abs diff', np.abs(r-q).max())
