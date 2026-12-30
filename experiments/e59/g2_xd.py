import sys, numpy as np, torch, collections
ROOT='/home/bigattichouse/workspace/morsel'; sys.path.insert(0, ROOT)
import importlib.util
sp = importlib.util.spec_from_file_location('tmg', ROOT + '/scripts/train_morse_gemma.py'); tmg = importlib.util.module_from_spec(sp); sp.loader.exec_module(tmg)
S=sys.argv[1]; torch.set_num_threads(4)
st = torch.load(ROOT + '/runs/g2/checkpoint.pt', map_location='cpu', weights_only=False)
body, norm, embed, head, cfg = tmg.load_model(ROOT + '/../model/morsel-gemma-270m', 'cpu', torch.float32)
m = tmg.Interface(body, norm, embed, head, 8.0); m.load_state_dict(st['body']); m.eval()
H = collections.defaultdict(list)
def hook(name):
    def f(mod, inp, out):
        x = inp[0][0].numpy(); n, c = x.shape
        a = np.abs(x.reshape(n, c // 32, 32)).max(2) / 127
        e = np.floor(np.log2(np.where(a > 0, a, np.nan)))
        H[name.split('.')[-1]].append(np.nanmax(e, 1) - np.nanmin(e, 1))
        H['zero_blocks_' + name.split('.')[-1]].append((a == 0).sum(1))
    return f
for n, mod in body.named_modules():
    if isinstance(mod, torch.nn.Linear): mod.register_forward_hook(hook(n))
ids = [int(x) for x in open(S + '/p0.txt').read().split()]
with torch.no_grad(): m.through_body(m.look_up(torch.tensor([ids])))
for k, v in sorted(H.items()):
    v = np.concatenate(v)
    print(k, 'max', np.nanmax(v), 'p99', np.nanpercentile(v, 99), 'mean', round(float(np.nanmean(v)), 2))
