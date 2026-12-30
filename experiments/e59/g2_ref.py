import os, sys, json, numpy as np, torch
ROOT='/home/bigattichouse/workspace/morsel'; sys.path.insert(0, ROOT)
from src import morse
import importlib.util
sp = importlib.util.spec_from_file_location('tmg', ROOT + '/scripts/train_morse_gemma.py'); tmg = importlib.util.module_from_spec(sp); sp.loader.exec_module(tmg)
S = sys.argv[1]; N = 180
torch.set_num_threads(4)
st = torch.load(ROOT + '/runs/g2/checkpoint.pt', map_location='cpu', weights_only=False)
body, norm, embed, head, cfg = tmg.load_model(ROOT + '/../model/morsel-gemma-270m', 'cpu', torch.float32)
m = tmg.Interface(body, norm, embed, head, 8.0); m.load_state_dict(st['body']); m.eval()
prompts = ["once upon a time ", "the little dog ", "she was very happy because ", "tom and his mom went to the ", "the sun was "]
fp = open(S + '/g2_prompts.ids', 'w'); outs = []
with torch.no_grad():
    for p in prompts:
        seq = [int(s) for s in morse.encode(p)]; fp.write(' '.join(map(str, seq)) + '\n'); n0 = len(seq)
        for _ in range(N):
            x = torch.tensor([seq]); seq.append(int(m.scores(m.through_body(m.look_up(x)))[0, -1].argmax()))
        outs.append(seq[n0:])
open(S + '/g2_ref.ids', 'w').write(''.join(' '.join(map(str, o)) + '\n' for o in outs))
print('done', [len(morse.encode(p)) for p in prompts])
