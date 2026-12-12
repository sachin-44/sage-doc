# Dry run of notebooks/kaggle_page_rankings.ipynb with stub models over the real data (run from a dir with mmlb/ and ldu/ symlinks).
import json
nb=json.load(open('/tmp/sage-doc-repo/notebooks/kaggle_page_rankings.ipynb'))
cells=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
setup=cells[2]
stub='''
import numpy as np, torch
dev = "cpu"
class _P:
    def process_images(self, ims): self.n=len(ims); return self
    def process_queries(self, qs): self.n=1; return self
    def to(self, d): return self
    def keys(self): return ['n']
    def __getitem__(self,k): return self.n
    def score_multi_vector(self, q, ps): return torch.rand(1, len(ps))
proc=_P()
def col(n): return torch.zeros(n, 3, 4)
class _B:
    def encode(self, t, **k): return np.random.rand(len(t), 8).astype("float32")
bge=_B()
'''
setup=setup.split('from colpali_engine')[0]+stub+'def pages_of'+setup.split('def pages_of',1)[1]
setup=setup.replace('dpi=100','dpi=8')
g={}
exec(cells[1].split('def robust_download')[0], g)
exec(setup, g)
g['torch'].cuda.empty_cache=lambda: None
exec(cells[3], g)
exec(cells[4], g)
o=json.load(open('rankings.json')); print(len(o['mmlongbench']), len(o['longdocurl']), o['failed'])
