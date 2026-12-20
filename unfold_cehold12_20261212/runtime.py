"""Only pinned original epoch5 snapshots; no reuse from previous negative protocols."""
from pathlib import Path
from util import HERE,read,sha

def reuse_catalog(opt,algorithm_id):return {}

def configure(job):
    from run import CONFIG as c,OPT as opt,PINS
    import torch,torch_npu,torchvision,random,numpy as np
    from core import digest
    from multi_models import create,expected_names
    from engine import optimizers,capture,restore
    from trainer import fresh_policy
    from resnet_data import Loader
    if torch.__version__.split('+')[0]!='2.5.1' or str(torch_npu.__version__)!='2.5.1' or torchvision.__version__.split('+')[0]!='0.20.1':raise RuntimeError('Requires2.5.1/2.5.1/0.20.1')
    card=job['card'];seed=job['seed'];task=job['task'];torch.set_num_threads(2);torch.npu.set_device(card);torch.npu.set_per_process_memory_fraction(opt['allocator_fraction'],card)
    torch.npu.conv.allow_hf32=False;torch.npu.matmul.allow_hf32=False
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.npu.manual_seed(seed)
    m=create(task).to('npu:'+str(card));a,b=optimizers(m,seed);l=Loader(task,seed,next(m.parameters()).device)
    if tuple(a.named)!=expected_names(task) or digest({n:tuple(p.shape) for n,p in m.named_parameters()})!=read(HERE/'MODEL_MANIFEST.json')[task]['parameter_shapes_sha256']:raise AssertionError('Model route differs')
    pin=next(p for p in PINS['prefixes'] if p['task']==task and p['seed']==seed)
    if sha(Path(pin['path']))!=pin['sha256']:raise AssertionError('Snapshot bytes differ')
    v=torch.load(pin['path'],map_location='cpu',weights_only=False)
    if digest(v)!=pin['state_sha256'] or v['updates']!=c['prefix'] or v['task']!=task or v['seed']!=seed or v['method']!='muon_raw' or v['source_manifest_sha256']!=PINS['old_manifest_sha256']:raise AssertionError('Snapshot protocol differs')
    prov=PINS['input_provenance']['cifar100']
    if v['data_identity']!=dict(cache=l.cache_sha256,split=l.split_sha256) or l.cache_sha256!=prov['cache_sha256'] or l.split_sha256!=prov['split_sha256']:raise AssertionError('Data identity differs')
    restore(v,m,a,b,l)
    if digest(capture(m,a,b,l))!=digest({k:v[k] for k in ('state','python_rng','numpy_rng','policy_state')}):raise AssertionError('Initial restore mismatch')
    origin=dict(kind='original_epoch5',original_prefix=dict(**pin,model_sha256=digest(v['state']['model'])),reused_short=None)
    fresh_policy(a)
    return m,a,b,l,origin,None
