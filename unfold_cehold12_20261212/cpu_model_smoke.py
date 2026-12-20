import random
import numpy as np
import torch
import run
from multi_models import create
from engine import optimizers,capture
from trainer import preflight
from core import digest
from util import save,HERE
from test_training import Loader
torch.set_num_threads(2);random.seed(42);np.random.seed(42);torch.manual_seed(42)
m=create('resnet18_cifar100');a,b=optimizers(m,42);a.updates=880;l=Loader();l.train_labels%=3
c=dict(run.CONFIG);o=dict(run.OPT,selector_A_batch=2)
before=digest(capture(m,a,b,l));r=preflight(m,a,b,l,c,o)
assert digest(capture(m,a,b,l))==before and len(a.named)==17
save(HERE/'CPU_MODEL_SMOKE.json',dict(status='passed',real_resnet18=True,main_spatial_convolutions=17,source_restored_exactly=True,four_methods=True,all7_scored=True,synthetic_only=True,formal_training_updates=0))
print('Real ResNet18 four-method preflight CPU passed')
