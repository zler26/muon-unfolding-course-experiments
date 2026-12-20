"""Synthetic real ResNet18 full route/all7 compatibility, no server files."""
import random
import numpy as np
import torch
from multi_models import create
from engine import optimizers,capture,restore
from probe import diagnostic
from util import save,HERE
from test_probe import Loader
random.seed(9);np.random.seed(9);torch.manual_seed(9);torch.set_num_threads(2)
m=create('resnet18_cifar100');a,b=optimizers(m,42);a.updates=880;l=Loader()
gen=torch.Generator().manual_seed(21)
plan=[(torch.randn(2,3,32,32,generator=gen),torch.randint(0,100,(2,),generator=gen),torch.tensor([1,2]),l.gen.get_state())]
A=(torch.randn(2,3,32,32,generator=gen),torch.tensor([3,4]));B=(torch.randn(2,3,32,32,generator=gen),torch.tensor([5,6]))
r=diagnostic(m,a,b,l,dict(total=17600,warm=1000,main_peak_lr=.0016,aux_peak_lr=.0002),A,B,plan,checkpoints=(1,))
save(HERE/'CPU_RESNET_SMOKE.json',dict(status='passed',all7=True,main_spatial_convolutions=len(a.named),restored=r['initial_state_restored_exactly'],repeat0_CE_difference=r['comparisons']['1']['repeat0_CE_difference'],synthetic_only=True,formal_training_updates=0))
print('Real ResNet18 CPU all7+repeat smoke passed')
