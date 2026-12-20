"""Original optimizer snapshot format plus Python/NumPy RNG for new checkpoints."""
import copy,random
import numpy as np
import torch
from core import capture as original_capture,restore as original_restore
def capture(model,main,aux,gen):
    return dict(state=original_capture(model,main,aux,gen),python_rng=random.getstate(),numpy_rng=copy.deepcopy(np.random.get_state()))
def restore(value,model,main,aux,gen):
    original_restore(value['state'],model,main,aux,gen);random.setstate(value['python_rng']);np.random.set_state(value['numpy_rng'])
