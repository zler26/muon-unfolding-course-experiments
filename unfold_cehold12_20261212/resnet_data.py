"""45k/5k split; cached official test tensors are never exposed to training or Q1."""
import hashlib
from pathlib import Path

from augmentation import augment, cpu_reference


def dataset(task):
    value = task.rsplit('_', 1)[-1]
    if value not in ('cifar10', 'cifar100'):
        raise ValueError(task)
    return value


def cache_path(task):
    from run import CACHE
    return CACHE/('resnet18_'+dataset(task)+'.pt')


def split_indices(labels, classes, seed=20261202):
    import torch
    gen = torch.Generator().manual_seed(seed)
    train, validation = [], []
    per_class = 5000//classes
    for label in range(classes):
        ids = (labels == label).nonzero().flatten()
        if len(ids) != 50000//classes:
            raise AssertionError('Expected balanced CIFAR TRAIN labels')
        order = ids[torch.randperm(len(ids), generator=gen)]
        validation.extend(order[:per_class].tolist())
        train.extend(order[per_class:].tolist())
    train, validation = sorted(train), sorted(validation)
    assert len(train) == 45000 and len(validation) == 5000
    assert not set(train)&set(validation) and set(train)|set(validation) == set(range(50000))
    return dict(train=train, validation=validation, seed=seed, classes=classes)


def load_source(task):
    import torch
    from run import CACHE, read, sha
    path = cache_path(task)
    digest = read(CACHE/'manifest.json')['files'][path.name]
    if sha(path) != digest:
        raise RuntimeError('Offline cache changed: '+str(path))
    value = torch.load(path, map_location='cpu', weights_only=True)
    classes = 100 if dataset(task) == 'cifar100' else 10
    if (len(value['train_images']), len(value['test_images']), len(value['classes'])) != (50000, 10000, classes):
        raise AssertionError('Incomplete CIFAR cache')
    return value, digest


class Loader:
    def __init__(self, task, seed, device):
        import torch
        from run import OUT, read, CONFIG
        source, self.cache_sha256 = load_source(task)
        self.task, self.device = task, device
        split = read(OUT/'splits'/(dataset(task)+'.json'))
        if split != split_indices(source['train_labels'], len(source['classes']), CONFIG['split_seed']):
            raise AssertionError('Pinned stratified split changed')
        self.original_indices = torch.tensor(split['train'], dtype=torch.long)
        self.validation_original_indices = torch.tensor(split['validation'], dtype=torch.long)
        images, labels = source['train_images'][self.original_indices], source['train_labels'][self.original_indices]
        self.reference_source = dict(train_images=images, train_labels=labels, mean=source['mean'], std=source['std'])
        self.mean, self.std = (source[k].to(device).view(1,3,1,1) for k in ('mean','std'))
        self.train_images = images.permute(0,3,1,2).contiguous().to(device).float()/255
        self.train_labels = labels.to(device)
        self.validation_images = source['train_images'][self.validation_original_indices].permute(0,3,1,2).contiguous().to(device).float()/255
        self.validation_labels = source['train_labels'][self.validation_original_indices].to(device)
        self.classes = len(source['classes'])
        self.gen = torch.Generator(device='cpu').manual_seed(10000019+seed)
        self.last_indices = None
        self.split_sha256 = hashlib.sha256((OUT/'splits'/(dataset(task)+'.json')).read_bytes()).hexdigest()
        # No test tensors or test labels are exposed by this training loader.

    def __iter__(self):
        import torch
        order = torch.randperm(len(self.train_images), generator=self.gen)
        for start in range(0, len(order), 256):
            idx = order[start:start+256]
            self.last_indices = idx
            ids = idx.to(self.device)
            shifts = torch.randint(0,9,(len(idx),2),generator=self.gen)
            flips = torch.rand(len(idx),generator=self.gen)<.5
            yield augment(self.train_images[ids],shifts,flips,self.mean,self.std), self.train_labels[ids]


def evaluate_arrays(model, images, labels, mean, std, health, tta=False):
    import torch
    import torch.nn.functional as F
    modes = {n:m.training for n,m in model.named_modules()}
    model.eval()
    correct, seen, loss = 0, 0, 0.
    try:
        with torch.no_grad():
            for start in range(0, len(labels), 256):
                health()
                x = (images[start:start+256]-mean)/std
                y = labels[start:start+256]
                logits = model(x)
                if tta:
                    center = .5*logits+.5*model(x.flip(-1))
                    pad = F.pad(x,(1,1,1,1),mode='reflect')
                    a,b = pad[:,:,0:32,0:32],pad[:,:,2:34,2:34]
                    translated = .25*(model(a)+model(a.flip(-1))+model(b)+model(b.flip(-1)))
                    logits = .5*center+.5*translated
                if not bool(torch.isfinite(logits).all()):
                    raise FloatingPointError('Nonfinite evaluation logits')
                loss += float(F.cross_entropy(logits.float(), y, reduction='sum'))
                correct += int((logits.argmax(1)==y).sum())
                seen += len(y)
    finally:
        for n,m in model.named_modules():
            m.training = modes[n]
    assert seen == len(labels)
    return dict(accuracy=correct/seen, loss=loss/seen, examples=seen)


def validation(model, loader, health):
    return evaluate_arrays(model, loader.validation_images, loader.validation_labels, loader.mean, loader.std, health)


def final_test(model, task, device, health):
    source, _ = load_source(task)
    images = source['test_images'].permute(0,3,1,2).contiguous().to(device).float()/255
    labels = source['test_labels'].to(device)
    mean, std = (source[k].to(device).view(1,3,1,1) for k in ('mean','std'))
    return dict(ordinary=evaluate_arrays(model,images,labels,mean,std,health),
                tta=evaluate_arrays(model,images,labels,mean,std,health,True))
