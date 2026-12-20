"""CIFAR adaptations; no pretrained weights or download. Frozen per-architecture controls."""
import math
import torch
from torch import nn

BASE_ARCHITECTURES=('resnet18','resnet34','resnet50','vgg11bn')
ARCHITECTURES=tuple(a+'_'+d for d in ('cifar100','cifar10') for a in BASE_ARCHITECTURES)

class CifarVGG11BN(nn.Module):
    """VGG-A 8-conv BN trunk, global pooling and a smaller3-FC CIFAR head."""
    def __init__(self,num_classes=100):
        super().__init__();layers=[];channels=3
        for item in (64,'M',128,'M',256,256,'M',512,512,'M',512,512,'M'):
            if item=='M':layers.append(nn.MaxPool2d(2,2))
            else:
                layers.extend([nn.Conv2d(channels,item,3,padding=1,bias=True),nn.BatchNorm2d(item),nn.ReLU(inplace=True)])
                channels=item
        self.features=nn.Sequential(*layers);self.avgpool=nn.AdaptiveAvgPool2d((1,1))
        self.classifier=nn.Sequential(nn.Linear(512,512),nn.ReLU(True),nn.Dropout(.5),
            nn.Linear(512,512),nn.ReLU(True),nn.Dropout(.5),nn.Linear(512,num_classes))
        for m in self.modules():
            if isinstance(m,nn.Conv2d):nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu');nn.init.zeros_(m.bias)
            elif isinstance(m,nn.BatchNorm2d):nn.init.ones_(m.weight);nn.init.zeros_(m.bias)
            elif isinstance(m,nn.Linear):nn.init.normal_(m.weight,0,.01);nn.init.zeros_(m.bias)
    def forward(self,x):return self.classifier(self.avgpool(self.features(x)).flatten(1))

def create(task):
    if task not in ARCHITECTURES:raise ValueError(task)
    classes=100 if task.endswith('cifar100') else 10
    if task.startswith('vgg11bn_'):return CifarVGG11BN(classes)
    import torchvision
    builder=getattr(torchvision.models,task.rsplit('_',1)[0])
    model=builder(weights=None,num_classes=classes)
    model.conv1=nn.Conv2d(3,64,3,stride=1,padding=1,bias=False);model.maxpool=nn.Identity()
    return model

def route(model):
    result=[]
    for n,m in model.named_modules():
        if isinstance(m,nn.Conv2d) and math.prod(m.kernel_size)>1 and m.weight.requires_grad:
            if m.groups!=1:raise ValueError('Ungrouped spatial convolution required')
            result.append((n+'.weight',m.weight))
    return result

def describe(model):
    spatial=route(model)
    return dict(total_parameters=sum(p.numel() for p in model.parameters()),
        main_parameters=sum(p.numel() for n,p in spatial),spatial_convolutions=len(spatial),
        all_convolutions=sum(isinstance(m,nn.Conv2d) for m in model.modules()),
        one_by_one_convolutions=sum(isinstance(m,nn.Conv2d) and m.kernel_size==(1,1) for m in model.modules()),
        linear_layers=sum(isinstance(m,nn.Linear) for m in model.modules()),
        routes=[dict(name=n,shape=list(p.shape)) for n,p in spatial])

def expected_names(task):
    task=task.rsplit('_',1)[0]+'_cifar100'
    if task=='resnet18_cifar100':
        return ('conv1.weight',)+tuple(f'layer{s}.{b}.conv{c}.weight' for s in range(1,5) for b in range(2) for c in (1,2))
    if task=='resnet34_cifar100':
        return ('conv1.weight',)+tuple(f'layer{s}.{b}.conv{c}.weight' for s,count in enumerate((3,4,6,3),1) for b in range(count) for c in (1,2))
    if task=='resnet50_cifar100':
        return ('conv1.weight',)+tuple(f'layer{s}.{b}.conv2.weight' for s,count in enumerate((3,4,6,3),1) for b in range(count))
    if task=='vgg11bn_cifar100':return tuple(f'features.{i}.weight' for i in (0,4,8,11,15,18,22,25))
    raise ValueError(task)
