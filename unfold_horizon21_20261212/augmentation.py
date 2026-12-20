"""Hash-traceable original crop, flip and normalization operations."""
def augment(images,shifts,flips,mean,std):
    import torch
    import torch.nn.functional as F
    device=images.device
    n,c=images.shape[:2]
    padded=F.pad(images,(4,4,4,4),mode='constant',value=0)
    shifts=shifts.to(device)
    rows=(torch.arange(32,device=device)[None,:]+shifts[:,0,None]).view(n,1,32,1).expand(n,c,32,40)
    cropped=padded.gather(2,rows)
    cols=(torch.arange(32,device=device)[None,:]+shifts[:,1,None]).view(n,1,1,32).expand(n,c,32,32)
    cropped=cropped.gather(3,cols)
    cropped=torch.where(flips.to(device).view(n,1,1,1),cropped.flip(-1),cropped)
    return ((cropped-mean)/std).contiguous()


def cpu_reference(images,shifts,flips,mean,std):
    """Independent slicing reference for crop→flip→normalization, including zero border."""
    import torch
    import torch.nn.functional as F
    padded=F.pad(images,(4,4,4,4),mode='constant',value=0)
    output=[]
    for i,(sy,sx) in enumerate(shifts.tolist()):
        x=padded[i,:,sy:sy+32,sx:sx+32]
        if bool(flips[i]):
            x=x.flip(-1)
        output.append(x)
    return (torch.stack(output)-mean)/std


