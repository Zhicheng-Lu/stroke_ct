import argparse
import csv
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import (load_manifest, SegmentationDataset, ClassificationDataset,
                     classification_collate, normalize_ct)
from model import StrokeTransformer, lesion_volume_ml


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


# def seg_loss(logits, masks, subtype, valid):
#     # logits B,2,D,H,W. Select only the annotated pathology-specific head.
#     b,_,d,h,w = logits.shape
#     # Stroke-positive scans supervise their pathology channel.
#     # Confirmed controls (subtype=0) supervise BOTH channels as background.
#     channel_valid = torch.stack((subtype != 2, subtype != 1), dim=1)
#     voxel_valid = valid[:, None, :, None, None] & channel_valid[:, :, None, None, None]
#     target = masks[:, None].float().expand_as(logits)
#     bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
#     bce = (bce * voxel_valid).sum() / (voxel_valid.sum() * h * w).clamp_min(1)
#     prob = logits.sigmoid() * voxel_valid
#     truth = target * voxel_valid
#     intersection = (prob * truth).sum(dim=(2, 3, 4))
#     denominator = prob.sum(dim=(2, 3, 4)) + truth.sum(dim=(2, 3, 4))
#     dice = (2 * intersection + 1) / (denominator + 1)
#     return bce + ((1 - dice) * channel_valid).sum() / channel_valid.sum().clamp_min(1)

def seg_loss(logits, masks, subtype, valid):
    # logits: [B, 2, D, H, W]
    # subtype: 0=normal, 1=ischemic, 2=hemorrhagic

    b, _, d, h, w = logits.shape
    voxel_valid = valid[:, :, None, None].expand(b, d, h, w)

    alpha = 0.6  # False-positive penalty
    beta = 0.4   # False-negative penalty
    eps = 1.0

    losses = []

    for i in range(b):
        # Normal controls supervise both segmentation channels.
        channels = [0, 1] if subtype[i].item() == 0 else [subtype[i].item() - 1]

        for channel in channels:
            logit = logits[i, channel]
            target = masks[i].float()
            mask_valid = voxel_valid[i].float()

            bce = F.binary_cross_entropy_with_logits(
                logit, target, reduction='none'
            )
            bce = (bce * mask_valid).sum() / mask_valid.sum().clamp_min(1)

            prob = logit.sigmoid() * mask_valid
            truth = target * mask_valid

            tp = (prob * truth).sum()
            fp = (prob * (1 - truth)).sum()
            fn = ((1 - prob) * truth).sum()

            tversky = (tp + eps) / (
                tp + alpha * fp + beta * fn + eps
            )

            losses.append(bce + (1 - tversky))

    return torch.stack(losses).mean()



def train_seg_epoch(model,loader,opt,device,scaler,amp_enabled):
    model.train(); losses=[]
    for batch in loader:
        x=batch['image'].to(device); y=batch['mask'].to(device)
        subtype=batch['subtype'].to(device); valid=batch['valid'].to(device)
        spacing=batch['spacing_z'].to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = model(x, spacing_z=spacing, valid=valid)

        logits = out['seg_logits'].float()

        if not torch.isfinite(logits).all():
            raise RuntimeError(
                f'Non-finite model logits! '
                f'input_range=({x.min().item():.4f}, {x.max().item():.4f}), '
                f'spacing_z={spacing.tolist()}, '
                f'subtype={subtype.tolist()}'
            )

        # Compute the entire loss outside autocast.
        with torch.autocast(device_type=device.type, enabled=False):
            loss = seg_loss(logits, y, subtype, valid)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f'Non-finite segmentation loss! '
                f'logit_range=({logits.min().item():.4f}, {logits.max().item():.4f}), '
                f'target_positive={y.sum().item()}'
            )

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def validate_seg_patches(model,loader,device,amp_enabled=False):
    # Development monitoring only. NOT the paper's final full-volume test.
    model.eval(); scores=[]
    for batch in loader:
        x=batch['image'].to(device); y=batch['mask'].to(device)
        sub=batch['subtype'].to(device); valid=batch['valid'].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out=model(x,spacing_z=batch['spacing_z'].to(device),valid=valid)
        positive_idx = (sub - 1).clamp_min(0)
        pred=(out['seg_logits'][torch.arange(x.shape[0],device=device),positive_idx].sigmoid()>.5)
        v=valid[:,:,None,None]
        for i in range(x.shape[0]):
            if sub[i].item() == 0:
                # Controls are tracked separately, not mixed into lesion Dice.
                continue
            p=pred[i]&v[i]; t=y[i].bool()&v[i]
            scores.append((2*(p&t).sum().item()+1)/(p.sum().item()+t.sum().item()+1))
    return float(np.mean(scores))


def train_cls_epoch(model,loader,opt,device):
    model.train(); losses=[]
    for batch in loader:
        opt.zero_grad(set_to_none=True)
        out=model(batch['image'].to(device),positions=batch['positions'].to(device),
                  valid=batch['valid'].to(device),return_seg=False)
        loss=F.cross_entropy(out['cls_logits'],batch['label'].to(device))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def validate_cls(model,loader,device):
    model.eval(); n=correct=0
    for batch in loader:
        out=model(batch['image'].to(device),positions=batch['positions'].to(device),
                  valid=batch['valid'].to(device),return_seg=False)
        pred=out['cls_logits'].argmax(1).cpu()
        correct+=(pred==batch['label']).sum().item(); n+=len(pred)
    return correct/max(1,n)


@torch.no_grad()
def predict_volume(model,image_path,spacing_z,subtype,device,xy_spacing=0.5,
                   tile=256,depth=16,overlap=0.5, threshold=0.5):
    """Full-volume tiled inference; preserves original H,W,D geometry.
    subtype must be a known integer 1 (ischemic) or 2 (hemorrhagic).
    """
    model.eval()
    raw=np.load(image_path,mmap_mode='r')
    h,w,d=raw.shape
    accum=np.zeros((h,w,d),np.float32)
    counts=np.zeros((h,w,d),np.float32)
    def starts(n,size):
        if n<=size:return [0]
        step=max(1,int(size*(1-overlap)))
        return sorted(set(list(range(0,n-size+1,step))+[n-size]))
    for z in starts(d,depth):
        for y in starts(h,tile):
            for x in starts(w,tile):
                p=np.asarray(raw[y:y+tile,x:x+tile,z:z+depth])
                hh,ww,dd=p.shape
                p=np.pad(p,((0,tile-hh),(0,tile-ww),(0,depth-dd)),constant_values=-100)
                p=normalize_ct(p).transpose(2,3,0,1).copy()
                inp=torch.from_numpy(p[None]).float().to(device)
                valid=torch.arange(depth,device=device)[None,:]<dd
                out=model(inp,spacing_z=torch.tensor([spacing_z],device=device),valid=valid)
                prob=out['seg_logits'][0,subtype-1,:dd,:hh,:ww].sigmoid().cpu().numpy()
                accum[y:y+hh,x:x+ww,z:z+dd]+=prob.transpose(1,2,0)
                counts[y:y+hh,x:x+ww,z:z+dd]+=1
    # mask=(accum/np.maximum(counts,1)>.5).astype(np.uint8)
    # return mask,lesion_volume_ml(mask,xy_spacing,spacing_z)
    prob=accum/np.maximum(counts,1)

    # Fixed 0.5 threshold; no diagnostic threshold sweep.
    # print(f'Probability min: {prob.min():.6f}')
    mask=(prob>threshold).astype(np.uint8)

    return mask,lesion_volume_ml(mask,xy_spacing,spacing_z)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True)
    p.add_argument('--task',choices=['seg','cls','both'],default='seg')
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--patch',type=int,default=256)
    p.add_argument('--depth',type=int,default=16)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--num-workers',type=int,default=0)
    p.add_argument('--checkpoint',default='best.pt')
    p.add_argument('--resume',default=None,help='Checkpoint to continue training from')
    p.add_argument('--pretrained',action='store_true',help='Initialise V3 ResNet18 with ImageNet weights (new training only)')
    p.add_argument('--chunk-size',type=int,default=2,help='Slices per encoder/decoder chunk')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--predict-image',default=None)
    p.add_argument('--predict-spacing-z',type=float,default=None)
    p.add_argument('--predict-subtype',choices=['ischemic','hemorrhagic'],default=None)
    args=p.parse_args()
    seed_all(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=StrokeTransformer(pretrained=args.pretrained and not args.resume and not args.predict_image, chunk_size=args.chunk_size).to(device)
    if args.predict_image:
        if args.predict_spacing_z is None or args.predict_subtype is None:
            p.error('--predict-image requires --predict-spacing-z and --predict-subtype')
        state=torch.load(args.checkpoint,map_location=device,weights_only=True)
        model.load_state_dict(state['model'])
        subtype={'ischemic':1,'hemorrhagic':2}[args.predict_subtype]
        mask,volume=predict_volume(model,args.predict_image,args.predict_spacing_z,subtype,device,
                                   tile=args.patch,depth=args.depth)
        path=str(Path(args.predict_image).with_suffix(''))+'_pred.npy'
        np.save(path,mask)
        print(f'Saved {path}; lesion volume: {volume:.2f} mL')
        return
    rows=load_manifest(args.manifest)
    # Classification cannot be trained meaningfully without all three classes.
    if args.task in ('cls','both'):
        classes={r['subtype'] for r in rows if r['split']=='train'}
        if classes != {'normal','ischemic','hemorrhagic'}:
            raise ValueError('Classification needs training scans of normal, ischemic AND hemorrhagic classes')
    seg_train=seg_val=cls_train=cls_val=None
    if args.task in ('seg','both'):
        seg_train=DataLoader(SegmentationDataset(rows,'train',args.patch,args.depth,augment=True),
                             batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers)
        seg_val=DataLoader(SegmentationDataset(rows,'val',args.patch,args.depth,
                                                samples_per_scan=2,augment=False),
                           batch_size=args.batch_size,num_workers=args.num_workers)
    if args.task in ('cls','both'):
        cls_train=DataLoader(ClassificationDataset(rows,'train',size=args.patch),
                             batch_size=1,shuffle=True,collate_fn=classification_collate,
                             num_workers=args.num_workers)
        cls_val=DataLoader(ClassificationDataset(rows,'val',size=args.patch),
                           batch_size=1,collate_fn=classification_collate,num_workers=args.num_workers)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-2)
    scaler=torch.amp.GradScaler('cuda', enabled=False)
    best=-float('inf')
    start_epoch=0
    if args.resume:
        state=torch.load(args.resume,map_location=device,weights_only=True)
        model.load_state_dict(state['model'])
        start_epoch=int(state.get('epoch',0))
        if 'optimizer' in state:
            opt.load_state_dict(state['optimizer'])
            for group in opt.param_groups:
                group['lr']=args.lr
            print(f'Resumed model and optimizer from epoch {start_epoch}; LR={args.lr:g}',flush=True)
        else:
            print(f'Resumed model weights from epoch {start_epoch}; optimizer reset (old checkpoint has no optimizer state)',flush=True)
        if Path(args.resume).resolve()==Path(args.checkpoint).resolve():
            raise ValueError('Use a DIFFERENT --checkpoint output to preserve the original resume checkpoint')
    for epoch in range(start_epoch+1,start_epoch+args.epochs+1):
        logs=[]
        if seg_train:
            loss=train_seg_epoch(model,seg_train,opt,device,scaler,device.type=='cuda')
            logs.append(f'seg_loss={loss:.4f}')
        if cls_train:
            loss=train_cls_epoch(model,cls_train,opt,device)
            logs.append(f'cls_loss={loss:.4f}')
        score=0
        if seg_val:
            dice=validate_seg_patches(model,seg_val,device,device.type=='cuda')
            score+=dice
            logs.append(f'val_patch_dice={dice:.4f}')
        if cls_val:
            acc=validate_cls(model,cls_val,device)
            score+=acc
            logs.append(f'val_cls_accuracy={acc:.4f}')
        print(f'Epoch {epoch}/{start_epoch+args.epochs}: '+', '.join(logs),flush=True)
        if score>best:
            best=score
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),
                        'epoch':epoch,'args':vars(args),'val_score':score},args.checkpoint)
            print(f'  Saved {args.checkpoint}')

if __name__=='__main__':
    main()
