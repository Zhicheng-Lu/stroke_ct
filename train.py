import argparse
import csv
from collections import defaultdict
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import (load_manifest, SegmentationDataset, ClassificationDataset,
                     classification_collate, normalize_ct, load_volume)
from model import StrokeTransformer, StrokeMILClassifier, lesion_volume_ml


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
    model.eval(); scores=[]; by_dataset=defaultdict(list)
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
            score=(2*(p&t).sum().item()+1)/(p.sum().item()+t.sum().item()+1)
            scores.append(score)
            by_dataset[batch['dataset'][i]].append(score)
    overall = float(np.mean(scores)) if scores else float('nan')
    per_dataset = {name: {'dice': float(np.mean(vals)), 'n_patches': len(vals)}
                   for name, vals in sorted(by_dataset.items())}
    return overall, per_dataset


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
    raw=load_volume(image_path)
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
    # return mask,lesion_volume_ml(mask, (float(xy_spacing[0])*float(xy_spacing[1]))**0.5 if isinstance(xy_spacing, (tuple,list,np.ndarray)) else xy_spacing, spacing_z)
    prob=accum/np.maximum(counts,1)

    # Fixed 0.5 threshold; no diagnostic threshold sweep.
    # print(f'Probability min: {prob.min():.6f}')
    mask=(prob>threshold).astype(np.uint8)

    return mask,lesion_volume_ml(mask, (float(xy_spacing[0])*float(xy_spacing[1]))**0.5 if isinstance(xy_spacing, (tuple,list,np.ndarray)) else xy_spacing, spacing_z)


def stroke_sensitive_loss(logits, labels, weight=0.3):
    ce = F.cross_entropy(logits, labels)
    stroke_logits = torch.logsumexp(logits[:, 1:], dim=1) - logits[:, 0]
    penalty = (F.softplus(-stroke_logits) * (labels != 0)).mean()
    return ce + weight * penalty


def run_classification(args):
    """Train classifier with frozen segmentation backbone; validate every epoch."""
    from dataset import load_classification_manifest, MILClassificationDataset
    from validate import evaluate_classification
    seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = load_classification_manifest(args.manifest)
    classes = {r['subtype'] for r in rows if r['split'] == 'train'}
    if classes != {'normal', 'ischemic', 'hemorrhagic'}:
        raise ValueError(f'Classification requires 3 training classes; found {classes}')
    if not args.seg_checkpoint:
        raise ValueError('--task cls requires --seg-checkpoint')
    if Path(args.seg_checkpoint).resolve() == Path(args.checkpoint).resolve():
        raise ValueError('Classification and segmentation checkpoints must differ')
    backbone = StrokeTransformer(pretrained=False, chunk_size=args.chunk_size).to(device)
    seg_state = torch.load(args.seg_checkpoint, map_location='cpu', weights_only=True)
    backbone.load_state_dict(seg_state['model'])
    model = StrokeMILClassifier(backbone, finetune_layer4=True).to(device)
    if args.cls_init_checkpoint:
        if Path(args.cls_init_checkpoint).resolve() == Path(args.checkpoint).resolve():
            raise ValueError('Input and output classification checkpoints must differ')
        previous = torch.load(args.cls_init_checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(previous['model'], strict=True)
        print(f'Initialised from {args.cls_init_checkpoint}', flush=True)
    else:
        print('Segmentation-only initialization; random MIL and head.', flush=True)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = args.cls_dropout
    print('Test patients excluded.', flush=True)
    train_loader = DataLoader(
        MILClassificationDataset(rows, 'train', args.patch, args.depth,
                                 args.cls_patches, args.seed, args.cls_sampling, args.cls_min_spacing_z),
        batch_size=1, shuffle=True, num_workers=args.num_workers)
    import math
    head_params = [p for name, p in model.named_parameters() if not name.startswith('backbone.')]
    specs = [('head', head_params, 1, args.lr)]
    for name, modules, start, lr in [
        ('layer4', ['layer4'], args.cls_unfreeze_layer4, args.cls_layer4_lr),
        ('bottleneck', ['bottleneck'], args.cls_unfreeze_bottleneck, args.cls_layer4_lr),
        ('transformer', ['slice', 'pos_proj'], args.cls_unfreeze_transformer, args.cls_transformer_lr),
        ('layer3', ['layer3'], args.cls_unfreeze_layer3, args.cls_layer3_lr),
        ('layer2', ['layer2'], args.cls_unfreeze_layer2, args.cls_layer2_lr),
    ]:
        params = [p for module in modules for p in getattr(model.backbone, module).parameters()]
        specs.append((name, params, start, lr))
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW([{'params': params, 'lr': 0., 'name': name}
                             for name, params, start, lr in specs], weight_decay=1e-2)
    def configure_epoch(epoch):
        for group, (name, params, start, lr) in zip(opt.param_groups, specs):
            active = start > 0 and epoch >= start
            for p in params:
                p.requires_grad_(active)
            age = epoch - start
            warm = min(1., (age + 1) / max(1, args.cls_warmup_epochs))
            progress = max(0., age - args.cls_warmup_epochs + 1) / max(1, args.epochs - start - args.cls_warmup_epochs + 1)
            group['lr'] = lr * warm * (0.1 + 0.9 * (1 + math.cos(math.pi * min(1., progress))) / 2) if active else 0.
        return [p for p in model.parameters() if p.requires_grad]
    output_root = Path(args.cls_output)
    output_root.mkdir(parents=True, exist_ok=True)
    history_path = output_root / 'epoch_history.csv'
    best = best_stroke = -float('inf')
    for epoch in range(1, args.epochs + 1):
        trainable = configure_epoch(epoch)
        print('Active LRs: ' + ', '.join(f"{g['name']}={g['lr']:.2e}" for g in opt.param_groups), flush=True)
        model.train()
        losses = []
        opt.zero_grad(set_to_none=True)
        accumulation = args.cls_accum_steps
        n_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader):
            out = model(batch['image'], batch['positions'], batch['valid'])
            loss = stroke_sensitive_loss(out['cls_logits'], batch['label'].to(device), args.cls_fn_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite classification loss: {loss.item()}')
            # Average gradients over the actual group size, including the final
            # incomplete group. Each patient has equal weight.
            group_start = (batch_idx // accumulation) * accumulation
            group_size = min(accumulation, n_batches - group_start)
            (loss / group_size).backward()
            losses.append(float(loss.item()))
            if (batch_idx + 1) % accumulation == 0 or batch_idx + 1 == n_batches:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        epoch_dir = output_root / f'epoch_{epoch:03d}'
        summary = evaluate_classification(
            model, rows, device, epoch_dir, split='val',
            patch=args.patch, depth=args.depth, cls_patches=args.cls_patches,
            seed=args.seed, num_workers=args.num_workers, epoch=epoch,
            sampling=args.cls_sampling, min_spacing_z=args.cls_min_spacing_z)
        print(f'Epoch {epoch}/{args.epochs}: train_loss={np.mean(losses):.4f} '
              f'head_lr={opt.param_groups[0]["lr"]:.2e} layer4_lr={opt.param_groups[1]["lr"]:.2e}', flush=True)
        for item in summary:
            print(f"  {item['dataset']:27s} n={item['n']:3d} "
                  f"accuracy={item['accuracy']:.4f} "
                  f"balanced_accuracy={item['balanced_accuracy']:.4f} "
                  f"macro_f1={item['macro_f1']:.4f}", flush=True)
        with history_path.open('a' if history_path.exists() and epoch > 1 else 'w', newline='') as f:
            fieldnames = ['train_loss'] + list(summary[0])
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if f.tell() == 0:
                writer.writeheader()
            for item in summary:
                writer.writerow({'train_loss': float(np.mean(losses)), **item})
        if args.cls_train_eval_every and epoch % args.cls_train_eval_every == 0:
            # Diagnostic only: deterministic sampling on train patients; never
            # used to select a checkpoint. Expensive (one full extra pass).
            train_summary = evaluate_classification(
                model, rows, device, epoch_dir / 'train', split='train',
                patch=args.patch, depth=args.depth, cls_patches=args.cls_patches,
                seed=args.seed, num_workers=args.num_workers, epoch=epoch,
                deterministic=True, sampling=args.cls_sampling, min_spacing_z=args.cls_min_spacing_z)
            tr = next(item for item in train_summary if item['dataset'] == 'ALL')
            print(f'  TRAIN (deterministic): accuracy={tr["accuracy"]:.4f} '
                  f'balanced_accuracy={tr["balanced_accuracy"]:.4f} '
                  f'macro_f1={tr["macro_f1"]:.4f}', flush=True)
        overall = next(item for item in summary if item['dataset'] == 'ALL')
        # Select on validation only, never the external test set.
        score = overall['balanced_accuracy']
        if score > best:
            best = score
            Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
            torch.save({'model': model.state_dict(), 'epoch': epoch,
                        'val_balanced_accuracy': best, 'args': vars(args)}, args.checkpoint)
            print(f'  Saved best classification checkpoint: {args.checkpoint}', flush=True)
        stroke_score = (0.5 * score + 0.3 * overall['stroke_sensitivity']
                        + 0.2 * overall['stroke_specificity'])
        print(f"  Missed strokes={overall['missed_strokes']} "
              f"sensitivity={overall['stroke_sensitivity']:.4f} "
              f"specificity={overall['stroke_specificity']:.4f}", flush=True)
        if args.cls_stroke_checkpoint and stroke_score > best_stroke:
            best_stroke = stroke_score
            Path(args.cls_stroke_checkpoint).parent.mkdir(parents=True, exist_ok=True)
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'args': vars(args),
                        'val_stroke_score': stroke_score}, args.cls_stroke_checkpoint)
        print(f'  Per-patient results: {epoch_dir / "patient_predictions.csv"}', flush=True)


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
    p.add_argument('--full-val-every', type=int, default=1,
                   help='Run patient-level full-volume validation every N epochs (0 disables)')
    p.add_argument('--full-val-output', default='results/epoch_validation',
                   help='Directory for per-epoch patient-level CSV reports')
    p.add_argument('--full-val-overlap', type=float, default=0.5)
    p.add_argument('--full-val-threshold', type=float, default=0.5)
    p.add_argument('--checkpoint',default='best.pt')
    p.add_argument('--resume',default=None,help='Checkpoint to continue training from')
    p.add_argument('--pretrained',action='store_true',help='Initialise V3 ResNet18 with ImageNet weights (new training only)')
    p.add_argument('--chunk-size',type=int,default=2,help='Slices per encoder/decoder chunk')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seg-checkpoint',default=None,help='Frozen pretrained segmentation model for classification')
    p.add_argument('--cls-init-checkpoint', default=None, help='Best previous classification checkpoint (optional; omit for segmentation-only initialization)')
    p.add_argument('--cls-layer4-lr', type=float, default=1e-5)
    p.add_argument('--cls-fn-weight', type=float, default=0.)
    p.add_argument('--cls-unfreeze-layer4', type=int, default=1)
    p.add_argument('--cls-unfreeze-bottleneck', type=int, default=-1)
    p.add_argument('--cls-unfreeze-transformer', type=int, default=-1)
    p.add_argument('--cls-unfreeze-layer3', type=int, default=-1)
    p.add_argument('--cls-unfreeze-layer2', type=int, default=-1)
    p.add_argument('--cls-transformer-lr', type=float, default=5e-6)
    p.add_argument('--cls-layer3-lr', type=float, default=3e-6)
    p.add_argument('--cls-layer2-lr', type=float, default=1e-6)
    p.add_argument('--cls-warmup-epochs', type=int, default=0)
    p.add_argument('--cls-stroke-checkpoint', default=None)
    p.add_argument('--cls-patches',type=int,default=8,help='Patches per patient for MIL (8 recommended)')
    p.add_argument('--cls-sampling', choices=['legacy','adaptive'], default='adaptive')
    p.add_argument('--cls-min-spacing-z', type=float, default=None)
    p.add_argument('--cls-accum-steps',type=int,default=8,help='Accumulate gradients across N patients before each optimizer step')
    p.add_argument('--cls-dropout',type=float,default=0.0,help='Classification dropout probability (0 for initial stable experiment)')
    p.add_argument('--cls-train-eval-every',type=int,default=5,
                   help='Evaluate deterministic train-set accuracy every N epochs (0 disables)')
    p.add_argument('--cls-output', default='results/classification', help='Per-epoch classification CSV directory')
    p.add_argument('--predict-image',default=None)
    p.add_argument('--predict-spacing-z',type=float,default=None)
    p.add_argument('--predict-subtype',choices=['ischemic','hemorrhagic'],default=None)
    args=p.parse_args()
    if args.cls_min_spacing_z is None:
        args.cls_min_spacing_z = 2.0 if args.cls_sampling == "adaptive" else 0.0
    if not np.isfinite(args.cls_min_spacing_z) or args.cls_min_spacing_z < 0 or (args.cls_sampling == "legacy" and args.cls_min_spacing_z != 0):
        p.error("Invalid classification spacing threshold")
    if args.task == 'cls' and (args.cls_layer4_lr <= 0 or args.lr <= 0):
        p.error('Classification learning rates must be positive')
    if args.cls_accum_steps < 1:
        p.error('--cls-accum-steps must be >= 1')
    if not 0 <= args.cls_dropout < 1:
        p.error('--cls-dropout must be in [0, 1)')
    if args.cls_train_eval_every < 0:
        p.error('--cls-train-eval-every must be >= 0')
    if args.full_val_every < 0:
        p.error('--full-val-every must be >= 0')
    if not 0 <= args.full_val_overlap < 1:
        p.error('--full-val-overlap must be in [0, 1)')
    if args.task == 'cls':
        if not np.isfinite(args.cls_fn_weight) or args.cls_fn_weight < 0:
            p.error('--cls-fn-weight must be finite and nonnegative')
        if args.cls_warmup_epochs < 0 or args.epochs < 1:
            p.error('Invalid epoch settings')
        for name in ('layer4', 'bottleneck', 'transformer', 'layer3', 'layer2'):
            start = getattr(args, 'cls_unfreeze_' + name)
            if start != -1 and start < 1:
                p.error('Unfreeze epoch must be -1 or positive')
        for lr in (args.lr, args.cls_layer4_lr, args.cls_transformer_lr, args.cls_layer3_lr, args.cls_layer2_lr):
            if not np.isfinite(lr) or lr <= 0:
                p.error('Learning rates must be finite and positive')
        if args.resume:
            p.error('Classification --resume is unsupported; use --cls-init-checkpoint for weight initialization')
        if args.cls_stroke_checkpoint:
            protected = [args.checkpoint, args.seg_checkpoint, args.cls_init_checkpoint]
            if any(x and Path(x).resolve() == Path(args.cls_stroke_checkpoint).resolve() for x in protected):
                p.error('Stroke checkpoint must have a distinct path')
    if args.task == 'cls':
        return run_classification(args)
    if args.task == 'both':
        p.error('--task both is not supported in the separated V3 workflow; run seg and cls independently')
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
            dice, by_dataset=validate_seg_patches(model,seg_val,device,device.type=='cuda')
            score+=dice
            logs.append(f'val_patch_dice={dice:.4f}')
            for dataset_name, metric in by_dataset.items():
                logs.append(f'{dataset_name}_patch_dice={metric["dice"]:.4f} (n={metric["n_patches"]})')
        if cls_val:
            acc=validate_cls(model,cls_val,device)
            score+=acc
            logs.append(f'val_cls_accuracy={acc:.4f}')
        print(f'Epoch {epoch}/{start_epoch+args.epochs}: '+', '.join(logs),flush=True)
        if seg_val and args.full_val_every and epoch % args.full_val_every == 0:
            # This runs tiled inference over each *entire validation scan*.
            # Patient-level Dice is macro-averaged within each source dataset.
            # Keep checkpoint selection unchanged (patch Dice) for continuity.
            from validate import evaluate
            epoch_dir = Path(args.full_val_output) / f'epoch_{epoch:03d}'
            summaries = evaluate(
                model, rows, device, epoch_dir,
                patch=args.patch, depth=args.depth,
                overlap=args.full_val_overlap,
                threshold=args.full_val_threshold,
                save_overlays=0, split='val', quiet=True,
            )
            print('  Full-volume patient-level Dice (mean across patients):', flush=True)
            for item in summaries:
                if item['group'] == 'ALL' or item['group'].startswith(('ischemic_', 'hemorrhagic_')):
                    print(f'    {item["group"]}: Dice={item["dice"]:.4f} '
                          f'(n={item["n"]} patients)', flush=True)
            print(f'  Patient metrics saved to {epoch_dir}', flush=True)
        if score>best:
            best=score
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),
                        'epoch':epoch,'args':vars(args),'val_score':score},args.checkpoint)
            print(f'  Saved {args.checkpoint}')

if __name__=='__main__':
    main()
