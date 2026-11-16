"""Matched EMA FID for two completed Lightning runs. Run once on one GPU."""
import argparse, csv
from pathlib import Path
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from gan.data import ImageData
from gan.models import make_generator

def to_uint8(x): return ((x.float().clamp(-1,1)+1)*127.5).round().to(torch.uint8)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--vanilla',type=Path,required=True)
    p.add_argument('--sigreg',type=Path,required=True)
    p.add_argument('--dataset',choices=('tiny_imagenet','celeba'),required=True)
    p.add_argument('--data-dir',required=True)
    p.add_argument('--images',type=int,default=10000)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=20261116)
    p.add_argument('--output',type=Path,default=Path('final_fid.csv'))
    args=p.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoints={arm:torch.load(path,map_location='cpu',weights_only=False) for arm,path in [('vanilla',args.vanilla),('sigreg',args.sigreg)]}
    steps={arm:int(ckpt['state_dict']['g_updates']) for arm,ckpt in checkpoints.items()}
    if len(set(steps.values()))!=1:raise ValueError(f'Unmatched generator steps: {steps}')
    data=ImageData(args.dataset,args.data_dir,args.batch_size,workers=4)
    data.setup('validate')
    if len(data.val_ds)<args.images:raise ValueError('Requested more real images than validation set contains')
    metric=FrechetInceptionDistance(feature=2048,normalize=False,reset_real_features=False).to(device)
    seen=0
    for real,_ in data.val_dataloader():
        real=real[:args.images-seen].to(device)
        metric.update(to_uint8(real),real=True)
        seen+=len(real)
        if seen>=args.images:break
    rows=[]
    for arm,ckpt in checkpoints.items():
        hp=ckpt['hyper_parameters']
        G=make_generator(hp['generator'],hp['z_dim'],hp['channels']).to(device).eval()
        G.load_state_dict({k.removeprefix('ema.'):v for k,v in ckpt['state_dict'].items() if k.startswith('ema.')})
        metric.reset()
        rng=torch.Generator(device='cpu').manual_seed(args.seed)
        with torch.inference_mode():
            for start in range(0,args.images,args.batch_size):
                count=min(args.batch_size,args.images-start)
                z=torch.randn(count,hp['z_dim'],generator=rng).to(device)
                metric.update(to_uint8(G(z)),real=False)
        score=float(metric.compute())
        print(f'{arm}: FID={score:.3f}, step={steps[arm]}, images={args.images}')
        rows.append((arm,steps[arm],score,args.images,args.seed))
        del G
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['arm','generator_steps','fid','real_and_fake_images','latent_seed']);writer.writerows(rows)
    print('Saved:',args.output)
if __name__=='__main__':main()
