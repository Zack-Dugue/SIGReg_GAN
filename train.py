import argparse
from pathlib import Path
import lightning.pytorch as pl
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.strategies import DDPStrategy
import torch
from gan.data import ImageData
from gan.module import WGAN
from gan.models import GENERATORS, CRITICS

class SaveByUpdates(Callback):
    def __init__(self, total, interval):
        self.total,self.interval=total,interval
    def on_train_batch_end(self,trainer,model,outputs,batch,batch_idx):
        step=int(model.g_updates.item())
        if step and (step%self.interval==0 or step>=self.total):
            # Every rank participates; Lightning writes only on global rank zero.
            trainer.save_checkpoint(str(Path(trainer.default_root_dir)/'latest.ckpt'))
        if step>=self.total:trainer.should_stop=True

def parse():
    p=argparse.ArgumentParser(description='DDP WGAN-GP: vanilla versus full SIGReg')
    p.add_argument('--dataset',choices=('tiny_imagenet','celeba'),default='tiny_imagenet')
    p.add_argument('--data-dir',required=True)
    p.add_argument('--outdir',default='./runs')
    p.add_argument('--arm',choices=('vanilla','sigreg'),default='sigreg')
    p.add_argument('--generator',choices=tuple(GENERATORS),default='resnet64')
    p.add_argument('--critic',choices=tuple(CRITICS),default='diag_affine_resnet64')
    p.add_argument('--optimizer',choices=('muon','adam'),default='muon')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=20000,help='generator updates')
    p.add_argument('--batch-size',type=int,default=32,help='per GPU batch size; 8 GPUs x 32 = global 256')
    p.add_argument('--workers',type=int,default=8,help='per GPU data workers')
    p.add_argument('--devices',type=int,default=1)
    p.add_argument('--num-nodes',type=int,default=1)
    p.add_argument('--z-dim',type=int,default=128)
    p.add_argument('--channels',type=int,default=128)
    p.add_argument('--feat-dim',type=int,default=128)
    p.add_argument('--head-negative-slope',type=float,default=.05)
    p.add_argument('--d-steps',type=int,default=3)
    p.add_argument('--gp-lambda',type=float,default=15.)
    p.add_argument('--gp-batch-size',type=int,default=16,help='per GPU')
    p.add_argument('--lambda-d',type=float,default=.02)
    p.add_argument('--lambda-g',type=float,default=.02)
    p.add_argument('--sigreg-reference-batch',type=int,default=128)
    p.add_argument('--slices',type=int,default=256)
    p.add_argument('--knots',type=int,default=17)
    p.add_argument('--t-max',type=float,default=3.)
    p.add_argument('--lr-g',type=float,default=2e-4)
    p.add_argument('--lr-d',type=float,default=2e-4)
    p.add_argument('--muon-lr-g',type=float,default=1e-3)
    p.add_argument('--muon-lr-d',type=float,default=1e-3)
    p.add_argument('--muon-momentum',type=float,default=.95)
    p.add_argument('--muon-ns-steps',type=int,default=5)
    p.add_argument('--muon-weight-decay',type=float,default=0.)
    p.add_argument('--d-weight-decay',type=float,default=.01)
    p.add_argument('--drift-epsilon',type=float,default=.001)
    p.add_argument('--ema-decay',type=float,default=.999)
    p.add_argument('--sample-every',type=int,default=1000)
    p.add_argument('--save-every',type=int,default=1000)
    p.add_argument('--resume',action='store_true')
    return p.parse_args()

def main():
    c=parse()
    if c.steps<1 or c.d_steps<1 or c.batch_size<2:raise ValueError('steps, d-steps positive and batch-size >=2')
    seed_everything(c.seed,workers=True)
    torch.set_float32_matmul_precision('high')
    root=Path(c.outdir).resolve()/c.dataset/f'{c.arm}_{c.generator}_{c.critic}_{c.optimizer}_seed{c.seed}'
    root.mkdir(parents=True,exist_ok=True)
    data=ImageData(c.dataset,c.data_dir,c.batch_size,c.workers)
    model=WGAN(vars(c))
    checkpoint=root/'latest.ckpt'
    trainer=Trainer(accelerator='gpu',devices=c.devices,num_nodes=c.num_nodes,
                    strategy=DDPStrategy(find_unused_parameters=True) if c.devices*c.num_nodes>1 else 'auto',
                    precision='bf16-mixed' if torch.cuda.is_bf16_supported() else '32-true',
                    max_epochs=100000,default_root_dir=str(root),
                    callbacks=[SaveByUpdates(c.steps,c.save_every)],logger=True,
                    enable_checkpointing=False,log_every_n_steps=10)
    trainer.fit(model,datamodule=data,ckpt_path=str(checkpoint) if c.resume and checkpoint.is_file() else None)

if __name__=='__main__':main()
