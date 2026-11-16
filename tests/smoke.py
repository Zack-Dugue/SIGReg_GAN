"""Two tiny CPU GAN steps: optimizers, SIGReg gradients, EMA and checkpoint restore."""
import tempfile
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader, TensorDataset
import lightning.pytorch as pl
from gan.module import WGAN

def run(arm,optimizer):
    cfg=dict(generator='resnet64',critic='diag_affine_resnet64',z_dim=8,channels=8,feat_dim=16,
             head_negative_slope=.05,optimizer=optimizer,lr_g=2e-4,lr_d=2e-4,
             d_weight_decay=.01,muon_lr_g=1e-3,muon_lr_d=1e-3,muon_momentum=.95,
             muon_ns_steps=2,muon_weight_decay=0.,slices=8,knots=5,t_max=3.,seed=0,
             d_steps=1,gp_batch_size=2,gp_lambda=10.,lambda_d=.02,lambda_g=.02,
             sigreg_reference_batch=4,drift_epsilon=.001,ema_decay=.99,sample_every=100)
    with tempfile.TemporaryDirectory() as tmp:
        model=WGAN(cfg)
        loader=DataLoader(TensorDataset(torch.randn(8,3,64,64),torch.zeros(8)),batch_size=4)
        trainer=pl.Trainer(accelerator='cpu',devices=1,max_epochs=1,limit_train_batches=1,
                           default_root_dir=tmp,logger=False,enable_checkpointing=False,
                           enable_progress_bar=False,enable_model_summary=False)
        trainer.fit(model,train_dataloaders=loader)
        assert int(model.g_updates)==1
        path=Path(tmp)/'check.ckpt';trainer.save_checkpoint(path)
        restored=WGAN(cfg)
        restored.load_state_dict(torch.load(path,map_location="cpu",weights_only=False)["state_dict"])
        assert int(restored.g_updates)==1
if __name__=='__main__':
    for arm in ('vanilla','sigreg'):
        for optimizer in ('adam','muon'):run(arm,optimizer)
    print('smoke passed')
