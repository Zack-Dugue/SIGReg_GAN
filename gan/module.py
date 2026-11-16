import copy
import torch
from torch import nn
from torch.nn import functional as F
import lightning.pytorch as pl
from torchvision.utils import save_image
from .models import make_generator, make_critic
from .sigreg import SIGReg
from .muon import ConvMuon, select_muon_parameters, critic_adamw_groups

class WGAN(pl.LightningModule):
    """Manual GAN optimization; each Lightning step is one generator update."""
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters(cfg)
        c = self.hparams
        self.generator = make_generator(c.generator, c.z_dim, c.channels)
        self.critic = make_critic(c.critic, c.channels, c.feat_dim, c.head_negative_slope)
        self.ema = copy.deepcopy(self.generator).eval()
        self.ema.requires_grad_(False)
        self.sigreg = SIGReg(c.slices, c.knots, c.t_max)
        self.automatic_optimization = False
        self.register_buffer('fixed_z',torch.randn(64,c.z_dim))
        self.register_buffer('g_updates',torch.zeros((),dtype=torch.long))
        self._sig_rng = None

    def on_fit_start(self):
        self.sigreg.initialize_rng(self.device, self.hparams.seed + 1000003 + self.global_rank)
        if self._sig_rng is not None:
            self.sigreg.projection_rng.set_state(self._sig_rng.cpu())

    def on_save_checkpoint(self, checkpoint):
        if self.sigreg.projection_rng is not None:
            checkpoint['sigreg_projection_rng'] = self.sigreg.projection_rng.get_state()

    def on_load_checkpoint(self, checkpoint):
        self._sig_rng = checkpoint.get('sigreg_projection_rng')

    def configure_optimizers(self):
        c=self.hparams
        if c.optimizer == 'adam':
            return [torch.optim.Adam(self.generator.parameters(), lr=c.lr_g, betas=(0.,.9)),
                    torch.optim.AdamW(critic_adamw_groups(list(self.critic.named_parameters()),c.d_weight_decay),lr=c.lr_d,betas=(0.,.9))]
        gm,ga=select_muon_parameters(self.generator,'g')
        dm,da=select_muon_parameters(self.critic,'d')
        return [torch.optim.Adam([p for _,p in ga],lr=c.lr_g,betas=(0.,.9)),
                ConvMuon([p for _,p in gm],lr=c.muon_lr_g,momentum=c.muon_momentum,ns_steps=c.muon_ns_steps,weight_decay=c.muon_weight_decay),
                torch.optim.AdamW(critic_adamw_groups(da,c.d_weight_decay),lr=c.lr_d,betas=(0.,.9)),
                ConvMuon([p for _,p in dm],lr=c.muon_lr_d,momentum=c.muon_momentum,ns_steps=c.muon_ns_steps,weight_decay=c.d_weight_decay)]

    def _groups(self):
        opts=list(self.optimizers())
        return (opts[:1],opts[1:]) if self.hparams.optimizer=='adam' else (opts[:2],opts[2:])

    def _gp(self,real,fake):
        n=real.shape[0]
        if self.hparams.gp_batch_size and n>self.hparams.gp_batch_size:
            idx=torch.randperm(n,device=self.device)[:self.hparams.gp_batch_size]
            real,fake=real[idx],fake[idx]
        alpha=torch.rand(real.size(0),1,1,1,device=self.device)
        interpolated=(alpha*real+(1-alpha)*fake).requires_grad_(True)
        with torch.autocast(device_type=self.device.type,enabled=False):
            scores,_=self.critic(interpolated.float())
            grads=torch.autograd.grad(scores.sum(),interpolated,create_graph=True)[0]
            norms=grads.flatten(1).norm(2,dim=1)
        return (norms-1).square().mean(),norms.mean().detach()

    def training_step(self,batch,batch_idx):
        c=self.hparams
        real=batch[0]
        g_opts,d_opts=self._groups()
        self.generator.eval()  # do not update its BatchNorm statistics during critic steps
        self.critic.train()
        self.critic.requires_grad_(True)
        for _ in range(c.d_steps):
            fake=self.generator(torch.randn(real.size(0),c.z_dim,device=self.device)).detach()
            for opt in d_opts: opt.zero_grad(set_to_none=True)
            score,features=self.critic(torch.cat([real,fake]))
            sr,sf=score.chunk(2)
            adv=sf.float().mean()-sr.float().mean()
            gp,gnorm=self._gp(real,fake)
            sig=real.new_zeros(())
            if c.arm=='sigreg':
                sig=self.sigreg(features[:real.size(0)])
                if c.sigreg_reference_batch:
                    sig=sig*c.sigreg_reference_batch/real.size(0)
            drift=sr.float().mean().square()
            loss_d=adv+c.gp_lambda*gp+c.lambda_d*sig+c.drift_epsilon*drift
            self.manual_backward(loss_d)
            for opt in d_opts: opt.step()
        self.critic.eval()
        self.critic.requires_grad_(False)
        self.generator.train()
        for opt in g_opts: opt.zero_grad(set_to_none=True)
        generated=self.generator(torch.randn(real.size(0),c.z_dim,device=self.device))
        gs,gfeatures=self.critic(generated)
        g_adv=-gs.float().mean()
        g_sig=real.new_zeros(())
        if c.arm=='sigreg':
            g_sig=self.sigreg(gfeatures)
            if c.sigreg_reference_batch:
                g_sig=g_sig*c.sigreg_reference_batch/real.size(0)
        loss_g=g_adv+c.lambda_g*g_sig
        self.manual_backward(loss_g)
        for opt in g_opts: opt.step()
        self.g_updates += 1
        with torch.no_grad():
            for a,b in zip(self.ema.parameters(),self.generator.parameters()):a.lerp_(b,1-c.ema_decay)
            for a,b in zip(self.ema.buffers(),self.generator.buffers()):a.copy_(b)
        metrics={'d_loss':loss_d.detach(),'g_loss':loss_g.detach(),'critic_gap':-adv.detach(),
                 'gp':gp.detach(),'gp_grad_norm':gnorm,'d_sig':sig.detach(),'g_sig':g_sig.detach()}
        self.log_dict(metrics,on_step=True,on_epoch=False,prog_bar=True,sync_dist=True)
        return loss_g.detach()

    def on_train_batch_end(self,outputs,batch,batch_idx):
        if not self.trainer.is_global_zero:return
        step=int(self.g_updates.item())
        if step and (step==1 or step%self.hparams.sample_every==0):
            self.ema.eval()
            with torch.no_grad(): imgs=self.ema(self.fixed_z.to(self.device)).float().cpu()
            path=self.trainer.default_root_dir+'/samples'
            import os
            os.makedirs(path,exist_ok=True)
            save_image(imgs,f'{path}/step_{step:07d}.png',nrow=8,normalize=True,value_range=(-1,1))
