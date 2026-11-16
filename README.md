# Lightning WGAN-GP: Tiny ImageNet and CelebA

This is a Lightning/DDP adaptation of the diagonal-affine WGAN-GP experiment. The two arms share the same model, optimizer settings, data, and seed: `vanilla` trains WGAN-GP; `sigreg` adds full-space SIGReg to real critic features and generated features. The critic returns `(scores, pre_affine_features)`. EMA generator weights and both optimizer states are included in `latest.ckpt`.

## Data

Extract datasets **before** submitting jobs to compute nodes:

- Tiny ImageNet: `$DATA_DIR/tiny-imagenet-200/train/...` and `$DATA_DIR/tiny-imagenet-200/val/val_annotations.txt`.
- CelebA: `$DATA_DIR/celeba/list_eval_partition.txt` and `$DATA_DIR/celeba/img_align_celeba/*.jpg` (also accepts a nested `img_align_celeba/img_align_celeba/`). Official `train`/`valid` partitions; aligned faces are center cropped to 178×178, then resized to 64×64. The official archives are available via the dataset distributors; download to a login/data node and extract once. No compute-node download occurs.

## Run on Slurm

Install `requirements.txt` in an environment accessible to all GPU nodes and activate it before submitting. From the repository root, create `logs/` once. Supply an account and partition appropriate to your allocation; the example uses your 8-GPU, 24-hour job shape:

```bash
mkdir -p logs
export DATA_DIR=/path/to/datasets OUT_DIR=/path/to/persistent/gan_runs
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION --export=ALL,DATASET=tiny_imagenet,ARM=vanilla slurm/train.sbatch
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION --export=ALL,DATASET=tiny_imagenet,ARM=sigreg slurm/train.sbatch
```

For CelebA set `DATASET=celeba`. `--export=ALL` preserves `DATA_DIR`, `OUT_DIR` and the active environment; export `ARM`, `DATASET`, `BATCH_PER_GPU`, `SEED`, `STEPS`, `OPTIMIZER`, `GENERATOR`, and `CRITIC` to override defaults. If your cluster requires `--gpus-per-node` instead of `--gres`, edit that directive. Each submitted job uses 8 GPUs, 8 tasks, and 16 CPUs per task. Submit arms separately; 8 GPUs are allocated to each job.

Local single GPU:

```bash
python train.py --dataset celeba --data-dir /path/data --outdir /path/runs --arm sigreg --devices 1 --batch-size 32
```

`--steps` counts **generator updates**. Each step performs 3 critic updates, then 1 generator update. Each rank sees an independent shard via Lightning's distributed sampler. For speed, the 3 critic updates reuse the current rank's real batch and draw fresh fake images; the original script drew fresh real batches each critic step. This is a deliberate data-sampling difference. The batch is 32 **per GPU** by default, 256 globally on 8 GPUs. SIGReg uses `reference_batch=128` per local loss; it therefore has the same effective coefficient on each rank as a batch of 128 in the original script. GP uses 16 pairs per GPU by default (128 globally). These changes should be considered when comparing results to the original runs.

The latest checkpoint saves every 1,000 generator updates and at the final step. Rerun the same job to resume from `latest.ckpt`. Samples are written by rank zero under `samples/`; TensorBoard logs are created under the run directory. `--resume` resumes if a checkpoint exists; otherwise starts from scratch. To train more, submit with a larger `STEPS`.

## Change models or data

Add models to `gan/models.py` registries `GENERATORS` and `CRITICS`. A generator takes `(z_dim, ch)` and maps `[B,z_dim]` to `[B,3,64,64]` in `[-1,1]`. A critic takes `(ch, feat_dim, negative_slope)` and returns `(scores: [B], pre_affine_features: [B,feat_dim])`. Add a dataset branch in `gan/data.py` that returns normalized `[-1,1]` RGB 64×64 tensors and a deterministic validation loader. CLI choices are populated from the registries. The Muon parameter selector in `gan/muon.py` is tailored to the default ResNet; update it for a new architecture or use `--optimizer adam`.

## Important limits

Lightning `bf16-mixed` is used only when supported, otherwise FP32. The generator uses BatchNorm; running statistics remain local to each rank during training, while EMA is updated on each rank. For exact cross-rank buffer synchronization or comparison to a single-GPU batch-256 run, adjust normalization. FID evaluation is not wired into the training job; compare final checkpoints with a separate evaluator, using an identical reference set and latent seed for both arms. No real-data FID statistics are silently computed during training.

## Matched FID after training

Install optional `torchmetrics[image]` and `torch-fidelity` into the same environment. Run once on one GPU after both arms complete:

```bash
python evaluate.py --dataset tiny_imagenet --data-dir "$DATA_DIR" \
  --vanilla "$OUT_DIR/tiny_imagenet/vanilla_resnet64_diag_affine_resnet64_muon_seed0/latest.ckpt" \
  --sigreg "$OUT_DIR/tiny_imagenet/sigreg_resnet64_diag_affine_resnet64_muon_seed0/latest.ckpt" \
  --output "$OUT_DIR/tiny_imagenet/final_fid.csv"
```

Change the folder prefix to `celeba` for CelebA. The script enforces matching generator steps, uses the same validation images and latent sequence, and evaluates EMA weights. This FID protocol has a different reference split than the 10,000-image Tiny ImageNet validation comparison only when you change `--images` or preprocess the underlying dataset differently.

To check the environment before a long job, run `python tests/smoke.py` from the repository root on a CPU node. It checks two arms and both optimizers using small synthetic images. The DDP launch itself should first be tested with a short `STEPS=2` Slurm allocation.
