# Video VAE Distributed Training

## Two-GPU Accelerate Command

Run from the repo root:

```bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
  --multi_gpu \
  --num_processes 2 \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend inductor \
  scripts/train/train_video_vae.py \
  --run-name video_vae_reg_2 \
  --max-steps 200000
```

## Notes

- The repo instruction is to use the `mario` conda environment, so the command uses `conda run -n mario`.
- `--batch-size` in `scripts/train/train_video_vae.py` is local per process, not global. On 2 GPUs, `--batch-size 3` means global batch `6` before gradient accumulation.
- Effective batch is:

  `global_batch = batch_size * num_processes`

  `effective_batch = global_batch * gradient_accumulation_steps`

- For multi-GPU runs with compile enabled, let `accelerate` own Dynamo with `--dynamo_backend inductor`.
- If you do not want compile, remove `--dynamo_backend inductor` from the launch command.
- The trainer itself already skips manual `torch.compile()` on multi-GPU and expects the `accelerate launch` path instead.

## Example Batch Math

If you launch with:

```bash
--batch-size 3 --gradient-accumulation-steps 1
```

on 2 GPUs, then:

- local batch = `3`
- global batch = `6`
- effective batch = `6`