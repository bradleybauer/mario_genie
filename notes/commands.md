# parallel vae training
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
  --multi_gpu \
  --num_processes 2 \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend inductor \
  scripts/train/train_video_vit_vae.py \
  --max-steps 200000 --vit-architecture overlap-causal --base-channels 32 --kl-weight 1e-5 --palette-aug-sample-prob 0 --temporal-smooth-weight 0 --dropout 0 --temporal-downsample 0 --batch-size 2 --clip-frames 64 --temporal-change-boost 1.0

