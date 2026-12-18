# video vit vae
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision bf16 --dynamo_backend inductor \
  scripts/train/video_vit_vae.py \
  --max-steps 666666 --vit-architecture overlap-causal-stream --palette-aug-sample-prob 0 --dropout 0 --temporal-downsample 0 --batch-size 2

# dit training
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision bf16 --dynamo_backend inductor \
scripts/train/video_dit_unified.py --max-steps 666666 --context-latents 255 --error-inject-prob 0 --weight-decay .001 --compile --optimizer adamw --flow-loss mse

# encode data to latent space
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision bf16 --dynamo_backend inductor \
scripts/collect/encode_video_latents.py --video-vae-checkpoint checkpoints/video_vit_vae_20260524_032806/latest.pt