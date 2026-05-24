# parallel vae training
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 --num_machines 1 --mixed_precision bf16 --dynamo_backend inductor \
  scripts/train/video_vit_vae.py \
  --max-steps 666666 --vit-architecture overlap-causal-stream --palette-aug-sample-prob 0 --dropout 0 --temporal-downsample 0 --batch-size 2 --optimizer lion

