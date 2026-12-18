# Todo / Research Notes
dit
    looped tf
    cfg
    unified vs not
    vae space
    using more rope: bb remember that u added learned attn weight bias also
    scaled up training
    disable latent norm using dataset stats?
video vae
    rank samples
    temporal downsampling
    predictive aux loss
    vit vs conv
    composting
    scaling up?
    st-attention vs full spatiotemporal attn
    still havent trained to convergence
        feel like it's not worth before doing somethign with curriculum?
ram vae
    ?
audio vae
    ?
general
    nas
    chkpt resume works?
    attn visualization
data collection
    docker
    beat game no coins challenge
    beat game stomp all enemies challenge
    die everywhere w/ random saves
    beat game small/big/fire
random
    derf vs rms_norm vs dyt
    how do stats of output of network change with arch when input is std guassian, choose arch that gets closest to dataset stats
    I want multi style and different level layout, possibly random layout, for encoder with high sample weights or over sampling on vanilla mario
    Simclr & moco / siglip
    I think initial dit ar was getting stuck in low density spiky regions of the latent space that would be fixed by a highly regularized latent space that's more smooth
    What actually is rectified flow? Should I add a reflow stage? 
    other optimizers
    Pv-vae
    Masked autoencoder but with 100% noise prob in rect area
    Looped tfs? Elt. Maybe fine tune the global map
    8 and 4 bit? Nvpf4
    Binarized neural network is neat: https://prismml.com/news/bonsai-8b 
    Continuous step distillation https://huggingface.co/papers/2605.06376
    Apparently joint attention is quite popular vs cross attention
    Single steam vs dual steam
    Convnext cnn arch, depthwise used sorta like attn
    Ok 3d rope is cool it gives temporal and positional embedding without adding anything to the feature embeddings
    To increase perimeter count of a diffusion transformer you should also consider increasing the number of heads not just the dimensionality of each head because that gives you more like attention maps
    Let's profile the play world model inference script to understand if the poor performance is due to the vae or due to the d i t
    Low-rank noise but get to distribute noise randomly and optionally
    "Jepa similarity"



I bet increasing focal gamma raises the max kl weight i can use while still fitting the dataset with high accuracy

layered compositor VAE: decode background layer, sprite/foreground layer, alpha/depth mask, then composite; add foreground-mask sparsity so small moving objects do not smear into the background representation. maybe gan discriminate the layers? layers should be temporally stable, mutually exclusive, and realistic.

--predictive-reconstruction
--kl-free-bits 0.02
its an interesting observation: pallet peturbation creates a region around each sample in data space and in latent space, the model learns to reconstruct the single clean data from every point in that region
                                since regions will overlap between data samples you will get smoothing?
                                i think augmentation pushes against kl regularization
                                aug definitely seeps all the way through to the decoding
                                so it is peturbing the latent
                                which is interesting
                                the dit will have "more space" to target around a particular sample




honestly 256 is proably too much
scripts/train/train_video_vae.py --max-steps 100000 --base-channels 16 --kl-weight 1e-5 --palette-aug-sample-prob 0 --temporal-smooth-weight 0 --dropout 0 --temporal-downsample 0 --batch-size 2
--clip-frames 64 --temporal-change-boost 1.0


interesting using pretrained stuff RLA-WM: https://arxiv.org/abs/2605.07079


actually use oam for sprites...nah use mesen sprite masks
sample ranking / over under sampling / do the hard samples coincide with under represented areas?
dont need to train at 256 clip len, train at 64, could fine tune on longer clip lengths later if need to
patchify on the latent and actually in the dit model. lets the time condition work on patchify? would let vae work on a larger latent easier reconstruction. interesting. not sure i want to do it this way though. maybe will train 7x7 and 14x14 models in case
actually use RoPE



## Model Ideas

- Try a no-image-encoder model that uses attention over a time sequence of NES RAM dumps to produce the tokens that the transformer predicts and the decoder renders into images.
- ML flow.
- Reskin ROM hacks.
- Explore deeper, smaller models... no actually i'm thinking shallower is better, less compositional is better

## Architecture / Latent Design

- Write down findings on bottleneck bitwidth calculations. Half the bits in float32 are typically unused.
- The latent space may be "smoother" than pixels.
- Visualize how the diffusion transformer traverses through the UMAP latent space. - wouldnt' be a smooth curve necessarily
- Neat idea: RAM encoder with discrete codes.
- RAM predictor with DiT.
- Learnable CFG?
- Should the DiT train on posterior samples or means?
- VAE train/inference mismatch.
- The start button problem, and the demo screen problem. - probably just collect more data
- PPU registers?
- Causal global mixing in the vae may hurt generalization significantly. convs inherently generalize well to translations
- View a ranking of reconstruction error across samples.
- Do a full-dataset latent space embedding visualization with points colored by reconstruction loss.
- Use oversampling.
- Use the previous model's probability of correct as a per-pixel loss weight for the next model.
- Try adding local temporal attention blocks in both the encoder and decoder, preferably as a hybrid conv + temporal-only attention design rather than full global spatiotemporal attention, to better track partially occluded / overlapping motion that the current convolutional model seems to smear or lose.
- Start at the bottleneck with a short bounded lookback window or temporally dilated attention, and compare encoder-only, decoder-only, and both, since encoder attention may matter more if the latent is dropping object identity through occlusion.
- Try removing class weights entirely from loss modulation and compare against simpler weighting schemes.


## Training / Reconstruction Experiments

- Adding the GAN actually made video VAE training more stable.
- Train with heavy KL weight, then freeze the encoder and train only the decoder?
- Test reconstruction-maxing:
  - Increase decoder capacity.
  - Turn off next-frame prediction.
  - Turn off temporal smoothness.
  - Turn off palette corruption.
  - Adjust KL warmup schedule.
  - Add GAN in a later stage.
- Fix video VAE train/inference mismatch when used in DiT training.

## Loss / Curriculum Ideas

- I keep having the idea that the gradient signal decreases over training, and eventually the only signal left is from hard-to-learn, sparse features.
- In every training run, moving sprites are learned last. Even though the loss decreases more slowly, it is still learning; it is just learning things that do not reduce the loss as much.
- Would weight smoothing help with small batch size?
- Maybe increase the class-weight loss coefficient.
- Maybe increase batch size to reduce the chance of no-signal batches.
- Build a curriculum?
- Smooth delta weight, reduce class weight, increase focal loss, use a p(correct) map?
- Which samples do we perform well on? Maybe use late-training performance to determine sample weights, then start a new run with those weights.

## Code / Repo Cleanup

- Find nicer abstractions between the training scripts.
- De-duplicate code, fixes, and optimizations.

## Paper / Implementation Notes

### VQ-VAE / LFQ

- Interesting idea for overcoming approximation error in the straight-through estimator `x + (f(x) - x).detach()`:
  https://github.com/cfifty/rotation_trick
- Useful for discrete ram vae

### Attention Backend

- Benchmark xFormers or FlashAttention after revisiting DiT action masking.
- If I remove the action mask, re-check whether the attention backend can be simplified and sped up.

## DiT Denoising Step Count

In this repo, the DiT learns a continuous velocity field during training, and the ODE step count is only used at inference. The training eval in `train_video_latent_dit.py:511` measures `flow_loss` and `x0_mse` under teacher forcing at a sampled timestep, so it cannot tell you the best denoising step count. The actual step count only enters the sampler in `latent_utils.py:211`.

The code already treats step count as a post-training tradeoff:

- Training previews default to 64 steps in `train_video_latent_dit.py:183`.
- Interactive play defaults to 8 steps in `play_world_model.py:69` and `play_world_model.py:132`.

The right way to choose it is a validation sweep on held-out episodes after training. First fix the sampler, CFG scale, context length, and rollout horizon, because the best step count depends on those too. Then sweep values like:

- 8
- 12
- 16
- 24
- 32
- 48
- 64
- 8
- 12
- 1

Measure the metric you actually care about:

- Full denoising quality after integrating from noise, not training loss.
- Autoregressive rollout drift over multiple predicted latents, if world-model stability matters.
- Decoded frame quality or task-level metrics, if latent MSE is not aligned with what you care about.
- Runtime per generated latent or per rollout.

Practical rule: pick the smallest step count that is within a small tolerance of the best validation score, rather than the absolute best score regardless of cost. For this project, rollout error is usually more meaningful than one-step `x0_mse`, because solver error compounds over autoregressive prediction.

## Two-Phase Decoder Strategy

This is a solid strategy. It is essentially the approach used by VQ-VAE-2, LTX-Video, and other high-quality latent generative models. The core insight is that the encoder's job (structured latent) and the decoder's job (sharp reconstruction) have conflicting optimization pressures, so it makes sense to decouple them.

### Phase 1: Structured Latent

Why it works:

- High KL + weak decoder forces the encoder to actually use the latent instead of bypassing it.
- Auxiliary losses such as RAM alignment, next-frame prediction, and temporal smoothness impose additional structure that should help the downstream DiT.
- The goal here is not visual quality yet, but information content and latent structure.
- This matches the deliberately weak decoder principle from the VQ-VAE paper.

### Phase 2: Sharp Reconstruction

Why it works:

- Freezing the encoder prevents the latent space from degrading.
- A stronger decoder with more channels, more layers, or attention can focus purely on reconstruction.
- GAN training is much more stable when the encoder is not still moving.
- The discriminator can push toward perceptually sharp outputs without distorting the latent space itself.

### Potential Issues

1. Information bottleneck may be too tight. If Phase 1's KL is so high that the latent discards fine details, no decoder can recover them. Check effective latent utilization, such as active dimensions and KL per dimension, before freezing.
2. Decoder capacity jump. Moving from a weak to a strong decoder is a distribution shift. Consider starting Phase 2 from the Phase 1 decoder weights and gradually adding capacity, rather than replacing the decoder outright.
3. GAN mode collapse on a frozen encoder. If the latent does not encode enough to distinguish certain frames, the decoder may hallucinate plausible but incorrect details. That may be fine for visual quality, but not for fidelity-sensitive downstream tasks.
4. This idea is already showing up repeatedly in these notes, which is a good sign that it is worth testing explicitly.

### Concrete Plan

- Phase 1: `--kl-weight 1e-2`, keep the current base channels, enable all auxiliary losses, and train until KL stabilizes and latent metrics look good.
- Phase 2: freeze the encoder, increase `--base-channels` or add decoder-only attention layers, add `--gan-weight`, drop KL and auxiliary losses, and train with reconstruction + GAN only.

Important extra step: validate the latent before committing to Phase 2. Sample some latents, check that dimensions are active, verify that interpolations are smooth, and confirm that the DiT can model the distribution. If the latent is bad, it is much cheaper to rerun Phase 1 than to discover the problem after Phase 2.
