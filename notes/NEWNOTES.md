# Research and Experiment Notes

Cleaned from a raw capture. Paper and project descriptions below are brief
context, not endorsements. Social-post summaries are pointers; check the linked
source before relying on its claims. Items marked **verify** were not confidently
identified.

## Experiments to Try

### VAE latents and downstream DiT

- Test a weaker decoder with a stronger encoder. The first higher-KL runs were
  inconclusive; stronger KL may have weakened the temporal-consistency and
  next-frame-prediction auxiliary losses. The downstream DiT is the main
  criterion, so train it on the more-regularized latents and compare generated
  video quality rather than judging only the auxiliary losses. Expect a possible
  quality drop.
- Try [Free bits], including per-channel KL.
- Compare training the DiT on posterior samples versus posterior means, and
  check for VAE train/inference mismatch.
- Profile world-model inference to determine whether poor results come from the
  VAE or the DiT.
- Visualize DiT trajectories through the latent space with [UMAP]. Hypothesis:
  the initial DiT-AR model gets stuck in sparse, spiky latent regions; a smoother,
  more regularized latent distribution might help.
- Try a two-stage decoder experiment: first learn structured latents with a
  restrained decoder; then freeze the encoder and strengthen the decoder, adding
  GAN loss in the second stage. Check active latent dimensions and reconstruction
  fidelity before freezing.
- Run a larger experiment with GAN loss; GAN loss previously appeared to
  stabilize video-VAE training.

### Data, conditioning, and objectives

- Train on multiple visual styles and level layouts, including randomized
  layouts. Oversample or increase sample weights for underrepresented vanilla
  Mario examples.
- Compare [SimCLR], [MoCo], and [SigLIP] as representation-learning references.
- Explore JEPA-style representation similarity; [I-JEPA] is a concrete
  reference. Also test representation-distribution matching and
  multi-resolution flow matching.
- Try edge/gradient losses and object-aware weighting. Use [NES OAM] data for
  sprite information; compare with sprite masks from the [Mesen emulator].
- Before conditioning the posterior on RAM, use the RAM embedding already
  available. Another option: non-temporal multi-head attention over RAM instead
  of a simple RAM embedding.
- Do not temporally downsample RAM. Shift action and RAM targets by one frame:
  they appear one frame early because the emulator data was captured at the end
  of each frame.
- Consider palette perturbation and its effect on the latent: augmentation may
  encourage reconstruction of the clean image from a neighborhood in data and
  latent space, but may also work against KL regularization.
- Try low-rank noise with a configurable random distribution.

### Architecture ideas

- Try a masked autoencoder with 100% noise probability in a rectangular region.
- Explore "MPEG-diffusion": spend fewer denoising steps on low-detail
  background regions and more on high-detail regions. Related ideas:
  phase-aligned RoPE and foveated diffusion; compare against
  [Level-of-Token Diffusion] and [Active Vision Transformers].
- Explore background-informed sprite masks, using RAM to identify sprites and
  background information to help separate layers in a layered VAE.
- Layered-VAE idea: decode background and foreground/sprite layers plus an
  alpha or depth mask, then composite. Encourage sparse foreground masks and
  temporally stable layers.
- Try patchified ViTs with 8x8 patches; also test patchifying the DiT latent
  (for example 7x7 and 14x14 grids) to make larger latent maps practical.
- Explore single-stream versus dual-stream transformers and joint versus
  cross-attention.
- Consider 3D [RoPE] for temporal and spatial positions, and test whether
  increasing attention-head count as well as head dimension improves capacity.
- [Register tokens] in ViTs are worth testing.
- Compare [ConvNeXt] with attention-based architectures; its depthwise
  convolutions provide a useful convolutional baseline.
- Explore [Binarized Neural Networks / Bonsai 8B].
- Investigate 8-bit and 4-bit formats, including [NVIDIA NVFP4].
- "PV-VAE", "looped TFS / ELT", and "Anon optimizer": **verify** exact names
  before selecting implementations.

### Game data and evaluation

- Collect internet video and ROM-hack footage; look for examples with palettes
  close to the target game. [ROMhacking.net] and [YouTube] are starting points.
- Collect more serious speedrunner [TAS] examples.
- Build challenge sets for "no coins" and "stomp all enemies."
- Record a fixed test case for simulation on [Vast.ai] so each model change can
  be checked continuously.
- Use [MLflow] to track experiment configuration and results.
- [SuperAstra announcement] is a live-editing example for Super Nintendo games
  using an AI coding model; potentially useful for ROM/world-model tooling.
- Explore world mapping, level editing, and creative control for learned world
  models.
- Explore code-world models and the idea of treating coding agents as world
  models. Consider fine-tuning a global map representation.
- "Matrix Game 4": the note's impression is that it may rely on an underlying
  game engine with an upscaling/detail pass; **verify the release and method
  before treating that as established**.
- "WorldPlay 2": **source needed**. The two arXiv links originally placed next
  to this name are unrelated: one is about robust softmax testing and the other
  is a recurrent looped transformer.
- "Magi-2", "Hy-nomas", and "JST-2": **verify exact project names and sources**.
- "Genie 4?": speculative. [Google DeepMind's Genie page] is a relevant
  world-model reference, but does not confirm a Genie 4 release.
- Personal/parked note: revisit the 5-MeO topic only if needed; it is not a
  project experiment.

## Named Concepts and Papers

### Diffusion, video, and representations

- [Continuous-Time Distribution Matching (CDM)] is a few-step diffusion
  distillation method that applies distribution matching continuously along
  trajectories, rather than only at fixed timesteps.
- [Level-of-Token Diffusion] uses mixed-size spatial tokens to allocate more
  computation to detailed regions and fewer tokens to simpler regions.
- [Serial-to-Parallel Diffusion (S2PD)] uses autoregressive diffusion at high
  noise, then parallel diffusion at low noise, aiming to combine consistent
  state transitions with faster refinement. Related posts: [S2PD announcement],
  [S2PD author post], [S2PD consistency results], and [S2PD method].
- [Iris-3B] studies pixel-space diffusion. Its reported downstream comparisons
  do not show a clear advantage over latent-space models, despite competitive
  image generation.
- [Self-Teaching Autoencoder] proposes training an autoencoder through
  agreement between representations of input and reconstruction, with a
  regularizer to avoid representation collapse.
- [WavFlow] applies flow matching directly to raw audio waveforms, using
  waveform patchification and amplitude lifting instead of a compressed audio
  latent.
- [DanceOPD] is on-policy generative-field distillation for combining
  capabilities in flow-matching models.
- [DiffusionOPD] frames multi-task diffusion-model training as on-policy
  distillation from specialist teachers into a shared student.
- The [RAD announcement] describes a diffusion-model family intended to
  reduce training iterations and sampling steps; see also the
  [RAD digest repost], and check the paper for the actual evaluation setup.
- [Active Vision Transformers] use foveated observations to reduce token count
  while accumulating information over multiple views.
- GuaVAE uses a DiT-derived feature-alignment signal to tune a VAE encoder
  for generative latents; see the [GuaVAE announcement] and
  [GuaVAE digest repost].
- **Probabilistic Transformers (ProbFormer)** represent tokens as Gaussian
  distributions for uncertainty-aware refinement; see the
  [Probabilistic Transformers post] and [ProbFormer digest repost].
- The classifier-free-guidance bookmarks discuss its theory and related
  guidance methods: [Classifier-free guidance theory],
  [Classifier-free guidance explanation thread], and
  [CFG interpretation post].

### Looped models

- [Looped Diffusion Transformer] reuses shared transformer blocks within each
  denoising step to add computation without increasing parameter count; see the
  [Looped Diffusion Transformer post], [Looped DiT digest repost], and
  [Looped-transformer view of DiT sampling].
- [The Surprising Effectiveness of Shared Memory in Looped Transformers]
  studies sharing memory across recursions to reduce context-memory use; see
  the [Shared-memory looped-transformer post].
- [Recurrent Looped Transformer] combines a causal encoder with recurrent
  state updates for sequence-length-dependent computation.
- [Decoding Looped Transformers Better for (Almost) Free] introduces LoopCD,
  a training-free decoding method that contrasts predictions from different
  recurrent passes. Related posts: [LoopCD post], [LoopCD author post], and
  [LoopCD / Apple MLR].
- [Adaptively Looped Diffusion Language Models] is an Amazon AGI paper about
  allocating looped computation in diffusion language models; see the author
  post and [Adaptively Looped DLM digest repost].
- [Towards Looped Models Done Right, Part I] compares loop topology,
  input-injection, and recurrent-state choices.

### Optimization and training

- [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations]
  studies constant learning rates with cooldowns and stochastic weight
  averaging as alternatives to fixed-duration cosine schedules.
- [A Fix for Softmax and Cross-Entropy] describes numerical edge cases in
  common implementations and proposes mathematically equivalent fixes; see the
  [Softmax property-test post] and [softmax-fix paper thread].
- [Property-Based Testing for Robust Softmax and Cross-Entropy] tests a
  proposed fix and reports another edge case; it is a separate follow-up.
- [One LR Doesn't Fit All for Transformers] proposes layerwise learning rates
  based on differences in layer training dynamics.
- [Gradient-free optimization post] discusses pretraining speedups without
  backpropagation; treat its reported speedup as a claim to validate.
- [Weight-space programming post] describes proposing, scoring, and
  retaining model weight edits against evaluation tasks, without a conventional
  training run.
- [alphaXiv replication post] reports replications of weight-space-editing
  experiments; its results are not a substitute for the original write-up.
- The [fwDiT] repost describes forwarding internal diffusion-transformer
  features across sampling steps.

### Architecture references from the "foundational work" list

- [Mixture of Experts (Switch Transformers)], [Grouped-Query Attention],
  [Multi-head Latent Attention], and [Mamba / selective state spaces].
- [Diffusion Language Models], [Test-Time Training], [Titans], and
  [Mixture of Depths].
- Efficiency references: [FlashAttention], [RoPE], and
  [Native Sparse Attention (NSA)]. For a short RoPE overview, see
  [Rotary Position Embeddings] on X.
- [Rectified Flow] is the base reference for rectified-flow training. "Reflow"
  refers to further rectification of learned trajectories; test whether it
  helps the downstream model before adding that stage.
## Other X Digest Bookmarks

All 22 X links were opened and their public post previews checked. Links for
topics already covered above are attached to those entries; the remaining
digest-only topics are listed here. These are summaries of visible reposts,
not independent reviews of the linked papers or claims.

- [RL for vision-language-action models] — challenges in applying PPO/GRPO
  post-training methods to VLA systems.
- [SGD and gradient flow] — argues that the zero-step-size limit is gradient
  flow, not an SDE.
- [Platonic Representation Hypothesis] — representation alignment and limits
  of global rotations.
- [Playable Minecraft world model] — reports training a playable model from
  scratch on a single GPU.
- [Diffusion-transformer sequence cost] — discusses the cost of longer token
  sequences at larger image sizes.
- [AnyFlow 2.0] — described as video-diffusion distillation from NVIDIA.
- [LPEGS] — Graphcore world-model work on learned perceptual,
  geometric-stable representations.
- [Stochastic-parrot / Riemann-Hypothesis joke] — an irreverent repost pairing
  a "stochastic parrot" reaction with a purported Riemann Hypothesis solution;
  it is not a serious argument about consciousness, and the claimed proof is
  not verified by the post.
- [LLMs and Lean] — argues formal tools can broaden participation in academic
  contributions.
- [Claim about recursive AI scientific discovery] — the repost claims Google /
  DeepMind demonstrated a recursive self-improvement loop for AI discovery;
  the X preview alone does not substantiate that claim.

### Links that need follow-up

- The shortened link after "VisReg" resolves to [VisReg repository], which
  returned HTTP 401 during inspection and may require access. **Verify before
  relying on it.**
- [Diffusion video bookmark] and [YouTube Short] were not identifiable from
  text-only page retrieval; review them manually if still relevant.
- "WorldPlay 2", "Matrix Game 4", "Magi-2", "Hy-nomas", and "JST-2" need
  reliable project pages or exact paper titles before adding links.
- The standalone links originally near "WorldPlay 2" are correctly labeled
  here by their actual arXiv titles:
  [Property-Based Testing for Robust Softmax and Cross-Entropy] and
  [Recurrent Looped Transformer].


<!-- Sources -->
[MLflow]: https://mlflow.org/
[ROMhacking.net]: https://www.romhacking.net/
[YouTube]: https://www.youtube.com/
[TAS]: https://tasvideos.org/
[Vast.ai]: https://vast.ai/
[SimCLR]: https://arxiv.org/abs/2002.05709
[MoCo]: https://arxiv.org/abs/1911.05722
[SigLIP]: https://arxiv.org/abs/2303.15343
[I-JEPA]: https://arxiv.org/abs/2301.08243
[UMAP]: https://umap-learn.readthedocs.io/en/latest/
[NES OAM]: https://www.nesdev.org/wiki/PPU_OAM
[Mesen emulator]: https://github.com/SourMesen/Mesen2
[RoPE]: https://arxiv.org/abs/2104.09864
[Register tokens]: https://arxiv.org/abs/2309.16588
[ConvNeXt]: https://arxiv.org/abs/2201.03545
[Binarized Neural Networks / Bonsai 8B]: https://prismml.com/news/bonsai-8b
[NVIDIA NVFP4]: https://developer.nvidia.com/blog/nvidia-blackwell-ultra-speeds-ai-factory-throughput-with-fp4-precision/
[Google DeepMind's Genie page]: https://deepmind.google/models/genie/
[Mixture of Experts (Switch Transformers)]: https://arxiv.org/abs/2101.03961
[Grouped-Query Attention]: https://arxiv.org/abs/2305.13245
[Multi-head Latent Attention]: https://arxiv.org/abs/2405.04434
[Mamba / selective state spaces]: https://arxiv.org/abs/2312.00752
[Diffusion Language Models]: https://arxiv.org/abs/2205.14217
[Test-Time Training]: https://arxiv.org/abs/2407.04620
[Titans]: https://arxiv.org/abs/2501.00663
[Mixture of Depths]: https://arxiv.org/abs/2404.02258
[FlashAttention]: https://arxiv.org/abs/2205.14135
[Native Sparse Attention (NSA)]: https://arxiv.org/abs/2502.11089
[Rectified Flow]: https://arxiv.org/abs/2209.03003
[Free bits]: https://arxiv.org/abs/1804.03599
[Continuous-Time Distribution Matching (CDM)]: https://arxiv.org/abs/2605.06376
[Level-of-Token Diffusion]: https://arxiv.org/abs/2610.05816
[Serial-to-Parallel Diffusion (S2PD)]: https://jefequien.github.io/S2PD/
[Iris-3B]: https://arxiv.org/abs/2610.09450
[Self-Teaching Autoencoder]: https://the-puzzler.github.io/blog/self-teaching-autoencoder/
[WavFlow]: https://facebookresearch.github.io/WavFlow/
[DanceOPD]: https://arxiv.org/abs/2606.27377
[DiffusionOPD]: https://arxiv.org/abs/2605.15055
[RAD announcement]: https://x.com/farrinsofian/status/2128249213452763645
[RAD digest repost]: https://x.com/bonkcrisp/status/2128275056035869081
[Active Vision Transformers]: https://x.com/shinjeong99/status/2127639885205188978
[GuaVAE digest repost]: https://x.com/bonkcrisp/status/2127802213774799025
[ProbFormer digest repost]: https://x.com/bonkcrisp/status/2129067210513555666
[Looped Diffusion Transformer]: https://arxiv.org/abs/2609.40305
[The Surprising Effectiveness of Shared Memory in Looped Transformers]: https://arxiv.org/abs/2610.02383
[Recurrent Looped Transformer]: https://arxiv.org/abs/2610.07591
[Decoding Looped Transformers Better for (Almost) Free]: https://arxiv.org/abs/2610.02185
[Adaptively Looped Diffusion Language Models]: https://x.com/arankomatsuzaki/status/2107473674211328010
[Adaptively Looped DLM digest repost]: https://x.com/bonkcrisp/status/2107505343865528787
[Looped DiT digest repost]: https://x.com/bonkcrisp/status/2106407316765442068
[Towards Looped Models Done Right, Part I]: https://arxiv.org/abs/2610.23036
[Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations]: https://arxiv.org/abs/2405.18392
[A Fix for Softmax and Cross-Entropy]: https://arxiv.org/abs/2610.31642
[Property-Based Testing for Robust Softmax and Cross-Entropy]: https://arxiv.org/abs/2610.36427
[One LR Doesn't Fit All for Transformers]: https://x.com/Shiwei_Liu66/status/2059910268516450524
[Gradient-free optimization post]: https://x.com/spicey_lemonade/status/2111636408540799141
[Weight-space programming post]: https://x.com/_matt_winters/status/2120595027999039640
[alphaXiv replication post]: https://x.com/askalphaxiv/status/2120573496078283191
[SuperAstra announcement]: https://x.com/scottastevenson/status/2096972908828426747
[Classifier-free guidance explanation thread]: https://x.com/ottogin1/status/2128190735774048410
[GuaVAE announcement]: https://x.com/MNakhodnov/status/2127773323774099838
[Softmax property-test post]: https://x.com/mmaaz_98/status/2115313177428975789
[softmax-fix paper thread]: https://x.com/askalphaxiv/status/2113885174673133971
[S2PD announcement]: https://x.com/_atewari/status/2107539123905110329
[S2PD author post]: https://x.com/jefequien/status/2107522323158913442
[Shared-memory looped-transformer post]: https://x.com/arXivBangers/status/2106990575883096532
[Looped Diffusion Transformer post]: https://x.com/askalphaxiv/status/2106284078077202738
[LoopCD post]: https://x.com/WeihaoUIC/status/2105903101316133186
[LoopCD author post]: https://x.com/onloglogn/status/2105919307364663546
[CFG interpretation post]: https://x.com/donghoon_ahn/status/2128254827486642584
[Probabilistic Transformers post]: https://x.com/shumpeiMaxwell/status/2128992937673679163
[Rotary Position Embeddings]: https://x.com/bonkcrisp/status/2130201769284075733
[RL for vision-language-action models]: https://x.com/bonkcrisp/status/2130041832835051714
[SGD and gradient flow]: https://x.com/bonkcrisp/status/2129609029320167856
[fwDiT]: https://x.com/bonkcrisp/status/2129601852937257254
[Platonic Representation Hypothesis]: https://x.com/bonkcrisp/status/2129254922206261574
[Playable Minecraft world model]: https://x.com/bonkcrisp/status/2129048684784398673
[Diffusion-transformer sequence cost]: https://x.com/bonkcrisp/status/2128969078513525235
[Looped-transformer view of DiT sampling]: https://x.com/bonkcrisp/status/2128852777816162457
[AnyFlow 2.0]: https://x.com/bonkcrisp/status/2128852131994034401
[LPEGS]: https://x.com/bonkcrisp/status/2128515454016618802
[Classifier-free guidance theory]: https://x.com/bonkcrisp/status/2128214357544698188
[LLMs and Lean]: https://x.com/bonkcrisp/status/2109396471359398260
[S2PD consistency results]: https://x.com/bonkcrisp/status/2107988471902093768
[S2PD method]: https://x.com/bonkcrisp/status/2107810604488474885
[LoopCD / Apple MLR]: https://x.com/bonkcrisp/status/2105999227276935183
[VisReg repository]: https://huggingface.co/BooBooWu/visreg
[Diffusion video bookmark]: https://youtu.be/INC_KW7qTG4
[YouTube Short]: https://youtube.com/shorts/BnrqupA2Y0Y
