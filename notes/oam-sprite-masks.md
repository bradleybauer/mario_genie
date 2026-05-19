# OAM Sprite Masks For Video VAE Loss Weighting

## Motivation

The video autoencoders are weak at tracking small moving sprites. The existing temporal changed-pixel loss boost helps, but it is not specific enough: it catches animation, flicker, palette changes, and background motion, while still missing sprites that move with the camera or remain locally stable.

A useful training-time signal is the NES sprite object attribute memory. OAM gives a hardware-level description of where sprites are being drawn, so it can produce a pseudo-mask for loss weighting without relying on semantic, game-specific labels such as `enemy0_x_screen`.

## What Mesen Exposes

Mesen exposes true NES PPU sprite RAM through the debugger/Lua memory API.

Relevant source locations:

- `mesen/Core/Shared/MemoryType.h` defines `NesSpriteRam` and `NesSecondarySpriteRam`.
- `mesen/Core/NES/NesPpu.cpp` registers `_spriteRam` as `MemoryType::NesSpriteRam` and `_secondarySpriteRam` as `MemoryType::NesSecondarySpriteRam`.
- `mesen/Core/Debugger/LuaApi.cpp` exposes every `MemoryType` under `emu.memType`, so Lua can read `emu.memType.nesSpriteRam`.

Example Lua read pattern:

```lua
local oam_type = emu.memType.nesSpriteRam
local oam_size = emu.getMemorySize(oam_type) -- expected: 256

local oam = {}
for i = 0, oam_size - 1 do
  oam[i + 1] = emu.read(i, oam_type)
end
```

Mesen also ships a sprite box Lua script at `mesen/UI/Debugger/Utilities/LuaScripts/NesSpriteBox.lua`. It reads OAM and draws sprite rectangles. Its core interpretation is:

- OAM entries are 4 bytes: `Y`, `tile_index`, `attributes`, `X`.
- NES displayed sprite Y is `oam_y + 1`.
- Sprite width is 8 pixels.
- Sprite height is 8 or 16 pixels depending on `ppu.control.largeSprites`.
- Attribute bit `0x20` marks background-priority sprites.

## Raw Sprite Mask Export

Data Recording now writes a sprite-viewer-derived boolean sidecar at `<recording>.sprite_mask.npy`.

The mask is rendered through Mesen's existing `PpuTools::GetSpriteList` path with a transparent background, then cropped to the sprite viewer's default visible region. For NES recordings this produces shape `(frames, 240, 256)`, where each `true` value is a non-transparent sprite pixel according to the same tile/OAM/flip logic used by the debugger sprite viewer. The implementation is console-general for any emulated system with PPU sprite tools, although the rest of the raw dataset pipeline may still be NES-oriented.

This sidecar is the preferred training signal when present because it is pixel-shaped rather than coarse OAM rectangles.

## What Mesen Did Not Expose Directly Before This Export

Mesen did not previously expose a ready-made per-pixel sprite mask through Lua or the data recorder.

Important distinction:

- `emu.getScreenBuffer()` returns final RGB pixels after composition and filtering. It does not tell whether a pixel came from a sprite or background.
- `SpriteMask` in the NES PPU code is the real NES `PPUMASK` left-edge sprite clipping flag, not a segmentation mask.
- The built-in data collector writes frame numbers, `NesInternalRam`, optional `NesWorkRam`, and input. It does not currently write `NesSpriteRam`.

So the current `.ram.npy` files may include a game's CPU-side OAM shadow at `$0200-$02FF`, but that is not guaranteed across games. True PPU OAM should be recorded separately from `MemoryType::NesSpriteRam`.

## Sprite Viewer Internals

Mesen's debugger Sprite Viewer can render sprite previews internally.

Relevant source locations:

- `mesen/InteropDLL/DebugApiWrapper.cpp` exports `GetSpritePreviewInfo` and `GetSpriteList`.
- `mesen/Core/NES/Debugger/NesPpuTools.cpp` implements `GetSpriteInfo` and `GetSpritePreview`.

Those internals decode CHR tile bits, apply horizontal and vertical flip flags, select 8x8 or 8x16 sprite mode, and write `0` for transparent sprite pixels. That means Mesen has enough logic to produce pixel-accurate sprite alpha, but it is not exposed as a simple Lua/data-recording artifact.

## Practical Options

### 1. Coarse OAM Rectangle Mask

Record true OAM as `(frames, 256)` bytes, then rasterize rectangles offline:

1. Split each frame's OAM into 64 entries of 4 bytes.
2. For each entry, read `y`, `tile`, `attr`, `x`.
3. Use visible Y as `y + 1`.
4. Drop offscreen sprites, for example `visible_y >= 240`.
5. Use width 8 and height 8 or 16.
6. Draw rectangles into a binary mask.
7. Resize the mask from NES resolution to the VAE training frame size.
8. Dilate slightly, and optionally apply a temporal max over nearby frames to cover flicker.

This is cheap and likely sufficient for loss upweighting.

### 2. Pixel-Accurate Sprite Mask

Port or call the Sprite Viewer logic:

1. Decode each sprite's tile data from CHR ROM/RAM.
2. Apply OAM attributes: palette, horizontal flip, vertical flip, background priority.
3. Treat sprite color index `0` as transparent.
4. Composite nonzero sprite pixels into a binary sprite mask.

This is more faithful, but it requires recording or reconstructing the relevant CHR/PPU state as well as OAM. It is probably not necessary for the first loss-weighting experiment.

## Recommended Experiment

Start with the coarse rectangle mask.

The training-side loss already supports per-pixel weighting through `pixel_weight` in `focal_cross_entropy`. The existing video VAE trainer builds `pixel_weight` from `temporal_change_weight`; the OAM sprite mask can be another additive factor.

Suggested composition:

```python
weight = 1.0
weight = weight + change_boost * changed_pixels
weight = weight + sprite_boost * sprite_mask
weight = weight / weight.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
```

Mean-normalizing the weight map keeps the reconstruction loss scale stable, so KL, GAN, and auxiliary weights do not silently change when sprite boosting is enabled.

Initial ablations:

1. Current changed-pixel boost only.
2. OAM rectangle mask boost only.
3. Changed-pixel boost plus OAM rectangle mask boost.

Reasonable starting values:

- `temporal_change_boost`: current value or modestly reduced.
- `sprite_boost`: 2.0 to 4.0.
- Mask dilation: 1 to 3 pixels at NES resolution, or equivalent after resize.

## Generalization Notes

Semantic RAM addresses such as SMB1 enemy slots are game-specific. OAM is much more general because every NES game that draws sprites must eventually populate PPU sprite RAM.

The CPU-side OAM shadow location is game-specific. SMB1-like games often mirror sprite data in internal RAM around `$0200-$02FF`, but other games can lay out their shadow buffers differently, update OAM directly, or use multiple staging areas. Therefore, for a game-general collector, prefer Mesen's true `NesSpriteRam` over reduced/internal RAM columns.

The mask does not need to be perfect. For loss weighting, it only needs to say: pay extra attention near hardware sprite regions. Rectangle masks are noisy, but that noise is acceptable if the boost is moderate and mean-normalized.
