import numpy as np
import cv2
import os

base = "data/raw/Super Mario Bros. 3 (USA) (Rev 1) 5_19_2026 9:13:42 PM"
ram = np.load(f"{base}.ram.npy")
mask = np.load(f"{base}.sprite_mask.npy")

mask_counts = mask.sum(axis=(1, 2))
n_frames = len(ram)

time_val = ram[:, 0x05EE].astype(int) * 100 + ram[:, 0x05EF].astype(int) * 10 + ram[:, 0x05F0].astype(int)
objset = ram[:, 0x070A]
in_level = (time_val > 0) & (objset > 0)
mask_nonempty = mask_counts > 0

print(f"Total frames: {n_frames}")
print(f"In-level: {in_level.sum()}, Mask-nonempty: {mask_nonempty.sum()}")
print(f"In-level & Mask-nonempty: {(in_level & mask_nonempty).sum()}")
print(f"In-level & Mask-empty: {(in_level & ~mask_nonempty).sum()}")
print(f"Not in-level & Mask-nonempty: {(~in_level & mask_nonempty).sum()}")

def get_ranges(arr):
    if len(arr) == 0: return []
    ranges = []
    start = None
    for i, val in enumerate(arr):
        if val and start is None:
            start = i
        elif not val and start is not None:
            ranges.append((start, i - 1))
            start = None
    if start is not None:
        ranges.append((start, len(arr) - 1))
    return ranges

print("\nFirst few in-level ranges:", get_ranges(in_level)[:5])
print("First few mask-nonempty ranges:", get_ranges(mask_nonempty)[:5])

empty_in_level_indices = np.where(in_level & ~mask_nonempty)[0]
if len(empty_in_level_indices) > 0:
    print(f"\nExample in-level frames with empty mask (sampling up to 5):")
    cap = cv2.VideoCapture(f"{base}.avi")
    for idx in empty_in_level_indices[:5]:
        oam = ram[idx, 0x0200:0x0300].reshape(-1, 4)
        visible_oam_count = (oam[:, 0] < 239).sum()
        
        # AVI brightness
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        brightness = frame.mean() if ret else "N/A"
        
        print(f"Frame {idx}: mask_count={mask_counts[idx]}, time={time_val[idx]}, objset={objset[idx]}, visible_oam={visible_oam_count}, brightness={brightness:.2f}")
        print(f"  OAM raw (first 8 entries): {ram[idx, 0x0200:0x0220].tolist()}")
    cap.release()
