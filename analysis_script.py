import numpy as np
import cv2
import glob

# Find the recording files
files = glob.glob("data/raw/Super Mario Bros. 3 (USA) (Rev 1) 5_19_2026 9:13:42*.ram.npy")
if not files:
    print("Could not find data files.")
    exit(1)

prefix = files[0].replace(".ram.npy", "")
print(f"Analyzing prefix: {prefix}")

ram = np.load(f"{prefix}.ram.npy")
wram = np.load(f"{prefix}.wram.npy")
sprite_mask = np.load(f"{prefix}.sprite_mask.npy")
avi_path = f"{prefix}.avi"

# Try different addresses for in-level. 
# Sometimes $0715 or $0712 are used.
# Let's just use sprite_mask density alone first to find where "things are happening"
mask_sums = np.sum(sprite_mask, axis=(1,2))
in_level = mask_sums > 100

def get_ranges(mask):
    ranges = []
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start > 100: # at least 100 frames
                ranges.append((start, i))
            start = None
    if start is not None:
        ranges.append((start, len(mask)))
    return ranges

ranges = get_ranges(in_level)
print(f"Found {len(ranges)} level ranges.")

all_points = []
for r_start, r_end in ranges:
    length = r_end - r_start
    if length > 800:
        all_points.append(r_start + 300)
        all_points.append((r_start + r_end) // 2)
        all_points.append(r_end - 300)
    else:
        all_points.append((r_start + r_end) // 2)

all_points = sorted(list(set(all_points)))
if len(all_points) > 15:
    indices = np.linspace(0, len(all_points)-1, 15, dtype=int)
    samples = [all_points[i] for i in indices]
else:
    samples = all_points

cap = cv2.VideoCapture(avi_path)

header = f"{'Frame':<8} {'Mask':<6} {'Time':<5} {'Obj':<4} {'OAM_V':<6} {'OAM_First4':<20} {'AVI_Mean':<10} {'Max/Min':<10} {'NonB'}"
print(header)
print("-" * len(header))

for idx in samples:
    oam = ram[idx, 0x0200:0x0300].reshape(-1, 4)
    oam_v = 0
    for i in range(64):
        y = oam[i, 0]
        if y < 239 and y != 0xff:
            oam_v += 1
    
    first_4_oam = oam[0].tolist()
    
    # SMB3 Time is at WRAM 0x05F0-0x05F2
    time_val = f"{wram[idx, 0x05f0]}{wram[idx, 0x05f1]}{wram[idx, 0x05f2]}"
    objset = wram[idx, 0x0728]
    
    mask_count = np.sum(sprite_mask[idx])
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    if ret:
        mean_v = np.mean(frame)
        max_v = np.max(frame)
        min_v = np.min(frame)
        non_black = mean_v > 5
    else:
        mean_v = max_v = min_v = 0
        non_black = False

    print(f"{idx:<8} {mask_count:<6} {time_val:<5} {objset:<4} {oam_v:<6} {str(first_4_oam):<20} {mean_v:<10.2f} {max_v}/{min_v:<9} {non_black}")

cap.release()
