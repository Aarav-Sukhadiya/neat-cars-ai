import json
import math

with open("data/tracks/super_hard.json", "r") as f:
    cps = json.load(f)

for i in range(len(cps)):
    c1 = cps[i]
    c2 = cps[(i + 1) % len(cps)]
    mid1_x = (c1[0] + c1[2]) / 2
    mid1_y = (c1[1] + c1[3]) / 2
    mid2_x = (c2[0] + c2[2]) / 2
    mid2_y = (c2[1] + c2[3]) / 2
    dist = math.hypot(mid2_x - mid1_x, mid2_y - mid1_y)
    
    if dist > 250:
        print(f"Gap {i:3d} -> {(i+1)%len(cps):3d}: {dist:.1f} pixels (From {mid1_x:.0f},{mid1_y:.0f} to {mid2_x:.0f},{mid2_y:.0f})")
