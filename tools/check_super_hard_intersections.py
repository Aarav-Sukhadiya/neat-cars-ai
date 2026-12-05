import json
import math

with open("data/tracks/super_hard.json", "r") as f:
    cps = json.load(f)

INTERSECTIONS = [(2000, 2000), (1500, 1000)]

def dist_to_cp(cx, cy, cp):
    mid_x = (cp[0] + cp[2]) / 2
    mid_y = (cp[1] + cp[3]) / 2
    return math.hypot(mid_x - cx, mid_y - cy)

for idx, (ix, iy) in enumerate(INTERSECTIONS):
    print(f"\n--- INTERSECTION {idx+1} at ({ix}, {iy}) ---")
    
    # Find gaps spanning this intersection
    for i in range(len(cps)):
        c1 = cps[i]
        c2 = cps[(i + 1) % len(cps)]
        
        mid1_x = (c1[0] + c1[2]) / 2
        mid1_y = (c1[1] + c1[3]) / 2
        mid2_x = (c2[0] + c2[2]) / 2
        mid2_y = (c2[1] + c2[3]) / 2
        
        dist1 = dist_to_cp(ix, iy, c1)
        dist2 = dist_to_cp(ix, iy, c2)
        
        # If the segment between checkpoint i and i+1 crosses near the intersection
        if dist1 < 400 and dist2 < 400:
            gap_dist = math.hypot(mid2_x - mid1_x, mid2_y - mid1_y)
            if gap_dist > 200:
                print(f"Gap across intersection: Checkpoint {i} -> {(i+1)%len(cps)}")
                print(f"  Distance: {gap_dist:.1f} pixels")
                print(f"  CP {i} distance from center: {dist1:.1f}")
                print(f"  CP {(i+1)%len(cps)} distance from center: {dist2:.1f}")
                print(f"  Estimated crossing time (at 1000 px/s): {gap_dist / 1000:.2f} seconds")

