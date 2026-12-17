// Frame generation (#61): the camera-motion guess. One group per
// candidate motion; the group sums |a(p - v) - b(p + v)| over the whole
// image less `margin` at each side (every pixel votes, so a flat-looking
// small copy still gives a clear minimum). Candidates are the previous
// level's answer x `mul`, +- `radius`; `rel_penalty` breaks ties toward
// small changes. `fg_pick` then keeps the lowest.
#include "fg_common.hlsli"

Texture2D<float> a : register(t0);
Texture2D<float> b : register(t1);
StructuredBuffer<int2> centre : register(t2);
RWStructuredBuffer<float> costs : register(u0);

groupshared float partial[256];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    int k = 2 * radius + 1;
    int2 d = grid_pos(int(gid.x), k) - radius;
    int2 v = centre[0] * mul + d;
    int2 lo = int2(margin, margin);
    int2 hi = int2(size) - margin;
    int w = hi.x - lo.x;
    int n = w * (hi.y - lo.y);
    float s = 0;
    for (int i = int(gi); i < n; i += 256)
    {
        int2 p = lo + grid_pos(i, w);
        int2 pa = clamp(p - v, 0, int2(size) - 1);
        int2 pb = clamp(p + v, 0, int2(size) - 1);
        s += abs(a.Load(int3(pa, 0)) - b.Load(int3(pb, 0)));
    }
    partial[gi] = s;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128; stride > 0; stride >>= 1)
    {
        if (gi < stride)
            partial[gi] += partial[gi + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0)
        costs[gid.x] = partial[0] / max(n, 1) * (1.0 + rel_penalty * (abs(d.x) + abs(d.y)));
}
