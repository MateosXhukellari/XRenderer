// Frame generation (#61): symmetric block matching (included twice, see
// MAX_CANDIDATES below). One group per 8x8
// block of this level; its 64 threads share the candidates. For each
// candidate half-motion v (the start +- radius, `step` apart) the cost is
// the mean |a(p - v) - b(p + v)| over the block, times
// (1 + rel_penalty * moved) plus penalty * moved, so flat blocks keep the
// smallest change and repeating textures need a clearly better match far
// away. The start is 0, or the coarser level's vector (FLAG_INIT). With
// FLAG_GLOBAL a second window around the camera guess competes; with
// FLAG_SUBPIXEL a parabola through the best cost and its neighbours adds
// a fraction of a step. Vectors go to `vec` (one per block); fg_median
// cleans them up afterwards.
#include "fg_common.hlsli"

Texture2D<float> a : register(t0);
Texture2D<float> b : register(t1);
Texture2D<float2> coarse : register(t2);
StructuredBuffer<int2> camera : register(t3);
RWTexture2D<float2> vec : register(u0);

// MAX_CANDIDATES is set by the including file: fg_search_wide.hlsl (the
// 1/4-size level, +-8 plus the camera window) or fg_search_narrow.hlsl
// (+-1 and quarter steps). Shared memory is sized for it, and a smaller
// size lets more groups run at once.
groupshared float cost[MAX_CANDIDATES];
// Per candidate and block row: the work is spread over (candidate, row)
// pairs, so all 64 threads are busy even with 9 candidates.
groupshared float row_sum[MAX_CANDIDATES * BLOCK];

// Sum of |a(p - v) - b(p + v)| over one row of the block, inside the image.
// Whole-pixel motions read pixels directly; the rest interpolate.
float row_sad(uint2 block, float2 v, uint row, bool whole)
{
    uint2 p0 = block * BLOCK;
    uint y = p0.y + row;
    if (y >= size.y)
        return 0;
    uint x1 = min(p0.x + BLOCK, size.x);
    int2 hi = int2(size) - 1;
    int2 iv = int2(v);
    float s = 0;
    [loop]
    for (uint x = p0.x; x < x1; x++)
    {
        if (whole)
        {
            int2 p = int2(x, y);
            s += abs(a.Load(int3(clamp(p - iv, 0, hi), 0)) - b.Load(int3(clamp(p + iv, 0, hi), 0)));
        }
        else
        {
            float2 p = float2(x, y);
            s += abs(sample_at(a, p - v) - sample_at(b, p + v));
        }
    }
    return s;
}

// Candidate i of a k-wide window (radius r) around `start`.
float2 candidate(float2 start, int k, int r, int i, out float moved)
{
    int2 d = grid_pos(i, k) - r;
    moved = step * (abs(d.x) + abs(d.y));
    return start + step * float2(d);
}

int lowest(int first, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
    {
        if (cost[first + i] < cost[first + best])
            best = i;
    }
    return best;
}

// Parabola through c_minus, c0, c_plus: the offset of its minimum, in
// steps, within +-0.5; 0 if the curve is flat or bends the wrong way.
float vertex(float c_minus, float c0, float c_plus)
{
    float den = c_minus - 2.0 * c0 + c_plus;
    return den > 1e-6 ? clamp(0.5 * (c_minus - c_plus) / den, -0.5, 0.5) : 0.0;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint2 block = gid.xy;
    float2 start = 0;
    if (flags & FLAG_INIT)
    {
        // PyTorch "nearest": source index floor(dst * in / out).
        uint2 src = min(block * prev_blocks / blocks, prev_blocks - 1);
        start = coarse.Load(int3(src, 0)) * scale;
        if (flags & FLAG_ROUND)
            start = round(start);
    }
    int k = 2 * radius + 1;
    int n = k * k;
    bool global_on = (flags & FLAG_GLOBAL) != 0;
    int kw = 2 * window + 1;
    int nw = global_on ? kw * kw : 0;
    float2 gstart = global_on ? float2(camera[0]) : 0;

    // Whole-pixel candidates when the step and both starts are whole.
    bool whole = step == 1.0 && all(start == round(start));
    [loop]
    for (int j = int(gi); j < (n + nw) * int(BLOCK); j += 64)
    {
        int i = int(uint(j) / BLOCK);
        uint row = uint(j) % BLOCK;
        float moved;
        float2 v = i < n ? candidate(start, k, radius, i, moved)
                         : candidate(gstart, kw, window, i - n, moved);
        row_sum[j] = row_sad(block, v, row, whole);
    }
    GroupMemoryBarrierWithGroupSync();
    uint2 p0 = block * BLOCK;
    uint2 p1 = min(p0 + BLOCK, size);
    float pixels = float((p1.x - p0.x) * (p1.y - p0.y));
    [loop]
    for (int i = int(gi); i < n + nw; i += 64)
    {
        float s = 0;
        [loop]
        for (uint row = 0; row < BLOCK; row++)
            s += row_sum[i * int(BLOCK) + int(row)];
        float moved;
        if (i < n)
            candidate(start, k, radius, i, moved);
        else
            candidate(gstart, kw, window, i - n, moved);
        cost[i] = s / pixels * (1.0 + rel_penalty * moved) + penalty * moved;
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0)
        return;

    int best = lowest(0, n);
    int2 bd = grid_pos(best, k);
    float2 v = start + step * float2(bd - radius);
    if (flags & FLAG_SUBPIXEL)
    {
        // Neighbours outside the window are clamped to it; on the
        // window's edge there is no neighbour outside, so no offset.
        int2 lo = max(bd - 1, 0), hi = min(bd + 1, k - 1);
        float c0 = cost[best];
        float ox = vertex(cost[bd.y * k + lo.x], c0, cost[bd.y * k + hi.x]);
        float oy = vertex(cost[lo.y * k + bd.x], c0, cost[hi.y * k + bd.x]);
        if (bd.x == 0 || bd.x == k - 1)
            ox = 0;
        if (bd.y == 0 || bd.y == k - 1)
            oy = 0;
        v += step * float2(ox, oy);
    }
    if (global_on)
    {
        int gb = lowest(n, nw);
        if (cost[n + gb] < cost[best])
            v = gstart + step * float2(grid_pos(gb, kw) - window);
    }
    vec[block] = v;
}
