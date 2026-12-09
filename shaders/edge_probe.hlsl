// Edge-steepness probe (#75): how hard the game's edges are, as numbers only.
//
// At each pixel x (and the same along y), with luma y[]:
//   step  = |y[x+1] - y[x]|      the 1-pixel step
//   rise  = |y[x+2] - y[x-1]|    the rise over 3 pixels around it
// A strong edge (rise >= RISE_MIN) is counted once, at its steepest step
// (step >= the step before it and > the step after it), into a histogram of
// min(step / rise, 1) with BINS bins. Rendered geometry without
// anti-aliasing gives about 1, supersampling about 0.68, a post-process blur
// (FXAA/TAA-like) about 0.47.
//
// Must match training/xrender_train/edges.py exactly (luma weights,
// threshold, peak rule, bins), so the game's numbers compare with the
// training data's.
//
// Compiled with FXC as cs_5_0. One thread per pixel, in 16x16 groups.

#define BINS 20
#define RISE_MIN 0.2

cbuffer Params : register(b0)
{
    uint2 size;  // frame width, height
    uint2 _pad;
};

Texture2D<float4> src : register(t0);   // captured frame (BGRA, read as RGBA)
RWByteAddressBuffer hist : register(u0); // BINS uints, cleared before each run

groupshared uint local_hist[BINS];

// Rec. 601 luma of the stored (sRGB-coded) values, as in edges.py.
float luma(int2 p)
{
    return dot(src.Load(int3(p, 0)).rgb, float3(0.299, 0.587, 0.114));
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    if (gi < BINS)
        local_hist[gi] = 0;
    GroupMemoryBarrierWithGroupSync();

    int2 p = int2(id.xy);
    [unroll]
    for (int axis = 0; axis < 2; axis++)
    {
        int2 d = axis == 0 ? int2(1, 0) : int2(0, 1);
        int x = axis == 0 ? p.x : p.y;
        int n = axis == 0 ? (int)size.x : (int)size.y;
        int other = axis == 0 ? p.y : p.x;
        int other_n = axis == 0 ? (int)size.y : (int)size.x;
        // Needs x-1 .. x+2 inside the frame.
        if (other >= other_n || x < 1 || x + 2 >= n)
            continue;
        float a = luma(p - d);
        float b = luma(p);
        float c = luma(p + d);
        float e = luma(p + 2 * d);
        float step = abs(c - b);
        float rise = abs(e - a);
        if (rise >= RISE_MIN && step >= abs(b - a) && step > abs(e - c))
        {
            uint bin = min((uint)(min(step / rise, 1.0) * BINS), BINS - 1);
            InterlockedAdd(local_hist[bin], 1);
        }
    }

    GroupMemoryBarrierWithGroupSync();
    if (gi < BINS && local_hist[gi] != 0)
        hist.InterlockedAdd(gi * 4, local_hist[gi]);
}
