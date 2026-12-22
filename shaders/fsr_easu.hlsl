// FSR 1 EASU (#122): edge-adaptive upscale, the first of FSR 1's two passes.
// Per output pixel it reads 12 input pixels around it, estimates the edge
// direction and strength from luma, and filters with a Lanczos-like kernel
// stretched along the edge. The result is clamped to the 4 nearest input
// pixels, so it can't ring (no halos). Any ratio works.
//
// A port of the 32-bit path of AMD's ffx_fsr1.h (MIT; notice in
// fsr_common.hlsli), line for line with training/xrender_train/fsr.py
// (easu), which the golden test compares against. Taps outside the image
// repeat the edge pixel. Writes a float texture that fsr_rcas.hlsl sharpens.
//
// Compiled with FXC as cs_5_0. One thread per output pixel, in 8x8 groups.

#include "fsr_common.hlsli"

cbuffer Params : register(b0)
{
    uint2 in_size;   // input width, height
    uint2 out_size;  // output width, height
    float2 ratio;    // in_size / out_size, per axis
    float con;       // RCAS only
    float _pad;
};

Texture2D<float4> src : register(t0);   // captured frame (BGRA, read as RGBA)
RWTexture2D<float4> dst : register(u0); // output-sized float texture

float3 tap(int2 p)
{
    return src.Load(int3(clamp(p, int2(0, 0), int2(in_size) - 1), 0)).rgb;
}

// Luma times 2, the header's "simplest approximate luma".
float luma2(float3 c)
{
    return c.b * 0.5 + (c.r * 0.5 + c.g);
}

// FsrEasuSetF: adds one of the 4 bilinear corners' direction and length.
void accumulate(inout float2 dir, inout float len, float w,
                float la, float lb, float lc, float ld, float le)
{
    float dc = ld - lc;
    float cb = lc - lb;
    float len_x = rcp_lo(max(abs(dc), abs(cb)));
    float dx = ld - lb;
    dir.x += dx * w;
    len_x = saturate(abs(dx) * len_x);
    len_x *= len_x;
    len += len_x * w;

    float ec = le - lc;
    float ca = lc - la;
    float len_y = rcp_lo(max(abs(ec), abs(ca)));
    float dy = le - la;
    dir.y += dy * w;
    len_y = saturate(abs(dy) * len_y);
    len_y *= len_y;
    len += len_y * w;
}

// FsrEasuTapF: one tap's weight, at offset `off` from the output position.
float tap_weight(float2 off, float2 dir, float2 len2, float lob, float clp)
{
    float2 v;
    v.x = (off.x * dir.x + off.y * dir.y) * len2.x;
    v.y = (off.x * -dir.y + off.y * dir.x) * len2.y;
    float d2 = min(dot(v, v), clp);
    float wb = 2.0 / 5.0 * d2 - 1.0;
    float wa = lob * d2 - 1.0;
    wb *= wb;
    wa *= wa;
    return (25.0 / 16.0 * wb - (25.0 / 16.0 - 1.0)) * wa;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= out_size))
        return;
    // Output pixel -> input position; f is the input pixel up-left of it.
    float2 pp = (float2(id.xy) + 0.5) * ratio - 0.5;
    float2 fp = floor(pp);
    pp -= fp;
    int2 f = int2(fp);

    //     b c
    //   e f g h
    //   i j k l
    //     n o
    float3 b = tap(f + int2(0, -1)), c = tap(f + int2(1, -1));
    float3 e = tap(f + int2(-1, 0)), ff = tap(f), g = tap(f + int2(1, 0)), h = tap(f + int2(2, 0));
    float3 i = tap(f + int2(-1, 1)), j = tap(f + int2(0, 1)), k = tap(f + int2(1, 1)), l = tap(f + int2(2, 1));
    float3 n = tap(f + int2(0, 2)), o = tap(f + int2(1, 2));

    float bL = luma2(b), cL = luma2(c);
    float eL = luma2(e), fL = luma2(ff), gL = luma2(g), hL = luma2(h);
    float iL = luma2(i), jL = luma2(j), kL = luma2(k), lL = luma2(l);
    float nL = luma2(n), oL = luma2(o);

    float2 dir = 0.0;
    float len = 0.0;
    accumulate(dir, len, (1.0 - pp.x) * (1.0 - pp.y), bL, eL, fL, gL, jL);
    accumulate(dir, len, pp.x * (1.0 - pp.y), cL, fL, gL, hL, kL);
    accumulate(dir, len, (1.0 - pp.x) * pp.y, fL, iL, jL, kL, nL);
    accumulate(dir, len, pp.x * pp.y, gL, jL, kL, lL, oL);

    // Normalize the direction; near zero it becomes (1, 0).
    float dir_r = dir.x * dir.x + dir.y * dir.y;
    bool zero = dir_r < 1.0 / 32768.0;
    dir_r = zero ? 1.0 : rsq_lo(dir_r);
    dir.x = zero ? 1.0 : dir.x;
    dir *= dir_r;
    len = len * 0.5;
    len *= len;
    float stretch = (dir.x * dir.x + dir.y * dir.y) * rcp_lo(max(abs(dir.x), abs(dir.y)));
    float2 len2 = float2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    float clp = rcp_lo(lob);

    float3 acc = 0.0;
    float acc_w = 0.0;
    float w;
#define EASU_TAP(col, dx, dy) \
    w = tap_weight(float2(dx, dy) - pp, dir, len2, lob, clp); \
    acc += col * w; \
    acc_w += w;
    EASU_TAP(b, 0.0, -1.0)
    EASU_TAP(c, 1.0, -1.0)
    EASU_TAP(i, -1.0, 1.0)
    EASU_TAP(j, 0.0, 1.0)
    EASU_TAP(ff, 0.0, 0.0)
    EASU_TAP(e, -1.0, 0.0)
    EASU_TAP(k, 1.0, 1.0)
    EASU_TAP(l, 2.0, 1.0)
    EASU_TAP(h, 2.0, 0.0)
    EASU_TAP(g, 1.0, 0.0)
    EASU_TAP(o, 1.0, 2.0)
    EASU_TAP(n, 0.0, 2.0)
#undef EASU_TAP

    float3 lo = min(min(ff, g), min(j, k));
    float3 hi = max(max(ff, g), max(j, k));
    dst[id.xy] = float4(min(hi, max(lo, acc / acc_w)), 1.0);
}
