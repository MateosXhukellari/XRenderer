// FSR 1 RCAS (#122): robust contrast-adaptive sharpening, the second of
// FSR 1's two passes, on EASU's output. A 5-pixel cross that sharpens as
// much as it can without pushing any channel past 0 or 1. `con` = 2^-stops
// (1 is the strongest; 0 copies the image unchanged).
//
// A port of the 32-bit path of AMD's ffx_fsr1.h (MIT; notice in
// fsr_common.hlsli), line for line with training/xrender_train/fsr.py
// (rcas). The optional denoise path is off, as in the header's default.
// Pixels outside the image repeat the edge pixel. GPU min/max return the
// other value when one is NaN (a 0 * inf in a flat black or white area),
// as torch.fmin/fmax do in the Python port.
//
// Compiled with FXC as cs_5_0. One thread per output pixel, in 8x8 groups.

#include "fsr_common.hlsli"

cbuffer Params : register(b0)
{
    uint2 in_size;   // EASU only
    uint2 out_size;  // output width, height (also the input's)
    float2 ratio;    // EASU only
    float con;       // sharpening amount, 2^-stops; 0 = off
    float _pad;
};

Texture2D<float4> src : register(t0);          // EASU's output
RWTexture2D<unorm float4> dst : register(u0);  // the back buffer (RGBA)

static const float RCAS_LIMIT = 0.25 - 1.0 / 16.0;

float3 at(int2 p)
{
    return src.Load(int3(clamp(p, int2(0, 0), int2(out_size) - 1), 0)).rgb;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= out_size))
        return;
    int2 p = int2(id.xy);
    //   b
    // d e f
    //   h
    float3 b = at(p + int2(0, -1));
    float3 d = at(p + int2(-1, 0));
    float3 e = at(p);
    if (con == 0.0)
    {
        // Sharpening off: a plain copy. RCAS at strength 0 is not quite one
        // (its fast reciprocal of 1 is 0.997), and the Python port skips it.
        dst[id.xy] = float4(e, 1.0);
        return;
    }
    float3 f = at(p + int2(1, 0));
    float3 h = at(p + int2(0, 1));

    float3 mn4 = min(min(b, d), min(f, h));
    float3 mx4 = max(max(b, d), max(f, h));
    float3 hit_min = min(mn4, e) * (1.0 / (4.0 * mx4));
    float3 hit_max = (1.0 - max(mx4, e)) * (1.0 / (4.0 * mn4 - 4.0));
    float3 lobe_c = max(-hit_min, hit_max);
    float lobe = max(lobe_c.r, max(lobe_c.g, lobe_c.b));
    lobe = max(min(lobe, 0.0), -RCAS_LIMIT) * con;
    // All three channels NaN: min(NaN, 0) above already gave 0, but keep
    // it explicit so no compiler reordering can let a NaN through.
    lobe = (lobe == lobe) ? lobe : 0.0;
    float rcp_l = rcp_med(4.0 * lobe + 1.0);
    dst[id.xy] = float4((lobe * (b + d + h + f) + e) * rcp_l, 1.0);
}
