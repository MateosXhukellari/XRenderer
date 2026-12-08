// Bicubic upscale (#13): the baseline the network must beat. Used when no
// model pack is loaded, or when the frame size doesn't fit the model.
//
// Matches PyTorch's F.interpolate(mode="bicubic", align_corners=False), the
// baseline in training/xrender_train/model.py (see bicubic_common.hlsli).
// Any ratio works (1.5x for 720p -> 1080p, 2x, ...).
//
// Compiled with FXC as cs_5_0 (D3D11 runs Shader Model 5.0; docs/DECISIONS.md, 2026-12-08).
// One thread per output pixel, in 8x8 groups.

#include "bicubic_common.hlsli"

cbuffer Params : register(b0)
{
    uint2 in_size;   // input width, height
    uint2 out_size;  // output width, height
    float2 ratio;    // in_size / out_size, per axis
    float2 _pad;
};

Texture2D<float4> src : register(t0);    // captured frame (BGRA, read as RGBA)
RWTexture2D<unorm float4> dst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= out_size))
        return;
    // unorm output clamps to [0, 1]; PyTorch's result can overshoot slightly.
    dst[id.xy] = float4(bicubic_at(src, in_size, ratio, id.xy), 1.0);
}
