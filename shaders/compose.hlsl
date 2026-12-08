// The network's last step (#14): out = clamp(bicubic(frame) + residual, 0, 1).
// The residual is the last layer's 3*s*s channels, pixel-shuffled: output
// pixel (x*s + j, y*s + i), colour c, is channel c*s*s + i*s + j at
// position (x, y). See docs/PACK_FORMAT.md, "Forward pass".

#include "bicubic_common.hlsli"

cbuffer Params : register(b0)
{
    uint2 in_size;   // frame width, height
    uint2 out_size;  // output width, height = positions * s
    float2 ratio;    // in_size / out_size
    uint2 size;      // positions of the last layer's buffer
    uint shuffle;    // s
    uint3 _pad;
};

Texture2D<float4> frame : register(t0);
StructuredBuffer<float> res : register(t1);  // planar, 3*s*s channels
RWTexture2D<unorm float4> dst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= out_size))
        return;
    uint s = shuffle;
    uint2 p = id.xy / s;
    uint2 ij = id.xy % s; // (j, i)
    float3 r;
    [unroll] for (uint c = 0; c < 3; c++)
    {
        uint ch = c * s * s + ij.y * s + ij.x;
        r[c] = res[(ch * size.y + p.y) * size.x + p.x];
    }
    float3 base = bicubic_at(frame, in_size, ratio, id.xy);
    dst[id.xy] = float4(base + r, 1.0); // unorm clamps to [0, 1]
}
