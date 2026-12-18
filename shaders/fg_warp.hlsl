// Frame generation (#61): the in-between frame. Block vectors (full-size
// half-motions) are spread smoothly over the pixels (bilinear, as PyTorch
// interpolate(align_corners=False)), and each output pixel is the mix of
// frame 0 at p - v and frame 1 at p + v, so no holes appear. With `mul` = 2
// the vectors came from a half-size search: looked up at p / 2, doubled.
#include "fg_common.hlsli"

Texture2D<float4> prev : register(t0);
Texture2D<float4> next : register(t1);
Texture2D<float2> vec : register(t2);
RWTexture2D<unorm float4> dst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size))
        return;
    float2 p = float2(id.xy) + 0.5;
    float f = float(max(mul, 1));
    float2 v = f * vec.SampleLevel(linear_clamp, p / f / float2(blocks * BLOCK), 0);
    float4 c0 = prev.SampleLevel(linear_clamp, (p - v) / float2(size), 0);
    float4 c1 = next.SampleLevel(linear_clamp, (p + v) / float2(size), 0);
    dst[id.xy] = float4(0.5 * (c0.rgb + c1.rgb), 1.0);
}
