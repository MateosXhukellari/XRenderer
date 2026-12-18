// Frame generation (#61): an in-between frame at time t (0 = frame 0,
// 1 = frame 1). Block vectors (full-size half-motions, so the whole motion
// is 2v) are spread smoothly over the pixels (bilinear, as PyTorch
// interpolate(align_corners=False)), and each output pixel mixes frame 0
// at p - 2t v and frame 1 at p + 2(1-t) v, weighted by how near each is in
// time, so no holes appear. At t = 0.5 that is p - v and p + v (#109).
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
    float2 v = vec.SampleLevel(linear_clamp, p / float2(blocks * BLOCK), 0);
    float4 c0 = prev.SampleLevel(linear_clamp, (p - 2.0 * t * v) / float2(size), 0);
    float4 c1 = next.SampleLevel(linear_clamp, (p + 2.0 * (1.0 - t) * v) / float2(size), 0);
    dst[id.xy] = float4(lerp(c0.rgb, c1.rgb, t), 1.0);
}
