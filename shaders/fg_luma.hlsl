// Frame generation (#61): grey copy (Rec.601 luma) of an upscaled frame.
// With `mul` = 2 the copy is half size: each pixel averages a 2x2 square,
// so the motion search runs on a quarter of the pixels.
#include "fg_common.hlsli"

Texture2D<float4> rgba : register(t0);
RWTexture2D<float> luma : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size))
        return;
    int f = max(mul, 1);
    float3 c = 0;
    for (int y = 0; y < f; y++)
        for (int x = 0; x < f; x++)
            c += rgba.Load(int3(id.xy * f + int2(x, y), 0)).rgb;
    luma[id.xy] = dot(c / float(f * f), float3(0.299, 0.587, 0.114));
}
