// Frame generation (#61): grey copy (Rec.601 luma) of an upscaled frame.
#include "fg_common.hlsli"

Texture2D<float4> rgba : register(t0);
RWTexture2D<float> luma : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size))
        return;
    float3 c = rgba.Load(int3(id.xy, 0)).rgb;
    luma[id.xy] = dot(c, float3(0.299, 0.587, 0.114));
}
