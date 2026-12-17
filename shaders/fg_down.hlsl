// Frame generation (#61): half-size copy, each pixel the mean of 2x2
// (PyTorch avg_pool2d(2): odd last rows/columns are dropped).
#include "fg_common.hlsli"

Texture2D<float> src : register(t0);
RWTexture2D<float> dst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size))
        return;
    int2 p = int2(id.xy) * 2;
    float s = src.Load(int3(p, 0)) + src.Load(int3(p + int2(1, 0), 0))
            + src.Load(int3(p + int2(0, 1), 0)) + src.Load(int3(p + int2(1, 1), 0));
    dst[id.xy] = 0.25 * s;
}
