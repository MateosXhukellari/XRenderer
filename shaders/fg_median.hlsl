// Frame generation (#61): each block's vector becomes the median of its
// 3x3 neighbourhood, per axis (edges repeated): removes lone wrong vectors.
#include "fg_common.hlsli"

Texture2D<float2> src : register(t0);
RWTexture2D<float2> dst : register(u0);

// Median of 9 by a partial selection: enough for 9 values per thread.
float median9(float v[9])
{
    for (int i = 0; i <= 4; i++)
    {
        int m = i;
        for (int j = i + 1; j < 9; j++)
        {
            if (v[j] < v[m])
                m = j;
        }
        float t = v[i];
        v[i] = v[m];
        v[m] = t;
    }
    return v[4];
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= blocks))
        return;
    float xs[9], ys[9];
    int n = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
        {
            int2 p = clamp(int2(id.xy) + int2(dx, dy), 0, int2(blocks) - 1);
            float2 v = src.Load(int3(p, 0));
            xs[n] = v.x;
            ys[n] = v.y;
            n++;
        }
    dst[id.xy] = float2(median9(xs), median9(ys));
}
