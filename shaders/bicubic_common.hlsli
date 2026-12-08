// Shared bicubic sampling (#13, #14): PyTorch's F.interpolate(mode="bicubic",
// align_corners=False): cubic convolution with a = -0.75, half-pixel centres
// (src = (dst + 0.5) * in/out - 0.5), edge pixels repeated outside the image.
// Used by bicubic.hlsl (the baseline) and compose.hlsl (the network's base).

// Cubic convolution weights for the 4 taps at offsets -1, 0, 1, 2 from
// floor(src), given t = the fractional part in [0, 1).
float4 cubic_weights(float t)
{
    const float A = -0.75;
    float4 d = float4(1.0 + t, t, 1.0 - t, 2.0 - t); // distance to each tap
    float4 near = ((A + 2.0) * d - (A + 3.0)) * d * d + 1.0;           // |d| <= 1
    float4 far = ((A * d - 5.0 * A) * d + 8.0 * A) * d - 4.0 * A;      // 1 < |d| < 2
    return float4(far.x, near.y, near.z, far.w);
}

// Bicubic RGB of `img` (size in_size) at output pixel `dst`, where
// ratio = in_size / out_size. Not clamped (PyTorch's isn't either).
float3 bicubic_at(Texture2D<float4> img, uint2 in_size, float2 ratio, uint2 dst)
{
    float2 pos = (float2(dst) + 0.5) * ratio - 0.5;
    float2 base = floor(pos);
    float4 wx = cubic_weights(pos.x - base.x);
    float4 wy = cubic_weights(pos.y - base.y);

    int2 hi = int2(in_size) - 1;
    float3 sum = 0.0;
    [unroll] for (int j = 0; j < 4; j++)
    {
        int y = clamp(int(base.y) + j - 1, 0, hi.y);
        float3 row = 0.0;
        [unroll] for (int i = 0; i < 4; i++)
        {
            int x = clamp(int(base.x) + i - 1, 0, hi.x);
            row += wx[i] * img.Load(int3(x, y, 0)).rgb;
        }
        sum += wy[j] * row;
    }
    return sum;
}
