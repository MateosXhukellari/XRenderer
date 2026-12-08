// Bicubic upscale (#13): the baseline the network must beat, and the base
// it will add its correction to (#14).
//
// Matches PyTorch's F.interpolate(mode="bicubic", align_corners=False), the
// baseline in training/xrender_train/model.py, so runtime and training agree:
// - cubic convolution kernel with a = -0.75,
// - pixel centres at +0.5 ("half-pixel"): src = (dst + 0.5) * in/out - 0.5,
// - samples outside the image clamp to the nearest edge pixel.
// Any ratio works (1.5x for 720p -> 1080p, 2x, ...).
//
// Compiled with FXC as cs_5_0 (D3D11 runs Shader Model 5.0; docs/DECISIONS.md, 2026-12-08).
// One thread per output pixel, in 8x8 groups.

cbuffer Params : register(b0)
{
    uint2 in_size;   // input width, height
    uint2 out_size;  // output width, height
    float2 ratio;    // in_size / out_size, per axis
    float2 _pad;
};

Texture2D<float4> src : register(t0);    // captured frame (BGRA, read as RGBA)
RWTexture2D<unorm float4> dst : register(u0);

// Cubic convolution weights for the 4 taps at offsets -1, 0, 1, 2 from
// floor(src), given t = the fractional part in [0, 1).
float4 weights(float t)
{
    const float A = -0.75;
    float4 d = float4(1.0 + t, t, 1.0 - t, 2.0 - t); // distance to each tap
    float4 near = ((A + 2.0) * d - (A + 3.0)) * d * d + 1.0;           // |d| <= 1
    float4 far = ((A * d - 5.0 * A) * d + 8.0 * A) * d - 4.0 * A;      // 1 < |d| < 2
    return float4(far.x, near.y, near.z, far.w);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= out_size))
        return;

    float2 pos = (float2(id.xy) + 0.5) * ratio - 0.5;
    float2 base = floor(pos);
    float4 wx = weights(pos.x - base.x);
    float4 wy = weights(pos.y - base.y);

    int2 hi = int2(in_size) - 1;
    float3 sum = 0.0;
    [unroll] for (int j = 0; j < 4; j++)
    {
        int y = clamp(int(base.y) + j - 1, 0, hi.y);
        float3 row = 0.0;
        [unroll] for (int i = 0; i < 4; i++)
        {
            int x = clamp(int(base.x) + i - 1, 0, hi.x);
            row += wx[i] * src.Load(int3(x, y, 0)).rgb;
        }
        sum += wy[j] * row;
    }
    // unorm output clamps to [0, 1]; PyTorch's result can overshoot slightly.
    dst[id.xy] = float4(sum, 1.0);
}
