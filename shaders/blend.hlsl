// Frame generation, step 1 (#61): a plain mix of two upscaled frames.
//
// dst = lerp(prev, next, t). At t = 0.5 this is the in-between frame shown
// between two real game frames. It ghosts on anything that moves (both
// positions show at half strength); step 1 only proves the timing, and
// motion-compensated frames replace this in later steps.
//
// One thread per output pixel, in 8x8 groups. Compiled with FXC as cs_5_0.

cbuffer Params : register(b0)
{
    uint2 size;  // width, height of all three images
    float t;     // 0 = prev, 1 = next
    float _pad;
};

Texture2D<float4> prev : register(t0);
Texture2D<float4> next : register(t1);
RWTexture2D<unorm float4> dst : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size))
        return;
    float4 a = prev.Load(int3(id.xy, 0));
    float4 b = next.Load(int3(id.xy, 0));
    dst[id.xy] = float4(lerp(a.rgb, b.rgb, t), 1.0);
}
