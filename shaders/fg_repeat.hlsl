// Frame generation (#61): is the captured frame the same picture as the
// previous one? Some games (Monster Hunter World capped at 30 fps) hand
// Windows every frame twice, so the capture sees 60 updates a second, half
// of them repeats; frame generation must count only new pictures.
//
// One thread per sample: every 4th pixel in x and y. Each compares the
// pixel with the value stored for it last time, stores the new one, and
// counts a change of more than 1/255 in any channel. Repeats are exact
// copies, so the count is 0 for them.

cbuffer Params : register(b0)
{
    uint2 samples; // grid size: ceil(width / 4), ceil(height / 4)
    uint2 _pad;
};

Texture2D<float4> frame : register(t0);
RWStructuredBuffer<uint> previous : register(u0); // packed RGBA8 per sample
RWStructuredBuffer<uint> changed : register(u1);  // [0]: changed samples

static const uint STRIDE = 4;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= samples))
        return;
    uint4 c = uint4(round(saturate(frame.Load(int3(id.xy * STRIDE, 0))) * 255.0));
    uint i = id.y * samples.x + id.x;
    uint old = previous[i];
    uint4 o = uint4(old & 0xff, (old >> 8) & 0xff, (old >> 16) & 0xff, old >> 24);
    previous[i] = c.r | (c.g << 8) | (c.b << 16) | (c.a << 24);
    uint4 d = max(c, o) - min(c, o);
    if (any(d > 1))
        InterlockedAdd(changed[0], 1);
}
