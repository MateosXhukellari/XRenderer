// Draws the mouse cursor over the upscaled image (#85).
//
// The overlay shows the game larger than it really is, so the Windows
// cursor (at the game's real, smaller scale) does not sit on what it
// clicks. The runtime hides the Windows cursor and this pass draws the
// cursor's image at its scaled position instead.
//
// A compute shader cannot blend with what is already in the back buffer
// (D3D11 can't read an RGBA8 UAV), so each cursor pixel blends with the
// bicubic value of the frame at that spot. Under a model that differs only
// within the cursor's soft edge pixels.
//
// One thread per cursor pixel, in 8x8 groups. Compiled with FXC as cs_5_0.

#include "bicubic_common.hlsli"

cbuffer Params : register(b0)
{
    uint2 in_size;     // captured frame width, height
    uint2 out_size;    // output width, height
    float2 ratio;      // in_size / out_size, per axis
    int2 origin;       // output pixel of the cursor image's top-left corner
    uint2 cursor_size; // cursor image width, height
    uint2 _pad;
};

Texture2D<float4> frame : register(t0);   // captured frame (BGRA, read as RGBA)
Texture2D<float4> cursor : register(t1);  // cursor image, RGBA, straight alpha
RWTexture2D<unorm float4> dst : register(u0);

// Alpha of a pixel that inverts the screen (monochrome cursors such as the
// text I-beam). cursor.rs writes exactly 1/255 for those.
static const float INVERT_ALPHA = 1.0 / 255.0;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= cursor_size))
        return;
    int2 p = origin + int2(id.xy);
    if (any(p < 0) || any(p >= int2(out_size)))
        return;
    float4 c = cursor.Load(int3(id.xy, 0));
    if (c.a <= 0.0)
        return;
    float3 under = saturate(bicubic_at(frame, in_size, ratio, uint2(p)));
    if (abs(c.a - INVERT_ALPHA) < 0.5 / 255.0)
        dst[p] = float4(1.0 - under, 1.0);
    else
        dst[p] = float4(lerp(under, c.rgb, c.a), 1.0);
}
