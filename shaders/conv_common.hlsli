// Shared by conv.hlsl and conv_fixed.hlsl: the layer constants, the
// activation buffers and reading a layer's input. See conv.hlsl's header
// for the activation layout and the first layer's pixel unshuffle.

cbuffer Layer : register(b0)
{
    uint2 size;      // positions: frame size / u
    uint in_ch;
    uint out_ch;
    uint w_off;      // weights, in float4s: see "Weight layout" below
    uint b_off;      // biases, in float4s: ocpad floats (zero-padded)
    uint relu;       // 1: max(x, 0) after the conv
    uint first;      // 1: read the frame (with unshuffle), else `src`
    uint unshuffle;  // u
    uint3 _pad;
};

Texture2D<float4> frame : register(t0);
StructuredBuffer<float> src : register(t2);
RWStructuredBuffer<float> dst : register(u0);

// Input channel c at position p, which must be inside the image.
float read_at(uint c, int2 p)
{
    float v;
    if (first != 0)
    {
        uint u = unshuffle;
        uint colour = c / (u * u);
        uint r = c % (u * u);
        int2 px = p * int(u) + int2(r % u, r / u);
        v = frame.Load(int3(px, 0))[colour];
    }
    else
    {
        v = src[(c * size.y + uint(p.y)) * size.x + uint(p.x)];
    }
    return v;
}

// Input channel c at position p; outside the image repeats the edge.
float read_in(uint c, int2 p)
{
    return read_at(c, clamp(p, int2(0, 0), int2(size) - 1));
}
