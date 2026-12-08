// One 3x3 convolution layer of the network (#14). See docs/PACK_FORMAT.md,
// "Forward pass". Activations are planar float buffers: value (c, y, x) at
// index (c * size.y + y) * size.x + x, where `size` is the frame size
// divided by the unshuffle factor u (1 for 2x, 2 for 1.5x).
//
// The first layer reads the captured frame directly, with pixel unshuffle:
// channel c * u * u + i * u + j at position (x, y) is colour c of frame
// pixel (x * u + j, y * u + i). Positions outside the image repeat the edge
// ("replicate" padding), which is clamping the coordinates.
//
// Threads are 8x8 positions per group, each computing OC_BLOCK output
// channels; see the comment above `main`.

cbuffer Layer : register(b0)
{
    uint2 size;      // positions: frame size / u
    uint in_ch;
    uint out_ch;
    uint w_off;      // weights: [out][in][ky][kx] floats from here
    uint b_off;      // biases: out_ch floats from here
    uint relu;       // 1: max(x, 0) after the conv
    uint first;      // 1: read the frame (with unshuffle), else `src`
    uint unshuffle;  // u
    uint3 _pad;
};

Texture2D<float4> frame : register(t0);
StructuredBuffer<float> weights : register(t1);
StructuredBuffer<float> src : register(t2);
RWStructuredBuffer<float> dst : register(u0);

float read_in(uint c, int2 p)
{
    p = clamp(p, int2(0, 0), int2(size) - 1);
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

// Each group of 8x8 threads covers 8x8 positions and OC_BLOCK output
// channels (SV_DispatchThreadID.z picks the block). For each input channel,
// the group first copies the 10x10 inputs its 3x3 windows need into
// groupshared memory (fast on-chip memory shared by the group), then every
// thread does its 9 taps for all OC_BLOCK outputs from there. So each input
// value is read from memory about once per group instead of once per tap
// and output channel.
#define OC_BLOCK 8
groupshared float tile[10][10];

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint oc0 = gid.z * OC_BLOCK;
    int2 origin = int2(gid.xy) * 8 - 1; // tile (0, 0) is position origin
    uint t = tid.y * 8 + tid.x;          // 0..63

    float acc[OC_BLOCK];
    [unroll] for (uint o = 0; o < OC_BLOCK; o++)
        acc[o] = (oc0 + o < out_ch) ? weights[b_off + oc0 + o] : 0.0;

    for (uint ic = 0; ic < in_ch; ic++)
    {
        // 100 tile values, 64 threads: two rounds.
        [unroll] for (uint k = t; k < 100; k += 64)
            tile[k / 10][k % 10] = read_in(ic, origin + int2(k % 10, k / 10));
        GroupMemoryBarrierWithGroupSync();

        float v[9];
        [unroll] for (int ky = 0; ky < 3; ky++)
            [unroll] for (int kx = 0; kx < 3; kx++)
                v[ky * 3 + kx] = tile[tid.y + ky][tid.x + kx];

        [unroll] for (uint o = 0; o < OC_BLOCK; o++)
        {
            uint oc = min(oc0 + o, out_ch - 1); // padding lanes reuse a valid row
            uint w = w_off + (oc * in_ch + ic) * 9;
            [unroll] for (int k = 0; k < 9; k++)
                acc[o] += weights[w + k] * v[k];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (any(id.xy >= size))
        return;
    [unroll] for (uint o2 = 0; o2 < OC_BLOCK; o2++)
    {
        uint oc = oc0 + o2;
        if (oc < out_ch)
        {
            float r = (relu != 0) ? max(acc[o2], 0.0) : acc[o2];
            dst[(oc * size.y + id.y) * size.x + id.x] = r;
        }
    }
}
