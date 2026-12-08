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
    uint w_off;      // weights, in float4s: see "Weight layout" below
    uint b_off;      // biases, in float4s: ocpad floats (zero-padded)
    uint relu;       // 1: max(x, 0) after the conv
    uint first;      // 1: read the frame (with unshuffle), else `src`
    uint unshuffle;  // u
    uint3 _pad;
};

Texture2D<float4> frame : register(t0);
// Weight layout (Network::new reorders the pack's [out][in][ky][kx]): for
// input channel ic and tap k (= ky * 3 + kx), the weights of all output
// channels, zero-padded to a multiple of 8 (ocpad), are contiguous:
//     weights[w_off + (ic * 9 + k) * ocpad / 4 + oc / 4][oc % 4]
// So one block of 8 output channels needs two float4 loads per (ic, k),
// at the same address for the whole group.
// Two builds of this file (build.rs): `conv_cb` (CB_WEIGHTS defined) reads
// the layer's weights from a constant buffer, which NVIDIA GPUs broadcast
// to the whole group from a dedicated cache; used when the layer fits in
// 64 KB. `conv` reads them from a structured buffer (any size). In the
// constant buffer, w_off and b_off are relative to that layer's buffer.
#ifdef CB_WEIGHTS
cbuffer LayerWeights : register(b1)
{
    float4 wcb[4096];
};
#define WEIGHT(i) wcb[i]
#else
StructuredBuffer<float4> weights : register(t1);
#define WEIGHT(i) weights[i]
#endif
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
// channels (SV_GroupID.z picks the block). For IC_STEP input channels at a
// time, the group first copies the 10x10 inputs its 3x3 windows need into
// groupshared memory (fast on-chip memory shared by the group), waits, and
// then every thread does its 9 taps for all OC_BLOCK outputs from there.
// Each input value is read from memory about once per group, and the
// group waits twice per IC_STEP channels.
#define OC_BLOCK 8
#define IC_STEP 4
groupshared float tile[IC_STEP][10][10];

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint oc0 = gid.z * OC_BLOCK;
    int2 origin = int2(gid.xy) * 8 - 1; // tile (0, 0) is position origin
    uint t = tid.y * 8 + tid.x;          // 0..63

    uint ocpad4 = (out_ch + OC_BLOCK - 1) / OC_BLOCK * (OC_BLOCK / 4);
    uint blk = gid.z * 2; // this block's first float4 within a row
    float4 acc0 = WEIGHT(b_off + blk);
    float4 acc1 = WEIGHT(b_off + blk + 1);

    for (uint ic0 = 0; ic0 < in_ch; ic0 += IC_STEP)
    {
        // IC_STEP * 100 tile values, 64 threads.
        for (uint q = t; q < IC_STEP * 100; q += 64)
        {
            uint c = q / 100;
            uint r = q % 100;
            tile[c][r / 10][r % 10] =
                (ic0 + c < in_ch) ? read_in(ic0 + c, origin + int2(r % 10, r / 10)) : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint c = 0; c < IC_STEP; c++)
        {
            float v[9];
            [unroll] for (int ky = 0; ky < 3; ky++)
                [unroll] for (int kx = 0; kx < 3; kx++)
                    v[ky * 3 + kx] = tile[c][tid.y + ky][tid.x + kx];

            // Channels past in_ch have zero inputs; clamp the row so the
            // weight reads stay inside the layer.
            uint ic = min(ic0 + c, in_ch - 1);
            uint row = w_off + ic * 9 * ocpad4 + blk;
            [unroll] for (int k = 0; k < 9; k++)
            {
                acc0 += WEIGHT(row + k * ocpad4) * v[k];
                acc1 += WEIGHT(row + k * ocpad4 + 1) * v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (any(id.xy >= size))
        return;
    if (relu != 0)
    {
        acc0 = max(acc0, 0.0);
        acc1 = max(acc1, 0.0);
    }
    float acc[OC_BLOCK] = { acc0.x, acc0.y, acc0.z, acc0.w, acc1.x, acc1.y, acc1.z, acc1.w };
    [unroll] for (uint o = 0; o < OC_BLOCK; o++)
    {
        uint oc = oc0 + o;
        if (oc < out_ch)
            dst[(oc * size.y + id.y) * size.x + id.x] = acc[o];
    }
}
