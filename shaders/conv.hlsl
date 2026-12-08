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
// Each thread computes 2x2 positions and OC_BLOCK output channels; see
// the comment above `main`.

#include "conv_common.hlsli"

// Weight layout (Network::new reorders the pack's [out][in][ky][kx]): for
// input channel ic and tap k (= ky * 3 + kx), the weights of all output
// channels, zero-padded to a multiple of 8 (ocpad), are contiguous:
//     weights[w_off + (ic * 9 + k) * ocpad / 4 + oc / 4][oc % 4]
// So one block of 8 output channels needs two float4 loads per (ic, k),
// at the same address for the whole group.
StructuredBuffer<float4> weights : register(t1);

// Each group of 8x8 threads covers 16x16 positions (2x2 per thread) and
// OC_BLOCK output channels (SV_GroupID.z picks the block). For IC_STEP
// input channels at a time, the group first copies the 18x18 inputs its
// 3x3 windows need into groupshared memory (fast on-chip memory shared by
// the group) and waits; then every thread reads its 4x4 window once and
// does the 9 taps for its 4 positions and OC_BLOCK outputs. Each weight
// load serves 4 positions (#67: weight loads, not multiply-adds, were the
// bottleneck with one position per thread).
#define OC_BLOCK 8
#define IC_STEP 2
#define T 18
groupshared float tile[IC_STEP][T][T];

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint oc0 = gid.z * OC_BLOCK;
    int2 origin = int2(gid.xy) * 16 - 1; // tile (0, 0) is position origin
    uint t = tid.y * 8 + tid.x;           // 0..63

    uint ocpad4 = (out_ch + OC_BLOCK - 1) / OC_BLOCK * (OC_BLOCK / 4);
    uint blk = gid.z * 2; // this block's first float4 within a row
    float4 acc0[4], acc1[4]; // [position], output channels 0-3 and 4-7
    [unroll] for (uint i = 0; i < 4; i++)
    {
        acc0[i] = weights[b_off + blk];
        acc1[i] = weights[b_off + blk + 1];
    }

    for (uint ic0 = 0; ic0 < in_ch; ic0 += IC_STEP)
    {
        for (uint q = t; q < IC_STEP * T * T; q += 64)
        {
            uint c = q / (T * T);
            uint r = q % (T * T);
            tile[c][r / T][r % T] =
                (ic0 + c < in_ch) ? read_in(ic0 + c, origin + int2(r % T, r / T)) : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint c = 0; c < IC_STEP; c++)
        {
            float v[4][4];
            [unroll] for (uint yy = 0; yy < 4; yy++)
                [unroll] for (uint xx = 0; xx < 4; xx++)
                    v[yy][xx] = tile[c][tid.y * 2 + yy][tid.x * 2 + xx];

            // Channels past in_ch have zero inputs; clamp the row so the
            // weight reads stay inside the layer.
            uint ic = min(ic0 + c, in_ch - 1);
            uint row = w_off + ic * 9 * ocpad4 + blk;
            [unroll] for (uint k = 0; k < 9; k++)
            {
                float4 w0 = weights[row + k * ocpad4];
                float4 w1 = weights[row + k * ocpad4 + 1];
                [unroll] for (uint j = 0; j < 4; j++)
                {
                    float x = v[k / 3 + j / 2][k % 3 + j % 2];
                    acc0[j] += w0 * x;
                    acc1[j] += w1 * x;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint n = 0; n < 4; n++)
    {
        uint2 p = gid.xy * 16 + tid.xy * 2 + uint2(n % 2, n / 2);
        if (any(p >= size))
            continue;
        float4 a0 = relu != 0 ? max(acc0[n], 0.0) : acc0[n];
        float4 a1 = relu != 0 ? max(acc1[n], 0.0) : acc1[n];
        float acc[OC_BLOCK] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
        [unroll] for (uint o = 0; o < OC_BLOCK; o++)
        {
            uint oc = oc0 + o;
            if (oc < out_ch)
                dst[(oc * size.y + p.y) * size.x + p.x] = acc[o];
        }
    }
}
