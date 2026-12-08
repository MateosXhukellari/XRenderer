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
// channels, zero-padded to a multiple of OC_BLOCK (ocpad), are contiguous:
//     weights[w_off + (ic * 9 + k) * ocpad / 4 + oc / 4][oc % 4]
// So one block of OC_BLOCK output channels needs OC_BLOCK / 4 float4
// loads per (ic, k), at the same address for the whole group.
StructuredBuffer<float4> weights : register(t1);

// Each group of 8x8 threads covers 16x16 positions (PX x PY per thread) and
// OC_BLOCK output channels (SV_GroupID.z picks the block). For IC_STEP
// input channels at a time, the group first copies the 18x18 inputs its
// 3x3 windows need into groupshared memory (fast on-chip memory shared by
// the group) and waits; then every thread reads its 4x4 window once and
// does the 9 taps for its 4 positions and OC_BLOCK outputs. Each weight
// load serves 4 positions (#67: weight loads, not multiply-adds, were the
// bottleneck with one position per thread). Measured on the 1660 Ti
// (bench_passes): 2x2 positions beat 1x1 and 2x4; 16 output channels beat
// 8; IC_STEP 4 beat 1 and 2 (8 takes FXC over 10 minutes to unroll).
#define OC_BLOCK 16
#define OB (OC_BLOCK / 4) // float4s of output channels
#define IC_STEP 4
#define PX 2 // positions per thread along x
#define PY 2 // and y
#define TX (8 * PX + 2)
#define TY (8 * PY + 2)
#define NP (PX * PY)
groupshared float tile[IC_STEP][TY][TX];

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint oc0 = gid.z * OC_BLOCK;
    int2 origin = int2(gid.xy) * int2(8 * PX, 8 * PY) - 1; // tile (0, 0) is position origin
    uint t = tid.y * 8 + tid.x;           // 0..63

    uint ocpad4 = (out_ch + OC_BLOCK - 1) / OC_BLOCK * (OC_BLOCK / 4);
    uint blk = gid.z * OB; // this block's first float4 within a row
    float4 acc[NP][OB]; // [position][4 output channels]
    [unroll] for (uint i = 0; i < NP; i++)
        [unroll] for (uint b = 0; b < OB; b++)
            acc[i][b] = weights[b_off + blk + b];

    for (uint ic0 = 0; ic0 < in_ch; ic0 += IC_STEP)
    {
        // Each tile position once (clamped: replicate padding), all IC_STEP
        // channels there.
        for (uint r = t; r < TX * TY; r += 64)
        {
            uint ty = r / TX;
            uint tx = r % TX;
            int2 p = clamp(origin + int2(tx, ty), int2(0, 0), int2(size) - 1);
            [unroll] for (uint c = 0; c < IC_STEP; c++)
                tile[c][ty][tx] = (ic0 + c < in_ch) ? read_at(ic0 + c, p) : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint c = 0; c < IC_STEP; c++)
        {
            float v[PY + 2][PX + 2];
            [unroll] for (uint yy = 0; yy < PY + 2; yy++)
                [unroll] for (uint xx = 0; xx < PX + 2; xx++)
                    v[yy][xx] = tile[c][tid.y * PY + yy][tid.x * PX + xx];

            // Channels past in_ch have zero inputs; clamp the row so the
            // weight reads stay inside the layer.
            uint ic = min(ic0 + c, in_ch - 1);
            uint row = w_off + ic * 9 * ocpad4 + blk;
            [unroll] for (uint k = 0; k < 9; k++)
            {
                float4 wk[OB];
                [unroll] for (uint b = 0; b < OB; b++)
                    wk[b] = weights[row + k * ocpad4 + b];
                [unroll] for (uint j = 0; j < NP; j++)
                {
                    float x = v[k / 3 + j / PX][k % 3 + j % PX];
                    [unroll] for (uint b2 = 0; b2 < OB; b2++)
                        acc[j][b2] += wk[b2] * x;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint n = 0; n < NP; n++)
    {
        uint2 p = gid.xy * uint2(8 * PX, 8 * PY) + tid.xy * uint2(PX, PY) + uint2(n % PX, n / PX);
        if (any(p >= size))
            continue;
        [unroll] for (uint o = 0; o < OC_BLOCK; o++)
        {
            uint oc = oc0 + o;
            float a = acc[n][o / 4][o % 4];
            if (oc < out_ch)
                dst[(oc * size.y + p.y) * size.x + p.x] = relu != 0 ? max(a, 0.0) : a;
        }
    }
}
