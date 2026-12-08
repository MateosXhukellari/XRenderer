// One 3x3 convolution layer, specialized for one shape (#67): IN_CH input
// channels and OC4 * 4 output channels (zero-padded), both fixed when FXC
// compiles it (build.rs makes one variant per shape it lists). With the
// sizes known, every loop unrolls and every weight index is a constant, so
// the weights come from a constant buffer as direct operands of the
// multiply-adds: no load instructions for them (conv.hlsl needs two loads
// per 8 multiply-adds, which made it load-bound). Each thread computes all
// output channels of one position. Same results as conv.hlsl.

#include "conv_common.hlsli"

// Weights of this layer only: [ic][ky * 3 + kx][oc / 4], then OC4 float4s
// of biases. At most 4096 float4s (64 KB), which build.rs checks.
cbuffer LayerWeights : register(b1)
{
    float4 w[IN_CH * 9 * OC4 + OC4];
};

groupshared float tile[IN_CH][10][10];

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    int2 origin = int2(gid.xy) * 8 - 1; // tile (0, 0) is position origin
    uint t = tid.y * 8 + tid.x;          // 0..63

    // All input channels' 10x10 tiles at once, then a single wait.
    for (uint q = t; q < IN_CH * 100; q += 64)
    {
        uint c = q / 100;
        uint r = q % 100;
        tile[c][r / 10][r % 10] = read_in(c, origin + int2(r % 10, r / 10));
    }
    GroupMemoryBarrierWithGroupSync();

    float4 acc[OC4];
    [unroll] for (uint oi = 0; oi < OC4; oi++)
        acc[oi] = w[IN_CH * 9 * OC4 + oi];

    [unroll] for (uint ic = 0; ic < IN_CH; ic++)
    {
        [unroll] for (uint k = 0; k < 9; k++)
        {
            float v = tile[ic][tid.y + k / 3][tid.x + k % 3];
            [unroll] for (uint o = 0; o < OC4; o++)
                acc[o] += w[(ic * 9 + k) * OC4 + o] * v;
        }
    }

    if (any(id.xy >= size))
        return;
    [unroll] for (uint ob = 0; ob < OC4; ob++)
    {
        float4 a = relu != 0 ? max(acc[ob], 0.0) : acc[ob];
        [unroll] for (uint j = 0; j < 4; j++)
        {
            uint oc = ob * 4 + j;
            if (oc < out_ch)
                dst[(oc * size.y + id.y) * size.x + id.x] = a[j];
        }
    }
}
