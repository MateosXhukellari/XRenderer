// Frame generation (#61): keep the lowest-cost camera motion of
// `fg_global` (the first on a tie) as the new centre.
#include "fg_common.hlsli"

StructuredBuffer<float> costs : register(t0);
RWStructuredBuffer<int2> centre : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    int k = 2 * radius + 1;
    int best = 0;
    for (int i = 1; i < k * k; i++)
    {
        if (costs[i] < costs[best])
            best = i;
    }
    centre[0] = centre[0] * mul + grid_pos(best, k) - radius;
}
