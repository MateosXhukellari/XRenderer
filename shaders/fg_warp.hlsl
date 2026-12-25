// Frame generation (#61): the in-between frame. Block vectors (full-size
// half-motions) are spread smoothly over the pixels (bilinear, as PyTorch
// interpolate(align_corners=False)), and each output pixel is the mix of
// frame 0 at p - v and frame 1 at p + v, so no holes appear. With `mul` = 2
// the vectors came from a half-size search: looked up at p / 2, doubled.
//
// Any time between the frames (#109): v is half the motion, so at `phase`
// (0 = frame 0, 1 = frame 1) a pixel came from frame 0 at p - 2 phase v and
// goes to frame 1 at p + 2 (1 - phase) v, and the nearer frame counts more.
// The vectors belong to the middle frame; using them at the same p for other
// times is off only where neighbouring blocks move differently.
//
// Still pixels (#110): a pixel that is the same in both frames at the same
// place, with enough such neighbours, is kept where it is instead of
// warped. A HUD over a panning world shares its 8x8 blocks with the
// background, so the block vector would drag it along with the world and
// it would flicker between the real frames. The neighbour count keeps a
// moving pixel that matches by chance from turning into a lone dot.
// The still pixels also hide the world behind them: when a moving pixel's
// sample in one frame lands on a still one (the HUD), only the other
// frame's sample is used, so the HUD leaves no ghost on the world.
//
// Sharp sampling (#110): motion rarely lands on whole pixels, and reading
// between pixels with the plain bilinear filter blurs fine texture. Real
// frames are not blurred, so while the camera moved, textures switched
// between sharp and soft on every refresh: flicker. `sharp_at` reads with
// a bicubic filter instead, which keeps about twice the fine detail.
#include "fg_common.hlsli"

Texture2D<float4> prev : register(t0);
Texture2D<float4> next : register(t1);
Texture2D<float2> vec : register(t2);
RWTexture2D<unorm float4> dst : register(u0);

// Summed |R|+|G|+|B| difference below which a pixel counts as unchanged:
// about 2/255 per channel. The upscaler is deterministic, so a pixel the
// game left alone comes out identical.
static const float STILL_DIFF = 6.0 / 255.0;
// Of the 8 neighbours, at least this many must be unchanged too. A HUD
// stroke 2 px wide (1 px at the game's resolution, upscaled 2x) has 3 or
// more; a lone chance match in moving texture has almost never 3.
static const int STILL_NEIGHBOURS = 3;

// Bicubic strength. -0.5 is Catmull-Rom; -1 keeps more detail and was still
// closer to the true frame than bilinear in every case measured (#110).
static const float CUBIC = -1.0;

// `t` at position `pos` (in pixels), sharply. 9 bilinear reads instead of 16
// plain ones: the two middle columns (and rows) have positive weights, so
// one read placed between them gives both. The result is clamped to the
// 2x2 pixels around `pos`: without that, a filter this sharp draws bright
// and dark halos along hard edges.
float3 sharp_at(Texture2D<float4> t, float2 pos)
{
    float2 texel = 1.0 / float2(size);
    float2 c = floor(pos - 0.5) + 0.5; // centre of the pixel up and left
    float2 f = pos - c;
    float2 g = 1.0 - f;
    float2 w0 = CUBIC * f * g * g;
    float2 w3 = CUBIC * g * f * f;
    float2 w1 = ((CUBIC + 2.0) * f - (CUBIC + 3.0)) * f * f + 1.0;
    float2 w12 = 1.0 - w0 - w3;
    float2 at[3] = { (c - 1.0) * texel, (c + 1.0 - w1 / w12) * texel, (c + 2.0) * texel };
    float2 w[3] = { w0, w12, w3 };
    float3 sum = 0;
    [unroll]
    for (int y = 0; y < 3; y++)
        [unroll]
        for (int x = 0; x < 3; x++)
            sum += w[x].x * w[y].y * t.SampleLevel(linear_clamp, float2(at[x].x, at[y].y), 0).rgb;
    int2 last = int2(size) - 1;
    int2 i = int2(floor(c));
    float3 p00 = t.Load(int3(clamp(i, 0, last), 0)).rgb;
    float3 p10 = t.Load(int3(clamp(i + int2(1, 0), 0, last), 0)).rgb;
    float3 p01 = t.Load(int3(clamp(i + int2(0, 1), 0, last), 0)).rgb;
    float3 p11 = t.Load(int3(clamp(i + int2(1, 1), 0, last), 0)).rgb;
    return clamp(sum, min(min(p00, p10), min(p01, p11)), max(max(p00, p10), max(p01, p11)));
}

float diff_at(int2 q)
{
    int2 c = clamp(q, 0, int2(size) - 1);
    float3 d = abs(prev.Load(int3(c, 0)).rgb - next.Load(int3(c, 0)).rgb);
    return d.r + d.g + d.b;
}

// Unchanged, with at least STILL_NEIGHBOURS unchanged neighbours.
bool still_at(int2 q)
{
    if (diff_at(q) >= STILL_DIFF)
        return false;
    int still = 0;
    [unroll]
    for (int dy = -1; dy <= 1; dy++)
        [unroll]
        for (int dx = -1; dx <= 1; dx++)
        {
            if ((dx != 0 || dy != 0) && diff_at(q + int2(dx, dy)) < STILL_DIFF)
                still++;
        }
    return still >= STILL_NEIGHBOURS;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size))
        return;
    int2 q = int2(id.xy);
    if (still_at(q))
    {
        float3 a = prev.Load(int3(q, 0)).rgb;
        float3 b = next.Load(int3(q, 0)).rgb;
        dst[id.xy] = float4(lerp(a, b, phase), 1.0);
        return;
    }
    float2 p = float2(id.xy) + 0.5;
    float f = float(max(mul, 1));
    float2 v = f * vec.SampleLevel(linear_clamp, p / f / float2(blocks * BLOCK), 0);
    float2 p0 = p - 2.0 * phase * v;
    float2 p1 = p + 2.0 * (1.0 - phase) * v;
    float3 c0 = sharp_at(prev, p0);
    float3 c1 = sharp_at(next, p1);
    // Only moving pixels sample elsewhere; a still sample there is in front.
    bool hid0 = any(v != 0) && still_at(int2(floor(p0)));
    bool hid1 = any(v != 0) && still_at(int2(floor(p1)));
    float3 c = hid0 == hid1 ? lerp(c0, c1, phase) : (hid0 ? c1 : c0);
    dst[id.xy] = float4(c, 1.0);
}
