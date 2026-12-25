// Frame generation with motion (#61 step 3): shared constant buffer and
// sampling. The algorithm is the `global_full` prototype in
// training/xrender_train/framegen.py (PR #93); docs/CODE_GUIDE.md 5.x.
//
// Images are grey (luma) copies of the two upscaled frames, at full size
// ("level 0") and halved four times (levels 1-4 = 1/2 .. 1/16). Motion
// vectors are HALF-motions in the level's pixels: the middle frame at p
// shows frame 0 at p - v and frame 1 at p + v ("symmetric" search).

cbuffer Params : register(b0)
{
    uint2 size;        // this level's image size (w, h)
    uint2 blocks;      // its 8x8 block grid (ceil)
    uint2 prev_blocks; // the coarser level's block grid (init vectors)
    int radius;        // candidates either side of the start
    uint flags;        // FLAG_* below
    float step;        // candidate spacing in this level's pixels
    float scale;       // coarser vectors -> this level
    float penalty;     // SAD + penalty * pixels moved from the start
    float rel_penalty; // SAD * (1 + rel_penalty * pixels moved)
    int margin;        // global search: pixels left out at each side
    int mul;           // global search: previous centre x mul; fg_luma /
                       // fg_warp: search size = output / mul (1 or 2)
    int window;        // global window radius around the camera guess
    float phase;       // fg_warp: where between the frames, 0..1 (0.5: middle)
};

static const uint FLAG_INIT = 1;      // start from the coarser level's vectors
static const uint FLAG_ROUND = 2;     // round those to whole pixels
static const uint FLAG_GLOBAL = 4;    // also search around the camera guess
static const uint FLAG_SUBPIXEL = 8;  // parabola through the best cost

static const uint BLOCK = 8;

SamplerState linear_clamp : register(s0);

// Index i of a k-wide grid -> (column, row). Unsigned: FXC's integer
// divide is slower signed.
int2 grid_pos(int i, int k)
{
    return int2(uint(i) % uint(k), uint(i) / uint(k));
}

// Bilinear sample of a one-channel image at pixel coordinates (x, y),
// pixel centres at integers; outside repeats the edge (PyTorch
// grid_sample, align_corners=False, padding "border").
float sample_at(Texture2D<float> img, float2 p)
{
    return img.SampleLevel(linear_clamp, (p + 0.5) / float2(size), 0);
}
