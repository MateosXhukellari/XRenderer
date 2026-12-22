// Shared by the FSR 1 passes (#122): the fast approximations ffx_a.h uses,
// so results match training/xrender_train/fsr.py (and AMD's shader) also in
// edge cases such as 1/0 in a flat area.
//
// Ported from AMD FidelityFX Super Resolution 1 (ffx_a.h, ffx_fsr1.h,
// https://github.com/GPUOpen-Effects/FidelityFX-FSR), used under the MIT
// license:
//
//   Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in
//   all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//   THE SOFTWARE.

// APrxLoRcpF1: rough 1/a. Finite (about 1.6e38) for a = 0.
float rcp_lo(float a)
{
    return asfloat(0x7EF07EBBu - asuint(a));
}

// APrxMedRcpF1: 1/a, one Newton step better than rcp_lo.
float rcp_med(float a)
{
    float b = asfloat(0x7EF19FFFu - asuint(a));
    return b * (-b * a + 2.0);
}

// APrxLoRsqF1: rough 1/sqrt(a).
float rsq_lo(float a)
{
    return asfloat(0x5F347D74u - (asuint(a) >> 1));
}
