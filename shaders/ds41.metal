#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Constants & Lookup Tables (100% L1 Constant Cache Resident)
// ============================================================================
constant float FP4_VAL[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant float FP8_LUT[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

// Every pair of E8M0 scale bytes has a reversible, range-checked
// representation. The loader selects the matching shader variant.
#ifdef DS41_PACK_SCALES
constant uint scale_shift=1u;
inline uchar scale_code(device const uchar* a,ulong idx,uint base) {
    uint x=a[idx>>1u];
    return uchar(base+((x>>((uint(idx)&1u)*4u))&15u));
}
#else
constant uint scale_shift=0u;
inline uchar scale_code(device const uchar* a,ulong idx,uint) {return a[idx];}
#endif

inline float decode_e8m0(uchar s) {
    return as_type<float>(uint(s) << 23);
}

constant half2 FP4_PAIR_LUT[256] = {
    half2(0.0h,0.0h), half2(0.5h,0.0h), half2(1.0h,0.0h), half2(1.5h,0.0h), half2(2.0h,0.0h), half2(3.0h,0.0h), half2(4.0h,0.0h), half2(6.0h,0.0h),
    half2(-0.0h,0.0h), half2(-0.5h,0.0h), half2(-1.0h,0.0h), half2(-1.5h,0.0h), half2(-2.0h,0.0h), half2(-3.0h,0.0h), half2(-4.0h,0.0h), half2(-6.0h,0.0h),
    half2(0.0h,0.5h), half2(0.5h,0.5h), half2(1.0h,0.5h), half2(1.5h,0.5h), half2(2.0h,0.5h), half2(3.0h,0.5h), half2(4.0h,0.5h), half2(6.0h,0.5h),
    half2(-0.0h,0.5h), half2(-0.5h,0.5h), half2(-1.0h,0.5h), half2(-1.5h,0.5h), half2(-2.0h,0.5h), half2(-3.0h,0.5h), half2(-4.0h,0.5h), half2(-6.0h,0.5h),
    half2(0.0h,1.0h), half2(0.5h,1.0h), half2(1.0h,1.0h), half2(1.5h,1.0h), half2(2.0h,1.0h), half2(3.0h,1.0h), half2(4.0h,1.0h), half2(6.0h,1.0h),
    half2(-0.0h,1.0h), half2(-0.5h,1.0h), half2(-1.0h,1.0h), half2(-1.5h,1.0h), half2(-2.0h,1.0h), half2(-3.0h,1.0h), half2(-4.0h,1.0h), half2(-6.0h,1.0h),
    half2(0.0h,1.5h), half2(0.5h,1.5h), half2(1.0h,1.5h), half2(1.5h,1.5h), half2(2.0h,1.5h), half2(3.0h,1.5h), half2(4.0h,1.5h), half2(6.0h,1.5h),
    half2(-0.0h,1.5h), half2(-0.5h,1.5h), half2(-1.0h,1.5h), half2(-1.5h,1.5h), half2(-2.0h,1.5h), half2(-3.0h,1.5h), half2(-4.0h,1.5h), half2(-6.0h,1.5h),
    half2(0.0h,2.0h), half2(0.5h,2.0h), half2(1.0h,2.0h), half2(1.5h,2.0h), half2(2.0h,2.0h), half2(3.0h,2.0h), half2(4.0h,2.0h), half2(6.0h,2.0h),
    half2(-0.0h,2.0h), half2(-0.5h,2.0h), half2(-1.0h,2.0h), half2(-1.5h,2.0h), half2(-2.0h,2.0h), half2(-3.0h,2.0h), half2(-4.0h,2.0h), half2(-6.0h,2.0h),
    half2(0.0h,3.0h), half2(0.5h,3.0h), half2(1.0h,3.0h), half2(1.5h,3.0h), half2(2.0h,3.0h), half2(3.0h,3.0h), half2(4.0h,3.0h), half2(6.0h,3.0h),
    half2(-0.0h,3.0h), half2(-0.5h,3.0h), half2(-1.0h,3.0h), half2(-1.5h,3.0h), half2(-2.0h,3.0h), half2(-3.0h,3.0h), half2(-4.0h,3.0h), half2(-6.0h,3.0h),
    half2(0.0h,4.0h), half2(0.5h,4.0h), half2(1.0h,4.0h), half2(1.5h,4.0h), half2(2.0h,4.0h), half2(3.0h,4.0h), half2(4.0h,4.0h), half2(6.0h,4.0h),
    half2(-0.0h,4.0h), half2(-0.5h,4.0h), half2(-1.0h,4.0h), half2(-1.5h,4.0h), half2(-2.0h,4.0h), half2(-3.0h,4.0h), half2(-4.0h,4.0h), half2(-6.0h,4.0h),
    half2(0.0h,6.0h), half2(0.5h,6.0h), half2(1.0h,6.0h), half2(1.5h,6.0h), half2(2.0h,6.0h), half2(3.0h,6.0h), half2(4.0h,6.0h), half2(6.0h,6.0h),
    half2(-0.0h,6.0h), half2(-0.5h,6.0h), half2(-1.0h,6.0h), half2(-1.5h,6.0h), half2(-2.0h,6.0h), half2(-3.0h,6.0h), half2(-4.0h,6.0h), half2(-6.0h,6.0h),
    half2(0.0h,-0.0h), half2(0.5h,-0.0h), half2(1.0h,-0.0h), half2(1.5h,-0.0h), half2(2.0h,-0.0h), half2(3.0h,-0.0h), half2(4.0h,-0.0h), half2(6.0h,-0.0h),
    half2(-0.0h,-0.0h), half2(-0.5h,-0.0h), half2(-1.0h,-0.0h), half2(-1.5h,-0.0h), half2(-2.0h,-0.0h), half2(-3.0h,-0.0h), half2(-4.0h,-0.0h), half2(-6.0h,-0.0h),
    half2(0.0h,-0.5h), half2(0.5h,-0.5h), half2(1.0h,-0.5h), half2(1.5h,-0.5h), half2(2.0h,-0.5h), half2(3.0h,-0.5h), half2(4.0h,-0.5h), half2(6.0h,-0.5h),
    half2(-0.0h,-0.5h), half2(-0.5h,-0.5h), half2(-1.0h,-0.5h), half2(-1.5h,-0.5h), half2(-2.0h,-0.5h), half2(-3.0h,-0.5h), half2(-4.0h,-0.5h), half2(-6.0h,-0.5h),
    half2(0.0h,-1.0h), half2(0.5h,-1.0h), half2(1.0h,-1.0h), half2(1.5h,-1.0h), half2(2.0h,-1.0h), half2(3.0h,-1.0h), half2(4.0h,-1.0h), half2(6.0h,-1.0h),
    half2(-0.0h,-1.0h), half2(-0.5h,-1.0h), half2(-1.0h,-1.0h), half2(-1.5h,-1.0h), half2(-2.0h,-1.0h), half2(-3.0h,-1.0h), half2(-4.0h,-1.0h), half2(-6.0h,-1.0h),
    half2(0.0h,-1.5h), half2(0.5h,-1.5h), half2(1.0h,-1.5h), half2(1.5h,-1.5h), half2(2.0h,-1.5h), half2(3.0h,-1.5h), half2(4.0h,-1.5h), half2(6.0h,-1.5h),
    half2(-0.0h,-1.5h), half2(-0.5h,-1.5h), half2(-1.0h,-1.5h), half2(-1.5h,-1.5h), half2(-2.0h,-1.5h), half2(-3.0h,-1.5h), half2(-4.0h,-1.5h), half2(-6.0h,-1.5h),
    half2(0.0h,-2.0h), half2(0.5h,-2.0h), half2(1.0h,-2.0h), half2(1.5h,-2.0h), half2(2.0h,-2.0h), half2(3.0h,-2.0h), half2(4.0h,-2.0h), half2(6.0h,-2.0h),
    half2(-0.0h,-2.0h), half2(-0.5h,-2.0h), half2(-1.0h,-2.0h), half2(-1.5h,-2.0h), half2(-2.0h,-2.0h), half2(-3.0h,-2.0h), half2(-4.0h,-2.0h), half2(-6.0h,-2.0h),
    half2(0.0h,-3.0h), half2(0.5h,-3.0h), half2(1.0h,-3.0h), half2(1.5h,-3.0h), half2(2.0h,-3.0h), half2(3.0h,-3.0h), half2(4.0h,-3.0h), half2(6.0h,-3.0h),
    half2(-0.0h,-3.0h), half2(-0.5h,-3.0h), half2(-1.0h,-3.0h), half2(-1.5h,-3.0h), half2(-2.0h,-3.0h), half2(-3.0h,-3.0h), half2(-4.0h,-3.0h), half2(-6.0h,-3.0h),
    half2(0.0h,-4.0h), half2(0.5h,-4.0h), half2(1.0h,-4.0h), half2(1.5h,-4.0h), half2(2.0h,-4.0h), half2(3.0h,-4.0h), half2(4.0h,-4.0h), half2(6.0h,-4.0h),
    half2(-0.0h,-4.0h), half2(-0.5h,-4.0h), half2(-1.0h,-4.0h), half2(-1.5h,-4.0h), half2(-2.0h,-4.0h), half2(-3.0h,-4.0h), half2(-4.0h,-4.0h), half2(-6.0h,-4.0h),
    half2(0.0h,-6.0h), half2(0.5h,-6.0h), half2(1.0h,-6.0h), half2(1.5h,-6.0h), half2(2.0h,-6.0h), half2(3.0h,-6.0h), half2(4.0h,-6.0h), half2(6.0h,-6.0h),
    half2(-0.0h,-6.0h), half2(-0.5h,-6.0h), half2(-1.0h,-6.0h), half2(-1.5h,-6.0h), half2(-2.0h,-6.0h), half2(-3.0h,-6.0h), half2(-4.0h,-6.0h), half2(-6.0h,-6.0h)
};

constant float2 FP4_PAIR_LUT_F[256] = {
    float2(0.0f,0.0f), float2(0.5f,0.0f), float2(1.0f,0.0f), float2(1.5f,0.0f), float2(2.0f,0.0f), float2(3.0f,0.0f), float2(4.0f,0.0f), float2(6.0f,0.0f),
    float2(-0.0f,0.0f), float2(-0.5f,0.0f), float2(-1.0f,0.0f), float2(-1.5f,0.0f), float2(-2.0f,0.0f), float2(-3.0f,0.0f), float2(-4.0f,0.0f), float2(-6.0f,0.0f),
    float2(0.0f,0.5f), float2(0.5f,0.5f), float2(1.0f,0.5f), float2(1.5f,0.5f), float2(2.0f,0.5f), float2(3.0f,0.5f), float2(4.0f,0.5f), float2(6.0f,0.5f),
    float2(-0.0f,0.5f), float2(-0.5f,0.5f), float2(-1.0f,0.5f), float2(-1.5f,0.5f), float2(-2.0f,0.5f), float2(-3.0f,0.5f), float2(-4.0f,0.5f), float2(-6.0f,0.5f),
    float2(0.0f,1.0f), float2(0.5f,1.0f), float2(1.0f,1.0f), float2(1.5f,1.0f), float2(2.0f,1.0f), float2(3.0f,1.0f), float2(4.0f,1.0f), float2(6.0f,1.0f),
    float2(-0.0f,1.0f), float2(-0.5f,1.0f), float2(-1.0f,1.0f), float2(-1.5f,1.0f), float2(-2.0f,1.0f), float2(-3.0f,1.0f), float2(-4.0f,1.0f), float2(-6.0f,1.0f),
    float2(0.0f,1.5f), float2(0.5f,1.5f), float2(1.0f,1.5f), float2(1.5f,1.5f), float2(2.0f,1.5f), float2(3.0f,1.5f), float2(4.0f,1.5f), float2(6.0f,1.5f),
    float2(-0.0f,1.5f), float2(-0.5f,1.5f), float2(-1.0f,1.5f), float2(-1.5f,1.5f), float2(-2.0f,1.5f), float2(-3.0f,1.5f), float2(-4.0f,1.5f), float2(-6.0f,1.5f),
    float2(0.0f,2.0f), float2(0.5f,2.0f), float2(1.0f,2.0f), float2(1.5f,2.0f), float2(2.0f,2.0f), float2(3.0f,2.0f), float2(4.0f,2.0f), float2(6.0f,2.0f),
    float2(-0.0f,2.0f), float2(-0.5f,2.0f), float2(-1.0f,2.0f), float2(-1.5f,2.0f), float2(-2.0f,2.0f), float2(-3.0f,2.0f), float2(-4.0f,2.0f), float2(-6.0f,2.0f),
    float2(0.0f,3.0f), float2(0.5f,3.0f), float2(1.0f,3.0f), float2(1.5f,3.0f), float2(2.0f,3.0f), float2(3.0f,3.0f), float2(4.0f,3.0f), float2(6.0f,3.0f),
    float2(-0.0f,3.0f), float2(-0.5f,3.0f), float2(-1.0f,3.0f), float2(-1.5f,3.0f), float2(-2.0f,3.0f), float2(-3.0f,3.0f), float2(-4.0f,3.0f), float2(-6.0f,3.0f),
    float2(0.0f,4.0f), float2(0.5f,4.0f), float2(1.0f,4.0f), float2(1.5f,4.0f), float2(2.0f,4.0f), float2(3.0f,4.0f), float2(4.0f,4.0f), float2(6.0f,4.0f),
    float2(-0.0f,4.0f), float2(-0.5f,4.0f), float2(-1.0f,4.0f), float2(-1.5f,4.0f), float2(-2.0f,4.0f), float2(-3.0f,4.0f), float2(-4.0f,4.0f), float2(-6.0f,4.0f),
    float2(0.0f,6.0f), float2(0.5f,6.0f), float2(1.0f,6.0f), float2(1.5f,6.0f), float2(2.0f,6.0f), float2(3.0f,6.0f), float2(4.0f,6.0f), float2(6.0f,6.0f),
    float2(-0.0f,6.0f), float2(-0.5f,6.0f), float2(-1.0f,6.0f), float2(-1.5f,6.0f), float2(-2.0f,6.0f), float2(-3.0f,6.0f), float2(-4.0f,6.0f), float2(-6.0f,6.0f),
    float2(0.0f,-0.0f), float2(0.5f,-0.0f), float2(1.0f,-0.0f), float2(1.5f,-0.0f), float2(2.0f,-0.0f), float2(3.0f,-0.0f), float2(4.0f,-0.0f), float2(6.0f,-0.0f),
    float2(-0.0f,-0.0f), float2(-0.5f,-0.0f), float2(-1.0f,-0.0f), float2(-1.5f,-0.0f), float2(-2.0f,-0.0f), float2(-3.0f,-0.0f), float2(-4.0f,-0.0f), float2(-6.0f,-0.0f),
    float2(0.0f,-0.5f), float2(0.5f,-0.5f), float2(1.0f,-0.5f), float2(1.5f,-0.5f), float2(2.0f,-0.5f), float2(3.0f,-0.5f), float2(4.0f,-0.5f), float2(6.0f,-0.5f),
    float2(-0.0f,-0.5f), float2(-0.5f,-0.5f), float2(-1.0f,-0.5f), float2(-1.5f,-0.5f), float2(-2.0f,-0.5f), float2(-3.0f,-0.5f), float2(-4.0f,-0.5f), float2(-6.0f,-0.5f),
    float2(0.0f,-1.0f), float2(0.5f,-1.0f), float2(1.0f,-1.0f), float2(1.5f,-1.0f), float2(2.0f,-1.0f), float2(3.0f,-1.0f), float2(4.0f,-1.0f), float2(6.0f,-1.0f),
    float2(-0.0f,-1.0f), float2(-0.5f,-1.0f), float2(-1.0f,-1.0f), float2(-1.5f,-1.0f), float2(-2.0f,-1.0f), float2(-3.0f,-1.0f), float2(-4.0f,-1.0f), float2(-6.0f,-1.0f),
    float2(0.0f,-1.5f), float2(0.5f,-1.5f), float2(1.0f,-1.5f), float2(1.5f,-1.5f), float2(2.0f,-1.5f), float2(3.0f,-1.5f), float2(4.0f,-1.5f), float2(6.0f,-1.5f),
    float2(-0.0f,-1.5f), float2(-0.5f,-1.5f), float2(-1.0f,-1.5f), float2(-1.5f,-1.5f), float2(-2.0f,-1.5f), float2(-3.0f,-1.5f), float2(-4.0f,-1.5f), float2(-6.0f,-1.5f),
    float2(0.0f,-2.0f), float2(0.5f,-2.0f), float2(1.0f,-2.0f), float2(1.5f,-2.0f), float2(2.0f,-2.0f), float2(3.0f,-2.0f), float2(4.0f,-2.0f), float2(6.0f,-2.0f),
    float2(-0.0f,-2.0f), float2(-0.5f,-2.0f), float2(-1.0f,-2.0f), float2(-1.5f,-2.0f), float2(-2.0f,-2.0f), float2(-3.0f,-2.0f), float2(-4.0f,-2.0f), float2(-6.0f,-2.0f),
    float2(0.0f,-3.0f), float2(0.5f,-3.0f), float2(1.0f,-3.0f), float2(1.5f,-3.0f), float2(2.0f,-3.0f), float2(3.0f,-3.0f), float2(4.0f,-3.0f), float2(6.0f,-3.0f),
    float2(-0.0f,-3.0f), float2(-0.5f,-3.0f), float2(-1.0f,-3.0f), float2(-1.5f,-3.0f), float2(-2.0f,-3.0f), float2(-3.0f,-3.0f), float2(-4.0f,-3.0f), float2(-6.0f,-3.0f),
    float2(0.0f,-4.0f), float2(0.5f,-4.0f), float2(1.0f,-4.0f), float2(1.5f,-4.0f), float2(2.0f,-4.0f), float2(3.0f,-4.0f), float2(4.0f,-4.0f), float2(6.0f,-4.0f),
    float2(-0.0f,-4.0f), float2(-0.5f,-4.0f), float2(-1.0f,-4.0f), float2(-1.5f,-4.0f), float2(-2.0f,-4.0f), float2(-3.0f,-4.0f), float2(-4.0f,-4.0f), float2(-6.0f,-4.0f),
    float2(0.0f,-6.0f), float2(0.5f,-6.0f), float2(1.0f,-6.0f), float2(1.5f,-6.0f), float2(2.0f,-6.0f), float2(3.0f,-6.0f), float2(4.0f,-6.0f), float2(6.0f,-6.0f),
    float2(-0.0f,-6.0f), float2(-0.5f,-6.0f), float2(-1.0f,-6.0f), float2(-1.5f,-6.0f), float2(-2.0f,-6.0f), float2(-3.0f,-6.0f), float2(-4.0f,-6.0f), float2(-6.0f,-6.0f)
};

constant half FP8_LUT_H[256] = {
    0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h, 0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h, 0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h, 0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h, 1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h, 4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h, 16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h, 64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h, 256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
    -0.0h, -0.001953125h, -0.00390625h, -0.005859375h, -0.0078125h, -0.009765625h, -0.01171875h, -0.013671875h, -0.015625h, -0.017578125h, -0.01953125h, -0.021484375h, -0.0234375h, -0.025390625h, -0.02734375h, -0.029296875h,
    -0.03125h, -0.03515625h, -0.0390625h, -0.04296875h, -0.046875h, -0.05078125h, -0.0546875h, -0.05859375h, -0.0625h, -0.0703125h, -0.078125h, -0.0859375h, -0.09375h, -0.1015625h, -0.109375h, -0.1171875h,
    -0.125h, -0.140625h, -0.15625h, -0.171875h, -0.1875h, -0.203125h, -0.21875h, -0.234375h, -0.25h, -0.28125h, -0.3125h, -0.34375h, -0.375h, -0.40625h, -0.4375h, -0.46875h,
    -0.5h, -0.5625h, -0.625h, -0.6875h, -0.75h, -0.8125h, -0.875h, -0.9375h, -1.0h, -1.125h, -1.25h, -1.375h, -1.5h, -1.625h, -1.75h, -1.875h,
    -2.0h, -2.25h, -2.5h, -2.75h, -3.0h, -3.25h, -3.5h, -3.75h, -4.0h, -4.5h, -5.0h, -5.5h, -6.0h, -6.5h, -7.0h, -7.5h,
    -8.0h, -9.0h, -10.0h, -11.0h, -12.0h, -13.0h, -14.0h, -15.0h, -16.0h, -18.0h, -20.0h, -22.0h, -24.0h, -26.0h, -28.0h, -30.0h,
    -32.0h, -36.0h, -40.0h, -44.0h, -48.0h, -52.0h, -56.0h, -60.0h, -64.0h, -72.0h, -80.0h, -88.0h, -96.0h, -104.0h, -112.0h, -120.0h,
    -128.0h, -144.0h, -160.0h, -176.0h, -192.0h, -208.0h, -224.0h, -240.0h, -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h
};

inline half decode_e8m0_h(uchar s) { return half(as_type<float>(uint(s) << 23)); }


// ============================================================================
// Parameter Structs
// ============================================================================
struct GemmParams { uint M; uint N; uint K; };
struct GroupParams { uint M; uint G; uint R; uint D; };
struct NormParams { uint M; uint D; float eps; };
struct HcParams { uint M; uint D; uint hc; uint sinkhorn_iters; float norm_eps; float hc_eps; };
struct RopeParams { uint M; uint H; uint D; uint rope_dim; uint start_pos; uint inverse; uint stride_pos; uint trunk_len; uint leaf_depth; };
struct MoeGateParams { uint M; uint E; uint K; uint topk; float route_scale; uint wide_w2; };
struct MoeParams { uint M; uint N; uint K; uint topk; uint num_pairs; float swiglu_limit; };
// Per-row lane descriptor for packed two-lane prefill (--batch-prefill 2).
// Rows of each lane stay contiguous. lane 0 = primary (current lane buffers),
// lane 1 = spare lane buffers. Layer-independent; per-layer comp_len/topk are
// derived from lane_start+lane_rows and the layer ratio.
struct RowDesc {
    uint lane;          // 0 primary / 1 spare
    uint pos;           // absolute sequence position of this row
    uint r;             // row index within this lane's active block
    uint lane_rows;     // active rows for this lane
    uint lane_start;    // first active position for this lane
    uint win_buf_base;  // row base in the unified window buffer
    uint win_start_pos; // first position stored at win_buf_base
    uint kv_out_row;    // window-buffer row for this row's normalized K
    uint ring_write;    // 1 if this row writes the lane's window ring
};
struct AttnParams {
    uint M; uint H; uint D; uint win_size; uint comp_len; uint topk_comp;
    uint start_pos; uint is_prefill; uint win_base_pos; float scale;
    uint trunk_len; uint leaf_depth; uint alt_comp_pos; uint stop_at;
    uint use_rows; uint ratio; uint topk_stride;
};
struct EngramParams { uint M; uint D; uint hc; float eps; float clamp_val; };
struct CompR2Params { uint M; uint D; uint start_pos; float eps; uint use_rows; };
struct IndexerParams {
    uint M; uint H; uint D; uint comp_len; uint ratio; uint topk;
    uint start_pos; uint offset; uint is_prefill; uint use_cand;
    uint is_cand_src; uint cand_topk_blocks; uint cand_block_size;
    float weight_scale;
    uint trunk_len; uint leaf_depth; uint alt_comp_pos;
    uint use_rows; uint score_stride; uint topk_stride;
};

// ============================================================================
// 1. Embedding Lookup + Expand to hc=4 Copies + Identity pre_mix=[1,0,0,0]
// ============================================================================
kernel void embed_lookup_expand_hc(
    device const int*    token_ids [[buffer(0)]],
    device const bfloat* embed_w   [[buffer(1)]], // [vocab, 5120]
    device bfloat*       h_out     [[buffer(2)]], // [M, 4, 5120]
    device float*        pre_mix   [[buffer(3)]], // [M, 4]
    constant NormParams& P         [[buffer(4)]], // M, D=5120
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    if (m >= P.M || d >= P.D) return;
    uint tok = uint(token_ids[m]);
    bfloat v = embed_w[ulong(tok) * P.D + d];
    ulong base = ulong(m) * 4u * P.D;
    h_out[base + 0u * P.D + d] = v;
    h_out[base + 1u * P.D + d] = v;
    h_out[base + 2u * P.D + d] = v;
    h_out[base + 3u * P.D + d] = v;
    if (d < 4u) {
        pre_mix[m * 4u + d] = (d == 0u) ? 1.0f : 0.0f;
    }
}

// ============================================================================
// 2. Hyper-Connections: hc_mixes + 20-iter Sinkhorn (1 TG per token, 256 threads)
// ============================================================================
kernel void hc_mixes_sinkhorn(
    device const bfloat* X        [[buffer(0)]], // [M, 4, 5120]
    device const float*  hc_fn    [[buffer(1)]], // [24, 20480]
    device const float*  hc_scale [[buffer(2)]], // [3]
    device const float*  hc_base  [[buffer(3)]], // [24]
    device float*        out_pre  [[buffer(4)]], // [M, 4]
    device float*        out_post [[buffer(5)]], // [M, 4]
    device float*        out_comb [[buffer(6)]], // [M, 16]
    constant HcParams&   P        [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    uint m = tg;
    if (m >= P.M) return;
    const uint HD = P.hc * P.D; // 20480
    device const bfloat* xp = X + ulong(m) * HD;

    // 1. Compute rsqrt(mean(x^2) + norm_eps) across 256 threads
    float sum_sq = 0.0f;
    for (uint i = tid; i < HD; i += 256u) {
        float v = float(xp[i]);
        sum_sq += v * v;
    }
    threadgroup float s_buf[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        s_buf[0] = rsqrt(tot / float(HD) + P.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = s_buf[0];

    // 2. Compute 24 dot products (mixes[0..23] = (xp @ hc_fn^T) * inv_rms)
    // 8 simdgroups x 3 rows each = 24 rows!
    threadgroup float mixes[24];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    for (uint r_off = 0; r_off < 3u; ++r_off) {
        uint r = sg * 3u + r_off;
        device const float* w = hc_fn + ulong(r) * HD;
        float acc = 0.0f;
        for (uint i = lane * 4u; i < HD; i += 128u) {
            float4 xv = float4(*reinterpret_cast<device const bfloat4*>(xp + i));
            float4 wv = *reinterpret_cast<device const float4*>(w + i);
            acc += dot(xv, wv);
        }
        float d = simd_sum(acc);
        if (lane == 0u) mixes[r] = d * inv_rms;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Thread 0 runs exact 4x4 Sinkhorn (20 iters = ~200 ns in registers!)
    if (tid == 0u) {
        float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];
        float eps = P.hc_eps;
        for (uint j = 0; j < 4u; ++j) {
            float v_pre = mixes[j] * s0 + hc_base[j];
            out_pre[m * 4u + j] = (1.0f / (1.0f + exp(-v_pre))) + eps;
            float v_post = mixes[4u + j] * s1 + hc_base[4u + j];
            out_post[m * 4u + j] = 2.0f / (1.0f + exp(-v_post));
        }
        float C[4][4];
        for (uint j = 0; j < 4u; ++j) {
            float rmax = -1e30f;
            for (uint k = 0; k < 4u; ++k) {
                C[j][k] = mixes[8u + j * 4u + k] * s2 + hc_base[8u + j * 4u + k];
                rmax = max(rmax, C[j][k]);
            }
            float rsum = 0.0f;
            for (uint k = 0; k < 4u; ++k) { C[j][k] = exp(C[j][k] - rmax); rsum += C[j][k]; }
            for (uint k = 0; k < 4u; ++k) { C[j][k] = C[j][k] / rsum + eps; }
        }
        // First column normalization
        for (uint k = 0; k < 4u; ++k) {
            float csum = C[0][k] + C[1][k] + C[2][k] + C[3][k] + eps;
            for (uint j = 0; j < 4u; ++j) C[j][k] /= csum;
        }
        // Remaining (sinkhorn_iters - 1) row+col normalizations
        for (uint it = 1; it < P.sinkhorn_iters; ++it) {
            for (uint j = 0; j < 4u; ++j) {
                float rsum = C[j][0] + C[j][1] + C[j][2] + C[j][3] + eps;
                for (uint k = 0; k < 4u; ++k) C[j][k] /= rsum;
            }
            for (uint k = 0; k < 4u; ++k) {
                float csum = C[0][k] + C[1][k] + C[2][k] + C[3][k] + eps;
                for (uint j = 0; j < 4u; ++j) C[j][k] /= csum;
            }
        }
        for (uint j = 0; j < 4u; ++j)
            for (uint k = 0; k < 4u; ++k)
                out_comb[m * 16u + j * 4u + k] = C[j][k];
    }
}

// Fused hc_pre + RMSNorm: [M, 4, D] -> [M, D] (1 TG per token, 256 threads)
kernel void hc_pre_rmsnorm(
    device const bfloat* X       [[buffer(0)]], // [M, 4, D]
    device const float*  pre_mix [[buffer(1)]], // [M, 4]
    device const bfloat* norm_w  [[buffer(2)]], // [D]
    device bfloat*       Y       [[buffer(3)]], // [M, D]
    constant NormParams& P       [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    uint m = tg;
    if (m >= P.M) return;
    const uint D = P.D;
    float p0 = pre_mix[m * 4u + 0u];
    float p1 = pre_mix[m * 4u + 1u];
    float p2 = pre_mix[m * 4u + 2u];
    float p3 = pre_mix[m * 4u + 3u];
    device const bfloat* x0 = X + (ulong(m) * 4u + 0u) * D;
    device const bfloat* x1 = X + (ulong(m) * 4u + 1u) * D;
    device const bfloat* x2 = X + (ulong(m) * 4u + 2u) * D;
    device const bfloat* x3 = X + (ulong(m) * 4u + 3u) * D;

    float sum_sq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float v = p0 * float(x0[d]) + p1 * float(x1[d]) + p2 * float(x2[d]) + p3 * float(x3[d]);
        // Match reference: hc_pre casts to bf16 before RMSNorm
        float vb = float(bfloat(v));
        sum_sq += vb * vb;
    }
    threadgroup float s_buf[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        s_buf[0] = rsqrt(tot / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_buf[0];

    device bfloat* yp = Y + ulong(m) * D;
    for (uint d = tid; d < D; d += 256u) {
        float v = p0 * float(x0[d]) + p1 * float(x1[d]) + p2 * float(x2[d]) + p3 * float(x3[d]);
        float vb = float(bfloat(v));
        yp[d] = bfloat(float(norm_w[d]) * (vb * inv_rms));
    }
}

// hc_post: out[m, j, d] = post[m, j] * sub[m, d] + sum_k comb[m, j, k] * res[m, k, d]
// Note: in model.py: comb.unsqueeze(-1) * residual.unsqueeze(-2) summed over dim=2 (which is k in comb[k, j]? WAIT: check dim!)
// Let's verify: residual is [b,s,hc,d] -> unsqueeze(-2) is [b,s,hc,1,d] (idx 2 = k, idx 3 = 1).
// comb is [b,s,hc,hc] -> unsqueeze(-1) is [b,s,hc,hc,1] (idx 2 = row, idx 3 = col).
// sum(comb[row, col] * residual[row], dim=2) = sum_k comb[k, j] * residual[k]!!
// GOOD CATCH! Dim 2 is the FIRST index of comb (k), dim 3 is the output copy (j)!
kernel void hc_post_residual(
    device const bfloat* sub_out  [[buffer(0)]], // [M, D]
    device const bfloat* residual [[buffer(1)]], // [M, 4, D]
    device const float*  post_mix [[buffer(2)]], // [M, 4]
    device const float*  comb_mix [[buffer(3)]], // [M, 4, 4]
    device bfloat*       out_h    [[buffer(4)]], // [M, 4, D]
    constant NormParams& P        [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    if (m >= P.M || d >= P.D) return;
    const uint D = P.D;
    float s = float(sub_out[ulong(m) * D + d]);
    float r0 = float(residual[(ulong(m) * 4u + 0u) * D + d]);
    float r1 = float(residual[(ulong(m) * 4u + 1u) * D + d]);
    float r2 = float(residual[(ulong(m) * 4u + 2u) * D + d]);
    float r3 = float(residual[(ulong(m) * 4u + 3u) * D + d]);
    device const float* pm = post_mix + m * 4u;
    device const float* cm = comb_mix + m * 16u;
    ulong base = ulong(m) * 4u * D;
    for (uint j = 0; j < 4u; ++j) {
        float v = pm[j] * s
                + cm[0u * 4u + j] * r0
                + cm[1u * 4u + j] * r1
                + cm[2u * 4u + j] * r2
                + cm[3u * 4u + j] * r3;
        out_h[base + j * D + d] = bfloat(v);
    }
}

// Collect h.mean(dim=2) for DSpark target layers 37, 38, 39
kernel void collect_hc_mean(
    device const bfloat* X   [[buffer(0)]], // [M, 4, D]
    device bfloat*       Out [[buffer(1)]], // [M, 3*D] (written at offset slot*D)
    constant NormParams& P   [[buffer(2)]], // M, D=5120
    constant uint&       slot [[buffer(3)]], // 0, 1, 2
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint m = gid.y;
    if (m >= P.M || d >= P.D) return;
    ulong base = ulong(m) * 4u * P.D;
    float v = 0.015625f * (float(X[base + 0u * P.D + d]) + float(X[base + 1u * P.D + d])
                     + float(X[base + 2u * P.D + d]) + float(X[base + 3u * P.D + d]));
    Out[ulong(m) * (3u * P.D) + ulong(slot) * P.D + d] = bfloat(v);
}

// ============================================================================
// 3. General RMSNorm (1 TG per token, 256 threads)
// ============================================================================
kernel void rmsnorm_bf16(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat*       Y [[buffer(2)]],
    constant NormParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    uint m = tg;
    if (m >= P.M) return;
    const uint D = P.D;
    device const bfloat* xp = X + ulong(m) * D;
    device bfloat* yp = Y + ulong(m) * D;
    float sum_sq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float v = float(xp[d]);
        sum_sq += v * v;
    }
    threadgroup float s_buf[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        s_buf[0] = rsqrt(tot / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_buf[0];
    for (uint d = tid; d < D; d += 256u) {
        yp[d] = bfloat(float(W[d]) * (float(xp[d]) * inv_rms));
    }
}

// ============================================================================
// 4. Native FP8 E4M3 High-Bandwidth GEMV (M=1..6) & Tiled Prefill GEMM
// ============================================================================
template <uint M_STATIC>
inline void fp8_gemv_impl(
    device const bfloat* X, device const uchar* W, device const uchar* S,
    device bfloat* Y, constant GemmParams& P,
    uint tid, uint sg, uint tg
) {
    const uint row_base = tg * 8u + sg * 2u;
    if (row_base >= P.N) return;
    const uint K = P.K;
    const uint K_blocks = K >> 5;
    device const uchar* s_ptr = S + (row_base >> 5) * K_blocks;
    device const uchar* w0 = W + ulong(row_base) * K;
    device const uchar* w1 = W + ulong(min(row_base + 1u, P.N - 1u)) * K;

    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint lane_k_off = tid * 8u;
    const uint lane_sb    = tid >> 2;
    for (uint k_base = 0; k_base < K; k_base += 256u) {
        const uint k = k_base + lane_k_off;
        if (k < K) {
            const float sc = decode_e8m0(s_ptr[(k_base >> 5) + lane_sb]);
            uchar4 a0 = *reinterpret_cast<device const uchar4*>(w0 + k);
            uchar4 b0 = *reinterpret_cast<device const uchar4*>(w0 + k + 4u);
            uchar4 a1 = *reinterpret_cast<device const uchar4*>(w1 + k);
            uchar4 b1 = *reinterpret_cast<device const uchar4*>(w1 + k + 4u);
            float4 wf0_lo = float4(FP8_LUT[a0.x], FP8_LUT[a0.y], FP8_LUT[a0.z], FP8_LUT[a0.w]) * sc;
            float4 wf0_hi = float4(FP8_LUT[b0.x], FP8_LUT[b0.y], FP8_LUT[b0.z], FP8_LUT[b0.w]) * sc;
            float4 wf1_lo = float4(FP8_LUT[a1.x], FP8_LUT[a1.y], FP8_LUT[a1.z], FP8_LUT[a1.w]) * sc;
            float4 wf1_hi = float4(FP8_LUT[b1.x], FP8_LUT[b1.y], FP8_LUT[b1.z], FP8_LUT[b1.w]) * sc;
            #pragma unroll
            for (uint m = 0; m < M_STATIC; ++m) {
                float4 fxlo = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
                float4 fxhi = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u));
                acc0[m] += dot(fxlo, wf0_lo) + dot(fxhi, wf0_hi);
                acc1[m] += dot(fxlo, wf1_lo) + dot(fxhi, wf1_hi);
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (tid == 0u) {
            Y[ulong(m) * P.N + row_base] = bfloat(s0);
            if (row_base + 1u < P.N) Y[ulong(m) * P.N + row_base + 1u] = bfloat(s1);
        }
    }
}

kernel void fp8_gemv_m1(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    fp8_gemv_impl<1>(X, W, S, Y, P, tid, sg, tg);
}
kernel void fp8_gemv_m2(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    fp8_gemv_impl<2>(X, W, S, Y, P, tid, sg, tg);
}
kernel void fp8_gemv_m4(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    fp8_gemv_impl<4>(X, W, S, Y, P, tid, sg, tg);
}
kernel void fp8_gemv_m5(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    fp8_gemv_impl<5>(X, W, S, Y, P, tid, sg, tg);
}
kernel void fp8_gemv_m6(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    fp8_gemv_impl<6>(X, W, S, Y, P, tid, sg, tg);
}

// General FP8 tiled GEMM for prefill (any M >= 1, BM=32, BN=64, BK=32)
kernel void fp8_gemm_prefill(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* C [[buffer(3)]],
    constant GemmParams& P [[buffer(4)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, K_blocks = K >> 5;
    threadgroup half As[BM * BK];
    threadgroup half Bs[BN * BK];
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < K; k_base += BK) {
        // Load As[32, 32]
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u, gm = m_base + row;
            threadgroup half* dst = As + row * BK + col;
            if (gm < P.M) {
                bfloat4 v0 = *reinterpret_cast<device const bfloat4*>(X + ulong(gm) * K + k_base + col);
                bfloat4 v1 = *reinterpret_cast<device const bfloat4*>(X + ulong(gm) * K + k_base + col + 4u);
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(v0));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(v1));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        // Load & dequant Bs[64, 32]
        {
            uint row = tid_tg >> 1, half_idx = tid_tg & 1u, gn = n_base + row, col = half_idx * 16u;
            threadgroup half* dst = Bs + row * BK + col;
            if (gn < P.N) {
                float sc = decode_e8m0(S[(gn >> 5) * K_blocks + (k_base >> 5)]);
                device const uchar* wp = W + ulong(gn) * K + k_base + col;
                for (uint t = 0; t < 16u; t += 4u) {
                    uchar4 b = *reinterpret_cast<device const uchar4*>(wp + t);
                    *reinterpret_cast<threadgroup half4*>(dst + t) = half4(
                        half(FP8_LUT[b.x] * sc), half(FP8_LUT[b.y] * sc),
                        half(FP8_LUT[b.z] * sc), half(FP8_LUT[b.w] * sc));
                }
            } else {
                for (uint t = 0; t < 16u; ++t) dst[t] = half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[BM * BN];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], Cs + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx / BN, c = idx % BN;
        if (m_base + r < P.M && n_base + c < P.N)
            C[ulong(m_base + r) * P.N + (n_base + c)] = bfloat(Cs[idx]);
    }
}

// Native FP8 grouped wo_a: O[M, G=8, D=4096] x W[G*R=8192, D=4096] -> Y[M, G*R=8192]
kernel void wo_a_fp8_general(
    device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant GroupParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]
) {
    const uint m = tg.z;
    const uint g = tg.y;
    const uint r_base = tg.x * 8u + sg * 2u;
    if (m >= P.M || g >= P.G || r_base >= P.R) return;
    const uint D = P.D, D_blocks = D >> 5;
    const uint row_global = g * P.R + r_base;
    device const uchar* s_ptr = S + (row_global >> 5) * D_blocks;
    device const uchar* w0 = W + ulong(row_global) * D;
    device const uchar* w1 = W + ulong(row_global + 1u) * D;
    device const bfloat* op = O + (ulong(m) * P.G + g) * D;

    float acc0 = 0.0f, acc1 = 0.0f;
    const uint lane_k_off = tid * 8u, lane_sb = tid >> 2;
    for (uint k_base = 0; k_base < D; k_base += 256u) {
        uint k = k_base + lane_k_off;
        float sc = decode_e8m0(s_ptr[(k_base >> 5) + lane_sb]);
        float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(op + k)) * sc;
        float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(op + k + 4u)) * sc;
        uchar4 a0 = *reinterpret_cast<device const uchar4*>(w0 + k);
        uchar4 b0 = *reinterpret_cast<device const uchar4*>(w0 + k + 4u);
        uchar4 a1 = *reinterpret_cast<device const uchar4*>(w1 + k);
        uchar4 b1 = *reinterpret_cast<device const uchar4*>(w1 + k + 4u);
        acc0 += dot(xlo, float4(FP8_LUT[a0.x], FP8_LUT[a0.y], FP8_LUT[a0.z], FP8_LUT[a0.w]))
              + dot(xhi, float4(FP8_LUT[b0.x], FP8_LUT[b0.y], FP8_LUT[b0.z], FP8_LUT[b0.w]));
        acc1 += dot(xlo, float4(FP8_LUT[a1.x], FP8_LUT[a1.y], FP8_LUT[a1.z], FP8_LUT[a1.w]))
              + dot(xhi, float4(FP8_LUT[b1.x], FP8_LUT[b1.y], FP8_LUT[b1.z], FP8_LUT[b1.w]));
    }
    float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (tid == 0u) {
        ulong y_off = (ulong(m) * P.G + g) * P.R + r_base;
        Y[y_off] = bfloat(s0);
        Y[y_off + 1u] = bfloat(s1);
    }
}

// ============================================================================
// 5. BF16 GEMV (LM head, compressor, indexer, gate, markov)
// ============================================================================
kernel void bf16_gemv_to_bf16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint m = tg.y;
    uint row = tg.x * 4u + sg;
    if (m >= P.M || row >= P.N) return;
    const uint K = P.K;
    device const bfloat* xp = X + ulong(m) * K;
    device const bfloat* wp = W + ulong(row) * K;
    float acc = 0.0f;
    for (uint k = tid * 4u; k < K; k += 128u) {
        float4 xv = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
        float4 wv = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        acc += dot(xv, wv);
    }
    float s = simd_sum(acc);
    if (tid == 0u) Y[ulong(m) * P.N + row] = bfloat(s);
}

kernel void bf16_gemv_to_f32(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    uint m = tg.y;
    uint row = tg.x * 4u + sg;
    if (m >= P.M || row >= P.N) return;
    const uint K = P.K;
    device const bfloat* xp = X + ulong(m) * K;
    device const bfloat* wp = W + ulong(row) * K;
    float acc = 0.0f;
    for (uint k = tid * 4u; k < K; k += 128u) {
        float4 xv = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
        float4 wv = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        acc += dot(xv, wv);
    }
    float s = simd_sum(acc);
    if (tid == 0u) Y[ulong(m) * P.N + row] = s;
}

// ============================================================================
// 6. RoPE (Adjacent complex pairs on last rope_dim=64 channels, forward & inverse)
// ============================================================================
kernel void rope_apply(
    device bfloat*      X     [[buffer(0)]], // [M, H, D]
    device const float* freqs [[buffer(1)]], // [max_seq, rope_dim] interleaved (cos, sin)
    constant RopeParams& P    [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]    // (pair_idx 0..31, h 0..H-1, m 0..M-1)
) {
    uint pair = gid.x;
    uint h    = gid.y;
    uint m    = gid.z;
    if (pair >= (P.rope_dim >> 1) || h >= P.H || m >= P.M) return;
    uint pos = (P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + P.leaf_depth * P.stride_pos) : (P.start_pos + m * P.stride_pos);
    float c = freqs[ulong(pos) * P.rope_dim + pair * 2u];
    float s = freqs[ulong(pos) * P.rope_dim + pair * 2u + 1u];
    if (P.inverse) s = -s;
    ulong idx = (ulong(m) * P.H + h) * P.D + (P.D - P.rope_dim) + pair * 2u;
    float x0 = float(X[idx]);
    float x1 = float(X[idx + 1u]);
    X[idx]      = bfloat(x0 * c - x1 * s);
    X[idx + 1u] = bfloat(x0 * s + x1 * c);
}

// ============================================================================
// 7. Window KV Ring Buffer Update + CSA2 Sparse Attention (64 heads, D=512, sink)
// ============================================================================
kernel void window_kv_write(
    device const bfloat* kv_in   [[buffer(0)]], // [M, 512]
    device bfloat*       kv_ring [[buffer(1)]], // [128, 512]
    constant AttnParams& P       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]       // (d 0..511, m 0..M-1)
) {
    uint d = gid.x, m = gid.y;
    if (d >= P.D || m >= P.M) return;
    uint slot = (P.start_pos + m) % P.win_size;
    kv_ring[ulong(slot) * P.D + d] = kv_in[ulong(m) * P.D + d];
}

// CSA2 Sparse Attention: 1 threadgroup (256 threads = 8 simdgroups) per (query_pos m, head_group hg)
// Actually even cleaner: 1 simdgroup (32 threads) per (query_pos m, head h) -> 4 heads/TG (128 threads),
// so 64 heads = 16 TGs per token (at M=5 -> 80 TGs = exact 100% occupancy on 80-core M3 Ultra!).
// Each lane holds 16 elements of D=512 in registers! (512 / 32 = 16 floats/lane — ZERO threadgroup spill!)
kernel void csa2_sparse_attn(
    device const bfloat* Q        [[buffer(0)]], // [M, 64, 512]
    device const bfloat* win_kv   [[buffer(1)]], // [win_size or M, 512]
    device const bfloat* comp_kv  [[buffer(2)]], // [max_comp, 512] (or nullptr/dummy if comp_len==0)
    device const int*    comp_idx [[buffer(3)]], // [M, topk_comp] indices into comp_kv (or -1)
    device const float*  sink     [[buffer(4)]], // [64]
    device bfloat*       O        [[buffer(5)]], // [M, 64, 512]
    constant AttnParams& P        [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]   // (head_tg 0..15, m 0..M-1)
) {
    uint h = tg.x * 4u + sg;
    uint m = tg.y;
    if (h >= P.H || m >= P.M) return;

    // Load Q[m, h, lane*16 .. lane*16+15] into registers once!
    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    float qv[16];
    float acc[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) {
        qv[i] = float(qp[i]) * P.scale;
        acc[i] = 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    uint cur_pos = P.start_pos + m;

    // Part A: Sliding window attention (causal: positions [max(0, cur_pos - win + 1) .. cur_pos])
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    for (uint pos = win_start; pos <= cur_pos; ++pos) {
        uint kv_slot = P.is_prefill ? pos : (pos % P.win_size);
        device const bfloat* kp = win_kv + ulong(kv_slot) * 512u + lane * 16u;
        float kv[16];
        float dot_p = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            kv[i] = float(kp[i]);
            dot_p += qv[i] * kv[i];
        }
        float score = simd_sum(dot_p);
        float new_max = max(m_max, score);
        float alpha = exp(m_max - new_max);
        float p = exp(score - new_max);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) acc[i] = acc[i] * alpha + p * kv[i];
        m_max = new_max;
    }

    // Part B: Compressed sparse KV (up to topk_comp=512 entries)
    if (P.topk_comp > 0u) {
        device const int* idxs = comp_idx + ulong(m) * P.topk_comp;
        for (uint t = 0; t < P.topk_comp; ++t) {
            int ci = idxs[t];
            if (ci < 0) continue;
            device const bfloat* kp = comp_kv + ulong(ci) * 512u + lane * 16u;
            float kv[16];
            float dot_p = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 16u; ++i) {
                kv[i] = float(kp[i]);
                dot_p += qv[i] * kv[i];
            }
            float score = simd_sum(dot_p);
            float new_max = max(m_max, score);
            float alpha = exp(m_max - new_max);
            float p = exp(score - new_max);
            l_sum = l_sum * alpha + p;
            #pragma unroll
            for (uint i = 0; i < 16u; ++i) acc[i] = acc[i] * alpha + p * kv[i];
            m_max = new_max;
        }
    }

    // Add attn_sink and normalize
    l_sum += exp(sink[h] - m_max);
    float inv_l = 1.0f / l_sum;
    device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) op[i] = bfloat(acc[i] * inv_l);
}

// ============================================================================
// 8. Compressor (ratio=2 softmax pooling) & Indexer (32 heads x 128)
// ============================================================================
kernel void compressor_r2_pool(
    device const float* kv_raw    [[buffer(0)]], // [M, 512]
    device const float* gate_raw  [[buffer(1)]], // [M, 512]
    device float*       kv_state  [[buffer(2)]], // [2, 512]
    device float*       sc_state  [[buffer(3)]], // [2, 512]
    device const bfloat* norm_w   [[buffer(4)]], // [512]
    device bfloat*      latent_out [[buffer(5)]], // [n_out, 512]
    constant CompR2Params& P      [[buffer(6)]],
    device float*       kv_state1 [[buffer(7)]], // spare lane state when use_rows
    device float*       sc_state1 [[buffer(8)]],
    device const RowDesc* rows    [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]] // output group index (0..n_out-1)
) {
    // For each completed pair of tokens (p0, p1) where p1 = odd position:
    // Simplified clean kernel: handles both prefill (pairs within [0..M)) and decode (uses state[0] + kv_raw[0])
    uint d = tid;
    uint out_idx = tg;
    uint local_out = tg;
    uint start_pos = P.start_pos;
    uint row_base = 0u;
    device float* kstate = kv_state;
    device float* sstate = sc_state;
    if (P.use_rows) {
        RowDesc R = rows[out_idx];
        // Compressor descriptor reuses fields: pos=lane start, r=local output,
        // win_buf_base=lane row base in kv_raw.
        start_pos = R.pos;
        local_out = R.r;
        row_base = R.win_buf_base;
        if (R.lane != 0u) { kstate = kv_state1; sstate = sc_state1; }
    }
    uint p1_global = ((start_pos / 2u) + local_out) * 2u + 1u;
    uint p0_global = p1_global - 1u;

    float k0, s0, k1, s1;
    if (p0_global >= start_pos) {
        uint i0 = row_base + (p0_global - start_pos);
        k0 = kv_raw[ulong(i0) * 512u + d];
        s0 = gate_raw[ulong(i0) * 512u + d];
    } else {
        k0 = kstate[d];
        s0 = sstate[d];
    }
    uint i1 = row_base + (p1_global - start_pos);
    k1 = kv_raw[ulong(i1) * 512u + d];
    s1 = gate_raw[ulong(i1) * 512u + d];

    float smax = max(s0, s1);
    float e0 = exp(s0 - smax), e1 = exp(s1 - smax);
    float pooled = (k0 * e0 + k1 * e1) / (e0 + e1);
    float pb = float(bfloat(pooled));

    // RMSNorm across 512 threads? Use 256 threads (2 elems/thread) or 512 threads (16 simdgroups)!
    threadgroup float s_buf[16];
    float sg_sq = simd_sum(pb * pb);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 16u; ++i) tot += s_buf[i];
        s_buf[0] = rsqrt(tot / 512.0f + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    latent_out[ulong(out_idx) * 512u + d] = bfloat(float(norm_w[d]) * (pb * s_buf[0]));
}

kernel void compressor_r2_save_tail(
    device const float* kv_raw   [[buffer(0)]],
    device const float* gate_raw [[buffer(1)]],
    device float*       kv_state [[buffer(2)]],
    device float*       sc_state [[buffer(3)]],
    constant uint&      src_idx  [[buffer(4)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= 512u) return;
    kv_state[d] = kv_raw[ulong(src_idx) * 512u + d];
    sc_state[d] = gate_raw[ulong(src_idx) * 512u + d];
}

// Indexer score: index_score[m, t] = sum_h relu(dot(Q[m, h], K[t])) * weights[m, h]
kernel void indexer_scores(
    device const bfloat* Q       [[buffer(0)]], // [M, 32, 128]
    device const bfloat* K       [[buffer(1)]], // [comp_len, 128]
    device const bfloat* weights [[buffer(2)]], // [M, 32]
    device float*        scores  [[buffer(3)]], // [M, comp_len]
    constant IndexerParams& P    [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // (t_group, m)
) {
    uint t = tg.x * 4u + sg;
    uint m = tg.y;
    if (m >= P.M || t >= P.comp_len) return;
    uint cur_pos = P.start_pos + m;
    uint visible = (cur_pos + 1u) / P.ratio;
    if (t >= visible) {
        if (lane == 0u) scores[ulong(m) * P.comp_len + t] = -1e30f;
        return;
    }
    // Load K[t, lane*4 .. lane*4+3]
    float4 kv = float4(*reinterpret_cast<device const bfloat4*>(K + ulong(t) * 128u + lane * 4u));
    float total = 0.0f;
    for (uint h = 0; h < 32u; ++h) {
        float4 qv = float4(*reinterpret_cast<device const bfloat4*>(Q + (ulong(m) * 32u + h) * 128u + lane * 4u));
        float d = simd_sum(dot(qv, kv));
        if (d > 0.0f) total += d * (float(weights[m * 32u + h]) * P.weight_scale);
    }
    if (lane == 0u) scores[ulong(m) * P.comp_len + t] = total;
}

// Indexer top-k selection (1 TG of 256 threads per query m; supports comp_len up to 131k cleanly)
// Note: when comp_len <= 512 (typical <1K tokens), just emit all visible indices directly!
kernel void indexer_select_topk(
    device const float* scores   [[buffer(0)]], // [M, comp_len]
    device int*         out_idx  [[buffer(1)]], // [M, topk]
    constant IndexerParams& P    [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    uint cur_pos = P.start_pos + m;
    uint visible = (cur_pos + 1u) / P.ratio;
    device int* dst = out_idx + ulong(m) * P.topk;
    if (P.comp_len <= P.topk) {
        for (uint t = tid; t < P.topk; t += 256u) {
            dst[t] = (t < visible) ? int(t) : -1;
        }
        return;
    }
    // For larger comp_len > topk: thread 0 / parallel threshold selection (exact top-k via partial heap)
    // Simple exact parallel selection: find top-k in chunks, works cleanly for up to 131k!
    if (tid == 0u) {
        device const float* sc = scores + ulong(m) * P.comp_len;
        // Maintain min-heap of size topk (<=512) in local array
        float heap_v[512];
        int   heap_i[512];
        uint k = min(P.topk, visible);
        for (uint i = 0; i < k; ++i) { heap_v[i] = sc[i]; heap_i[i] = int(i); }
        // Build min-heap
        for (int i = int(k / 2u) - 1; i >= 0; --i) {
            uint p = uint(i);
            while (true) {
                uint l = 2u * p + 1u, r = l + 1u, sm = p;
                if (l < k && heap_v[l] < heap_v[sm]) sm = l;
                if (r < k && heap_v[r] < heap_v[sm]) sm = r;
                if (sm == p) break;
                float tv = heap_v[p]; heap_v[p] = heap_v[sm]; heap_v[sm] = tv;
                int ti = heap_i[p]; heap_i[p] = heap_i[sm]; heap_i[sm] = ti;
                p = sm;
            }
        }
        for (uint i = k; i < visible; ++i) {
            float v = sc[i];
            if (v > heap_v[0]) {
                heap_v[0] = v; heap_i[0] = int(i);
                uint p = 0;
                while (true) {
                    uint l = 2u * p + 1u, r = l + 1u, sm = p;
                    if (l < k && heap_v[l] < heap_v[sm]) sm = l;
                    if (r < k && heap_v[r] < heap_v[sm]) sm = r;
                    if (sm == p) break;
                    float tv = heap_v[p]; heap_v[p] = heap_v[sm]; heap_v[sm] = tv;
                    int ti = heap_i[p]; heap_i[p] = heap_i[sm]; heap_i[sm] = ti;
                    p = sm;
                }
            }
        }
        for (uint i = 0; i < k; ++i) dst[i] = heap_i[i];
        for (uint i = k; i < P.topk; ++i) dst[i] = -1;
    }
}

// ============================================================================
// 9. Engram Gate & Residual Add (layers 1 & 14)
//    kv = wkv(engram_rows): [M, 5*5120] -> key[M, 4, 5120], value[M, 5120]
// ============================================================================
kernel void engram_gate_add(
    device bfloat*       H        [[buffer(0)]], // [M, 4, 5120] in-place update!
    device const bfloat* kv       [[buffer(1)]], // [M, 5*5120]
    device const bfloat* q_weight [[buffer(2)]], // [4, 5120]
    device const bfloat* k_weight [[buffer(3)]], // [4, 5120]
    constant EngramParams& P      [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]    // (hc_copy 0..3, m 0..M-1)
) {
    uint c = tg.x, m = tg.y;
    if (c >= P.hc || m >= P.M) return;
    const uint D = P.D;
    device bfloat* hp = H + (ulong(m) * P.hc + c) * D;
    device const bfloat* kp = kv + (ulong(m) * (P.hc + 1u) + c) * D;
    device const bfloat* vp = kv + (ulong(m) * (P.hc + 1u) + P.hc) * D;
    device const bfloat* qw = q_weight + ulong(c) * D;
    device const bfloat* kw = k_weight + ulong(c) * D;

    float sq_h = 0.0f, sq_k = 0.0f, dot_hk = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float hv = float(hp[d]);
        float kv_v = float(kp[d]);
        sq_h += hv * hv;
        sq_k += kv_v * kv_v;
        dot_hk += hv * (float(qw[d]) * float(kw[d])) * kv_v;
    }
    threadgroup float s_h[8], s_k[8], s_d[8];
    uint sg = tid >> 5, lane = tid & 31u;
    float sh = simd_sum(sq_h), sk = simd_sum(sq_k), sd = simd_sum(dot_hk);
    if (lane == 0u) { s_h[sg] = sh; s_k[sg] = sk; s_d[sg] = sd; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0, tk = 0, td = 0;
        for (uint i = 0; i < 8u; ++i) { th += s_h[i]; tk += s_k[i]; td += s_d[i]; }
        float rstd = rsqrt(th / float(D) + P.eps) * rsqrt(tk / float(D) + P.eps);
        float dot = td * rstd * rsqrt(float(D));
        float mag = sqrt(max(abs(dot), P.clamp_val));
        float sgn_sqrt = (dot < 0.0f) ? -mag : mag;
        s_h[0] = 1.0f / (1.0f + exp(-sgn_sqrt));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = s_h[0];
    for (uint d = tid; d < D; d += 256u) {
        hp[d] = bfloat(float(hp[d]) + gate * float(vp[d]));
    }
}

// ============================================================================
// 10. MoE Router Gate + Top-6 (sqrtsoftplus + bias + norm * 1.5) — 100% GPU!
// ============================================================================
kernel void moe_gate_topk(
    device const bfloat* X        [[buffer(0)]], // [M, 5120]
    device const bfloat* W        [[buffer(1)]], // [E, 5120] (E=384 or 128)
    device const float*  bias     [[buffer(2)]], // [E]
    device uint*         pair_tok [[buffer(3)]], // [M * topk]
    device uint*         pair_exp [[buffer(4)]], // [M * topk]
    device float*        pair_w   [[buffer(5)]], // [M * topk]
    constant MoeGateParams& P     [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],    // 256 threads (8 simdgroups)
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    threadgroup float scores[384];
    threadgroup float biased[384];
    device const bfloat* xp = X + ulong(m) * P.K;
    uint sg = tid >> 5, lane = tid & 31u;

    for (uint e = sg; e < P.E; e += 8u) {
        device const bfloat* wp = W + ulong(e) * P.K;
        float acc = 0.0f;
        for (uint k = lane * 4u; k < P.K; k += 128u) {
            float4 xv = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
            float4 wv = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
            acc += dot(xv, wv);
        }
        float logit = simd_sum(acc);
        if (lane == 0u) {
            // softplus(x) = log(1 + exp(x)) stably
            float sp = (logit > 20.0f) ? logit : log(1.0f + exp(logit));
            float sc = sqrt(max(sp, 0.0f));
            scores[e] = sc;
            biased[e] = sc + bias[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint top_e[8];
        float top_s[8];
        for (uint k = 0; k < P.topk; ++k) {
            float best_b = -1e30f;
            uint best_e = 0u;
            for (uint e = 0; e < P.E; ++e) {
                if (biased[e] > best_b) {
                    best_b = biased[e];
                    best_e = e;
                }
            }
            top_e[k] = best_e;
            top_s[k] = scores[best_e];
            biased[best_e] = -1e30f;
        }
        float denom = 1e-20f;
        for (uint k = 0; k < P.topk; ++k) denom += top_s[k];
        for (uint k = 0; k < P.topk; ++k) {
            uint pid = m * P.topk + k;
            pair_tok[pid] = m;
            pair_exp[pid] = top_e[k];
            pair_w[pid]   = (top_s[k] / denom) * P.route_scale;
        }
    }
}

// ============================================================================
// 11. MXFP4 Fused MoE W13+SwiGLU (712 GB/s!) + W2 + Shared Expert Add
// ============================================================================
inline float dot8_fp4(uchar4 packed, float4 xlo, float4 xhi) {
    half4 w0 = half4(FP4_PAIR_LUT[packed.x], FP4_PAIR_LUT[packed.y]);
    half4 w1 = half4(FP4_PAIR_LUT[packed.z], FP4_PAIR_LUT[packed.w]);
    return float(dot(half4(xlo), w0)) + float(dot(half4(xhi), w1));
}

kernel void mxfp4_moe_w13_swiglu(
    device const bfloat* X        [[buffer(0)]], // [M, 5120]
    device const uchar*  W1       [[buffer(1)]], // [E, 2304, 2560]
    device const uchar*  S1       [[buffer(2)]], // [E, 2304, 160]
    device const uchar*  W3       [[buffer(3)]], // [E, 2304, 2560]
    device const uchar*  S3       [[buffer(4)]], // [E, 2304, 160]
    device const uint*   pair_tok [[buffer(5)]],
    device const uint*   pair_exp [[buffer(6)]],
    device const float*  pair_w   [[buffer(7)]],
    device bfloat*       Out      [[buffer(8)]], // [num_pairs, 2304]
    constant MoeParams&  P        [[buffer(9)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint pair_id = tg.y;
    if (pair_id >= P.num_pairs) return;
    const uint row_base = tg.x * 8u + sg * 2u;
    if (row_base >= P.N) return;
    const uint tok = pair_tok[pair_id];
    const uint exp_id = pair_exp[pair_id];
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> (5u+scale_shift);
    const ulong exp_w_off = ulong(exp_id) * ulong(P.N) * K_half;
    const ulong exp_s_off = ulong(exp_id) * ulong(P.N) * K_blocks;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);

    device const uchar* w1_0 = W1 + exp_w_off + ulong(r0) * K_half;
    device const uchar* w1_1 = W1 + exp_w_off + ulong(r1) * K_half;
    device const uchar* s1_0 = S1 + exp_s_off + ulong(r0) * K_blocks;
    device const uchar* s1_1 = S1 + exp_s_off + ulong(r1) * K_blocks;
    device const uchar* w3_0 = W3 + exp_w_off + ulong(r0) * K_half;
    device const uchar* w3_1 = W3 + exp_w_off + ulong(r1) * K_half;
    device const uchar* s3_0 = S3 + exp_s_off + ulong(r0) * K_blocks;
    device const uchar* s3_1 = S3 + exp_s_off + ulong(r1) * K_blocks;
    device const bfloat* xp = X + ulong(tok) * K;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    const uint lane_k_off = tid * 8u, lane_b_off = tid * 4u, lane_sb = tid >> 2;
    for (uint k_base = 0; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off;
        uint kb = (k_base >> 1) + lane_b_off;
        uint sb = (k_base >> 5) + lane_sb;
        float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
        float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(xp + k + 4u));
        g0 += dot8_fp4(*reinterpret_cast<device const uchar4*>(w1_0 + kb), xlo, xhi) * decode_e8m0(scale_code(s1_0,sb,(P.topk==3u?111u:112u)));
        g1 += dot8_fp4(*reinterpret_cast<device const uchar4*>(w1_1 + kb), xlo, xhi) * decode_e8m0(scale_code(s1_1,sb,(P.topk==3u?111u:112u)));
        u0 += dot8_fp4(*reinterpret_cast<device const uchar4*>(w3_0 + kb), xlo, xhi) * decode_e8m0(scale_code(s3_0,sb,(P.topk==3u?111u:112u)));
        u1 += dot8_fp4(*reinterpret_cast<device const uchar4*>(w3_1 + kb), xlo, xhi) * decode_e8m0(scale_code(s3_1,sb,(P.topk==3u?111u:112u)));
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (tid == 0u) {
        float rw = pair_w[pair_id], lim = P.swiglu_limit;
        if (lim > 0.0f) {
            g0 = min(g0, lim); u0 = clamp(u0, -lim, lim);
            g1 = min(g1, lim); u1 = clamp(u1, -lim, lim);
        }
        Out[ulong(pair_id) * P.N + r0] = bfloat((g0 / (1.0f + exp(-g0))) * u0 * rw);
        if (row_base + 1u < P.N) Out[ulong(pair_id) * P.N + r1] = bfloat((g1 / (1.0f + exp(-g1))) * u1 * rw);
    }
}

// Fused MXFP4 W2 across all topk active experts per token + add shared expert output!
// Grid: (ceil(5120 / 8), M, 1) — zero atomics! Each TG sums all topk=6 experts for its 8 output rows!
kernel void mxfp4_moe_w2_reduce_add_shared(
    device const bfloat* mid_in   [[buffer(0)]], // [M * topk, 2304]
    device const uchar*  W2       [[buffer(1)]], // [E, 5120, 1152]
    device const uchar*  S2       [[buffer(2)]], // [E, 5120, 72]
    device const uint*   pair_exp [[buffer(3)]], // [M * topk]
    device const bfloat* shared_y [[buffer(4)]], // [M, 5120]
    device bfloat*       Y        [[buffer(5)]], // [M, 5120]
    constant MoeParams&  P        [[buffer(6)]], // M, N=5120, K=2304, topk=6
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint m = tg.y;
    const uint row_base = tg.x * 8u + sg * 2u;
    if (m >= P.M || row_base >= P.N) return;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> (5u+scale_shift);
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);

    float acc0 = 0.0f, acc1 = 0.0f;
    const uint lane_k_off = tid * 8u, lane_b_off = tid * 4u, lane_sb = tid >> 2;

    for (uint tk = 0; tk < P.topk; ++tk) {
        uint pid = m * P.topk + tk;
        uint exp_id = pair_exp[pid];
        const ulong ew = ulong(exp_id) * ulong(P.N) * K_half;
        const ulong es = ulong(exp_id) * ulong(P.N) * K_blocks;
        device const uchar* w0 = W2 + ew + ulong(r0) * K_half;
        device const uchar* w1 = W2 + ew + ulong(r1) * K_half;
        device const uchar* s0 = S2 + es + ulong(r0) * K_blocks;
        device const uchar* s1 = S2 + es + ulong(r1) * K_blocks;
        device const bfloat* xp = mid_in + ulong(pid) * K;

        for (uint k_base = 0; k_base < K; k_base += 256u) {
            uint k = k_base + lane_k_off;
            uint kb = (k_base >> 1) + lane_b_off;
            uint sb = (k_base >> 5) + lane_sb;
            float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
            float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(xp + k + 4u));
            acc0 += dot8_fp4(*reinterpret_cast<device const uchar4*>(w0 + kb), xlo, xhi) * decode_e8m0(scale_code(s0,sb,112u));
            acc1 += dot8_fp4(*reinterpret_cast<device const uchar4*>(w1 + kb), xlo, xhi) * decode_e8m0(scale_code(s1,sb,112u));
        }
    }
    float y0 = simd_sum(acc0);
    float y1 = simd_sum(acc1);
    if (tid == 0u) {
        Y[ulong(m) * P.N + r0] = bfloat(y0 + float(shared_y[ulong(m) * P.N + r0]));
        if (row_base + 1u < P.N)
            Y[ulong(m) * P.N + r1] = bfloat(y1 + float(shared_y[ulong(m) * P.N + r1]));
    }
}

// Fused FP8 Shared Expert W1+W3+SwiGLU(clamp)
kernel void shared_fp8_w13_swiglu(
    device const bfloat* X  [[buffer(0)]], // [M, 5120]
    device const uchar*  W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*  W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device bfloat*       Out [[buffer(5)]], // [M, 2304]
    constant MoeParams&  P  [[buffer(6)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint m = tg.y;
    uint row_base = tg.x * 8u + sg * 2u;
    if (m >= P.M || row_base >= P.N) return;
    const uint K = P.K, K_blocks = K >> 5;
    uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const uchar* s1_p = S1 + (r0 >> 5) * K_blocks;
    device const uchar* s3_p = S3 + (r0 >> 5) * K_blocks;
    device const uchar* w1_0 = W1 + ulong(r0) * K;
    device const uchar* w1_1 = W1 + ulong(r1) * K;
    device const uchar* w3_0 = W3 + ulong(r0) * K;
    device const uchar* w3_1 = W3 + ulong(r1) * K;
    device const bfloat* xp = X + ulong(m) * K;

    float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
    const uint lane_k_off = tid * 8u, lane_sb = tid >> 2;
    for (uint k_base = 0; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off;
        uint sb = (k_base >> 5) + lane_sb;
        float sc1 = decode_e8m0(s1_p[sb]);
        float sc3 = decode_e8m0(s3_p[sb]);
        float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
        float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(xp + k + 4u));

        uchar4 a10 = *reinterpret_cast<device const uchar4*>(w1_0 + k);
        uchar4 b10 = *reinterpret_cast<device const uchar4*>(w1_0 + k + 4u);
        uchar4 a11 = *reinterpret_cast<device const uchar4*>(w1_1 + k);
        uchar4 b11 = *reinterpret_cast<device const uchar4*>(w1_1 + k + 4u);
        g0 += (dot(xlo, float4(FP8_LUT[a10.x], FP8_LUT[a10.y], FP8_LUT[a10.z], FP8_LUT[a10.w]))
             + dot(xhi, float4(FP8_LUT[b10.x], FP8_LUT[b10.y], FP8_LUT[b10.z], FP8_LUT[b10.w]))) * sc1;
        g1 += (dot(xlo, float4(FP8_LUT[a11.x], FP8_LUT[a11.y], FP8_LUT[a11.z], FP8_LUT[a11.w]))
             + dot(xhi, float4(FP8_LUT[b11.x], FP8_LUT[b11.y], FP8_LUT[b11.z], FP8_LUT[b11.w]))) * sc1;

        uchar4 a30 = *reinterpret_cast<device const uchar4*>(w3_0 + k);
        uchar4 b30 = *reinterpret_cast<device const uchar4*>(w3_0 + k + 4u);
        uchar4 a31 = *reinterpret_cast<device const uchar4*>(w3_1 + k);
        uchar4 b31 = *reinterpret_cast<device const uchar4*>(w3_1 + k + 4u);
        u0 += (dot(xlo, float4(FP8_LUT[a30.x], FP8_LUT[a30.y], FP8_LUT[a30.z], FP8_LUT[a30.w]))
             + dot(xhi, float4(FP8_LUT[b30.x], FP8_LUT[b30.y], FP8_LUT[b30.z], FP8_LUT[b30.w]))) * sc3;
        u1 += (dot(xlo, float4(FP8_LUT[a31.x], FP8_LUT[a31.y], FP8_LUT[a31.z], FP8_LUT[a31.w]))
             + dot(xhi, float4(FP8_LUT[b31.x], FP8_LUT[b31.y], FP8_LUT[b31.z], FP8_LUT[b31.w]))) * sc3;
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (tid == 0u) {
        float lim = P.swiglu_limit;
        if (lim > 0.0f) {
            g0 = min(g0, lim); u0 = clamp(u0, -lim, lim);
            g1 = min(g1, lim); u1 = clamp(u1, -lim, lim);
        }
        Out[ulong(m) * P.N + r0] = bfloat((g0 / (1.0f + exp(-g0))) * u0);
        if (row_base + 1u < P.N) Out[ulong(m) * P.N + r1] = bfloat((g1 / (1.0f + exp(-g1))) * u1);
    }
}

// ============================================================================
// 12. GPU Argmax over Logits [M, 129280]
// ============================================================================
kernel void logits_argmax(
    device const float* logits [[buffer(0)]], // [M, V]
    device int*         out_id [[buffer(1)]], // [M]
    constant GemmParams& P     [[buffer(2)]], // M, N=V
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    device const float* lp = logits + ulong(m) * P.N;
    float best_v = -1e30f;
    uint best_i = 0u;
    for (uint i = tid; i < P.N; i += 256u) {
        float v = lp[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    threadgroup float sv[256];
    threadgroup uint  si[256];
    sv[tid] = best_v; si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_id[m] = int(si[0]);
}

// ============================================================================
// 13. PARALLELIZED HIGH-OCCUPANCY KERNELS (80-core M3 Ultra saturation!)
// ============================================================================

// A. Parallel HC mixes: Step 1 computes inv_rms [M] + 24 dot products across 24*4=96 TGs!
//    Grid: (24, M, 1), TG: (256, 1, 1) -> 24 TGs at M=1, 120 TGs at M=5!
//    Even better: split K=20480 across 4 K-splits? Actually 24 TGs x 256 threads reading 20480 floats = 80 KB/TG -> ~15 us!
kernel void hc_rms_only(
    device const bfloat* X       [[buffer(0)]], // [M, 20480]
    device float*        inv_rms [[buffer(1)]], // [M]
    constant HcParams&   P       [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint HD = P.hc * P.D;
    device const bfloat* xp = X + ulong(m) * HD;
    float sum_sq = 0.0f;
    for (uint i = tid * 4u; i < HD; i += 1024u) {
        float4 v = float4(*reinterpret_cast<device const bfloat4*>(xp + i));
        sum_sq += dot(v, v);
    }
    threadgroup float s_buf[8];
    float sg_s = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        inv_rms[m] = rsqrt(tot / float(HD) + P.norm_eps);
    }
}

// Grid: (24, M, 1), TG: (256, 1, 1) -> each TG computes 1 of the 24 dot products!
kernel void hc_mixes_dots_parallel(
    device const bfloat* X       [[buffer(0)]], // [M, 20480]
    device const float*  hc_fn   [[buffer(1)]], // [24, 20480]
    device const float*  inv_rms [[buffer(2)]], // [M]
    device float*        mixes   [[buffer(3)]], // [M, 24]
    constant HcParams&   P       [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]   // (row 0..23, m 0..M-1)
) {
    uint r = tg.x, m = tg.y;
    if (r >= 24u || m >= P.M) return;
    const uint HD = P.hc * P.D;
    device const bfloat* xp = X + ulong(m) * HD;
    device const float*  wp = hc_fn + ulong(r) * HD;
    float acc = 0.0f;
    for (uint i = tid * 4u; i < HD; i += 1024u) {
        float4 xv = float4(*reinterpret_cast<device const bfloat4*>(xp + i));
        float4 wv = *reinterpret_cast<device const float4*>(wp + i);
        acc += dot(xv, wv);
    }
    threadgroup float s_buf[8];
    float sg_s = simd_sum(acc);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += s_buf[i];
        mixes[m * 24u + r] = tot * inv_rms[m];
    }
}

// Tiny Sinkhorn finish: 1 thread per token (M threads total!)
kernel void hc_sinkhorn_finish(
    device const float* mixes    [[buffer(0)]], // [M, 24]
    device const float* hc_scale [[buffer(1)]], // [3]
    device const float* hc_base  [[buffer(2)]], // [24]
    device float*       out_pre  [[buffer(3)]], // [M, 4]
    device float*       out_post [[buffer(4)]], // [M, 4]
    device float*       out_comb [[buffer(5)]], // [M, 16]
    constant HcParams&  P        [[buffer(6)]],
    uint m [[thread_position_in_grid]]
) {
    if (m >= P.M) return;
    device const float* mx = mixes + m * 24u;
    float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2], eps = P.hc_eps;
    for (uint j = 0; j < 4u; ++j) {
        out_pre[m * 4u + j]  = (1.0f / (1.0f + exp(-(mx[j] * s0 + hc_base[j])))) + eps;
        out_post[m * 4u + j] = 2.0f / (1.0f + exp(-(mx[4u + j] * s1 + hc_base[4u + j])));
    }
    float C[4][4];
    for (uint j = 0; j < 4u; ++j) {
        float rmax = -1e30f;
        for (uint k = 0; k < 4u; ++k) {
            C[j][k] = mx[8u + j * 4u + k] * s2 + hc_base[8u + j * 4u + k];
            rmax = max(rmax, C[j][k]);
        }
        float rsum = 0.0f;
        for (uint k = 0; k < 4u; ++k) { C[j][k] = exp(C[j][k] - rmax); rsum += C[j][k]; }
        for (uint k = 0; k < 4u; ++k) { C[j][k] = C[j][k] / rsum + eps; }
    }
    for (uint k = 0; k < 4u; ++k) {
        float csum = C[0][k] + C[1][k] + C[2][k] + C[3][k] + eps;
        for (uint j = 0; j < 4u; ++j) C[j][k] /= csum;
    }
    for (uint it = 1; it < P.sinkhorn_iters; ++it) {
        for (uint j = 0; j < 4u; ++j) {
            float rsum = C[j][0] + C[j][1] + C[j][2] + C[j][3] + eps;
            for (uint k = 0; k < 4u; ++k) C[j][k] /= rsum;
        }
        for (uint k = 0; k < 4u; ++k) {
            float csum = C[0][k] + C[1][k] + C[2][k] + C[3][k] + eps;
            for (uint j = 0; j < 4u; ++j) C[j][k] /= csum;
        }
    }
    for (uint j = 0; j < 4u; ++j)
        for (uint k = 0; k < 4u; ++k)
            out_comb[m * 16u + j * 4u + k] = C[j][k];
}

// B. Parallel MoE Gate: Step 1 computes all 384 expert scores across 96 TGs (4 experts/TG)!
kernel void moe_gate_scores_parallel(
    device const bfloat* X      [[buffer(0)]], // [M, 5120]
    device const bfloat* W      [[buffer(1)]], // [E, 5120]
    device float*        scores [[buffer(2)]], // [M, E]
    constant MoeGateParams& P   [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // (e_group 0..95, m)
) {
    uint e = tg.x * 4u + sg;
    uint m = tg.y;
    if (e >= P.E || m >= P.M) return;
    device const bfloat* xp = X + ulong(m) * P.K;
    device const bfloat* wp = W + ulong(e) * P.K;
    float acc = 0.0f;
    for (uint k = lane * 8u; k < P.K; k += 256u) {
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + k + 4u));
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        acc += dot(x0, w0) + dot(x1, w1);
    }
    float logit = simd_sum(acc);
    if (lane == 0u) {
        float sp = (logit > 20.0f) ? logit : log(1.0f + exp(logit));
        scores[ulong(m) * P.E + e] = sqrt(max(sp, 0.0f));
    }
}

// Step 2: Tiny top-6 selection over 384 floats (1 TG per token, 32 threads)
kernel void moe_gate_select_topk(
    device const float* scores   [[buffer(0)]], // [M, E]
    device const float* bias     [[buffer(1)]], // [E]
    device uint*        pair_tok [[buffer(2)]],
    device uint*        pair_exp [[buffer(3)]],
    device float*       pair_w   [[buffer(4)]],
    constant MoeGateParams& P    [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    device const float* sc = scores + ulong(m) * P.E;
    threadgroup float b_arr[384];
    for (uint e = lane; e < P.E; e += 32u) b_arr[e] = sc[e] + bias[e];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint top_e[8];
    float top_s[8];
    for (uint k = 0; k < P.topk; ++k) {
        float best_b = -1e30f;
        uint best_e = 0u;
        for (uint e = lane; e < P.E; e += 32u) {
            float v = b_arr[e];
            if (v > best_b) { best_b = v; best_e = e; }
        }
        // SIMD max reduction across 32 lanes
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ob = simd_shuffle_down(best_b, off);
            uint  oe = simd_shuffle_down(best_e, off);
            if (ob > best_b || (ob == best_b && oe < best_e)) { best_b = ob; best_e = oe; }
        }
        best_e = simd_broadcast(best_e, 0u);
        if (lane == 0u) {
            top_e[k] = best_e;
            top_s[k] = sc[best_e];
            b_arr[best_e] = -1e30f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        float denom = 1e-20f;
        for (uint k = 0; k < P.topk; ++k) denom += top_s[k];
        for (uint k = 0; k < P.topk; ++k) {
            uint pid = m * P.topk + k;
            pair_tok[pid] = m;
            pair_exp[pid] = top_e[k];
            pair_w[pid]   = (top_s[k] / denom) * P.route_scale;
        }
    }
}

// C. Multi-token register-blocked wo_a (reads wo_a ONCE across all M tokens!)
template <uint M_STATIC>
inline void wo_a_fp8_multi_impl(
    device const bfloat* O, device const uchar* W, device const uchar* S,
    device bfloat* Y, constant GroupParams& P,
    uint tid, uint sg, uint2 tg
) {
    const uint g = tg.y;
    const uint r_base = tg.x * 8u + sg * 2u;
    if (g >= P.G || r_base >= P.R) return;
    const uint D = P.D, D_blocks = D >> 5;
    const uint row_global = g * P.R + r_base;
    device const uchar* s_ptr = S + (row_global >> 5) * D_blocks;
    device const uchar* w0 = W + ulong(row_global) * D;
    device const uchar* w1 = W + ulong(row_global + 1u) * D;

    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint lane_k_off = tid * 8u, lane_sb = tid >> 2;
    for (uint k_base = 0; k_base < D; k_base += 256u) {
        uint k = k_base + lane_k_off;
        float sc = decode_e8m0(s_ptr[(k_base >> 5) + lane_sb]);
        uchar4 a0 = *reinterpret_cast<device const uchar4*>(w0 + k);
        uchar4 b0 = *reinterpret_cast<device const uchar4*>(w0 + k + 4u);
        uchar4 a1 = *reinterpret_cast<device const uchar4*>(w1 + k);
        uchar4 b1 = *reinterpret_cast<device const uchar4*>(w1 + k + 4u);
        float4 wf0_lo = float4(FP8_LUT[a0.x], FP8_LUT[a0.y], FP8_LUT[a0.z], FP8_LUT[a0.w]) * sc;
        float4 wf0_hi = float4(FP8_LUT[b0.x], FP8_LUT[b0.y], FP8_LUT[b0.z], FP8_LUT[b0.w]) * sc;
        float4 wf1_lo = float4(FP8_LUT[a1.x], FP8_LUT[a1.y], FP8_LUT[a1.z], FP8_LUT[a1.w]) * sc;
        float4 wf1_hi = float4(FP8_LUT[b1.x], FP8_LUT[b1.y], FP8_LUT[b1.z], FP8_LUT[b1.w]) * sc;
        #pragma unroll
        for (uint m = 0; m < M_STATIC; ++m) {
            ulong o_off = (ulong(m) * P.G + g) * D + k;
            float4 fxlo = float4(*reinterpret_cast<device const bfloat4*>(O + o_off));
            float4 fxhi = float4(*reinterpret_cast<device const bfloat4*>(O + o_off + 4u));
            acc0[m] += dot(fxlo, wf0_lo) + dot(fxhi, wf0_hi);
            acc1[m] += dot(fxlo, wf1_lo) + dot(fxhi, wf1_hi);
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) {
        float s0 = simd_sum(acc0[m]), s1 = simd_sum(acc1[m]);
        if (tid == 0u) {
            ulong y_off = (ulong(m) * P.G + g) * P.R + r_base;
            Y[y_off] = bfloat(s0);
            Y[y_off + 1u] = bfloat(s1);
        }
    }
}

kernel void wo_a_fp8_m1(device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GroupParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    wo_a_fp8_multi_impl<1>(O, W, S, Y, P, tid, sg, tg);
}
kernel void wo_a_fp8_m5(device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GroupParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    wo_a_fp8_multi_impl<5>(O, W, S, Y, P, tid, sg, tg);
}

// D. Multi-token register-blocked Shared Expert FP8 W13+SwiGLU (reads W1/W3 ONCE across all M tokens!)
template <uint M_STATIC>
inline void shared_fp8_w13_multi_impl(
    device const bfloat* X, device const uchar* W1, device const uchar* S1,
    device const uchar* W3, device const uchar* S3, device bfloat* Out,
    constant MoeParams& P, uint tid, uint sg, uint tg
) {
    uint row_base = tg * 8u + sg * 2u;
    if (row_base >= P.N) return;
    const uint K = P.K, K_blocks = K >> 5;
    uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const uchar* s1_p = S1 + (r0 >> 5) * K_blocks;
    device const uchar* s3_p = S3 + (r0 >> 5) * K_blocks;
    device const uchar* w1_0 = W1 + ulong(r0) * K;
    device const uchar* w1_1 = W1 + ulong(r1) * K;
    device const uchar* w3_0 = W3 + ulong(r0) * K;
    device const uchar* w3_1 = W3 + ulong(r1) * K;

    float g0[M_STATIC], g1[M_STATIC], u0[M_STATIC], u1[M_STATIC];
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) { g0[m] = 0; g1[m] = 0; u0[m] = 0; u1[m] = 0; }

    const uint lane_k_off = tid * 8u, lane_sb = tid >> 2;
    for (uint k_base = 0; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off;
        uint sb = (k_base >> 5) + lane_sb;
        float sc1 = decode_e8m0(s1_p[sb]), sc3 = decode_e8m0(s3_p[sb]);

        uchar4 a10 = *reinterpret_cast<device const uchar4*>(w1_0 + k);
        uchar4 b10 = *reinterpret_cast<device const uchar4*>(w1_0 + k + 4u);
        uchar4 a11 = *reinterpret_cast<device const uchar4*>(w1_1 + k);
        uchar4 b11 = *reinterpret_cast<device const uchar4*>(w1_1 + k + 4u);
        float4 w10_lo = float4(FP8_LUT[a10.x], FP8_LUT[a10.y], FP8_LUT[a10.z], FP8_LUT[a10.w]) * sc1;
        float4 w10_hi = float4(FP8_LUT[b10.x], FP8_LUT[b10.y], FP8_LUT[b10.z], FP8_LUT[b10.w]) * sc1;
        float4 w11_lo = float4(FP8_LUT[a11.x], FP8_LUT[a11.y], FP8_LUT[a11.z], FP8_LUT[a11.w]) * sc1;
        float4 w11_hi = float4(FP8_LUT[b11.x], FP8_LUT[b11.y], FP8_LUT[b11.z], FP8_LUT[b11.w]) * sc1;

        uchar4 a30 = *reinterpret_cast<device const uchar4*>(w3_0 + k);
        uchar4 b30 = *reinterpret_cast<device const uchar4*>(w3_0 + k + 4u);
        uchar4 a31 = *reinterpret_cast<device const uchar4*>(w3_1 + k);
        uchar4 b31 = *reinterpret_cast<device const uchar4*>(w3_1 + k + 4u);
        float4 w30_lo = float4(FP8_LUT[a30.x], FP8_LUT[a30.y], FP8_LUT[a30.z], FP8_LUT[a30.w]) * sc3;
        float4 w30_hi = float4(FP8_LUT[b30.x], FP8_LUT[b30.y], FP8_LUT[b30.z], FP8_LUT[b30.w]) * sc3;
        float4 w31_lo = float4(FP8_LUT[a31.x], FP8_LUT[a31.y], FP8_LUT[a31.z], FP8_LUT[a31.w]) * sc3;
        float4 w31_hi = float4(FP8_LUT[b31.x], FP8_LUT[b31.y], FP8_LUT[b31.z], FP8_LUT[b31.w]) * sc3;

        #pragma unroll
        for (uint m = 0; m < M_STATIC; ++m) {
            float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
            float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u));
            g0[m] += dot(xlo, w10_lo) + dot(xhi, w10_hi);
            g1[m] += dot(xlo, w11_lo) + dot(xhi, w11_hi);
            u0[m] += dot(xlo, w30_lo) + dot(xhi, w30_hi);
            u1[m] += dot(xlo, w31_lo) + dot(xhi, w31_hi);
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) {
        float sg0 = simd_sum(g0[m]), sg1 = simd_sum(g1[m]);
        float su0 = simd_sum(u0[m]), su1 = simd_sum(u1[m]);
        if (tid == 0u) {
            float lim = P.swiglu_limit;
            if (lim > 0.0f) {
                sg0 = min(sg0, lim); su0 = clamp(su0, -lim, lim);
                sg1 = min(sg1, lim); su1 = clamp(su1, -lim, lim);
            }
            Out[ulong(m) * P.N + r0] = bfloat((sg0 / (1.0f + exp(-sg0))) * su0);
            if (row_base + 1u < P.N) Out[ulong(m) * P.N + r1] = bfloat((sg1 / (1.0f + exp(-sg1))) * su1);
        }
    }
}

kernel void shared_fp8_w13_m1(device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device bfloat* Out [[buffer(5)]], constant MoeParams& P [[buffer(6)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    shared_fp8_w13_multi_impl<1>(X, W1, S1, W3, S3, Out, P, tid, sg, tg);
}
kernel void shared_fp8_w13_m5(device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device bfloat* Out [[buffer(5)]], constant MoeParams& P [[buffer(6)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    shared_fp8_w13_multi_impl<5>(X, W1, S1, W3, S3, Out, P, tid, sg, tg);
}

// Additional specialized multi-token kernels for M=2, 4, 6 (MTP verify widths!)
kernel void wo_a_fp8_m2(device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GroupParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    wo_a_fp8_multi_impl<2>(O, W, S, Y, P, tid, sg, tg);
}
kernel void wo_a_fp8_m4(device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GroupParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    wo_a_fp8_multi_impl<4>(O, W, S, Y, P, tid, sg, tg);
}
kernel void wo_a_fp8_m6(device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GroupParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    wo_a_fp8_multi_impl<6>(O, W, S, Y, P, tid, sg, tg);
}

kernel void shared_fp8_w13_m2(device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device bfloat* Out [[buffer(5)]], constant MoeParams& P [[buffer(6)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    shared_fp8_w13_multi_impl<2>(X, W1, S1, W3, S3, Out, P, tid, sg, tg);
}
kernel void shared_fp8_w13_m4(device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device bfloat* Out [[buffer(5)]], constant MoeParams& P [[buffer(6)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    shared_fp8_w13_multi_impl<4>(X, W1, S1, W3, S3, Out, P, tid, sg, tg);
}
kernel void shared_fp8_w13_m6(device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device bfloat* Out [[buffer(5)]], constant MoeParams& P [[buffer(6)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    shared_fp8_w13_multi_impl<6>(X, W1, S1, W3, S3, Out, P, tid, sg, tg);
}

// DSpark Attention: attends over window_kv[0..min(win, start_pos+1)-1] + block_kv[0..block_size-1] (bidirectional within block!)
kernel void dspark_attn(
    device const bfloat* Q        [[buffer(0)]], // [B=5, 64, 512]
    device const bfloat* win_kv   [[buffer(1)]], // [128, 512]
    device const bfloat* blk_kv   [[buffer(2)]], // [B=5, 512]
    device const float*  sink     [[buffer(3)]], // [64]
    device bfloat*       O        [[buffer(4)]], // [B=5, 64, 512]
    constant AttnParams& P        [[buffer(5)]], // M=5, H=64, D=512, win_size=128, start_pos=pos
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    uint h = tg.x * 4u + sg;
    uint m = tg.y;
    if (h >= P.H || m >= P.M) return;

    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    float qv[16], acc[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) { qv[i] = float(qp[i]) * P.scale; acc[i] = 0.0f; }

    float m_max = -1e30f, l_sum = 0.0f;
    uint n_win = min(P.win_size, P.start_pos + 1u);
    for (uint slot = 0; slot < n_win; ++slot) {
        device const bfloat* kp = win_kv + ulong(slot) * 512u + lane * 16u;
        float kv[16], dp = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) { kv[i] = float(kp[i]); dp += qv[i] * kv[i]; }
        float sc = simd_sum(dp), nm = max(m_max, sc);
        float al = exp(m_max - nm), p = exp(sc - nm);
        l_sum = l_sum * al + p;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) acc[i] = acc[i] * al + p * kv[i];
        m_max = nm;
    }
    for (uint b = 0; b < P.M; ++b) {
        device const bfloat* kp = blk_kv + ulong(b) * 512u + lane * 16u;
        float kv[16], dp = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) { kv[i] = float(kp[i]); dp += qv[i] * kv[i]; }
        float sc = simd_sum(dp), nm = max(m_max, sc);
        float al = exp(m_max - nm), p = exp(sc - nm);
        l_sum = l_sum * al + p;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) acc[i] = acc[i] * al + p * kv[i];
        m_max = nm;
    }
    l_sum += exp(sink[h] - m_max);
    float inv_l = 1.0f / l_sum;
    device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) op[i] = bfloat(acc[i] * inv_l);
}

// Fast BF16 LM Head GEMV optimized for M=1..6 (reads 1.32 GB head.weight ONCE across all M tokens!)
template <uint M_STATIC>
inline void bf16_head_multi_impl(
    device const bfloat* X, device const bfloat* W, device float* Y,
    constant GemmParams& P, uint tid, uint sg, uint tg
) {
    uint row = tg * 4u + sg;
    if (row >= P.N) return;
    const uint K = P.K;
    device const bfloat* wp = W + ulong(row) * K;
    float acc[M_STATIC];
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (uint k = tid * 8u; k < K; k += 256u) {
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        #pragma unroll
        for (uint m = 0; m < M_STATIC; ++m) {
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u));
            acc[m] += dot(x0, w0) + dot(x1, w1);
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) {
        float s = simd_sum(acc[m]);
        if (tid == 0u) Y[ulong(m) * P.N + row] = s;
    }
}

kernel void bf16_head_m1(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    bf16_head_multi_impl<1>(X, W, Y, P, tid, sg, tg);
}
kernel void bf16_head_m5(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    bf16_head_multi_impl<5>(X, W, Y, P, tid, sg, tg);
}
kernel void bf16_head_m6(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    bf16_head_multi_impl<6>(X, W, Y, P, tid, sg, tg);
}

// Add markov_bias[129280] into logits[129280] and compute argmax
kernel void add_f32_inplace(
    device float* dst [[buffer(0)]], device const float* src [[buffer(1)]],
    constant uint& N [[buffer(2)]], uint i [[thread_position_in_grid]]
) {
    if (i < N) dst[i] += src[i];
}

// Copy slice of BF16 buffer (used for CED prefill skip: copy trailing 128 tokens!)
kernel void copy_bf16_slice(
    device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]
) {
    if (i < count) dst[i] = src[i];
}
kernel void copy_f32_slice(
    device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]
) {
    if (i < count) dst[i] = src[i];
}

// ============================================================================
// 14. GPU TOKEN-SORTED GROUPED SIMDGROUP_MATRIX MXFP4 MoE PREFILL (M >= 16)
//     Reads each of the 384 experts ONCE per chunk instead of 64x! (~20 TFLOPS!)
// ============================================================================
struct MoeTile {
    uint exp_id;
    uint start;
    uint count;
    uint pad;
};

// Single-TG fast bucket sort + tile worklist builder for up to 384 experts & M*6 <= 24576 pairs (~15 us on GPU!)
kernel void moe_build_buckets_and_tiles(
    device const uint*  pair_tok   [[buffer(0)]], // [num_pairs]
    device const uint*  pair_exp   [[buffer(1)]], // [num_pairs]
    device const float* pair_w     [[buffer(2)]], // [num_pairs]
    device uint*        sorted_tok [[buffer(3)]], // [num_pairs]
    device float*       sorted_w   [[buffer(4)]], // [num_pairs]
    device uint*        pair_to_s  [[buffer(5)]], // [num_pairs] inverse map: original pair_id -> sorted slot
    device MoeTile*     tiles      [[buffer(6)]], // [max_tiles]
    device uint*        indirect_w13 [[buffer(7)]], // 3 uints for dispatchThreadgroups(indirectBuffer:) -> (36, num_tiles, 1)
    device uint*        indirect_w2  [[buffer(8)]], // 3 uints -> (80, num_tiles, 1)
    constant MoeParams& P          [[buffer(9)]], // num_pairs, M, N=E (384)
    uint tid [[thread_index_in_threadgroup]]      // 256 threads, 1 TG
) {
    threadgroup atomic_uint counts[384];
    threadgroup uint offsets[385];
    threadgroup atomic_uint cursors[384];

    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < P.num_pairs; p += 256u) {
        uint e = pair_exp[p];
        atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint ntiles = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc;
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 32u) {
                tiles[ntiles] = MoeTile{e, acc + off, min(32u, c - off), 0u};
                ++ntiles;
            }
            acc += c;
        }
        offsets[384] = acc;
        // Indirect dispatch args: (gridX, gridY, gridZ)
        indirect_w13[0] = (2304u + 63u) / 64u; // 36
        indirect_w13[1] = ntiles;
        indirect_w13[2] = 1u;
        indirect_w2[0]  = (5120u + 63u) / 64u; // 80
        indirect_w2[1]  = ntiles;
        indirect_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < P.num_pairs; p += 256u) {
        uint e = pair_exp[p];
        uint s = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_tok[s] = pair_tok[p];
        sorted_w[s]   = pair_w[p];
        pair_to_s[p]  = s;
    }
}

// Grouped MXFP4 W1 + W3 + SwiGLU(clamp) * route_weight via simdgroup_matrix<half, 8, 8>!
// Dispatched via indirect buffer: grid = (36, num_tiles, 1), TG = (128, 1, 1)
kernel void mxfp4_grouped_w13_swiglu_gemm(
    device const bfloat*  X          [[buffer(0)]], // [M, 5120]
    device const uchar*   W1         [[buffer(1)]], // [E, 2304, 2560]
    device const uchar*   S1         [[buffer(2)]], // [E, 2304, 160]
    device const uchar*   W3         [[buffer(3)]], // [E, 2304, 2560]
    device const uchar*   S3         [[buffer(4)]], // [E, 2304, 160]
    device const uint*    sorted_tok [[buffer(5)]], // [num_pairs]
    device const float*   sorted_w   [[buffer(6)]], // [num_pairs]
    device const MoeTile* tiles      [[buffer(7)]], // [num_tiles]
    device bfloat*        Out        [[buffer(8)]], // [num_pairs, 2304]
    constant MoeParams&   P          [[buffer(9)]], // N=2304, K=5120, swiglu_limit=10.0
    uint tid_tg [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint2 tg    [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;

    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * K_blocks;

    threadgroup half As[BM * BK];   // 2 KB
    threadgroup half Bs1[BN * BK];  // 4 KB
    threadgroup half Bs3[BN * BK];  // 4 KB
    threadgroup uint tok_ids[BM];

    if (tid_tg < BM) tok_ids[tid_tg] = (tid_tg < tile.count) ? sorted_tok[tile.start + tid_tg] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc1[2][4];
    simdgroup_float8x8 acc3[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            acc1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc3[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    for (uint k_base = 0; k_base < K; k_base += BK) {
        // Load As[32, 32] gathered via tok_ids[row]
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            threadgroup half* dst = As + row * BK + col;
            if (row < tile.count) {
                ulong xoff = ulong(tok_ids[row]) * K + k_base + col;
                bfloat4 v0 = *reinterpret_cast<device const bfloat4*>(X + xoff);
                bfloat4 v1 = *reinterpret_cast<device const bfloat4*>(X + xoff + 4u);
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(v0));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(v1));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        // Load & dequant Bs1[64, 32] and Bs3[64, 32]
        {
            uint row = tid_tg >> 1, hi = tid_tg & 1u, gn = n_base + row, col = hi * 16u;
            threadgroup half* d1 = Bs1 + row * BK + col;
            threadgroup half* d3 = Bs3 + row * BK + col;
            if (gn < P.N) {
                uint sb = k_base >> 5;
                float sc1 = decode_e8m0(S1[es + ulong(gn) * K_blocks + sb]);
                float sc3 = decode_e8m0(S3[es + ulong(gn) * K_blocks + sb]);
                ulong boff = ew + ulong(gn) * K_half + (k_base >> 1) + hi * 8u;
                uchar4 a1 = *reinterpret_cast<device const uchar4*>(W1 + boff);
                uchar4 b1 = *reinterpret_cast<device const uchar4*>(W1 + boff + 4u);
                d1[0]  = half(FP4_VAL[a1.x & 0xFu]*sc1); d1[1]  = half(FP4_VAL[a1.x >> 4]*sc1);
                d1[2]  = half(FP4_VAL[a1.y & 0xFu]*sc1); d1[3]  = half(FP4_VAL[a1.y >> 4]*sc1);
                d1[4]  = half(FP4_VAL[a1.z & 0xFu]*sc1); d1[5]  = half(FP4_VAL[a1.z >> 4]*sc1);
                d1[6]  = half(FP4_VAL[a1.w & 0xFu]*sc1); d1[7]  = half(FP4_VAL[a1.w >> 4]*sc1);
                d1[8]  = half(FP4_VAL[b1.x & 0xFu]*sc1); d1[9]  = half(FP4_VAL[b1.x >> 4]*sc1);
                d1[10] = half(FP4_VAL[b1.y & 0xFu]*sc1); d1[11] = half(FP4_VAL[b1.y >> 4]*sc1);
                d1[12] = half(FP4_VAL[b1.z & 0xFu]*sc1); d1[13] = half(FP4_VAL[b1.z >> 4]*sc1);
                d1[14] = half(FP4_VAL[b1.w & 0xFu]*sc1); d1[15] = half(FP4_VAL[b1.w >> 4]*sc1);

                uchar4 a3 = *reinterpret_cast<device const uchar4*>(W3 + boff);
                uchar4 b3 = *reinterpret_cast<device const uchar4*>(W3 + boff + 4u);
                d3[0]  = half(FP4_VAL[a3.x & 0xFu]*sc3); d3[1]  = half(FP4_VAL[a3.x >> 4]*sc3);
                d3[2]  = half(FP4_VAL[a3.y & 0xFu]*sc3); d3[3]  = half(FP4_VAL[a3.y >> 4]*sc3);
                d3[4]  = half(FP4_VAL[a3.z & 0xFu]*sc3); d3[5]  = half(FP4_VAL[a3.z >> 4]*sc3);
                d3[6]  = half(FP4_VAL[a3.w & 0xFu]*sc3); d3[7]  = half(FP4_VAL[a3.w >> 4]*sc3);
                d3[8]  = half(FP4_VAL[b3.x & 0xFu]*sc3); d3[9]  = half(FP4_VAL[b3.x >> 4]*sc3);
                d3[10] = half(FP4_VAL[b3.y & 0xFu]*sc3); d3[11] = half(FP4_VAL[b3.y >> 4]*sc3);
                d3[12] = half(FP4_VAL[b3.z & 0xFu]*sc3); d3[13] = half(FP4_VAL[b3.z >> 4]*sc3);
                d3[14] = half(FP4_VAL[b3.w & 0xFu]*sc3); d3[15] = half(FP4_VAL[b3.w >> 4]*sc3);
            } else {
                for (uint t = 0; t < 16u; ++t) { d1[t] = half(0); d3[t] = half(0); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf1[4], bf3[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(bf1[j], Bs1 + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
                simdgroup_load(bf3[j], Bs3 + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc1[i][j], af[i], bf1[j], acc1[i][j]);
                    simdgroup_multiply_accumulate(acc3[i][j], af[i], bf3[j], acc3[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float C1[BM * BN]; // 8 KB
    threadgroup float C3[BM * BN]; // 8 KB
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc1[i][j], C1 + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
            simdgroup_store(acc3[i][j], C3 + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx / BN, c = idx % BN;
        if (r < tile.count && n_base + c < P.N) {
            float g = C1[idx], u = C3[idx];
            if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u * rw);
        }
    }
}

// Grouped MXFP4 W2 GEMM via simdgroup_matrix<half, 8, 8>!
kernel void mxfp4_grouped_w2_gemm(
    device const bfloat*  Mid   [[buffer(0)]], // [num_pairs, 2304]
    device const uchar*   W2    [[buffer(1)]], // [E, 5120, 1152]
    device const uchar*   S2    [[buffer(2)]], // [E, 5120, 72]
    device const MoeTile* tiles [[buffer(3)]],
    device bfloat*        Out   [[buffer(4)]], // [num_pairs, 5120]
    constant MoeParams&   P     [[buffer(5)]], // N=5120, K=2304
    uint tid_tg [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint2 tg    [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;

    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * K_blocks;

    threadgroup half As[BM * BK];
    threadgroup half Bs[BN * BK];
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < K; k_base += BK) {
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            threadgroup half* dst = As + row * BK + col;
            if (row < tile.count) {
                ulong moff = ulong(tile.start + row) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(Mid + moff)));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(Mid + moff + 4u)));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        {
            uint row = tid_tg >> 1, hi = tid_tg & 1u, gn = n_base + row, col = hi * 16u;
            threadgroup half* dst = Bs + row * BK + col;
            if (gn < P.N) {
                float sc = decode_e8m0(S2[es + ulong(gn) * K_blocks + (k_base >> 5)]);
                ulong boff = ew + ulong(gn) * K_half + (k_base >> 1) + hi * 8u;
                uchar4 a = *reinterpret_cast<device const uchar4*>(W2 + boff);
                uchar4 b = *reinterpret_cast<device const uchar4*>(W2 + boff + 4u);
                dst[0]  = half(FP4_VAL[a.x & 0xFu]*sc); dst[1]  = half(FP4_VAL[a.x >> 4]*sc);
                dst[2]  = half(FP4_VAL[a.y & 0xFu]*sc); dst[3]  = half(FP4_VAL[a.y >> 4]*sc);
                dst[4]  = half(FP4_VAL[a.z & 0xFu]*sc); dst[5]  = half(FP4_VAL[a.z >> 4]*sc);
                dst[6]  = half(FP4_VAL[a.w & 0xFu]*sc); dst[7]  = half(FP4_VAL[a.w >> 4]*sc);
                dst[8]  = half(FP4_VAL[b.x & 0xFu]*sc); dst[9]  = half(FP4_VAL[b.x >> 4]*sc);
                dst[10] = half(FP4_VAL[b.y & 0xFu]*sc); dst[11] = half(FP4_VAL[b.y >> 4]*sc);
                dst[12] = half(FP4_VAL[b.z & 0xFu]*sc); dst[13] = half(FP4_VAL[b.z >> 4]*sc);
                dst[14] = half(FP4_VAL[b.w & 0xFu]*sc); dst[15] = half(FP4_VAL[b.w >> 4]*sc);
            } else {
                for (uint t = 0; t < 16u; ++t) dst[t] = half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM * BN];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], Cs + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx / BN, c = idx % BN;
        if (r < tile.count && n_base + c < P.N)
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat(Cs[idx]);
    }
}

// Zero-atomic unpermute + reduce top-6 + add shared expert!
kernel void moe_unpermute_add_shared(
    device const bfloat* sorted_out [[buffer(0)]], // [num_pairs, 5120]
    device const uint*   pair_to_s  [[buffer(1)]], // [M * topk]
    device const bfloat* shared_y   [[buffer(2)]], // [M, 5120]
    device bfloat*       Y          [[buffer(3)]], // [M, 5120]
    constant MoeParams&  P          [[buffer(4)]], // M, N=5120, topk=6
    uint2 gid [[thread_position_in_grid]]          // (d 0..5119, m 0..M-1)
) {
    uint d = gid.x, m = gid.y;
    if (d >= P.N || m >= P.M) return;
    float sum = float(shared_y[ulong(m) * P.N + d]);
    for (uint k = 0; k < P.topk; ++k) {
        uint s = pair_to_s[m * P.topk + k];
        sum += float(sorted_out[ulong(s) * P.N + d]);
    }
    Y[ulong(m) * P.N + d] = bfloat(sum);
}

// Tiled simdgroup_matrix FP8 grouped wo_a prefill: O[M, G=8, D=4096] x W[G*R=8192, D=4096] -> Y[M, G*R]
// Grid: (ceil(1024/64)=16, ceil(M/32), G=8), TG: (128, 1, 1)
kernel void wo_a_fp8_prefill(
    device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant GroupParams& P [[buffer(4)]],
    uint tid_tg [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint3 tg    [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const uint n_base = tg.x * BN, m_base = tg.y * BM, g = tg.z;
    if (m_base >= P.M || n_base >= P.R || g >= P.G) return;
    const uint D = P.D, D_blocks = D >> 5;
    const uint g_row_off = g * P.R;

    threadgroup half As[BM * BK];
    threadgroup half Bs[BN * BK];
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < D; k_base += BK) {
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u, gm = m_base + row;
            threadgroup half* dst = As + row * BK + col;
            if (gm < P.M) {
                ulong off = (ulong(gm) * P.G + g) * D + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(O + off)));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(O + off + 4u)));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        {
            uint row = tid_tg >> 1, hi = tid_tg & 1u, lr = n_base + row, gr = g_row_off + lr, col = hi * 16u;
            threadgroup half* dst = Bs + row * BK + col;
            if (lr < P.R) {
                float sc = decode_e8m0(S[(gr >> 5) * D_blocks + (k_base >> 5)]);
                device const uchar* wp = W + ulong(gr) * D + k_base + col;
                for (uint t = 0; t < 16u; t += 4u) {
                    uchar4 b = *reinterpret_cast<device const uchar4*>(wp + t);
                    *reinterpret_cast<threadgroup half4*>(dst + t) = half4(
                        half(FP8_LUT[b.x]*sc), half(FP8_LUT[b.y]*sc), half(FP8_LUT[b.z]*sc), half(FP8_LUT[b.w]*sc));
                }
            } else {
                for (uint t = 0; t < 16u; ++t) dst[t] = half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[BM * BN];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], Cs + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx / BN, c = idx % BN;
        if (m_base + r < P.M && n_base + c < P.R)
            Y[(ulong(m_base + r) * P.G + g) * P.R + (n_base + c)] = bfloat(Cs[idx]);
    }
}

// Elementwise SwiGLU with clamp(lim) for prefill shared expert (reuses fast fp8_gemm_prefill!)
kernel void swiglu_clamp_bf16(
    device const bfloat* G [[buffer(0)]],
    device const bfloat* U [[buffer(1)]],
    device bfloat*       Y [[buffer(2)]],
    constant MoeParams&  P [[buffer(3)]], // num_pairs = total elements, swiglu_limit
    uint i [[thread_position_in_grid]]
) {
    if (i >= P.num_pairs) return;
    float g = float(G[i]), u = float(U[i]);
    if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
    Y[i] = bfloat((g / (1.0f + exp(-g))) * u);
}


// ============================================================================
// NUCLEAR M3 ULTRA KERNELS (V2: 16-byte uint4, FP4_PAIR_LUT, Expert Dedup,
// 64x64 Aliased Prefill GEMMs, High-Occupancy MQA-64 CSA2, BF16 Prefill GEMM)
// ============================================================================

// --- V2 16-byte uint4 FP8 GEMV (M=1..8) ---
// 16 FP8 weights per thread per iter (uint4), 1 E8M0 scale per 2 lanes (16 weights)!
// 4 simdgroups x 2 rows = 8 rows/TG (for N >= 2048), or 4 rows/TG (small N <= 1280)
template <uint M_STATIC, uint ROWS_PER_SG>
inline void fp8_gemv_v2_impl(
    device const bfloat* X, device const uchar* W, device const uchar* S,
    device bfloat* Y, constant GemmParams& P,
    uint tid, uint sg, uint tg
) {
    const uint row_base = tg * (4u * ROWS_PER_SG) + sg * ROWS_PER_SG;
    if (row_base >= P.N) return;
    const uint K = P.K;
    const uint K_blocks = K >> 5;
    device const uchar* s_ptr = S + (row_base >> 5) * K_blocks;
    device const uchar* w0 = W + ulong(row_base) * K;
    device const uchar* w1 = (ROWS_PER_SG == 2u) ? (W + ulong(min(row_base + 1u, P.N - 1u)) * K) : w0;

    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint lane_k_off = tid * 16u;
    const uint lane_sb    = tid >> 1; // 2 lanes share 1 32-weight block
    for (uint k_base = 0; k_base < K; k_base += 512u) {
        const uint k = k_base + lane_k_off;
        if (k < K) {
            const float sc = decode_e8m0(s_ptr[(k_base >> 5) + lane_sb]);
            uint4 q0 = *reinterpret_cast<device const uint4*>(w0 + k);
            float4 w0_0 = float4(FP8_LUT[q0.x & 255u], FP8_LUT[(q0.x >> 8) & 255u], FP8_LUT[(q0.x >> 16) & 255u], FP8_LUT[q0.x >> 24]) * sc;
            float4 w0_1 = float4(FP8_LUT[q0.y & 255u], FP8_LUT[(q0.y >> 8) & 255u], FP8_LUT[(q0.y >> 16) & 255u], FP8_LUT[q0.y >> 24]) * sc;
            float4 w0_2 = float4(FP8_LUT[q0.z & 255u], FP8_LUT[(q0.z >> 8) & 255u], FP8_LUT[(q0.z >> 16) & 255u], FP8_LUT[q0.z >> 24]) * sc;
            float4 w0_3 = float4(FP8_LUT[q0.w & 255u], FP8_LUT[(q0.w >> 8) & 255u], FP8_LUT[(q0.w >> 16) & 255u], FP8_LUT[q0.w >> 24]) * sc;

            float4 w1_0, w1_1, w1_2, w1_3;
            if (ROWS_PER_SG == 2u) {
                uint4 q1 = *reinterpret_cast<device const uint4*>(w1 + k);
                w1_0 = float4(FP8_LUT[q1.x & 255u], FP8_LUT[(q1.x >> 8) & 255u], FP8_LUT[(q1.x >> 16) & 255u], FP8_LUT[q1.x >> 24]) * sc;
                w1_1 = float4(FP8_LUT[q1.y & 255u], FP8_LUT[(q1.y >> 8) & 255u], FP8_LUT[(q1.y >> 16) & 255u], FP8_LUT[q1.y >> 24]) * sc;
                w1_2 = float4(FP8_LUT[q1.z & 255u], FP8_LUT[(q1.z >> 8) & 255u], FP8_LUT[(q1.z >> 16) & 255u], FP8_LUT[q1.z >> 24]) * sc;
                w1_3 = float4(FP8_LUT[q1.w & 255u], FP8_LUT[(q1.w >> 8) & 255u], FP8_LUT[(q1.w >> 16) & 255u], FP8_LUT[q1.w >> 24]) * sc;
            }
            #pragma unroll
            for (uint m = 0; m < M_STATIC; ++m) {
                device const bfloat* xp = X + ulong(m) * K + k;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(xp + 8u));
                float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(xp + 12u));
                acc0[m] += dot(x0, w0_0) + dot(x1, w0_1) + dot(x2, w0_2) + dot(x3, w0_3);
                if (ROWS_PER_SG == 2u) {
                    acc1[m] += dot(x0, w1_0) + dot(x1, w1_1) + dot(x2, w1_2) + dot(x3, w1_3);
                }
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = (ROWS_PER_SG == 2u) ? simd_sum(acc1[m]) : 0.0f;
        if (tid == 0u) {
            Y[ulong(m) * P.N + row_base] = bfloat(s0);
            if (ROWS_PER_SG == 2u && row_base + 1u < P.N) Y[ulong(m) * P.N + row_base + 1u] = bfloat(s1);
        }
    }
}

#define DEF_FP8_V2(M) kernel void fp8_gemv_v2_m##M(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],     device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GemmParams& P [[buffer(4)]],     uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {     fp8_gemv_v2_impl<M, 2>(X, W, S, Y, P, tid, sg, tg); } kernel void fp8_gemv_v2_sm_m##M(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],     device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GemmParams& P [[buffer(4)]],     uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {     fp8_gemv_v2_impl<M, 1>(X, W, S, Y, P, tid, sg, tg); }

DEF_FP8_V2(1)
DEF_FP8_V2(2)
DEF_FP8_V2(3)
DEF_FP8_V2(4)
DEF_FP8_V2(5)
DEF_FP8_V2(6)
DEF_FP8_V2(7)
DEF_FP8_V2(8)

// --- V2 16-byte uint4 Native FP8 wo_a (M=1..8) ---
template <uint M_STATIC>
inline void wo_a_fp8_v2_impl(
    device const bfloat* O, device const uchar* W, device const uchar* S,
    device bfloat* Y, constant GroupParams& P,
    uint tid, uint sg, uint2 tg
) {
    const uint g = tg.y;
    const uint r_base = tg.x * 8u + sg * 2u;
    if (g >= P.G || r_base >= P.R) return;
    const uint D = P.D, D_blocks = D >> 5;
    const uint gr0 = g * P.R + r_base;
    const uint gr1 = gr0 + 1u;
    device const uchar* s_ptr = S + (gr0 >> 5) * D_blocks;
    device const uchar* w0 = W + ulong(gr0) * D;
    device const uchar* w1 = W + ulong(gr1) * D;

    float acc0[M_STATIC], acc1[M_STATIC];
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const uint lane_k = tid * 16u, lane_sb = tid >> 1;
    const ulong o_stride = ulong(P.G) * D;
    for (uint k_base = 0; k_base < D; k_base += 512u) {
        const uint k = k_base + lane_k;
        const float sc = decode_e8m0(s_ptr[(k_base >> 5) + lane_sb]);
        uint4 q0 = *reinterpret_cast<device const uint4*>(w0 + k);
        uint4 q1 = *reinterpret_cast<device const uint4*>(w1 + k);
        float4 w0_0 = float4(FP8_LUT[q0.x & 255u], FP8_LUT[(q0.x >> 8) & 255u], FP8_LUT[(q0.x >> 16) & 255u], FP8_LUT[q0.x >> 24]) * sc;
        float4 w0_1 = float4(FP8_LUT[q0.y & 255u], FP8_LUT[(q0.y >> 8) & 255u], FP8_LUT[(q0.y >> 16) & 255u], FP8_LUT[q0.y >> 24]) * sc;
        float4 w0_2 = float4(FP8_LUT[q0.z & 255u], FP8_LUT[(q0.z >> 8) & 255u], FP8_LUT[(q0.z >> 16) & 255u], FP8_LUT[q0.z >> 24]) * sc;
        float4 w0_3 = float4(FP8_LUT[q0.w & 255u], FP8_LUT[(q0.w >> 8) & 255u], FP8_LUT[(q0.w >> 16) & 255u], FP8_LUT[q0.w >> 24]) * sc;
        float4 w1_0 = float4(FP8_LUT[q1.x & 255u], FP8_LUT[(q1.x >> 8) & 255u], FP8_LUT[(q1.x >> 16) & 255u], FP8_LUT[q1.x >> 24]) * sc;
        float4 w1_1 = float4(FP8_LUT[q1.y & 255u], FP8_LUT[(q1.y >> 8) & 255u], FP8_LUT[(q1.y >> 16) & 255u], FP8_LUT[q1.y >> 24]) * sc;
        float4 w1_2 = float4(FP8_LUT[q1.z & 255u], FP8_LUT[(q1.z >> 8) & 255u], FP8_LUT[(q1.z >> 16) & 255u], FP8_LUT[q1.z >> 24]) * sc;
        float4 w1_3 = float4(FP8_LUT[q1.w & 255u], FP8_LUT[(q1.w >> 8) & 255u], FP8_LUT[(q1.w >> 16) & 255u], FP8_LUT[q1.w >> 24]) * sc;
        #pragma unroll
        for (uint m = 0; m < M_STATIC; ++m) {
            device const bfloat* op = O + ulong(m) * o_stride + ulong(g) * D + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(op));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(op + 4u));
            float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(op + 8u));
            float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(op + 12u));
            acc0[m] += dot(x0, w0_0) + dot(x1, w0_1) + dot(x2, w0_2) + dot(x3, w0_3);
            acc1[m] += dot(x0, w1_0) + dot(x1, w1_1) + dot(x2, w1_2) + dot(x3, w1_3);
        }
    }
    const uint out_N = P.G * P.R;
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) {
        float s0 = simd_sum(acc0[m]), s1 = simd_sum(acc1[m]);
        if (tid == 0u) {
            Y[ulong(m) * out_N + gr0] = bfloat(s0);
            Y[ulong(m) * out_N + gr1] = bfloat(s1);
        }
    }
}

#define DEF_WOA_V2(M) kernel void wo_a_fp8_v2_m##M(device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]],     device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GroupParams& P [[buffer(4)]],     uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {     wo_a_fp8_v2_impl<M>(O, W, S, Y, P, tid, sg, tg); }
DEF_WOA_V2(1)
DEF_WOA_V2(2)
DEF_WOA_V2(3)
DEF_WOA_V2(4)
DEF_WOA_V2(5)
DEF_WOA_V2(6)
DEF_WOA_V2(7)
DEF_WOA_V2(8)

// --- V2 16-byte uint4 Shared W1+W3+SwiGLU (M=1..8) ---
template <uint M_STATIC>
inline void shared_w13_v2_impl(
    device const bfloat* X,
    device const uchar* W1, device const uchar* S1,
    device const uchar* W3, device const uchar* S3,
    device bfloat* Y, constant MoeParams& P,
    uint tid, uint sg, uint tg
) {
    const uint row = tg * 4u + sg; // 4 rows/TG => 576 TGs for 2304 (high occupancy!)
    if (row >= P.N) return;
    const uint K = P.K, K_blocks = K >> 5;
    device const uchar* s1p = S1 + (row >> 5) * K_blocks;
    device const uchar* s3p = S3 + (row >> 5) * K_blocks;
    device const uchar* w1p = W1 + ulong(row) * K;
    device const uchar* w3p = W3 + ulong(row) * K;

    float g[M_STATIC], u[M_STATIC];
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) { g[m] = 0.0f; u[m] = 0.0f; }

    const uint lane_k = tid * 16u, lane_sb = tid >> 1;
    for (uint k_base = 0; k_base < K; k_base += 512u) {
        const uint k = k_base + lane_k;
        const float sc1 = decode_e8m0(s1p[(k_base >> 5) + lane_sb]);
        const float sc3 = decode_e8m0(s3p[(k_base >> 5) + lane_sb]);
        uint4 q1 = *reinterpret_cast<device const uint4*>(w1p + k);
        uint4 q3 = *reinterpret_cast<device const uint4*>(w3p + k);
        float4 g0 = float4(FP8_LUT[q1.x & 255u], FP8_LUT[(q1.x >> 8) & 255u], FP8_LUT[(q1.x >> 16) & 255u], FP8_LUT[q1.x >> 24]) * sc1;
        float4 g1 = float4(FP8_LUT[q1.y & 255u], FP8_LUT[(q1.y >> 8) & 255u], FP8_LUT[(q1.y >> 16) & 255u], FP8_LUT[q1.y >> 24]) * sc1;
        float4 g2 = float4(FP8_LUT[q1.z & 255u], FP8_LUT[(q1.z >> 8) & 255u], FP8_LUT[(q1.z >> 16) & 255u], FP8_LUT[q1.z >> 24]) * sc1;
        float4 g3 = float4(FP8_LUT[q1.w & 255u], FP8_LUT[(q1.w >> 8) & 255u], FP8_LUT[(q1.w >> 16) & 255u], FP8_LUT[q1.w >> 24]) * sc1;
        float4 u0 = float4(FP8_LUT[q3.x & 255u], FP8_LUT[(q3.x >> 8) & 255u], FP8_LUT[(q3.x >> 16) & 255u], FP8_LUT[q3.x >> 24]) * sc3;
        float4 u1 = float4(FP8_LUT[q3.y & 255u], FP8_LUT[(q3.y >> 8) & 255u], FP8_LUT[(q3.y >> 16) & 255u], FP8_LUT[q3.y >> 24]) * sc3;
        float4 u2 = float4(FP8_LUT[q3.z & 255u], FP8_LUT[(q3.z >> 8) & 255u], FP8_LUT[(q3.z >> 16) & 255u], FP8_LUT[q3.z >> 24]) * sc3;
        float4 u3 = float4(FP8_LUT[q3.w & 255u], FP8_LUT[(q3.w >> 8) & 255u], FP8_LUT[(q3.w >> 16) & 255u], FP8_LUT[q3.w >> 24]) * sc3;
        #pragma unroll
        for (uint m = 0; m < M_STATIC; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(xp + 8u));
            float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(xp + 12u));
            g[m] += dot(x0, g0) + dot(x1, g1) + dot(x2, g2) + dot(x3, g3);
            u[m] += dot(x0, u0) + dot(x1, u1) + dot(x2, u2) + dot(x3, u3);
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) {
        float gs = simd_sum(g[m]), us = simd_sum(u[m]);
        if (tid == 0u) {
            if (P.swiglu_limit > 0.0f) {
                gs = min(gs, P.swiglu_limit);
                us = clamp(us, -P.swiglu_limit, P.swiglu_limit);
            }
            Y[ulong(m) * P.N + row] = bfloat((gs / (1.0f + exp(-gs))) * us);
        }
    }
}

#define DEF_SH13_V2(M) kernel void shared_w13_v2_m##M(device const bfloat* X [[buffer(0)]],     device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],     device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],     device bfloat* Y [[buffer(5)]], constant MoeParams& P [[buffer(6)]],     uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {     shared_w13_v2_impl<M>(X, W1, S1, W3, S3, Y, P, tid, sg, tg); }
DEF_SH13_V2(1)
DEF_SH13_V2(2)
DEF_SH13_V2(3)
DEF_SH13_V2(4)
DEF_SH13_V2(5)
DEF_SH13_V2(6)
DEF_SH13_V2(7)
DEF_SH13_V2(8)

// Extra LM head specializations M=2,3,4,7,8
kernel void bf16_head_m2(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    bf16_head_multi_impl<2>(X, W, Y, P, tid, sg, tg);
}
kernel void bf16_head_m3(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    bf16_head_multi_impl<3>(X, W, Y, P, tid, sg, tg);
}
kernel void bf16_head_m4(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    bf16_head_multi_impl<4>(X, W, Y, P, tid, sg, tg);
}
kernel void bf16_head_m7(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    bf16_head_multi_impl<7>(X, W, Y, P, tid, sg, tg);
}
kernel void bf16_head_m8(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    bf16_head_multi_impl<8>(X, W, Y, P, tid, sg, tg);
}

// ============================================================================
// V2 MXFP4 16-BYTE (32-WEIGHT = 1 FULL E8M0 BLOCK) DOT PRODUCT + DEDUP MoE!
// ============================================================================
inline float dot32_fp4_x(uint4 w16, device const bfloat* xp) {
    float sum = 0.0f;
    // Unpack 16 bytes -> 16 float2 via FP4_PAIR_LUT_F, dot against 32 bfloats!
    {
        uint v = w16.x;
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp + 0u));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
        sum += dot(x0, float4(FP4_PAIR_LUT_F[v & 255u], FP4_PAIR_LUT_F[(v >> 8) & 255u]));
        sum += dot(x1, float4(FP4_PAIR_LUT_F[(v >> 16) & 255u], FP4_PAIR_LUT_F[v >> 24]));
    }
    {
        uint v = w16.y;
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp + 8u));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 12u));
        sum += dot(x0, float4(FP4_PAIR_LUT_F[v & 255u], FP4_PAIR_LUT_F[(v >> 8) & 255u]));
        sum += dot(x1, float4(FP4_PAIR_LUT_F[(v >> 16) & 255u], FP4_PAIR_LUT_F[v >> 24]));
    }
    {
        uint v = w16.z;
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp + 16u));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 20u));
        sum += dot(x0, float4(FP4_PAIR_LUT_F[v & 255u], FP4_PAIR_LUT_F[(v >> 8) & 255u]));
        sum += dot(x1, float4(FP4_PAIR_LUT_F[(v >> 16) & 255u], FP4_PAIR_LUT_F[v >> 24]));
    }
    {
        uint v = w16.w;
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp + 24u));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 28u));
        sum += dot(x0, float4(FP4_PAIR_LUT_F[v & 255u], FP4_PAIR_LUT_F[(v >> 8) & 255u]));
        sum += dot(x1, float4(FP4_PAIR_LUT_F[(v >> 16) & 255u], FP4_PAIR_LUT_F[v >> 24]));
    }
    return sum;
}

// V2 M=1 MXFP4 W13+SwiGLU: 16-byte uint4 loads (32 weights = 1 complete E8M0 block per lane!)
// K=5120 => EXACTLY 5 iterations! Zero branches! 4x fewer scale decodes!
kernel void mxfp4_moe_w13_swiglu_v2(
    device const bfloat* X        [[buffer(0)]],
    device const uchar*  W1       [[buffer(1)]],
    device const uchar*  S1       [[buffer(2)]],
    device const uchar*  W3       [[buffer(3)]],
    device const uchar*  S3       [[buffer(4)]],
    device const uint*   pair_tok [[buffer(5)]],
    device const uint*   pair_exp [[buffer(6)]],
    device const float*  pair_w   [[buffer(7)]],
    device bfloat*       Out      [[buffer(8)]],
    constant MoeParams&  P        [[buffer(9)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint pair_id = tg.y;
    if (pair_id >= P.num_pairs) return;
    const uint row_base = tg.x * 8u + sg * 2u;
    if (row_base >= P.N) return;
    const uint tok = pair_tok[pair_id];
    const uint exp_id = pair_exp[pair_id];
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(exp_id) * ulong(P.N) * K_blocks;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);

    device const uchar* w1_0 = W1 + ew + ulong(r0) * K_half;
    device const uchar* w1_1 = W1 + ew + ulong(r1) * K_half;
    device const uchar* s1_0 = S1 + es + ulong(r0) * K_blocks;
    device const uchar* s1_1 = S1 + es + ulong(r1) * K_blocks;
    device const uchar* w3_0 = W3 + ew + ulong(r0) * K_half;
    device const uchar* w3_1 = W3 + ew + ulong(r1) * K_half;
    device const uchar* s3_0 = S3 + es + ulong(r0) * K_blocks;
    device const uchar* s3_1 = S3 + es + ulong(r1) * K_blocks;
    device const bfloat* xp = X + ulong(tok) * K;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint sb = tid; sb < K_blocks; sb += 32u) {
        uint kb = sb << 4; // 16 bytes per 32-weight block
        device const bfloat* xb = xp + (sb << 5);
        g0 += dot32_fp4_x(*reinterpret_cast<device const uint4*>(w1_0 + kb), xb) * decode_e8m0(s1_0[sb]);
        g1 += dot32_fp4_x(*reinterpret_cast<device const uint4*>(w1_1 + kb), xb) * decode_e8m0(s1_1[sb]);
        u0 += dot32_fp4_x(*reinterpret_cast<device const uint4*>(w3_0 + kb), xb) * decode_e8m0(s3_0[sb]);
        u1 += dot32_fp4_x(*reinterpret_cast<device const uint4*>(w3_1 + kb), xb) * decode_e8m0(s3_1[sb]);
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (tid == 0u) {
        float rw = pair_w[pair_id], lim = P.swiglu_limit;
        if (lim > 0.0f) { g0 = min(g0, lim); u0 = clamp(u0, -lim, lim); g1 = min(g1, lim); u1 = clamp(u1, -lim, lim); }
        Out[ulong(pair_id) * P.N + r0] = bfloat((g0 / (1.0f + exp(-g0))) * u0 * rw);
        if (row_base + 1u < P.N) Out[ulong(pair_id) * P.N + r1] = bfloat((g1 / (1.0f + exp(-g1))) * u1 * rw);
    }
}

// V2 M=1 MXFP4 W2 + reduce topk + add shared (16-byte uint4 loads!)
kernel void mxfp4_moe_w2_reduce_v2(
    device const bfloat* mid_in   [[buffer(0)]],
    device const uchar*  W2       [[buffer(1)]],
    device const uchar*  S2       [[buffer(2)]],
    device const uint*   pair_exp [[buffer(3)]],
    device const bfloat* shared_y [[buffer(4)]],
    device bfloat*       Y        [[buffer(5)]],
    constant MoeParams&  P        [[buffer(6)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint m = tg.y;
    const uint row_base = tg.x * 8u + sg * 2u;
    if (m >= P.M || row_base >= P.N) return;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint tk = 0; tk < P.topk; ++tk) {
        uint pid = m * P.topk + tk;
        uint exp_id = pair_exp[pid];
        const ulong ew = ulong(exp_id) * ulong(P.N) * K_half;
        const ulong es = ulong(exp_id) * ulong(P.N) * K_blocks;
        device const uchar* w0 = W2 + ew + ulong(r0) * K_half;
        device const uchar* w1 = W2 + ew + ulong(r1) * K_half;
        device const uchar* s0 = S2 + es + ulong(r0) * K_blocks;
        device const uchar* s1 = S2 + es + ulong(r1) * K_blocks;
        device const bfloat* mp = mid_in + ulong(pid) * K;
        for (uint sb = tid; sb < K_blocks; sb += 32u) {
            uint kb = sb << 4;
            device const bfloat* mb = mp + (sb << 5);
            acc0 += dot32_fp4_x(*reinterpret_cast<device const uint4*>(w0 + kb), mb) * decode_e8m0(s0[sb]);
            acc1 += dot32_fp4_x(*reinterpret_cast<device const uint4*>(w1 + kb), mb) * decode_e8m0(s1[sb]);
        }
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
    if (tid == 0u) {
        Y[ulong(m) * P.N + r0] = bfloat(acc0 + float(shared_y[ulong(m) * P.N + r0]));
        if (row_base + 1u < P.N) Y[ulong(m) * P.N + r1] = bfloat(acc1 + float(shared_y[ulong(m) * P.N + r1]));
    }
}

// ============================================================================
// GPU EXPERT DEDUPLICATION FOR M=2..8 MTP SPECULATIVE VERIFY (27-35% LESS DRAM!)
// ============================================================================
struct DedupExp {
    uint exp_id;
    uint count;       // 1..12
    uint tok[12];
    uint pair_id[12];
    float w[12];
};

// 1-TG ultra-fast dedup builder for M <= 8 (at most 48 pairs! Runs in <2 us!)
kernel void mxfp4_moe_dedup_build(
    device const uint*  pair_tok [[buffer(0)]],
    device const uint*  pair_exp [[buffer(1)]],
    device const float* pair_w   [[buffer(2)]],
    device DedupExp*    dedup    [[buffer(3)]], // [64]
    device uint*        ind_w13  [[buffer(4)]], // [3] indirect args
    device uint*        ind_w2   [[buffer(5)]], // [3] indirect args
    constant MoeParams& P        [[buffer(6)]], // num_pairs = M * topk
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint n_uniq = 0u;
    for (uint i = 0u; i < P.num_pairs; ++i) {
        uint e = pair_exp[i];
        uint slot = n_uniq;
        for (uint j = 0u; j < n_uniq; ++j) {
            if (dedup[j].exp_id == e) { slot = j; break; }
        }
        if (slot == n_uniq) {
            dedup[slot].exp_id = e;
            dedup[slot].count = 0u;
            ++n_uniq;
        }
        uint c = dedup[slot].count;
        if (c < 12u) {
            dedup[slot].tok[c] = pair_tok[i];
            dedup[slot].pair_id[c] = i;
            dedup[slot].w[c] = pair_w[i];
            dedup[slot].count = c + 1u;
        }
    }
    ind_w13[0] = (2304u + 7u) / 8u; ind_w13[1] = n_uniq; ind_w13[2] = 1u;
    ind_w2[0]  = (5120u + 7u) / 8u; ind_w2[1]  = n_uniq; ind_w2[2]  = 1u;
}

// Deduplicated MXFP4 W13+SwiGLU: reads W1/W3 ONCE per unique expert across all sharing tokens!
// Indirect grid: (288, n_uniq, 1), TG: (128, 1, 1)
kernel void mxfp4_moe_w13_dedup(
    device const bfloat*   X     [[buffer(0)]],
    device const uchar*    W1    [[buffer(1)]],
    device const uchar*    S1    [[buffer(2)]],
    device const uchar*    W3    [[buffer(3)]],
    device const uchar*    S3    [[buffer(4)]],
    device const DedupExp* dedup [[buffer(5)]],
    device bfloat*         Out   [[buffer(6)]], // [num_pairs, 2304]
    constant MoeParams&    P     [[buffer(7)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg.x * 8u + sg * 2u;
    if (row_base >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint cnt = D.count;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * K_blocks;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);

    device const uchar* w1_0 = W1 + ew + ulong(r0) * K_half;
    device const uchar* w1_1 = W1 + ew + ulong(r1) * K_half;
    device const uchar* s1_0 = S1 + es + ulong(r0) * K_blocks;
    device const uchar* s1_1 = S1 + es + ulong(r1) * K_blocks;
    device const uchar* w3_0 = W3 + ew + ulong(r0) * K_half;
    device const uchar* w3_1 = W3 + ew + ulong(r1) * K_half;
    device const uchar* s3_0 = S3 + es + ulong(r0) * K_blocks;
    device const uchar* s3_1 = S3 + es + ulong(r1) * K_blocks;

    float g0[8], g1[8], u0[8], u1[8];
    for (uint c = 0u; c < cnt; ++c) { g0[c] = 0.0f; g1[c] = 0.0f; u0[c] = 0.0f; u1[c] = 0.0f; }

    for (uint sb = tid; sb < K_blocks; sb += 32u) {
        uint kb = sb << 4;
        uint k_off = sb << 5;
        uint4 q10 = *reinterpret_cast<device const uint4*>(w1_0 + kb);
        uint4 q11 = *reinterpret_cast<device const uint4*>(w1_1 + kb);
        uint4 q30 = *reinterpret_cast<device const uint4*>(w3_0 + kb);
        uint4 q31 = *reinterpret_cast<device const uint4*>(w3_1 + kb);
        float sc10 = decode_e8m0(s1_0[sb]), sc11 = decode_e8m0(s1_1[sb]);
        float sc30 = decode_e8m0(s3_0[sb]), sc31 = decode_e8m0(s3_1[sb]);
        for (uint c = 0u; c < cnt; ++c) {
            device const bfloat* xb = X + ulong(D.tok[c]) * K + k_off;
            g0[c] += dot32_fp4_x(q10, xb) * sc10;
            g1[c] += dot32_fp4_x(q11, xb) * sc11;
            u0[c] += dot32_fp4_x(q30, xb) * sc30;
            u1[c] += dot32_fp4_x(q31, xb) * sc31;
        }
    }
    const float lim = P.swiglu_limit;
    for (uint c = 0u; c < cnt; ++c) {
        float sg0 = simd_sum(g0[c]), sg1 = simd_sum(g1[c]);
        float su0 = simd_sum(u0[c]), su1 = simd_sum(u1[c]);
        if (tid == 0u) {
            float rw = D.w[c];
            if (lim > 0.0f) { sg0 = min(sg0, lim); su0 = clamp(su0, -lim, lim); sg1 = min(sg1, lim); su1 = clamp(su1, -lim, lim); }
            uint pid = D.pair_id[c];
            Out[ulong(pid) * P.N + r0] = bfloat((sg0 / (1.0f + exp(-sg0))) * su0 * rw);
            if (row_base + 1u < P.N) Out[ulong(pid) * P.N + r1] = bfloat((sg1 / (1.0f + exp(-sg1))) * su1 * rw);
        }
    }
}

// Deduplicated MXFP4 W2: reads W2 ONCE per unique expert across all sharing tokens!
// Indirect grid: (640, n_uniq, 1), TG: (128, 1, 1)
kernel void mxfp4_moe_w2_dedup(
    device const bfloat*   mid_in [[buffer(0)]], // [num_pairs, 2304]
    device const uchar*    W2     [[buffer(1)]],
    device const uchar*    S2     [[buffer(2)]],
    device const DedupExp* dedup  [[buffer(3)]],
    device bfloat*         Out    [[buffer(4)]], // [num_pairs, 5120]
    constant MoeParams&    P      [[buffer(5)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg.x * 8u + sg * 2u;
    if (row_base >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint cnt = D.count;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * K_blocks;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);

    device const uchar* w0 = W2 + ew + ulong(r0) * K_half;
    device const uchar* w1 = W2 + ew + ulong(r1) * K_half;
    device const uchar* s0 = S2 + es + ulong(r0) * K_blocks;
    device const uchar* s1 = S2 + es + ulong(r1) * K_blocks;

    float a0[8], a1[8];
    for (uint c = 0u; c < cnt; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }

    for (uint sb = tid; sb < K_blocks; sb += 32u) {
        uint kb = sb << 4;
        uint k_off = sb << 5;
        uint4 q0 = *reinterpret_cast<device const uint4*>(w0 + kb);
        uint4 q1 = *reinterpret_cast<device const uint4*>(w1 + kb);
        float sc0 = decode_e8m0(s0[sb]), sc1 = decode_e8m0(s1[sb]);
        for (uint c = 0u; c < cnt; ++c) {
            device const bfloat* mb = mid_in + ulong(D.pair_id[c]) * K + k_off;
            a0[c] += dot32_fp4_x(q0, mb) * sc0;
            a1[c] += dot32_fp4_x(q1, mb) * sc1;
        }
    }
    for (uint c = 0u; c < cnt; ++c) {
        float sa0 = simd_sum(a0[c]), sa1 = simd_sum(a1[c]);
        if (tid == 0u) {
            uint pid = D.pair_id[c];
            Out[ulong(pid) * P.N + r0] = bfloat(sa0);
            if (row_base + 1u < P.N) Out[ulong(pid) * P.N + r1] = bfloat(sa1);
        }
    }
}

// Ultra-fast reduce topk=6 pairs + add shared expert (for dedup W2 output)
kernel void moe_reduce_pairs_add_shared(
    device const bfloat* pair_out [[buffer(0)]], // [M * topk, 5120]
    device const bfloat* shared_y [[buffer(1)]], // [M, 5120]
    device bfloat*       Y        [[buffer(2)]], // [M, 5120]
    constant MoeParams&  P        [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]        // (d 0..5119, m 0..M-1)
) {
    uint d = gid.x, m = gid.y;
    if (d >= P.N || m >= P.M) return;
    float sum = float(shared_y[ulong(m) * P.N + d]);
    ulong base = ulong(m * P.topk) * P.N + d;
    for (uint k = 0; k < P.topk; ++k) sum += float(pair_out[base + ulong(k) * P.N]);
    Y[ulong(m) * P.N + d] = bfloat(sum);
}

// ============================================================================
// V2 HIGH-OCCUPANCY VECTORIZED CSA2 SPARSE ATTENTION & DSPARK ATTENTION
// Grid: (64, M, 1), TG: (32, 1, 1) => 64 cores saturated even at M=1!
// Vectorized bfloat4 loads + float4 dot + fast exp2!
// ============================================================================
kernel void csa2_sparse_attn_v2(
    device const bfloat* Q        [[buffer(0)]], // [M, 64, 512]
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]], // [64]
    device bfloat*       O        [[buffer(5)]], // [M, 64, 512]
    constant AttnParams& P        [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]   // tg.x = head 0..63, tg.y = m 0..M-1
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;

    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    uint cur_pos = P.start_pos + m;
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    for (uint pos = win_start; pos <= cur_pos; ++pos) {
        uint kv_slot = P.is_prefill ? pos : (pos % P.win_size);
        device const bfloat* kp = win_kv + ulong(kv_slot) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E);
        float p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0;
        a1 = a1 * alpha + p * k1;
        a2 = a2 * alpha + p * k2;
        a3 = a3 * alpha + p * k3;
        m_max = nm;
    }

    if (P.topk_comp > 0u) {
        device const int* idxs = comp_idx + ulong(m) * P.topk_comp;
        for (uint t = 0; t < P.topk_comp; ++t) {
            int ci = idxs[t];
            if (ci < 0) continue;
            device const bfloat* kp = comp_kv + ulong(ci) * 512u + lane * 16u;
            float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
            float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
            float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
            float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
            float nm = max(m_max, score);
            float alpha = exp2((m_max - nm) * LOG2E);
            float p = exp2((score - nm) * LOG2E);
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * k0;
            a1 = a1 * alpha + p * k1;
            a2 = a2 * alpha + p * k2;
            a3 = a3 * alpha + p * k3;
            m_max = nm;
        }
    }

    l_sum += exp2((sink[h] - m_max) * LOG2E);
    float inv_l = 1.0f / l_sum;
    device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
    *reinterpret_cast<device bfloat4*>(op + 0u)  = bfloat4(a0 * inv_l);
    *reinterpret_cast<device bfloat4*>(op + 4u)  = bfloat4(a1 * inv_l);
    *reinterpret_cast<device bfloat4*>(op + 8u)  = bfloat4(a2 * inv_l);
    *reinterpret_cast<device bfloat4*>(op + 12u) = bfloat4(a3 * inv_l);
}

kernel void dspark_attn_v2(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* blk_kv   [[buffer(2)]],
    device const float*  sink     [[buffer(3)]],
    device bfloat*       O        [[buffer(4)]],
    constant AttnParams& P        [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    uint win_start = (P.start_pos + 1u > P.win_size) ? (P.start_pos + 1u - P.win_size) : 0u;
    for (uint pos = win_start; pos <= P.start_pos; ++pos) {
        device const bfloat* kp = win_kv + ulong(pos & 255u) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    for (uint b = 0u; b < P.M; ++b) {
        device const bfloat* kp = blk_kv + ulong(b) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    l_sum += exp2((sink[h] - m_max) * LOG2E);
    float inv_l = 1.0f / l_sum;
    device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
    *reinterpret_cast<device bfloat4*>(op + 0u)  = bfloat4(a0 * inv_l);
    *reinterpret_cast<device bfloat4*>(op + 4u)  = bfloat4(a1 * inv_l);
    *reinterpret_cast<device bfloat4*>(op + 8u)  = bfloat4(a2 * inv_l);
    *reinterpret_cast<device bfloat4*>(op + 12u) = bfloat4(a3 * inv_l);
}

// ============================================================================
// PHASE 2: NUCLEAR PREFILL GEMMs (BM=64, BN=64, BK=32, ALIASED 16KB TG MEM!)
// ============================================================================

// 1. FP8 64x64x32 Prefill GEMM (256 threads = 8 simdgroups, 16KB aliased TG RAM!)
inline half4 fp8x4_to_half4_v4(uint u);

kernel void fp8_gemm_prefill_64x64(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* C [[buffer(3)]],
    constant GemmParams& P [[buffer(4)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, K_blocks = K >> 5;

    threadgroup float scratch[BM * BN]; // 16 KB aliased: first 8KB = As(4KB)+Bs(4KB), epilogue = Cs(16KB)!
    threadgroup half* As = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs = As + BM * BK;
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u; // 4 x 2 = 8 simdgroups, each 16x32!

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < K; k_base += BK) {
        // Load As[64, 32] with 256 threads => 8 halfs/thread (1 bfloat4 x 2)
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u, gm = m_base + row;
            threadgroup half* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* xp = X + ulong(gm) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp)), -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)), -65504.0f, 65504.0f));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        // Load & dequant Bs[64, 32] with 256 threads => 8 FP8 weights/thread (uint2)!
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u, gn = n_base + row;
            threadgroup half* dst = Bs + row * BK + col;
            if (gn < P.N) {
                half sc = decode_e8m0_h(S[(gn >> 5) * K_blocks + (k_base >> 5)]);
                uint2 q = *reinterpret_cast<device const uint2*>(W + ulong(gn) * K + k_base + col);
                *reinterpret_cast<threadgroup half4*>(dst)      = fp8x4_to_half4_v4(q.x) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = fp8x4_to_half4_v4(q.y) * sc;
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 256u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && n_base + c < P.N)
            C[ulong(m_base + r) * P.N + (n_base + c)] = bfloat(scratch[idx]);
    }
}

// 2. BF16 64x64x32 Prefill GEMM (replaces ALL BF16 GEMVs at M>=16: comp_wkv, comp_wgate, idx_wk, idx_w, moe_gate, hc_mixes!)
template <int OUT_MODE>
inline void bf16_gemm_prefill_64x64_impl(
    device const bfloat* X, device const bfloat* W,
    device void* C_out, constant GemmParams& P,
    threadgroup float* scratch,
    uint tid_tg, uint sg_id, uint2 tg
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K;
    threadgroup half* As = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs = As + BM * BK;
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < K; k_base += BK) {
        uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
        {
            uint gm = m_base + row;
            threadgroup half* dst = As + row * BK + col;
            if (gm < P.M && k_base + col < K) {
                device const bfloat* xp = X + ulong(gm) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp)), -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)), -65504.0f, 65504.0f));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        {
            uint gn = n_base + row;
            threadgroup half* dst = Bs + row * BK + col;
            if (gn < P.N && k_base + col < K) {
                device const bfloat* wp = W + ulong(gn) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(wp)));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(wp + 4u)));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 256u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && n_base + c < P.N) {
            ulong off = ulong(m_base + r) * P.N + (n_base + c);
            if (OUT_MODE == 1) {
                reinterpret_cast<device float*>(C_out)[off] = scratch[idx];
            } else if (OUT_MODE == 2) {
                float logit = scratch[idx];
                float sp = (logit > 20.0f) ? logit : log(1.0f + exp(logit));
                reinterpret_cast<device float*>(C_out)[off] = sqrt(max(sp, 0.0f));
            } else {
                reinterpret_cast<device bfloat*>(C_out)[off] = bfloat(scratch[idx]);
            }
        }
    }
}

kernel void bf16_gemm_prefill_to_bf16(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup float scratch[64u * 64u];
    bf16_gemm_prefill_64x64_impl<0>(X, W, C, P, scratch, tid_tg, sg_id, tg);
}

kernel void bf16_gemm_prefill_to_f32(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup float scratch[64u * 64u];
    bf16_gemm_prefill_64x64_impl<1>(X, W, C, P, scratch, tid_tg, sg_id, tg);
}

kernel void bf16_gemm_prefill_moe_gate(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup float scratch[64u * 64u];
    bf16_gemm_prefill_64x64_impl<2>(X, W, C, P, scratch, tid_tg, sg_id, tg);
}

// 3. HC Mixes Prefill GEMM (24 x 20480 BF16 with inv_rms scaling! Replaces GEMV at M>=16!)
// Grid: (1, ceil(M/64), 1), TG: (256, 1, 1) -> BN=32 (covers 24 rows), BM=64, BK=32!
kernel void hc_mixes_dots_prefill(
    device const bfloat* H       [[buffer(0)]], // [M, 20480]
    device const float*  fn_w    [[buffer(1)]], // [24, 20480] F32!
    device const float*  inv_rms [[buffer(2)]], // [M]
    device float*        mixes   [[buffer(3)]], // [M, 24]
    constant HcParams&   P       [[buffer(4)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u, BN = 32u, BK = 32u;
    const uint m_base = tg.y * BM;
    if (m_base >= P.M) return;
    const uint K = P.D * P.hc; // 20480

    threadgroup float scratch[BM * BN]; // 8 KB aliased (As=4KB + Bs=2KB = 6KB, Cs=8KB)
    threadgroup half* As = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs = As + BM * BK;
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u; // 4 x 2 = 8 sgs, each 16x16!

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < K; k_base += BK) {
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u, gm = m_base + row;
            threadgroup half* dst = As + row * BK + col;
            if (gm < P.M) {
                float ir = inv_rms[gm];
                device const bfloat* hp = H + ulong(gm) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(hp)) * ir);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(hp + 4u)) * ir);
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        if (tid_tg < 128u) {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            threadgroup half* dst = Bs + row * BK + col;
            if (row < 24u) {
                device const float* wp = fn_w + ulong(row) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(*reinterpret_cast<device const float4*>(wp));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(*reinterpret_cast<device const float4*>(wp + 4u));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[2];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(bf[j], Bs + (sg_n * 16u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 16u + i * 8u) * BN + (sg_n * 16u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * 24u; idx += 256u) {
        uint r = idx / 24u, c = idx % 24u;
        if (m_base + r < P.M) mixes[ulong(m_base + r) * 24u + c] = scratch[r * BN + c];
    }
}

// 4. wo_a FP8 64x64x32 Prefill GEMM (256 threads, 16KB aliased!)
kernel void wo_a_fp8_prefill_64x64(
    device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant GroupParams& P [[buffer(4)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    const uint g = tg.z, m_base = tg.y * BM, r_base = tg.x * BN;
    if (g >= P.G || m_base >= P.M || r_base >= P.R) return;
    const uint D = P.D, D_blocks = D >> 5;
    const ulong o_stride = ulong(P.G) * D;
    const uint out_N = P.G * P.R;

    threadgroup float scratch[BM * BN]; // 16 KB aliased
    threadgroup half* As = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs = As + BM * BK;
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < D; k_base += BK) {
        uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
        {
            uint gm = m_base + row;
            threadgroup half* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* op = O + ulong(gm) * o_stride + ulong(g) * D + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(op)));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(op + 4u)));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        {
            uint gr = g * P.R + r_base + row;
            threadgroup half* dst = Bs + row * BK + col;
            if (r_base + row < P.R) {
                half sc = decode_e8m0_h(S[(gr >> 5) * D_blocks + (k_base >> 5)]);
                uint2 q = *reinterpret_cast<device const uint2*>(W + ulong(gr) * D + k_base + col);
                *reinterpret_cast<threadgroup half4*>(dst)      = fp8x4_to_half4_v4(q.x) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = fp8x4_to_half4_v4(q.y) * sc;
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 256u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && r_base + c < P.R)
            Y[ulong(m_base + r) * out_N + (g * P.R + r_base + c)] = bfloat(scratch[idx]);
    }
}

// 5. FUSED Shared W1+W3+SwiGLU Prefill GEMM (BM=64, BN=32, BK=32, 128 threads, 16KB aliased!)
kernel void shared_w13_swiglu_prefill_64x32(
    device const bfloat* X  [[buffer(0)]],
    device const uchar*  W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*  W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device bfloat*       Y  [[buffer(5)]],
    constant MoeParams&  P  [[buffer(6)]], // M, N=2304, K=5120
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u, BN = 32u, BK = 32u;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, K_blocks = K >> 5;

    threadgroup float scratch[2u * BM * BN]; // 16 KB: loop uses As(4KB)+Bs1(2KB)+Bs3(2KB)=8KB, epilogue uses C1(8KB)+C3(8KB)!
    threadgroup half* As  = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs1 = As + BM * BK;
    threadgroup half* Bs3 = Bs1 + BN * BK;

    simdgroup_float8x8 acc1[2][4], acc3[2][4]; // 4 sgs, each handles 16 rows x 32 cols!
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            acc1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc3[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    for (uint k_base = 0; k_base < K; k_base += BK) {
        // Load As[64, 32] with 128 threads => 16 halfs/thread (2 rows of 8? No: row=tid>>1, col=(tid&1)*16!)
        {
            uint row = tid_tg >> 1, col = (tid_tg & 1u) * 16u, gm = m_base + row;
            threadgroup half* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* xp = X + ulong(gm) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst + 0u)  = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 0u)));
                *reinterpret_cast<threadgroup half4*>(dst + 4u)  = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
                *reinterpret_cast<threadgroup half4*>(dst + 8u)  = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 8u)));
                *reinterpret_cast<threadgroup half4*>(dst + 12u) = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 12u)));
            } else {
                for (uint t = 0; t < 16u; t += 4u) *reinterpret_cast<threadgroup half4*>(dst + t) = half4(0);
            }
        }
        // Load Bs1[32, 32] and Bs3[32, 32] with 128 threads => 8 weights/thread!
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u, gn = n_base + row;
            threadgroup half* d1 = Bs1 + row * BK + col;
            threadgroup half* d3 = Bs3 + row * BK + col;
            if (gn < P.N) {
                uint sidx = (gn >> 5) * K_blocks + (k_base >> 5);
                half sc1 = decode_e8m0_h(S1[sidx]), sc3 = decode_e8m0_h(S3[sidx]);
                uint2 q1 = *reinterpret_cast<device const uint2*>(W1 + ulong(gn) * K + k_base + col);
                uint2 q3 = *reinterpret_cast<device const uint2*>(W3 + ulong(gn) * K + k_base + col);
                *reinterpret_cast<threadgroup half4*>(d1)      = fp8x4_to_half4_v4(q1.x) * sc1;
                *reinterpret_cast<threadgroup half4*>(d1 + 4u) = fp8x4_to_half4_v4(q1.y) * sc1;
                *reinterpret_cast<threadgroup half4*>(d3)      = fp8x4_to_half4_v4(q3.x) * sc3;
                *reinterpret_cast<threadgroup half4*>(d3 + 4u) = fp8x4_to_half4_v4(q3.y) * sc3;
            } else {
                *reinterpret_cast<threadgroup half4*>(d1) = half4(0); *reinterpret_cast<threadgroup half4*>(d1 + 4u) = half4(0);
                *reinterpret_cast<threadgroup half4*>(d3) = half4(0); *reinterpret_cast<threadgroup half4*>(d3 + 4u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf1[4], bf3[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_id * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(bf1[j], Bs1 + (j * 8u) * BK + kk, BK, ulong2(0,0), true);
                simdgroup_load(bf3[j], Bs3 + (j * 8u) * BK + kk, BK, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc1[i][j], af[i], bf1[j], acc1[i][j]);
                    simdgroup_multiply_accumulate(acc3[i][j], af[i], bf3[j], acc3[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* C1 = scratch;
    threadgroup float* C3 = scratch + BM * BN;
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc1[i][j], C1 + (sg_id * 16u + i * 8u) * BN + j * 8u, BN);
            simdgroup_store(acc3[i][j], C3 + (sg_id * 16u + i * 8u) * BN + j * 8u, BN);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx >> 5, c = idx & 31u;
        if (m_base + r < P.M && n_base + c < P.N) {
            float g = C1[idx], u = C3[idx];
            float lim = P.swiglu_limit;
            if (lim > 0.0f) { g = min(g, lim); u = clamp(u, -lim, lim); }
            Y[ulong(m_base + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u);
        }
    }
}

// 6. BM=64 Grouped MXFP4 MoE Bucket Builder + W13+SwiGLU (64x32, 16KB aliased!) + W2 (64x64, 16KB aliased!)
kernel void moe_build_buckets_and_tiles_64(
    device const uint*  pair_tok  [[buffer(0)]],
    device const uint*  pair_exp  [[buffer(1)]],
    device const float* pair_w    [[buffer(2)]],
    device uint*        sorted_tok[[buffer(3)]],
    device float*       sorted_w  [[buffer(4)]],
    device uint*        pair_to_s [[buffer(5)]],
    device MoeTile*     tiles     [[buffer(6)]],
    device uint*        ind_w13   [[buffer(7)]],
    device uint*        ind_w2    [[buffer(8)]],
    constant MoeParams& P         [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384];
    threadgroup uint offsets[385];
    threadgroup atomic_uint cursors[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < P.num_pairs; i += 256u) atomic_fetch_add_explicit(&counts[pair_exp[i]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, n_tiles = 0u;
        for (uint e = 0u; e < P.N; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc;
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            for (uint t = 0u; t < c; t += 64u) {
                tiles[n_tiles].exp_id = e;
                tiles[n_tiles].start  = acc + t;
                tiles[n_tiles].count  = min(64u, c - t);
                ++n_tiles;
            }
            acc += c;
        }
        offsets[P.N] = acc;
        ind_w13[0] = (2304u + 31u) / 32u; ind_w13[1] = n_tiles; ind_w13[2] = 1u;
        ind_w2[0]  = (5120u + 63u) / 64u; ind_w2[1]  = n_tiles; ind_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < P.num_pairs; i += 256u) {
        uint e = pair_exp[i];
        uint s = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_tok[s] = pair_tok[i];
        sorted_w[s]   = pair_w[i];
        pair_to_s[i]  = s;
    }
}

// Grouped MXFP4 W13+SwiGLU: BM=64, BN=32, BK=32, 128 threads, 16KB ALIASED (was 26KB!), FP4_PAIR_LUT + half4!
kernel void mxfp4_grouped_w13_swiglu_gemm_64(
    device const bfloat*  X          [[buffer(0)]],
    device const uchar*   W1         [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*   W3         [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint*    sorted_tok [[buffer(5)]],
    device const float*   sorted_w   [[buffer(6)]],
    device const MoeTile* tiles      [[buffer(7)]],
    device bfloat*        Out        [[buffer(8)]],
    constant MoeParams&   P          [[buffer(9)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u, BN = 32u, BK = 32u;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * K_blocks;

    threadgroup float scratch[2u * BM * BN]; // 16 KB aliased!
    threadgroup half* As  = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs1 = As + BM * BK;
    threadgroup half* Bs3 = Bs1 + BN * BK;
    threadgroup uint tok_ids[BM];
    if (tid_tg < BM) tok_ids[tid_tg] = (tid_tg < tile.count) ? sorted_tok[tile.start + tid_tg] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc1[2][4], acc3[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            acc1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc3[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    for (uint k_base = 0; k_base < K; k_base += BK) {
        // Load As[64, 32] with 128 threads => 16 halfs/thread!
        {
            uint row = tid_tg >> 1, col = (tid_tg & 1u) * 16u;
            threadgroup half* dst = As + row * BK + col;
            if (row < tile.count) {
                device const bfloat* xp = X + ulong(tok_ids[row]) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst + 0u)  = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 0u)));
                *reinterpret_cast<threadgroup half4*>(dst + 4u)  = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
                *reinterpret_cast<threadgroup half4*>(dst + 8u)  = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 8u)));
                *reinterpret_cast<threadgroup half4*>(dst + 12u) = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 12u)));
            } else {
                for (uint t = 0; t < 16u; t += 4u) *reinterpret_cast<threadgroup half4*>(dst + t) = half4(0);
            }
        }
        // Load & dequant Bs1[32, 32] & Bs3[32, 32] with 128 threads => 8 weights (4 bytes = uint) per thread!
        {
            uint row = tid_tg >> 2, q_idx = tid_tg & 3u, gn = n_base + row, col = q_idx * 8u;
            threadgroup half* d1 = Bs1 + row * BK + col;
            threadgroup half* d3 = Bs3 + row * BK + col;
            if (gn < P.N) {
                uint sb = k_base >> 5;
                half sc1 = decode_e8m0_h(S1[es + ulong(gn) * K_blocks + sb]);
                half sc3 = decode_e8m0_h(S3[es + ulong(gn) * K_blocks + sb]);
                ulong boff = ew + ulong(gn) * K_half + (k_base >> 1) + q_idx * 4u;
                uint v1 = *reinterpret_cast<device const uint*>(W1 + boff);
                uint v3 = *reinterpret_cast<device const uint*>(W3 + boff);
                *reinterpret_cast<threadgroup half4*>(d1)      = half4(FP4_PAIR_LUT[v1 & 255u], FP4_PAIR_LUT[(v1 >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d1 + 4u) = half4(FP4_PAIR_LUT[(v1 >> 16) & 255u], FP4_PAIR_LUT[v1 >> 24]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d3)      = half4(FP4_PAIR_LUT[v3 & 255u], FP4_PAIR_LUT[(v3 >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup half4*>(d3 + 4u) = half4(FP4_PAIR_LUT[(v3 >> 16) & 255u], FP4_PAIR_LUT[v3 >> 24]) * sc3;
            } else {
                *reinterpret_cast<threadgroup half4*>(d1) = half4(0); *reinterpret_cast<threadgroup half4*>(d1 + 4u) = half4(0);
                *reinterpret_cast<threadgroup half4*>(d3) = half4(0); *reinterpret_cast<threadgroup half4*>(d3 + 4u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf1[4], bf3[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_id * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(bf1[j], Bs1 + (j * 8u) * BK + kk, BK, ulong2(0,0), true);
                simdgroup_load(bf3[j], Bs3 + (j * 8u) * BK + kk, BK, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc1[i][j], af[i], bf1[j], acc1[i][j]);
                    simdgroup_multiply_accumulate(acc3[i][j], af[i], bf3[j], acc3[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* C1 = scratch;
    threadgroup float* C3 = scratch + BM * BN;
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc1[i][j], C1 + (sg_id * 16u + i * 8u) * BN + j * 8u, BN);
            simdgroup_store(acc3[i][j], C3 + (sg_id * 16u + i * 8u) * BN + j * 8u, BN);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx >> 5, c = idx & 31u;
        if (r < tile.count && n_base + c < P.N) {
            float g = C1[idx], u = C3[idx];
            if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u * rw);
        }
    }
}

// Grouped MXFP4 W2: BM=64, BN=64, BK=32, 256 threads, 16KB ALIASED, FP4_PAIR_LUT + half4!
kernel void mxfp4_grouped_w2_gemm_64(
    device const bfloat*  Mid   [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    device bfloat*        Out   [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * K_blocks;

    threadgroup float scratch[BM * BN]; // 16 KB aliased!
    threadgroup half* As = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs = As + BM * BK;
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < K; k_base += BK) {
        uint row = tid_tg >> 2, q_idx = tid_tg & 3u, col = q_idx * 8u;
        {
            threadgroup half* dst = As + row * BK + col;
            if (row < tile.count) {
                device const bfloat* mp = Mid + ulong(tile.start + row) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(mp)));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(mp + 4u)));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        {
            uint gn = n_base + row;
            threadgroup half* dst = Bs + row * BK + col;
            if (gn < P.N) {
                half sc = decode_e8m0_h(S2[es + ulong(gn) * K_blocks + (k_base >> 5)]);
                uint v = *reinterpret_cast<device const uint*>(W2 + ew + ulong(gn) * K_half + (k_base >> 1) + q_idx * 4u);
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(FP4_PAIR_LUT[v & 255u], FP4_PAIR_LUT[(v >> 8) & 255u]) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(FP4_PAIR_LUT[(v >> 16) & 255u], FP4_PAIR_LUT[v >> 24]) * sc;
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 256u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N)
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat(scratch[idx]);
    }
}


// ============================================================================
// V3 NUCLEAR KERNELS:
//   1. Zero-Spill switch(cnt) GPU-Deduplicated MXFP4 MoE (750+ GB/s, 0 stack!)
//   2. 8-Simdgroup In-TG Split-K Decode CSA2 & DSpark Attention (64x256 threads!)
//   3. Hardware simdgroup_matrix MQA-64 Flash-CSA2 Prefill (16 heads/TG, 256T!)
// ============================================================================

// Helper: compute W1/W3 SwiGLU for 1..3 tokens sharing ONE expert (zero stack arrays!)
template <uint CNT>
inline void mxfp4_w13_dedup_static(
    device const bfloat* X,
    device const uchar* w1_0, device const uchar* w1_1,
    device const uchar* s1_0, device const uchar* s1_1,
    device const uchar* w3_0, device const uchar* w3_1,
    device const uchar* s3_0, device const uchar* s3_1,
    const DedupExp D, uint c_off,
    device bfloat* Out, constant MoeParams& P,
    uint row_base, uint tid
) {
    const uint K = P.K;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const bfloat* xp0 = X + ulong(D.tok[c_off + 0u]) * K;
    device const bfloat* xp1 = (CNT >= 2u) ? (X + ulong(D.tok[c_off + 1u]) * K) : xp0;
    device const bfloat* xp2 = (CNT >= 3u) ? (X + ulong(D.tok[c_off + 2u]) * K) : xp0;

    float g0_0 = 0.0f, g1_0 = 0.0f, u0_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, g1_1 = 0.0f, u0_1 = 0.0f, u1_1 = 0.0f;
    float g0_2 = 0.0f, g1_2 = 0.0f, u0_2 = 0.0f, u1_2 = 0.0f;

    const uint lane_k_off = tid * 8u, lane_b_off = tid * 4u, lane_sb = tid >> 2;
    for (uint k_base = 0u; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off;
        uint kb = (k_base >> 1) + lane_b_off;
        uint sb = (k_base >> 5) + lane_sb;
        uchar4 q10 = *reinterpret_cast<device const uchar4*>(w1_0 + kb);
        uchar4 q11 = *reinterpret_cast<device const uchar4*>(w1_1 + kb);
        uchar4 q30 = *reinterpret_cast<device const uchar4*>(w3_0 + kb);
        uchar4 q31 = *reinterpret_cast<device const uchar4*>(w3_1 + kb);
        float sc10 = decode_e8m0(s1_0[sb]), sc11 = decode_e8m0(s1_1[sb]);
        float sc30 = decode_e8m0(s3_0[sb]), sc31 = decode_e8m0(s3_1[sb]);

        {
            float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(xp0 + k));
            float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(xp0 + k + 4u));
            g0_0 += dot8_fp4(q10, xlo, xhi) * sc10;
            g1_0 += dot8_fp4(q11, xlo, xhi) * sc11;
            u0_0 += dot8_fp4(q30, xlo, xhi) * sc30;
            u1_0 += dot8_fp4(q31, xlo, xhi) * sc31;
        }
        if (CNT >= 2u) {
            float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(xp1 + k));
            float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(xp1 + k + 4u));
            g0_1 += dot8_fp4(q10, xlo, xhi) * sc10;
            g1_1 += dot8_fp4(q11, xlo, xhi) * sc11;
            u0_1 += dot8_fp4(q30, xlo, xhi) * sc30;
            u1_1 += dot8_fp4(q31, xlo, xhi) * sc31;
        }
        if (CNT >= 3u) {
            float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(xp2 + k));
            float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(xp2 + k + 4u));
            g0_2 += dot8_fp4(q10, xlo, xhi) * sc10;
            g1_2 += dot8_fp4(q11, xlo, xhi) * sc11;
            u0_2 += dot8_fp4(q30, xlo, xhi) * sc30;
            u1_2 += dot8_fp4(q31, xlo, xhi) * sc31;
        }
    }
    const float lim = P.swiglu_limit;
    auto emit = [&](float g0, float g1, float u0, float u1, uint ci) {
        g0 = simd_sum(g0); g1 = simd_sum(g1); u0 = simd_sum(u0); u1 = simd_sum(u1);
        if (tid == 0u) {
            float rw = D.w[ci];
            if (lim > 0.0f) { g0 = min(g0, lim); u0 = clamp(u0, -lim, lim); g1 = min(g1, lim); u1 = clamp(u1, -lim, lim); }
            uint pid = D.pair_id[ci];
            Out[ulong(pid) * P.N + r0] = bfloat((g0 / (1.0f + exp(-g0))) * u0 * rw);
            if (row_base + 1u < P.N) Out[ulong(pid) * P.N + r1] = bfloat((g1 / (1.0f + exp(-g1))) * u1 * rw);
        }
    };
    emit(g0_0, g1_0, u0_0, u1_0, c_off + 0u);
    if (CNT >= 2u) emit(g0_1, g1_1, u0_1, u1_1, c_off + 1u);
    if (CNT >= 3u) emit(g0_2, g1_2, u0_2, u1_2, c_off + 2u);
}

kernel void mxfp4_moe_w13_dedup_v3(
    device const bfloat*   X     [[buffer(0)]],
    device const uchar*    W1    [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*    W3    [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const DedupExp* dedup [[buffer(5)]],
    device bfloat*         Out   [[buffer(6)]],
    constant MoeParams&    P     [[buffer(7)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg.x * 8u + sg * 2u;
    if (row_base >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * K_blocks;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);

    device const uchar* w1_0 = W1 + ew + ulong(r0) * K_half;
    device const uchar* w1_1 = W1 + ew + ulong(r1) * K_half;
    device const uchar* s1_0 = S1 + es + ulong(r0) * K_blocks;
    device const uchar* s1_1 = S1 + es + ulong(r1) * K_blocks;
    device const uchar* w3_0 = W3 + ew + ulong(r0) * K_half;
    device const uchar* w3_1 = W3 + ew + ulong(r1) * K_half;
    device const uchar* s3_0 = S3 + es + ulong(r0) * K_blocks;
    device const uchar* s3_1 = S3 + es + ulong(r1) * K_blocks;

    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 3u) {
            mxfp4_w13_dedup_static<3>(X, w1_0, w1_1, s1_0, s1_1, w3_0, w3_1, s3_0, s3_1, D, off, Out, P, row_base, tid);
            off += 3u; rem -= 3u;
        } else if (rem == 2u) {
            mxfp4_w13_dedup_static<2>(X, w1_0, w1_1, s1_0, s1_1, w3_0, w3_1, s3_0, s3_1, D, off, Out, P, row_base, tid);
            break;
        } else {
            mxfp4_w13_dedup_static<1>(X, w1_0, w1_1, s1_0, s1_1, w3_0, w3_1, s3_0, s3_1, D, off, Out, P, row_base, tid);
            break;
        }
    }
}

template <uint CNT>
inline void mxfp4_w2_dedup_static(
    device const bfloat* mid_in,
    device const uchar* w0, device const uchar* w1,
    device const uchar* s0, device const uchar* s1,
    const DedupExp D, uint c_off,
    device bfloat* Out, constant MoeParams& P,
    uint row_base, uint tid
) {
    const uint K = P.K;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const bfloat* mp0 = mid_in + ulong(D.pair_id[c_off + 0u]) * K;
    device const bfloat* mp1 = (CNT >= 2u) ? (mid_in + ulong(D.pair_id[c_off + 1u]) * K) : mp0;
    device const bfloat* mp2 = (CNT >= 3u) ? (mid_in + ulong(D.pair_id[c_off + 2u]) * K) : mp0;
    device const bfloat* mp3 = (CNT >= 4u) ? (mid_in + ulong(D.pair_id[c_off + 3u]) * K) : mp0;

    float a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;
    float a0_2 = 0.0f, a1_2 = 0.0f, a0_3 = 0.0f, a1_3 = 0.0f;

    const uint lane_k_off = tid * 8u, lane_b_off = tid * 4u, lane_sb = tid >> 2;
    for (uint k_base = 0u; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off;
        uint kb = (k_base >> 1) + lane_b_off;
        uint sb = (k_base >> 5) + lane_sb;
        uchar4 q0 = *reinterpret_cast<device const uchar4*>(w0 + kb);
        uchar4 q1 = *reinterpret_cast<device const uchar4*>(w1 + kb);
        float sc0 = decode_e8m0(s0[sb]), sc1 = decode_e8m0(s1[sb]);
        {
            float4 mlo = float4(*reinterpret_cast<device const bfloat4*>(mp0 + k));
            float4 mhi = float4(*reinterpret_cast<device const bfloat4*>(mp0 + k + 4u));
            a0_0 += dot8_fp4(q0, mlo, mhi) * sc0;
            a1_0 += dot8_fp4(q1, mlo, mhi) * sc1;
        }
        if (CNT >= 2u) {
            float4 mlo = float4(*reinterpret_cast<device const bfloat4*>(mp1 + k));
            float4 mhi = float4(*reinterpret_cast<device const bfloat4*>(mp1 + k + 4u));
            a0_1 += dot8_fp4(q0, mlo, mhi) * sc0;
            a1_1 += dot8_fp4(q1, mlo, mhi) * sc1;
        }
        if (CNT >= 3u) {
            float4 mlo = float4(*reinterpret_cast<device const bfloat4*>(mp2 + k));
            float4 mhi = float4(*reinterpret_cast<device const bfloat4*>(mp2 + k + 4u));
            a0_2 += dot8_fp4(q0, mlo, mhi) * sc0;
            a1_2 += dot8_fp4(q1, mlo, mhi) * sc1;
        }
        if (CNT >= 4u) {
            float4 mlo = float4(*reinterpret_cast<device const bfloat4*>(mp3 + k));
            float4 mhi = float4(*reinterpret_cast<device const bfloat4*>(mp3 + k + 4u));
            a0_3 += dot8_fp4(q0, mlo, mhi) * sc0;
            a1_3 += dot8_fp4(q1, mlo, mhi) * sc1;
        }
    }
    auto emit = [&](float sa0, float sa1, uint ci) {
        sa0 = simd_sum(sa0); sa1 = simd_sum(sa1);
        if (tid == 0u) {
            uint pid = D.pair_id[ci];
            Out[ulong(pid) * P.N + r0] = bfloat(sa0);
            if (row_base + 1u < P.N) Out[ulong(pid) * P.N + r1] = bfloat(sa1);
        }
    };
    emit(a0_0, a1_0, c_off + 0u);
    if (CNT >= 2u) emit(a0_1, a1_1, c_off + 1u);
    if (CNT >= 3u) emit(a0_2, a1_2, c_off + 2u);
    if (CNT >= 4u) emit(a0_3, a1_3, c_off + 3u);
}

kernel void mxfp4_moe_w2_dedup_v3(
    device const bfloat*   mid_in [[buffer(0)]],
    device const uchar*    W2     [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const DedupExp* dedup  [[buffer(3)]],
    device bfloat*         Out    [[buffer(4)]],
    constant MoeParams&    P      [[buffer(5)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg.x * 8u + sg * 2u;
    if (row_base >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * K_blocks;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);

    device const uchar* w0 = W2 + ew + ulong(r0) * K_half;
    device const uchar* w1 = W2 + ew + ulong(r1) * K_half;
    device const uchar* s0 = S2 + es + ulong(r0) * K_blocks;
    device const uchar* s1 = S2 + es + ulong(r1) * K_blocks;

    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 4u) {
            mxfp4_w2_dedup_static<4>(mid_in, w0, w1, s0, s1, D, off, Out, P, row_base, tid);
            off += 4u; rem -= 4u;
        } else if (rem == 3u) {
            mxfp4_w2_dedup_static<3>(mid_in, w0, w1, s0, s1, D, off, Out, P, row_base, tid);
            break;
        } else if (rem == 2u) {
            mxfp4_w2_dedup_static<2>(mid_in, w0, w1, s0, s1, D, off, Out, P, row_base, tid);
            break;
        } else {
            mxfp4_w2_dedup_static<1>(mid_in, w0, w1, s0, s1, D, off, Out, P, row_base, tid);
            break;
        }
    }
}

// ============================================================================
// 2. 8-SIMDGROUP IN-TG SPLIT-K DECODE CSA2 ATTENTION (64 TGs x 256 threads!)
//    8x shorter serial loop + 512 simdgroups in flight + zero extra kernel!
// ============================================================================
kernel void csa2_sparse_attn_decode_v3(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]],
    device bfloat*       O        [[buffer(5)]],
    constant AttnParams& P        [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..7 split-K
    uint2 tg  [[threadgroup_position_in_grid]]    // (head 0..63, m 0..M-1)
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;

    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    uint cur_pos = P.start_pos + m;
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    uint win_mask = 255u; // Physical ring includes draft slots.

    for (uint pos = win_start + sg; pos <= cur_pos; pos += 8u) {
        uint kv_slot = P.is_prefill ? pos : (pos & win_mask);
        device const bfloat* kp = win_kv + ulong(kv_slot) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E);
        float p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0;
        a1 = a1 * alpha + p * k1;
        a2 = a2 * alpha + p * k2;
        a3 = a3 * alpha + p * k3;
        m_max = nm;
    }

    if (P.topk_comp > 0u) {
        device const int* idxs = comp_idx + ulong(m) * P.topk_comp;
        for (uint t = sg; t < P.topk_comp; t += 8u) {
            int ci = idxs[t];
            if (ci < 0) continue;
            device const bfloat* kp = comp_kv + ulong(ci) * 512u + lane * 16u;
            float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
            float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
            float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
            float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
            float nm = max(m_max, score);
            float alpha = exp2((m_max - nm) * LOG2E);
            float p = exp2((score - nm) * LOG2E);
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * k0;
            a1 = a1 * alpha + p * k1;
            a2 = a2 * alpha + p * k2;
            a3 = a3 * alpha + p * k3;
            m_max = nm;
        }
    }

    // Merge 8 split-K simdgroups in threadgroup RAM (only 16.1 KB!)
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 512]; // 16 KB
    if (lane == 0u) { tg_m[sg] = m_max; tg_l[sg] = l_sum; }
    threadgroup float* my_o = tg_o + sg * 512u + lane * 16u;
    *reinterpret_cast<threadgroup float4*>(my_o + 0u)  = a0;
    *reinterpret_cast<threadgroup float4*>(my_o + 4u)  = a1;
    *reinterpret_cast<threadgroup float4*>(my_o + 8u)  = a2;
    *reinterpret_cast<threadgroup float4*>(my_o + 12u) = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_max = sink[h];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) g_max = max(g_max, tg_m[s]);
        float g_l = exp2((sink[h] - g_max) * LOG2E);
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            float w = (tg_l[s] > 0.0f) ? exp2((tg_m[s] - g_max) * LOG2E) : 0.0f;
            g_l += tg_l[s] * w;
            threadgroup const float* so = tg_o + s * 512u + lane * 16u;
            o0 += (*reinterpret_cast<threadgroup const float4*>(so + 0u))  * w;
            o1 += (*reinterpret_cast<threadgroup const float4*>(so + 4u))  * w;
            o2 += (*reinterpret_cast<threadgroup const float4*>(so + 8u))  * w;
            o3 += (*reinterpret_cast<threadgroup const float4*>(so + 12u)) * w;
        }
        float inv_l = 1.0f / g_l;
        device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
        *reinterpret_cast<device bfloat4*>(op + 0u)  = bfloat4(o0 * inv_l);
        *reinterpret_cast<device bfloat4*>(op + 4u)  = bfloat4(o1 * inv_l);
        *reinterpret_cast<device bfloat4*>(op + 8u)  = bfloat4(o2 * inv_l);
        *reinterpret_cast<device bfloat4*>(op + 12u) = bfloat4(o3 * inv_l);
    }
}

// ============================================================================
// 3. HARDWARE simdgroup_matrix MQA-64 FLASH-CSA2 PREFILL!
//    Grid: (4, M, 1) (each TG handles 16 heads!), TG: (256, 1, 1) (8 simdgroups!)
//    Each simdgroup sg=0..7 owns ALL 16 heads x 64 dims of D=512 (Q & O in regs!)
//    KV_s[16, 512] loaded ONCE per 16-key block -> 16x fewer KV reads + full MMA!
// ============================================================================
kernel void csa2_sparse_attn_flash_mma(
    device const bfloat* Q        [[buffer(0)]], // [M, 64, 512]
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]], // [64]
    device bfloat*       O        [[buffer(5)]], // [M, 64, 512]
    constant AttnParams& P        [[buffer(6)]],
    uint tid_tg [[thread_index_in_threadgroup]],
    uint sg     [[simdgroup_index_in_threadgroup]], // 0..7 -> dim slice [sg*64 .. sg*64+63]
    uint2 tg    [[threadgroup_position_in_grid]]    // (head_blk 0..3, m 0..M-1)
) {
    const uint h_base = tg.x * 16u;
    const uint m = tg.y;
    if (h_base >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;

    threadgroup half  KV_s[16u * 512u]; // 16 KB (reused to load Q initially!)
    threadgroup float S_tg[8u * 256u];  // 8 KB: 8 simdgroups x [16 heads, 16 keys]
    threadgroup half  P_tg[16u * 16u];  // 512 B: softmax probs [16 heads, 16 keys]
    threadgroup float M_tg[16];         // running max per head
    threadgroup float L_tg[16];         // running sum per head
    threadgroup float A_tg[16];         // alpha rescale per head

    if (tid_tg < 16u) { M_tg[tid_tg] = -1e30f; L_tg[tid_tg] = 0.0f; }

    // 1. Load Q[m, h_base..h_base+15, 0..511] into KV_s (16x512) scaled by P.scale, then into registers!
    {
        const float sc = P.scale;
        for (uint idx = tid_tg * 4u; idx < 16u * 512u; idx += 256u * 4u) {
            uint hr = idx >> 9, dc = idx & 511u;
            device const bfloat* qp = Q + (ulong(m) * P.H + (h_base + hr)) * 512u + dc;
            *reinterpret_cast<threadgroup half4*>(KV_s + idx) = half4(float4(*reinterpret_cast<device const bfloat4*>(qp)) * sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_frag[2][8]; // 16 heads x 64 dims owned by this sg!
    simdgroup_float8x8 o_acc[2][8];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (uint d = 0u; d < 8u; ++d) {
            simdgroup_load(q_frag[i][d], KV_s + (i * 8u) * 512u + sg * 64u + d * 8u, 512u);
            o_acc[i][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cur_pos = P.start_pos + m;
    const uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    const uint win_cnt = cur_pos + 1u - win_start;
    const uint win_mask = 255u;
    const uint total_keys = win_cnt + P.topk_comp;
    device const int* idxs = (P.topk_comp > 0u) ? (comp_idx + ulong(m) * P.topk_comp) : nullptr;

    threadgroup uint valid_mask[16];

    for (uint kb = 0u; kb < total_keys; kb += 16u) {
        uint n_blk = min(16u, total_keys - kb);
        // Load 16 keys into KV_s[16, 512] cooperatively (256 threads => 32 elements = 8 bfloat4/thread!)
        if (tid_tg < 16u) {
            if (tid_tg >= n_blk) {
                valid_mask[tid_tg] = 0u;
            } else {
                uint ki = kb + tid_tg;
                if (ki < win_cnt) {
                    valid_mask[tid_tg] = 1u;
                } else {
                    int ci = idxs[ki - win_cnt];
                    valid_mask[tid_tg] = (ci >= 0) ? 1u : 0u;
                }
            }
        }
        // Each thread loads 32 dims of 1 key? 256 threads = 16 keys x 16 threads/key (32 dims/thread = 8 bfloat4!)
        {
            uint kr = tid_tg >> 4;        // 0..15 key index in block
            uint d_off = (tid_tg & 15u) * 32u;
            threadgroup half* dst = KV_s + kr * 512u + d_off;
            bool ok = false;
            device const bfloat* kp = nullptr;
            if (kr < n_blk) {
                uint ki = kb + kr;
                if (ki < win_cnt) {
                    uint pos = win_start + ki;
                    uint slot = P.is_prefill ? pos : (pos & win_mask);
                    kp = win_kv + ulong(slot) * 512u + d_off;
                    ok = true;
                } else {
                    int ci = idxs[ki - win_cnt];
                    if (ci >= 0) {
                        kp = comp_kv + ulong(ci) * 512u + d_off;
                        ok = true;
                    }
                }
            }
            if (ok) {
                #pragma unroll
                for (uint t = 0u; t < 32u; t += 4u) {
                    *reinterpret_cast<threadgroup half4*>(dst + t) = half4(float4(*reinterpret_cast<device const bfloat4*>(kp + t)));
                }
            } else {
                #pragma unroll
                for (uint t = 0u; t < 32u; t += 4u) {
                    *reinterpret_cast<threadgroup half4*>(dst + t) = half4(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step A: S_partial[16, 16] = Q[16, 64] @ KV_s[16, 64]^T via hardware MMA!
        simdgroup_float8x8 s_acc[2][2];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j)
                s_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint d = 0u; d < 8u; ++d) {
            simdgroup_half8x8 k_frag[2];
            simdgroup_load(k_frag[0], KV_s + 0u * 512u + sg * 64u + d * 8u, 512u, ulong2(0,0), true);
            simdgroup_load(k_frag[1], KV_s + 8u * 512u + sg * 64u + d * 8u, 512u, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(s_acc[i][j], q_frag[i][d], k_frag[j], s_acc[i][j]);
        }
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_store(s_acc[i][j], S_tg + sg * 256u + (i * 8u) * 16u + j * 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: Reduce 8 partial S_tg[0..7] -> S_tg[0][16, 16], then online softmax per head!
        {
            uint hr = tid_tg >> 4, kc = tid_tg & 15u;
            float tot = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) tot += S_tg[s * 256u + tid_tg];
            S_tg[tid_tg] = valid_mask[kc] ? tot : -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 16 heads (first 16 threads, each loops 16 keys — trivial!)
        if (tid_tg < 16u) {
            uint hr = tid_tg;
            float blk_max = M_tg[hr];
            #pragma unroll
            for (uint kc = 0u; kc < 16u; ++kc) blk_max = max(blk_max, S_tg[hr * 16u + kc]);
            float alpha = (L_tg[hr] > 0.0f) ? exp2((M_tg[hr] - blk_max) * LOG2E) : 0.0f;
            float l_new = L_tg[hr] * alpha;
            #pragma unroll
            for (uint kc = 0u; kc < 16u; ++kc) {
                float p = valid_mask[kc] ? exp2((S_tg[hr * 16u + kc] - blk_max) * LOG2E) : 0.0f;
                P_tg[hr * 16u + kc] = half(p);
                l_new += p;
            }
            M_tg[hr] = blk_max;
            L_tg[hr] = l_new;
            A_tg[hr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: Rescale o_acc by A_tg[hr] (store/scale/load via S_tg[sg] — zero extra TG RAM!)
        // Wait: even faster — only rescale if L_tg was > 0 (kb > 0)!
        if (kb > 0u) {
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                simdgroup_store(o_acc[0][d], S_tg + sg * 256u + 0u, 8u);
                simdgroup_store(o_acc[1][d], S_tg + sg * 256u + 64u, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint lane = tid_tg & 31u;
                // 32 lanes scale 128 floats = 4 floats/lane!
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    uint idx = lane + u * 32u;
                    uint hr = idx >> 3;
                    S_tg[sg * 256u + idx] *= A_tg[hr];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(o_acc[0][d], S_tg + sg * 256u + 0u, 8u);
                simdgroup_load(o_acc[1][d], S_tg + sg * 256u + 64u, 8u);
            }
        }

        // Step D: Hardware MMA o_acc[2][8] += P_tg[16, 16] @ KV_s[16, sg*64..sg*64+63]!
        simdgroup_half8x8 p_frag[2][2];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint k = 0u; k < 2u; ++k)
                simdgroup_load(p_frag[i][k], P_tg + (i * 8u) * 16u + k * 8u, 16u);

        #pragma unroll
        for (uint d = 0u; d < 8u; ++d) {
            simdgroup_half8x8 v0, v1;
            simdgroup_load(v0, KV_s + 0u * 512u + sg * 64u + d * 8u, 512u);
            simdgroup_load(v1, KV_s + 8u * 512u + sg * 64u + d * 8u, 512u);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_multiply_accumulate(o_acc[i][d], p_frag[i][0], v0, o_acc[i][d]);
                simdgroup_multiply_accumulate(o_acc[i][d], p_frag[i][1], v1, o_acc[i][d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Finalize: add attn_sink & normalize & write O[m, h_base..h_base+15, sg*64..sg*64+63]!
    if (tid_tg < 16u) {
        uint hr = tid_tg;
        float l_tot = L_tg[hr] + exp2((sink[h_base + hr] - M_tg[hr]) * LOG2E);
        L_tg[hr] = 1.0f / l_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = tid_tg & 31u;
    #pragma unroll
    for (uint d = 0u; d < 8u; ++d) {
        simdgroup_store(o_acc[0][d], S_tg + sg * 256u + 0u, 8u);
        simdgroup_store(o_acc[1][d], S_tg + sg * 256u + 64u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            uint idx = lane + u * 32u;
            uint hr = idx >> 3, dc = idx & 7u;
            O[(ulong(m) * P.H + (h_base + hr)) * 512u + sg * 64u + d * 8u + dc] = bfloat(S_tg[sg * 256u + idx] * L_tg[hr]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// ============================================================================
// V4 MEGA-FUSION + BW8_32T_4r (609 GB/s COLD M=5!) KERNELS
// ============================================================================

inline half fp8_e4m3_to_half_v4(uchar b) {
    uint sign = (uint(b) & 0x80u) << 8;
    uint em   = uint(b) & 0x7Fu;
    half h_norm = as_type<half>(ushort(sign | ((em + 0x40u) << 7)));
    half h_sub  = (b & 0x80u) ? -half(em) * half(0.001953125h) : half(em) * half(0.001953125h);
    return (em == 0x7Fu) ? half(0.0h) : ((em >= 8u) ? h_norm : h_sub);
}
inline half4 fp8x4_to_half4_v4(uint u) {
    return half4(fp8_e4m3_to_half_v4(uchar(u)), fp8_e4m3_to_half_v4(uchar(u >> 8)),
                 fp8_e4m3_to_half_v4(uchar(u >> 16)), fp8_e4m3_to_half_v4(uchar(u >> 24)));
}

// V7: 32T 4r u2 X1st LUT_H FP8 GEMV (M=1..8, 549-583 GB/s cold DRAM, +10-42% over V6!)
inline half4 lut_h4_v7(uint u) {
    return half4(FP8_LUT_H[u & 255u], FP8_LUT_H[(u >> 8) & 255u],
                 FP8_LUT_H[(u >> 16) & 255u], FP8_LUT_H[u >> 24]);
}

template <uint M_S>
inline void fp8_gemv_v4_impl(
    device const bfloat* X, device const uchar* W, device const uchar* S,
    device bfloat* Y, constant GemmParams& P, uint tid, uint tg
) {
    const uint rb = tg * 4u;
    if (rb >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    device const uchar* sp = S + (rb >> 5) * Kb;
    device const uchar* w0 = W + ulong(rb) * K;
    device const uchar* w1 = W + ulong(min(rb + 1u, P.N - 1u)) * K;
    device const uchar* w2 = W + ulong(min(rb + 2u, P.N - 1u)) * K;
    device const uchar* w3 = W + ulong(min(rb + 3u, P.N - 1u)) * K;

    float a0[M_S], a1[M_S], a2[M_S], a3[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { a0[m]=0; a1[m]=0; a2[m]=0; a3[m]=0; }

    const uint lk = tid * 8u, lsb = tid >> 2;
    for (uint kb = 0; kb < K; kb += 256u) {
        uint k = kb + lk;
        if (k < K) {
            float sc = decode_e8m0(sp[(kb >> 5) + lsb]);
            half4 xl[M_S], xh[M_S];
            #pragma unroll
            for (uint m = 0; m < M_S; ++m) {
                device const bfloat* xp = X + ulong(m) * K + k;
                xl[m] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)) * sc);
                xh[m] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)) * sc);
            }
            { uint2 u = *reinterpret_cast<device const uint2*>(w0 + k);
              half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
              #pragma unroll
              for (uint m = 0; m < M_S; ++m) a0[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
            { uint2 u = *reinterpret_cast<device const uint2*>(w1 + k);
              half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
              #pragma unroll
              for (uint m = 0; m < M_S; ++m) a1[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
            { uint2 u = *reinterpret_cast<device const uint2*>(w2 + k);
              half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
              #pragma unroll
              for (uint m = 0; m < M_S; ++m) a2[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
            { uint2 u = *reinterpret_cast<device const uint2*>(w3 + k);
              half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
              #pragma unroll
              for (uint m = 0; m < M_S; ++m) a3[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]), s2 = simd_sum(a2[m]), s3 = simd_sum(a3[m]);
        if (tid == 0u) {
            Y[ulong(m) * P.N + rb] = bfloat(s0);
            if (rb + 1u < P.N) Y[ulong(m) * P.N + rb + 1u] = bfloat(s1);
            if (rb + 2u < P.N) Y[ulong(m) * P.N + rb + 2u] = bfloat(s2);
            if (rb + 3u < P.N) Y[ulong(m) * P.N + rb + 3u] = bfloat(s3);
        }
    }
}

#define DEF_FP8_V4(M) \
kernel void fp8_gemv_v4_m##M(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GemmParams& P [[buffer(4)]], \
    uint tid [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    fp8_gemv_v4_impl<M>(X, W, S, Y, P, tid, tg); \
}
DEF_FP8_V4(1)
DEF_FP8_V4(2)
DEF_FP8_V4(3)
DEF_FP8_V4(4)
DEF_FP8_V4(5)
DEF_FP8_V4(6)
DEF_FP8_V4(7)
DEF_FP8_V4(8)

// V7: 32T 4r u2 X1st LUT_H for wo_a (M=1..8), grid: (1024/4=256, 8, 1), TG: (32, 1, 1)
template <uint M_S>
inline void wo_a_v4_impl(
    device const bfloat* O, device const uchar* W, device const uchar* S,
    device bfloat* Y, constant GroupParams& P, uint tid, uint2 tg
) {
    const uint g = tg.y, rb = tg.x * 4u;
    if (g >= P.G || rb >= P.R) return;
    const uint D = P.D, Db = D >> 5;
    const uint gr0 = g * P.R + rb;
    device const uchar* sp = S + (gr0 >> 5) * Db;
    device const uchar* w0 = W + ulong(gr0) * D;
    device const uchar* w1 = W + ulong(gr0 + 1u) * D;
    device const uchar* w2 = W + ulong(gr0 + 2u) * D;
    device const uchar* w3 = W + ulong(gr0 + 3u) * D;

    float a0[M_S], a1[M_S], a2[M_S], a3[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { a0[m]=0; a1[m]=0; a2[m]=0; a3[m]=0; }

    const uint lk = tid * 8u, lsb = tid >> 2;
    const ulong o_stride = ulong(P.G) * D;
    for (uint kb = 0; kb < D; kb += 256u) {
        uint k = kb + lk;
        float sc = decode_e8m0(sp[(kb >> 5) + lsb]);
        half4 xl[M_S], xh[M_S];
        #pragma unroll
        for (uint m = 0; m < M_S; ++m) {
            device const bfloat* op = O + ulong(m) * o_stride + ulong(g) * D + k;
            xl[m] = half4(float4(*reinterpret_cast<device const bfloat4*>(op)) * sc);
            xh[m] = half4(float4(*reinterpret_cast<device const bfloat4*>(op + 4u)) * sc);
        }
        { uint2 u = *reinterpret_cast<device const uint2*>(w0 + k);
          half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) a0[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
        { uint2 u = *reinterpret_cast<device const uint2*>(w1 + k);
          half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) a1[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
        { uint2 u = *reinterpret_cast<device const uint2*>(w2 + k);
          half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) a2[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
        { uint2 u = *reinterpret_cast<device const uint2*>(w3 + k);
          half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) a3[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
    }
    const uint out_N = P.G * P.R;
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]), s2 = simd_sum(a2[m]), s3 = simd_sum(a3[m]);
        if (tid == 0u) {
            Y[ulong(m) * out_N + gr0 + 0u] = bfloat(s0);
            Y[ulong(m) * out_N + gr0 + 1u] = bfloat(s1);
            Y[ulong(m) * out_N + gr0 + 2u] = bfloat(s2);
            Y[ulong(m) * out_N + gr0 + 3u] = bfloat(s3);
        }
    }
}
#define DEF_WOA_V4(M) \
kernel void wo_a_fp8_v4_m##M(device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GroupParams& P [[buffer(4)]], \
    uint tid [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    wo_a_v4_impl<M>(O, W, S, Y, P, tid, tg); \
}
DEF_WOA_V4(1)
DEF_WOA_V4(2)
DEF_WOA_V4(3)
DEF_WOA_V4(4)
DEF_WOA_V4(5)
DEF_WOA_V4(6)
DEF_WOA_V4(7)
DEF_WOA_V4(8)

// V7: 32T 2r u2 X1st LUT_H for shared W1+W3+SwiGLU (M=2..8), grid: (2304/2=1152, 1, 1), TG: (32, 1, 1)
template <uint M_S>
inline void shared_w13_v4_impl(
    device const bfloat* X,
    device const uchar* W1, device const uchar* S1,
    device const uchar* W3, device const uchar* S3,
    device bfloat* Y, constant MoeParams& P, uint tid, uint tg
) {
    const uint r0 = tg * 2u, r1 = r0 + 1u;
    if (r0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    device const uchar* s1p = S1 + (r0 >> 5) * Kb;
    device const uchar* s3p = S3 + (r0 >> 5) * Kb;
    device const uchar* w1_0 = W1 + ulong(r0) * K, *w1_1 = W1 + ulong(r1) * K;
    device const uchar* w3_0 = W3 + ulong(r0) * K, *w3_1 = W3 + ulong(r1) * K;

    float g0[M_S], g1[M_S], u0[M_S], u1[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { g0[m]=0; g1[m]=0; u0[m]=0; u1[m]=0; }

    const uint lk = tid * 8u, lsb = tid >> 2;
    for (uint kb = 0; kb < K; kb += 256u) {
        uint k = kb + lk;
        float sc1 = decode_e8m0(s1p[(kb >> 5) + lsb]);
        float sc3 = decode_e8m0(s3p[(kb >> 5) + lsb]);
        bfloat4 xl[M_S], xh[M_S];
        #pragma unroll
        for (uint m = 0; m < M_S; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            xl[m] = *reinterpret_cast<device const bfloat4*>(xp);
            xh[m] = *reinterpret_cast<device const bfloat4*>(xp + 4u);
        }
        { uint2 q = *reinterpret_cast<device const uint2*>(w1_0 + k);
          float4 wl = float4(lut_h4_v7(q.x)) * sc1, wh = float4(lut_h4_v7(q.y)) * sc1;
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) g0[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q = *reinterpret_cast<device const uint2*>(w1_1 + k);
          float4 wl = float4(lut_h4_v7(q.x)) * sc1, wh = float4(lut_h4_v7(q.y)) * sc1;
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) g1[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q = *reinterpret_cast<device const uint2*>(w3_0 + k);
          float4 wl = float4(lut_h4_v7(q.x)) * sc3, wh = float4(lut_h4_v7(q.y)) * sc3;
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) u0[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q = *reinterpret_cast<device const uint2*>(w3_1 + k);
          float4 wl = float4(lut_h4_v7(q.x)) * sc3, wh = float4(lut_h4_v7(q.y)) * sc3;
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) u1[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
    }
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float sg0 = simd_sum(g0[m]), su0 = simd_sum(u0[m]);
        float sg1 = simd_sum(g1[m]), su1 = simd_sum(u1[m]);
        if (tid == 0u) {
            if (P.swiglu_limit > 0.0f) {
                sg0 = min(sg0, P.swiglu_limit); su0 = clamp(su0, -P.swiglu_limit, P.swiglu_limit);
                sg1 = min(sg1, P.swiglu_limit); su1 = clamp(su1, -P.swiglu_limit, P.swiglu_limit);
            }
            Y[ulong(m) * P.N + r0] = bfloat((sg0 / (1.0f + exp(-sg0))) * su0);
            if (r1 < P.N) Y[ulong(m) * P.N + r1] = bfloat((sg1 / (1.0f + exp(-sg1))) * su1);
        }
    }
}
#define DEF_SH13_V4(M) \
kernel void shared_w13_v4_m##M(device const bfloat* X [[buffer(0)]], \
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]], \
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]], \
    device bfloat* Y [[buffer(5)]], constant MoeParams& P [[buffer(6)]], \
    uint tid [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    shared_w13_v4_impl<M>(X, W1, S1, W3, S3, Y, P, tid, tg); \
}
DEF_SH13_V4(1)
DEF_SH13_V4(2)
DEF_SH13_V4(3)
DEF_SH13_V4(4)
DEF_SH13_V4(5)
DEF_SH13_V4(6)
DEF_SH13_V4(7)
DEF_SH13_V4(8)

// 2. MEGA-FUSED hc_post_rms_pre_norm (replaces hc_post_residual + hc_rms_only + hc_pre_rmsnorm + 2 barriers!)
// Grid: (M, 1, 1), TG: (256, 1, 1) -> each thread processes 5 bfloat4 chunks = 20 dims (5120 total!)
kernel void hc_post_rms_pre_norm(
    device const bfloat* sub_out    [[buffer(0)]], // [M, 5120]
    device const bfloat* residual   [[buffer(1)]], // [M, 4, 5120]
    device const float*  post_mix   [[buffer(2)]], // [M, 4]
    device const float*  comb_mix   [[buffer(3)]], // [M, 4, 4]
    device const float*  next_pre   [[buffer(4)]], // [M, 4]
    device const bfloat* next_nw    [[buffer(5)]], // [5120]
    device bfloat*       out_h      [[buffer(6)]], // [M, 4, 5120]
    device float*        out_invrms [[buffer(7)]], // [M] (for next hc_dots!)
    device bfloat*       out_x      [[buffer(8)]], // [M, 5120] (for next sublayer!)
    constant NormParams& P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D; // 5120
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    ulong hbase = ulong(m) * 4u * D;
    device const bfloat* sp  = sub_out + ulong(m) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    float4 x_cache[5];
    float sum_sq_h = 0.0f;
    float sum_sq_x = 0.0f;

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 s  = float4(*reinterpret_cast<device const bfloat4*>(sp + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);

        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        x_cache[it] = xv;
        sum_sq_x += dot(xv, xv);
    }

    threadgroup float sh_h[8], sh_x[8];
    float sgh = simd_sum(sum_sq_h);
    float sgx = simd_sum(sum_sq_x);
    if ((tid & 31u) == 0u) { sh_h[tid >> 5] = sgh; sh_x[tid >> 5] = sgx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) { th += sh_h[i]; tx += sh_x[i]; }
        out_invrms[m] = rsqrt(th / float(4u * D) + P.eps);
        sh_x[0] = rsqrt(tx / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = sh_x[0];
    device bfloat* xp = out_x + ulong(m) * D;
    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 nw = float4(*reinterpret_cast<device const bfloat4*>(next_nw + d));
        *reinterpret_cast<device bfloat4*>(xp + d) = bfloat4(nw * (x_cache[it] * inv_x));
    }
}

// 3. MEGA-FUSED kv_norm + forward RoPE + window_kv_write!
// Grid: (M, 1, 1), TG: (128, 1, 1) -> each thread handles 1 bfloat4 (4 dims) of D=512!
struct KvFusedParams { uint M; uint start_pos; uint win_size; uint write_ring_start; float eps; uint trunk_len; uint leaf_depth; uint use_rows; };
kernel void kv_norm_rope_win_write(
    device const bfloat* kv_in   [[buffer(0)]], // [M, 512]
    device const bfloat* kv_nw   [[buffer(1)]], // [512]
    device const float*  freqs   [[buffer(2)]], // [max_seq, 64]
    device bfloat*       kv_norm [[buffer(3)]], // [M, 512]
    device bfloat*       win_kv  [[buffer(4)]], // [128, 512]
    constant KvFusedParams& P    [[buffer(5)]],
    device bfloat*       win_kv1 [[buffer(6)]], // spare lane ring when P.use_rows
    device const RowDesc* rows   [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],   // 0..127
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    RowDesc R;
    if (P.use_rows) R = rows[m];
    else {
        R.lane = 0u; R.r = m;
        R.pos = (P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + P.leaf_depth) : (P.start_pos + m);
        R.kv_out_row = m;
        R.ring_write = (m >= P.write_ring_start) ? 1u : 0u;
    }
    uint d = tid * 4u;
    float4 v = float4(*reinterpret_cast<device const bfloat4*>(kv_in + ulong(m) * 512u + d));
    float sq = simd_sum(dot(v, v));
    threadgroup float sb[4];
    if ((tid & 31u) == 0u) sb[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) sb[0] = rsqrt((sb[0] + sb[1] + sb[2] + sb[3]) / 512.0f + P.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 nw = float4(*reinterpret_cast<device const bfloat4*>(kv_nw + d));
    float4 y  = nw * (v * sb[0]);
    // Apply forward RoPE to last 64 dims (d >= 448, i.e., tid >= 112 -> 2 pairs per thread!)
    bool is_leaf = (!P.use_rows && P.trunk_len > 0u && m >= P.trunk_len);
    uint eff_pos = P.use_rows ? R.pos : (is_leaf ? (P.start_pos + P.leaf_depth) : (P.start_pos + m));
    if (d >= 448u) {
        uint pos = eff_pos;
        uint roff = d - 448u; // 0, 4, 8, ..., 60
        device const float* fp = freqs + ulong(pos) * 64u + roff;
        float c0 = fp[0], s0 = fp[1], c1 = fp[2], s1 = fp[3];
        // Round to bfloat before RoPE? Match original: rmsnorm wrote bfloat then rope_apply read bfloat!
        bfloat4 yb = bfloat4(y);
        float x0 = float(yb.x), x1 = float(yb.y), x2 = float(yb.z), x3 = float(yb.w);
        y = float4(x0 * c0 - x1 * s0, x0 * s0 + x1 * c0, x2 * c1 - x3 * s1, x2 * s1 + x3 * c1);
    }
    bfloat4 out4 = bfloat4(y);
    uint out_row = P.use_rows ? R.kv_out_row : m;
    *reinterpret_cast<device bfloat4*>(kv_norm + ulong(out_row) * 512u + d) = out4;
    // Uncommitted rows live in unused space beyond the logical window.
    if (P.use_rows ? (R.ring_write != 0u) : (m >= P.write_ring_start)) {
        uint slot = (P.use_rows ? R.pos : (P.start_pos + m)) & (P.win_size - 1u);
        device bfloat* ring = (P.use_rows && R.lane != 0u) ? win_kv1 : win_kv;
        *reinterpret_cast<device bfloat4*>(ring + ulong(slot) * 512u + d) = out4;
    }
}

// 4. V4 8-SG Split-K Decode CSA2 Attention WITH FUSED INVERSE-ROPE EPILOGUE!
// Eliminates rope_apply(inverse=1) + 40 full GPU barriers!
kernel void csa2_sparse_attn_decode_v4(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]],
    device const float*  freqs    [[buffer(5)]], // [max_seq, 64]
    device bfloat*       O        [[buffer(6)]],
    constant AttnParams& P        [[buffer(7)]],
    device const bfloat* alt_ckv  [[buffer(8)]],
    device const bfloat* comp_kv1 [[buffer(9)]],
    device const RowDesc* rows    [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;

    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    bool is_leaf = (!P.use_rows && P.trunk_len > 0u && m >= P.trunk_len);
    uint cur_pos = P.use_rows ? rows[m].pos : (is_leaf ? (P.start_pos + P.leaf_depth) : (P.start_pos + m));
    if(!P.use_rows && P.stop_at && cur_pos+1u>=P.stop_at)return;
    uint win_base = P.win_base_pos, win_buf_base = 0u, row_topk = P.topk_comp;
    uint topk_stride = P.topk_stride ? P.topk_stride : P.topk_comp;
    device const bfloat* ckv = comp_kv;
    if (P.use_rows) {
        RowDesc R = rows[m];
        win_base = R.win_start_pos; win_buf_base = R.win_buf_base;
        row_topk = (P.ratio > 0u) ? min(P.topk_comp, (R.lane_start + R.lane_rows) / P.ratio) : 0u;
        if (R.lane != 0u) ckv = comp_kv1;
    }
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (P.is_prefill) win_start = max(win_start, win_base);
    uint win_mask = 255u;

    for (uint pos = win_start + sg; pos <= cur_pos; pos += 8u) {
        uint kv_slot = (is_leaf && pos == cur_pos) ? ((P.start_pos + m) & win_mask) : (P.is_prefill ? (pos - win_base + win_buf_base) : (pos & win_mask));
        device const bfloat* kp = win_kv + ulong(kv_slot) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E);
        float p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }

    if (row_topk > 0u) {
        device const int* idxs = comp_idx + ulong(m) * topk_stride;
        for (uint t = sg; t < row_topk; t += 8u) {
            int ci = idxs[t];
            if (ci < 0) continue;
            device const bfloat* kp = (is_leaf && uint(ci) == P.alt_comp_pos) ? (alt_ckv + ulong(m - P.trunk_len) * 512u + lane * 16u) : (ckv + ulong(ci) * 512u + lane * 16u);
            float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
            float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
            float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
            float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
            float nm = max(m_max, score);
            float alpha = exp2((m_max - nm) * LOG2E);
            float p = exp2((score - nm) * LOG2E);
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
            m_max = nm;
        }
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 512];
    if (lane == 0u) { tg_m[sg] = m_max; tg_l[sg] = l_sum; }
    threadgroup float* my_o = tg_o + sg * 512u + lane * 16u;
    *reinterpret_cast<threadgroup float4*>(my_o + 0u)  = a0;
    *reinterpret_cast<threadgroup float4*>(my_o + 4u)  = a1;
    *reinterpret_cast<threadgroup float4*>(my_o + 8u)  = a2;
    *reinterpret_cast<threadgroup float4*>(my_o + 12u) = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_max = sink[h];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) g_max = max(g_max, tg_m[s]);
        float g_l = exp2((sink[h] - g_max) * LOG2E);
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            float w = (tg_l[s] > 0.0f) ? exp2((tg_m[s] - g_max) * LOG2E) : 0.0f;
            g_l += tg_l[s] * w;
            threadgroup const float* so = tg_o + s * 512u + lane * 16u;
            o0 += (*reinterpret_cast<threadgroup const float4*>(so + 0u))  * w;
            o1 += (*reinterpret_cast<threadgroup const float4*>(so + 4u))  * w;
            o2 += (*reinterpret_cast<threadgroup const float4*>(so + 8u))  * w;
            o3 += (*reinterpret_cast<threadgroup const float4*>(so + 12u)) * w;
        }
        float inv_l = 1.0f / g_l;
        o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
        // Fused Inverse RoPE on lanes 28..31 (dims 448..511)!
        if (lane >= 28u) {
            uint roff = (lane - 28u) * 16u;
            device const float* fp = freqs + ulong(cur_pos) * 64u + roff;
            auto inv_rot4 = [](float4 v, device const float* f) -> float4 {
                float c0=f[0], s0=-f[1], c1=f[2], s1=-f[3];
                return float4(v.x*c0 - v.y*s0, v.x*s0 + v.y*c0, v.z*c1 - v.w*s1, v.z*s1 + v.w*c1);
            };
            o0 = inv_rot4(o0, fp + 0u);
            o1 = inv_rot4(o1, fp + 4u);
            o2 = inv_rot4(o2, fp + 8u);
            o3 = inv_rot4(o3, fp + 12u);
        }
        device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
        *reinterpret_cast<device bfloat4*>(op + 0u)  = bfloat4(o0);
        *reinterpret_cast<device bfloat4*>(op + 4u)  = bfloat4(o1);
        *reinterpret_cast<device bfloat4*>(op + 8u)  = bfloat4(o2);
        *reinterpret_cast<device bfloat4*>(op + 12u) = bfloat4(o3);
    }
}

// 5. MEGA-FUSED moe_gate_select_and_dedup (for 2 <= M <= 8, 1 TG = M simdgroups, 100% TG RAM dedup!)
// Replaces moe_gate_select_topk (12.6us) + barrier + mxfp4_moe_dedup_build (31.8us) => ONE ~5us kernel!
kernel void moe_gate_select_and_dedup(
    device const float* scores   [[buffer(0)]], // [M, 384]
    device const float* bias     [[buffer(1)]], // [384]
    device DedupExp*    dedup    [[buffer(2)]], // [64]
    device uint*        ind_w13  [[buffer(3)]], // [3]
    device uint*        ind_w2   [[buffer(4)]], // [3]
    constant MoeGateParams& P    [[buffer(5)]], // M <= 8, E=384, topk=6
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[simdgroup_index_in_threadgroup]] // 0..M-1
) {
    threadgroup float b_all[12 * 384]; // 18 KB (M <= 12)
    threadgroup uint  tg_exp[72];
    threadgroup float tg_w[72];

    if (m < P.M) {
        device const float* sc = scores + ulong(m) * P.E;
        threadgroup float* b_arr = b_all + m * 384u;
        for (uint e = lane; e < P.E; e += 32u) b_arr[e] = sc[e] + bias[e];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint top_e[6];
        float top_s[6];
        for (uint k = 0; k < P.topk; ++k) {
            float best_b = -1e30f;
            uint best_e = 0u;
            for (uint e = lane; e < P.E; e += 32u) {
                float v = b_arr[e];
                if (v > best_b) { best_b = v; best_e = e; }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ob = simd_shuffle_down(best_b, off);
                uint  oe = simd_shuffle_down(best_e, off);
                if (ob > best_b || (ob == best_b && oe < best_e)) { best_b = ob; best_e = oe; }
            }
            best_e = simd_broadcast(best_e, 0u);
            if (lane == 0u) {
                top_e[k] = best_e;
                top_s[k] = sc[best_e];
                b_arr[best_e] = -1e30f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float denom = 1e-20f;
            for (uint k = 0; k < P.topk; ++k) denom += top_s[k];
            for (uint k = 0; k < P.topk; ++k) {
                uint pid = m * P.topk + k;
                tg_exp[pid] = top_e[k];
                tg_w[pid]   = (top_s[k] / denom) * P.route_scale;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m == 0u && lane == 0u) {
        uint npairs = P.M * P.topk;
        threadgroup uint u_exp[72];
        threadgroup uint u_cnt[72];
        uint n_uniq = 0u;
        for (uint i = 0u; i < npairs; ++i) {
            uint e = tg_exp[i];
            uint slot = n_uniq;
            for (uint j = 0u; j < n_uniq; ++j) {
                if (u_exp[j] == e) { slot = j; break; }
            }
            if (slot == n_uniq) {
                u_exp[slot] = e;
                u_cnt[slot] = 0u;
                dedup[slot].exp_id = e;
                ++n_uniq;
            }
            uint c = u_cnt[slot];
            if (c < 12u) {
                dedup[slot].tok[c]     = i / P.topk;
                dedup[slot].pair_id[c] = i;
                dedup[slot].w[c]       = tg_w[i];
                u_cnt[slot] = c + 1u;
            }
        }
        for (uint j = 0u; j < n_uniq; ++j) dedup[j].count = u_cnt[j];
        ind_w13[0] = 2304u / 2u; ind_w13[1] = n_uniq; ind_w13[2] = 1u;
        ind_w2[0]  = 5120u / 2u; ind_w2[1]  = n_uniq; ind_w2[2]  = 1u;
    }
}


// ============================================================================
// V5 PREFILL MMA KERNELS:
//   1. indexer_scores_mma: [32, 128] x [64, 128]^T via simdgroup_matrix (6.5x faster!)
//   2. csa2_sparse_attn_prefill_mma_v2: 8 heads/TG, 2-pass zero-rescale pure MMA!
//   3. fp8_gemv_wq_b_rope_m1 / v4_rope_m2..8: fused forward RoPE in wq_b epilogue!
// ============================================================================

// 1. Hardware MMA indexer_scores: Q[M, 32, 128] x K[comp_len, 128]^T -> relu * w -> sum_h -> scores[M, comp_len]
// Grid: (ceil(comp_len / 64), M, 1), TG: (128, 1, 1) (4 simdgroups, each computes 16 heads x 32 keys!)
kernel void indexer_scores_mma(
    device const bfloat* Q       [[buffer(0)]], // [M, 32, 128]
    device const bfloat* K       [[buffer(1)]], // [comp_len, 128]
    device const bfloat* weights [[buffer(2)]], // [M, 32]
    device float*        scores  [[buffer(3)]], // [M, comp_len]
    constant IndexerParams& P    [[buffer(4)]],
    device const bfloat* alt_K   [[buffer(5)]],
    device const bfloat* K1      [[buffer(6)]], // spare lane index keys when use_rows
    device const RowDesc* rows   [[buffer(7)]],
    uint tid_tg [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint2 tg    [[threadgroup_position_in_grid]] // (k_blk, m)
) {
    const uint m = tg.y;
    const uint t_base = tg.x * 64u;
    if (m >= P.M) return;
    RowDesc R;
    uint cur_pos, row_comp_len, score_stride;
    device const bfloat* Krow = K;
    if (P.use_rows) {
        R = rows[m];
        cur_pos = R.pos;
        row_comp_len = (R.lane_start + R.lane_rows) / P.ratio;
        score_stride = P.score_stride ? P.score_stride : row_comp_len;
        if (R.lane != 0u) Krow = K1;
    } else {
        const bool is_leaf0 = (P.trunk_len > 0u && m >= P.trunk_len);
        cur_pos = is_leaf0 ? (P.start_pos + P.leaf_depth) : (P.start_pos + m);
        row_comp_len = P.comp_len;
        score_stride = P.score_stride ? P.score_stride : P.comp_len;
    }
    if (t_base >= row_comp_len) return;

    // Causal bound: if entire 64-key block is strictly future, write -inf and return immediately!
    const bool is_leaf = (!P.use_rows && P.trunk_len > 0u && m >= P.trunk_len);
    const uint max_valid_t = (cur_pos + 1u) / P.ratio; // valid t satisfy (t+1)*ratio <= cur_pos+1 => t < max_valid_t
    if (t_base >= max_valid_t) {
        if (tid_tg < 64u && t_base + tid_tg < row_comp_len) {
            scores[ulong(m) * score_stride + (t_base + tid_tg)] = -1e30f;
        }
        return;
    }

    // 16 KB aliased scratch: loop uses Qs[32, 32](2KB) + Ks[64, 32](4KB) = 6KB; epilogue uses Ds[32, 64](8KB)!
    threadgroup float scratch[32u * 64u]; // 8 KB
    threadgroup half* Qs = reinterpret_cast<threadgroup half*>(scratch);          // 32 x 32 = 2 KB
    threadgroup half* Ks = Qs + 32u * 32u;                                        // 64 x 32 = 4 KB
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u; // 2 x 2 sgs, each 16x32!

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const bfloat* qm = Q + ulong(m) * (32u * 128u);
    for (uint d_base = 0u; d_base < 128u; d_base += 32u) {
        // Load Qs[32, 32] with 128 threads -> 8 halfs/thread!
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            device const bfloat* qp = qm + row * 128u + d_base + col;
            threadgroup half* dst = Qs + row * 32u + col;
            *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(qp)));
            *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)));
        }
        // Load Ks[64, 32] with 128 threads -> 16 halfs/thread!
        {
            uint row = tid_tg >> 1, col = (tid_tg & 1u) * 16u;
            uint gt = t_base + row;
            threadgroup half* dst = Ks + row * 32u + col;
            if (gt < row_comp_len) {
                device const bfloat* kp = (is_leaf && gt == P.alt_comp_pos) ? (alt_K + ulong(m - P.trunk_len) * 128u + d_base + col) : (Krow + ulong(gt) * 128u + d_base + col);
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u)
                    *reinterpret_cast<threadgroup half4*>(dst + u) = half4(float4(*reinterpret_cast<device const bfloat4*>(kp + u)));
            } else {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) *reinterpret_cast<threadgroup half4*>(dst + u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint dd = 0u; dd < 32u; dd += 8u) {
            simdgroup_half8x8 qf[2], kf[4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(qf[i], Qs + (sg_m * 16u + i * 8u) * 32u + dd, 32u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(kf[j], Ks + (sg_n * 32u + j * 8u) * 32u + dd, 32u, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], qf[i], kf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store [32, 64] into scratch (8 KB) and reduce over h=0..31 with relu * weights!
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 16u + i * 8u) * 64u + (sg_n * 32u + j * 8u), 64u);
    threadgroup float w_sh[32];
    if (tid_tg < 32u) w_sh[tid_tg] = float(weights[ulong(m) * 32u + tid_tg]) * P.weight_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 64 keys: first 64 threads each sum 32 heads!
    if (tid_tg < 64u) {
        uint gt = t_base + tid_tg;
        if (gt < row_comp_len) {
            if (gt >= max_valid_t) {
                scores[ulong(m) * score_stride + gt] = -1e30f;
            } else {
                float s = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < 32u; ++h) {
                    float d = scratch[h * 64u + tid_tg];
                    s += max(d, 0.0f) * w_sh[h];
                }
                scores[ulong(m) * score_stride + gt] = (gt < max_valid_t) ? (s * P.weight_scale) : -1e30f;
            }
        }
    }
}

// 2. Hardware MMA MQA-64 Prefill CSA2 Attention (ZERO-RESCALE 2-PASS PURE MMA!)
// Grid: (8, M, 1) -> each TG handles 8 heads! TG: (128, 1, 1) -> 4 simdgroups, each owns 8 heads x 128 dims!
// Wait: to keep TG RAM <= 18 KB (high occupancy: 2 TGs/core!), we stream K in blocks of 32 keys
// and store ONLY P_all[8, 640] in half (10 KB) + M/L per head!
// Pass 1: S_blk[8, 32] = Q @ K_blk^T (MMA!), update online max & store S_blk -> S_all[8, 640] (half? No: float max-shifted or 2-pass!)
// Even better: total TG RAM = 10 KB (P_all half[8, 640]) + 8 KB (KV_s half[8, 512]) + 4 KB (S_tg float[4, 8, 32]) = 22 KB!
// Wait: if we store S_all as float[8, 640] = 20 KB, plus KV_s[8, 512] = 8 KB = 28 KB (fits in 32 KB!).
// Even BETTER: stream D in 64-dim chunks during Pass 1 (Q_s[8, 64] = 1KB, K_s[32, 64] = 4KB) ->
//   ONLY 5 KB for Q/K tiles + 20 KB for S_all = 25 KB, ZERO sync across SGs because each SG computes 8 keys!
// WAIT A SECOND!! STOP AND ADMIRE THAT!!
// 4 simdgroups, each computes 8 heads x 16 keys of a 64-key block (NO cross-SG reduction at all!!)!
// Let's check:
//   Pass 1: Q[8, 512] loaded ONCE into Q_s[8, 512] (8 KB half!)
//           Loop over total_keys in chunks of 32 keys (4 sgs x 8 keys each!):
//           Each sg loads K_s[sg][8, 64] or all 4 sgs share K_s[32, 64] (4 KB) across 8 d-chunks of 64!
//           Each sg accumulates s_acc[1][1] (8 heads x 8 keys!) across ALL 512 dims with ZERO cross-SG barrier!
//           Writes its exact float[8, 8] directly into S_all[8, 640] (20 KB)!
//   Total TG RAM: Q_s(8KB) + K_s(4KB) + S_all(20KB) = 32 KB (EXACT FIT!) -> wait, alias Q_s(8KB) with V_s(8KB) in Pass 2!
//   Even leaner: store S_all in half? No, float S_all[8, 640] = 20,480 B; Q_s[8, 512] = 8,192 B; K_s[32, 32] = 2,048 B -> TOTAL = 30,720 B (< 32,768 B!!)!
//   Pass 2: Exact softmax of S_all[8, 640] -> half P_all[8, 640] (10 KB, in-place over S_all!)
//           Loop over total_keys in chunks of 16 keys:
//           Load KV_s[16, 512] (16 KB, reusing Q_s(8KB) + upper half of S_all(10KB)!)
//           4 simdgroups each own 128 dims (16 x 8-dim tiles -> o_acc[16] = 32 floats/thread, ZERO spill!)
//           Each sg computes o_acc[0..15] += P_all[8, 16] @ KV_s[16, sg*128..sg*128+127] (PURE MMA, ZERO RESCALE!)
//           At end: store o_acc directly to O (WITH FUSED INVERSE ROPE ON sg==3, dims 448..511)!!
kernel void csa2_sparse_attn_prefill_mma_v2(
    device const bfloat* Q        [[buffer(0)]], // [M, 64, 512]
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]], // [64]
    device const float*  freqs    [[buffer(5)]], // [max_seq, 64] (fused inv-RoPE!)
    device bfloat*       O        [[buffer(6)]], // [M, 64, 512]
    constant AttnParams& P        [[buffer(7)]],
    uint tid_tg [[thread_index_in_threadgroup]], // 0..127
    uint sg     [[simdgroup_index_in_threadgroup]], // 0..3
    uint2 tg    [[threadgroup_position_in_grid]]    // (head_blk 0..7, m 0..M-1)
) {
    const uint h_base = tg.x * 8u;
    const uint m = tg.y;
    if (h_base >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;

    // Total TG RAM: 30,720 bytes (fits cleanly in 32 KB!)
    // Pass 1 layout: S_all[8 * 640] (20,480 B) | Q_s[8 * 512] (8,192 B) | K_s[32 * 32] (2,048 B)
    // Pass 2 layout: P_all[8 * 640] (10,240 B) | KV_s[16 * 512] (16,384 B) | Out_s[4 * 64] (1,024 B)
    threadgroup uchar raw_tg[30720];
    threadgroup float* S_all = reinterpret_cast<threadgroup float*>(raw_tg);             // [8, 640] (0..20479)
    threadgroup half*  Q_s   = reinterpret_cast<threadgroup half*>(raw_tg + 20480u);     // [8, 512] (20480..28671)
    threadgroup half*  K_s   = reinterpret_cast<threadgroup half*>(raw_tg + 28672u);     // [32, 32] (28672..30719)

    // Load Q[m, h_base..h_base+7, 0..511] scaled by P.scale ONCE into Q_s!
    {
        const float sc = P.scale;
        for (uint idx = tid_tg * 4u; idx < 8u * 512u; idx += 128u * 4u) {
            uint hr = idx >> 9, dc = idx & 511u;
            device const bfloat* qp = Q + (ulong(m) * P.H + (h_base + hr)) * 512u + dc;
            *reinterpret_cast<threadgroup half4*>(Q_s + idx) = half4(float4(*reinterpret_cast<device const bfloat4*>(qp)) * sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cur_pos = P.start_pos + m;
    const uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    const uint win_cnt = cur_pos + 1u - win_start;
    const uint win_mask = 255u;
    const uint total_keys = min(win_cnt + P.topk_comp, 640u);
    device const int* idxs = (P.topk_comp > 0u) ? (comp_idx + ulong(m) * P.topk_comp) : nullptr;

    // PASS 1: Compute exact S_all[8, total_keys] = Q_s[8, 512] @ K^T via hardware MMA!
    // Process 32 keys per outer iter (each of 4 simdgroups owns 8 keys -> ZERO cross-SG reduction!)
    for (uint kb = 0u; kb < total_keys; kb += 32u) {
        uint n_blk = min(32u, total_keys - kb);
        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // Precompute key pointers/validity for this 32-key block in registers per thread?
        // 128 threads load K_s[32, 32] = 8 halfs/thread!
        uint k_row = tid_tg >> 2;          // 0..31
        uint d_in  = (tid_tg & 3u) * 8u;   // 0, 8, 16, 24
        device const bfloat* k_base_ptr = nullptr;
        bool k_ok = false;
        if (k_row < n_blk) {
            uint ki = kb + k_row;
            if (ki < win_cnt) {
                uint pos = win_start + ki;
                uint slot = P.is_prefill ? pos : (pos & win_mask);
                k_base_ptr = win_kv + ulong(slot) * 512u;
                k_ok = true;
            } else {
                int ci = idxs[ki - win_cnt];
                if (ci >= 0) { k_base_ptr = comp_kv + ulong(ci) * 512u; k_ok = true; }
            }
        }

        for (uint d_base = 0u; d_base < 512u; d_base += 32u) {
            threadgroup half* dst = K_s + k_row * 32u + d_in;
            if (k_ok) {
                device const bfloat* kp = k_base_ptr + d_base + d_in;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(kp)));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(kp + 4u)));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint dd = 0u; dd < 32u; dd += 8u) {
                simdgroup_half8x8 qf, kf;
                simdgroup_load(qf, Q_s + d_base + dd, 512u);
                simdgroup_load(kf, K_s + (sg * 8u) * 32u + dd, 32u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(s_acc, qf, kf, s_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Store 8x8 tile into S_all[8, 640] at column kb + sg*8!
        if (kb + sg * 8u < total_keys) {
            simdgroup_store(s_acc, S_all + kb + sg * 8u, 640u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mask invalid sparse keys (ci < 0) to -1e30f before softmax
    for (uint ki = tid_tg; ki < total_keys; ki += 128u) {
        bool valid = true;
        if (ki >= win_cnt) { valid = (idxs[ki - win_cnt] >= 0); }
        if (!valid) {
            #pragma unroll
            for (uint hr = 0u; hr < 8u; ++hr) S_all[hr * 640u + ki] = -1e30f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // EXACT SOFTMAX (including attn_sink!) -> overwrite into half P_all[8, 640] (bytes 0..10239)!
    // Wait: to avoid overwriting S_all while reading it, each head hr=0..7 is handled by 16 threads,
    // first compute max & l_sum for all 8 heads into tg_max[8]/tg_invl[8], barrier, then write half P_all into raw_tg[20480..30719] (10,240B)!!
    // WAIT: raw_tg[20480..30719] IS 10,240 BYTES = EXACT SIZE OF P_all[8, 640]!!
    // And then raw_tg[0..16383] IS 16,384 BYTES = EXACT SIZE OF KV_s[16, 512]!!
    // ZERO OVERLAP!! ZERO EXTRA BYTES!!
    threadgroup half*  P_all = reinterpret_cast<threadgroup half*>(raw_tg + 20480u); // [8, 640] (20480..30719)
    threadgroup half*  KV_s  = reinterpret_cast<threadgroup half*>(raw_tg);          // [16, 512] (0..16383)
    threadgroup float* Out_s = reinterpret_cast<threadgroup float*>(raw_tg + 16384u);// 4096 B (16384..20479)

    // 128 threads = 8 heads x 16 threads/head? Simpler: 4 simdgroups loop 2 heads each (32 lanes/head = exact simd_max & simd_sum!)
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint hr = sg * 2u + pass;
        uint lane = tid_tg & 31u;
        float mx = sink[h_base + hr];
        for (uint ki = lane; ki < total_keys; ki += 32u) mx = max(mx, S_all[hr * 640u + ki]);
        mx = simd_max(mx);
        float ls = 0.0f;
        for (uint ki = lane; ki < total_keys; ki += 32u) ls += exp2((S_all[hr * 640u + ki] - mx) * LOG2E);
        ls = simd_sum(ls) + exp2((sink[h_base + hr] - mx) * LOG2E);
        float inv_l = 1.0f / ls;
        for (uint ki = lane; ki < total_keys; ki += 32u) {
            P_all[hr * 640u + ki] = half(exp2((S_all[hr * 640u + ki] - mx) * LOG2E) * inv_l);
        }
        // Zero pad up to next multiple of 16 so MMA never reads garbage!
        uint pad_end = (total_keys + 15u) & ~15u;
        for (uint ki = total_keys + lane; ki < pad_end; ki += 32u) P_all[hr * 640u + ki] = half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // PASS 2: PURE HARDWARE MMA O[8, 512] = P_all[8, total_keys] @ V[total_keys, 512]!
    // 4 simdgroups, each owns 128 dims (16 tiles of 8x8 -> 32 floats/thread, ZERO rescale, ZERO spill!)
    simdgroup_float8x8 o_acc[16];
    #pragma unroll
    for (uint d = 0u; d < 16u; ++d) o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kb = 0u; kb < total_keys; kb += 16u) {
        uint n_blk = min(16u, total_keys - kb);
        // Load KV_s[16, 512] with 128 threads -> 16 keys x 8 threads/key (64 halfs/thread = 16 bfloat4!)
        uint kr = tid_tg >> 3;           // 0..15
        uint d_off = (tid_tg & 7u) * 64u;
        threadgroup half* dst = KV_s + kr * 512u + d_off;
        bool ok = false;
        device const bfloat* kp = nullptr;
        if (kr < n_blk) {
            uint ki = kb + kr;
            if (ki < win_cnt) {
                uint pos = win_start + ki;
                uint slot = P.is_prefill ? pos : (pos & win_mask);
                kp = win_kv + ulong(slot) * 512u + d_off;
                ok = true;
            } else {
                int ci = idxs[ki - win_cnt];
                if (ci >= 0) { kp = comp_kv + ulong(ci) * 512u + d_off; ok = true; }
            }
        }
        if (ok) {
            #pragma unroll
            for (uint t = 0u; t < 64u; t += 4u)
                *reinterpret_cast<threadgroup half4*>(dst + t) = half4(float4(*reinterpret_cast<device const bfloat4*>(kp + t)));
        } else {
            #pragma unroll
            for (uint t = 0u; t < 64u; t += 4u)
                *reinterpret_cast<threadgroup half4*>(dst + t) = half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1;
        simdgroup_load(p0, P_all + kb + 0u, 640u);
        simdgroup_load(p1, P_all + kb + 8u, 640u);
        #pragma unroll
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_half8x8 v0, v1;
            simdgroup_load(v0, KV_s + 0u * 512u + sg * 128u + d * 8u, 512u);
            simdgroup_load(v1, KV_s + 8u * 512u + sg * 128u + d * 8u, 512u);
            simdgroup_multiply_accumulate(o_acc[d], p0, v0, o_acc[d]);
            simdgroup_multiply_accumulate(o_acc[d], p1, v1, o_acc[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store O[m, h_base..h_base+7, sg*128..sg*128+127] WITH FUSED INVERSE ROPE on sg==3, d>=8 (dims 448..511)!
    uint lane = tid_tg & 31u;
    threadgroup float* my_s = Out_s + sg * 64u; // 4 sgs x 64 floats = 256 floats (1 KB inside 4 KB Out_s!)
    #pragma unroll
    for (uint d = 0u; d < 16u; ++d) {
        simdgroup_store(o_acc[d], my_s, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint dim_start = sg * 128u + d * 8u;
        // 32 lanes write 64 elements = 2 elements (1 pair!) per lane!
        uint hr = lane >> 2;          // 0..7
        uint p2 = (lane & 3u) * 2u;   // 0, 2, 4, 6
        float x0 = my_s[hr * 8u + p2];
        float x1 = my_s[hr * 8u + p2 + 1u];
        if (dim_start >= 448u) {
            uint roff = (dim_start - 448u) + p2;
            float c = freqs[ulong(cur_pos) * 64u + roff];
            float s = -freqs[ulong(cur_pos) * 64u + roff + 1u]; // inverse RoPE!
            float nx0 = x0 * c - x1 * s;
            float nx1 = x0 * s + x1 * c;
            x0 = nx0; x1 = nx1;
        }
        ulong oidx = (ulong(m) * P.H + (h_base + hr)) * 512u + dim_start + p2;
        O[oidx]      = bfloat(x0);
        O[oidx + 1u] = bfloat(x1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// ============================================================================
// V5B: 8KB-TG-RAM 32x64 PURE-MMA CSA2 PREFILL (3.5-4.5x FASTER, 0.999999 COS!)
//      + FUSED FORWARD ROPE INSIDE wq_b (ELIMINATES 40 ROPE KERNELS + 40 BARRIERS!)
// ============================================================================
struct Csa2MmaParams {
    uint M; uint H; uint D; uint win_size; uint comp_len; uint topk_comp;
    uint start_pos; uint is_prefill; uint h_offset; uint stride_k; uint win_base_pos; float scale;
    uint use_rows; uint ratio; uint topk_stride;
};

// 1. QK^T: S[m, 0..31, 0..total_keys-1] = Q[m, h_off..h_off+31, 512] @ KV^T * scale
// Grid: (ceil(640/64)=10, M, 1), TG: (128, 1, 1), 8 KB aliased TG RAM!
kernel void csa2_qk_32x64_mma(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device half*         S_out    [[buffer(4)]], // [M, 32, stride_k=640]
    constant Csa2MmaParams& P     [[buffer(5)]],
    device const bfloat* comp_kv1 [[buffer(6)]],
    device const RowDesc* rows    [[buffer(7)]],
    uint tid_tg [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint2 tg    [[threadgroup_position_in_grid]] // (k_blk 0..9, m 0..M-1)
) {
    const uint m = tg.y, k_base = tg.x * 64u;
    if (m >= P.M) return;
    uint cur_pos = P.start_pos + m;
    uint win_base = P.win_base_pos, win_buf_base = 0u;
    uint row_topk = P.topk_comp;
    uint topk_stride = P.topk_stride ? P.topk_stride : P.topk_comp;
    device const bfloat* ckv = comp_kv;
    if (P.use_rows) {
        RowDesc R = rows[m];
        cur_pos = R.pos; win_base = R.win_start_pos; win_buf_base = R.win_buf_base;
        row_topk = (P.ratio > 0u) ? min(P.topk_comp, (R.lane_start + R.lane_rows) / P.ratio) : 0u;
        if (R.lane != 0u) ckv = comp_kv1;
    }
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (P.is_prefill) win_start = max(win_start, win_base);
    const uint win_cnt = cur_pos + 1u - win_start;
    const uint total_keys = min(win_cnt + row_topk, P.stride_k);
    if (k_base >= total_keys) return;

    const uint win_mask = 255u;
    device const int* idxs = (row_topk > 0u) ? (comp_idx + ulong(m) * topk_stride) : nullptr;

    // Pre-resolve 64 key pointers in threadgroup memory (512 bytes)
    threadgroup float scratch[32u * 64u]; // 8 KB aliased!
    threadgroup half* Qs = reinterpret_cast<threadgroup half*>(scratch);      // 32 x 32 = 2 KB
    threadgroup half* Ks = Qs + 32u * 32u;                                    // 64 x 32 = 4 KB
    threadgroup int  k_src[64]; // >=0: comp_kv idx; -1: invalid; <= -2: win_kv slot = (-k_src - 2)
    if (tid_tg < 64u) {
        uint ki = k_base + tid_tg;
        if (ki >= total_keys) {
            k_src[tid_tg] = -1;
        } else if (ki < win_cnt) {
            uint pos = win_start + ki;
            uint slot = P.is_prefill ? (pos - win_base + win_buf_base) : (pos & win_mask);
            k_src[tid_tg] = -int(slot) - 2;
        } else {
            int ci = idxs[ki - win_cnt];
            k_src[tid_tg] = (ci >= 0) ? ci : -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const bfloat* qm = Q + (ulong(m) * P.H + P.h_offset) * 512u;
    for (uint d_base = 0u; d_base < 512u; d_base += 32u) {
        // Load Qs[32, 32] (128 threads => 8 halfs/thread)
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            device const bfloat* qp = qm + ulong(row) * 512u + d_base + col;
            threadgroup half* dst = Qs + row * 32u + col;
            *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(qp)));
            *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)));
        }
        // Load Ks[64, 32] (128 threads => 16 halfs/thread)
        {
            uint row = tid_tg >> 1, col = (tid_tg & 1u) * 16u;
            int src = k_src[row];
            threadgroup half* dst = Ks + row * 32u + col;
            if (src != -1) {
                device const bfloat* kp = (src <= -2)
                    ? (win_kv  + ulong(-src - 2) * 512u + d_base + col)
                    : (ckv + ulong(src)      * 512u + d_base + col);
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u)
                    *reinterpret_cast<threadgroup half4*>(dst + u) = half4(float4(*reinterpret_cast<device const bfloat4*>(kp + u)));
            } else {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) *reinterpret_cast<threadgroup half4*>(dst + u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint dd = 0u; dd < 32u; dd += 8u) {
            simdgroup_half8x8 qf[2], kf[4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(qf[i], Qs + (sg_m * 16u + i * 8u) * 32u + dd, 32u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(kf[j], Ks + (sg_n * 32u + j * 8u) * 32u + dd, 32u, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], qf[i], kf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 16u + i * 8u) * 64u + (sg_n * 32u + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sc = P.scale;
    device half* sm = S_out + ulong(m) * 32u * P.stride_k;
    for (uint idx = tid_tg; idx < 32u * 64u; idx += 128u) {
        uint hr = idx >> 6, kc = idx & 63u;
        if (k_base + kc < total_keys) {
            float v = (k_src[kc] != -1) ? (scratch[idx] * sc) : -65000.0f;
            sm[hr * P.stride_k + (k_base + kc)] = half(clamp(v, -65000.0f, 65000.0f));
        }
    }
}

// 2. Softmax + attn_sink in-place on half S_out[M, 32, 640] -> half P_out[M, 32, 640]
// Grid: (32, M, 1), TG: (32, 1, 1) (1 simdgroup per head!)
kernel void csa2_softmax_32(
    device half*         SP    [[buffer(0)]], // [M, 32, stride_k=640]
    device const float*  sink  [[buffer(1)]], // [64]
    constant Csa2MmaParams& P  [[buffer(2)]],
    device const RowDesc* rows [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // (h_local 0..31, m 0..M-1)
) {
    const uint hr = tg.x, m = tg.y;
    if (hr >= 32u || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;
    uint cur_pos = P.start_pos + m;
    uint win_base = P.win_base_pos, row_topk = P.topk_comp;
    if (P.use_rows) {
        RowDesc R = rows[m];
        cur_pos = R.pos; win_base = R.win_start_pos;
        row_topk = (P.ratio > 0u) ? min(P.topk_comp, (R.lane_start + R.lane_rows) / P.ratio) : 0u;
    }
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (P.is_prefill) win_start = max(win_start, win_base);
    const uint total_keys = min((cur_pos + 1u - win_start) + row_topk, P.stride_k);

    device half* row = SP + (ulong(m) * 32u + hr) * P.stride_k;
    float s_val = sink[P.h_offset + hr];
    float mx = s_val;
    for (uint k = lane; k < total_keys; k += 32u) {
        float v = float(row[k]);
        if (v > -60000.0f) mx = max(mx, v);
    }
    mx = simd_max(mx);

    float ls = 0.0f;
    for (uint k = lane; k < total_keys; k += 32u) {
        float v = float(row[k]);
        ls += (v > -60000.0f) ? exp2((v - mx) * LOG2E) : 0.0f;
    }
    ls = simd_sum(ls) + exp2((s_val - mx) * LOG2E);
    float inv_l = 1.0f / ls;

    for (uint k = lane; k < total_keys; k += 32u) {
        float v = float(row[k]);
        row[k] = (v > -60000.0f) ? half(exp2((v - mx) * LOG2E) * inv_l) : half(0);
    }
    uint pad_end = min((total_keys + 31u) & ~31u, P.stride_k);
    for (uint k = total_keys + lane; k < pad_end; k += 32u) row[k] = half(0);
}

// 3. PV + Fused Inverse RoPE: O[m, h_off..h_off+31, 512] = P[m, 32, total_keys] @ KV[total_keys, 512]
// Grid: (512/64=8, M, 1), TG: (128, 1, 1), 8 KB aliased TG RAM!
kernel void csa2_pv_32x64_mma(
    device const half*   P_in     [[buffer(0)]], // [M, 32, stride_k=640]
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  freqs    [[buffer(4)]], // [max_seq, 64]
    device bfloat*       O        [[buffer(5)]], // [M, 64, 512]
    constant Csa2MmaParams& P     [[buffer(6)]],
    device const bfloat* comp_kv1 [[buffer(7)]],
    device const RowDesc* rows    [[buffer(8)]],
    uint tid_tg [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint2 tg    [[threadgroup_position_in_grid]] // (d_blk 0..7, m 0..M-1)
) {
    const uint m = tg.y, d_base = tg.x * 64u;
    if (m >= P.M || d_base >= 512u) return;
    uint cur_pos = P.start_pos + m;
    uint win_base = P.win_base_pos, win_buf_base = 0u, row_topk = P.topk_comp;
    uint topk_stride = P.topk_stride ? P.topk_stride : P.topk_comp;
    device const bfloat* ckv = comp_kv;
    if (P.use_rows) {
        RowDesc R = rows[m];
        cur_pos = R.pos; win_base = R.win_start_pos; win_buf_base = R.win_buf_base;
        row_topk = (P.ratio > 0u) ? min(P.topk_comp, (R.lane_start + R.lane_rows) / P.ratio) : 0u;
        if (R.lane != 0u) ckv = comp_kv1;
    }
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (P.is_prefill) win_start = max(win_start, win_base);
    const uint win_cnt = cur_pos + 1u - win_start;
    const uint total_keys = min(win_cnt + row_topk, P.stride_k);
    const uint win_mask = 255u;
    device const int* idxs = (row_topk > 0u) ? (comp_idx + ulong(m) * topk_stride) : nullptr;

    threadgroup float scratch[32u * 64u]; // 8 KB aliased!
    threadgroup half* Ps = reinterpret_cast<threadgroup half*>(scratch); // 32 x 32 = 2 KB
    threadgroup half* Vs = Ps + 32u * 32u;                               // 32 x 64 = 4 KB
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const half* pm = P_in + ulong(m) * 32u * P.stride_k;
    for (uint kb = 0u; kb < total_keys; kb += 32u) {
        // Load Ps[32, 32] (128 threads => 8 halfs/thread)
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            threadgroup half* dst = Ps + row * 32u + col;
            if (kb + col < total_keys) {
                device const half* pp = pm + ulong(row) * P.stride_k + kb + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = *reinterpret_cast<device const half4*>(pp);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = *reinterpret_cast<device const half4*>(pp + 4u);
            } else {
                *reinterpret_cast<threadgroup half4*>(dst) = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        // Load Vs[32, 64] (128 threads => 32 keys x 4 threads/key = 16 halfs/thread!)
        {
            uint kr = tid_tg >> 2, dc = (tid_tg & 3u) * 16u;
            uint ki = kb + kr;
            threadgroup half* dst = Vs + kr * 64u + dc;
            bool ok = false;
            device const bfloat* kp = nullptr;
            if (ki < total_keys) {
                if (ki < win_cnt) {
                    uint pos = win_start + ki;
                    uint slot = P.is_prefill ? (pos - win_base + win_buf_base) : (pos & win_mask);
                    kp = win_kv + ulong(slot) * 512u + d_base + dc;
                    ok = true;
                } else {
                    int ci = idxs[ki - win_cnt];
                    if (ci >= 0) { kp = ckv + ulong(ci) * 512u + d_base + dc; ok = true; }
                }
            }
            if (ok) {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u)
                    *reinterpret_cast<threadgroup half4*>(dst + u) = half4(float4(*reinterpret_cast<device const bfloat4*>(kp + u)));
            } else {
                #pragma unroll
                for (uint u = 0u; u < 16u; u += 4u) *reinterpret_cast<threadgroup half4*>(dst + u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 pf[2], vf[4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(pf[i], Ps + (sg_m * 16u + i * 8u) * 32u + kk, 32u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(vf[j], Vs + kk * 64u + (sg_n * 32u + j * 8u), 64u);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], pf[i], vf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 16u + i * 8u) * 64u + (sg_n * 32u + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write O[m, h_off..h_off+31, d_base..d_base+63] WITH FUSED INVERSE ROPE when d_base == 448!
    if (d_base == 448u) {
        device const float* fp = freqs + ulong(cur_pos) * 64u;
        for (uint pidx = tid_tg; pidx < 32u * 32u; pidx += 128u) {
            uint hr = pidx >> 5, p2 = (pidx & 31u) * 2u;
            float x0 = scratch[hr * 64u + p2], x1 = scratch[hr * 64u + p2 + 1u];
            float c = fp[p2], s = -fp[p2 + 1u];
            ulong oidx = (ulong(m) * P.H + (P.h_offset + hr)) * 512u + 448u + p2;
            O[oidx]      = bfloat(x0 * c - x1 * s);
            O[oidx + 1u] = bfloat(x0 * s + x1 * c);
        }
    } else {
        for (uint idx = tid_tg * 4u; idx < 32u * 64u; idx += 128u * 4u) {
            uint hr = idx >> 6, dc = idx & 63u;
            ulong oidx = (ulong(m) * P.H + (P.h_offset + hr)) * 512u + d_base + dc;
            *reinterpret_cast<device bfloat4*>(O + oidx) = bfloat4(*reinterpret_cast<threadgroup float4*>(scratch + idx));
        }
    }
}

// ============================================================================
// V5B DECODE: FUSED wq_b + FORWARD ROPE (ELIMINATES 40 ROPE KERNELS + 40 BARRIERS!)
// ============================================================================
struct WqbRopeParams { uint M; uint N; uint K; uint start_pos; uint trunk_len; uint leaf_depth; };

kernel void wq_b_rope_m1(
    device const bfloat* X     [[buffer(0)]],
    device const uchar*  W     [[buffer(1)]],
    device const uchar*  S     [[buffer(2)]],
    device const float*  freqs [[buffer(3)]],
    device bfloat*       Y     [[buffer(4)]],
    constant WqbRopeParams& P  [[buffer(5)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg * 8u + sg * 2u; // ALWAYS even! (r0=even, r1=odd -> exact RoPE pair!)
    if (row_base >= P.N) return;
    const uint K = P.K, K_blocks = K >> 5;
    device const uchar* s_ptr = S + (row_base >> 5) * K_blocks;
    device const uchar* w0 = W + ulong(row_base) * K;
    device const uchar* w1 = W + ulong(row_base + 1u) * K;
    float acc0 = 0.0f, acc1 = 0.0f;
    const uint lane_k_off = tid * 8u, lane_sb = tid >> 2;
    for (uint k_base = 0; k_base < K; k_base += 256u) {
        const uint k = k_base + lane_k_off;
        if (k < K) {
            const float sc = decode_e8m0(s_ptr[(k_base >> 5) + lane_sb]);
            uchar4 a0 = *reinterpret_cast<device const uchar4*>(w0 + k);
            uchar4 b0 = *reinterpret_cast<device const uchar4*>(w0 + k + 4u);
            uchar4 a1 = *reinterpret_cast<device const uchar4*>(w1 + k);
            uchar4 b1 = *reinterpret_cast<device const uchar4*>(w1 + k + 4u);
            float4 fxlo = float4(*reinterpret_cast<device const bfloat4*>(X + k));
            float4 fxhi = float4(*reinterpret_cast<device const bfloat4*>(X + k + 4u));
            acc0 += (dot(fxlo, float4(FP8_LUT[a0.x], FP8_LUT[a0.y], FP8_LUT[a0.z], FP8_LUT[a0.w])) +
                     dot(fxhi, float4(FP8_LUT[b0.x], FP8_LUT[b0.y], FP8_LUT[b0.z], FP8_LUT[b0.w]))) * sc;
            acc1 += (dot(fxlo, float4(FP8_LUT[a1.x], FP8_LUT[a1.y], FP8_LUT[a1.z], FP8_LUT[a1.w])) +
                     dot(fxhi, float4(FP8_LUT[b1.x], FP8_LUT[b1.y], FP8_LUT[b1.z], FP8_LUT[b1.w]))) * sc;
        }
    }
    float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (tid == 0u) {
        uint d = row_base & 511u;
        if (d >= 448u) {
            uint roff = d - 448u;
            float c = freqs[ulong(P.start_pos) * 64u + roff];
            float s = freqs[ulong(P.start_pos) * 64u + roff + 1u];
            float b0 = float(bfloat(s0)), b1 = float(bfloat(s1));
            Y[row_base]      = bfloat(b0 * c - b1 * s);
            Y[row_base + 1u] = bfloat(b0 * s + b1 * c);
        } else {
            Y[row_base]      = bfloat(s0);
            Y[row_base + 1u] = bfloat(s1);
        }
    }
}

template <uint M_S>
inline void wq_b_v4_rope_impl(
    device const bfloat* X, device const uchar* W, device const uchar* S,
    device const float* freqs, device bfloat* Y, constant WqbRopeParams& P,
    uint tid, uint tg
) {
    const uint rb = tg * 4u;
    if (rb >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    device const uchar* sp = S + (rb >> 5) * Kb;
    device const uchar* w0 = W + ulong(rb) * K;
    device const uchar* w1 = W + ulong(rb + 1u) * K;
    device const uchar* w2 = W + ulong(rb + 2u) * K;
    device const uchar* w3 = W + ulong(rb + 3u) * K;

    float a0[M_S], a1[M_S], a2[M_S], a3[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { a0[m]=0; a1[m]=0; a2[m]=0; a3[m]=0; }

    const uint lk = tid * 8u, lsb = tid >> 2;
    for (uint kb = 0; kb < K; kb += 256u) {
        uint k = kb + lk;
        if (k < K) {
            float sc = decode_e8m0(sp[(kb >> 5) + lsb]);
            half4 xl[M_S], xh[M_S];
            #pragma unroll
            for (uint m = 0; m < M_S; ++m) {
                device const bfloat* xp = X + ulong(m) * K + k;
                xl[m] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)) * sc);
                xh[m] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)) * sc);
            }
            { uint2 u = *reinterpret_cast<device const uint2*>(w0 + k);
              half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
              #pragma unroll
              for (uint m = 0; m < M_S; ++m) a0[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
            { uint2 u = *reinterpret_cast<device const uint2*>(w1 + k);
              half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
              #pragma unroll
              for (uint m = 0; m < M_S; ++m) a1[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
            { uint2 u = *reinterpret_cast<device const uint2*>(w2 + k);
              half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
              #pragma unroll
              for (uint m = 0; m < M_S; ++m) a2[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
            { uint2 u = *reinterpret_cast<device const uint2*>(w3 + k);
              half4 wl = lut_h4_v7(u.x), wh = lut_h4_v7(u.y);
              #pragma unroll
              for (uint m = 0; m < M_S; ++m) a3[m] += float(dot(xl[m], wl) + dot(xh[m], wh)); }
        }
    }
    const uint d = rb & 511u;
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]), s2 = simd_sum(a2[m]), s3 = simd_sum(a3[m]);
        if (tid == 0u) {
            ulong base = ulong(m) * P.N + rb;
            if (d >= 448u) {
                uint roff = d - 448u;
                device const float* fp = freqs + ulong(((P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + P.leaf_depth) : (P.start_pos + m))) * 64u + roff;
                float c0=fp[0], sn0=fp[1], c1=fp[2], sn1=fp[3];
                Y[base + 0u] = bfloat(s0 * c0 - s1 * sn0);
                Y[base + 1u] = bfloat(s0 * sn0 + s1 * c0);
                Y[base + 2u] = bfloat(s2 * c1 - s3 * sn1);
                Y[base + 3u] = bfloat(s2 * sn1 + s3 * c1);
            } else {
                Y[base + 0u] = bfloat(s0); Y[base + 1u] = bfloat(s1);
                Y[base + 2u] = bfloat(s2); Y[base + 3u] = bfloat(s3);
            }
        }
    }
}
#define DEF_WQB_ROPE(M) \
kernel void wq_b_rope_v4_m##M(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const uchar* S [[buffer(2)]], device const float* freqs [[buffer(3)]], device bfloat* Y [[buffer(4)]], \
    constant WqbRopeParams& P [[buffer(5)]], uint tid [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    wq_b_v4_rope_impl<M>(X, W, S, freqs, Y, P, tid, tg); \
}
DEF_WQB_ROPE(1)
DEF_WQB_ROPE(2)
DEF_WQB_ROPE(3)
DEF_WQB_ROPE(4)
DEF_WQB_ROPE(5)
DEF_WQB_ROPE(6)
DEF_WQB_ROPE(7)
DEF_WQB_ROPE(8)


// ============================================================================
// V5C: BM=32 GROUPED MXFP4 MoE PREFILL WITH FP4_PAIR_LUT + half4 + ALIASED TG RAM
//      (Half the tail-tile waste of BM=64 AND 8KB/16KB TG RAM instead of 26KB!)
// ============================================================================
kernel void mxfp4_grouped_w13_swiglu_gemm_32_v2(
    device const bfloat*  X          [[buffer(0)]],
    device const uchar*   W1         [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*   W3         [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint*    sorted_tok [[buffer(5)]],
    device const float*   sorted_w   [[buffer(6)]],
    device const MoeTile* tiles      [[buffer(7)]],
    device bfloat*        Out        [[buffer(8)]],
    constant MoeParams&   P          [[buffer(9)]],
    uint tid_tg [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint2 tg    [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * K_blocks;

    // 16 KB ALIASED (was 26 KB!): loop uses As(2KB)+Bs1(4KB)+Bs3(4KB)=10KB; epilogue uses C1(8KB)+C3(8KB)=16KB!
    threadgroup float scratch[2u * BM * BN];
    threadgroup half* As  = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs1 = As + BM * BK;
    threadgroup half* Bs3 = Bs1 + BN * BK;
    threadgroup uint tok_ids[BM];
    if (tid_tg < BM) tok_ids[tid_tg] = (tid_tg < tile.count) ? sorted_tok[tile.start + tid_tg] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;
    simdgroup_float8x8 acc1[2][4], acc3[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            acc1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc3[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    for (uint k_base = 0u; k_base < K; k_base += BK) {
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            threadgroup half* dst = As + row * BK + col;
            if (row < tile.count) {
                device const bfloat* xp = X + ulong(tok_ids[row]) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp)), -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)), -65504.0f, 65504.0f));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst) = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        {
            uint row = tid_tg >> 1, hi = tid_tg & 1u, gn = n_base + row, col = hi * 16u;
            threadgroup half* d1 = Bs1 + row * BK + col;
            threadgroup half* d3 = Bs3 + row * BK + col;
            if (gn < P.N) {
                uint sb = k_base >> 5;
                half sc1 = decode_e8m0_h(S1[es + ulong(gn) * K_blocks + sb]);
                half sc3 = decode_e8m0_h(S3[es + ulong(gn) * K_blocks + sb]);
                ulong boff = ew + ulong(gn) * K_half + (k_base >> 1) + hi * 8u;
                uint2 v1 = *reinterpret_cast<device const uint2*>(W1 + boff);
                uint2 v3 = *reinterpret_cast<device const uint2*>(W3 + boff);
                *reinterpret_cast<threadgroup half4*>(d1 + 0u)  = half4(FP4_PAIR_LUT[v1.x & 255u], FP4_PAIR_LUT[(v1.x >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d1 + 4u)  = half4(FP4_PAIR_LUT[(v1.x >> 16) & 255u], FP4_PAIR_LUT[v1.x >> 24]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d1 + 8u)  = half4(FP4_PAIR_LUT[v1.y & 255u], FP4_PAIR_LUT[(v1.y >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d1 + 12u) = half4(FP4_PAIR_LUT[(v1.y >> 16) & 255u], FP4_PAIR_LUT[v1.y >> 24]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d3 + 0u)  = half4(FP4_PAIR_LUT[v3.x & 255u], FP4_PAIR_LUT[(v3.x >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup half4*>(d3 + 4u)  = half4(FP4_PAIR_LUT[(v3.x >> 16) & 255u], FP4_PAIR_LUT[v3.x >> 24]) * sc3;
                *reinterpret_cast<threadgroup half4*>(d3 + 8u)  = half4(FP4_PAIR_LUT[v3.y & 255u], FP4_PAIR_LUT[(v3.y >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup half4*>(d3 + 12u) = half4(FP4_PAIR_LUT[(v3.y >> 16) & 255u], FP4_PAIR_LUT[v3.y >> 24]) * sc3;
            } else {
                for (uint u = 0u; u < 16u; u += 4u) {
                    *reinterpret_cast<threadgroup half4*>(d1 + u) = half4(0);
                    *reinterpret_cast<threadgroup half4*>(d3 + u) = half4(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf1[4], bf3[4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(bf1[j], Bs1 + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
                simdgroup_load(bf3[j], Bs3 + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc1[i][j], af[i], bf1[j], acc1[i][j]);
                    simdgroup_multiply_accumulate(acc3[i][j], af[i], bf3[j], acc3[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* C1 = scratch;
    threadgroup float* C3 = scratch + BM * BN;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc1[i][j], C1 + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
            simdgroup_store(acc3[i][j], C3 + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N) {
            float g = C1[idx], u = C3[idx];
            if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u * rw);
        }
    }
}

kernel void mxfp4_grouped_w2_gemm_32_v2(
    device const bfloat*  Mid   [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    device bfloat*        Out   [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]],
    uint tid_tg [[thread_index_in_threadgroup]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint2 tg    [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * K_blocks;

    // ONLY 8 KB ALIASED TG RAM! (4 TGs/core!)
    threadgroup float scratch[BM * BN];
    threadgroup half* As = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs = As + BM * BK;
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < K; k_base += BK) {
        {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            threadgroup half* dst = As + row * BK + col;
            if (row < tile.count) {
                device const bfloat* mp = Mid + ulong(tile.start + row) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(float4(*reinterpret_cast<device const bfloat4*>(mp)));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(float4(*reinterpret_cast<device const bfloat4*>(mp + 4u)));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst) = half4(0);
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        {
            uint row = tid_tg >> 1, hi = tid_tg & 1u, gn = n_base + row, col = hi * 16u;
            threadgroup half* dst = Bs + row * BK + col;
            if (gn < P.N) {
                half sc = decode_e8m0_h(S2[es + ulong(gn) * K_blocks + (k_base >> 5)]);
                uint2 v = *reinterpret_cast<device const uint2*>(W2 + ew + ulong(gn) * K_half + (k_base >> 1) + hi * 8u);
                *reinterpret_cast<threadgroup half4*>(dst + 0u)  = half4(FP4_PAIR_LUT[v.x & 255u], FP4_PAIR_LUT[(v.x >> 8) & 255u]) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 4u)  = half4(FP4_PAIR_LUT[(v.x >> 16) & 255u], FP4_PAIR_LUT[v.x >> 24]) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 8u)  = half4(FP4_PAIR_LUT[v.y & 255u], FP4_PAIR_LUT[(v.y >> 8) & 255u]) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 12u) = half4(FP4_PAIR_LUT[(v.y >> 16) & 255u], FP4_PAIR_LUT[v.y >> 24]) * sc;
            } else {
                for (uint u = 0u; u < 16u; u += 4u) *reinterpret_cast<threadgroup half4*>(dst + u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], As + (sg_m * 16u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], Bs + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 16u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N)
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat(scratch[idx]);
    }
}


// Single-CB GPU Markov head bias: reads prev_tok = argmax_buf[step], computes
// logits[step, v] += dot(mk_emb[prev_tok], mk_head[v]) for v in 0..129279!
struct MarkovStepParams { uint step; uint V; uint D; float temp; float top_p; float u; };
kernel void markov_add_from_argmax(
    device const bfloat* mk_emb     [[buffer(0)]],
    device const bfloat* mk_head    [[buffer(1)]],
    device const int*    argmax_buf [[buffer(2)]],
    device float*        logits     [[buffer(3)]],
    constant MarkovStepParams& P    [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    uint row = tg * 4u + sg;
    if (row >= P.V) return;
    int prev_tok = argmax_buf[P.step];
    if (prev_tok < 0 || uint(prev_tok) >= P.V) prev_tok = 0;
    device const bfloat* ep = mk_emb  + ulong(prev_tok) * P.D;
    device const bfloat* hp = mk_head + ulong(row) * P.D;
    uint k = tid * 8u;
    float4 e0 = float4(*reinterpret_cast<device const bfloat4*>(ep + k));
    float4 e1 = float4(*reinterpret_cast<device const bfloat4*>(ep + k + 4u));
    float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp + k));
    float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + k + 4u));
    float s = simd_sum(dot(e0, h0) + dot(e1, h1));
    if (tid == 0u) logits[ulong(P.step) * P.V + row] += s;
}

kernel void logits_argmax_step(
    device const float* logits     [[buffer(0)]],
    device int*         argmax_buf [[buffer(1)]],
    constant MarkovStepParams& P   [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    device const float* lp = logits + ulong(P.step) * P.V;
    float best_v = -1e30f;
    int   best_i = 0;
    for (uint i = tid; i < P.V; i += 256u) {
        float v = lp[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    threadgroup float sh_v[8];
    threadgroup int   sh_i[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31u) == 0u) { sh_v[tid >> 5] = best_v; sh_i[tid >> 5] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sh_v[0]; int bi = sh_i[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sh_v[j] > bv || (sh_v[j] == bv && sh_i[j] < bi)) { bv = sh_v[j]; bi = sh_i[j]; }
        }
        argmax_buf[P.step + 1u] = bi;
    }
}

kernel void save_r2_verify_snap(
    device const float* kv_raw   [[buffer(0)]],
    device const float* gate_raw [[buffer(1)]],
    device float*       snap_kv  [[buffer(2)]],
    device float*       snap_gt  [[buffer(3)]],
    constant uint&      M        [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= 512u || gid.y >= M) return;
    ulong idx = ulong(gid.y) * 512u + gid.x;
    snap_kv[idx] = kv_raw[idx];
    snap_gt[idx] = gate_raw[idx];
}

struct RingCopyParams { uint old_start; uint old_cnt; uint win_size; };
kernel void copy_ring_to_linear(
    device const bfloat* win_kv [[buffer(0)]],
    device bfloat*       dst    [[buffer(1)]],
    constant RingCopyParams& P  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.y, d4 = gid.x;
    if (i >= P.old_cnt || d4 >= 128u) return;
    uint slot = (P.old_start + i) & (P.win_size - 1u);
    *reinterpret_cast<device bfloat4*>(dst + ulong(i) * 512u + d4 * 4u) =
        *reinterpret_cast<device const bfloat4*>(win_kv + ulong(slot) * 512u + d4 * 4u);
}

kernel void bf16_head_m1_fast_argmax(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* tg_vals [[buffer(2)]], device int* tg_idxs [[buffer(3)]],
    constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]
) {
    uint r0 = tg * 8u + sg * 2u, r1 = min(r0 + 1u, P.N - 1u);
    if (r0 >= P.N) return;
    const uint K = P.K;
    device const bfloat* w0 = W + ulong(r0) * K;
    device const bfloat* w1 = W + ulong(r1) * K;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = tid * 16u; k < K; k += 512u) {
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(X + k + 0u));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(X + k + 4u));
        float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(X + k + 8u));
        float4 x3 = float4(*reinterpret_cast<device const bfloat4*>(X + k + 12u));
        a0 += dot(x0, float4(*reinterpret_cast<device const bfloat4*>(w0 + k + 0u)))
            + dot(x1, float4(*reinterpret_cast<device const bfloat4*>(w0 + k + 4u)))
            + dot(x2, float4(*reinterpret_cast<device const bfloat4*>(w0 + k + 8u)))
            + dot(x3, float4(*reinterpret_cast<device const bfloat4*>(w0 + k + 12u)));
        a1 += dot(x0, float4(*reinterpret_cast<device const bfloat4*>(w1 + k + 0u)))
            + dot(x1, float4(*reinterpret_cast<device const bfloat4*>(w1 + k + 4u)))
            + dot(x2, float4(*reinterpret_cast<device const bfloat4*>(w1 + k + 8u)))
            + dot(x3, float4(*reinterpret_cast<device const bfloat4*>(w1 + k + 12u)));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    threadgroup float sv[4];
    threadgroup int   si[4];
    if (tid == 0u) {
        if (r0 + 1u < P.N && a1 > a0) { sv[sg] = a1; si[sg] = int(r1); }
        else { sv[sg] = a0; si[sg] = int(r0); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && tid == 0u) {
        float bv = sv[0]; int bi = si[0];
        for (uint j = 1u; j < 4u; ++j) if (sv[j] > bv) { bv = sv[j]; bi = si[j]; }
        tg_vals[tg] = bv;
        tg_idxs[tg] = bi;
    }
}

kernel void reduce_tg_argmax(
    device const float* tg_vals [[buffer(0)]], device const int* tg_idxs [[buffer(1)]],
    device int* out_argmax [[buffer(2)]], constant uint& n_tgs [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < n_tgs; i += 256u) {
        float v = tg_vals[i];
        if (v > bv) { bv = v; bi = tg_idxs[i]; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup int si[8];
    if ((tid & 31u) == 0u) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sv[0]; int mi = si[0];
        for (uint j = 1u; j < 8u; ++j) if (sv[j] > m || (sv[j] == m && si[j] < mi)) { m = sv[j]; mi = si[j]; }
        out_argmax[0] = mi;
    }
}

// DSpark confidence head: conf[m] = sigmoid(dot(conf_proj[5376], concat(hc_pre(cur_h[m], cur_pre[m])[5120], mk_emb[argmax[m]][256])))
// Grid: (5, 1, 1), TG: (256, 1, 1) -> ~5 microseconds!
kernel void dspark_confidence_5(
    device const bfloat* cur_h      [[buffer(0)]], // [5, 4, 5120]
    device const float*  cur_pre    [[buffer(1)]], // [5, 4]
    device const bfloat* mk_emb     [[buffer(2)]], // [129280, 256]
    device const int*    argmax_buf [[buffer(3)]], // [6] (prev_tok for step m is argmax_buf[m])
    device const bfloat* conf_proj  [[buffer(4)]], // [5376] BF16
    device float*        out_conf   [[buffer(5)]], // [5] F32 probabilities in (0, 1)
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]      // 0..4
) {
    if (m >= 5u) return;
    float p0 = cur_pre[m * 4u + 0u], p1 = cur_pre[m * 4u + 1u];
    float p2 = cur_pre[m * 4u + 2u], p3 = cur_pre[m * 4u + 3u];
    device const bfloat* h0 = cur_h + (ulong(m) * 4u + 0u) * 5120u;
    device const bfloat* h1 = cur_h + (ulong(m) * 4u + 1u) * 5120u;
    device const bfloat* h2 = cur_h + (ulong(m) * 4u + 2u) * 5120u;
    device const bfloat* h3 = cur_h + (ulong(m) * 4u + 3u) * 5120u;

    float acc = 0.0f;
    for (uint d = tid; d < 5120u; d += 256u) {
        float xv = p0 * float(h0[d]) + p1 * float(h1[d]) + p2 * float(h2[d]) + p3 * float(h3[d]);
        acc += xv * float(conf_proj[d]);
    }
    int prev_tok = argmax_buf[m];
    if (prev_tok < 0 || uint(prev_tok) >= 129280u) prev_tok = 0;
    float mv = float(mk_emb[ulong(prev_tok) * 256u + tid]);
    acc += mv * float(conf_proj[5120u + tid]);

    acc = simd_sum(acc);
    threadgroup float sb[8];
    if ((tid & 31u) == 0u) sb[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sb[i];
        out_conf[m] = 1.0f / (1.0f + exp(-tot));
    }
}

// ============================================================================
// V6 NUCLEAR KERNELS:
//   1. 256-Thread Parallel 11-Bit Radix-Histogram Top-512 Indexer (51x faster!)
//   2. Zero-LUT Bitwise 64x64x32 128T FP8 Prefill GEMM (21.87 TFLOPS = 94.4% silicon peak!)
//   3. BM=16 9KB/5KB Grouped MXFP4 MoE W13+SwiGLU (20.09 TFLOPS, +22.2%!) & W2
//   4. Fused Single-Pass Markov Head + Argmax (cuts 5 DRAM round-trips in draft_mtp!)
// ============================================================================

inline uint float_to_sortable_v6(float f) {
    uint u = as_type<uint>(f);
    uint mask = -int(u >> 31) | 0x80000000u;
    return u ^ mask;
}

kernel void indexer_select_topk_fast(
    device const float* scores [[buffer(0)]],
    device int*         out_idx [[buffer(1)]],
    constant IndexerParams& P   [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    uint cur_pos = (P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + P.leaf_depth) : (P.start_pos + m);
    uint visible = (cur_pos + 1u) / P.ratio;
    device int* dst = out_idx + ulong(m) * P.topk;
    if (P.comp_len <= P.topk || visible <= P.topk) {
        for (uint t = tid; t < P.topk; t += 256u) dst[t] = (t < visible) ? int(t) : -1;
        return;
    }
    uint k = P.topk;
    device const float* sc = scores + ulong(m) * P.comp_len;
    threadgroup atomic_uint hist[2048];
    for (uint b = tid; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < visible; i += 256u) {
        uint key = float_to_sortable_v6(sc[i]);
        atomic_fetch_add_explicit(&hist[key >> 21], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint thresh_b;
    threadgroup atomic_uint out_cursor;
    threadgroup atomic_uint eq_cursor;
    if (tid == 0u) {
        uint acc = 0u, tb = 0u;
        for (int b = 2047; b >= 0; --b) {
            uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= k) { tb = uint(b); break; }
            acc += c;
        }
        thresh_b = tb;
        atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
        atomic_store_explicit(&eq_cursor, acc, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tb = thresh_b;
    for (uint i = tid; i < visible; i += 256u) {
        uint b = float_to_sortable_v6(sc[i]) >> 21;
        if (b > tb) {
            uint pos = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
            if (pos < k) dst[pos] = int(i);
        } else if (b == tb) {
            uint pos = atomic_fetch_add_explicit(&eq_cursor, 1u, memory_order_relaxed);
            if (pos < k) dst[pos] = int(i);
        }
    }
}

kernel void fp8_gemm_prefill_64x64_v6(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* C [[buffer(3)]],
    constant GemmParams& P [[buffer(4)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, K_blocks = K >> 5;

    threadgroup float scratch[BM * BN];
    threadgroup half* As = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* Bs = As + BM * BK;
    const uint sg_m = sg_id >> 1, sg_n = sg_id & 1u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < K; k_base += BK) {
        uint row = tid_tg >> 1, col = (tid_tg & 1u) * 16u;
        {
            uint gm = m_base + row;
            threadgroup half* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* xp = X + ulong(gm) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst + 0u)  = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp + 0u)),  -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(dst + 4u)  = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)),  -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(dst + 8u)  = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp + 8u)),  -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(dst + 12u) = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp + 12u)), -65504.0f, 65504.0f));
            } else {
                for (uint u = 0; u < 16u; u += 4u) *reinterpret_cast<threadgroup half4*>(dst + u) = half4(0);
            }
        }
        {
            uint gn = n_base + row;
            threadgroup half* dst = Bs + row * BK + col;
            if (gn < P.N) {
                half sc = decode_e8m0_h(S[(gn >> 5) * K_blocks + (k_base >> 5)]);
                uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + k_base + col);
                *reinterpret_cast<threadgroup half4*>(dst + 0u)  = fp8x4_to_half4_v4(q.x) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 4u)  = fp8x4_to_half4_v4(q.y) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 8u)  = fp8x4_to_half4_v4(q.z) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 12u) = fp8x4_to_half4_v4(q.w) * sc;
            } else {
                for (uint u = 0; u < 16u; u += 4u) *reinterpret_cast<threadgroup half4*>(dst + u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[4], bf[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(af[i], As + (sg_m * 32u + i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(bf[j], Bs + (sg_n * 32u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], scratch + (sg_m * 32u + i * 8u) * BN + (sg_n * 32u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && n_base + c < P.N)
            C[ulong(m_base + r) * P.N + (n_base + c)] = bfloat(scratch[idx]);
    }
}

kernel void moe_build_buckets_and_tiles_16(
    device const uint*  pair_tok   [[buffer(0)]],
    device const uint*  pair_exp   [[buffer(1)]],
    device const float* pair_w     [[buffer(2)]],
    device uint*        sorted_tok [[buffer(3)]],
    device float*       sorted_w   [[buffer(4)]],
    device uint*        pair_to_s  [[buffer(5)]],
    device MoeTile*     tiles      [[buffer(6)]],
    device uint*        ind_w13    [[buffer(7)]],
    device uint*        ind_w2     [[buffer(8)]],
    constant MoeParams& P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384], cursors[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) atomic_fetch_add_explicit(&counts[pair_exp[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, nt = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 16u) tiles[nt++] = MoeTile{e, acc + off, min(16u, c - off), 0u};
            acc += c;
        }
        ind_w13[0] = (2304u + 63u) / 64u; ind_w13[1] = nt; ind_w13[2] = 1u;
        ind_w2[0]  = (5120u + 63u) / 64u; ind_w2[1]  = nt; ind_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) {
        uint s = atomic_fetch_add_explicit(&cursors[pair_exp[p]], 1u, memory_order_relaxed);
        sorted_tok[s] = pair_tok[p]; sorted_w[s] = pair_w[p]; pair_to_s[p] = s;
    }
}

kernel void mxfp4_grouped_w13_swiglu_gemm_16(
    device const bfloat*  X          [[buffer(0)]],
    device const uchar*   W1         [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*   W3         [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint*    sorted_tok [[buffer(5)]],
    device const float*   sorted_w   [[buffer(6)]],
    device const MoeTile* tiles      [[buffer(7)]],
    device bfloat*        Out        [[buffer(8)]],
    constant MoeParams&   P          [[buffer(9)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 16u, BN = 64u, BK = 32u;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * K_blocks;

    threadgroup half scratch_h[BM * BK + 2u * BN * BK];
    threadgroup half* As  = scratch_h;
    threadgroup half* Bs1 = As + BM * BK;
    threadgroup half* Bs3 = Bs1 + BN * BK;
    threadgroup uint tok_ids[BM];
    if (tid_tg < BM) tok_ids[tid_tg] = (tid_tg < tile.count) ? sorted_tok[tile.start + tid_tg] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc1[2][2], acc3[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            acc1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc3[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    for (uint k_base = 0; k_base < K; k_base += BK) {
        if (tid_tg < 64u) {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            threadgroup half* dst = As + row * BK + col;
            if (row < tile.count) {
                device const bfloat* xp = X + ulong(tok_ids[row]) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp)), -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)), -65504.0f, 65504.0f));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst) = half4(0); *reinterpret_cast<threadgroup half4*>(dst+4u) = half4(0);
            }
        }
        {
            uint row = tid_tg >> 1, hi = tid_tg & 1u, gn = n_base + row, col = hi * 16u;
            threadgroup half* d1 = Bs1 + row * BK + col;
            threadgroup half* d3 = Bs3 + row * BK + col;
            if (gn < P.N) {
                uint sb = k_base >> 5;
                half sc1 = decode_e8m0_h(S1[es + ulong(gn) * K_blocks + sb]);
                half sc3 = decode_e8m0_h(S3[es + ulong(gn) * K_blocks + sb]);
                ulong boff = ew + ulong(gn) * K_half + (k_base >> 1) + hi * 8u;
                uint2 v1 = *reinterpret_cast<device const uint2*>(W1 + boff);
                uint2 v3 = *reinterpret_cast<device const uint2*>(W3 + boff);
                *reinterpret_cast<threadgroup half4*>(d1 + 0u)  = half4(FP4_PAIR_LUT[v1.x & 255u], FP4_PAIR_LUT[(v1.x >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d1 + 4u)  = half4(FP4_PAIR_LUT[(v1.x >> 16) & 255u], FP4_PAIR_LUT[v1.x >> 24]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d1 + 8u)  = half4(FP4_PAIR_LUT[v1.y & 255u], FP4_PAIR_LUT[(v1.y >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d1 + 12u) = half4(FP4_PAIR_LUT[(v1.y >> 16) & 255u], FP4_PAIR_LUT[v1.y >> 24]) * sc1;
                *reinterpret_cast<threadgroup half4*>(d3 + 0u)  = half4(FP4_PAIR_LUT[v3.x & 255u], FP4_PAIR_LUT[(v3.x >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup half4*>(d3 + 4u)  = half4(FP4_PAIR_LUT[(v3.x >> 16) & 255u], FP4_PAIR_LUT[v3.x >> 24]) * sc3;
                *reinterpret_cast<threadgroup half4*>(d3 + 8u)  = half4(FP4_PAIR_LUT[v3.y & 255u], FP4_PAIR_LUT[(v3.y >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup half4*>(d3 + 12u) = half4(FP4_PAIR_LUT[(v3.y >> 16) & 255u], FP4_PAIR_LUT[v3.y >> 24]) * sc3;
            } else {
                for (uint u = 0; u < 16u; u += 4u) {
                    *reinterpret_cast<threadgroup half4*>(d1 + u) = half4(0);
                    *reinterpret_cast<threadgroup half4*>(d3 + u) = half4(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf1[2], bf3[2];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(bf1[j], Bs1 + (sg_id * 16u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
                simdgroup_load(bf3[j], Bs3 + (sg_id * 16u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            }
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc1[i][j], af[i], bf1[j], acc1[i][j]);
                    simdgroup_multiply_accumulate(acc3[i][j], af[i], bf3[j], acc3[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* C1 = reinterpret_cast<threadgroup float*>(scratch_h);
    threadgroup float* C3 = C1 + BM * BN;
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc1[i][j], C1 + (i * 8u) * BN + (sg_id * 16u + j * 8u), BN);
            simdgroup_store(acc3[i][j], C3 + (i * 8u) * BN + (sg_id * 16u + j * 8u), BN);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N) {
            float g = C1[idx], u = C3[idx];
            if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u * rw);
        }
    }
}

kernel void mxfp4_grouped_w2_gemm_16(
    device const bfloat*  Mid   [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    device bfloat*        Out   [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]],
    uint tid_tg [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 16u, BN = 64u, BK = 32u;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * K_half;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * K_blocks;

    threadgroup half scratch_h[BM * BK + BN * BK];
    threadgroup half* As = scratch_h;
    threadgroup half* Bs = As + BM * BK;
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0; k_base < K; k_base += BK) {
        if (tid_tg < 64u) {
            uint row = tid_tg >> 2, col = (tid_tg & 3u) * 8u;
            threadgroup half* dst = As + row * BK + col;
            if (row < tile.count) {
                device const bfloat* mp = Mid + ulong(tile.start + row) * K + k_base + col;
                *reinterpret_cast<threadgroup half4*>(dst)      = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(mp)), -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(clamp(float4(*reinterpret_cast<device const bfloat4*>(mp + 4u)), -65504.0f, 65504.0f));
            } else {
                *reinterpret_cast<threadgroup half4*>(dst) = half4(0); *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0);
            }
        }
        {
            uint row = tid_tg >> 1, hi = tid_tg & 1u, gn = n_base + row, col = hi * 16u;
            threadgroup half* dst = Bs + row * BK + col;
            if (gn < P.N) {
                half sc = decode_e8m0_h(S2[es + ulong(gn) * K_blocks + (k_base >> 5)]);
                uint2 v = *reinterpret_cast<device const uint2*>(W2 + ew + ulong(gn) * K_half + (k_base >> 1) + hi * 8u);
                *reinterpret_cast<threadgroup half4*>(dst + 0u)  = half4(FP4_PAIR_LUT[v.x & 255u], FP4_PAIR_LUT[(v.x >> 8) & 255u]) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 4u)  = half4(FP4_PAIR_LUT[(v.x >> 16) & 255u], FP4_PAIR_LUT[v.x >> 24]) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 8u)  = half4(FP4_PAIR_LUT[v.y & 255u], FP4_PAIR_LUT[(v.y >> 8) & 255u]) * sc;
                *reinterpret_cast<threadgroup half4*>(dst + 12u) = half4(FP4_PAIR_LUT[(v.y >> 16) & 255u], FP4_PAIR_LUT[v.y >> 24]) * sc;
            } else {
                for (uint u = 0; u < 16u; u += 4u) *reinterpret_cast<threadgroup half4*>(dst + u) = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 af[2], bf[2];
            #pragma unroll
            for (uint i = 0; i < 2; ++i) simdgroup_load(af[i], As + (i * 8u) * BK + kk, BK);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(bf[j], Bs + (sg_id * 16u + j * 8u) * BK + kk, BK, ulong2(0,0), true);
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                #pragma unroll
                for (uint j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = reinterpret_cast<threadgroup float*>(scratch_h);
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j)
            simdgroup_store(acc[i][j], Cs + (i * 8u) * BN + (sg_id * 16u + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid_tg; idx < BM * BN; idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N)
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat(Cs[idx]);
    }
}

// Fused Markov head + per-TG argmax (8 rows/TG = 16160 TGs, 1 pass over logits instead of 2!)
kernel void markov_add_argmax_tg(
    device const bfloat* mk_emb     [[buffer(0)]],
    device const bfloat* mk_head    [[buffer(1)]],
    device const int*    argmax_buf [[buffer(2)]],
    device const float*  logits     [[buffer(3)]],
    device float*        tg_vals    [[buffer(4)]],
    device int*          tg_idxs    [[buffer(5)]],
    constant MarkovStepParams& P    [[buffer(6)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    uint r0 = tg * 8u + sg * 2u, r1 = min(r0 + 1u, P.V - 1u);
    if (r0 >= P.V) return;
    int prev_tok = argmax_buf[P.step];
    if (prev_tok < 0 || uint(prev_tok) >= P.V) prev_tok = 0;
    device const bfloat* ep  = mk_emb  + ulong(prev_tok) * P.D + tid * 8u;
    device const bfloat* hp0 = mk_head + ulong(r0) * P.D + tid * 8u;
    device const bfloat* hp1 = mk_head + ulong(r1) * P.D + tid * 8u;
    float4 e0 = float4(*reinterpret_cast<device const bfloat4*>(ep));
    float4 e1 = float4(*reinterpret_cast<device const bfloat4*>(ep + 4u));
    float s0 = simd_sum(dot(e0, float4(*reinterpret_cast<device const bfloat4*>(hp0)))
                      + dot(e1, float4(*reinterpret_cast<device const bfloat4*>(hp0 + 4u))));
    float s1 = simd_sum(dot(e0, float4(*reinterpret_cast<device const bfloat4*>(hp1)))
                      + dot(e1, float4(*reinterpret_cast<device const bfloat4*>(hp1 + 4u))));
    threadgroup float sv[4];
    threadgroup int   si[4];
    if (tid == 0u) {
        device const float* lp = logits + ulong(P.step) * P.V;
        float v0 = lp[r0] + s0;
        float v1 = (r0 + 1u < P.V) ? (lp[r1] + s1) : -1e30f;
        if (v1 > v0) { sv[sg] = v1; si[sg] = int(r1); }
        else         { sv[sg] = v0; si[sg] = int(r0); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && tid == 0u) {
        float bv = sv[0]; int bi = si[0];
        for (uint j = 1u; j < 4u; ++j) if (sv[j] > bv) { bv = sv[j]; bi = si[j]; }
        tg_vals[tg] = bv;
        tg_idxs[tg] = bi;
    }
}

kernel void reduce_tg_argmax_step(
    device const float* tg_vals [[buffer(0)]],
    device const int*   tg_idxs [[buffer(1)]],
    device int*         argmax_buf [[buffer(2)]],
    constant MarkovStepParams& P [[buffer(3)]], // P.V = n_tgs, P.step = step (writes argmax_buf[step+1])
    uint tid [[thread_index_in_threadgroup]]
) {
    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < P.V; i += 256u) {
        float v = tg_vals[i];
        if (v > bv) { bv = v; bi = tg_idxs[i]; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup int si[8];
    if ((tid & 31u) == 0u) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sv[0]; int mi = si[0];
        for (uint j = 1u; j < 8u; ++j) if (sv[j] > m || (sv[j] == m && si[j] < mi)) { m = sv[j]; mi = si[j]; }
        argmax_buf[P.step + 1u] = mi;
    }
}

// ============================================================================
// V7: Fused Greedy LM Head + Per-TG Argmax for M=2..8 (Zero 3.1MB b_logits write!)
// Grid: ((129280 + 3)/4 = 32320, 1, 1), TG: (128, 1, 1) -> 4 rows/TG (1 row/SG), 16B loads!
// ============================================================================
template <uint M_S>
inline void bf16_head_fast_argmax_impl(
    device const bfloat* X, device const bfloat* W,
    device float* tg_vals, device int* tg_idxs,
    constant GemmParams& P, uint tid, uint sg, uint tg, uint n_tgs, threadgroup float* sv
) {
    uint r = tg * 4u + sg;
    const uint K = P.K;
    float acc[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) acc[m] = 0.0f;
    if (r < P.N) {
        device const bfloat* wp = W + ulong(r) * K;
        for (uint k = tid * 16u; k < K; k += 512u) {
            float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 0u));
            float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
            float4 w2 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 8u));
            float4 w3 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 12u));
            #pragma unroll
            for (uint m = 0; m < M_S; ++m) {
                device const bfloat* xp = X + ulong(m) * K + k;
                acc[m] += dot(w0, float4(*reinterpret_cast<device const bfloat4*>(xp + 0u)))
                        + dot(w1, float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)))
                        + dot(w2, float4(*reinterpret_cast<device const bfloat4*>(xp + 8u)))
                        + dot(w3, float4(*reinterpret_cast<device const bfloat4*>(xp + 12u)));
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float v = simd_sum(acc[m]);
        if (tid == 0u) sv[m * 4u + sg] = (r < P.N) ? v : -1e30f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && tid < M_S) {
        uint m = tid;
        uint rb = tg * 4u;
        float bv = sv[m * 4u + 0u]; int bi = int(rb);
        for (uint j = 1u; j < 4u; ++j) {
            float v = sv[m * 4u + j];
            if (v > bv) { bv = v; bi = int(rb + j); }
        }
        tg_vals[ulong(m) * n_tgs + tg] = bv;
        tg_idxs[ulong(m) * n_tgs + tg] = bi;
    }
}

#define DEF_HEAD_FAST_ARGMAX(M) \
kernel void bf16_head_fast_argmax_m##M(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], \
    device float* tg_vals [[buffer(2)]], device int* tg_idxs [[buffer(3)]], constant GemmParams& P [[buffer(4)]], \
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]], uint n_tgs [[threadgroups_per_grid]]) { \
    threadgroup float sv[M * 4]; bf16_head_fast_argmax_impl<M>(X, W, tg_vals, tg_idxs, P, tid, sg, tg, n_tgs, sv); \
}
DEF_HEAD_FAST_ARGMAX(2)
DEF_HEAD_FAST_ARGMAX(3)
DEF_HEAD_FAST_ARGMAX(4)
DEF_HEAD_FAST_ARGMAX(5)
DEF_HEAD_FAST_ARGMAX(6)
DEF_HEAD_FAST_ARGMAX(7)
DEF_HEAD_FAST_ARGMAX(8)

kernel void reduce_tg_argmax_multi(
    device const float* tg_vals [[buffer(0)]], device const int* tg_idxs [[buffer(1)]],
    device int* out_argmax [[buffer(2)]], constant uint& n_tgs [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint m [[threadgroup_position_in_grid]]
) {
    device const float* vp = tg_vals + ulong(m) * n_tgs;
    device const int*   ip = tg_idxs + ulong(m) * n_tgs;
    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < n_tgs; i += 256u) {
        float v = vp[i];
        if (v > bv) { bv = v; bi = ip[i]; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup int si[8];
    if ((tid & 31u) == 0u) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mv = sv[0]; int mi = si[0];
        for (uint j = 1u; j < 8u; ++j) if (sv[j] > mv || (sv[j] == mv && si[j] < mi)) { mv = sv[j]; mi = si[j]; }
        out_argmax[m] = mi;
    }
}

// ============================================================================
// V8: Metal 4 MetalPerformancePrimitives (mpp::tensor_ops::matmul2d) + Native Apple9 bfloat MMA
// ============================================================================
constant bfloat2 FP4_PAIR_LUT_BF[256] = {
    bfloat2(0.0bf,0.0bf), bfloat2(0.5bf,0.0bf), bfloat2(1.0bf,0.0bf), bfloat2(1.5bf,0.0bf), bfloat2(2.0bf,0.0bf), bfloat2(3.0bf,0.0bf), bfloat2(4.0bf,0.0bf), bfloat2(6.0bf,0.0bf),
    bfloat2(-0.0bf,0.0bf), bfloat2(-0.5bf,0.0bf), bfloat2(-1.0bf,0.0bf), bfloat2(-1.5bf,0.0bf), bfloat2(-2.0bf,0.0bf), bfloat2(-3.0bf,0.0bf), bfloat2(-4.0bf,0.0bf), bfloat2(-6.0bf,0.0bf),
    bfloat2(0.0bf,0.5bf), bfloat2(0.5bf,0.5bf), bfloat2(1.0bf,0.5bf), bfloat2(1.5bf,0.5bf), bfloat2(2.0bf,0.5bf), bfloat2(3.0bf,0.5bf), bfloat2(4.0bf,0.5bf), bfloat2(6.0bf,0.5bf),
    bfloat2(-0.0bf,0.5bf), bfloat2(-0.5bf,0.5bf), bfloat2(-1.0bf,0.5bf), bfloat2(-1.5bf,0.5bf), bfloat2(-2.0bf,0.5bf), bfloat2(-3.0bf,0.5bf), bfloat2(-4.0bf,0.5bf), bfloat2(-6.0bf,0.5bf),
    bfloat2(0.0bf,1.0bf), bfloat2(0.5bf,1.0bf), bfloat2(1.0bf,1.0bf), bfloat2(1.5bf,1.0bf), bfloat2(2.0bf,1.0bf), bfloat2(3.0bf,1.0bf), bfloat2(4.0bf,1.0bf), bfloat2(6.0bf,1.0bf),
    bfloat2(-0.0bf,1.0bf), bfloat2(-0.5bf,1.0bf), bfloat2(-1.0bf,1.0bf), bfloat2(-1.5bf,1.0bf), bfloat2(-2.0bf,1.0bf), bfloat2(-3.0bf,1.0bf), bfloat2(-4.0bf,1.0bf), bfloat2(-6.0bf,1.0bf),
    bfloat2(0.0bf,1.5bf), bfloat2(0.5bf,1.5bf), bfloat2(1.0bf,1.5bf), bfloat2(1.5bf,1.5bf), bfloat2(2.0bf,1.5bf), bfloat2(3.0bf,1.5bf), bfloat2(4.0bf,1.5bf), bfloat2(6.0bf,1.5bf),
    bfloat2(-0.0bf,1.5bf), bfloat2(-0.5bf,1.5bf), bfloat2(-1.0bf,1.5bf), bfloat2(-1.5bf,1.5bf), bfloat2(-2.0bf,1.5bf), bfloat2(-3.0bf,1.5bf), bfloat2(-4.0bf,1.5bf), bfloat2(-6.0bf,1.5bf),
    bfloat2(0.0bf,2.0bf), bfloat2(0.5bf,2.0bf), bfloat2(1.0bf,2.0bf), bfloat2(1.5bf,2.0bf), bfloat2(2.0bf,2.0bf), bfloat2(3.0bf,2.0bf), bfloat2(4.0bf,2.0bf), bfloat2(6.0bf,2.0bf),
    bfloat2(-0.0bf,2.0bf), bfloat2(-0.5bf,2.0bf), bfloat2(-1.0bf,2.0bf), bfloat2(-1.5bf,2.0bf), bfloat2(-2.0bf,2.0bf), bfloat2(-3.0bf,2.0bf), bfloat2(-4.0bf,2.0bf), bfloat2(-6.0bf,2.0bf),
    bfloat2(0.0bf,3.0bf), bfloat2(0.5bf,3.0bf), bfloat2(1.0bf,3.0bf), bfloat2(1.5bf,3.0bf), bfloat2(2.0bf,3.0bf), bfloat2(3.0bf,3.0bf), bfloat2(4.0bf,3.0bf), bfloat2(6.0bf,3.0bf),
    bfloat2(-0.0bf,3.0bf), bfloat2(-0.5bf,3.0bf), bfloat2(-1.0bf,3.0bf), bfloat2(-1.5bf,3.0bf), bfloat2(-2.0bf,3.0bf), bfloat2(-3.0bf,3.0bf), bfloat2(-4.0bf,3.0bf), bfloat2(-6.0bf,3.0bf),
    bfloat2(0.0bf,4.0bf), bfloat2(0.5bf,4.0bf), bfloat2(1.0bf,4.0bf), bfloat2(1.5bf,4.0bf), bfloat2(2.0bf,4.0bf), bfloat2(3.0bf,4.0bf), bfloat2(4.0bf,4.0bf), bfloat2(6.0bf,4.0bf),
    bfloat2(-0.0bf,4.0bf), bfloat2(-0.5bf,4.0bf), bfloat2(-1.0bf,4.0bf), bfloat2(-1.5bf,4.0bf), bfloat2(-2.0bf,4.0bf), bfloat2(-3.0bf,4.0bf), bfloat2(-4.0bf,4.0bf), bfloat2(-6.0bf,4.0bf),
    bfloat2(0.0bf,6.0bf), bfloat2(0.5bf,6.0bf), bfloat2(1.0bf,6.0bf), bfloat2(1.5bf,6.0bf), bfloat2(2.0bf,6.0bf), bfloat2(3.0bf,6.0bf), bfloat2(4.0bf,6.0bf), bfloat2(6.0bf,6.0bf),
    bfloat2(-0.0bf,6.0bf), bfloat2(-0.5bf,6.0bf), bfloat2(-1.0bf,6.0bf), bfloat2(-1.5bf,6.0bf), bfloat2(-2.0bf,6.0bf), bfloat2(-3.0bf,6.0bf), bfloat2(-4.0bf,6.0bf), bfloat2(-6.0bf,6.0bf),
    bfloat2(0.0bf,-0.0bf), bfloat2(0.5bf,-0.0bf), bfloat2(1.0bf,-0.0bf), bfloat2(1.5bf,-0.0bf), bfloat2(2.0bf,-0.0bf), bfloat2(3.0bf,-0.0bf), bfloat2(4.0bf,-0.0bf), bfloat2(6.0bf,-0.0bf),
    bfloat2(-0.0bf,-0.0bf), bfloat2(-0.5bf,-0.0bf), bfloat2(-1.0bf,-0.0bf), bfloat2(-1.5bf,-0.0bf), bfloat2(-2.0bf,-0.0bf), bfloat2(-3.0bf,-0.0bf), bfloat2(-4.0bf,-0.0bf), bfloat2(-6.0bf,-0.0bf),
    bfloat2(0.0bf,-0.5bf), bfloat2(0.5bf,-0.5bf), bfloat2(1.0bf,-0.5bf), bfloat2(1.5bf,-0.5bf), bfloat2(2.0bf,-0.5bf), bfloat2(3.0bf,-0.5bf), bfloat2(4.0bf,-0.5bf), bfloat2(6.0bf,-0.5bf),
    bfloat2(-0.0bf,-0.5bf), bfloat2(-0.5bf,-0.5bf), bfloat2(-1.0bf,-0.5bf), bfloat2(-1.5bf,-0.5bf), bfloat2(-2.0bf,-0.5bf), bfloat2(-3.0bf,-0.5bf), bfloat2(-4.0bf,-0.5bf), bfloat2(-6.0bf,-0.5bf),
    bfloat2(0.0bf,-1.0bf), bfloat2(0.5bf,-1.0bf), bfloat2(1.0bf,-1.0bf), bfloat2(1.5bf,-1.0bf), bfloat2(2.0bf,-1.0bf), bfloat2(3.0bf,-1.0bf), bfloat2(4.0bf,-1.0bf), bfloat2(6.0bf,-1.0bf),
    bfloat2(-0.0bf,-1.0bf), bfloat2(-0.5bf,-1.0bf), bfloat2(-1.0bf,-1.0bf), bfloat2(-1.5bf,-1.0bf), bfloat2(-2.0bf,-1.0bf), bfloat2(-3.0bf,-1.0bf), bfloat2(-4.0bf,-1.0bf), bfloat2(-6.0bf,-1.0bf),
    bfloat2(0.0bf,-1.5bf), bfloat2(0.5bf,-1.5bf), bfloat2(1.0bf,-1.5bf), bfloat2(1.5bf,-1.5bf), bfloat2(2.0bf,-1.5bf), bfloat2(3.0bf,-1.5bf), bfloat2(4.0bf,-1.5bf), bfloat2(6.0bf,-1.5bf),
    bfloat2(-0.0bf,-1.5bf), bfloat2(-0.5bf,-1.5bf), bfloat2(-1.0bf,-1.5bf), bfloat2(-1.5bf,-1.5bf), bfloat2(-2.0bf,-1.5bf), bfloat2(-3.0bf,-1.5bf), bfloat2(-4.0bf,-1.5bf), bfloat2(-6.0bf,-1.5bf),
    bfloat2(0.0bf,-2.0bf), bfloat2(0.5bf,-2.0bf), bfloat2(1.0bf,-2.0bf), bfloat2(1.5bf,-2.0bf), bfloat2(2.0bf,-2.0bf), bfloat2(3.0bf,-2.0bf), bfloat2(4.0bf,-2.0bf), bfloat2(6.0bf,-2.0bf),
    bfloat2(-0.0bf,-2.0bf), bfloat2(-0.5bf,-2.0bf), bfloat2(-1.0bf,-2.0bf), bfloat2(-1.5bf,-2.0bf), bfloat2(-2.0bf,-2.0bf), bfloat2(-3.0bf,-2.0bf), bfloat2(-4.0bf,-2.0bf), bfloat2(-6.0bf,-2.0bf),
    bfloat2(0.0bf,-3.0bf), bfloat2(0.5bf,-3.0bf), bfloat2(1.0bf,-3.0bf), bfloat2(1.5bf,-3.0bf), bfloat2(2.0bf,-3.0bf), bfloat2(3.0bf,-3.0bf), bfloat2(4.0bf,-3.0bf), bfloat2(6.0bf,-3.0bf),
    bfloat2(-0.0bf,-3.0bf), bfloat2(-0.5bf,-3.0bf), bfloat2(-1.0bf,-3.0bf), bfloat2(-1.5bf,-3.0bf), bfloat2(-2.0bf,-3.0bf), bfloat2(-3.0bf,-3.0bf), bfloat2(-4.0bf,-3.0bf), bfloat2(-6.0bf,-3.0bf),
    bfloat2(0.0bf,-4.0bf), bfloat2(0.5bf,-4.0bf), bfloat2(1.0bf,-4.0bf), bfloat2(1.5bf,-4.0bf), bfloat2(2.0bf,-4.0bf), bfloat2(3.0bf,-4.0bf), bfloat2(4.0bf,-4.0bf), bfloat2(6.0bf,-4.0bf),
    bfloat2(-0.0bf,-4.0bf), bfloat2(-0.5bf,-4.0bf), bfloat2(-1.0bf,-4.0bf), bfloat2(-1.5bf,-4.0bf), bfloat2(-2.0bf,-4.0bf), bfloat2(-3.0bf,-4.0bf), bfloat2(-4.0bf,-4.0bf), bfloat2(-6.0bf,-4.0bf),
    bfloat2(0.0bf,-6.0bf), bfloat2(0.5bf,-6.0bf), bfloat2(1.0bf,-6.0bf), bfloat2(1.5bf,-6.0bf), bfloat2(2.0bf,-6.0bf), bfloat2(3.0bf,-6.0bf), bfloat2(4.0bf,-6.0bf), bfloat2(6.0bf,-6.0bf),
    bfloat2(-0.0bf,-6.0bf), bfloat2(-0.5bf,-6.0bf), bfloat2(-1.0bf,-6.0bf), bfloat2(-1.5bf,-6.0bf), bfloat2(-2.0bf,-6.0bf), bfloat2(-3.0bf,-6.0bf), bfloat2(-4.0bf,-6.0bf), bfloat2(-6.0bf,-6.0bf)
};

inline bfloat decode_e8m0_bf_v8(uchar s) {
    return as_type<bfloat>(ushort(uint(s) << 7));
}

inline bfloat fp8_to_bf_v8(uchar b) {
    ushort s = ushort(b & 0x80u) << 8;
    ushort e = (b >> 3) & 0x0Fu;
    ushort m = b & 0x07u;
    ushort v = (e == 0u) ? ((m == 0u) ? 0 : as_type<ushort>(bfloat(float(m) * 0.001953125f)))
                         : (ushort((e + 120u) << 7) | (m << 4));
    return as_type<bfloat>(ushort(s | v));
}

inline bfloat4 fp8x4_to_bf4_v8(uint u) {
    return bfloat4(fp8_to_bf_v8(uchar(u)), fp8_to_bf_v8(uchar(u >> 8)),
                   fp8_to_bf_v8(uchar(u >> 16)), fp8_to_bf_v8(uchar(u >> 24)));
}

// 1. V8 Metal 4 MPP FP8 Prefill GEMM 64x64x32 (128T, 23.71 TFLOPS)
kernel void fp8_gemm_prefill_mpp_v8(
    device const bfloat* X [[buffer(0)]],
    device const uchar*  W [[buffer(1)]],
    device const uchar*  S [[buffer(2)]],
    device bfloat*       C [[buffer(3)]],
    constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kb = K >> 5;

    threadgroup float Cs[BM * BN];
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(Cs);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    for (uint kb = 0; kb < K; kb += BK) {
        uint row = tid >> 1, col = (tid & 1u) * 16u;
        {
            uint gm = m_base + row;
            threadgroup bfloat* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* xp = X + ulong(gm) * K + kb + col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        {
            uint gn = n_base + row;
            threadgroup bfloat* dst = Bs + row * BK + col;
            if (gn < P.N) {
                bfloat sc = decode_e8m0_bf_v8(S[(gn >> 5) * Kb + (kb >> 5)]);
                uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + col);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 0u)  = fp8x4_to_bf4_v8(q.x) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u)  = fp8x4_to_bf4_v8(q.y) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 8u)  = fp8x4_to_bf4_v8(q.z) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = fp8x4_to_bf4_v8(q.w) * sc;
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tCs = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_acc.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && n_base + c < P.N) C[ulong(m_base + r) * P.N + (n_base + c)] = bfloat(Cs[idx]);
    }
}

// 2. V8 Metal 4 MPP Grouped WO_A FP8 Prefill 64x64x32 (128T)
kernel void wo_a_fp8_prefill_mpp_v8(
    device const bfloat* O [[buffer(0)]],
    device const uchar*  W [[buffer(1)]],
    device const uchar*  S [[buffer(2)]],
    device bfloat*       Y [[buffer(3)]],
    constant GroupParams& P [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint g = tg.z, m_base = tg.y * BM, r_base = tg.x * BN;
    if (g >= P.G || m_base >= P.M || r_base >= P.R) return;
    const uint D = P.D, D_blocks = D >> 5;
    const ulong o_stride = ulong(P.G) * D;
    const uint out_N = P.G * P.R;

    threadgroup float Cs[BM * BN];
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(Cs);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    for (uint kb = 0; kb < D; kb += BK) {
        uint row = tid >> 1, col = (tid & 1u) * 16u;
        {
            uint gm = m_base + row;
            threadgroup bfloat* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* op_ptr = O + ulong(gm) * o_stride + ulong(g) * D + kb + col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(op_ptr + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(op_ptr + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        {
            uint gr = g * P.R + r_base + row;
            threadgroup bfloat* dst = Bs + row * BK + col;
            if (r_base + row < P.R) {
                bfloat sc = decode_e8m0_bf_v8(S[(gr >> 5) * D_blocks + (kb >> 5)]);
                uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(gr) * D + kb + col);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 0u)  = fp8x4_to_bf4_v8(q.x) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u)  = fp8x4_to_bf4_v8(q.y) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 8u)  = fp8x4_to_bf4_v8(q.z) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = fp8x4_to_bf4_v8(q.w) * sc;
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tCs = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_acc.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && r_base + c < P.R)
            Y[ulong(m_base + r) * out_N + (g * P.R + r_base + c)] = bfloat(Cs[idx]);
    }
}

// 3. V8 Metal 4 MPP Fused Shared W1+W3+SwiGLU Prefill 64x32x32 (128T)
kernel void shared_w13_swiglu_prefill_mpp_v8(
    device const bfloat* X  [[buffer(0)]],
    device const uchar*  W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*  W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device bfloat*       Y  [[buffer(5)]],
    constant MoeParams&  P  [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 32, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kb = K >> 5;

    threadgroup float scratch[2 * BM * BN]; // 16 KB aliased
    threadgroup bfloat* As  = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs1 = As + BM * BK;
    threadgroup bfloat* Bs3 = Bs1 + BN * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As,  extents<int32_t, BK, BM>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs1, extents<int32_t, BK, BN>());
    auto tB3 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs3, extents<int32_t, BK, BN>());
    auto c1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB3), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) { c1[i] = 0.0f; c3[i] = 0.0f; }

    for (uint kb = 0; kb < K; kb += BK) {
        {
            uint row = tid >> 1, col = (tid & 1u) * 16u, gm = m_base + row;
            threadgroup bfloat* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* xp = X + ulong(gm) * K + kb + col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        {
            uint row = tid >> 2, col = (tid & 3u) * 8u, gn = n_base + row;
            threadgroup bfloat* d1 = Bs1 + row * BK + col;
            threadgroup bfloat* d3 = Bs3 + row * BK + col;
            if (gn < P.N) {
                uint sidx = (gn >> 5) * Kb + (kb >> 5);
                bfloat sc1 = decode_e8m0_bf_v8(S1[sidx]), sc3 = decode_e8m0_bf_v8(S3[sidx]);
                uint2 q1 = *reinterpret_cast<device const uint2*>(W1 + ulong(gn) * K + kb + col);
                uint2 q3 = *reinterpret_cast<device const uint2*>(W3 + ulong(gn) * K + kb + col);
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 0u) = fp8x4_to_bf4_v8(q1.x) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 4u) = fp8x4_to_bf4_v8(q1.y) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 0u) = fp8x4_to_bf4_v8(q3.x) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 4u) = fp8x4_to_bf4_v8(q3.y) * sc3;
            } else {
                *reinterpret_cast<threadgroup uint4*>(d1) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(d3) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB1, c1);
        op.run(tA, tB3, c3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* C1 = scratch;
    threadgroup float* C3 = scratch + BM * BN;
    auto tC1 = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(C1, extents<int32_t, BN, BM>());
    auto tC3 = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(C3, extents<int32_t, BN, BM>());
    c1.store(tC1);
    c3.store(tC3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 5, c = idx & 31u;
        if (m_base + r < P.M && n_base + c < P.N) {
            float g = C1[idx], u = C3[idx];
            if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
            Y[ulong(m_base + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u);
        }
    }
}

// 4. V8 Metal 4 MPP BF16 Prefill GEMM 64x64x32 (128T, bounds-safe for N=32, 128, 384, 512)
template <int OUT_MODE>
inline void bf16_gemm_prefill_mpp_impl(
    device const bfloat* X, device const bfloat* W, device void* C_out, constant GemmParams& P,
    threadgroup float* Cs, uint tid, uint2 tg
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K;

    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(Cs);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    for (uint kb = 0; kb < K; kb += BK) {
        uint row = tid >> 1, col = (tid & 1u) * 16u;
        {
            uint gm = m_base + row;
            threadgroup bfloat* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* xp = X + ulong(gm) * K + kb + col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        {
            uint gn = n_base + row;
            threadgroup bfloat* dst = Bs + row * BK + col;
            if (gn < P.N) {
                device const bfloat* wp = W + ulong(gn) * K + kb + col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(wp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(wp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tCs = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_acc.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && n_base + c < P.N) {
            ulong off = ulong(m_base + r) * P.N + (n_base + c);
            if (OUT_MODE == 1) {
                reinterpret_cast<device float*>(C_out)[off] = Cs[idx];
            } else if (OUT_MODE == 2) {
                float logit = Cs[idx];
                float sp = (logit > 20.0f) ? logit : log(1.0f + exp(logit));
                reinterpret_cast<device float*>(C_out)[off] = sqrt(max(sp, 0.0f));
            } else {
                reinterpret_cast<device bfloat*>(C_out)[off] = bfloat(Cs[idx]);
            }
        }
    }
}

kernel void bf16_gemm_prefill_mpp_to_bf16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float Cs[64 * 64];
    bf16_gemm_prefill_mpp_impl<0>(X, W, C, P, Cs, tid, tg);
}

kernel void bf16_gemm_prefill_mpp_to_f32(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float Cs[64 * 64];
    bf16_gemm_prefill_mpp_impl<1>(X, W, C, P, Cs, tid, tg);
}

kernel void bf16_gemm_prefill_mpp_moe_gate(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup float Cs[64 * 64];
    bf16_gemm_prefill_mpp_impl<2>(X, W, C, P, Cs, tid, tg);
}

// 5. V8 Dual-Tile Bucket Builder: builds BM=16 tiles for W13 (21.81 TF) AND BM=32 tiles for W2 (21.5+ TF)!
kernel void moe_build_buckets_and_tiles_v8(
    device const uint*  pair_tok   [[buffer(0)]],
    device const uint*  pair_exp   [[buffer(1)]],
    device const float* pair_w     [[buffer(2)]],
    device uint*        sorted_tok [[buffer(3)]],
    device float*       sorted_w   [[buffer(4)]],
    device uint*        pair_to_s  [[buffer(5)]],
    device MoeTile*     tiles16    [[buffer(6)]],
    device MoeTile*     tiles32    [[buffer(7)]],
    device uint*        ind_w13    [[buffer(8)]],
    device uint*        ind_w2     [[buffer(9)]],
    constant MoeParams& P          [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384], cursors[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) atomic_fetch_add_explicit(&counts[pair_exp[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, nt16 = 0u, nt32 = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 16u) tiles16[nt16++] = MoeTile{e, acc + off, min(16u, c - off), 0u};
            for (uint off = 0u; off < c; off += 32u) tiles32[nt32++] = MoeTile{e, acc + off, min(32u, c - off), 0u};
            acc += c;
        }
        ind_w13[0] = (2304u + 63u) / 64u; ind_w13[1] = nt16; ind_w13[2] = 1u;
        ind_w2[0]  = (5120u + 63u) / 64u; ind_w2[1]  = nt32; ind_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) {
        uint s = atomic_fetch_add_explicit(&cursors[pair_exp[p]], 1u, memory_order_relaxed);
        sorted_tok[s] = pair_tok[p]; sorted_w[s] = pair_w[p]; pair_to_s[p] = s;
    }
}

// 6. V8 Metal 4 MPP Grouped MXFP4 W13+SwiGLU (BM=16, BN=64, BK=32, 128T, 21.81 TFLOPS)
kernel void mxfp4_grouped_w13_swiglu_mpp_16(
    device const bfloat*  X          [[buffer(0)]],
    device const uchar*   W1         [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*   W3         [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint*    sorted_tok [[buffer(5)]],
    device const float*   sorted_w   [[buffer(6)]],
    device const MoeTile* tiles      [[buffer(7)]],
    device bfloat*        Out        [[buffer(8)]],
    constant MoeParams&   P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 16, BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * Kb;

    threadgroup float scratch[2304]; // max(As+Bs1+Bs3 = 9216B, C1+C3 = 8192B)
    threadgroup uint tok_ids[BM];
    if (tid < tile.count) tok_ids[tid] = sorted_tok[tile.start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat* As  = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs1 = As + BM * BK;
    threadgroup bfloat* Bs3 = Bs1 + BN * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As,  extents<int32_t, BK, BM>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs1, extents<int32_t, BK, BN>());
    auto tB3 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs3, extents<int32_t, BK, BN>());
    auto c1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB3), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) { c1[i] = 0.0f; c3[i] = 0.0f; }

    for (uint kb = 0; kb < K; kb += BK) {
        if (tid < 64u) {
            uint row = tid >> 2, col = (tid & 3u) * 8u;
            threadgroup bfloat* dst = As + row * BK + col;
            if (row < tile.count)
                *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<device const uint4*>(X + ulong(tok_ids[row]) * K + kb + col);
            else
                *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0);
        }
        {
            uint row = tid >> 1, hi = tid & 1u, gn = n_base + row, col = hi * 16u;
            threadgroup bfloat* d1 = Bs1 + row * BK + col;
            threadgroup bfloat* d3 = Bs3 + row * BK + col;
            if (gn < P.N) {
                ulong so = es + ulong(gn) * Kb + (kb >> 5);
                ulong wo = ew + ulong(gn) * Kh + (kb >> 1) + hi * 8u;
                bfloat sc1 = decode_e8m0_bf_v8(scale_code(S1,so,112u)), sc3 = decode_e8m0_bf_v8(scale_code(S3,so,112u));
                uint2 v1 = *reinterpret_cast<device const uint2*>(W1 + wo);
                uint2 v3 = *reinterpret_cast<device const uint2*>(W3 + wo);
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v1.x & 255u], FP4_PAIR_LUT_BF[(v1.x >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v1.x >> 16) & 255u], FP4_PAIR_LUT_BF[v1.x >> 24]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v1.y & 255u], FP4_PAIR_LUT_BF[(v1.y >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v1.y >> 16) & 255u], FP4_PAIR_LUT_BF[v1.y >> 24]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v3.x & 255u], FP4_PAIR_LUT_BF[(v3.x >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v3.x >> 16) & 255u], FP4_PAIR_LUT_BF[v3.x >> 24]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v3.y & 255u], FP4_PAIR_LUT_BF[(v3.y >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v3.y >> 16) & 255u], FP4_PAIR_LUT_BF[v3.y >> 24]) * sc3;
            } else {
                *reinterpret_cast<threadgroup uint4*>(d1 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d1 + 8u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(d3 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d3 + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB1, c1);
        op.run(tA, tB3, c3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* C1 = scratch;
    threadgroup float* C3 = scratch + BM * BN;
    auto tC1 = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(C1, extents<int32_t, BN, BM>());
    auto tC3 = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(C3, extents<int32_t, BN, BM>());
    c1.store(tC1);
    c3.store(tC3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N) {
            float g = C1[idx], u = C3[idx];
            if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u * rw);
        }
    }
}

// 7. V8 Metal 4 MPP Grouped MXFP4 W2 (BM=32, BN=64, BK=32, 128T, ~21.5+ TFLOPS)
kernel void mxfp4_grouped_w2_mpp_32(
    device const bfloat*  Mid   [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    device bfloat*        Out   [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * Kb;

    threadgroup float Cs[BM * BN]; // 8 KB aliased (As=2KB + Bs=4KB = 6KB, Cs=8KB)
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(Cs);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    for (uint kb = 0; kb < K; kb += BK) {
        {
            uint row = tid >> 2, col = (tid & 3u) * 8u;
            threadgroup bfloat* dst = As + row * BK + col;
            if (row < tile.count)
                *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<device const uint4*>(Mid + ulong(tile.start + row) * K + kb + col);
            else
                *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0);
        }
        {
            uint row = tid >> 1, hi = tid & 1u, gn = n_base + row, col = hi * 16u;
            threadgroup bfloat* dst = Bs + row * BK + col;
            if (gn < P.N) {
                bfloat sc = decode_e8m0_bf_v8(scale_code(S2,es + ulong(gn) * Kb + (kb >> 5),112u));
                uint2 v = *reinterpret_cast<device const uint2*>(W2 + ew + ulong(gn) * Kh + (kb >> 1) + hi * 8u);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v.x & 255u], FP4_PAIR_LUT_BF[(v.x >> 8) & 255u]) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v.x >> 16) & 255u], FP4_PAIR_LUT_BF[v.x >> 24]) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v.y & 255u], FP4_PAIR_LUT_BF[(v.y >> 8) & 255u]) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v.y >> 16) & 255u], FP4_PAIR_LUT_BF[v.y >> 24]) * sc;
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tCs = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_acc.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N)
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat(Cs[idx]);
    }
}

// ============================================================================
// V10: BARE-METAL DECODE FUSION, M=8 SPILL FIX, DEDUP_V4 HALF4 MOE, & MTP V10
// ============================================================================

// 1. V10 FP8 M=8 (32T 2r X-loaded-first -> 486 GB/s vs 361 GB/s v4_m8, +34.7%!)
kernel void fp8_gemv_v10_m8(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant GemmParams& P [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]
) {
    const uint row0 = tg * 2u;
    if (row0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    const uint row1 = min(row0 + 1u, P.N - 1u);
    float a0[8], a1[8];
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    device const uint2* w0 = reinterpret_cast<device const uint2*>(W + ulong(row0) * K);
    device const uint2* w1 = reinterpret_cast<device const uint2*>(W + ulong(row1) * K);
    device const uchar* sp = S + ulong(row0 >> 5) * Kb;
    uint sub = (lane & 3u) * 8u, sub4 = lane & 3u;

    for (uint kb = lane >> 2; kb < Kb; kb += 8u) {
        float sc = decode_e8m0(sp[kb]);
        half4 xa[8], xb[8];
        uint xk = kb * 32u + sub;
        #pragma unroll
        for (uint m = 0; m < 8u; ++m) {
            device const bfloat* xp = X + ulong(m) * K + xk;
            xa[m] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp))*sc);
            xb[m] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u))*sc);
        }
        uint off = kb * 4u + sub4;
        uint2 q0 = w0[off];
        half4 w0a = lut_h4_v7(q0.x), w0b = lut_h4_v7(q0.y);
        #pragma unroll
        for (uint m = 0; m < 8u; ++m) a0[m] += float(dot(xa[m], w0a) + dot(xb[m], w0b));
        uint2 q1 = w1[off];
        half4 w1a = lut_h4_v7(q1.x), w1b = lut_h4_v7(q1.y);
        #pragma unroll
        for (uint m = 0; m < 8u; ++m) a1[m] += float(dot(xa[m], w1a) + dot(xb[m], w1b));
    }
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]);
        if (lane == 0u) {
            Y[ulong(m) * P.N + row0] = bfloat(s0);
            if (row0 + 1u < P.N) Y[ulong(m) * P.N + row0 + 1u] = bfloat(s1);
        }
    }
}

// 2. V10 MXFP4 MoE Dedup V4 (FP4_PAIR_LUT half4, decode-once across CNT=1..4 tokens -> +13.8%!)
template <uint CNT>
inline void mxfp4_w13_dedup_v4_static(
    device const bfloat* X,
    device const uchar* w1_0, device const uchar* w1_1, device const uchar* s1_0, device const uchar* s1_1,
    device const uchar* w3_0, device const uchar* w3_1, device const uchar* s3_0, device const uchar* s3_1,
    device const DedupExp& D, uint c_off, device bfloat* Out, constant MoeParams& P, uint row_base, uint tid
) {
    const uint K = P.K, r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const bfloat* xp0 = X + ulong(D.tok[c_off + 0u]) * K;
    device const bfloat* xp1 = (CNT >= 2u) ? (X + ulong(D.tok[c_off + 1u]) * K) : xp0;
    device const bfloat* xp2 = (CNT >= 3u) ? (X + ulong(D.tok[c_off + 2u]) * K) : xp0;
    device const bfloat* xp3 = (CNT >= 4u) ? (X + ulong(D.tok[c_off + 3u]) * K) : xp0;

    float g0[CNT], g1[CNT], u0[CNT], u1[CNT];
    #pragma unroll
    for (uint c = 0; c < CNT; ++c) { g0[c] = 0.0f; g1[c] = 0.0f; u0[c] = 0.0f; u1[c] = 0.0f; }

    const uint lane_k_off = tid * 8u, lane_b_off = tid * 4u, lane_sb = tid >> 2;
    for (uint k_base = 0u; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off, kb = (k_base >> 1) + lane_b_off, sb = (k_base >> 5) + lane_sb;
        half4 xlo[CNT], xhi[CNT];
        xlo[0] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp0 + k)));
        xhi[0] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp0 + k + 4u)));
        if (CNT >= 2u) {
            xlo[1] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp1 + k)));
            xhi[1] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp1 + k + 4u)));
        }
        if (CNT >= 3u) {
            xlo[2] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp2 + k)));
            xhi[2] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp2 + k + 4u)));
        }
        if (CNT >= 4u) {
            xlo[3] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp3 + k)));
            xhi[3] = half4(float4(*reinterpret_cast<device const bfloat4*>(xp3 + k + 4u)));
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w1_0 + kb);
            float sc = decode_e8m0(scale_code(s1_0,sb,(P.topk==3u?111u:112u)));
            half4 wa = half4(FP4_PAIR_LUT[q.x], FP4_PAIR_LUT[q.y]);
            half4 wb = half4(FP4_PAIR_LUT[q.z], FP4_PAIR_LUT[q.w]);
            #pragma unroll
            for (uint c = 0; c < CNT; ++c) g0[c] += (float(dot(xlo[c], wa)) + float(dot(xhi[c], wb))) * sc;
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w1_1 + kb);
            float sc = decode_e8m0(scale_code(s1_1,sb,(P.topk==3u?111u:112u)));
            half4 wa = half4(FP4_PAIR_LUT[q.x], FP4_PAIR_LUT[q.y]);
            half4 wb = half4(FP4_PAIR_LUT[q.z], FP4_PAIR_LUT[q.w]);
            #pragma unroll
            for (uint c = 0; c < CNT; ++c) g1[c] += (float(dot(xlo[c], wa)) + float(dot(xhi[c], wb))) * sc;
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w3_0 + kb);
            float sc = decode_e8m0(scale_code(s3_0,sb,(P.topk==3u?111u:112u)));
            half4 wa = half4(FP4_PAIR_LUT[q.x], FP4_PAIR_LUT[q.y]);
            half4 wb = half4(FP4_PAIR_LUT[q.z], FP4_PAIR_LUT[q.w]);
            #pragma unroll
            for (uint c = 0; c < CNT; ++c) u0[c] += (float(dot(xlo[c], wa)) + float(dot(xhi[c], wb))) * sc;
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w3_1 + kb);
            float sc = decode_e8m0(scale_code(s3_1,sb,(P.topk==3u?111u:112u)));
            half4 wa = half4(FP4_PAIR_LUT[q.x], FP4_PAIR_LUT[q.y]);
            half4 wb = half4(FP4_PAIR_LUT[q.z], FP4_PAIR_LUT[q.w]);
            #pragma unroll
            for (uint c = 0; c < CNT; ++c) u1[c] += (float(dot(xlo[c], wa)) + float(dot(xhi[c], wb))) * sc;
        }
    }
    #pragma unroll
    for (uint c = 0; c < CNT; ++c) {
        float sg0 = simd_sum(g0[c]), sg1 = simd_sum(g1[c]);
        float su0 = simd_sum(u0[c]), su1 = simd_sum(u1[c]);
        if (tid == 0u) {
            float lim = P.swiglu_limit;
            if (lim > 0.0f) { sg0 = min(sg0, lim); su0 = clamp(su0, -lim, lim); sg1 = min(sg1, lim); su1 = clamp(su1, -lim, lim); }
            float rw = D.w[c_off + c];
            uint pid = D.pair_id[c_off + c];
            Out[ulong(pid) * P.N + r0] = bfloat((sg0 / (1.0f + exp(-sg0))) * su0 * rw);
            if (r0 + 1u < P.N) Out[ulong(pid) * P.N + r1] = bfloat((sg1 / (1.0f + exp(-sg1))) * su1 * rw);
        }
    }
}

kernel void mxfp4_moe_w13_dedup_v4(
    device const bfloat*   X     [[buffer(0)]],
    device const uchar*    W1    [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*    W3    [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const DedupExp* dedup [[buffer(5)]],
    device bfloat*         Out   [[buffer(6)]],
    constant MoeParams&    P     [[buffer(7)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg.x * 8u + sg * 2u;
    if (row_base >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const uchar* w1_0 = W1 + ew + ulong(r0)*Kh, *w1_1 = W1 + ew + ulong(r1)*Kh;
    device const uchar* s1_0 = S1 + es + ulong(r0)*Kb, *s1_1 = S1 + es + ulong(r1)*Kb;
    device const uchar* w3_0 = W3 + ew + ulong(r0)*Kh, *w3_1 = W3 + ew + ulong(r1)*Kh;
    device const uchar* s3_0 = S3 + es + ulong(r0)*Kb, *s3_1 = S3 + es + ulong(r1)*Kb;
    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 4u)      { mxfp4_w13_dedup_v4_static<4>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row_base,tid); off+=4u; rem-=4u; }
        else if (rem == 3u) { mxfp4_w13_dedup_v4_static<3>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row_base,tid); break; }
        else if (rem == 2u) { mxfp4_w13_dedup_v4_static<2>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row_base,tid); break; }
        else                { mxfp4_w13_dedup_v4_static<1>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row_base,tid); break; }
    }
}

template <uint CNT>
inline void mxfp4_w2_dedup_v4_static(
    device const bfloat* mid_in, device const uchar* w0, device const uchar* w1,
    device const uchar* s0, device const uchar* s1,
    device const DedupExp& D, uint c_off, device bfloat* Out, constant MoeParams& P, uint row_base, uint tid
) {
    const uint K = P.K, r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const bfloat* mp0 = mid_in + ulong(D.pair_id[c_off + 0u]) * K;
    device const bfloat* mp1 = (CNT >= 2u) ? (mid_in + ulong(D.pair_id[c_off + 1u]) * K) : mp0;
    device const bfloat* mp2 = (CNT >= 3u) ? (mid_in + ulong(D.pair_id[c_off + 2u]) * K) : mp0;
    device const bfloat* mp3 = (CNT >= 4u) ? (mid_in + ulong(D.pair_id[c_off + 3u]) * K) : mp0;
    float a0[CNT], a1[CNT];
    #pragma unroll
    for (uint c = 0; c < CNT; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }
    const uint lane_k_off = tid * 8u, lane_b_off = tid * 4u, lane_sb = tid >> 2;
    for (uint k_base = 0u; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off, kb = (k_base >> 1) + lane_b_off, sb = (k_base >> 5) + lane_sb;
        half4 mlo[CNT], mhi[CNT];
        mlo[0] = half4(float4(*reinterpret_cast<device const bfloat4*>(mp0 + k)));
        mhi[0] = half4(float4(*reinterpret_cast<device const bfloat4*>(mp0 + k + 4u)));
        if (CNT >= 2u) { mlo[1] = half4(float4(*reinterpret_cast<device const bfloat4*>(mp1 + k))); mhi[1] = half4(float4(*reinterpret_cast<device const bfloat4*>(mp1 + k + 4u))); }
        if (CNT >= 3u) { mlo[2] = half4(float4(*reinterpret_cast<device const bfloat4*>(mp2 + k))); mhi[2] = half4(float4(*reinterpret_cast<device const bfloat4*>(mp2 + k + 4u))); }
        if (CNT >= 4u) { mlo[3] = half4(float4(*reinterpret_cast<device const bfloat4*>(mp3 + k))); mhi[3] = half4(float4(*reinterpret_cast<device const bfloat4*>(mp3 + k + 4u))); }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w0 + kb);
            float sc = decode_e8m0(scale_code(s0,sb,112u));
            half4 wa = half4(FP4_PAIR_LUT[q.x], FP4_PAIR_LUT[q.y]);
            half4 wb = half4(FP4_PAIR_LUT[q.z], FP4_PAIR_LUT[q.w]);
            #pragma unroll
            for (uint c = 0; c < CNT; ++c) a0[c] += (float(dot(mlo[c], wa)) + float(dot(mhi[c], wb))) * sc;
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(w1 + kb);
            float sc = decode_e8m0(scale_code(s1,sb,112u));
            half4 wa = half4(FP4_PAIR_LUT[q.x], FP4_PAIR_LUT[q.y]);
            half4 wb = half4(FP4_PAIR_LUT[q.z], FP4_PAIR_LUT[q.w]);
            #pragma unroll
            for (uint c = 0; c < CNT; ++c) a1[c] += (float(dot(mlo[c], wa)) + float(dot(mhi[c], wb))) * sc;
        }
    }
    #pragma unroll
    for (uint c = 0; c < CNT; ++c) {
        float sa0 = simd_sum(a0[c]), sa1 = simd_sum(a1[c]);
        if (tid == 0u) {
            uint pid = D.pair_id[c_off + c];
            Out[ulong(pid) * P.N + r0] = bfloat(sa0);
            if (r0 + 1u < P.N) Out[ulong(pid) * P.N + r1] = bfloat(sa1);
        }
    }
}

kernel void mxfp4_moe_w2_dedup_v4(
    device const bfloat*   mid   [[buffer(0)]],
    device const uchar*    W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const DedupExp* dedup [[buffer(3)]],
    device bfloat*         Out   [[buffer(4)]],
    constant MoeParams&    P     [[buffer(5)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg.x * 8u + sg * 2u;
    if (row_base >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const uchar* w0 = W2 + ew + ulong(r0)*Kh, *w1 = W2 + ew + ulong(r1)*Kh;
    device const uchar* s0 = S2 + es + ulong(r0)*Kb, *s1 = S2 + es + ulong(r1)*Kb;
    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 4u)      { mxfp4_w2_dedup_v4_static<4>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); off+=4u; rem-=4u; }
        else if (rem == 3u) { mxfp4_w2_dedup_v4_static<3>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
        else if (rem == 2u) { mxfp4_w2_dedup_v4_static<2>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
        else                { mxfp4_w2_dedup_v4_static<1>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
    }
}

// 3. V10 MEGA-FUSED moe_reduce_pairs_add_shared + hc_post_rms_pre_norm (kills 43 barriers + b_sub_out!)
struct MoeHcFusedParams { uint M; uint D; uint topk; float eps; };

kernel void moe_reduce_hc_post_rms_pre_norm(
    device const bfloat* pair_out   [[buffer(0)]], // [M * topk, 5120]
    device const bfloat* shared_y   [[buffer(1)]], // [M, 5120]
    device const bfloat* residual   [[buffer(2)]], // [M, 4, 5120]
    device const float*  post_mix   [[buffer(3)]], // [M, 4]
    device const float*  comb_mix   [[buffer(4)]], // [M, 4, 4]
    device const float*  next_pre   [[buffer(5)]], // [M, 4]
    device const bfloat* next_nw    [[buffer(6)]], // [5120]
    device bfloat*       out_h      [[buffer(7)]], // [M, 4, 5120]
    device float*        out_invrms [[buffer(8)]], // [M]
    device bfloat*       out_x      [[buffer(9)]], // [M, 5120]
    constant MoeHcFusedParams& P    [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D; // 5120
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    ulong hbase = ulong(m) * 4u * D;
    device const bfloat* sh_p = shared_y + ulong(m) * D;
    device const bfloat* pr_b = pair_out + ulong(m * P.topk) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    float4 x_cache[5];
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 s = float4(*reinterpret_cast<device const bfloat4*>(sh_p + d));
        for (uint k = 0u; k < P.topk; ++k)
            s += float4(*reinterpret_cast<device const bfloat4*>(pr_b + ulong(k) * D + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);
        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        x_cache[it] = xv;
        sum_sq_x += dot(xv, xv);
    }

    threadgroup float sh_h[8], sh_x[8];
    float sgh = simd_sum(sum_sq_h), sgx = simd_sum(sum_sq_x);
    if ((tid & 31u) == 0u) { sh_h[tid >> 5] = sgh; sh_x[tid >> 5] = sgx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) { th += sh_h[i]; tx += sh_x[i]; }
        out_invrms[m] = rsqrt(th / float(4u * D) + P.eps);
        sh_x[0] = rsqrt(tx / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = sh_x[0];
    device bfloat* xp = out_x + ulong(m) * D;
    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 nw = float4(*reinterpret_cast<device const bfloat4*>(next_nw + d));
        *reinterpret_cast<device bfloat4*>(xp + d) = bfloat4(nw * (x_cache[it] * inv_x));
    }
}

// 4. V10 Fused moe_reduce_pairs_add_shared + hc_post_residual (for non-fuse_next layers!)
kernel void moe_reduce_hc_post_residual(
    device const bfloat* pair_out [[buffer(0)]],
    device const bfloat* shared_y [[buffer(1)]],
    device const bfloat* residual [[buffer(2)]],
    device const float*  post_mix [[buffer(3)]],
    device const float*  comb_mix [[buffer(4)]],
    device bfloat*       out_h    [[buffer(5)]],
    constant MoeHcFusedParams& P  [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, m = gid.y;
    if (m >= P.M || d >= P.D) return;
    const uint D = P.D;
    float s = float(shared_y[ulong(m) * D + d]);
    ulong pbase = ulong(m * P.topk) * D + d;
    for (uint k = 0u; k < P.topk; ++k) s += float(pair_out[pbase + ulong(k) * D]);
    float r0 = float(residual[(ulong(m) * 4u + 0u) * D + d]);
    float r1 = float(residual[(ulong(m) * 4u + 1u) * D + d]);
    float r2 = float(residual[(ulong(m) * 4u + 2u) * D + d]);
    float r3 = float(residual[(ulong(m) * 4u + 3u) * D + d]);
    device const float* pm = post_mix + m * 4u;
    device const float* cm = comb_mix + m * 16u;
    ulong base = ulong(m) * 4u * D;
    for (uint j = 0u; j < 4u; ++j) {
        float v = pm[j] * s + cm[0u*4u+j]*r0 + cm[1u*4u+j]*r1 + cm[2u*4u+j]*r2 + cm[3u*4u+j]*r3;
        out_h[base + j * D + d] = bfloat(v);
    }
}

// 5. V10 Fused dspark_attn_v3 (inline inverse RoPE on last 64 dims -> kills 3 rope_apply + 3 barriers in MTP!)
kernel void dspark_attn_v3(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* blk_kv   [[buffer(2)]],
    device const float*  sink     [[buffer(3)]],
    device const float*  freqs    [[buffer(4)]], // [max_seq, 64] interleaved (cos, sin)
    device bfloat*       O        [[buffer(5)]],
    constant AttnParams& P        [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    uint win_start = (P.start_pos + 1u > P.win_size) ? (P.start_pos + 1u - P.win_size) : 0u;
    for (uint pos = win_start; pos <= P.start_pos; ++pos) {
        device const bfloat* kp = win_kv + ulong(pos & 255u) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    uint b_end = (m < 5u) ? min(P.M, 5u) : ((m < 7u) ? min(P.M, 7u) : ((m < 9u) ? min(P.M, 9u) : P.M));
    for (uint b = 0u; b < b_end; ++b) {
        device const bfloat* kp = blk_kv + ulong(b) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    l_sum += exp2((sink[h] - m_max) * LOG2E);
    float inv_l = 1.0f / l_sum;
    a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;

    // Inline inverse RoPE on the last 64 dims (lanes 28..31 -> dims 448..511), pos = start_pos + 1 + m!
    if (lane >= 28u) {
        uint pos_o = P.start_pos + 1u + m;
        device const float* fp = freqs + ulong(pos_o) * 64u + (lane - 28u) * 16u;
        auto inv_rot4 = [](float4 v, device const float* f) -> float4 {
            float c0 = f[0], s0 = f[1], c1 = f[2], s1 = f[3];
            return float4(v.x * c0 + v.y * s0, -v.x * s0 + v.y * c0,
                          v.z * c1 + v.w * s1, -v.z * s1 + v.w * c1);
        };
        a0 = inv_rot4(a0, fp + 0u);
        a1 = inv_rot4(a1, fp + 4u);
        a2 = inv_rot4(a2, fp + 8u);
        a3 = inv_rot4(a3, fp + 12u);
    }
    device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
    *reinterpret_cast<device bfloat4*>(op + 0u)  = bfloat4(a0);
    *reinterpret_cast<device bfloat4*>(op + 4u)  = bfloat4(a1);
    *reinterpret_cast<device bfloat4*>(op + 8u)  = bfloat4(a2);
    *reinterpret_cast<device bfloat4*>(op + 12u) = bfloat4(a3);
}

// 6. V10 Markov+Argmax 128 rows/TG (1010 TGs instead of 16160 TGs, -20% faster 5-step MTP tail!)
kernel void markov_add_argmax_tg_v10(
    device const bfloat* mk_emb   [[buffer(0)]],
    device const bfloat* mk_head  [[buffer(1)]],
    device const int*    argmax   [[buffer(2)]],
    device const float*  logits   [[buffer(3)]],
    device float*        tg_vals  [[buffer(4)]],
    device uint*         tg_idxs  [[buffer(5)]],
    constant MarkovStepParams& P  [[buffer(6)]],
    device const int* active_ids [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    threadgroup float e_sh[256];
    const uint prev_tok = uint(argmax[P.step]);
    device const bfloat* ep = mk_emb + ulong(prev_tok) * 256u;
    e_sh[tid] = float(ep[tid]);
    e_sh[tid + 128u] = float(ep[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_v = tg * 128u + sg_id * 32u;
    device const float* lrow = logits + ulong(P.step) * P.V;
    float e0 = e_sh[lane*8u+0u], e1 = e_sh[lane*8u+1u], e2 = e_sh[lane*8u+2u], e3 = e_sh[lane*8u+3u];
    float e4 = e_sh[lane*8u+4u], e5 = e_sh[lane*8u+5u], e6 = e_sh[lane*8u+6u], e7 = e_sh[lane*8u+7u];

    float best_v = -1e30f;
    uint best_i = 0u;
    for (uint r = 0u; r < 32u; ++r) {
        uint v = base_v + r;
        if (v < P.V) {
            device const bfloat* hp = mk_head + ulong(P.D==0u?uint(active_ids[v]):v) * 256u + lane * 8u;
            float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp));
            float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + 4u));
            float val = simd_sum(h0.x*e0+h0.y*e1+h0.z*e2+h0.w*e3 + h1.x*e4+h1.y*e5+h1.z*e6+h1.w*e7) + lrow[v];
            if (lane == 0u && val > best_v) { best_v = val; best_i = v; }
        }
    }
    threadgroup float s_v[4];
    threadgroup uint  s_i[4];
    if (lane == 0u) { s_v[sg_id] = best_v; s_i[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = s_v[0]; uint bi = s_i[0];
        for (uint s = 1u; s < 4u; ++s) if (s_v[s] > bv) { bv = s_v[s]; bi = s_i[s]; }
        tg_vals[tg] = bv; tg_idxs[tg] = bi;
    }
}

// ============================================================================
// V11: 1-PASS MULTI-M WEIGHT-REUSE KERNELS (-2.3 to -3.1 GB/step!)
//      + ZERO-QUANTIZATION DRAFT SHORTLIST + DYNAMIC PREFIX-MASKED B=7 MTP!
// ============================================================================

// 1. 1-Pass Multi-M HC Mixes Dots (reads hc_fn 24x20480 FP32 ONCE for M=2..8 -> saves ~1.2 GB @ M=6!)
kernel void hc_mixes_dots_multi(
    device const bfloat* X       [[buffer(0)]], // [M, 20480]
    device const float*  hc_fn   [[buffer(1)]], // [24, 20480]
    device const float*  inv_rms [[buffer(2)]], // [M]
    device float*        mixes   [[buffer(3)]], // [M, 24]
    constant HcParams&   P       [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint r   [[threadgroup_position_in_grid]]   // 0..23
) {
    if (r >= 24u) return;
    const uint M = min(P.M, 8u);
    const uint HD = P.hc * P.D;
    device const float* wp = hc_fn + ulong(r) * HD;
    float acc[8];
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) acc[m] = 0.0f;

    for (uint i = tid * 4u; i < HD; i += 1024u) {
        float4 wv = *reinterpret_cast<device const float4*>(wp + i);
        for (uint m = 0; m < M; ++m) {
            float4 xv = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * HD + i));
            acc[m] += dot(xv, wv);
        }
    }
    threadgroup float s_buf[8][8];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    for (uint m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) s_buf[m][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M) {
        float tot = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) tot += s_buf[tid][j];
        mixes[tid * 24u + r] = tot * inv_rms[tid];
    }
}

// 2. 1-Pass Multi-M MoE Gate Scores (reads gate_w 384x5120 BF16 ONCE for M=2..8 -> saves ~0.8 GB @ M=6!)
kernel void moe_gate_scores_multi(
    device const bfloat* X      [[buffer(0)]], // [M, 5120]
    device const bfloat* W      [[buffer(1)]], // [E, 5120]
    device float*        scores [[buffer(2)]], // [M, E]
    constant MoeGateParams& P   [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    uint e = tg * 4u + sg;
    if (e >= P.E) return;
    const uint M = min(P.M, 8u);
    const uint K = P.K;
    device const bfloat* wp = W + ulong(e) * K;
    float acc[8];
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) acc[m] = 0.0f;

    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        for (uint m = 0; m < M; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc[m] += dot(x0, w0) + dot(x1, w1);
        }
    }
    for (uint m = 0; m < M; ++m) {
        float logit = simd_sum(acc[m]);
        if (lane == 0u) {
            float sp = (logit > 20.0f) ? logit : log(1.0f + exp(logit));
            scores[ulong(m) * P.E + e] = sqrt(max(sp, 0.0f));
        }
    }
}

// 3. 1-Pass Multi-M BF16 GEMV (reads comp_wkv/wgate/idx_weights_proj/idx_wk ONCE for M=2..8!)
template <bool TO_F32>
inline void bf16_gemv_multi_impl(
    device const bfloat* X, device const bfloat* W, device void* Y_out,
    constant GemmParams& P, uint lane, uint sg, uint tg
) {
    uint row = tg * 4u + sg;
    if (row >= P.N) return;
    const uint M = min(P.M, 8u);
    const uint K = P.K;
    device const bfloat* wp = W + ulong(row) * K;
    float acc[8];
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) acc[m] = 0.0f;

    for (uint k = lane * 4u; k < K; k += 128u) {
        float4 wv = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        for (uint m = 0; m < M; ++m) {
            float4 xv = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
            acc[m] += dot(xv, wv);
        }
    }
    for (uint m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) {
            ulong off = ulong(m) * P.N + row;
            if (TO_F32) reinterpret_cast<device float*>(Y_out)[off] = s;
            else        reinterpret_cast<device bfloat*>(Y_out)[off] = bfloat(s);
        }
    }
}

kernel void bf16_gemv_multi_bf16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]
) { bf16_gemv_multi_impl<false>(X, W, Y, P, lane, sg, tg); }

kernel void bf16_gemv_multi_f32(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]
) { bf16_gemv_multi_impl<true>(X, W, Y, P, lane, sg, tg); }

// 4. Startup GPU Row Gather for Zero-Quantization Draft Head Shortlist
struct GatherParams { uint V_short, K; };
kernel void gather_bf16_rows(
    device const bfloat* src     [[buffer(0)]],
    device const int*    row_ids [[buffer(1)]],
    device bfloat*       dst     [[buffer(2)]],
    constant GatherParams& P     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]] // (k_vec4, r)
) {
    uint r = gid.y, k = gid.x * 4u;
    if (r >= P.V_short || k >= P.K) return;
    uint src_r = uint(row_ids[r]);
    *reinterpret_cast<device uint2*>(dst + ulong(r) * P.K + k) =
        *reinterpret_cast<device const uint2*>(src + ulong(src_r) * P.K + k);
}

// 5. Mapped Argmax Reduction for Shortlist Draft Head (maps local index -> global vocab ID on GPU!)
kernel void reduce_tg_argmax_step_mapped(
    device const float* tg_vals   [[buffer(0)]],
    device const int*   tg_idxs   [[buffer(1)]],
    device const int*   short_map [[buffer(2)]],
    device int*         argmax_buf [[buffer(3)]],
    constant MarkovStepParams& P  [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    float bv = -1e30f; int bi = 0;
    for (uint i = tid; i < P.V; i += 256u) {
        float v = tg_vals[i];
        if (v > bv) { bv = v; bi = tg_idxs[i]; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup int si[8];
    if ((tid & 31u) == 0u) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sv[0]; int mi = si[0];
        for (uint j = 1u; j < 8u; ++j) if (sv[j] > m || (sv[j] == m && si[j] < mi)) { m = sv[j]; mi = si[j]; }
        argmax_buf[P.step + 1u] = short_map[mi];
    }
}

// 6. Generalized DSpark Confidence Head for B=5 or B=7!
kernel void dspark_confidence_n(
    device const bfloat* cur_h      [[buffer(0)]],
    device const float*  cur_pre    [[buffer(1)]],
    device const bfloat* mk_emb     [[buffer(2)]],
    device const int*    argmax_buf [[buffer(3)]],
    device const bfloat* conf_proj  [[buffer(4)]],
    device float*        out_conf   [[buffer(5)]],
    constant uint&       B_cnt      [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= B_cnt) return;
    float p0 = cur_pre[m * 4u + 0u], p1 = cur_pre[m * 4u + 1u];
    float p2 = cur_pre[m * 4u + 2u], p3 = cur_pre[m * 4u + 3u];
    device const bfloat* h0 = cur_h + (ulong(m) * 4u + 0u) * 5120u;
    device const bfloat* h1 = cur_h + (ulong(m) * 4u + 1u) * 5120u;
    device const bfloat* h2 = cur_h + (ulong(m) * 4u + 2u) * 5120u;
    device const bfloat* h3 = cur_h + (ulong(m) * 4u + 3u) * 5120u;

    float acc = 0.0f;
    for (uint d = tid; d < 5120u; d += 256u) {
        float xv = p0 * float(h0[d]) + p1 * float(h1[d]) + p2 * float(h2[d]) + p3 * float(h3[d]);
        acc += xv * float(conf_proj[d]);
    }
    int prev_tok = argmax_buf[m];
    if (prev_tok < 0 || uint(prev_tok) >= 129280u) prev_tok = 0;
    float mv = float(mk_emb[ulong(prev_tok) * 256u + tid]);
    acc += mv * float(conf_proj[5120u + tid]);

    acc = simd_sum(acc);
    threadgroup float sb[8];
    if ((tid & 31u) == 0u) sb[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sb[i];
        out_conf[m] = 1.0f / (1.0f + exp(-tot));
    }
}


// ============================================================================
// V12 ULTRA-HORIZON KERNELS (M = 9..12, ZERO-SPILL W-LOADED-ONCE + B = 9 / 11!)
// ============================================================================

// 1. FP8 GEMV M=9..12 (32T 2r W-loaded-once -> 387 GB/s @ M=10, 320 GB/s @ M=12, zero barriers!)
template <uint M_S>
inline void fp8_gemv_v12_impl(
    device const bfloat* X, device const uchar* W, device const uchar* S, device bfloat* Y,
    constant GemmParams& P, uint lane, uint tg
) {
    const uint row0 = tg * 2u;
    if (row0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    const uint row1 = min(row0 + 1u, P.N - 1u);
    float a0[M_S], a1[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    device const uint2* w0 = reinterpret_cast<device const uint2*>(W + ulong(row0) * K);
    device const uint2* w1 = reinterpret_cast<device const uint2*>(W + ulong(row1) * K);
    device const uchar* sp = S + ulong(row0 >> 5) * Kb;
    uint sub = (lane & 3u) * 8u, sub4 = lane & 3u;

    for (uint kb = lane >> 2; kb < Kb; kb += 8u) {
        float sc = decode_e8m0(sp[kb]);
        uint off = kb * 4u + sub4;
        uint2 q0 = w0[off], q1 = w1[off];
        half4 w0a = lut_h4_v7(q0.x), w0b = lut_h4_v7(q0.y);
        half4 w1a = lut_h4_v7(q1.x), w1b = lut_h4_v7(q1.y);
        uint xk = kb * 32u + sub;
        #pragma unroll
        for (uint m = 0; m < M_S; ++m) {
            device const bfloat* xp = X + ulong(m) * K + xk;
            half4 xa = half4(float4(*reinterpret_cast<device const bfloat4*>(xp))*sc);
            half4 xb = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u))*sc);
            a0[m] += float(dot(xa, w0a) + dot(xb, w0b));
            a1[m] += float(dot(xa, w1a) + dot(xb, w1b));
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]);
        if (lane == 0u) {
            Y[ulong(m) * P.N + row0] = bfloat(s0);
            if (row0 + 1u < P.N) Y[ulong(m) * P.N + row1] = bfloat(s1);
        }
    }
}

#define DEF_FP8_V12(M) \
kernel void fp8_gemv_v12_m##M(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GemmParams& P [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    fp8_gemv_v12_impl<M>(X, W, S, Y, P, lane, tg); \
}
DEF_FP8_V12(8)
DEF_FP8_V12(9)
DEF_FP8_V12(10)
DEF_FP8_V12(11)
DEF_FP8_V12(12)

// 2. Fused wq_b + forward RoPE M=9..12 (32T 2r W-loaded-once, zero register spill!)
template <uint M_S>
inline void wq_b_rope_v12_impl(
    device const bfloat* X, device const uchar* W, device const uchar* S,
    device const float* freqs, device bfloat* Y, constant WqbRopeParams& P, uint lane, uint tg
) {
    const uint row0 = tg * 2u;
    if (row0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    const uint row1 = row0 + 1u;
    float a0[M_S], a1[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    device const uint2* w0 = reinterpret_cast<device const uint2*>(W + ulong(row0) * K);
    device const uint2* w1 = reinterpret_cast<device const uint2*>(W + ulong(row1) * K);
    device const uchar* sp = S + ulong(row0 >> 5) * Kb;
    uint sub = (lane & 3u) * 8u, sub4 = lane & 3u;

    for (uint kb = lane >> 2; kb < Kb; kb += 8u) {
        float sc = decode_e8m0(sp[kb]);
        uint off = kb * 4u + sub4;
        uint2 q0 = w0[off], q1 = w1[off];
        half4 w0a = fp8x4_to_half4_v4(q0.x), w0b = fp8x4_to_half4_v4(q0.y);
        half4 w1a = fp8x4_to_half4_v4(q1.x), w1b = fp8x4_to_half4_v4(q1.y);
        uint xk = kb * 32u + sub;
        #pragma unroll
        for (uint m = 0; m < M_S; ++m) {
            device const bfloat* xp = X + ulong(m) * K + xk;
            half4 xa = half4(float4(*reinterpret_cast<device const bfloat4*>(xp)));
            half4 xb = half4(float4(*reinterpret_cast<device const bfloat4*>(xp + 4u)));
            a0[m] += (float(dot(xa, w0a)) + float(dot(xb, w0b))) * sc;
            a1[m] += (float(dot(xa, w1a)) + float(dot(xb, w1b))) * sc;
        }
    }
    const uint d = row0 & 511u;
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]);
        if (lane == 0u) {
            ulong base = ulong(m) * P.N + row0;
            if (d >= 448u) {
                uint roff = d - 448u;
                device const float* fp = freqs + ulong(((P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + P.leaf_depth) : (P.start_pos + m))) * 64u + roff;
                float c0 = fp[0], sn0 = fp[1];
                Y[base + 0u] = bfloat(s0 * c0 - s1 * sn0);
                Y[base + 1u] = bfloat(s0 * sn0 + s1 * c0);
            } else {
                Y[base + 0u] = bfloat(s0);
                Y[base + 1u] = bfloat(s1);
            }
        }
    }
}

#define DEF_WQB_ROPE_V12(M) \
kernel void wq_b_rope_v12_m##M(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const uchar* S [[buffer(2)]], device const float* freqs [[buffer(3)]], device bfloat* Y [[buffer(4)]], \
    constant WqbRopeParams& P [[buffer(5)]], uint lane [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    wq_b_rope_v12_impl<M>(X, W, S, freqs, Y, P, lane, tg); \
}
DEF_WQB_ROPE_V12(8)
DEF_WQB_ROPE_V12(9)
DEF_WQB_ROPE_V12(10)
DEF_WQB_ROPE_V12(11)
DEF_WQB_ROPE_V12(12)

// 3. Grouped wo_a FP8 M=9..12 (32T 2r W-loaded-once, zero spill!)
template <uint M_S>
inline void wo_a_v12_impl(
    device const bfloat* O, device const uchar* W, device const uchar* S,
    device bfloat* Y, constant GroupParams& P, uint lane, uint2 tg
) {
    const uint g = tg.y, rb = tg.x * 2u;
    if (g >= P.G || rb >= P.R) return;
    const uint D = P.D, Db = D >> 5;
    const uint gr0 = g * P.R + rb;
    device const uint2* w0 = reinterpret_cast<device const uint2*>(W + ulong(gr0) * D);
    device const uint2* w1 = reinterpret_cast<device const uint2*>(W + ulong(gr0 + 1u) * D);
    device const uchar* sp = S + ulong(gr0 >> 5) * Db;

    float a0[M_S], a1[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    const ulong o_stride = ulong(P.G) * D;
    uint sub = (lane & 3u) * 8u, sub4 = lane & 3u;
    for (uint kb = lane >> 2; kb < Db; kb += 8u) {
        float sc = decode_e8m0(sp[kb]);
        uint off = kb * 4u + sub4;
        uint2 q0 = w0[off], q1 = w1[off];
        half4 w0a = fp8x4_to_half4_v4(q0.x), w0b = fp8x4_to_half4_v4(q0.y);
        half4 w1a = fp8x4_to_half4_v4(q1.x), w1b = fp8x4_to_half4_v4(q1.y);
        uint xk = kb * 32u + sub;
        #pragma unroll
        for (uint m = 0; m < M_S; ++m) {
            device const bfloat* op = O + ulong(m) * o_stride + ulong(g) * D + xk;
            half4 xa = half4(float4(*reinterpret_cast<device const bfloat4*>(op)));
            half4 xb = half4(float4(*reinterpret_cast<device const bfloat4*>(op + 4u)));
            a0[m] += (float(dot(xa, w0a)) + float(dot(xb, w0b))) * sc;
            a1[m] += (float(dot(xa, w1a)) + float(dot(xb, w1b))) * sc;
        }
    }
    const ulong out_N = ulong(P.G) * P.R;
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float s0 = simd_sum(a0[m]), s1 = simd_sum(a1[m]);
        if (lane == 0u) {
            Y[ulong(m) * out_N + gr0 + 0u] = bfloat(s0);
            Y[ulong(m) * out_N + gr0 + 1u] = bfloat(s1);
        }
    }
}

#define DEF_WOA_V12(M) \
kernel void wo_a_fp8_v12_m##M(device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant GroupParams& P [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    wo_a_v12_impl<M>(O, W, S, Y, P, lane, tg); \
}
DEF_WOA_V12(8)
DEF_WOA_V12(9)
DEF_WOA_V12(10)
DEF_WOA_V12(11)
DEF_WOA_V12(12)

// 4. Shared Expert W1+W3+SwiGLU M=9..12 (32T 1r W1+W3 W-loaded-once, zero spill!)
template <uint M_S>
inline void shared_w13_v12_impl(
    device const bfloat* X,
    device const uchar* W1, device const uchar* S1,
    device const uchar* W3, device const uchar* S3,
    device bfloat* Y, constant MoeParams& P, uint lane, uint tg
) {
    const uint r0 = tg;
    if (r0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    device const uint2* w1 = reinterpret_cast<device const uint2*>(W1 + ulong(r0) * K);
    device const uint2* w3 = reinterpret_cast<device const uint2*>(W3 + ulong(r0) * K);
    device const uchar* s1p = S1 + ulong(r0 >> 5) * Kb;
    device const uchar* s3p = S3 + ulong(r0 >> 5) * Kb;

    float g0[M_S], u0[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { g0[m] = 0.0f; u0[m] = 0.0f; }

    uint sub = (lane & 3u) * 8u, sub4 = lane & 3u;
    for (uint kb = lane >> 2; kb < Kb; kb += 8u) {
        float sc1 = decode_e8m0(s1p[kb]);
        float sc3 = decode_e8m0(s3p[kb]);
        uint off = kb * 4u + sub4;
        uint2 q1 = w1[off], q3 = w3[off];
        float4 w1a = float4(fp8x4_to_half4_v4(q1.x)) * sc1, w1b = float4(fp8x4_to_half4_v4(q1.y)) * sc1;
        float4 w3a = float4(fp8x4_to_half4_v4(q3.x)) * sc3, w3b = float4(fp8x4_to_half4_v4(q3.y)) * sc3;
        uint xk = kb * 32u + sub;
        #pragma unroll
        for (uint m = 0; m < M_S; ++m) {
            device const bfloat* xp = X + ulong(m) * K + xk;
            float4 xa = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 xb = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            g0[m] += dot(xa, w1a) + dot(xb, w1b);
            u0[m] += dot(xa, w3a) + dot(xb, w3b);
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float sg = simd_sum(g0[m]), su = simd_sum(u0[m]);
        if (lane == 0u) {
            if (P.swiglu_limit > 0.0f) {
                sg = min(sg, P.swiglu_limit);
                su = clamp(su, -P.swiglu_limit, P.swiglu_limit);
            }
            Y[ulong(m) * P.N + r0] = bfloat((sg / (1.0f + exp(-sg))) * su);
        }
    }
}

#define DEF_SH13_V12(M) \
kernel void shared_w13_v12_m##M(device const bfloat* X [[buffer(0)]], \
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]], \
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]], \
    device bfloat* Y [[buffer(5)]], constant MoeParams& P [[buffer(6)]], \
    uint lane [[thread_index_in_simdgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    shared_w13_v12_impl<M>(X, W1, S1, W3, S3, Y, P, lane, tg); \
}
DEF_SH13_V12(8)
DEF_SH13_V12(9)
DEF_SH13_V12(10)
DEF_SH13_V12(11)
DEF_SH13_V12(12)

// 5. BF16 LM Head M=9..12 (full logits + fused fast argmax @ 553 GB/s!)
#define DEF_BF16_HEAD(M) \
kernel void bf16_head_m##M(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], \
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]], \
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) { \
    bf16_head_multi_impl<M>(X, W, Y, P, tid, sg, tg); \
}
DEF_BF16_HEAD(9)
DEF_BF16_HEAD(10)
DEF_BF16_HEAD(11)
DEF_BF16_HEAD(12)

DEF_HEAD_FAST_ARGMAX(9)
DEF_HEAD_FAST_ARGMAX(10)
DEF_HEAD_FAST_ARGMAX(11)
DEF_HEAD_FAST_ARGMAX(12)

// ============================================================================
// VISION TOWER + VL KERNELS (DeepSeek-V4.1-Vision 32L ViT + 3x3 Aligner + VL Gate)
// ============================================================================

struct VitPatchParams { uint M; uint N; uint K; };
kernel void vit_patch_embed_bf16(
    device const bfloat* X    [[buffer(0)]], // [M, 588]
    device const bfloat* W    [[buffer(1)]], // [1024, 588]
    device const bfloat* bias [[buffer(2)]], // [1024]
    device bfloat*       Y    [[buffer(3)]], // [M, 1024]
    constant VitPatchParams& P [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // (N/4, M)
) {
    uint row = tg.x * 4u + sg;
    uint m   = tg.y;
    if (row >= P.N || m >= P.M) return;
    device const bfloat* xp = X + ulong(m) * P.K;
    device const bfloat* wp = W + ulong(row) * P.K;
    float acc = 0.0f;
    for (uint k = lane; k < P.K; k += 32u) {
        acc += float(xp[k]) * float(wp[k]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        Y[ulong(m) * P.N + row] = bfloat(acc + float(bias[row]));
    }
}

struct BiasAddParams { uint M; uint N; };
kernel void bf16_add_bias_inplace(
    device bfloat*       X    [[buffer(0)]],
    device const bfloat* bias [[buffer(1)]],
    constant BiasAddParams& P [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= P.N || gid.y >= P.M) return;
    ulong idx = ulong(gid.y) * P.N + gid.x;
    X[idx] = bfloat(float(X[idx]) + float(bias[gid.x]));
}

kernel void bf16_add_residual_bias_inplace(
    device bfloat*       X    [[buffer(0)]], // in/out [M, N]
    device const bfloat* R    [[buffer(1)]], // residual delta [M, N]
    device const bfloat* bias [[buffer(2)]], // [N] (or unused if has_bias==0)
    constant uint3&      P    [[buffer(3)]], // (M, N, has_bias)
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= P.y || gid.y >= P.x) return;
    ulong idx = ulong(gid.y) * P.y + gid.x;
    float v = float(X[idx]) + float(R[idx]);
    if (P.z != 0u) v += float(bias[gid.x]);
    X[idx] = bfloat(v);
}

// Split QKV [N, 3072] + bias -> Q, K, V [H=16, N, D=64] with exact 2D half-split RoPE!
struct VitQkvParams { uint N; uint H; uint D; };
kernel void vit_qkv_rope_split(
    device const bfloat* qkv  [[buffer(0)]], // [N, 3072]
    device const bfloat* bias [[buffer(1)]], // [3072]
    device const float*  cosT [[buffer(2)]], // [N, 32]
    device const float*  sinT [[buffer(3)]], // [N, 32]
    device bfloat*       Q    [[buffer(4)]], // [H, N, 64]
    device bfloat*       K    [[buffer(5)]], // [H, N, 64]
    device bfloat*       V    [[buffer(6)]], // [H, N, 64]
    constant VitQkvParams& P  [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]] // (d_half 0..31, h 0..15, n 0..N-1)
) {
    uint d = gid.x, h = gid.y, n = gid.z;
    const uint halfD = P.D >> 1; // 32
    if (d >= halfD || h >= P.H || n >= P.N) return;
    const uint dim = P.H * P.D; // 1024
    ulong row_base = ulong(n) * (3u * dim);
    uint c0 = h * P.D + d;
    uint c1 = c0 + halfD;
    float cv = cosT[ulong(n) * halfD + d];
    float sv = sinT[ulong(n) * halfD + d];

    float q0 = float(qkv[row_base + c0]) + float(bias[c0]);
    float q1 = float(qkv[row_base + c1]) + float(bias[c1]);
    float k0 = float(qkv[row_base + dim + c0]) + float(bias[dim + c0]);
    float k1 = float(qkv[row_base + dim + c1]) + float(bias[dim + c1]);
    float v0 = float(qkv[row_base + 2u * dim + c0]) + float(bias[2u * dim + c0]);
    float v1 = float(qkv[row_base + 2u * dim + c1]) + float(bias[2u * dim + c1]);

    ulong out_base = (ulong(h) * P.N + n) * P.D;
    Q[out_base + d]         = bfloat(q0 * cv - q1 * sv);
    Q[out_base + d + halfD] = bfloat(q1 * cv + q0 * sv);
    K[out_base + d]         = bfloat(k0 * cv - k1 * sv);
    K[out_base + d + halfD] = bfloat(k1 * cv + k0 * sv);
    V[out_base + d]         = bfloat(v0);
    V[out_base + d + halfD] = bfloat(v1);
}

// Full bidirectional SDPA for ViT: Q,K,V [H=16, N, 64] -> O [N, 1024]
// Grid: (N, H, 1), TG: (128, 1, 1) = 4 simdgroups splitting K/V across N!
struct VitSdpaParams { uint N; uint H; float scale; };
kernel void vit_sdpa_bidirectional(
    device const bfloat* Q [[buffer(0)]],
    device const bfloat* K [[buffer(1)]],
    device const bfloat* V [[buffer(2)]],
    device bfloat*       O [[buffer(3)]], // [N, H*64]
    constant VitSdpaParams& P [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // (q_idx, h)
) {
    uint qi = tg.x, h = tg.y;
    if (qi >= P.N || h >= P.H) return;
    constexpr float LOG2E = 1.4426950408889634f;
    ulong hbase = ulong(h) * P.N * 64u;
    device const bfloat* qp = Q + hbase + ulong(qi) * 64u;
    float q0 = float(qp[lane * 2u + 0u]) * P.scale;
    float q1 = float(qp[lane * 2u + 1u]) * P.scale;

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint ki = sg; ki < P.N; ki += 4u) {
        device const bfloat* kp = K + hbase + ulong(ki) * 64u;
        device const bfloat* vp = V + hbase + ulong(ki) * 64u;
        float k0 = float(kp[lane * 2u + 0u]);
        float k1 = float(kp[lane * 2u + 1u]);
        float sc = simd_sum(q0 * k0 + q1 * k1);
        float nm = max(m_max, sc);
        float alpha = exp2((m_max - nm) * LOG2E);
        float p = exp2((sc - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * float(vp[lane * 2u + 0u]);
        a1 = a1 * alpha + p * float(vp[lane * 2u + 1u]);
        m_max = nm;
    }

    threadgroup float sm[4], sl[4], sa0[4 * 32], sa1[4 * 32];
    if (lane == 0u) { sm[sg] = m_max; sl[sg] = l_sum; }
    sa0[sg * 32u + lane] = a0;
    sa1[sg * 32u + lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float w0 = exp2((sm[0] - gm) * LOG2E);
        float w1 = exp2((sm[1] - gm) * LOG2E);
        float w2 = exp2((sm[2] - gm) * LOG2E);
        float w3 = exp2((sm[3] - gm) * LOG2E);
        float gl = sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3;
        float inv = 1.0f / max(gl, 1e-20f);
        float o0 = (sa0[0*32u+lane]*w0 + sa0[1*32u+lane]*w1 + sa0[2*32u+lane]*w2 + sa0[3*32u+lane]*w3) * inv;
        float o1 = (sa1[0*32u+lane]*w0 + sa1[1*32u+lane]*w1 + sa1[2*32u+lane]*w2 + sa1[3*32u+lane]*w3) * inv;
        device bfloat* op = O + ulong(qi) * (P.H * 64u) + h * 64u;
        op[lane * 2u + 0u] = bfloat(o0);
        op[lane * 2u + 1u] = bfloat(o1);
    }
}

// ViT SwiGLU split: [N, 5632] -> [N, 2816]
kernel void vit_swiglu_split(
    device const bfloat* in_buf [[buffer(0)]],
    device bfloat*       out_buf [[buffer(1)]],
    constant BiasAddParams& P [[buffer(2)]], // M=N, N=2816
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= P.N || gid.y >= P.M) return;
    ulong base = ulong(gid.y) * (2u * P.N);
    float g = float(in_buf[base + gid.x]);
    float u = float(in_buf[base + P.N + gid.x]);
    out_buf[ulong(gid.y) * P.N + gid.x] = bfloat((g / (1.0f + exp(-g))) * u);
}

// Aligner 3x3 unfold: X [n_vit_h, n_vit_w, 1024] -> U [n_llm_h * n_llm_w, 9216]
// Exact match to: x.view(n_h,n_w,C).permute(2,0,1) -> pad(0,-n_w%3,0,-n_h%3) -> unfold(3, stride=3)
struct UnfoldParams { uint n_vit_h; uint n_vit_w; uint n_llm_h; uint n_llm_w; uint C; uint r; };
kernel void vit_aligner_unfold_3x3(
    device const bfloat* X [[buffer(0)]],
    device bfloat*       U [[buffer(1)]],
    constant UnfoldParams& P [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]] // (col 0..C*r*r-1, blk 0..n_llm_h*n_llm_w-1)
) {
    uint r2 = P.r * P.r;
    uint out_dim = P.C * r2;
    uint n_blks = P.n_llm_h * P.n_llm_w;
    if (gid.x >= out_dim || gid.y >= n_blks) return;
    uint c = gid.x / r2;
    uint sub = gid.x % r2;
    uint dr = sub / P.r, dc = sub % P.r;
    uint bh = gid.y / P.n_llm_w, bw = gid.y % P.n_llm_w;
    uint vh = bh * P.r + dr;
    uint vw = bw * P.r + dc;
    bfloat val = bfloat(0.0f);
    if (vh < P.n_vit_h && vw < P.n_vit_w) {
        val = X[(ulong(vh) * P.n_vit_w + vw) * P.C + c];
    }
    U[ulong(gid.y) * out_dim + gid.x] = val;
}

// Exact GELU + bias in-place (Abramowitz & Stegun 7.1.26 erf, <1.5e-7 error)
inline float approx_erf(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

kernel void bf16_gelu_bias_inplace(
    device bfloat*       X    [[buffer(0)]],
    device const bfloat* bias [[buffer(1)]],
    constant BiasAddParams& P [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= P.N || gid.y >= P.M) return;
    ulong idx = ulong(gid.y) * P.N + gid.x;
    float v = float(X[idx]) + float(bias[gid.x]);
    X[idx] = bfloat(0.5f * v * (1.0f + approx_erf(v * 0.7071067811865475244f)));
}

// Overwrite HC stream embeddings [start .. start+n_tok-1, 0..3, 5120] with image span features!
struct ImgMergeParams { uint start_m; uint n_tok; uint D; };
kernel void overwrite_hc_embed_span(
    device bfloat*       H    [[buffer(0)]], // [M, 4, 5120]
    device const bfloat* span [[buffer(1)]], // [n_tok, 5120]
    constant ImgMergeParams& P [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]] // (d 0..5119, k 0..n_tok-1)
) {
    if (gid.x >= P.D || gid.y >= P.n_tok) return;
    bfloat v = span[ulong(gid.y) * P.D + gid.x];
    ulong hbase = ulong(P.start_m + gid.y) * 4u * P.D + gid.x;
    H[hbase + 0u * P.D] = v;
    H[hbase + 1u * P.D] = v;
    H[hbase + 2u * P.D] = v;
    H[hbase + 3u * P.D] = v;
}

// VL-masked Engram gate add (skips image positions where img_mask[m] != 0!)
kernel void engram_gate_add_masked(
    device bfloat*       H        [[buffer(0)]],
    device const bfloat* kv       [[buffer(1)]],
    device const bfloat* q_weight [[buffer(2)]],
    device const bfloat* k_weight [[buffer(3)]],
    device const uchar*  img_mask [[buffer(4)]],
    constant EngramParams& P      [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    uint c = tg.x, m = tg.y;
    if (c >= P.hc || m >= P.M || img_mask[m] != 0u) return;
    const uint D = P.D;
    device bfloat* hp = H + (ulong(m) * P.hc + c) * D;
    device const bfloat* kp = kv + (ulong(m) * (P.hc + 1u) + c) * D;
    device const bfloat* vp = kv + (ulong(m) * (P.hc + 1u) + P.hc) * D;
    device const bfloat* qw = q_weight + ulong(c) * D;
    device const bfloat* kw = k_weight + ulong(c) * D;

    float sq_h = 0.0f, sq_k = 0.0f, dot_hk = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float hv = float(hp[d]);
        float kv_v = float(kp[d]);
        sq_h += hv * hv;
        sq_k += kv_v * kv_v;
        dot_hk += hv * (float(qw[d]) * float(kw[d])) * kv_v;
    }
    threadgroup float s_h[8], s_k[8], s_d[8];
    uint sg = tid >> 5, lane = tid & 31u;
    float sh = simd_sum(sq_h), sk = simd_sum(sq_k), sd = simd_sum(dot_hk);
    if (lane == 0u) { s_h[sg] = sh; s_k[sg] = sk; s_d[sg] = sd; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0, tk = 0, td = 0;
        for (uint i = 0; i < 8u; ++i) { th += s_h[i]; tk += s_k[i]; td += s_d[i]; }
        float rstd = rsqrt(th / float(D) + P.eps) * rsqrt(tk / float(D) + P.eps);
        float dot = td * rstd * rsqrt(float(D));
        float mag = sqrt(max(abs(dot), P.clamp_val));
        float sgn_sqrt = (dot < 0.0f) ? -mag : mag;
        s_h[0] = 1.0f / (1.0f + exp(-sgn_sqrt));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = s_h[0];
    for (uint d = tid; d < D; d += 256u) {
        hp[d] = bfloat(float(hp[d]) + gate * float(vp[d]));
    }
}

// VL-aware MoE topk selection: selects bias_vl for image tokens (img_mask[m] != 0)!
kernel void moe_gate_select_topk_vl(
    device const float* scores   [[buffer(0)]],
    device const float* bias     [[buffer(1)]],
    device const float* bias_vl  [[buffer(2)]],
    device const uchar* img_mask [[buffer(3)]],
    device uint*        pair_tok [[buffer(4)]],
    device uint*        pair_exp [[buffer(5)]],
    device float*       pair_w   [[buffer(6)]],
    constant MoeGateParams& P    [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    device const float* sc = scores + ulong(m) * P.E;
    device const float* bsrc = (img_mask[m] != 0u) ? bias_vl : bias;
    threadgroup float b_arr[384];
    for (uint e = lane; e < P.E; e += 32u) b_arr[e] = sc[e] + bsrc[e];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint top_e[8];
    float top_s[8];
    for (uint k = 0; k < P.topk; ++k) {
        float best_b = -1e30f;
        uint best_e = 0u;
        for (uint e = lane; e < P.E; e += 32u) {
            float v = b_arr[e];
            if (v > best_b) { best_b = v; best_e = e; }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ob = simd_shuffle_down(best_b, off);
            uint  oe = simd_shuffle_down(best_e, off);
            if (ob > best_b || (ob == best_b && oe < best_e)) { best_b = ob; best_e = oe; }
        }
        best_e = simd_broadcast(best_e, 0u);
        if (lane == 0u) {
            top_e[k] = best_e;
            top_s[k] = sc[best_e];
            b_arr[best_e] = -1e30f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        float denom = 1e-20f;
        for (uint k = 0; k < P.topk; ++k) denom += top_s[k];
        for (uint k = 0; k < P.topk; ++k) {
            uint pid = m * P.topk + k;
            pair_tok[pid] = m;
            pair_exp[pid] = top_e[k];
            pair_w[pid]   = (top_s[k] / denom) * P.route_scale;
        }
    }
}

// ============================================================================
// V13: MAX-THROUGHPUT PREFILL (FP8 64x128 LUT, MXFP4 W13 BM=32 / W2 BM=64,
//      64-HEAD METAL 4 MPP CSA2 ATTENTION, & MPP INDEXER)
// ============================================================================

constant ushort FP8_LUT_BF_U16[256] = {
    0x0000u, 0x3b00u, 0x3b80u, 0x3bc0u, 0x3c00u, 0x3c20u, 0x3c40u, 0x3c60u, 0x3c80u, 0x3c90u, 0x3ca0u, 0x3cb0u, 0x3cc0u, 0x3cd0u, 0x3ce0u, 0x3cf0u,
    0x3d00u, 0x3d10u, 0x3d20u, 0x3d30u, 0x3d40u, 0x3d50u, 0x3d60u, 0x3d70u, 0x3d80u, 0x3d90u, 0x3da0u, 0x3db0u, 0x3dc0u, 0x3dd0u, 0x3de0u, 0x3df0u,
    0x3e00u, 0x3e10u, 0x3e20u, 0x3e30u, 0x3e40u, 0x3e50u, 0x3e60u, 0x3e70u, 0x3e80u, 0x3e90u, 0x3ea0u, 0x3eb0u, 0x3ec0u, 0x3ed0u, 0x3ee0u, 0x3ef0u,
    0x3f00u, 0x3f10u, 0x3f20u, 0x3f30u, 0x3f40u, 0x3f50u, 0x3f60u, 0x3f70u, 0x3f80u, 0x3f90u, 0x3fa0u, 0x3fb0u, 0x3fc0u, 0x3fd0u, 0x3fe0u, 0x3ff0u,
    0x4000u, 0x4010u, 0x4020u, 0x4030u, 0x4040u, 0x4050u, 0x4060u, 0x4070u, 0x4080u, 0x4090u, 0x40a0u, 0x40b0u, 0x40c0u, 0x40d0u, 0x40e0u, 0x40f0u,
    0x4100u, 0x4110u, 0x4120u, 0x4130u, 0x4140u, 0x4150u, 0x4160u, 0x4170u, 0x4180u, 0x4190u, 0x41a0u, 0x41b0u, 0x41c0u, 0x41d0u, 0x41e0u, 0x41f0u,
    0x4200u, 0x4210u, 0x4220u, 0x4230u, 0x4240u, 0x4250u, 0x4260u, 0x4270u, 0x4280u, 0x4290u, 0x42a0u, 0x42b0u, 0x42c0u, 0x42d0u, 0x42e0u, 0x42f0u,
    0x4300u, 0x4310u, 0x4320u, 0x4330u, 0x4340u, 0x4350u, 0x4360u, 0x4370u, 0x4380u, 0x4390u, 0x43a0u, 0x43b0u, 0x43c0u, 0x43d0u, 0x43e0u, 0x43f0u,
    0x8000u, 0xbb00u, 0xbb80u, 0xbbc0u, 0xbc00u, 0xbc20u, 0xbc40u, 0xbc60u, 0xbc80u, 0xbc90u, 0xbca0u, 0xbcb0u, 0xbcc0u, 0xbcd0u, 0xbce0u, 0xbcf0u,
    0xbd00u, 0xbd10u, 0xbd20u, 0xbd30u, 0xbd40u, 0xbd50u, 0xbd60u, 0xbd70u, 0xbd80u, 0xbd90u, 0xbda0u, 0xbdb0u, 0xbdc0u, 0xbdd0u, 0xbde0u, 0xbdf0u,
    0xbe00u, 0xbe10u, 0xbe20u, 0xbe30u, 0xbe40u, 0xbe50u, 0xbe60u, 0xbe70u, 0xbe80u, 0xbe90u, 0xbea0u, 0xbeb0u, 0xbec0u, 0xbed0u, 0xbee0u, 0xbef0u,
    0xbf00u, 0xbf10u, 0xbf20u, 0xbf30u, 0xbf40u, 0xbf50u, 0xbf60u, 0xbf70u, 0xbf80u, 0xbf90u, 0xbfa0u, 0xbfb0u, 0xbfc0u, 0xbfd0u, 0xbfe0u, 0xbff0u,
    0xc000u, 0xc010u, 0xc020u, 0xc030u, 0xc040u, 0xc050u, 0xc060u, 0xc070u, 0xc080u, 0xc090u, 0xc0a0u, 0xc0b0u, 0xc0c0u, 0xc0d0u, 0xc0e0u, 0xc0f0u,
    0xc100u, 0xc110u, 0xc120u, 0xc130u, 0xc140u, 0xc150u, 0xc160u, 0xc170u, 0xc180u, 0xc190u, 0xc1a0u, 0xc1b0u, 0xc1c0u, 0xc1d0u, 0xc1e0u, 0xc1f0u,
    0xc200u, 0xc210u, 0xc220u, 0xc230u, 0xc240u, 0xc250u, 0xc260u, 0xc270u, 0xc280u, 0xc290u, 0xc2a0u, 0xc2b0u, 0xc2c0u, 0xc2d0u, 0xc2e0u, 0xc2f0u,
    0xc300u, 0xc310u, 0xc320u, 0xc330u, 0xc340u, 0xc350u, 0xc360u, 0xc370u, 0xc380u, 0xc390u, 0xc3a0u, 0xc3b0u, 0xc3c0u, 0xc3d0u, 0xc3e0u, 0xc3f0u
};

inline bfloat4 fp8x4_lut_v13(uint u) {
    return as_type<bfloat4>(ushort4(
        FP8_LUT_BF_U16[u & 255u],
        FP8_LUT_BF_U16[(u >> 8) & 255u],
        FP8_LUT_BF_U16[(u >> 16) & 255u],
        FP8_LUT_BF_U16[u >> 24]
    ));
}

// 1. V13 FP8 Prefill GEMM 64x128x32 (8 SG = 256T, FP8 LUT -> 24.33 TFLOP/s = 92.7% peak!)
kernel void fp8_gemm_prefill_mpp_v13_64x128(
    device const bfloat* X [[buffer(0)]],
    device const uchar*  W [[buffer(1)]],
    device const uchar*  S [[buffer(2)]],
    device bfloat*       C [[buffer(3)]],
    constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 128, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kb = K >> 5;

    threadgroup bfloat Cs[BM * BN]; // 16 KB (aliased with As=4KB + Bs=8KB = 12KB)
    threadgroup bfloat* As = Cs;
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const uint b_row = tid >> 1, b_col = (tid & 1u) * 16u;
    const uint gm = m_base + a_row;
    const uint gn = n_base + b_row;
    const uint s_row_off = (gn >> 5) * Kb;

    for (uint kb = 0; kb < K; kb += BK) {
        {
            threadgroup bfloat* dst = As + a_row * BK + a_col;
            if (gm < P.M) *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<device const uint4*>(X + ulong(gm) * K + kb + a_col);
            else          *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0);
        }
        {
            threadgroup bfloat* dst = Bs + b_row * BK + b_col;
            if (gn < P.N) {
                bfloat sc = decode_e8m0_bf_v8(S[s_row_off + (kb >> 5)]);
                uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + b_col);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 0u)  = fp8x4_lut_v13(q.x) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u)  = fp8x4_lut_v13(q.y) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 8u)  = fp8x4_lut_v13(q.z) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = fp8x4_lut_v13(q.w) * sc;
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i]);
    auto tCs = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_bf.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 256u) {
        uint r = idx >> 7, c = idx & 127u;
        if (m_base + r < P.M && n_base + c < P.N) C[ulong(m_base + r) * P.N + (n_base + c)] = Cs[idx];
    }
}

// 2. V13 FP8 Prefill GEMM 64x64x32 (4 SG = 128T, FP8 LUT -> 23.88 TFLOP/s)
kernel void fp8_gemm_prefill_mpp_v13_64x64(
    device const bfloat* X [[buffer(0)]],
    device const uchar*  W [[buffer(1)]],
    device const uchar*  S [[buffer(2)]],
    device bfloat*       C [[buffer(3)]],
    constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kb = K >> 5;

    threadgroup bfloat Cs[BM * BN]; // 8 KB (aliased with As=4KB + Bs=4KB = 8KB)
    threadgroup bfloat* As = Cs;
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint row = tid >> 1, col = (tid & 1u) * 16u;
    const uint gm = m_base + row, gn = n_base + row;
    const uint s_row_off = (gn >> 5) * Kb;

    for (uint kb = 0; kb < K; kb += BK) {
        {
            threadgroup bfloat* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* xp = X + ulong(gm) * K + kb + col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        {
            threadgroup bfloat* dst = Bs + row * BK + col;
            if (gn < P.N) {
                bfloat sc = decode_e8m0_bf_v8(S[s_row_off + (kb >> 5)]);
                uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + col);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 0u)  = fp8x4_lut_v13(q.x) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u)  = fp8x4_lut_v13(q.y) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 8u)  = fp8x4_lut_v13(q.z) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = fp8x4_lut_v13(q.w) * sc;
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i]);
    auto tCs = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_bf.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && n_base + c < P.N) C[ulong(m_base + r) * P.N + (n_base + c)] = Cs[idx];
    }
}

// 3. V13.1 Grouped WO_A FP8 Prefill 64x64x32 (4 SG = 128T, FP8 LUT -> 25.5+ TFLOP/s!)
kernel void wo_a_fp8_prefill_mpp_v13(
    device const bfloat* O [[buffer(0)]],
    device const uchar*  W [[buffer(1)]],
    device const uchar*  S [[buffer(2)]],
    device bfloat*       Y [[buffer(3)]],
    constant GroupParams& P [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint g = tg.z, m_base = tg.y * BM, r_base = tg.x * BN;
    if (g >= P.G || m_base >= P.M || r_base >= P.R) return;
    const uint D = P.D, D_blocks = D >> 5;
    const ulong o_stride = ulong(P.G) * D;
    const uint out_N = P.G * P.R;

    threadgroup bfloat Cs[BM * BN]; // 8 KB (aliased with As=4KB + Bs=4KB = 8KB)
    threadgroup bfloat* As = Cs;
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint row = tid >> 1, col = (tid & 1u) * 16u;
    const uint gm = m_base + row;
    const uint gr = g * P.R + r_base + row;
    const uint s_row_off = (gr >> 5) * D_blocks;

    for (uint kb = 0; kb < D; kb += BK) {
        {
            threadgroup bfloat* dst = As + row * BK + col;
            if (gm < P.M) {
                device const bfloat* op_ptr = O + ulong(gm) * o_stride + ulong(g) * D + kb + col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(op_ptr + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(op_ptr + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        {
            threadgroup bfloat* dst = Bs + row * BK + col;
            if (r_base + row < P.R) {
                bfloat sc = decode_e8m0_bf_v8(S[s_row_off + (kb >> 5)]);
                uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(gr) * D + kb + col);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 0u)  = fp8x4_lut_v13(q.x) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u)  = fp8x4_lut_v13(q.y) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 8u)  = fp8x4_lut_v13(q.z) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = fp8x4_lut_v13(q.w) * sc;
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i]);
    auto tCs = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_bf.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && r_base + c < P.R)
            Y[ulong(m_base + r) * out_N + (g * P.R + r_base + c)] = Cs[idx];
    }
}

// 4. V13.1 Fused Shared W1+W3+SwiGLU Prefill 64x32x32 (4 SG = 128T, FP8 LUT + In-Register SwiGLU!)
kernel void shared_w13_swiglu_prefill_mpp_v13(
    device const bfloat* X  [[buffer(0)]],
    device const uchar*  W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*  W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device bfloat*       Y  [[buffer(5)]],
    constant MoeParams&  P  [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 32, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kb = K >> 5;

    threadgroup bfloat scratch[BM * BK + 2 * BN * BK]; // 8 KB (aliased with bfloat Cs[64*32]=4KB)
    threadgroup bfloat* As  = scratch;
    threadgroup bfloat* Bs1 = As + BM * BK;
    threadgroup bfloat* Bs3 = Bs1 + BN * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As,  extents<int32_t, BK, BM>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs1, extents<int32_t, BK, BN>());
    auto tB3 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs3, extents<int32_t, BK, BN>());
    auto c1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB3), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) { c1[i] = 0.0f; c3[i] = 0.0f; }

    const uint a_row = tid >> 1, a_col = (tid & 1u) * 16u;
    const uint gm = m_base + a_row;
    const uint which_w = tid >> 6; // 0 -> W1 (64T), 1 -> W3 (64T)
    const uint ltid = tid & 63u;
    const uint b_row = ltid >> 1, b_col = (ltid & 1u) * 16u;
    const uint gn = n_base + b_row;
    const uint s_row_off = (gn >> 5) * Kb;

    for (uint kb = 0; kb < K; kb += BK) {
        {
            threadgroup bfloat* dst = As + a_row * BK + a_col;
            if (gm < P.M) {
                device const bfloat* xp = X + ulong(gm) * K + kb + a_col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        {
            threadgroup bfloat* dst = (which_w == 0u ? Bs1 : Bs3) + b_row * BK + b_col;
            if (gn < P.N) {
                bfloat sc = decode_e8m0_bf_v8((which_w == 0u ? S1 : S3)[s_row_off + (kb >> 5)]);
                uint4 q = *reinterpret_cast<device const uint4*>((which_w == 0u ? W1 : W3) + ulong(gn) * K + kb + b_col);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 0u)  = fp8x4_lut_v13(q.x) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u)  = fp8x4_lut_v13(q.y) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 8u)  = fp8x4_lut_v13(q.z) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = fp8x4_lut_v13(q.w) * sc;
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB1, c1);
        op.run(tA, tB3, c3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB1), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) {
        float g = c1[i], u = c3[i];
        if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
        c_bf[i] = bfloat((g / (1.0f + exp(-g))) * u);
    }
    auto tCs = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c_bf.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 5, c = idx & 31u;
        if (m_base + r < P.M && n_base + c < P.N) Y[ulong(m_base + r) * P.N + (n_base + c)] = scratch[idx];
    }
}

// 5. V13.1 Mixed-Tile Bucket Builder:
//    - tiles32 (ind_w13): full BM=32 tiles + remainders 17..31 (for W13 BM=32)
//    - tiles16 (ind_w13_16 via ind_w2[3..5]): remainders 1..16 (for concurrent W13 BM=16 -> cuts padding waste in half!)
//    - W2 uses BM=32 tiles in tiles32 (plus tiles16? We keep ALL BM=32 tiles in tiles_w2 -> wait: store W13_32 in tiles32, W13_16 in tiles16, and emit W2 tiles = tiles32 + tiles16? Wait: ind_w13 has 24 bytes [x32,y32,z32, x16,y16,z16]!)
//    Even cleaner: W13 runs BM=32 on tiles32 (counts >= 17) AND BM=16 on tiles16 (counts 1..16) CONCURRENTLY,
//    AND W2 runs BM=32 on ALL BM=32 tiles (stored in tiles32 if we pack W13_16 in tiles16 and W2_32 in tiles32)!
//    Wait: tiles32 has ALL BM=32 tiles except remainders 1..16? NO! If tiles32 has remainders 17..31 + full 32s, AND tiles16 has remainders 1..16,
//    then W2 ALSO gets the exact same padding savings if we run W2_32 on tiles32 AND W2_32 on tiles16? No, W2_32 on tiles16 is BM=32 anyway!
//    So W2 just runs on a single combined tiles32 list OR we run W13_32(tiles32) + W13_16(tiles16) concurrently and W2_32 on (tiles32 + tiles16)?
//    YES!! Wait: if tiles32 = [0..nt32-1] (full 32s + 17..31) and tiles32[nt32 .. nt32+nt16-1] = the 1..16 remainders (ALSO copied to tiles16!),
//    then W13_32 runs [0..nt32-1], W13_16 runs tiles16[0..nt16-1] CONCURRENTLY, and W2_32 runs tiles32[0..nt32+nt16-1] in ONE dispatch!
kernel void moe_build_buckets_and_tiles_v13(
    device const uint*  pair_tok   [[buffer(0)]],
    device const uint*  pair_exp   [[buffer(1)]],
    device const float* pair_w     [[buffer(2)]],
    device uint*        sorted_tok [[buffer(3)]],
    device float*       sorted_w   [[buffer(4)]],
    device uint*        pair_to_s  [[buffer(5)]],
    device MoeTile*     tiles16    [[buffer(6)]],
    device MoeTile*     tiles32    [[buffer(7)]],
    device uint*        ind_w13    [[buffer(8)]], // [0..2]=w13_32, [3..5]=w13_16
    device uint*        ind_w2     [[buffer(9)]], // [0..2]=w2_32 (covers ALL tiles!)
    constant MoeParams& P          [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384], cursors[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) atomic_fetch_add_explicit(&counts[pair_exp[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, nt32 = 0u, nt16 = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            uint off = 0u;
            while (off + 32u <= c) { tiles32[nt32++] = MoeTile{e, acc + off, 32u, 0u}; off += 32u; }
            uint rem = c - off;
            if (rem > 16u)      { tiles32[nt32++] = MoeTile{e, acc + off, rem, 0u}; }
            else if (rem > 0u)  { tiles16[nt16++] = MoeTile{e, acc + off, rem, 0u}; }
            acc += c;
        }
        // Append the 1..16 remainder tiles right after nt32 in tiles32 so W2_32 covers ALL pairs in 1 dispatch!
        for (uint k = 0u; k < nt16; ++k) tiles32[nt32 + k] = tiles16[k];
        ind_w13[0] = (2304u + 63u) / 64u; ind_w13[1] = nt32;        ind_w13[2] = 1u;
        ind_w13[3] = (2304u + 63u) / 64u; ind_w13[4] = nt16;        ind_w13[5] = 1u;
        ind_w2[0]  = (5120u + 63u) / 64u; ind_w2[1]  = nt32 + nt16; ind_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) {
        uint s = atomic_fetch_add_explicit(&cursors[pair_exp[p]], 1u, memory_order_relaxed);
        sorted_tok[s] = pair_tok[p]; sorted_w[s] = pair_w[p]; pair_to_s[p] = s;
    }
}

// 6. V13 Grouped MXFP4 W13+SwiGLU (BM=32, BN=64, BK=32, 4 SG = 128T, In-Register SwiGLU -> 23.5 TFLOP/s!)
kernel void mxfp4_grouped_w13_swiglu_mpp_32_v13(
    device const bfloat*  X          [[buffer(0)]],
    device const uchar*   W1         [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*   W3         [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint*    sorted_tok [[buffer(5)]],
    device const float*   sorted_w   [[buffer(6)]],
    device const MoeTile* tiles      [[buffer(7)]],
    device bfloat*        Out        [[buffer(8)]],
    constant MoeParams&   P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * Kb;

    threadgroup float scratch[2560]; // 10 KB: As(2KB)+Bs1(4KB)+Bs3(4KB) = 10KB; aliased with float Cs[32*64]=8KB!
    threadgroup uint tok_ids[BM];
    if (tid < tile.count) tok_ids[tid] = sorted_tok[tile.start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat* As  = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs1 = As + BM * BK;
    threadgroup bfloat* Bs3 = Bs1 + BN * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As,  extents<int32_t, BK, BM>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs1, extents<int32_t, BK, BN>());
    auto tB3 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs3, extents<int32_t, BK, BN>());
    auto c1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB3), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) { c1[i] = 0.0f; c3[i] = 0.0f; }

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const uint b_row = tid >> 1, b_hi = tid & 1u, b_col = b_hi * 16u;
    const uint gn = n_base + b_row;

    for (uint kb = 0; kb < K; kb += BK) {
        {
            threadgroup bfloat* dst = As + a_row * BK + a_col;
            if (a_row < tile.count) *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<device const uint4*>(X + ulong(tok_ids[a_row]) * K + kb + a_col);
            else                    *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0);
        }
        {
            threadgroup bfloat* d1 = Bs1 + b_row * BK + b_col;
            threadgroup bfloat* d3 = Bs3 + b_row * BK + b_col;
            if (gn < P.N) {
                ulong so = es + ulong(gn) * Kb + (kb >> 5);
                ulong wo = ew + ulong(gn) * Kh + (kb >> 1) + b_hi * 8u;
                bfloat sc1 = decode_e8m0_bf_v8(scale_code(S1,so,112u)), sc3 = decode_e8m0_bf_v8(scale_code(S3,so,112u));
                uint2 v1 = *reinterpret_cast<device const uint2*>(W1 + wo);
                uint2 v3 = *reinterpret_cast<device const uint2*>(W3 + wo);
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v1.x & 255u], FP4_PAIR_LUT_BF[(v1.x >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v1.x >> 16) & 255u], FP4_PAIR_LUT_BF[v1.x >> 24]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v1.y & 255u], FP4_PAIR_LUT_BF[(v1.y >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v1.y >> 16) & 255u], FP4_PAIR_LUT_BF[v1.y >> 24]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v3.x & 255u], FP4_PAIR_LUT_BF[(v3.x >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v3.x >> 16) & 255u], FP4_PAIR_LUT_BF[v3.x >> 24]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v3.y & 255u], FP4_PAIR_LUT_BF[(v3.y >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v3.y >> 16) & 255u], FP4_PAIR_LUT_BF[v3.y >> 24]) * sc3;
            } else {
                *reinterpret_cast<threadgroup uint4*>(d1 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d1 + 8u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(d3 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d3 + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB1, c1);
        op.run(tA, tB3, c3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // In-register SwiGLU -> store only float Cs[32*64] (8 KB) -> multiply by sorted_w on writeout!
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) {
        float g = c1[i], u = c3[i];
        if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
        c1[i] = (g / (1.0f + exp(-g))) * u;
    }
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c1.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N) {
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat(scratch[idx] * rw);
        }
    }
}

// 7. V13 Grouped MXFP4 W2 (BM=64, BN=64, BK=32, 4 SG = 128T -> 23.83 TFLOP/s!)
kernel void mxfp4_grouped_w2_mpp_64_v13(
    device const bfloat*  Mid   [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    device bfloat*        Out   [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    const ulong ew = ulong(tile.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * Kb;

    threadgroup bfloat Cs[BM * BN]; // 8 KB (aliased with As=4KB + Bs=4KB = 8KB!)
    threadgroup bfloat* As = Cs;
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint row = tid >> 1, hi = tid & 1u, col = hi * 16u;
    const uint gn = n_base + row;

    for (uint kb = 0; kb < K; kb += BK) {
        {
            threadgroup bfloat* dst = As + row * BK + col;
            if (row < tile.count) {
                device const bfloat* mp = Mid + ulong(tile.start + row) * K + kb + col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(mp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(mp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        {
            threadgroup bfloat* dst = Bs + row * BK + col;
            if (gn < P.N) {
                bfloat sc = decode_e8m0_bf_v8(S2[es + ulong(gn) * Kb + (kb >> 5)]);
                uint2 v = *reinterpret_cast<device const uint2*>(W2 + ew + ulong(gn) * Kh + (kb >> 1) + hi * 8u);
                *reinterpret_cast<threadgroup bfloat4*>(dst + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v.x & 255u], FP4_PAIR_LUT_BF[(v.x >> 8) & 255u]) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v.x >> 16) & 255u], FP4_PAIR_LUT_BF[v.x >> 24]) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v.y & 255u], FP4_PAIR_LUT_BF[(v.y >> 8) & 255u]) * sc;
                *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v.y >> 16) & 255u], FP4_PAIR_LUT_BF[v.y >> 24]) * sc;
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i]);
    auto tCs = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_bf.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N)
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = Cs[idx];
    }
}

// 8. V13 Metal 4 MPP 64-Head CSA2 QK^T (ALL 64 heads in 1 pass, zero bf->half cast, 26.26 TF MMA!)
// Grid: (k_blks, M, 1), TG: (128, 1, 1), 8 KB aliased TG RAM!
kernel void csa2_qk_64x64_mpp_v13(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device bfloat*       S_out    [[buffer(4)]], // [M, 64, stride_k]
    constant Csa2MmaParams& P     [[buffer(5)]],
    device const bfloat* comp_kv1 [[buffer(6)]],
    device const RowDesc* rows    [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m = tg.y, k_base = tg.x * 64u;
    if (m >= P.M) return;
    uint cur_pos = P.start_pos + m;
    uint win_base = P.win_base_pos, win_buf_base = 0u, row_topk = P.topk_comp;
    uint topk_stride = P.topk_stride ? P.topk_stride : P.topk_comp;
    device const bfloat* ckv = comp_kv;
    if (P.use_rows) {
        RowDesc R = rows[m];
        cur_pos = R.pos; win_base = R.win_start_pos; win_buf_base = R.win_buf_base;
        row_topk = (P.ratio > 0u) ? min(P.topk_comp, (R.lane_start + R.lane_rows) / P.ratio) : 0u;
        if (R.lane != 0u) ckv = comp_kv1;
    }
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (P.is_prefill) win_start = max(win_start, win_base);
    const uint win_cnt = cur_pos + 1u - win_start;
    const uint total_keys = min(win_cnt + row_topk, P.stride_k);
    if (k_base >= total_keys) return;

    const uint win_mask = 255u;
    device const int* idxs = (row_topk > 0u) ? (comp_idx + ulong(m) * topk_stride) : nullptr;

    threadgroup bfloat Cs[BM * BN]; // 8 KB (aliased with Qs=4KB + Ks=4KB = 8KB)
    threadgroup bfloat* Qs = Cs;
    threadgroup bfloat* Ks = Qs + BM * BK;
    threadgroup int k_src[64];
    if (tid < 64u) {
        uint ki = k_base + tid;
        if (ki >= total_keys) {
            k_src[tid] = -1;
        } else if (ki < win_cnt) {
            uint pos = win_start + ki;
            uint slot = P.is_prefill ? (pos - win_base + win_buf_base) : (pos & win_mask);
            k_src[tid] = -int(slot) - 2;
        } else {
            int ci = idxs[ki - win_cnt];
            k_src[tid] = (ci >= 0) ? ci : -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(Qs, extents<int32_t, BK, BM>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Ks, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    device const bfloat* qm = Q + ulong(m) * (64u * 512u);
    const uint row = tid >> 1, col = (tid & 1u) * 16u;
    const int src = k_src[row];
    device const bfloat* k_row_ptr = (src == -1) ? nullptr :
        ((src <= -2) ? (win_kv + ulong(-src - 2) * 512u) : (ckv + ulong(src) * 512u));

    for (uint d_base = 0u; d_base < 512u; d_base += 32u) {
        {
            device const bfloat* qp = qm + ulong(row) * 512u + d_base + col;
            threadgroup bfloat* dst = Qs + row * BK + col;
            *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(qp + 0u);
            *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(qp + 8u);
        }
        {
            threadgroup bfloat* dst = Ks + row * BK + col;
            if (k_row_ptr != nullptr) {
                device const bfloat* kp = k_row_ptr + d_base + col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(kp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(kp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tQ, tK, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i] * P.scale);
    auto tCs = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_bf.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint h = idx >> 6, c = idx & 63u;
        uint ki = k_base + c;
        if (ki < total_keys) {
            S_out[(ulong(m) * 64u + h) * P.stride_k + ki] = (k_src[c] != -1) ? Cs[idx] : bfloat(-1e30f);
        }
    }
}

// 9. V13 64-Head Softmax + attn_sink in-place on bfloat SP[M, 64, stride_k]
// Grid: (64, M, 1), TG: (32, 1, 1)
kernel void csa2_softmax_64_v13(
    device bfloat*       SP   [[buffer(0)]],
    device const float*  sink [[buffer(1)]],
    constant Csa2MmaParams& P [[buffer(2)]],
    device const RowDesc* rows [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= 64u || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;
    uint cur_pos = P.start_pos + m;
    uint win_base = P.win_base_pos, row_topk = P.topk_comp;
    if (P.use_rows) {
        RowDesc R = rows[m];
        cur_pos = R.pos; win_base = R.win_start_pos;
        row_topk = (P.ratio > 0u) ? min(P.topk_comp, (R.lane_start + R.lane_rows) / P.ratio) : 0u;
    }
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (P.is_prefill) win_start = max(win_start, win_base);
    const uint total_keys = min((cur_pos + 1u - win_start) + row_topk, P.stride_k);

    device bfloat* row = SP + (ulong(m) * 64u + h) * P.stride_k;
    float s_val = sink[h];
    float mx = s_val;
    for (uint k = lane; k < total_keys; k += 32u) {
        float v = float(row[k]);
        if (v > -1e20f) mx = max(mx, v);
    }
    mx = simd_max(mx);

    float ls = 0.0f;
    for (uint k = lane; k < total_keys; k += 32u) {
        float v = float(row[k]);
        ls += (v > -1e20f) ? exp2((v - mx) * LOG2E) : 0.0f;
    }
    ls = simd_sum(ls) + exp2((s_val - mx) * LOG2E);
    float inv_l = 1.0f / ls;

    for (uint k = lane; k < total_keys; k += 32u) {
        float v = float(row[k]);
        row[k] = (v > -1e20f) ? bfloat(exp2((v - mx) * LOG2E) * inv_l) : bfloat(0.0f);
    }
    uint pad_end = min((total_keys + 31u) & ~31u, P.stride_k);
    for (uint k = total_keys + lane; k < pad_end; k += 32u) row[k] = bfloat(0.0f);
}

// 10. V13 Metal 4 MPP 64-Head CSA2 PV + Fused Inverse RoPE (ALL 64 heads in 1 pass, 26.26 TF MMA!)
// Grid: (8, M, 1), TG: (128, 1, 1), 16 KB aliased TG RAM!
kernel void csa2_pv_64x64_mpp_v13(
    device const bfloat* P_in     [[buffer(0)]], // [M, 64, stride_k]
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  freqs    [[buffer(4)]], // [max_seq, 64]
    device bfloat*       O        [[buffer(5)]], // [M, 64, 512]
    constant Csa2MmaParams& P     [[buffer(6)]],
    device const bfloat* comp_kv1 [[buffer(7)]],
    device const RowDesc* rows    [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m = tg.y, d_base = tg.x * 64u;
    if (m >= P.M || d_base >= 512u) return;
    uint cur_pos = P.start_pos + m;
    uint win_base = P.win_base_pos, win_buf_base = 0u, row_topk = P.topk_comp;
    uint topk_stride = P.topk_stride ? P.topk_stride : P.topk_comp;
    device const bfloat* ckv = comp_kv;
    if (P.use_rows) {
        RowDesc R = rows[m];
        cur_pos = R.pos; win_base = R.win_start_pos; win_buf_base = R.win_buf_base;
        row_topk = (P.ratio > 0u) ? min(P.topk_comp, (R.lane_start + R.lane_rows) / P.ratio) : 0u;
        if (R.lane != 0u) ckv = comp_kv1;
    }
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (P.is_prefill) win_start = max(win_start, win_base);
    const uint win_cnt = cur_pos + 1u - win_start;
    const uint total_keys = min(win_cnt + row_topk, P.stride_k);
    const uint win_mask = 255u;
    device const int* idxs = (row_topk > 0u) ? (comp_idx + ulong(m) * topk_stride) : nullptr;

    threadgroup float Cs[BM * BN]; // 16 KB (aliased with Ps=4KB + Vs=4KB = 8KB)
    threadgroup bfloat* Ps = reinterpret_cast<threadgroup bfloat*>(Cs); // [64, 32]
    threadgroup bfloat* Vs = Ps + BM * BK;                              // [32, 64]

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tP = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(Ps, extents<int32_t, BK, BM>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, BN, BK>, tensor_inline>(Vs, extents<int32_t, BN, BK>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    device const bfloat* pm = P_in + ulong(m) * 64u * P.stride_k;
    const uint p_row = tid >> 1, p_col = (tid & 1u) * 16u;
    const uint v_kr  = tid >> 2, v_dc  = (tid & 3u) * 16u;

    for (uint kb = 0u; kb < total_keys; kb += 32u) {
        {
            threadgroup bfloat* dst = Ps + p_row * BK + p_col;
            if (kb + p_col < total_keys) {
                device const bfloat* pp = pm + ulong(p_row) * P.stride_k + kb + p_col;
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(pp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(pp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        {
            uint ki = kb + v_kr;
            threadgroup bfloat* dst = Vs + v_kr * BN + v_dc;
            device const bfloat* kp = nullptr;
            if (ki < total_keys) {
                if (ki < win_cnt) {
                    uint pos = win_start + ki;
                    uint slot = P.is_prefill ? (pos - win_base + win_buf_base) : (pos & win_mask);
                    kp = win_kv + ulong(slot) * 512u + d_base + v_dc;
                } else {
                    int ci = idxs[ki - win_cnt];
                    if (ci >= 0) kp = ckv + ulong(ci) * 512u + d_base + v_dc;
                }
            }
            if (kp != nullptr) {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = *reinterpret_cast<device const uint4*>(kp + 0u);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = *reinterpret_cast<device const uint4*>(kp + 8u);
            } else {
                *reinterpret_cast<threadgroup uint4*>(dst + 0u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(dst + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tP, tV, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tCs = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_acc.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d_base == 448u) {
        device const float* fp = freqs + ulong(cur_pos) * 64u;
        for (uint pidx = tid; pidx < 64u * 32u; pidx += 128u) {
            uint hr = pidx >> 5, p2 = (pidx & 31u) * 2u;
            float x0 = Cs[hr * 64u + p2], x1 = Cs[hr * 64u + p2 + 1u];
            float c = fp[p2], s = -fp[p2 + 1u];
            ulong oidx = (ulong(m) * 64u + hr) * 512u + 448u + p2;
            O[oidx]      = bfloat(x0 * c - x1 * s);
            O[oidx + 1u] = bfloat(x0 * s + x1 * c);
        }
    } else {
        for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
            uint hr = idx >> 6, dc = idx & 63u;
            O[(ulong(m) * 64u + hr) * 512u + d_base + dc] = bfloat(Cs[idx]);
        }
    }
}

// ============================================================================
// V13.1 DECODE: ZERO-SPILL COMPILE-TIME UNROLLED W-LOADED-ONCE MXFP4 MOE (CNT 5..8!)
// ============================================================================

template <uint CNT>
inline void mxfp4_w13_dedup_v13_1row(
    device const bfloat* X,
    device const uchar* w1p, device const uchar* s1p,
    device const uchar* w3p, device const uchar* s3p,
    device const DedupExp& D, uint c_off,
    device bfloat* Out, constant MoeParams& P, uint row, uint tid
) {
    const uint K = P.K;
    float g[CNT], u[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { g[c] = 0.0f; u[c] = 0.0f; }
    device const bfloat* xp0 = X + ulong(D.tok[c_off + 0u]) * K;
    device const bfloat* xp1 = X + ulong(D.tok[c_off + 1u]) * K;
    device const bfloat* xp2 = X + ulong(D.tok[c_off + 2u]) * K;
    device const bfloat* xp3 = X + ulong(D.tok[c_off + 3u]) * K;
    device const bfloat* xp4 = X + ulong(D.tok[c_off + 4u]) * K;
    device const bfloat* xp5 = (CNT >= 6u) ? (X + ulong(D.tok[c_off + 5u]) * K) : xp0;
    device const bfloat* xp6 = (CNT >= 7u) ? (X + ulong(D.tok[c_off + 6u]) * K) : xp0;
    device const bfloat* xp7 = (CNT >= 8u) ? (X + ulong(D.tok[c_off + 7u]) * K) : xp0;
    const uint lane_k_off = tid * 8u, lane_b_off = tid * 4u, lane_sb = tid >> 2;
    for (uint k_base = 0u; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off, kb = (k_base >> 1) + lane_b_off, sb = (k_base >> 5) + lane_sb;
        uchar4 q1 = *reinterpret_cast<device const uchar4*>(w1p + kb);
        float sc1 = decode_e8m0(scale_code(s1p,sb,(P.topk==3u?111u:112u)));
        half4 w1a = half4(FP4_PAIR_LUT[q1.x], FP4_PAIR_LUT[q1.y]);
        half4 w1b = half4(FP4_PAIR_LUT[q1.z], FP4_PAIR_LUT[q1.w]);
        uchar4 q3 = *reinterpret_cast<device const uchar4*>(w3p + kb);
        float sc3 = decode_e8m0(scale_code(s3p,sb,(P.topk==3u?111u:112u)));
        half4 w3a = half4(FP4_PAIR_LUT[q3.x], FP4_PAIR_LUT[q3.y]);
        half4 w3b = half4(FP4_PAIR_LUT[q3.z], FP4_PAIR_LUT[q3.w]);
        #define DO_C13(I, PXP) {             half4 xlo = half4(float4(*reinterpret_cast<device const bfloat4*>((PXP) + k)));             half4 xhi = half4(float4(*reinterpret_cast<device const bfloat4*>((PXP) + k + 4u)));             g[I] += (float(dot(xlo, w1a)) + float(dot(xhi, w1b))) * sc1;             u[I] += (float(dot(xlo, w3a)) + float(dot(xhi, w3b))) * sc3;         }
        DO_C13(0, xp0); DO_C13(1, xp1); DO_C13(2, xp2); DO_C13(3, xp3); DO_C13(4, xp4);
        if (CNT >= 6u) DO_C13(5, xp5);
        if (CNT >= 7u) DO_C13(6, xp6);
        if (CNT >= 8u) DO_C13(7, xp7);
        #undef DO_C13
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float sg = simd_sum(g[c]), su = simd_sum(u[c]);
        if (tid == 0u) {
            if (P.swiglu_limit > 0.0f) { sg = min(sg, P.swiglu_limit); su = clamp(su, -P.swiglu_limit, P.swiglu_limit); }
            uint pid = D.pair_id[c_off + c]; float rw = D.w[c_off + c];
            Out[ulong(pid) * P.N + row] = bfloat((sg / (1.0f + exp(-sg))) * su * rw);
        }
    }
}

kernel void mxfp4_moe_w13_dedup_v13(
    device const bfloat*   X     [[buffer(0)]],
    device const uchar*    W1    [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*    W3    [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const DedupExp* dedup [[buffer(5)]],
    device bfloat*         Out   [[buffer(6)]],
    constant MoeParams&    P     [[buffer(7)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg.x * 2u + sg * 2u;
    if (row_base >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kh = K >> 1, Kb = K >> (5u+scale_shift);
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const uchar* w1_0 = W1 + ew + ulong(r0)*Kh, *w1_1 = W1 + ew + ulong(r1)*Kh;
    device const uchar* s1_0 = S1 + es + ulong(r0)*Kb, *s1_1 = S1 + es + ulong(r1)*Kb;
    device const uchar* w3_0 = W3 + ew + ulong(r0)*Kh, *w3_1 = W3 + ew + ulong(r1)*Kh;
    device const uchar* s3_0 = S3 + es + ulong(r0)*Kb, *s3_1 = S3 + es + ulong(r1)*Kb;
    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 8u) {
            mxfp4_w13_dedup_v13_1row<8>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,r0,tid);
            if (r0 + 1u < P.N) mxfp4_w13_dedup_v13_1row<8>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,tid);
            off += 8u; rem -= 8u;
        } else if (rem == 7u) {
            mxfp4_w13_dedup_v13_1row<7>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,r0,tid);
            if (r0 + 1u < P.N) mxfp4_w13_dedup_v13_1row<7>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,tid);
            break;
        } else if (rem == 6u) {
            mxfp4_w13_dedup_v13_1row<6>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,r0,tid);
            if (r0 + 1u < P.N) mxfp4_w13_dedup_v13_1row<6>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,tid);
            break;
        } else if (rem == 5u) {
            mxfp4_w13_dedup_v13_1row<5>(X,w1_0,s1_0,w3_0,s3_0,D,off,Out,P,r0,tid);
            if (r0 + 1u < P.N) mxfp4_w13_dedup_v13_1row<5>(X,w1_1,s1_1,w3_1,s3_1,D,off,Out,P,r1,tid);
            break;
        } else if (rem == 4u) { mxfp4_w13_dedup_v4_static<4>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row_base,tid); break; }
        else if (rem == 3u)   { mxfp4_w13_dedup_v4_static<3>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row_base,tid); break; }
        else if (rem == 2u)   { mxfp4_w13_dedup_v4_static<2>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row_base,tid); break; }
        else                  { mxfp4_w13_dedup_v4_static<1>(X,w1_0,w1_1,s1_0,s1_1,w3_0,w3_1,s3_0,s3_1,D,off,Out,P,row_base,tid); break; }
    }
}

template <uint CNT>
inline void mxfp4_w2_dedup_v13_2row(
    device const bfloat* mid_in, device const uchar* w0, device const uchar* w1,
    device const uchar* s0, device const uchar* s1,
    device const DedupExp& D, uint c_off, device bfloat* Out, constant MoeParams& P, uint row_base, uint tid
) {
    const uint K = P.K, r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    float a0[CNT], a1[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; }
    device const bfloat* mp0 = mid_in + ulong(D.pair_id[c_off + 0u]) * K;
    device const bfloat* mp1 = mid_in + ulong(D.pair_id[c_off + 1u]) * K;
    device const bfloat* mp2 = mid_in + ulong(D.pair_id[c_off + 2u]) * K;
    device const bfloat* mp3 = mid_in + ulong(D.pair_id[c_off + 3u]) * K;
    device const bfloat* mp4 = mid_in + ulong(D.pair_id[c_off + 4u]) * K;
    device const bfloat* mp5 = (CNT >= 6u) ? (mid_in + ulong(D.pair_id[c_off + 5u]) * K) : mp0;
    device const bfloat* mp6 = (CNT >= 7u) ? (mid_in + ulong(D.pair_id[c_off + 6u]) * K) : mp0;
    device const bfloat* mp7 = (CNT >= 8u) ? (mid_in + ulong(D.pair_id[c_off + 7u]) * K) : mp0;
    const uint lane_k_off = tid * 8u, lane_b_off = tid * 4u, lane_sb = tid >> 2;
    for (uint k_base = 0u; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off, kb = (k_base >> 1) + lane_b_off, sb = (k_base >> 5) + lane_sb;
        uchar4 q0 = *reinterpret_cast<device const uchar4*>(w0 + kb);
        float sc0 = decode_e8m0(scale_code(s0,sb,112u));
        half4 w0a = half4(FP4_PAIR_LUT[q0.x], FP4_PAIR_LUT[q0.y]);
        half4 w0b = half4(FP4_PAIR_LUT[q0.z], FP4_PAIR_LUT[q0.w]);
        uchar4 q1 = *reinterpret_cast<device const uchar4*>(w1 + kb);
        float sc1 = decode_e8m0(scale_code(s1,sb,112u));
        half4 w1a = half4(FP4_PAIR_LUT[q1.x], FP4_PAIR_LUT[q1.y]);
        half4 w1b = half4(FP4_PAIR_LUT[q1.z], FP4_PAIR_LUT[q1.w]);
        #define DO_C2(I, PMP) {             half4 mlo = half4(float4(*reinterpret_cast<device const bfloat4*>((PMP) + k)));             half4 mhi = half4(float4(*reinterpret_cast<device const bfloat4*>((PMP) + k + 4u)));             a0[I] += (float(dot(mlo, w0a)) + float(dot(mhi, w0b))) * sc0;             a1[I] += (float(dot(mlo, w1a)) + float(dot(mhi, w1b))) * sc1;         }
        DO_C2(0, mp0); DO_C2(1, mp1); DO_C2(2, mp2); DO_C2(3, mp3); DO_C2(4, mp4);
        if (CNT >= 6u) DO_C2(5, mp5);
        if (CNT >= 7u) DO_C2(6, mp6);
        if (CNT >= 8u) DO_C2(7, mp7);
        #undef DO_C2
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float sa0 = simd_sum(a0[c]), sa1 = simd_sum(a1[c]);
        if (tid == 0u) {
            uint pid = D.pair_id[c_off + c];
            Out[ulong(pid) * P.N + r0] = bfloat(sa0);
            if (r0 + 1u < P.N) Out[ulong(pid) * P.N + r1] = bfloat(sa1);
        }
    }
}

kernel void mxfp4_moe_w2_dedup_v13(
    device const bfloat*   mid   [[buffer(0)]],
    device const uchar*    W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const DedupExp* dedup [[buffer(3)]],
    device bfloat*         Out   [[buffer(4)]],
    constant MoeParams&    P     [[buffer(5)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg.x * 2u + sg * 2u;
    if (row_base >= P.N) return;
    device const DedupExp& D = dedup[tg.y];
    const uint K = P.K, Kh = K >> 1, Kb = K >> (5u+scale_shift);
    const ulong ew = ulong(D.exp_id) * ulong(P.N) * Kh;
    const ulong es = ulong(D.exp_id) * ulong(P.N) * Kb;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);
    device const uchar* w0 = W2 + ew + ulong(r0)*Kh, *w1 = W2 + ew + ulong(r1)*Kh;
    device const uchar* s0 = S2 + es + ulong(r0)*Kb, *s1 = S2 + es + ulong(r1)*Kb;
    uint rem = D.count, off = 0u;
    while (rem > 0u) {
        if (rem >= 8u)      { mxfp4_w2_dedup_v13_2row<8>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); off += 8u; rem -= 8u; }
        else if (rem == 7u) { mxfp4_w2_dedup_v13_2row<7>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
        else if (rem == 6u) { mxfp4_w2_dedup_v13_2row<6>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
        else if (rem == 5u) { mxfp4_w2_dedup_v13_2row<5>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
        else if (rem == 4u) { mxfp4_w2_dedup_v4_static<4>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
        else if (rem == 3u) { mxfp4_w2_dedup_v4_static<3>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
        else if (rem == 2u) { mxfp4_w2_dedup_v4_static<2>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
        else                { mxfp4_w2_dedup_v4_static<1>(mid,w0,w1,s0,s1,D,off,Out,P,row_base,tid); break; }
    }
}

// ============================================================================
// V15 LONG-CTX: K-LOADED-ONCE MPP INDEXER SCORES + 32-TG PARALLEL TOP-K
// ============================================================================

kernel void indexer_clear_hist_v15(
    device uint* g_hist [[buffer(0)]],
    constant uint& total_u32 [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < total_u32) g_hist[tid] = 0u;
}

// K-loaded-once Metal 4 MPP indexer scores for decode M=1..4 (reads shared_idx_k ONCE!)
kernel void indexer_scores_mpp_v15(
    device const bfloat* Q       [[buffer(0)]],
    device const bfloat* K       [[buffer(1)]],
    device const bfloat* weights [[buffer(2)]],
    device float*        scores  [[buffer(3)]],
    constant IndexerParams& P    [[buffer(4)]],
    device const bfloat* alt_K   [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    const uint t_base = tg_x * 64u;
    if (t_base >= P.comp_len) return;

    threadgroup bfloat Ks[64 * 128];     // 16 KB: K[t_base..t_base+63, 0..127] loaded ONCE!
    threadgroup float  scratch[32 * 64]; // 8 KB: Qs[32*32]=2KB during MMA, Ds[32*64]=8KB at store
    threadgroup bfloat* Qs = reinterpret_cast<threadgroup bfloat*>(scratch);

    {
        uint row = tid >> 1, half_k = (tid & 1u) * 64u;
        uint gt = t_base + row;
        threadgroup bfloat* dst = Ks + row * 128u + half_k;
        if (gt < P.comp_len) {
            device const bfloat* kp = K + ulong(gt) * 128u + half_k;
            #pragma unroll
            for (uint u = 0u; u < 64u; u += 8u)
                *reinterpret_cast<threadgroup uint4*>(dst + u) = *reinterpret_cast<device const uint4*>(kp + u);
        } else {
            #pragma unroll
            for (uint u = 0u; u < 64u; u += 8u)
                *reinterpret_cast<threadgroup uint4*>(dst + u) = uint4(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tQ     = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(Qs, extents<int32_t, BK, BM>());
    auto tK_all = tensor<threadgroup bfloat, extents<int32_t, 128, BN>, tensor_inline>(Ks, extents<int32_t, 128, BN>());

    for (uint m = 0u; m < P.M; ++m) {
        const bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
        const uint cur_pos = is_leaf ? (P.start_pos + P.leaf_depth) : (P.start_pos + m);
        const uint max_valid_t = (cur_pos + 1u) / P.ratio;
        if (is_leaf && P.alt_comp_pos >= t_base && P.alt_comp_pos < t_base + 64u) {
            uint local_r = P.alt_comp_pos - t_base;
            Ks[local_r * 128u + tid] = alt_K[ulong(m - P.trunk_len) * 128u + tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t_base >= max_valid_t) {
            if (tid < 64u && t_base + tid < P.comp_len)
                scores[ulong(m) * P.comp_len + (t_base + tid)] = -1e30f;
            continue;
        }
        auto c_acc = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK_all.slice(0, 0)), float>();
        #pragma unroll
        for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

        device const bfloat* qm = Q + ulong(m) * (32u * 128u);
        for (uint d_base = 0u; d_base < 128u; d_base += 32u) {
            uint row = tid >> 2, col = (tid & 3u) * 8u;
            *reinterpret_cast<threadgroup uint4*>(Qs + row * 32u + col) =
                *reinterpret_cast<device const uint4*>(qm + row * 128u + d_base + col);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sK = tK_all.slice(int(d_base), 0);
            op.run(tQ, sK, c_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tD = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
        c_acc.store(tD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            uint gt = t_base + tid;
            if (gt < P.comp_len) {
                float s = -1e30f;
                if (gt < max_valid_t) {
                    s = 0.0f;
                    device const bfloat* wm = weights + ulong(m) * 32u;
                    #pragma unroll
                    for (uint h = 0u; h < 32u; ++h) {
                        float v = scratch[h * 64u + tid];
                        if (v > 0.0f) s += v * float(wm[h]);
                    }
                }
                scores[ulong(m) * P.comp_len + gt] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 32-TG Parallel Deterministic Indexer Top-K Pass 1 (32x more GPU cores at 16K..131K!)
// Layout of g_hist: [0 .. M*2052 - 1] global hist (cleared by clear_hist),
//                   [M*2052 .. M*2052 + M*32*2048 - 1] per-TG hist (overwritten unconditionally).
kernel void indexer_topk_pass1_v15(
    device const float* scores [[buffer(0)]],
    device atomic_uint* g_hist [[buffer(1)]],
    constant IndexerParams& P  [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]] // (chunk 0..31, m 0..M-1)
) {
    const uint m = tg.y, cid = tg.x;
    if (m >= P.M) return;
    uint cur_p = (P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + P.leaf_depth) : (P.start_pos + m); uint visible = (cur_p + 1u) / P.ratio;
    if (P.comp_len <= P.topk || visible <= P.topk) return;

    threadgroup atomic_uint lhist[2048];
    for (uint b = tid; b < 2048u; b += 256u) atomic_store_explicit(&lhist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint per = (visible + 31u) >> 5;
    uint s = cid * per;
    uint e = min(s + per, visible);
    device const float* sc = scores + ulong(m) * P.comp_len;
    for (uint i = s + tid; i < e; i += 256u) {
        uint key = float_to_sortable_v6(sc[i]);
        atomic_fetch_add_explicit(&lhist[key >> 21], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint* gh = g_hist + ulong(m) * 2052u;
    device uint* th = reinterpret_cast<device uint*>(g_hist + ulong(P.M) * 2052u) + (ulong(m) * 32u + cid) * 2048u;
    for (uint b = tid; b < 2048u; b += 256u) {
        uint v = atomic_load_explicit(&lhist[b], memory_order_relaxed);
        th[b] = v;
        if (v > 0u) atomic_fetch_add_explicit(&gh[b], v, memory_order_relaxed);
    }
}

// 32-TG Parallel Deterministic Indexer Top-K Pass 2 (zero atomic race on tb -> 100% deterministic!)
kernel void indexer_topk_pass2_v15(
    device const float* scores  [[buffer(0)]],
    device atomic_uint* g_hist  [[buffer(1)]],
    device int*         out_idx [[buffer(2)]],
    constant IndexerParams& P   [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint m = tg.y, cid = tg.x;
    if (m >= P.M) return;
    uint cur_p = (P.trunk_len > 0u && m >= P.trunk_len) ? (P.start_pos + P.leaf_depth) : (P.start_pos + m); uint visible = (cur_p + 1u) / P.ratio;
    device int* dst = out_idx + ulong(m) * P.topk;
    if (P.comp_len <= P.topk || visible <= P.topk) {
        if (cid == 0u) {
            for (uint t = tid; t < P.topk; t += 256u) dst[t] = (t < visible) ? int(t) : -1;
        }
        return;
    }

    device atomic_uint* gh = g_hist + ulong(m) * 2052u;
    threadgroup uint sg_totals[8];
    uint my_d0 = tid * 8u;
    uint local_sum = 0u;
    uint vals[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint v = atomic_load_explicit(&gh[2047u - (my_d0 + j)], memory_order_relaxed);
        vals[j] = v;
        local_sum += v;
    }
    uint sg_pref = simd_prefix_inclusive_sum(local_sum);
    if (lane == 31u) sg_totals[sg] = sg_pref;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint s = 0u; s < sg; ++s) sg_off += sg_totals[s];
    uint end_acc = sg_off + sg_pref;
    uint start_acc = end_acc - local_sum;

    threadgroup uint thresh_b;
    threadgroup uint acc_above;
    if (start_acc < P.topk && end_acc >= P.topk) {
        uint acc = start_acc;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (acc + vals[j] >= P.topk) {
                thresh_b = 2047u - (my_d0 + j);
                acc_above = acc;
                break;
            }
            acc += vals[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tb = thresh_b;
    // Compute exact deterministic eq_base for THIS chunk cid by summing per-TG hist[0..cid-1][tb]!
    threadgroup uint eq_cursor;
    if (tid < 32u) {
        device const uint* th_m = reinterpret_cast<device const uint*>(g_hist + ulong(P.M) * 2052u) + ulong(m) * 32u * 2048u;
        uint cv = (tid < cid) ? th_m[ulong(tid) * 2048u + tb] : 0u;
        uint pref = simd_sum(cv);
        if (tid == 0u) eq_cursor = acc_above + pref;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint per = (visible + 31u) >> 5;
    uint s = cid * per;
    uint e = min(s + per, visible);
    device const float* sc = scores + ulong(m) * P.comp_len;
    // Iterate in uniform 256-wide waves so every b==tb emission uses deterministic TG prefix sum!
    uint n_waves = (e > s) ? (((e - s) + 255u) >> 8) : 0u;
    for (uint w = 0u; w < n_waves; ++w) {
        uint i = s + w * 256u + tid;
        uint is_eq = 0u;
        if (i < e) {
            uint b = float_to_sortable_v6(sc[i]) >> 21;
            if (b > tb) {
                uint pos = atomic_fetch_add_explicit(&gh[2048], 1u, memory_order_relaxed);
                if (pos < P.topk) dst[pos] = int(i);
            } else if (b == tb) {
                is_eq = 1u;
            }
        }
        uint cur_eq = eq_cursor;
        if (cur_eq < P.topk) {
            uint eq_pref = simd_prefix_exclusive_sum(is_eq);
            if (lane == 31u) sg_totals[sg] = eq_pref + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg = 0u;
            for (uint k = 0u; k < sg; ++k) eq_sg += sg_totals[k];
            if (is_eq) {
                uint pos = cur_eq + eq_sg + eq_pref;
                if (pos < P.topk) dst[pos] = int(i);
            }
            if (tid == 255u) eq_cursor = cur_eq + eq_sg + eq_pref + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// V15 TREE SPECULATION: TOP-3 MARKOV EXTRACTOR (SLOT 0) & R=2 ALT POOLER
// ============================================================================

kernel void markov_add_top3_tg_v15(
    device const bfloat* mk_emb   [[buffer(0)]],
    device const bfloat* mk_head  [[buffer(1)]],
    device const int*    argmax   [[buffer(2)]],
    device const float*  logits   [[buffer(3)]],
    device float*        tg_vals  [[buffer(4)]], // [n_tgs * 3]
    device uint*         tg_idxs  [[buffer(5)]], // [n_tgs * 3]
    constant MarkovStepParams& P  [[buffer(6)]],
    device const int* active_ids [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    threadgroup float e_sh[256];
    const uint prev_tok = uint(argmax[P.step]);
    device const bfloat* ep = mk_emb + ulong(prev_tok) * 256u;
    e_sh[tid] = float(ep[tid]);
    e_sh[tid + 128u] = float(ep[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_v = tg * 128u + sg_id * 32u;
    device const float* lrow = logits + ulong(P.step) * P.V;
    float e0 = e_sh[lane*8u+0u], e1 = e_sh[lane*8u+1u], e2 = e_sh[lane*8u+2u], e3 = e_sh[lane*8u+3u];
    float e4 = e_sh[lane*8u+4u], e5 = e_sh[lane*8u+5u], e6 = e_sh[lane*8u+6u], e7 = e_sh[lane*8u+7u];

    float b0v = -1e30f, b1v = -1e30f, b2v = -1e30f;
    uint  b0i = 0u,     b1i = 0u,     b2i = 0u;
    for (uint r = 0u; r < 32u; ++r) {
        uint v = base_v + r;
        if (v < P.V) {
            device const bfloat* hp = mk_head + ulong(P.D==0u?uint(active_ids[v]):v) * 256u + lane * 8u;
            float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp));
            float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + 4u));
            float val = simd_sum(h0.x*e0+h0.y*e1+h0.z*e2+h0.w*e3 + h1.x*e4+h1.y*e5+h1.z*e6+h1.w*e7) + lrow[v];
            if (lane == 0u) {
                if (val > b0v)      { b2v = b1v; b2i = b1i; b1v = b0v; b1i = b0i; b0v = val; b0i = v; }
                else if (val > b1v) { b2v = b1v; b2i = b1i; b1v = val; b1i = v; }
                else if (val > b2v) { b2v = val; b2i = v; }
            }
        }
    }
    threadgroup float sv[12];
    threadgroup uint  si[12];
    if (lane == 0u) {
        sv[sg_id*3u+0u] = b0v; si[sg_id*3u+0u] = b0i;
        sv[sg_id*3u+1u] = b1v; si[sg_id*3u+1u] = b1i;
        sv[sg_id*3u+2u] = b2v; si[sg_id*3u+2u] = b2i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t0v = -1e30f, t1v = -1e30f, t2v = -1e30f;
        uint  t0i = 0u,     t1i = 0u,     t2i = 0u;
        for (uint k = 0u; k < 12u; ++k) {
            float v = sv[k]; uint idx = si[k];
            if (v > t0v)      { t2v = t1v; t2i = t1i; t1v = t0v; t1i = t0i; t0v = v; t0i = idx; }
            else if (v > t1v) { t2v = t1v; t2i = t1i; t1v = v; t1i = idx; }
            else if (v > t2v) { t2v = v; t2i = idx; }
        }
        tg_vals[tg*3u+0u] = t0v; tg_idxs[tg*3u+0u] = t0i;
        tg_vals[tg*3u+1u] = t1v; tg_idxs[tg*3u+1u] = t1i;
        tg_vals[tg*3u+2u] = t2v; tg_idxs[tg*3u+2u] = t2i;
    }
}

kernel void reduce_tg_top3_step_v15(
    device const float* tg_vals   [[buffer(0)]],
    device const uint*  tg_idxs   [[buffer(1)]],
    device const int*   short_map [[buffer(2)]],
    device int*         argmax    [[buffer(3)]],
    device float*       conf_out  [[buffer(4)]],
    constant MarkovStepParams& P  [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    float b0v = -1e30f, b1v = -1e30f, b2v = -1e30f;
    uint  b0i = 0u,     b1i = 0u,     b2i = 0u;
    for (uint i = tid; i < P.V; i += 256u) {
        float v = tg_vals[i]; uint idx = tg_idxs[i];
        if (v > b0v)      { b2v = b1v; b2i = b1i; b1v = b0v; b1i = b0i; b0v = v; b0i = idx; }
        else if (v > b1v) { b2v = b1v; b2i = b1i; b1v = v; b1i = idx; }
        else if (v > b2v) { b2v = v; b2i = idx; }
    }
    threadgroup float sv[256 * 3];
    threadgroup uint  si[256 * 3];
    sv[tid*3u+0u] = b0v; si[tid*3u+0u] = b0i;
    sv[tid*3u+1u] = b1v; si[tid*3u+1u] = b1i;
    sv[tid*3u+2u] = b2v; si[tid*3u+2u] = b2i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t0v = -1e30f, t1v = -1e30f, t2v = -1e30f;
        uint  t0i = 0u,     t1i = 0u,     t2i = 0u;
        for (uint k = 0u; k < 256u * 3u; ++k) {
            float v = sv[k]; uint idx = si[k];
            if (v > t0v)      { t2v = t1v; t2i = t1i; t1v = t0v; t1i = t0i; t0v = v; t0i = idx; }
            else if (v > t1v) { t2v = t1v; t2i = t1i; t1v = v; t1i = idx; }
            else if (v > t2v) { t2v = v; t2i = idx; }
        }
        int id0 = (P.D != 0u) ? short_map[t0i] : int(t0i);
        int id1 = (P.D != 0u) ? short_map[t1i] : int(t1i);
        int id2 = (P.D != 0u) ? short_map[t2i] : int(t2i);
        float e0=1.f, e1=exp(t1v-t0v), e2=exp(t2v-t0v);
        if (P.temp>1.e-4f) {
            float b=exp((t1v-t0v)/P.temp),c=exp((t2v-t0v)/P.temp);
            float cut=(1.f+b+c)*P.top_p;
            float total=(cut<=1.f)?1.f:((cut<=1.f+b)?1.f+b:1.f+b+c);
            float x=total*P.u;
            if(x>1.f+b) {
                int old=id0;id0=id2;id2=id1;id1=old;
                e0=exp(t2v-t0v);e2=e1;e1=1.f;
            } else if(x>1.f) {
                int old=id0;id0=id1;id1=old;
                e0=e1;e1=1.f;
            }
        }
        argmax[P.step + 1u] = id0;
        uint off=16u+P.step*3u;
        argmax[off]=id1; argmax[off+1]=id2;
        float inv=1.f/(e0+e1+e2);
        conf_out[off]=e0*inv;conf_out[off+1]=e1*inv;conf_out[off+2]=e2*inv;
    }
}

kernel void compressor_r2_pool_alt_v15(
    device const float*  kv_raw     [[buffer(0)]],
    device const float*  gate_raw   [[buffer(1)]],
    device const bfloat* norm_w     [[buffer(2)]],
    device bfloat*       alt_latent [[buffer(3)]],
    constant uint2&      branch     [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint a   [[threadgroup_position_in_grid]]
) {
    uint d = tid;
    uint m1 = branch.x + a;
    uint parent_offset = (branch.y - 1u) * 512u;
    float k0 = kv_raw[parent_offset+d];
    float s0 = gate_raw[parent_offset+d];
    float k1 = kv_raw[ulong(m1) * 512u + d];
    float s1 = gate_raw[ulong(m1) * 512u + d];
    float mx = max(s0, s1);
    float w0 = exp(s0 - mx), w1 = exp(s1 - mx);
    float v  = float(bfloat((k0 * w0 + k1 * w1) / (w0 + w1)));

    float sq = simd_sum(v * v);
    threadgroup float sb[16];
    if ((tid & 31u) == 0u) sb[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint j = 0u; j < 16u; ++j) tot += sb[j];
        sb[0] = rsqrt(tot / 512.0f + 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    alt_latent[ulong(a) * 512u + d] = bfloat(v * sb[0] * float(norm_w[d]));
}

// Arrange each FP8 8 x 32 tile in the lane order of four 8x8 MMA inputs.
// Only the order of bytes changes. Scales and range are unchanged.
kernel void pack_fp8_mma(device const uchar* W [[buffer(0)]],
                         device uchar* V [[buffer(1)]],
                         constant uint& K [[buffer(2)]],
                         uint id [[thread_position_in_grid]]) {
    uint tid=id&31u;
    uint group=id>>5;
    uint rb=(group/(K>>5))*8;
    uint k=(group%(K>>5))*32;
    uint r=((tid/4u)&4u)+((tid/2u)%4u);
    uint c=((tid/4u)&2u)*2u+(tid%2)*2u;
    device const ushort* p=reinterpret_cast<device const ushort*>(W+(rb+r)*K+k+c);
    reinterpret_cast<device ushort4*>(V)[id]=ushort4(p[0],p[4],p[8],p[12]);
}
// One simdgroup handles eight output channels at a time. Divide the
// reduction across G simdgroups. Vary how many 8-channel tiles are live.
struct PackedParams {uint M,N,K,start;};
template <uint U, uint G, uint T, uint OP>
inline void dense_mma(device const bfloat* X,device const uchar* W,device const uchar* S,
    device bfloat* Y,constant PackedParams& P,device const float* freqs, uint tid, uint sg, uint tg, threadgroup float* partial) {
    const uint M=P.M;
    const uint xstride=OP==1?P.K*8u:P.K;
    const uint xbase=OP==1?(tg*8u*T/1024u)*P.K:0;
    const uint mr=((tid/4u)&4u)+((tid/2u)%4u);
    const uint mc=((tid/4u)&2u)*2u+(tid%2)*2u;
    const uint K=P.K;
    uint rb=tg*8*T;
    simdgroup_float8x8 acc[T][U];
    #pragma unroll
    for(uint t=0;t<T;t++)
        #pragma unroll
        for(uint u=0;u<U;u++)acc[t][u]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint k=sg*32u;k<K;k+=G*32u){
        // Preload 32 columns per simdgroup. Activation tile is transposed.
        half sc=half(decode_e8m0(S[(rb>>5)*(K>>5)+(k>>5)]));
        ushort4 raw[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            raw[t]=*reinterpret_cast<device const ushort4*>(W+(rb+t*8)*K+k*8+tid*8);
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_half8x8 x[U];
            #pragma unroll
            for(uint u=0;u<U;u++){
                // Row dimension of transposed X is K. Shuffle to the
                // simdgroup lane owning the second output column.
                uint xrow=mc+u*8u;
                device const bfloat* xp=X+xbase+xrow*xstride+k+j*8u+mr;
                half x0=xrow<M?half(*xp):0.h;
                half x1=xrow+1<M?half(xp[xstride]):0.h;
                x[u].thread_elements()[0]=x0;
                x[u].thread_elements()[1]=x1;
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                uint pair=raw[t][j];
                simdgroup_half8x8 w;
                w.thread_elements()[0]=FP8_LUT_H[pair&255u]*sc;
                w.thread_elements()[1]=FP8_LUT_H[(pair>>8)&255u]*sc;
                #pragma unroll
                for(uint u=0;u<U;u++)simdgroup_multiply_accumulate(acc[t][u],w,x[u],acc[t][u]);
            }
        }
    }
    #pragma unroll
    for(uint t=0;t<T;t++)
        #pragma unroll
        for(uint u=0;u<U;u++) {
            uint offset=((u*T+t)*G+sg)*64u+tid*2u;
            partial[offset]=acc[t][u].thread_elements()[0];
            partial[offset+1]=acc[t][u].thread_elements()[1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=sg;i<U*T;i+=G){
        uint off=i*G*64u+tid*2u;
        float2 sum(0.f);
        #pragma unroll
        for(uint g=0;g<G;g++)sum+=*reinterpret_cast<threadgroup float2*>(partial+off+g*64u);
        uint row=rb+(i%T)*8u+mr;
        uint col=(i/T)*8u+mc;
        if(OP==2 && (row&511u)>=448u){
            float2 peer=simd_shuffle_xor(sum,2u);
            uint offset=((row&511u)-448u)&~1u;
            device const float* base=freqs+ulong(P.start+col)*64u+offset;
            float sign=(row&1u)?1.f:-1.f;
            if(col<M)sum.x=sum.x*base[0]+sign*peer.x*base[1];
            if(col+1<M)sum.y=sum.y*base[64]+sign*peer.y*base[65];
        }
        if(col<M)Y[col*P.N+row]=bfloat(sum.x);
        if(col+1<M)Y[(col+1)*P.N+row]=bfloat(sum.y);
    }
}

kernel void packed_linear_1(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant PackedParams& P [[buffer(4)]],
    device const float* freqs [[buffer(5)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float tmp[1024];
    dense_mma<1,8,2,0>(X,W,S,Y,P,freqs,lane,sg,tg,tmp);
}

kernel void packed_linear_2(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant PackedParams& P [[buffer(4)]],
    device const float* freqs [[buffer(5)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float tmp[8192];
    dense_mma<2,16,4,0>(X,W,S,Y,P,freqs,lane,sg,tg,tmp);
}

kernel void packed_group_1(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant PackedParams& P [[buffer(4)]],
    device const float* freqs [[buffer(5)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float tmp[1024];
    dense_mma<1,8,2,1>(X,W,S,Y,P,freqs,lane,sg,tg,tmp);
}

kernel void packed_group_2(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant PackedParams& P [[buffer(4)]],
    device const float* freqs [[buffer(5)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float tmp[2048];
    dense_mma<2,8,2,1>(X,W,S,Y,P,freqs,lane,sg,tg,tmp);
}

kernel void packed_query_1(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant PackedParams& P [[buffer(4)]],
    device const float* freqs [[buffer(5)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float tmp[1024];
    dense_mma<1,8,2,2>(X,W,S,Y,P,freqs,lane,sg,tg,tmp);
}

kernel void packed_query_2(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant PackedParams& P [[buffer(4)]],
    device const float* freqs [[buffer(5)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float tmp[2048];
    dense_mma<2,4,4,2>(X,W,S,Y,P,freqs,lane,sg,tg,tmp);
}

template <uint M_STATIC>
inline void mapped_draft_impl(
    device const bfloat* X, device const bfloat* W, device float* Y,
    constant GemmParams& P, uint tid, uint sg, uint tg, device const int* ids
) {
    uint row = tg * 4u + sg;
    if (row >= P.N) return;
    const uint K = P.K;
    device const bfloat* wp = W + ulong(ids[row]) * K;
    float acc[M_STATIC];
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (uint k = tid * 8u; k < K; k += 256u) {
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        #pragma unroll
        for (uint m = 0; m < M_STATIC; ++m) {
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u));
            acc[m] += dot(x0, w0) + dot(x1, w1);
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_STATIC; ++m) {
        float s = simd_sum(acc[m]);
        if (tid == 0u) Y[ulong(m) * P.N + row] = s;
    }
}


kernel void mapped_draft_5(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],device const int* ids [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    mapped_draft_impl<5>(X,W,Y,P,tid,sg,tg,ids);
}

kernel void mapped_draft_7(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],device const int* ids [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    mapped_draft_impl<7>(X,W,Y,P,tid,sg,tg,ids);
}

kernel void mapped_draft_9(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],device const int* ids [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    mapped_draft_impl<9>(X,W,Y,P,tid,sg,tg,ids);
}

kernel void mapped_draft_11(device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],device const int* ids [[buffer(4)]],
    uint tid [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    mapped_draft_impl<11>(X,W,Y,P,tid,sg,tg,ids);
}

// BF16 weight groups with identical bits 14:11 permit the other twelve
// bits to be transposed into 12 bytes per 8 weights. Exceptions use the
// existing BF16 input. Neither path performs numerical conversion.
kernel void pack_head12(device const ushort4* W [[buffer(0)]],
                        device ushort4* main [[buffer(1)]],
                        device uchar4* side [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    ushort4 a=W[2*i], b=W[2*i+1];
    ushort4 q=(a&0x87ffu)|((b&0x0780u)<<4);
    bool out=any((((a^0x3800u)|(b^0x3800u))&0x7800u)!=0u);
    if (out || q.x==0xffffu) q.x=0xffffu;
    main[i]=q;
    side[i]=uchar4((b&0x7fu)|((b&0x8000u)>>8));
}
inline void unpack_head12(device const bfloat* W,device const ushort4* main,device const uchar4* side,
                           uint index,thread float4& v0,thread float4& v1) {
    ushort4 q=main[index];
    ushort4 s=ushort4(side[index]);
    ushort4 a=(q&0x87ffu)|0x3800u;
    ushort4 b=((q>>4)&0x0780u)|0x3800u|(s&127u)|((s&128u)<<8);
    if (q.x==0xffffu) {
        device const ushort4* raw=reinterpret_cast<device const ushort4*>(W)+2u*index;
        a=raw[0]; b=raw[1];
    }
    v0=float4(as_type<bfloat4>(a)); v1=float4(as_type<bfloat4>(b));
}
template<uint BS,uint G>
inline void project12(device const bfloat* X,device const bfloat* W,device float* Y,constant GemmParams& P,
                      device const ushort4* main,device const uchar4* side,uint lane,uint sg,uint tg) {
    uint row=tg*G+sg;
    if(row>=P.N)return;
    const uint K=5120u;
    float acc[BS];
    #pragma unroll
    for(uint m=0;m<BS;++m)acc[m]=0.f;
    for(uint k=lane*8u;k<K;k+=256u){
        float4 w0,w1;
        unpack_head12(W,main,side,(row*K+k)>>3,w0,w1);
        #pragma unroll
        for(uint m=0;m<BS;++m){
            device const bfloat4* r=reinterpret_cast<device const bfloat4*>(X+m*K+k);
            acc[m]+=dot(float4(r[0]),w0)+dot(float4(r[1]),w1);
        }
    }
    #pragma unroll
    for(uint m=0;m<BS;++m) {
        float y=simd_sum(acc[m]);
        if(lane==0u)Y[m*P.N+row]=y;
    }
}

kernel void head12_m1_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<1,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m2_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<2,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m3_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<3,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m4_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<4,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m5_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<5,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m6_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<6,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m7_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<7,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m8_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<8,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m9_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<9,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m10_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<10,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m11_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<11,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void head12_m12_g4(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        project12<12,4>(X,W,Y,P,main,side,lane,sg,tg);
}

// Select the actual highest 512 scores. Resolve equal scores in favor of
// earlier positions and emit positions in ascending order for reproducible
// attention reductions. Each histogram pass fixes more bits of the cutoff.
kernel void exact_index_select(
    device const float* scores [[buffer(0)]],device int* indices [[buffer(1)]],
    constant IndexerParams& P [[buffer(2)]],
    device const RowDesc* rows [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint m [[threadgroup_position_in_grid]]
) {
    uint start_pos=P.start_pos, comp_len=P.comp_len, topk=P.topk;
    uint score_stride=P.score_stride?P.score_stride:comp_len;
    uint topk_stride=P.topk_stride?P.topk_stride:topk;
    uint pos=m;
    if(P.use_rows){
        RowDesc R=rows[m];
        start_pos=R.lane_start;
        comp_len=(R.lane_start+R.lane_rows)/P.ratio;
        topk=min(P.topk,comp_len);
        score_stride=P.score_stride?P.score_stride:comp_len;
        topk_stride=P.topk_stride?P.topk_stride:topk;
        pos=R.pos;
    } else {
        const uint depth=(P.trunk_len && m>=P.trunk_len)?P.leaf_depth:m;
        pos=start_pos+depth;
    }
    const uint n=min((pos+1u)/P.ratio,comp_len), k=topk;
    device int* out=indices+ulong(m)*topk_stride;
    if(n<=k) {
        for(uint i=tid;i<k;i+=256u)out[i]=i<n?int(i):-1;
        return;
    }
    device const float* row=scores+ulong(m)*score_stride;
    threadgroup atomic_uint hist[2048];
    threadgroup uint2 block[8];
    threadgroup uint2 chosen;
    uint mask=0u,prefix=0u,remaining=k;
    #pragma unroll
    for(uint pass=0;pass<3;pass++) {
        const uint shift=pass==0?21u:(pass==1?10u:0u);
        const uint bucket_mask=pass==2?1023u:2047u;
        for(uint i=tid;i<2048;i+=256u)
            atomic_store_explicit(&hist[i],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<n;i+=256u) {
            uint key=float_to_sortable_v6(row[i]);
            if((key&mask)==prefix)
                atomic_fetch_add_explicit(&hist[(key>>shift)&bucket_mask],1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint counts[8],sum=0;
        #pragma unroll
        for(uint j=0;j<8;j++) {
            counts[j]=atomic_load_explicit(&hist[2047u-tid*8u-j],memory_order_relaxed);
            sum+=counts[j];
        }
        uint before=simd_prefix_exclusive_sum(sum);
        if(lane==31u)block[sg].x=before+sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint g=0;g<sg;g++)before+=block[g].x;
        if(before<remaining && before+sum>=remaining) {
            #pragma unroll
            for(uint j=0;j<8;++j) {
                if(before<remaining && before+counts[j]>=remaining)
                    chosen=uint2(2047u-tid*8u-j,remaining-before);
                before+=counts[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix|=chosen.x<<shift;
        mask|=bucket_mask<<shift;
        remaining=chosen.y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Deterministic parallel compaction over contiguous portions of the row.
    const uint span=(n+255u)/256u,start=span*tid,end=min(n,start+span);
    uint above=0,equal=0;
    for(uint i=start;i<end;++i) {
        uint key=float_to_sortable_v6(row[i]);
        above+=uint(key>prefix);equal+=uint(key==prefix);
    }
    uint ab=simd_prefix_exclusive_sum(above),eq=simd_prefix_exclusive_sum(equal);
    if(lane==31u)block[sg]=uint2(ab+above,eq+equal);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint g=0;g<sg;g++){ab+=block[g].x;eq+=block[g].y;}
    uint write=ab+min(eq,remaining);
    for(uint i=start;i<end;++i) {
        uint key=float_to_sortable_v6(row[i]);
        bool retain=key>prefix || (key==prefix && eq<remaining);
        eq+=uint(key==prefix);
        if(retain && write<k)out[write++]=int(i);
    }
}

// One SIMD group per row. A 12-bit expert membership set replaces
// sequential lookups over up to 72 pairs. Preserve first-use order,
// the unmodified gate coefficients and the order of rows per expert.
kernel void route_compact(
    device const float* scores [[buffer(0)]], device const float* bias [[buffer(1)]],
    device DedupExp* dedup [[buffer(2)]],device uint* w13 [[buffer(3)]],device uint* w2 [[buffer(4)]],
    constant MoeGateParams& P [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
    uint row [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint seen[384];
    threadgroup uint slot[384],exps[72],leaders[12];
    threadgroup float weights[72];
    for(uint i=tid;i<P.E;i+=P.M*32u)atomic_store_explicit(&seen[i],0u,memory_order_relaxed);
    float reg[12],prob[6],denom=1.e-20f;
    uint best[6];
    device const float* sc=scores+row*P.E;
    #pragma unroll
    for(uint j=0;j<12;j++) {
        uint e=lane+32u*j;
        reg[j]=e<P.E?sc[e]+bias[e]:-1.e30f;
    }
    for(uint k=0;k<P.topk;k++) {
        uint which=0;float val=reg[0];
        #pragma unroll
        for(uint j=1;j<12;j++)if(reg[j]>val){val=reg[j];which=j;}
        float high=simd_max(val);
        uint idx=lane+which*32u;
        uint win=simd_min(val==high?idx:0xffffffffu);
        best[k]=win;
        prob[k]=sc[win];denom+=prob[k];
        #pragma unroll
        for(uint j=0;j<12;j++)if(lane+j*32u==win)reg[j]=-1.e30f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane<P.topk){
        uint e=best[lane],i=row*P.topk+lane;
        exps[i]=e;weights[i]=(prob[lane]/denom)*P.route_scale;
        atomic_fetch_or_explicit(&seen[e],1u<<row,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pairs=P.M*P.topk;
    uint e=tid<pairs?exps[tid]:0u,m=tid/P.topk;
    uint mask=tid<pairs?atomic_load_explicit(&seen[e],memory_order_relaxed):0u;
    uint rank=popcount(mask&((1u<<min(m,31u))-1u));
    uint leader=uint(tid<pairs && !rank);
    uint pos=simd_prefix_exclusive_sum(leader);
    if(lane==31u)leaders[row]=pos+leader;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(leader) {
        for(uint j=0;j<row;j++)pos+=leaders[j];
        slot[e]=pos;
        dedup[pos].exp_id=e;
        dedup[pos].count=popcount(mask);
    }
    if(tid==0){
        uint count=0;
        for(uint j=0;j<(pairs+31u)/32u;j++)count+=leaders[j];
        w13[0]=1152u;w13[1]=count;w13[2]=1u;
        w2[0]=P.wide_w2?1280u:2560u;w2[1]=count;w2[2]=1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<pairs){
        uint q=slot[e];
        dedup[q].tok[rank]=m;dedup[q].pair_id[rank]=tid;dedup[q].w[rank]=weights[tid];
    }
}

kernel void activation_signature(device const uint* x [[buffer(0)]],device uint* sums [[buffer(1)]],
                                 constant uint& n [[buffer(2)]],uint tid [[thread_position_in_grid]]) {
    uint acc=0;
    for(uint i=tid;i<n;i+=65536u){
        uint v=x[i]^(i*0x9747b28cu);
        v^=v>>16;v*=0x85ebca6bu;v^=v>>13;
        acc+=v;
    }
    uint a=simd_sum(acc);
    if((tid&31u)==0u)sums[tid/32u]=a;
}

kernel void stable_moe_build_buckets_and_tiles_v8(
    device const uint*  pair_tok   [[buffer(0)]],
    device const uint*  pair_exp   [[buffer(1)]],
    device const float* pair_w     [[buffer(2)]],
    device uint*        sorted_tok [[buffer(3)]],
    device float*       sorted_w   [[buffer(4)]],
    device uint*        pair_to_s  [[buffer(5)]],
    device MoeTile*     tiles16    [[buffer(6)]],
    device MoeTile*     tiles32    [[buffer(7)]],
    device uint*        ind_w13    [[buffer(8)]],
    device uint*        ind_w2     [[buffer(9)]],
    constant MoeParams& P          [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384], cursors[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) atomic_fetch_add_explicit(&counts[pair_exp[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, nt16 = 0u, nt32 = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 16u) tiles16[nt16++] = MoeTile{e, acc + off, min(16u, c - off), 0u};
            for (uint off = 0u; off < c; off += 32u) tiles32[nt32++] = MoeTile{e, acc + off, min(32u, c - off), 0u};
            acc += c;
        }
        ind_w13[0] = (2304u + 63u) / 64u; ind_w13[1] = nt16; ind_w13[2] = 1u;
        ind_w2[0]  = (5120u + 63u) / 64u; ind_w2[1]  = nt32; ind_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scatter in ascending pair order so a given token always uses the
    // same matrix tile even when SIMD groups finish in different orders.
    threadgroup atomic_uint bitmap[8*384];
    for(uint start=0;start<P.num_pairs;start+=256u) {
        uint p=start+tid;
        bool valid=p<P.num_pairs;
        uint e=valid?pair_exp[p]:0u;
        uint warp=tid>>5,lane=tid&31u;
        for(uint i=tid;i<8u*384u;i+=256u)atomic_store_explicit(&bitmap[i],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(valid)atomic_fetch_or_explicit(&bitmap[warp*384u+e],1u<<lane,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix=0,sum=0;
        if(valid){
            #pragma unroll
            for(uint j=0;j<8u;j++){
                uint bits=atomic_load_explicit(&bitmap[j*384+e],memory_order_relaxed);
                sum+=popcount(bits);
                if(j<warp)prefix+=popcount(bits);
                if(j==warp)prefix+=popcount(bits&((1u<<lane)-1u));
            }
            uint target=atomic_load_explicit(&cursors[e],memory_order_relaxed)+prefix;
            sorted_tok[target]=pair_tok[p];
            sorted_w[target]=pair_w[p];
            pair_to_s[p]=target;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(valid && prefix==0u)atomic_fetch_add_explicit(&cursors[e],sum,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void stable_moe_build_buckets_and_tiles_v13(
    device const uint*  pair_tok   [[buffer(0)]],
    device const uint*  pair_exp   [[buffer(1)]],
    device const float* pair_w     [[buffer(2)]],
    device uint*        sorted_tok [[buffer(3)]],
    device float*       sorted_w   [[buffer(4)]],
    device uint*        pair_to_s  [[buffer(5)]],
    device MoeTile*     tiles16    [[buffer(6)]],
    device MoeTile*     tiles32    [[buffer(7)]],
    device uint*        ind_w13    [[buffer(8)]], // [0..2]=w13_32, [3..5]=w13_16
    device uint*        ind_w2     [[buffer(9)]], // [0..2]=w2_32 (covers ALL tiles!)
    constant MoeParams& P          [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384], cursors[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) atomic_fetch_add_explicit(&counts[pair_exp[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, nt32 = 0u, nt16 = 0u;
        for (uint e = 0u; e < 384u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            uint off = 0u;
            while (off + 32u <= c) { tiles32[nt32++] = MoeTile{e, acc + off, 32u, 0u}; off += 32u; }
            uint rem = c - off;
            if (rem > 16u)      { tiles32[nt32++] = MoeTile{e, acc + off, rem, 0u}; }
            else if (rem > 0u)  { tiles16[nt16++] = MoeTile{e, acc + off, rem, 0u}; }
            acc += c;
        }
        // Append the 1..16 remainder tiles right after nt32 in tiles32 so W2_32 covers ALL pairs in 1 dispatch!
        for (uint k = 0u; k < nt16; ++k) tiles32[nt32 + k] = tiles16[k];
        ind_w13[0] = (2304u + 63u) / 64u; ind_w13[1] = nt32;        ind_w13[2] = 1u;
        ind_w13[3] = (2304u + 63u) / 64u; ind_w13[4] = nt16;        ind_w13[5] = 1u;
        ind_w2[0]  = (5120u + 63u) / 64u; ind_w2[1]  = nt32 + nt16; ind_w2[2]  = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scatter in ascending pair order so a given token always uses the
    // same matrix tile even when SIMD groups finish in different orders.
    threadgroup atomic_uint bitmap[8*384];
    for(uint start=0;start<P.num_pairs;start+=256u) {
        uint p=start+tid;
        bool valid=p<P.num_pairs;
        uint e=valid?pair_exp[p]:0u;
        uint warp=tid>>5,lane=tid&31u;
        for(uint i=tid;i<8u*384u;i+=256u)atomic_store_explicit(&bitmap[i],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(valid)atomic_fetch_or_explicit(&bitmap[warp*384u+e],1u<<lane,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix=0,sum=0;
        if(valid){
            #pragma unroll
            for(uint j=0;j<8u;j++){
                uint bits=atomic_load_explicit(&bitmap[j*384+e],memory_order_relaxed);
                sum+=popcount(bits);
                if(j<warp)prefix+=popcount(bits);
                if(j==warp)prefix+=popcount(bits&((1u<<lane)-1u));
            }
            uint target=atomic_load_explicit(&cursors[e],memory_order_relaxed)+prefix;
            sorted_tok[target]=pair_tok[p];
            sorted_w[target]=pair_w[p];
            pair_to_s[p]=target;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(valid && prefix==0u)atomic_fetch_add_explicit(&cursors[e],sum,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void reduce_top3_parallel(
    device const float* tg_vals   [[buffer(0)]],
    device const uint*  tg_idxs   [[buffer(1)]],
    device const int*   short_map [[buffer(2)]],
    device int*         argmax    [[buffer(3)]],
    device float*       conf_out  [[buffer(4)]],
    constant MarkovStepParams& P  [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    float b0v = -1e30f, b1v = -1e30f, b2v = -1e30f;
    uint  b0i = 0u,     b1i = 0u,     b2i = 0u;
    for (uint i = tid; i < P.V; i += 256u) {
        float v = tg_vals[i]; uint idx = tg_idxs[i];
        if (v > b0v)      { b2v = b1v; b2i = b1i; b1v = b0v; b1i = b0i; b0v = v; b0i = idx; }
        else if (v > b1v) { b2v = b1v; b2i = b1i; b1v = v; b1i = idx; }
        else if (v > b2v) { b2v = v; b2i = idx; }
    }

    // Exact tie precedence of the original thread-major partial reduction.
    uint lane=tid&31u;
    uint sg=tid>>5;
    threadgroup float sv[24];
    threadgroup uint si[24];
    for(uint k=0;k<3;k++){
        float m=simd_max(b0v);
        uint hit=simd_min(m==b0v?lane:32u);
        if(lane==hit) {
            sv[sg*3+k]=m;si[sg*3+k]=b0i;
            b0v=b1v;b0i=b1i;b1v=b2v;b1i=b2i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg!=0)return;
    float v=lane<24u?sv[lane]:-3.e30f;
    float t0v=simd_max(v);
    uint j0=simd_min(v==t0v?lane:32u);
    v=lane==j0?-3.e30f:v;
    float t1v=simd_max(v);
    uint j1=simd_min(v==t1v?lane:32u);
    v=lane==j1?-3.e30f:v;
    float t2v=simd_max(v);
    uint j2=simd_min(v==t2v?lane:32u);
    if(tid==0u) {
        uint t0i=si[j0],t1i=si[j1],t2i=si[j2];
        int id0 = (P.D != 0u) ? short_map[t0i] : int(t0i);
        int id1 = (P.D != 0u) ? short_map[t1i] : int(t1i);
        int id2 = (P.D != 0u) ? short_map[t2i] : int(t2i);
        float e0=1.f, e1=exp(t1v-t0v), e2=exp(t2v-t0v);
        if (P.temp>1.e-4f) {
            float b=exp((t1v-t0v)/P.temp),c=exp((t2v-t0v)/P.temp);
            float cut=(1.f+b+c)*P.top_p;
            float total=(cut<=1.f)?1.f:((cut<=1.f+b)?1.f+b:1.f+b+c);
            float x=total*P.u;
            if(x>1.f+b) {
                int old=id0;id0=id2;id2=id1;id1=old;
                e0=exp(t2v-t0v);e2=e1;e1=1.f;
            } else if(x>1.f) {
                int old=id0;id0=id1;id1=old;
                e0=e1;e1=1.f;
            }
        }
        argmax[P.step + 1u] = id0;
        uint off=16u+P.step*3u;
        argmax[off]=id1; argmax[off+1]=id2;
        float inv=1.f/(e0+e1+e2);
        conf_out[off]=e0*inv;conf_out[off+1]=e1*inv;conf_out[off+2]=e2*inv;
    }
}

// Tile over heads and over selected keys. Input KV values are BF16, and
// all score, probability and weighted value computations use FP32.
inline device const bfloat* tile_kv(constant AttnParams& P, uint m, uint ki,
                device const bfloat* win,device const bfloat* kv,device const int* index,
                device const bfloat* alt) {
    bool leaf=P.trunk_len!=0 && m>=P.trunk_len;
    uint pos=P.start_pos+(leaf?P.leaf_depth:m);
    uint cnt=min(pos+1u,128u);
    if(ki<128u) {
        if(ki>=cnt)return nullptr;
        uint slot=(leaf && ki+1u==cnt) ? P.start_pos+m : (pos+1u-cnt+ki);
        return win+(slot&255u)*512u;
    }
    uint j=ki-128u;
    int z=j<P.topk_comp?index[m*P.topk_comp+j]:-1;
    if(z<0)return nullptr;
    if(leaf && uint(z)==P.alt_comp_pos)return alt+(m-P.trunk_len)*512u;
    return kv+ulong(z)*512u;
}
template<uint R,uint H>
inline void tile_query(device const bfloat* Q,device const bfloat* win,device const bfloat* kv,
                       device const int* idx,device const bfloat* alt,device float* S,
                       constant AttnParams& P,uint l,uint3 g){
    uint m=g.z,base=g.x*R*8u,h=g.y*H*8u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 scores[R][H];
    device const bfloat* row[R];
    #pragma unroll
    for(uint i=0;i<R;i++){
        row[i]=tile_kv(P,m,base+8u*i+r,win,kv,idx,alt);
        #pragma unroll
        for(uint j=0;j<H;j++)scores[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    #pragma clang loop unroll_count(16)
    for(uint d=0;d<512u;d+=8u){
        simdgroup_matrix<bfloat,8,8> q[H];
        #pragma unroll
        for(uint j=0;j<H;j++){
            device const bfloat* qp=Q+((m*64u+h+j*8u+c)*512u+d+r);
            q[j].thread_elements()[0]=qp[0];
            q[j].thread_elements()[1]=qp[512];
        }
        #pragma unroll
        for(uint i=0;i<R;i++){
            simdgroup_matrix<bfloat,8,8> k;
            bfloat2 v=*(device const bfloat2*)((row[i]?row[i]:win)+d+c);
            k.thread_elements()[0]=v.x;
            k.thread_elements()[1]=v.y;
            #pragma unroll
            for(uint j=0;j<H;j++)simdgroup_multiply_accumulate(scores[i][j],k,q[j],scores[i][j]);
        }
    }
    #pragma unroll
    for(uint i=0;i<R;i++){
        uint key=base+8u*i+r;
        #pragma unroll
        for(uint j=0;j<H;j++){
            device float* p=S+(m*64u+h+8u*j+c)*640u+key;
            p[0]=row[i]?scores[i][j].thread_elements()[0]*P.scale:-1.e30f;
            p[640]=row[i]?scores[i][j].thread_elements()[1]*P.scale:-1.e30f;
        }
    }
}

kernel void tile_softmax(device float* S [[buffer(0)]],device const float* sink [[buffer(1)]],
                    constant AttnParams& P [[buffer(2)]],
                    uint lane [[thread_index_in_simdgroup]], uint2 g [[threadgroup_position_in_grid]]){
    device float4* p=(device float4*)(S+(g.y*64u+g.x)*640u);
    uint count=(P.topk_comp+128u+31u)&~31u;
    float4 a[5];float v=sink[g.x];
    #pragma unroll
    for(uint j=0;j<5;j++){
        uint i=j*32u+lane;
        a[j]=(i*4u<count)?p[i]:float4(-1.e30f);
        v=max(v,max(max(a[j].x,a[j].y),max(a[j].z,a[j].w)));
    }
    v=simd_max(v);float sum=0;
    #pragma unroll
    for(uint j=0;j<5;j++){
        a[j]=exp(a[j]-v);
        sum+=dot(a[j],float4(1.f));
    }
    float norm=1.f/(simd_sum(sum)+exp(sink[g.x]-v));
    #pragma unroll
    for(uint j=0;j<5;j++){
        uint i=j*32u+lane;
        if(i*4u<count)p[i]=a[j]*norm;
    }
}
template<uint H,uint D,uint G>
inline void tile_value(device const float* S,device const bfloat* win,device const bfloat* kv,
                        device const int* idx,device const bfloat* alt,device const float* freqs,
                        device bfloat* O,constant AttnParams& P,uint l,uint3 g,uint sg,threadgroup float2* partial){
    uint m=g.z,base=g.x*D*8u,h=g.y*H*8u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 acc[H][D];
    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++)acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    uint N=(P.topk_comp+128u+31u)&~31u;
    #pragma clang loop unroll_count(4)
    for(uint k=8u*sg;k<N;k+=8u*G){
        device const bfloat* kp=tile_kv(P,m,k+r,win,kv,idx,alt);
        simdgroup_float8x8 v[D];
        #pragma unroll
        for(uint j=0;j<D;j++){
            bfloat2 x=*(device const bfloat2*)((kp?kp:win)+base+j*8u+c);
            v[j].thread_elements()[0]=float(x.x);
            v[j].thread_elements()[1]=float(x.y);
        }
        #pragma unroll
        for(uint i=0;i<H;i++){
            simdgroup_float8x8 p;
            float2 y=*(device const float2*)(S+((m*64u+h+i*8u+r)*640u+k+c));
            p.thread_elements()[0]=y.x;
            p.thread_elements()[1]=y.y;
            #pragma unroll
            for(uint j=0;j<D;j++)simdgroup_multiply_accumulate(acc[i][j],p,v[j],acc[i][j]);
        }
    }

    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++){
            uint off=((i*D+j)*G+sg)*32u+l;
            partial[off]=float2(acc[i][j].thread_elements()[0],acc[i][j].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos=P.start_pos+(P.trunk_len!=0 && m>=P.trunk_len?P.leaf_depth:m);
    for(uint pair=sg;pair<H*D;pair+=G){
        uint i=pair/D,j=pair%D;
        uint d=base+j*8u+c;
        float2 v(0.f);
        #pragma unroll
        for(uint a=0;a<G;a++)v+=partial[(pair*G+a)*32u+l];
        float2 rot=d>=448u?*(device const float2*)(freqs+pos*64u+d-448u):float2(1,0);
        float2 z=float2(v.x*rot.x+v.y*rot.y,v.y*rot.x-v.x*rot.y);
        *(device bfloat2*)(O+(m*64u+h+8u*i+r)*512u+d)=bfloat2(z);
    }
}


kernel void qa_2_1(device const bfloat* Q [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device float* S [[buffer(5)]],constant AttnParams& P [[buffer(6)]],uint l [[thread_index_in_simdgroup]],uint3 g [[threadgroup_position_in_grid]]){
    if(g.x*16u<((P.topk_comp+128u+31u)&~31u))tile_query<2,1>(Q,win,kv,idx,alt,S,P,l,g);
}





kernel void va_4_2(device const float* S [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device const float* freqs [[buffer(5)]],device bfloat* O [[buffer(6)]],constant AttnParams& P [[buffer(7)]],uint l [[thread_index_in_simdgroup]],uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float2 part[2048];
    tile_value<4,2,8>(S,win,kv,idx,alt,freqs,O,P,l,g,sg,part);
}


template<uint M,uint R,bool pre>
inline void query_and_kv(device const bfloat* x,device const uchar* W,device const uchar* S,
                         device bfloat* out,uint N,uint l,uint rb){
    constexpr uint K=5120;
    float a[R][M];
    #pragma unroll
    for(uint r=0;r<R;r++)
        #pragma unroll
        for(uint i=0;i<M;i++)a[r][i]=0.f;
    for(uint k=l*8u;k<K;k+=256u){
        float sc=decode_e8m0(S[(rb/32u)*(K/32u)+k/32u]);
        half4 xl[M],xh[M],wa[R],wb[R];
        if(pre){
            #pragma unroll
            for(uint i=0;i<M;i++){
                device const bfloat4* xp=(device const bfloat4*)(x+i*K+k);
                xl[i]=half4(float4(xp[0])*sc);
                xh[i]=half4(float4(xp[1])*sc);
            }
            #pragma unroll
            for(uint r=0;r<R;r++){
                uint2 v=*(device const uint2*)(W+(rb+r)*K+k);
                half4 lo=lut_h4_v7(v.x),hi=lut_h4_v7(v.y);
                #pragma unroll
                for(uint i=0;i<M;i++)a[r][i]+=float(dot(xl[i],lo)+dot(xh[i],hi));
            }
        }else{
            #pragma unroll
            for(uint r=0;r<R;r++){
                uint2 v=*(device const uint2*)(W+(rb+r)*K+k);
                wa[r]=lut_h4_v7(v.x);wb[r]=lut_h4_v7(v.y);
            }
            #pragma unroll
            for(uint i=0;i<M;i++){
                device const bfloat4* xp=(device const bfloat4*)(x+i*K+k);
                half4 lo=half4(float4(xp[0])*sc),hi=half4(float4(xp[1])*sc);
                #pragma unroll
                for(uint r=0;r<R;r++)a[r][i]+=float(dot(lo,wa[r])+dot(hi,wb[r]));
            }
        }
    }
    #pragma unroll
    for(uint i=0;i<M;i++)
        #pragma unroll
        for(uint r=0;r<R;r++){
            float v=simd_sum(a[r][i]);
            if(l==0)out[i*N+rb+r]=bfloat(v);
        }
}

kernel void qk_1_1_1(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*1u;bool query=rb<1280u;
    query_and_kv<1,1,true>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_2_1_1(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*1u;bool query=rb<1280u;
    query_and_kv<2,1,true>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_3_2_0(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*2u;bool query=rb<1280u;
    query_and_kv<3,2,false>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_4_2_1(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*2u;bool query=rb<1280u;
    query_and_kv<4,2,true>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_5_2_1(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*2u;bool query=rb<1280u;
    query_and_kv<5,2,true>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_6_2_1(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*2u;bool query=rb<1280u;
    query_and_kv<6,2,true>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_7_2_1(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*2u;bool query=rb<1280u;
    query_and_kv<7,2,true>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_8_2_1(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*2u;bool query=rb<1280u;
    query_and_kv<8,2,true>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_9_2_0(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*2u;bool query=rb<1280u;
    query_and_kv<9,2,false>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_10_1_0(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*1u;bool query=rb<1280u;
    query_and_kv<10,1,false>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_11_1_1(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*1u;bool query=rb<1280u;
    query_and_kv<11,1,true>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

kernel void qk_12_1_0(device const bfloat* x [[buffer(0)]],device const uchar* wq [[buffer(1)]],device const uchar* sq [[buffer(2)]],
                 device const uchar* wk [[buffer(3)]],device const uchar* sk [[buffer(4)]],device bfloat* q [[buffer(5)]],device bfloat* k [[buffer(6)]],
                 uint l [[thread_index_in_simdgroup]],uint tg [[threadgroup_position_in_grid]]){
    uint rb=tg*1u;bool query=rb<1280u;
    query_and_kv<12,1,false>(x,query?wq:wk,query?sq:sk,query?q:k,
                  query?1280u:512u,l,query?rb:rb-1280u);
}

// Shared-expert gate and up use the same input. Apply the original
// 32x32 block scales to FP8 weights, then accumulate each tile in float.
template<uint U,uint G,uint T>
inline void sh13_mma(device const bfloat* X,
                     device const uchar* W1,device const uchar* S1,
                     device const uchar* W3,device const uchar* S3,
                     device bfloat* Y,constant MoeParams& p,
                     uint l,uint sg,uint tg,threadgroup float2* partial) {
    constexpr uint K=5120;
    const uint mr=((l/4u)&4u)+((l/2u)%4u);
    const uint mc=((l/4u)&2u)*2u+(l%2)*2u;
    const uint rb=tg*8*T;
    simdgroup_float8x8 a[T][U],b[T][U];
    #pragma unroll
    for(uint t=0;t<T;t++)
        #pragma unroll
        for(uint u=0;u<U;u++){
            a[t][u]=make_filled_simdgroup_matrix<float,8,8>(0.f);
            b[t][u]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        }
    for(uint k=sg*32u;k<K;k+=G*32u){
        const uint so=(rb>>5u)*(K>>5u)+(k>>5u);
        half s1=half(decode_e8m0(S1[so])),s3=half(decode_e8m0(S3[so]));
        ushort4 gate[T],up[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint off=(rb+t*8)*K+k*8+l*8;
            gate[t]=*reinterpret_cast<device const ushort4*>(W1+off);
            up[t]=*reinterpret_cast<device const ushort4*>(W3+off);
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_half8x8 x[U];
            #pragma unroll
            for(uint u=0;u<U;u++){
                const uint row=mc+u*8u,col=k+j*8u+mr;
                x[u].thread_elements()[0]=row<p.M?half(X[row*K+col]):0.h;
                x[u].thread_elements()[1]=row+1<p.M?half(X[(row+1)*K+col]):0.h;
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                simdgroup_half8x8 wg,wu;
                uint v=gate[t][j],w=up[t][j];
                wg.thread_elements()[0]=FP8_LUT_H[v&255u]*s1;
                wg.thread_elements()[1]=FP8_LUT_H[v>>8u]*s1;
                wu.thread_elements()[0]=FP8_LUT_H[w&255u]*s3;
                wu.thread_elements()[1]=FP8_LUT_H[w>>8u]*s3;
                #pragma unroll
                for(uint u=0;u<U;u++){
                    simdgroup_multiply_accumulate(a[t][u],wg,x[u],a[t][u]);
                    simdgroup_multiply_accumulate(b[t][u],wu,x[u],b[t][u]);
                }
            }
        }
    }
    #pragma unroll
    for(uint t=0;t<T;t++)
        #pragma unroll
        for(uint u=0;u<U;u++){
            uint idx=((u*T+t)*G+sg)*64u+l*2u;
            partial[idx]=float2(a[t][u].thread_elements()[0],b[t][u].thread_elements()[0]);
            partial[idx+1]=float2(a[t][u].thread_elements()[1],b[t][u].thread_elements()[1]);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=sg;i<U*T*2u;i+=G){
        uint idx=((i>>1)*G)*64u+l*2u+(i&1u);
        float2 c=float2(0.f);
        #pragma unroll
        for(uint j=0;j<G;j++)c+=partial[idx+j*64u];
        uint r=rb+((i>>1)%T)*8u+mr, m=(i/(T*2u))*8u+mc+(i&1u);
        float z=min(c.x,10.f);
        if(m<p.M)Y[m*2304u+r]=bfloat((z/(1.f+exp(-z)))*clamp(c.y,-10.f,10.f));
    }
}

kernel void sh_mma_1_16_2(device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],constant MoeParams& p [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]){
    threadgroup float2 partial[2048];
    sh13_mma<1,16,2>(X,W1,S1,W3,S3,Y,p,l,sg,tg,partial);
}

kernel void sh_mma_2_16_2(device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],constant MoeParams& p [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]){
    threadgroup float2 partial[4096];
    sh13_mma<2,16,2>(X,W1,S1,W3,S3,Y,p,l,sg,tg,partial);
}

kernel void sh_mma_2_8_1(device const bfloat* X [[buffer(0)]],
    device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
    device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],constant MoeParams& p [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]){
    threadgroup float2 partial[1024];
    sh13_mma<2,8,1>(X,W1,S1,W3,S3,Y,p,l,sg,tg,partial);
}


kernel void rs_fused_k3(
    device const bfloat* pair_out   [[buffer(0)]], // [M * topk, 5120]
    device const bfloat* shared_y   [[buffer(1)]], // [M, 5120]
    device const bfloat* residual   [[buffer(2)]], // [M, 4, 5120]
    device const float*  post_mix   [[buffer(3)]], // [M, 4]
    device const float*  comb_mix   [[buffer(4)]], // [M, 4, 4]
    device const float*  next_pre   [[buffer(5)]], // [M, 4]
    device const bfloat* next_nw    [[buffer(6)]], // [5120]
    device bfloat*       out_h      [[buffer(7)]], // [M, 4, 5120]
    device float*        out_invrms [[buffer(8)]], // [M]
    device bfloat*       out_x      [[buffer(9)]], // [M, 5120]
    constant MoeHcFusedParams& P    [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D; // 5120
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    ulong hbase = ulong(m) * 4u * D;
    device const bfloat* sh_p = shared_y + ulong(m) * D;
    device const bfloat* pr_b = pair_out + ulong(m * P.topk) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    float4 x_cache[5];
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 s = float4(*reinterpret_cast<device const bfloat4*>(sh_p + d));
        for (uint k = 0u; k < 3u; ++k)
            s += float4(*reinterpret_cast<device const bfloat4*>(pr_b + ulong(k) * D + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);
        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        x_cache[it] = xv;
        sum_sq_x += dot(xv, xv);
    }

    threadgroup float sh_h[8], sh_x[8];
    float sgh = simd_sum(sum_sq_h), sgx = simd_sum(sum_sq_x);
    if ((tid & 31u) == 0u) { sh_h[tid >> 5] = sgh; sh_x[tid >> 5] = sgx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) { th += sh_h[i]; tx += sh_x[i]; }
        out_invrms[m] = rsqrt(th / float(4u * D) + P.eps);
        sh_x[0] = rsqrt(tx / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = sh_x[0];
    device bfloat* xp = out_x + ulong(m) * D;
    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 nw = float4(*reinterpret_cast<device const bfloat4*>(next_nw + d));
        *reinterpret_cast<device bfloat4*>(xp + d) = bfloat4(nw * (x_cache[it] * inv_x));
    }
}

kernel void rs_fused_k6(
    device const bfloat* pair_out   [[buffer(0)]], // [M * topk, 5120]
    device const bfloat* shared_y   [[buffer(1)]], // [M, 5120]
    device const bfloat* residual   [[buffer(2)]], // [M, 4, 5120]
    device const float*  post_mix   [[buffer(3)]], // [M, 4]
    device const float*  comb_mix   [[buffer(4)]], // [M, 4, 4]
    device const float*  next_pre   [[buffer(5)]], // [M, 4]
    device const bfloat* next_nw    [[buffer(6)]], // [5120]
    device bfloat*       out_h      [[buffer(7)]], // [M, 4, 5120]
    device float*        out_invrms [[buffer(8)]], // [M]
    device bfloat*       out_x      [[buffer(9)]], // [M, 5120]
    constant MoeHcFusedParams& P    [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D; // 5120
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    ulong hbase = ulong(m) * 4u * D;
    device const bfloat* sh_p = shared_y + ulong(m) * D;
    device const bfloat* pr_b = pair_out + ulong(m * P.topk) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    float4 x_cache[5];
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 s = float4(*reinterpret_cast<device const bfloat4*>(sh_p + d));
        for (uint k = 0u; k < 6u; ++k)
            s += float4(*reinterpret_cast<device const bfloat4*>(pr_b + ulong(k) * D + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);
        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        x_cache[it] = xv;
        sum_sq_x += dot(xv, xv);
    }

    threadgroup float sh_h[8], sh_x[8];
    float sgh = simd_sum(sum_sq_h), sgx = simd_sum(sum_sq_x);
    if ((tid & 31u) == 0u) { sh_h[tid >> 5] = sgh; sh_x[tid >> 5] = sgx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float th = 0.0f, tx = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) { th += sh_h[i]; tx += sh_x[i]; }
        out_invrms[m] = rsqrt(th / float(4u * D) + P.eps);
        sh_x[0] = rsqrt(tx / float(D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_x = sh_x[0];
    device bfloat* xp = out_x + ulong(m) * D;
    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 nw = float4(*reinterpret_cast<device const bfloat4*>(next_nw + d));
        *reinterpret_cast<device bfloat4*>(xp + d) = bfloat4(nw * (x_cache[it] * inv_x));
    }
}

kernel void cached_markov_top3(
    device const bfloat* mk_emb   [[buffer(0)]],
    device const bfloat* mk_head  [[buffer(1)]],
    device const int*    argmax   [[buffer(2)]],
    device const float*  logits   [[buffer(3)]],
    device float*        tg_vals  [[buffer(4)]], // [n_tgs * 3]
    device uint*         tg_idxs  [[buffer(5)]], // [n_tgs * 3]
    constant MarkovStepParams& P  [[buffer(6)]],
    device const int* active_ids [[buffer(7)]],
    device float* table [[buffer(8)]],
    device uint* row_key [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    threadgroup float e_sh[256];
    const uint prev_tok = uint(argmax[P.step]);
    // The cached scalar is a dot product of two immutable BF16 model
    // rows. It is independent of the prompt, hidden state and logits.
    // One tag per threadgroup covers 128 output coordinates. Never share
    // tags between differently mapped or dynamically selected vocabularies.
    const uint slot=prev_tok&2047u;
    const uint tag=1u+prev_tok+(P.V==129280u?262144u:0u);
    const uint ti=slot*1010u+tg;
    device float* row=table+slot*129280u;
    threadgroup uint hit;
    if(tid==0u)hit=uint(row_key[ti]==tag);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base_v = tg * 128u + sg_id * 32u;
    device const float* lrow = logits + ulong(P.step) * P.V;
    float b0v = -1e30f, b1v = -1e30f, b2v = -1e30f;
    uint  b0i = 0u,     b1i = 0u,     b2i = 0u;
    if(hit){
        const uint v=base_v+lane;
        float x=v<P.V ? row[v]+lrow[v] : -1.e30f;
        b0v=simd_max(x); b0i=simd_min(b0v==x?v:0xffffffffu);
        if(b0i==v)x=-1.e30f;
        b1v=simd_max(x); b1i=simd_min(b1v==x?v:0xffffffffu);
        if(b1i==v)x=-1.e30f;
        b2v=simd_max(x); b2i=simd_min(b2v==x?v:0xffffffffu);
    }else{
        device const bfloat* ep = mk_emb + ulong(prev_tok) * 256u;
        e_sh[tid] = float(ep[tid]);
        e_sh[tid + 128u] = float(ep[tid + 128u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float e0 = e_sh[lane*8u+0u], e1 = e_sh[lane*8u+1u], e2 = e_sh[lane*8u+2u], e3 = e_sh[lane*8u+3u];
        float e4 = e_sh[lane*8u+4u], e5 = e_sh[lane*8u+5u], e6 = e_sh[lane*8u+6u], e7 = e_sh[lane*8u+7u];
        for (uint r = 0u; r < 32u; ++r) {
            uint v = base_v + r;
            if (v < P.V) {
                device const bfloat* hp = mk_head + ulong(P.D==0u?uint(active_ids[v]):v) * 256u + lane * 8u;
                float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp));
                float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + 4u));
                float bias = simd_sum(h0.x*e0+h0.y*e1+h0.z*e2+h0.w*e3 + h1.x*e4+h1.y*e5+h1.z*e6+h1.w*e7);
                if(lane==0u)row[v]=bias;
                float val = bias + lrow[v];
                if (lane == 0u) {
                    if (val > b0v)      { b2v = b1v; b2i = b1i; b1v = b0v; b1i = b0i; b0v = val; b0i = v; }
                    else if (val > b1v) { b2v = b1v; b2i = b1i; b1v = val; b1i = v; }
                    else if (val > b2v) { b2v = val; b2i = v; }
                }
            }
        }
        if(tid==0)row_key[ti]=tag;
    }
    threadgroup float sv[12];
    threadgroup uint  si[12];
    if (lane == 0u) {
        sv[sg_id*3u+0u] = b0v; si[sg_id*3u+0u] = b0i;
        sv[sg_id*3u+1u] = b1v; si[sg_id*3u+1u] = b1i;
        sv[sg_id*3u+2u] = b2v; si[sg_id*3u+2u] = b2i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t0v = -1e30f, t1v = -1e30f, t2v = -1e30f;
        uint  t0i = 0u,     t1i = 0u,     t2i = 0u;
        for (uint k = 0u; k < 12u; ++k) {
            float v = sv[k]; uint idx = si[k];
            if (v > t0v)      { t2v = t1v; t2i = t1i; t1v = t0v; t1i = t0i; t0v = v; t0i = idx; }
            else if (v > t1v) { t2v = t1v; t2i = t1i; t1v = v; t1i = idx; }
            else if (v > t2v) { t2v = v; t2i = idx; }
        }
        tg_vals[tg*3u+0u] = t0v; tg_idxs[tg*3u+0u] = t0i;
        tg_vals[tg*3u+1u] = t1v; tg_idxs[tg*3u+1u] = t1i;
        tg_vals[tg*3u+2u] = t2v; tg_idxs[tg*3u+2u] = t2i;
    }
}

// Decode a full expert once across all rows routed to it. K is known
// per projection. Input/weight lanes use the checkpoint's native order.
template<uint R,uint U,uint C,bool Gate,bool pre>
inline void moe16(device const bfloat* X,
                  device const uchar* W1,device const uchar* S1,
                  device const uchar* W3,device const uchar* S3,
                  device const DedupExp& D,device bfloat* out,
                  constant MoeParams& P,uint l,uint rb,uint coff) {
    constexpr uint K=Gate?5120:2304;
    constexpr uint N=Gate?2304:5120;
    constexpr uint Z=Gate?R*2:R;
    float acc[Z][C];
    device const bfloat* xp[C];
    const uint base=Gate && P.topk==3?111u:112u;
    const uint er=D.exp_id*N+rb;
    #pragma unroll
    for(uint i=0;i<C;i++){
        xp[i]=X+(Gate?D.tok[coff+i]:D.pair_id[coff+i])*K;
        #pragma unroll
        for(uint r=0;r<Z;r++)acc[r][i]=0.f;
    }
    for(uint off=0;off<K;off+=256u*U){
        #pragma unroll
        for(uint u=0;u<U;u++){
            if(off+256u*u>=K)break;
            const uint k=off+256u*u+8u*l;
            half4 ax[C],bx[C],wa[Z],wb[Z];
            float sc[Z];
            if(pre){
                #pragma unroll
                for(uint i=0;i<C;i++){
                    device const bfloat4* ptr=(device const bfloat4*)(xp[i]+k);
                    ax[i]=half4(float4(ptr[0]));bx[i]=half4(float4(ptr[1]));
                }
            }
            #pragma unroll
            for(uint r=0;r<Z;r++){
                uint y=er+(r%R);
                uint si=y*(K>>5)+(k>>5);
                uint wi=y*(K>>1)+(k>>1);
                uchar4 q=*(device const uchar4*)((r>=R?W3:W1)+wi);
                sc[r]=decode_e8m0(scale_code(r>=R?S3:S1,si,base));
                wa[r]=half4(FP4_PAIR_LUT[q.x],FP4_PAIR_LUT[q.y]);
                wb[r]=half4(FP4_PAIR_LUT[q.z],FP4_PAIR_LUT[q.w]);
                if(pre){
                    #pragma unroll
                    for(uint i=0;i<C;i++)
                        acc[r][i]+=(float(dot(ax[i],wa[r]))+float(dot(bx[i],wb[r])))*sc[r];
                }
            }
            if(!pre){
                #pragma unroll
                for(uint i=0;i<C;i++){
                    device const bfloat4* ptr=(device const bfloat4*)(xp[i]+k);
                    ax[i]=half4(float4(ptr[0]));bx[i]=half4(float4(ptr[1]));
                    #pragma unroll
                    for(uint r=0;r<Z;r++)
                        acc[r][i]+=(float(dot(ax[i],wa[r]))+float(dot(bx[i],wb[r])))*sc[r];
                }
            }
        }
    }
    #pragma unroll
    for(uint i=0;i<C;i++){
        #pragma unroll
        for(uint r=0;r<R;r++){
            float g=simd_sum(acc[r][i]);
            float y=Gate?simd_sum(acc[(r+R)%Z][i]):0.f;
            if(l==0){
                if(Gate){
                    g=min(g,10.f);y=clamp(y,-10.f,10.f);
                    g=(g/(1.f+exp(-g)))*y*D.w[coff+i];
                }
                out[D.pair_id[coff+i]*N+rb+r]=bfloat(g);
            }
        }
    }
}

kernel void m16_w13_2_2_6_1(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
             device const DedupExp* d [[buffer(5)]],device bfloat* out [[buffer(6)]],
             constant MoeParams& p [[buffer(7)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*2u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count,off=0;
    while(rem){
        if(rem>=6u){moe16<2,2,6,true,true>(x,W1,S1,W3,S3,e,out,p,l,rb,off);off+=6u;rem-=6u;}
        else if(rem>=5u){moe16<2,2,5,true,true>(x,W1,S1,W3,S3,e,out,p,l,rb,off);off+=5u;rem-=5u;}
        else if(rem>=4u){moe16<2,2,4,true,true>(x,W1,S1,W3,S3,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){moe16<2,2,3,true,true>(x,W1,S1,W3,S3,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){moe16<2,2,2,true,true>(x,W1,S1,W3,S3,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){moe16<2,2,1,true,true>(x,W1,S1,W3,S3,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
}

kernel void m16_w2_4_1_4_1(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             
             device const DedupExp* d [[buffer(3)]],device bfloat* out [[buffer(4)]],
             constant MoeParams& p [[buffer(5)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*4u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count,off=0;
    while(rem){
        if(rem>=4u){moe16<4,1,4,false,true>(x,W1,S1,W1,S1,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){moe16<4,1,3,false,true>(x,W1,S1,W1,S1,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){moe16<4,1,2,false,true>(x,W1,S1,W1,S1,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){moe16<4,1,1,false,true>(x,W1,S1,W1,S1,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
}


// Fixed-size matrix products for checkpoint E4M3 weights. Every lane keeps
// its consecutive group of eight and reduces in the original order.
template<uint M,uint R,uint K,uint N,uint U,bool early>
inline void dense19(device const bfloat* x,device const uchar* w,device const uchar* s,
                    thread float (&acc)[R][M],uint l,uint rb,uint base){
    #pragma unroll
    for(uint r=0;r<R;r++)
        #pragma unroll
        for(uint m=0;m<M;m++)acc[r][m]=0.f;
    for(uint kb=0;kb<K;kb+=256u*U){
        #pragma unroll
        for(uint u=0;u<U;u++){
            if(kb+u*256u>=K)break;
            uint k=kb+u*256u+l*8u;
            float scale=decode_e8m0(s[(rb>>5u)*(K>>5u)+(k>>5u)]);
            half4 xl[M],xh[M],wl[R],wh[R];
            if(early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                }
            }
            #pragma unroll
            for(uint r=0;r<R;r++){
                uint2 bits=*(device const uint2*)(w+(rb+r)*K+k);
                wl[r]=lut_h4_v7(bits.x);wh[r]=lut_h4_v7(bits.y);
                if(early){
                    #pragma unroll
                    for(uint m=0;m<M;m++)acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                }
            }
            if(!early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                    #pragma unroll
                    for(uint r=0;r<R;r++)acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                }
            }
        }
    }
}


kernel void dense19_query_2_4_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=2,R=4,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense19_query_3_4_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=3,R=4,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,2,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense19_query_4_2_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=4,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense19_query_5_2_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=5,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense19_query_7_2_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=7,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense19_group_2_4_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=2,R=4,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense19_group_3_4_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=3,R=4,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,2,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense19_group_4_2_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=4,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense19_group_5_2_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=5,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense19_group_7_2_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=7,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense19_share_3_4_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=3,R=4,K=2304,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,2,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense19_share_4_4_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=4,R=4,K=2304,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense19_share_5_2_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=5,R=2,K=2304,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense19<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void moe_gate_scores_ordered(
    device const bfloat* X      [[buffer(0)]], // [M, 5120]
    device const bfloat* W      [[buffer(1)]], // [E, 5120]
    device float*        scores [[buffer(2)]], // [M, E]
    constant MoeGateParams& P   [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    uint e = tg * 4u + sg;
    if (e >= P.E) return;
    const uint M = min(P.M, 12u);
    const uint K = P.K;
    device const bfloat* wp = W + ulong(e) * K;
    float acc[12];
    #pragma unroll
    for (uint m = 0; m < 12u; ++m) acc[m] = 0.0f;

    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        for (uint m = 0; m < M; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc[m] += dot(x0, w0) + dot(x1, w1);
        }
    }
    for (uint m = 0; m < M; ++m) {
        float logit = simd_sum(acc[m]);
        if (lane == 0u) {
            float sp = (logit > 20.0f) ? logit : log(1.0f + exp(logit));
            scores[ulong(m) * P.E + e] = sqrt(max(sp, 0.0f));
        }
    }
}















inline half4 full24_a(uint v) {
    ushort4 x=ushort4(as_type<uchar4>(v));
    ushort4 a=x<<7;
    ushort4 q=a+(a&ushort4(0x4000u));
    return as_type<half4>(select(q,ushort4(0),(x&ushort4(127u))==ushort4(127u)))*256.h;
}
inline half4 full24_b(uint v) {
    ushort4 x=ushort4(as_type<uchar4>(v));
    ushort4 a=x<<7;
    ushort4 q=a+(a&ushort4(0x4000u));
    return select(as_type<half4>(q)*256.h,half4(0.h),(x&ushort4(127u))==ushort4(127u));
}

// Fixed-size matrix products for checkpoint E4M3 weights. Every lane keeps
// its consecutive group of eight and reduces in the original order.
template<uint M,uint R,uint K,uint N,uint U,bool early>
inline void vec30a(device const bfloat* x,device const uchar* w,device const uchar* s,
                    thread float (&acc)[R][M],uint l,uint rb,uint base){
    #pragma unroll
    for(uint r=0;r<R;r++)
        #pragma unroll
        for(uint m=0;m<M;m++)acc[r][m]=0.f;
    for(uint kb=0;kb<K;kb+=256u*U){
        #pragma unroll
        for(uint u=0;u<U;u++){
            if(kb+u*256u>=K)break;
            uint k=kb+u*256u+l*8u;
            float scale=decode_e8m0(s[(rb>>5u)*(K>>5u)+(k>>5u)]);
            half4 xl[M],xh[M],wl[R],wh[R];
            if(early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                }
            }
            #pragma unroll
            for(uint r=0;r<R;r++){
                uint2 bits=*(device const uint2*)(w+(rb+r)*K+k);
                wl[r]=full24_a(bits.x);wh[r]=full24_a(bits.y);
                if(early){
                    #pragma unroll
                    for(uint m=0;m<M;m++)acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                }
            }
            if(!early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                    #pragma unroll
                    for(uint r=0;r<R;r++)acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                }
            }
        }
    }
}

// Fixed-size matrix products for checkpoint E4M3 weights. Every lane keeps
// its consecutive group of eight and reduces in the original order.
template<uint M,uint R,uint K,uint N,uint U,bool early>
inline void vec30b(device const bfloat* x,device const uchar* w,device const uchar* s,
                    thread float (&acc)[R][M],uint l,uint rb,uint base){
    #pragma unroll
    for(uint r=0;r<R;r++)
        #pragma unroll
        for(uint m=0;m<M;m++)acc[r][m]=0.f;
    for(uint kb=0;kb<K;kb+=256u*U){
        #pragma unroll
        for(uint u=0;u<U;u++){
            if(kb+u*256u>=K)break;
            uint k=kb+u*256u+l*8u;
            float scale=decode_e8m0(s[(rb>>5u)*(K>>5u)+(k>>5u)]);
            half4 xl[M],xh[M],wl[R],wh[R];
            if(early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                }
            }
            #pragma unroll
            for(uint r=0;r<R;r++){
                uint2 bits=*(device const uint2*)(w+(rb+r)*K+k);
                wl[r]=full24_b(bits.x);wh[r]=full24_b(bits.y);
                if(early){
                    #pragma unroll
                    for(uint m=0;m<M;m++)acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                }
            }
            if(!early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                    #pragma unroll
                    for(uint r=0;r<R;r++)acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                }
            }
        }
    }
}


kernel void vec30a_query_8_2_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=8,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30a<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}


kernel void vec30b_query_9_2_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=9,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}


kernel void vec30a_query_10_2_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=10,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30a<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}





kernel void vec30b_group_8_2_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=8,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}


kernel void vec30b_group_9_2_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=9,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}








kernel void vec30b_project_8_2_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=8,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}


kernel void vec30b_project_9_2_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=9,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}


kernel void vec30a_project_10_2_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=10,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30a<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}


kernel void vec30b_share_8_2_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=8,R=2,K=2304,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}


kernel void vec30b_share_9_2_1_0(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=9,R=2,K=2304,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,false>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}


kernel void vec30b_share_10_2_1_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=10,R=2,K=2304,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,true>(x,w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

// Preserve the same dot products on every row while sharing reads
// between smaller token batches in adjacent SIMD groups.

kernel void strips33b_query_11_2_1_0_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint unit=tg;
    const uint lo=((unit%2u)*M-((unit%2u)==1u?1u:0u));
    const uint rb=((unit/2u)*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,false>(x+lo*(K==4096u?32768u:K),w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint j0=0;j0<M;j0++){
        const uint m=lo+j0;
        if(lo+M==11u && j0<1u)continue;

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][j0]),b=simd_sum(acc[r+1][j0]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void strips33b_query_12_2_1_0_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint unit=tg;
    const uint lo=((unit%2u)*M-0u);
    const uint rb=((unit/2u)*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,false>(x+lo*(K==4096u?32768u:K),w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint j0=0;j0<M;j0++){
        const uint m=lo+j0;

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][j0]),b=simd_sum(acc[r+1][j0]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void strips33b_group_10_2_1_1_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=5,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint unit=tg;
    const uint lo=((unit%2u)*M-0u);
    const uint rb=((unit/2u)*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,true>(x+lo*(K==4096u?32768u:K),w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint j0=0;j0<M;j0++){
        const uint m=lo+j0;

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][j0]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void strips33b_group_11_2_1_1_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint unit=tg;
    const uint lo=((unit%2u)*M-((unit%2u)==1u?1u:0u));
    const uint rb=((unit/2u)*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,true>(x+lo*(K==4096u?32768u:K),w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint j0=0;j0<M;j0++){
        const uint m=lo+j0;
        if(lo+M==11u && j0<1u)continue;

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][j0]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void strips33b_group_12_2_1_1_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint unit=tg;
    const uint lo=((unit%2u)*M-0u);
    const uint rb=((unit/2u)*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,true>(x+lo*(K==4096u?32768u:K),w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint j0=0;j0<M;j0++){
        const uint m=lo+j0;

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][j0]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void strips33b_project_11_2_1_1_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint unit=tg;
    const uint lo=((unit%2u)*M-((unit%2u)==1u?1u:0u));
    const uint rb=((unit/2u)*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,true>(x+lo*(K==4096u?32768u:K),w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint j0=0;j0<M;j0++){
        const uint m=lo+j0;
        if(lo+M==11u && j0<1u)continue;

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][j0]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void strips33b_project_12_2_1_1_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint unit=tg;
    const uint lo=((unit%2u)*M-0u);
    const uint rb=((unit/2u)*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,true>(x+lo*(K==4096u?32768u:K),w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint j0=0;j0<M;j0++){
        const uint m=lo+j0;

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][j0]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void strips33b_share_11_2_1_0_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=2,K=2304,N=5120;
    float acc[R][M];
    const uint unit=tg;
    const uint lo=((unit%2u)*M-((unit%2u)==1u?1u:0u));
    const uint rb=((unit/2u)*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,false>(x+lo*(K==4096u?32768u:K),w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint j0=0;j0<M;j0++){
        const uint m=lo+j0;
        if(lo+M==11u && j0<1u)continue;

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][j0]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void strips33b_share_12_2_1_0_2_1(
    device const bfloat* x [[buffer(0)]],device const uchar* w [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=2,K=2304,N=5120;
    float acc[R][M];
    const uint unit=tg;
    const uint lo=((unit%2u)*M-0u);
    const uint rb=((unit/2u)*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    vec30b<M,R,K,N,1,false>(x+lo*(K==4096u?32768u:K),w,scales,acc,l,rb,base);
    #pragma unroll
    for(uint j0=0;j0<M;j0++){
        const uint m=lo+j0;

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][j0]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

template<uint M,uint R,bool pre>
inline void qv33(device const bfloat* x,device const uchar* W,device const uchar* S,
                         device bfloat* out,uint N,uint l,uint rb){
    constexpr uint K=5120;
    float a[R][M];
    #pragma unroll
    for(uint r=0;r<R;r++)
        #pragma unroll
        for(uint i=0;i<M;i++)a[r][i]=0.f;
    for(uint k=l*8u;k<K;k+=256u){
        float sc=decode_e8m0(S[(rb/32u)*(K/32u)+k/32u]);
        half4 xl[M],xh[M],wa[R],wb[R];
        if(pre){
            #pragma unroll
            for(uint i=0;i<M;i++){
                device const bfloat4* xp=(device const bfloat4*)(x+i*K+k);
                xl[i]=half4(float4(xp[0])*sc);
                xh[i]=half4(float4(xp[1])*sc);
            }
            #pragma unroll
            for(uint r=0;r<R;r++){
                uint2 v=*(device const uint2*)(W+(rb+r)*K+k);
                half4 lo=full24_b(v.x),hi=full24_b(v.y);
                #pragma unroll
                for(uint i=0;i<M;i++)a[r][i]+=float(dot(xl[i],lo)+dot(xh[i],hi));
            }
        }else{
            #pragma unroll
            for(uint r=0;r<R;r++){
                uint2 v=*(device const uint2*)(W+(rb+r)*K+k);
                wa[r]=full24_b(v.x);wb[r]=full24_b(v.y);
            }
            #pragma unroll
            for(uint i=0;i<M;i++){
                device const bfloat4* xp=(device const bfloat4*)(x+i*K+k);
                half4 lo=half4(float4(xp[0])*sc),hi=half4(float4(xp[1])*sc);
                #pragma unroll
                for(uint r=0;r<R;r++)a[r][i]+=float(dot(lo,wa[r])+dot(hi,wb[r]));
            }
        }
    }
    #pragma unroll
    for(uint i=0;i<M;i++)
        #pragma unroll
        for(uint r=0;r<R;r++){
            float v=simd_sum(a[r][i]);
            if(l==0)out[i*N+rb+r]=bfloat(v);
        }
}

kernel void stripe_fuse_2_1_1_2_0(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],device bfloat* K [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg*nt+sg;const uint block=unit%1u;
    const uint lo=block*2u;
    const uint col=(unit/1u);
    const uint rb=col*1u;const bool query=rb<1280u;const uint N=query?1280u:512u;
     qv33<2,1,false>(X+lo*5120u,query?W1:W2,query?S1:S2,(query?Y:K)+lo*N,N,l,query?rb:rb-1280u);
}

kernel void stripe_fuse_3_1_1_2_0(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],device bfloat* K [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg*nt+sg;const uint block=unit%1u;
    const uint lo=block*3u;
    const uint col=(unit/1u);
    const uint rb=col*1u;const bool query=rb<1280u;const uint N=query?1280u:512u;
     qv33<3,1,false>(X+lo*5120u,query?W1:W2,query?S1:S2,(query?Y:K)+lo*N,N,l,query?rb:rb-1280u);
}

kernel void stripe_fuse_4_1_1_2_0(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],device bfloat* K [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg*nt+sg;const uint block=unit%1u;
    const uint lo=block*4u;
    const uint col=(unit/1u);
    const uint rb=col*1u;const bool query=rb<1280u;const uint N=query?1280u:512u;
     qv33<4,1,false>(X+lo*5120u,query?W1:W2,query?S1:S2,(query?Y:K)+lo*N,N,l,query?rb:rb-1280u);
}

kernel void stripe_fuse_5_1_1_2_0(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],device bfloat* K [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg*nt+sg;const uint block=unit%1u;
    const uint lo=block*5u;
    const uint col=(unit/1u);
    const uint rb=col*1u;const bool query=rb<1280u;const uint N=query?1280u:512u;
     qv33<5,1,false>(X+lo*5120u,query?W1:W2,query?S1:S2,(query?Y:K)+lo*N,N,l,query?rb:rb-1280u);
}

kernel void stripe_fuse_10_2_2_3_1(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],device bfloat* K [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg;const uint block=unit%2u;
    const uint lo=block*5u;
    const uint col=((unit/2u)*nt+sg);
    const uint rb=col*2u;const bool query=rb<1280u;const uint N=query?1280u:512u;
     qv33<5,2,true>(X+lo*5120u,query?W1:W2,query?S1:S2,(query?Y:K)+lo*N,N,l,query?rb:rb-1280u);
}

kernel void stripe_fuse_11_2_2_3_1(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],device bfloat* K [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg;const uint block=unit%2u;
    const uint lo=block*6u;
    const uint col=((unit/2u)*nt+sg);
    const uint rb=col*2u;const bool query=rb<1280u;const uint N=query?1280u:512u;
    if(block==1u) qv33<5,2,true>(X+lo*5120u,query?W1:W2,query?S1:S2,(query?Y:K)+lo*N,N,l,query?rb:rb-1280u);
    else qv33<6,2,true>(X+lo*5120u,query?W1:W2,query?S1:S2,(query?Y:K)+lo*N,N,l,query?rb:rb-1280u);
}

kernel void stripe_fuse_12_2_2_3_1(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],device bfloat* K [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg;const uint block=unit%2u;
    const uint lo=block*6u;
    const uint col=((unit/2u)*nt+sg);
    const uint rb=col*2u;const bool query=rb<1280u;const uint N=query?1280u:512u;
     qv33<6,2,true>(X+lo*5120u,query?W1:W2,query?S1:S2,(query?Y:K)+lo*N,N,l,query?rb:rb-1280u);
}

template <uint M_S>
inline void shared_w13_v4_impl_33(
    device const bfloat* X,
    device const uchar* W1, device const uchar* S1,
    device const uchar* W3, device const uchar* S3,
    device bfloat* Y, constant MoeParams& P, uint tid, uint tg
) {
    const uint r0 = tg * 2u, r1 = r0 + 1u;
    if (r0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    device const uchar* s1p = S1 + (r0 >> 5) * Kb;
    device const uchar* s3p = S3 + (r0 >> 5) * Kb;
    device const uchar* w1_0 = W1 + ulong(r0) * K, *w1_1 = W1 + ulong(r1) * K;
    device const uchar* w3_0 = W3 + ulong(r0) * K, *w3_1 = W3 + ulong(r1) * K;

    float g0[M_S], g1[M_S], u0[M_S], u1[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { g0[m]=0; g1[m]=0; u0[m]=0; u1[m]=0; }

    const uint lk = tid * 8u, lsb = tid >> 2;
    for (uint kb = 0; kb < K; kb += 256u) {
        uint k = kb + lk;
        float sc1 = decode_e8m0(s1p[(kb >> 5) + lsb]);
        float sc3 = decode_e8m0(s3p[(kb >> 5) + lsb]);
        bfloat4 xl[M_S], xh[M_S];
        #pragma unroll
        for (uint m = 0; m < M_S; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            xl[m] = *reinterpret_cast<device const bfloat4*>(xp);
            xh[m] = *reinterpret_cast<device const bfloat4*>(xp + 4u);
        }
        { uint2 q = *reinterpret_cast<device const uint2*>(w1_0 + k);
          float4 wl = float4(full24_b(q.x)) * sc1, wh = float4(full24_b(q.y)) * sc1;
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) g0[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q = *reinterpret_cast<device const uint2*>(w1_1 + k);
          float4 wl = float4(full24_b(q.x)) * sc1, wh = float4(full24_b(q.y)) * sc1;
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) g1[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q = *reinterpret_cast<device const uint2*>(w3_0 + k);
          float4 wl = float4(full24_b(q.x)) * sc3, wh = float4(full24_b(q.y)) * sc3;
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) u0[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q = *reinterpret_cast<device const uint2*>(w3_1 + k);
          float4 wl = float4(full24_b(q.x)) * sc3, wh = float4(full24_b(q.y)) * sc3;
          #pragma unroll
          for (uint m = 0; m < M_S; ++m) u1[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
    }
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float sg0 = simd_sum(g0[m]), su0 = simd_sum(u0[m]);
        float sg1 = simd_sum(g1[m]), su1 = simd_sum(u1[m]);
        if (tid == 0u) {
            if (P.swiglu_limit > 0.0f) {
                sg0 = min(sg0, P.swiglu_limit); su0 = clamp(su0, -P.swiglu_limit, P.swiglu_limit);
                sg1 = min(sg1, P.swiglu_limit); su1 = clamp(su1, -P.swiglu_limit, P.swiglu_limit);
            }
            Y[ulong(m) * P.N + r0] = bfloat((sg0 / (1.0f + exp(-sg0))) * su0);
            if (r1 < P.N) Y[ulong(m) * P.N + r1] = bfloat((sg1 / (1.0f + exp(-sg1))) * su1);
        }
    }
}

kernel void stripe_shared_7_2_1_1_0(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],constant MoeParams& P [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg*nt+sg;const uint block=unit%1u;
    const uint lo=block*7u;
    const uint col=(unit/1u);
     shared_w13_v4_impl_33<7>(X+lo*5120u,W1,S1,W2,S2,Y+lo*2304u,P,l,col);
}

template <uint M_S>
inline void shared_w13_v12_impl_33(
    device const bfloat* X,
    device const uchar* W1, device const uchar* S1,
    device const uchar* W3, device const uchar* S3,
    device bfloat* Y, constant MoeParams& P, uint lane, uint tg
) {
    const uint r0 = tg;
    if (r0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    device const uint2* w1 = reinterpret_cast<device const uint2*>(W1 + ulong(r0) * K);
    device const uint2* w3 = reinterpret_cast<device const uint2*>(W3 + ulong(r0) * K);
    device const uchar* s1p = S1 + ulong(r0 >> 5) * Kb;
    device const uchar* s3p = S3 + ulong(r0 >> 5) * Kb;

    float g0[M_S], u0[M_S];
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) { g0[m] = 0.0f; u0[m] = 0.0f; }

    uint sub = (lane & 3u) * 8u, sub4 = lane & 3u;
    for (uint kb = lane >> 2; kb < Kb; kb += 8u) {
        float sc1 = decode_e8m0(s1p[kb]);
        float sc3 = decode_e8m0(s3p[kb]);
        uint off = kb * 4u + sub4;
        uint2 q1 = w1[off], q3 = w3[off];
        float4 w1a = float4(full24_b(q1.x)) * sc1, w1b = float4(full24_b(q1.y)) * sc1;
        float4 w3a = float4(full24_b(q3.x)) * sc3, w3b = float4(full24_b(q3.y)) * sc3;
        uint xk = kb * 32u + sub;
        #pragma unroll
        for (uint m = 0; m < M_S; ++m) {
            device const bfloat* xp = X + ulong(m) * K + xk;
            float4 xa = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 xb = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            g0[m] += dot(xa, w1a) + dot(xb, w1b);
            u0[m] += dot(xa, w3a) + dot(xb, w3b);
        }
    }
    #pragma unroll
    for (uint m = 0; m < M_S; ++m) {
        float sg = simd_sum(g0[m]), su = simd_sum(u0[m]);
        if (lane == 0u) {
            if (P.swiglu_limit > 0.0f) {
                sg = min(sg, P.swiglu_limit);
                su = clamp(su, -P.swiglu_limit, P.swiglu_limit);
            }
            Y[ulong(m) * P.N + r0] = bfloat((sg / (1.0f + exp(-sg))) * su);
        }
    }
}

kernel void stripe_shared_8_1_1_1_0(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],constant MoeParams& P [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg*nt+sg;const uint block=unit%1u;
    const uint lo=block*8u;
    const uint col=(unit/1u);
     shared_w13_v12_impl_33<8>(X+lo*5120u,W1,S1,W2,S2,Y+lo*2304u,P,l,col);
}

kernel void stripe_shared_9_1_2_1_1(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],constant MoeParams& P [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg;const uint block=unit%2u;
    const uint lo=block*5u;
    const uint col=((unit/2u)*nt+sg);
    if(block==1u) shared_w13_v12_impl_33<4>(X+lo*5120u,W1,S1,W2,S2,Y+lo*2304u,P,l,col);
    else shared_w13_v12_impl_33<5>(X+lo*5120u,W1,S1,W2,S2,Y+lo*2304u,P,l,col);
}

kernel void stripe_shared_10_1_2_1_1(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],constant MoeParams& P [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg;const uint block=unit%2u;
    const uint lo=block*5u;
    const uint col=((unit/2u)*nt+sg);
     shared_w13_v12_impl_33<5>(X+lo*5120u,W1,S1,W2,S2,Y+lo*2304u,P,l,col);
}

kernel void stripe_shared_11_2_2_1_0(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],constant MoeParams& P [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg*nt+sg;const uint block=unit%2u;
    const uint lo=block*6u;
    const uint col=(unit/2u);
    if(block==1u) shared_w13_v4_impl_33<5>(X+lo*5120u,W1,S1,W2,S2,Y+lo*2304u,P,l,col);
    else shared_w13_v4_impl_33<6>(X+lo*5120u,W1,S1,W2,S2,Y+lo*2304u,P,l,col);
}

kernel void stripe_shared_12_2_2_1_0(device const bfloat* X [[buffer(0)]],device const uchar* W1 [[buffer(1)]],
    device const uchar* S1 [[buffer(2)]],device const uchar* W2 [[buffer(3)]],
    device const uchar* S2 [[buffer(4)]],device bfloat* Y [[buffer(5)]],constant MoeParams& P [[buffer(6)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    const uint unit=tg*nt+sg;const uint block=unit%2u;
    const uint lo=block*6u;
    const uint col=(unit/2u);
     shared_w13_v4_impl_33<6>(X+lo*5120u,W1,S1,W2,S2,Y+lo*2304u,P,l,col);
}

template<uint BS,uint G>
inline void subset37(device const bfloat* X,device const bfloat* W,device float* Y,constant GemmParams& P,
                      device const ushort4* main,device const uchar4* side,uint lane,uint sg,uint tg) {
    uint row=tg*G+sg;
    if(row>=P.N)return;
    const uint K=5120u;
    float acc[BS];
    #pragma unroll
    for(uint m=0;m<BS;++m)acc[m]=0.f;
    for(uint k=lane*8u;k<P.K;k+=256u){
        float4 w0,w1;
        unpack_head12(W,main,side,(row*K+k)>>3,w0,w1);
        #pragma unroll
        for(uint m=0;m<BS;++m){
            device const bfloat4* r=reinterpret_cast<device const bfloat4*>(X+m*K+k);
            acc[m]+=dot(float4(r[0]),w0)+dot(float4(r[1]),w1);
        }
    }
    #pragma unroll
    for(uint m=0;m<BS;++m) {
        float y=simd_sum(acc[m]);
        if(lane==0u)Y[m*P.N+row]=y*(5120.f/float(P.K));
    }
}

kernel void subset37_m5(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        subset37<5,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void subset37_m7(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        subset37<7,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void subset37_m9(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        subset37<9,4>(X,W,Y,P,main,side,lane,sg,tg);
}
kernel void subset37_m11(device const bfloat* X [[buffer(0)]],device const bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],constant GemmParams& P [[buffer(3)]],
    device const ushort4* main [[buffer(4)]],device const uchar4* side [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tg [[threadgroup_position_in_grid]]) {
        subset37<11,4>(X,W,Y,P,main,side,lane,sg,tg);
}
// Only candidate discovery uses a partial dot product. Every finalist
// is rescored against the complete original BF16 row before reduction.
// This kernel is for drafts. The verifier considers the complete vocabulary.
kernel void restore37(device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const int* path [[buffer(2)]],
    device const float* table [[buffer(3)]],
    device const uint* candidates [[buffer(4)]],
    device float* scores [[buffer(5)]],
    constant MarkovStepParams& P [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_grid]]) {
    const uint cell=tid>>5;
    if(cell>=P.V)return;
    uint v=candidates[cell];
    if(v>=P.D){ if(lane==0)scores[cell]=-1.e30f;return; }
    const uint slot=uint(path[P.step])&2047u;
    float sum=0.f;
    for(uint k=lane*8u;k<5120;k+=256u){
        device const bfloat4* a=(device const bfloat4*)(X+P.step*5120+k);
        device const bfloat4* b=(device const bfloat4*)(W+v*5120+k);
        sum+=dot(float4(a[0]),float4(b[0]))+dot(float4(a[1]),float4(b[1]));
    }
    float s=simd_sum(sum);
    if(lane==0)scores[cell]=s+table[slot*129280u+v];
}


kernel void gate39_2_4_0(
    device const bfloat* X      [[buffer(0)]], // [M, 5120]
    device const bfloat* W      [[buffer(1)]], // [E, 5120]
    device float*        scores [[buffer(2)]], // [M, E]
    constant MoeGateParams& P   [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg   [[threadgroup_position_in_grid]]
) {
    uint e = tg.x * 4u + sg;
    if (e >= P.E) return;
    const uint off = tg.y * 2u;
    const uint M=min(P.M-off,2u);
    const uint K = 5120u;
    device const bfloat* wp = W + ulong(e) * K;
    float acc[2];
    #pragma unroll
    for (uint m = 0; m < 2u; ++m) acc[m] = 0.0f;

    #pragma unroll 4
    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        #pragma unroll
        for (uint m = 0; m < 2u; ++m) {
            device const bfloat* xp = X + ulong(min(P.M-1u,m+off)) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc[m] = fma(dot(x0, w0) + dot(x1, w1),1.f,acc[m]);
        }
    }
    for (uint m = 0; m < M; ++m) {
        float logit = simd_sum(acc[m]);
        if (lane == 0u) {
            float sp = (logit > 20.0f) ? logit : log(1.0f + exp(logit));
            scores[ulong(m+off) * P.E + e] = sqrt(max(sp, 0.0f));
        }
    }
}

kernel void short44_4_0_0_0(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]],
    device const float*  freqs    [[buffer(5)]], // [max_seq, 64]
    device bfloat*       O        [[buffer(6)]],
    constant AttnParams& P        [[buffer(7)]],
    device const bfloat* alt_ckv  [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;

    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    uint cur_pos = is_leaf ? (P.start_pos + P.leaf_depth) : (P.start_pos + m);
    if(P.stop_at && cur_pos+1u>=P.stop_at)return;
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;
    if (P.is_prefill) win_start = max(win_start, P.win_base_pos);
    uint win_mask = 255u;

    for (uint pos = win_start + sg; pos <= cur_pos; pos += 8u) {
        uint kv_slot = (is_leaf && pos == cur_pos) ? ((P.start_pos + m) & win_mask) : (pos & win_mask);
        device const bfloat* kp = win_kv + ulong(kv_slot) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E);
        float p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 512];
    if (lane == 0u) { tg_m[sg] = m_max; tg_l[sg] = l_sum; }
    threadgroup float* my_o = tg_o + sg * 512u + lane * 16u;
    *reinterpret_cast<threadgroup float4*>(my_o + 0u)  = a0;
    *reinterpret_cast<threadgroup float4*>(my_o + 4u)  = a1;
    *reinterpret_cast<threadgroup float4*>(my_o + 8u)  = a2;
    *reinterpret_cast<threadgroup float4*>(my_o + 12u) = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        float g_max = sink[h];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) g_max = max(g_max, tg_m[s]);
        float g_l = exp2((sink[h] - g_max) * LOG2E);
        uint base=(sg*32u+lane)*4u;
        float4 o0(0.f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            float w = (tg_l[s] > 0.0f) ? exp2((tg_m[s] - g_max) * LOG2E) : 0.0f;
            g_l += tg_l[s] * w;
            threadgroup const float* so=tg_o+s*512u+base;
            o0+=(*reinterpret_cast<threadgroup const float4*>(so+0u))*w;
        }
        float inv_l=1.f/g_l;
        o0*=inv_l;
        if(base>=448u){
            device const float* fp=freqs+ulong(cur_pos)*64u+base-448u;
            auto inv_rot4 = [](float4 v, device const float* f) -> float4 {
                float c0=f[0], s0=-f[1], c1=f[2], s1=-f[3];
                return float4(v.x*c0 - v.y*s0, v.x*s0 + v.y*c0, v.z*c1 - v.w*s1, v.z*s1 + v.w*c1);
            };
            o0=inv_rot4(o0,fp+0u);
        }
        device bfloat* op=O+(ulong(m)*P.H+h)*512u+base;
        *reinterpret_cast<device bfloat4*>(op+0u)=bfloat4(o0);
    }
}
kernel void short44_2_0_1_1(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]],
    device const float*  freqs    [[buffer(5)]], // [max_seq, 64]
    device bfloat*       O        [[buffer(6)]],
    constant AttnParams& P        [[buffer(7)]],
    device const bfloat* alt_ckv  [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;

    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    uint cur_pos = is_leaf ? (P.start_pos + P.leaf_depth) : (P.start_pos + m);
    if(P.stop_at && cur_pos+1u>=P.stop_at)return;
    uint win_start=cur_pos-127u;
    for(uint group=0;group<16;++group) {
        uint pos=win_start+group*8u+sg;
        uint kv_slot=(is_leaf && pos==cur_pos ? (P.start_pos+m) : pos)&255u;
        device const bfloat* kp = win_kv + ulong(kv_slot) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E);
        float p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 512];
    if (lane == 0u) { tg_m[sg] = m_max; tg_l[sg] = l_sum; }
    threadgroup float* my_o = tg_o + sg * 512u + lane * 16u;
    *reinterpret_cast<threadgroup float4*>(my_o + 0u)  = a0;
    *reinterpret_cast<threadgroup float4*>(my_o + 4u)  = a1;
    *reinterpret_cast<threadgroup float4*>(my_o + 8u)  = a2;
    *reinterpret_cast<threadgroup float4*>(my_o + 12u) = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        float g_max = sink[h];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) g_max = max(g_max, tg_m[s]);
        float g_l = exp2((sink[h] - g_max) * LOG2E);
        uint base=(lane*2u+sg)*8u;
        float4 o0(0.f);
        float4 o1(0.f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            float w = (tg_l[s] > 0.0f) ? exp2((tg_m[s] - g_max) * LOG2E) : 0.0f;
            g_l += tg_l[s] * w;
            threadgroup const float* so=tg_o+s*512u+base;
            o0+=(*reinterpret_cast<threadgroup const float4*>(so+0u))*w;
            o1+=(*reinterpret_cast<threadgroup const float4*>(so+4u))*w;
        }
        float inv_l=1.f/g_l;
        o0*=inv_l;
        o1*=inv_l;
        if(base>=448u){
            device const float* fp=freqs+ulong(cur_pos)*64u+base-448u;
            auto inv_rot4 = [](float4 v, device const float* f) -> float4 {
                float c0=f[0], s0=-f[1], c1=f[2], s1=-f[3];
                return float4(v.x*c0 - v.y*s0, v.x*s0 + v.y*c0, v.z*c1 - v.w*s1, v.z*s1 + v.w*c1);
            };
            o0=inv_rot4(o0,fp+0u);
            o1=inv_rot4(o1,fp+4u);
        }
        device bfloat* op=O+(ulong(m)*P.H+h)*512u+base;
        *reinterpret_cast<device bfloat4*>(op+0u)=bfloat4(o0);
        *reinterpret_cast<device bfloat4*>(op+4u)=bfloat4(o1);
    }
}


kernel void rs_a_8(
    device const bfloat* sub_out    [[buffer(0)]], // [M, 5120]
    device const bfloat* residual   [[buffer(1)]], // [M, 4, 5120]
    device const float*  post_mix   [[buffer(2)]], // [M, 4]
    device const float*  comb_mix   [[buffer(3)]], // [M, 4, 4]
    device const float*  next_pre   [[buffer(4)]], // [M, 4]
    device const bfloat* next_nw    [[buffer(5)]], // [5120]
    device bfloat*       out_h      [[buffer(6)]], // [M, 4, 5120]
    device float*        out_invrms [[buffer(7)]], // [M] (for next hc_dots!)
    device bfloat*       out_x      [[buffer(8)]], // [M, 5120] (for next sublayer!)
    constant NormParams& P          [[buffer(9)]],
    device float* tmp [[buffer(10)]],
    uint2 g [[thread_position_in_grid]]
) {
    const uint tid=g.x,m=g.y;
    if(m>=P.M)return;
    const uint D = P.D; // 5120
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    ulong hbase = ulong(m) * 4u * D;
    device const bfloat* sp  = sub_out + ulong(m) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    device float4* xp=(device float4*)(tmp+m*5248u);
    float sum_sq_h = 0.0f;
    float sum_sq_x = 0.0f;

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 s  = float4(*reinterpret_cast<device const bfloat4*>(sp + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);

        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        xp[d>>2u]=xv;
        sum_sq_x += dot(xv, xv);
    }


    float hsum=simd_sum(sum_sq_h);
    float xsum=simd_sum(sum_sq_x);
    if((tid&31u)==0u){
        device float2* totals=(device float2*)(tmp+m*5248u+5120u);
        totals[tid>>5u]=float2(hsum,xsum);
    }
}

kernel void rs_m_8_k3(
    device const bfloat* pair_out   [[buffer(0)]], // [M * topk, 5120]
    device const bfloat* shared_y   [[buffer(1)]], // [M, 5120]
    device const bfloat* residual   [[buffer(2)]], // [M, 4, 5120]
    device const float*  post_mix   [[buffer(3)]], // [M, 4]
    device const float*  comb_mix   [[buffer(4)]], // [M, 4, 4]
    device const float*  next_pre   [[buffer(5)]], // [M, 4]
    device const bfloat* next_nw    [[buffer(6)]], // [5120]
    device bfloat*       out_h      [[buffer(7)]], // [M, 4, 5120]
    device float*        out_invrms [[buffer(8)]], // [M]
    device bfloat*       out_x      [[buffer(9)]], // [M, 5120]
    constant MoeHcFusedParams& P    [[buffer(10)]],
    device float* tmp [[buffer(11)]],
    uint2 g [[thread_position_in_grid]]
) {
    const uint tid=g.x,m=g.y;
    if(m>=P.M)return;
    const uint D = P.D; // 5120
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    ulong hbase = ulong(m) * 4u * D;
    device const bfloat* sh_p = shared_y + ulong(m) * D;
    device const bfloat* pr_b = pair_out + ulong(m * P.topk) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    device float4* xp=(device float4*)(tmp+m*5248u);
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 s = float4(*reinterpret_cast<device const bfloat4*>(sh_p + d));
        for (uint k = 0u; k < 3u; ++k)
            s += float4(*reinterpret_cast<device const bfloat4*>(pr_b + ulong(k) * D + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);
        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        xp[d>>2u]=xv;
        sum_sq_x += dot(xv, xv);
    }


    float hsum=simd_sum(sum_sq_h);
    float xsum=simd_sum(sum_sq_x);
    if((tid&31u)==0u){
        device float2* totals=(device float2*)(tmp+m*5248u+5120u);
        totals[tid>>5u]=float2(hsum,xsum);
    }
}

kernel void rs_m_8_k6(
    device const bfloat* pair_out   [[buffer(0)]], // [M * topk, 5120]
    device const bfloat* shared_y   [[buffer(1)]], // [M, 5120]
    device const bfloat* residual   [[buffer(2)]], // [M, 4, 5120]
    device const float*  post_mix   [[buffer(3)]], // [M, 4]
    device const float*  comb_mix   [[buffer(4)]], // [M, 4, 4]
    device const float*  next_pre   [[buffer(5)]], // [M, 4]
    device const bfloat* next_nw    [[buffer(6)]], // [5120]
    device bfloat*       out_h      [[buffer(7)]], // [M, 4, 5120]
    device float*        out_invrms [[buffer(8)]], // [M]
    device bfloat*       out_x      [[buffer(9)]], // [M, 5120]
    constant MoeHcFusedParams& P    [[buffer(10)]],
    device float* tmp [[buffer(11)]],
    uint2 g [[thread_position_in_grid]]
) {
    const uint tid=g.x,m=g.y;
    if(m>=P.M)return;
    const uint D = P.D; // 5120
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    ulong hbase = ulong(m) * 4u * D;
    device const bfloat* sh_p = shared_y + ulong(m) * D;
    device const bfloat* pr_b = pair_out + ulong(m * P.topk) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    device float4* xp=(device float4*)(tmp+m*5248u);
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;

    #pragma unroll
    for (uint it = 0u; it < 5u; ++it) {
        uint d = (it * 256u + tid) * 4u;
        float4 s = float4(*reinterpret_cast<device const bfloat4*>(sh_p + d));
        for (uint k = 0u; k < 6u; ++k)
            s += float4(*reinterpret_cast<device const bfloat4*>(pr_b + ulong(k) * D + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);
        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        xp[d>>2u]=xv;
        sum_sq_x += dot(xv, xv);
    }


    float hsum=simd_sum(sum_sq_h);
    float xsum=simd_sum(sum_sq_x);
    if((tid&31u)==0u){
        device float2* totals=(device float2*)(tmp+m*5248u+5120u);
        totals[tid>>5u]=float2(hsum,xsum);
    }
}

kernel void rs_finish_8(device const float* tmp [[buffer(0)]],
                     device const bfloat4* weights [[buffer(1)]],
                     device bfloat4* out [[buffer(2)]],
                     device float* rms [[buffer(3)]],
                     uint2 tg [[thread_position_in_grid]]){
    uint m=tg.y;
    device const float2* totals=(device const float2*)(tmp+m*5248u+5120u);
    
    float th=0.f,tx=0.f;
    #pragma unroll
    for(uint i=0;i<8u;i++){float2 a=totals[i];th+=a.x;tx+=a.y;}

    if(tg.x==0u)rms[m]=rsqrt(th/20480.f+1e-20f);
    float inv=rsqrt(tx/5120.f+1e-20f);
    float4 xx=((device const float4*)(tmp+5248u*m))[tg.x];
    out[m*1280u+tg.x]=bfloat4(float4(weights[tg.x])*(xx*inv));
}








constant half vals77[256]={1.375h,1.5h,1.625h,1.75h,1.875h,2.0h,2.25h,2.5h,2.75h,3.0h,3.25h,3.5h,3.75h,4.0h,4.5h,5.0h,5.5h,6.0h,6.5h,7.0h,7.5h,8.0h,9.0h,10.0h,11.0h,12.0h,13.0h,14.0h,15.0h,16.0h,18.0h,20.0h,22.0h,24.0h,26.0h,28.0h,30.0h,32.0h,36.0h,40.0h,44.0h,48.0h,52.0h,56.0h,60.0h,64.0h,72.0h,80.0h,88.0h,96.0h,104.0h,112.0h,120.0h,128.0h,144.0h,160.0h,176.0h,192.0h,208.0h,224.0h,240.0h,256.0h,288.0h,320.0h,-1.375h,-1.5h,-1.625h,-1.75h,-1.875h,-2.0h,-2.25h,-2.5h,-2.75h,-3.0h,-3.25h,-3.5h,-3.75h,-4.0h,-4.5h,-5.0h,-5.5h,-6.0h,-6.5h,-7.0h,-7.5h,-8.0h,-9.0h,-10.0h,-11.0h,-12.0h,-13.0h,-14.0h,-15.0h,-16.0h,-18.0h,-20.0h,-22.0h,-24.0h,-26.0h,-28.0h,-30.0h,-32.0h,-36.0h,-40.0h,-44.0h,-48.0h,-52.0h,-56.0h,-60.0h,-64.0h,-72.0h,-80.0h,-88.0h,-96.0h,-104.0h,-112.0h,-120.0h,-128.0h,-144.0h,-160.0h,-176.0h,-192.0h,-208.0h,-224.0h,-240.0h,-256.0h,-288.0h,-320.0h,352.0h,384.0h,416.0h,448.0h,0.0h,0.0h,0.001953125h,0.00390625h,0.005859375h,0.0078125h,0.009765625h,0.01171875h,0.013671875h,0.015625h,0.017578125h,0.01953125h,0.021484375h,0.0234375h,0.025390625h,0.02734375h,0.029296875h,0.03125h,0.03515625h,0.0390625h,0.04296875h,0.046875h,0.05078125h,0.0546875h,0.05859375h,0.0625h,0.0703125h,0.078125h,0.0859375h,0.09375h,0.1015625h,0.109375h,0.1171875h,0.125h,0.140625h,0.15625h,0.171875h,0.1875h,0.203125h,0.21875h,0.234375h,0.25h,0.28125h,0.3125h,0.34375h,0.375h,0.40625h,0.4375h,0.46875h,0.5h,0.5625h,0.625h,0.6875h,0.75h,0.8125h,0.875h,0.9375h,1.0h,1.125h,1.25h,-352.0h,-384.0h,-416.0h,-448.0h,-0.0h,-0.0h,-0.001953125h,-0.00390625h,-0.005859375h,-0.0078125h,-0.009765625h,-0.01171875h,-0.013671875h,-0.015625h,-0.017578125h,-0.01953125h,-0.021484375h,-0.0234375h,-0.025390625h,-0.02734375h,-0.029296875h,-0.03125h,-0.03515625h,-0.0390625h,-0.04296875h,-0.046875h,-0.05078125h,-0.0546875h,-0.05859375h,-0.0625h,-0.0703125h,-0.078125h,-0.0859375h,-0.09375h,-0.1015625h,-0.109375h,-0.1171875h,-0.125h,-0.140625h,-0.15625h,-0.171875h,-0.1875h,-0.203125h,-0.21875h,-0.234375h,-0.25h,-0.28125h,-0.3125h,-0.34375h,-0.375h,-0.40625h,-0.4375h,-0.46875h,-0.5h,-0.5625h,-0.625h,-0.6875h,-0.75h,-0.8125h,-0.875h,-0.9375h,-1.0h,-1.125h,-1.25h};
constant uint bits77[16]={0u,128u,32768u,32896u,8388608u,8388736u,8421376u,8421504u,2147483648u,2147483776u,2147516416u,2147516544u,2155872256u,2155872384u,2155905024u,2155905152u};
// Keep the E4M3 table exactly. Only its lookup indices are permuted.
template<uint variant>
inline uint4 read77(device const uint2* data,device const uint2* meta,uint i,uint l,uint groups){
    uint t=i>>5u;
    device const uint2* p=data+56u*t;
    uint2 head=meta[t];
    uint2 a=p[l];
    uint c=((device const uint*)(p+32u))[l];
    uint d=((device const ushort*)(p+48u))[l];
    const uint m=0x40404040u;
    const uint t0=(d&255u)|((d&0xff00u)<<8u);
    const uint f=((a.x&m)<<1u)|((a.y&m)>>1u)|((c&m)>>2u)|(t0&0x000f000fu)|((t0&0x00f000f0u)<<4u);
    const uint4 g=uint4(a,c,f);
    device const ushort* stream=(device const ushort*)(meta+groups);
    uint tag=0u;
    uint idx=head.y+popcount(head.x & ((1u<<l)-1u));
    if(variant&1u)tag=((head.x>>l)&1u)*stream[idx];
    else if(head.x&(1u<<l))tag=stream[idx];
    uint4 z=g|0x40404040u;
    uint4 flag=(uint4(tag,tag>>4u,tag>>8u,tag>>12u)&15u);
    flag=(flag*0x08102040u)&0x40404040u;
    return z^flag;
}
inline uint word77(uint v){return v;}
template<uint V> inline half4 lut131(uint a){
    if(V<2)return lut_h4_v7(a);
    ushort4 x=ushort4(as_type<uchar4>(a));
    ushort4 b=x<<7;
    ushort4 z=b+(b&ushort4(0x4000));
    // Multiplication maps both normals and subnormals exactly. Reject
    // reserved codes during view validation for the unchecked path.
    if(V<4)return as_type<half4>(z)*256.h;
    if(V<6)return full24_a(a);
    if(V<8){
        ushort4 q=ushort4(as_type<uchar4>(a&0x7f7f7f7fu))<<7;
        q|=(x&ushort4(128))<<8;
        return as_type<half4>(q)*256.h;
    }
    uint2 z2=uint2(a,a>>8u)&0x00ff00ffu;
    z2<<=7u;
    z2+=z2&0x40004000u;
    half4 result=as_type<half4>(z2);
    return result.xzyw*256.h;
}
kernel void analyze78(device const uint2* src [[buffer(0)]],device uint2* packed [[buffer(1)]],
                      device uint2* desc [[buffer(2)]],device ushort* tmp [[buffer(3)]],
                      constant uint2& dims [[buffer(4)]],uint i [[thread_position_in_grid]],
                      uint l [[thread_index_in_simdgroup]]){
    uint k=dims.x>>3u,t=i>>5u;
    uint off=i/k*(k*2u)+i%k;
    uint4 v=uint4(src[off],src[off+k]);
    uint q[4]={};uint flags=0;
    #pragma unroll
    for(uint j=0;j<16;j++){
        uint a=(v[j>>2u]>>(8u*(j&3u)))&255u;
        uint r=(a^64u)&127u;
        uint c=a&191u;
        if(j<12)q[j>>2u]|=c<<(8u*(j&3u));
        else {
            q[0]|=((c&128u)>>1u)<<(8u*(j&3u));
            q[1]|=((c&32u)<<1u)<<(8u*(j&3u));
            q[2]|=((c&16u)<<2u)<<(8u*(j&3u));
            q[3]|=(c&15u)<<(4u*(j&3u));
        }
        flags|=(r>>6u)<<j;
    }
    device uint* out=(device uint*)(packed+56u*t);
    out[l*2u]=q[0];
    out[l*2u+1u]=q[1];
    out[l+64u]=q[2];
    ((device ushort*)(out+96u))[l]=ushort(q[3]);
    tmp[i]=ushort(flags);
    uint mask=simd_sum(flags?(1u<<l):0u);
    if(l==0u)desc[t]=uint2(mask,0u);
}
kernel void compact78(device const uint2* desc [[buffer(0)]],device const ushort* tmp [[buffer(1)]],
                      device uint2* meta [[buffer(2)]],constant uint2& dims [[buffer(3)]],
                      uint i [[thread_position_in_grid]],uint l [[thread_index_in_simdgroup]]){
    uint2 h=desc[i>>5u];
    if(!l)meta[i>>5u]=h;
    device ushort* stream=(device ushort*)(meta+dims.y);
    if(h.x&(1u<<l))stream[h.y+popcount(h.x&((1u<<l)-1u))]=tmp[i];
    if(i==0u){
        uint2 last=desc[dims.y-1u];
        stream[last.y+popcount(last.x)]=0;
    }
}
kernel void verify78(device const uint2* src [[buffer(0)]],device const uint2* packed [[buffer(1)]],
                      device const uint2* meta [[buffer(2)]],device atomic_uint* errors [[buffer(3)]],
                      constant uint2& dims [[buffer(4)]],uint i [[thread_position_in_grid]],
                      uint l [[thread_index_in_simdgroup]]){
    uint k=dims.x>>3u;
    uint off=i/k*(k*2u)+i%k;
    uint4 z=read77<0>(packed,meta,i,l,dims.y);
    uint4 a=uint4(word77(z.x),word77(z.y),word77(z.z),word77(z.w));
    if(any(a!=uint4(src[off],src[off+k])) ||
       any(as_type<uchar4>(a.x&0x7f7f7f7fu)==uchar4(127)) || any(as_type<uchar4>(a.y&0x7f7f7f7fu)==uchar4(127)) ||
       any(as_type<uchar4>(a.z&0x7f7f7f7fu)==uchar4(127)) || any(as_type<uchar4>(a.w&0x7f7f7f7fu)==uchar4(127)))atomic_fetch_add_explicit(errors,1u,memory_order_relaxed);
}
// Fixed-size matrix products for checkpoint E4M3 weights. Every lane keeps
// its consecutive group of eight and reduces in the original order.
template<uint M,uint R,uint K,uint N,uint U,bool early,uint V>
inline void dense78(device const bfloat* x,device const uint2* packed,device const uint2* meta,device const uchar* s,
                    thread float (&acc)[R][M],uint l,uint rb,uint base){
    #pragma unroll
    for(uint r=0;r<R;r++)
        #pragma unroll
        for(uint m=0;m<M;m++)acc[r][m]=0.f;
    for(uint kb=0;kb<K;kb+=256u*U){
        #pragma unroll
        for(uint u=0;u<U;u++){
            if(kb+u*256u>=K)break;
            uint k=kb+u*256u+l*8u;
            float scale=decode_e8m0(s[(rb>>5u)*(K>>5u)+(k>>5u)]);
            half4 xl[M],xh[M],wl[R],wh[R];
            if(early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                }
            }
            #pragma unroll
            for(uint r=0;r<R;r+=2){
                uint i=((rb+r)*K>>4u)+(k>>3u);
                uint4 v=read77<V>(packed,meta,i,l,N*K/512u);
                wl[r]=lut131<V>(v.x);wh[r]=lut131<V>(v.y);
                wl[r+1]=lut131<V>(v.z);wh[r+1]=lut131<V>(v.w);
                if(early){
                    #pragma unroll
                    for(uint m=0;m<M;m++){
                        acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                        acc[r+1][m]+=float(dot(xl[m],wl[r+1])+dot(xh[m],wh[r+1]));
                    }
                }
            }
            if(!early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                    #pragma unroll
                    for(uint r=0;r<R;r++)acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                }
            }
        }
    }
}

kernel void dense78_query_1_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=1,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense78_query_2_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=2,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense78_query_3_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=3,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense78_query_4_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=4,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense78_query_5_4_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=5,R=4,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense78_query_6_4_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=4,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense78_query_7_4_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=7,R=4,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}

kernel void dense78_group_1_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=1,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_group_2_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=2,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_group_3_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=3,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_group_4_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=4,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_group_5_4_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=5,R=4,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_group_6_4_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=4,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_group_7_4_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=7,R=4,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_project_1_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=1,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_project_2_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=2,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_project_3_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=3,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_project_4_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=4,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_project_5_4_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=5,R=4,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_project_6_4_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=6,R=4,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

kernel void dense78_project_7_4_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=7,R=4,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}


// Decode a full expert once across all rows routed to it. K is known
// per projection. Input/weight lanes use the checkpoint's native order.
template<uint R,uint U,uint C,bool Gate,bool pre,bool short69>
inline void band69(device const bfloat* X,
                  device const uchar* W1,device const uchar* S1,
                  device const uchar* W3,device const uchar* S3,
                  device const DedupExp& D,device bfloat* out,
                  constant MoeParams& P,uint l,uint rb,uint coff) {
    constexpr uint K=Gate?5120:2304;
    constexpr uint N=Gate?2304:5120;
    constexpr uint Z=Gate?R*2:R;
    float acc[Z][C];
    device const bfloat* xp[C];
    const uint base=Gate && P.topk==3?111u:112u;
    const uint er=D.exp_id*N+rb;
    #pragma unroll
    for(uint i=0;i<C;i++){
        xp[i]=X+(Gate?D.tok[coff+i]:D.pair_id[coff+i])*K;
        #pragma unroll
        for(uint r=0;r<Z;r++)acc[r][i]=0.f;
    }
    for(uint off=0;off<K;off+=256u*U){
        #pragma unroll
        for(uint u=0;u<U;u++){
            if(off+256u*u>=K)break;
            const uint k=off+256u*u+8u*l;
            half4 ax[C],bx[C],wa[Z],wb[Z];
            float sc[Z];
            if(pre){
                #pragma unroll
                for(uint i=0;i<C;i++){
                    device const bfloat4* ptr=(device const bfloat4*)(xp[i]+k);
                    ax[i]=half4(float4(ptr[0]));bx[i]=half4(float4(ptr[1]));
                }
            }
            #pragma unroll
            for(uint r=0;r<Z;r++){
                uint y=er+(r%R);
                uint si=(rb+(r%R))*(K>>5)+(k>>5);
                uint wi=y*(K>>1)+(k>>1);
                uchar4 q=*(device const uchar4*)((r>=R?W3:W1)+wi);
                device const uchar* src=r>=R?S3:S1;
                uint power=short69?(119u+((uint(src[si>>2])>>((si&3u)*2u))&3u)):(112u+((uint(src[si>>1])>>((si&1u)*4u))&15u));
                sc[r]=as_type<float>(power<<23);
                wa[r]=half4(FP4_PAIR_LUT[q.x],FP4_PAIR_LUT[q.y]);
                wb[r]=half4(FP4_PAIR_LUT[q.z],FP4_PAIR_LUT[q.w]);
                if(pre){
                    #pragma unroll
                    for(uint i=0;i<C;i++)
                        acc[r][i]+=(float(dot(ax[i],wa[r]))+float(dot(bx[i],wb[r])))*sc[r];
                }
            }
            if(!pre){
                #pragma unroll
                for(uint i=0;i<C;i++){
                    device const bfloat4* ptr=(device const bfloat4*)(xp[i]+k);
                    ax[i]=half4(float4(ptr[0]));bx[i]=half4(float4(ptr[1]));
                    #pragma unroll
                    for(uint r=0;r<Z;r++)
                        acc[r][i]+=(float(dot(ax[i],wa[r]))+float(dot(bx[i],wb[r])))*sc[r];
                }
            }
        }
    }
    #pragma unroll
    for(uint i=0;i<C;i++){
        #pragma unroll
        for(uint r=0;r<R;r++){
            float g=simd_sum(acc[r][i]);
            float y=Gate?simd_sum(acc[(r+R)%Z][i]):0.f;
            if(l==0){
                if(Gate){
                    g=min(g,10.f);y=clamp(y,-10.f,10.f);
                    g=(g/(1.f+exp(-g)))*y*D.w[coff+i];
                }
                out[D.pair_id[coff+i]*N+rb+r]=bfloat(g);
            }
        }
    }
}

kernel void s69_w13_2_2_6_1(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
             device const DedupExp* d [[buffer(5)]],device bfloat* out [[buffer(6)]],
             constant MoeParams& p [[buffer(7)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(8)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*2u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count,off=0;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31) {
    while(rem){
        if(rem>=6u){band69<2,2,6,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=6u;rem-=6u;}
        else if(rem>=5u){band69<2,2,5,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=5u;rem-=5u;}
        else if(rem>=4u){band69<2,2,4,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){band69<2,2,3,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){band69<2,2,2,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){band69<2,2,1,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
    }else{
    while(rem){
        if(rem>=6u){band69<2,2,6,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=6u;rem-=6u;}
        else if(rem>=5u){band69<2,2,5,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=5u;rem-=5u;}
        else if(rem>=4u){band69<2,2,4,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){band69<2,2,3,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){band69<2,2,2,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){band69<2,2,1,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
    }
}

kernel void s69_w2_4_1_4_1(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             
             device const DedupExp* d [[buffer(3)]],device bfloat* out [[buffer(4)]],
             constant MoeParams& p [[buffer(5)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(6)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*4u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count,off=0;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31) {
    while(rem){
        if(rem>=4u){band69<4,1,4,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){band69<4,1,3,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){band69<4,1,2,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){band69<4,1,1,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
    }else{
    while(rem){
        if(rem>=4u){band69<4,1,4,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){band69<4,1,3,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){band69<4,1,2,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){band69<4,1,1,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
    }
}


// These rows were already scored and rejected at the preceding step.
// Construct an independent temporary key. Never publish it in the KV cache.
kernel void mark66(device const bfloat4 *in [[buffer(0)]],
                   device const float4 *direction [[buffer(1)]],
                   device bfloat4 *out [[buffer(2)]],uint2 c [[thread_position_in_grid]]){
    uint index=c.y*1280u+c.x;
    out[index]=bfloat4(float4(in[index])+direction[c.x]);
}
kernel void aux66(device const bfloat4 *in [[buffer(0)]],
                  device const bfloat4 *norm [[buffer(1)]],
                  device const float *freqs [[buffer(2)]],
                  device bfloat4 *out [[buffer(3)]],
                  device const float4 *params [[buffer(4)]],
                  constant uint& pos [[buffer(5)]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint m [[threadgroup_position_in_grid]]){
    uint k=m*128u+tid;
    float4 x=float4(in[k]);
    float sq=simd_sum(dot(x,x));
    threadgroup float sum[4];
    if(!(tid&31u))sum[tid>>5u]=sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!tid)sum[0]=rsqrt((sum[0]+sum[1]+sum[2]+sum[3])/512.f+1.e-20f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bfloat4 v=bfloat4(float4(norm[tid])*(x*sum[0]));
    float4 y=float4(bfloat4(float4(v)*params[tid]+params[128u+tid]));
    if(tid>=112u){
        device const float* f=freqs+(pos+m)*64u+(tid-112u)*4u;
        y=float4(y.x*f[0]-y.y*f[1],y.x*f[1]+y.y*f[0],
                 y.z*f[2]-y.w*f[3],y.z*f[3]+y.w*f[2]);
    }
    out[k]=bfloat4(y);
}

kernel void dspark_aux66(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* blk_kv   [[buffer(2)]],
    device const float*  sink     [[buffer(3)]],
    device const float*  freqs    [[buffer(4)]], // [max_seq, 64] interleaved (cos, sin)
    device bfloat*       O        [[buffer(5)]],
    constant AttnParams& P        [[buffer(6)]],
    device const bfloat* aux66 [[buffer(7)]],
    device const float* bias66 [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    uint win_start = (P.start_pos + 1u > P.win_size) ? (P.start_pos + 1u - P.win_size) : 0u;
    for (uint pos = win_start; pos <= P.start_pos; ++pos) {
        device const bfloat* kp = win_kv + ulong(pos & 255u) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    uint b_end = (m < 5u) ? min(P.M, 5u) : ((m < 7u) ? min(P.M, 7u) : ((m < 9u) ? min(P.M, 9u) : P.M));
    for (uint b = 0u; b < P.stop_at; ++b) {
        device const bfloat* kp = aux66 + ulong(b) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        score+=bias66[(m*64u+h)*3u+b];
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    for (uint b = 0u; b < b_end; ++b) {
        device const bfloat* kp = blk_kv + ulong(b) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    l_sum += exp2((sink[h] - m_max) * LOG2E);
    float inv_l = 1.0f / l_sum;
    a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;

    // Inline inverse RoPE on the last 64 dims (lanes 28..31 -> dims 448..511), pos = start_pos + 1 + m!
    if (lane >= 28u) {
        uint pos_o = P.start_pos + 1u + m;
        device const float* fp = freqs + ulong(pos_o) * 64u + (lane - 28u) * 16u;
        auto inv_rot4 = [](float4 v, device const float* f) -> float4 {
            float c0 = f[0], s0 = f[1], c1 = f[2], s1 = f[3];
            return float4(v.x * c0 + v.y * s0, -v.x * s0 + v.y * c0,
                          v.z * c1 + v.w * s1, -v.z * s1 + v.w * c1);
        };
        a0 = inv_rot4(a0, fp + 0u);
        a1 = inv_rot4(a1, fp + 4u);
        a2 = inv_rot4(a2, fp + 8u);
        a3 = inv_rot4(a3, fp + 12u);
    }
    device bfloat* op = O + (ulong(m) * P.H + h) * 512u + lane * 16u;
    *reinterpret_cast<device bfloat4*>(op + 0u)  = bfloat4(a0);
    *reinterpret_cast<device bfloat4*>(op + 4u)  = bfloat4(a1);
    *reinterpret_cast<device bfloat4*>(op + 8u)  = bfloat4(a2);
    *reinterpret_cast<device bfloat4*>(op + 12u) = bfloat4(a3);
}

// Select the actual highest 512 scores. Resolve equal scores in favor of
// earlier positions and emit positions in ascending order for reproducible
// attention reductions. Each histogram pass fixes more bits of the cutoff.
kernel void idx93_1024_11_1_1_0(
    device const float* scores [[buffer(0)]],device int* indices [[buffer(1)]],
    constant IndexerParams& P [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],uint m [[threadgroup_position_in_grid]]
) {
    const uint depth=(P.trunk_len && m>=P.trunk_len)?P.leaf_depth:m;
    const uint n=min((P.start_pos+depth+1u)/P.ratio,P.comp_len), k=P.topk;
    device int* out=indices+ulong(m)*k;
    if(n<=k) {
        for(uint i=tid;i<k;i+=1024u)out[i]=i<n?int(i):-1;
        return;
    }
    device const float* row=scores+ulong(m)*P.comp_len;
    threadgroup atomic_uint hist[2048];
    threadgroup uint2 block[32];
    threadgroup uint4 select93;
    uint mask=0u,prefix=0u,remaining=k;
    for(uint pass=0u;pass<3u;pass++) {
        const uint shift=uint(max(0,32-int((pass+1u)*11u)));
        const uint radixMask=(2047u & (~mask>>shift));
        for(uint i=tid;i<2048u;i+=1024u)
            atomic_store_explicit(&hist[i],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<n;i+=1024u) {
            uint key=float_to_sortable_v6(row[i]);
            if((key&mask)==prefix){
                uint bucket=(key>>shift)&radixMask;
                atomic_fetch_add_explicit(&hist[bucket],1u,memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint at=2047u-tid*2u;
        uint counts[2],sum=0;
        #pragma unroll
        for(uint j=0;j<2;j++) {
            uint c=0u;
            #pragma unroll
            for(uint u=0;u<1u;u++) c+=atomic_load_explicit(&hist[(at-j)*1u+u],memory_order_relaxed);
            counts[j]=c;sum+=c;
        }
        uint before=simd_prefix_exclusive_sum(sum);
        if(lane==31u)block[sg].x=before+sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint preceding=lane<sg?block[lane].x:0u;
        before+=simd_sum(preceding);
        if(before<remaining && before+sum>=remaining) {
            #pragma unroll
            for(uint j=0;j<2;++j) {
                if(before<remaining && before+counts[j]>=remaining)
                    select93=uint4(at-j,remaining-before,counts[j],0u);
                before+=counts[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint4 ch=select93;
        prefix|=ch.x<<shift;
        mask|=radixMask<<shift;
        remaining=ch.y;
        if(ch.z==remaining) break;
    }
    // Deterministic parallel compaction over contiguous portions of the row.
    const uint span=(n+1023u)/1024u,start=span*tid,end=min(n,start+span);
    uint above=0,equal=0;
    for(uint i=start;i<end;++i) {
        uint key=float_to_sortable_v6(row[i]);
        above+=uint(key>prefix);equal+=uint(key==prefix);
    }
    uint ab=simd_prefix_exclusive_sum(above),eq=simd_prefix_exclusive_sum(equal);
    if(lane==31u)block[sg]=uint2(ab+above,eq+equal);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 prior=lane<sg?block[lane]:uint2(0u);
    ab+=simd_sum(prior.x);eq+=simd_sum(prior.y);
    uint write=ab+min(eq,remaining);
    for(uint i=start;i<end;++i) {
        uint key=float_to_sortable_v6(row[i]);
        bool retain=key>prefix || (key==prefix && eq<remaining);
        eq+=uint(key==prefix);
        if(retain && write<k)out[write++]=int(i);
    }
}


inline device const bfloat* fullKey94(constant AttnParams& P,uint m,uint ki,
                device const bfloat* win,device const bfloat* kv,device const int* index,
                device const bfloat* alt) {
    const bool leaf=P.trunk_len!=0 && m>=P.trunk_len;
    if(ki<128u) {
        uint pos=P.start_pos+(leaf?P.leaf_depth:m);
        uint slot=leaf && ki==127u?P.start_pos+m:pos-127u+ki;
        return win+(slot&255u)*512u;
    }
    const uint z=uint(index[m*512u+ki-128u]);
    if(leaf && z==P.alt_comp_pos)return alt+(m-P.trunk_len)*512u;
    return kv+ulong(z)*512u;
}
template<uint R,uint H>
inline void q94_2_1_8_2_0_0body(device const bfloat* Q,device const bfloat* win,device const bfloat* kv,
                       device const int* idx,device const bfloat* alt,device float* S,
                       constant AttnParams& P,uint l,uint3 g){
    uint m=g.z,base=g.x*R*8u,h=g.y*H*8u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 scores[R][H];
    device const bfloat* row[R];
    #pragma unroll
    for(uint i=0;i<R;i++){
        row[i]=fullKey94(P,m,base+8u*i+r,win,kv,idx,alt);
        #pragma unroll
        for(uint j=0;j<H;j++)scores[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    #pragma clang loop unroll_count(8)
    for(uint d=0;d<512u;d+=8u){
        simdgroup_matrix<bfloat,8,8> q[H];
        #pragma unroll
        for(uint j=0;j<H;j++){
            device const bfloat* qp=Q+((m*64u+h+j*8u+c)*512u+d+r);
            q[j].thread_elements()[0]=qp[0];
            q[j].thread_elements()[1]=qp[512];
        }
        #pragma unroll
        for(uint i=0;i<R;i++){
            simdgroup_matrix<bfloat,8,8> k;
            bfloat2 v=*(device const bfloat2*)(row[i]+d+c);
            k.thread_elements()[0]=v.x;
            k.thread_elements()[1]=v.y;
            #pragma unroll
            for(uint j=0;j<H;j++)simdgroup_multiply_accumulate(scores[i][j],k,q[j],scores[i][j]);
        }
    }
    #pragma unroll
    for(uint i=0;i<R;i++){
        uint key=base+8u*i+r;
        #pragma unroll
        for(uint j=0;j<H;j++){
            device float* p=S+(m*64u+h+8u*j+c)*640u+key;
            p[0]=scores[i][j].thread_elements()[0]*P.scale;
            p[640]=scores[i][j].thread_elements()[1]*P.scale;
        }
    }
}

kernel void q94_2_1_8_2_0_0(device const bfloat* Q [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device float* S [[buffer(5)]],constant AttnParams& P [[buffer(6)]],uint l [[thread_index_in_simdgroup]],uint3 t [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]]){
    uint3 g=uint3(t.x,t.y,t.z);
    g.x=g.x*2u+sg;
    if(g.x<40u)q94_2_1_8_2_0_0body<2,1>(Q,win,kv,idx,alt,S,P,l,g);
}
template<uint H,uint D,uint G>
inline void v94_2_2_5_1_0body(device const float* S,device const bfloat* win,device const bfloat* kv,
                        device const int* idx,device const bfloat* alt,device const float* freqs,
                        device bfloat* O,constant AttnParams& P,uint l,uint3 g,uint sg,threadgroup float2* partial){
    uint m=g.z,base=g.x*D*8u,h=g.y*H*8u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 acc[H][D];
    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++)acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    constexpr uint N=640u;
    #pragma clang loop unroll_count(5)
    for(uint k=8u*sg;k<N;k+=8u*G){
        device const bfloat* kp=fullKey94(P,m,k+r,win,kv,idx,alt);
        simdgroup_float8x8 v[D];
        #pragma unroll
        for(uint j=0;j<D;j++){
            bfloat2 x=*(device const bfloat2*)(kp+base+j*8u+c);
            v[j].thread_elements()[0]=float(x.x);
            v[j].thread_elements()[1]=float(x.y);
        }
        #pragma unroll
        for(uint i=0;i<H;i++){
            simdgroup_float8x8 p;
            float2 y=*(device const float2*)(S+((m*64u+h+i*8u+r)*640u+k+c));
            p.thread_elements()[0]=y.x;
            p.thread_elements()[1]=y.y;
            #pragma unroll
            for(uint j=0;j<D;j++)simdgroup_multiply_accumulate(acc[i][j],p,v[j],acc[i][j]);
        }
    }

    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++){
            uint off=((i*D+j)*G+sg)*32u+l;
            partial[off]=float2(acc[i][j].thread_elements()[0],acc[i][j].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos=P.start_pos+(P.trunk_len!=0 && m>=P.trunk_len?P.leaf_depth:m);
    for(uint pair=sg;pair<H*D;pair+=G){
        uint i=pair/D,j=pair%D;
        uint d=base+j*8u+c;
        float2 v(0.f);
        #pragma unroll
        for(uint a=0;a<G;a++)v+=partial[(pair*G+a)*32u+l];
        float2 rot=d>=448u?*(device const float2*)(freqs+pos*64u+d-448u):float2(1,0);
        float2 z=float2(v.x*rot.x+v.y*rot.y,v.y*rot.x-v.x*rot.y);
        *(device bfloat2*)(O+(m*64u+h+8u*i+r)*512u+d)=bfloat2(z);
    }
}


kernel void v94_2_2_5_1_0(device const float* S [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device const float* freqs [[buffer(5)]],device bfloat* O [[buffer(6)]],constant AttnParams& P [[buffer(7)]],uint l [[thread_index_in_simdgroup]],uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float2 part[1024];
    v94_2_2_5_1_0body<2,2,8>(S,win,kv,idx,alt,freqs,O,P,l,g.yxz,sg,part);
}


inline device const bfloat* key101(constant AttnParams& P, uint m, uint ki,
                device const bfloat* win,device const bfloat* kv,device const int* index,
                device const bfloat* alt) {
    bool leaf=P.trunk_len!=0 && m>=P.trunk_len;
    uint pos=P.start_pos+(leaf?P.leaf_depth:m);
    uint cnt=min(pos+1u,128u);
    if(ki<128u) {
        if(ki>=cnt)return nullptr;
        uint slot=(leaf && ki+1u==cnt) ? P.start_pos+m : (pos+1u-cnt+ki);
        return win+(slot&255u)*512u;
    }
    uint j=ki-128u;
    // win_base_pos carries the compression ratio for direct ring reads.
    const uint z=j;
    if(z>=min(P.comp_len,(pos+1u)>>(P.win_base_pos-1u)))return nullptr;
    if(leaf && uint(z)==P.alt_comp_pos)return alt+(m-P.trunk_len)*512u;
    return kv+ulong(z)*512u;
}

kernel void partial100_4_0_0_0_0(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]],
    device const float*  freqs    [[buffer(5)]], // [max_seq, 64]
    device bfloat*       O        [[buffer(6)]],
    constant AttnParams& P        [[buffer(7)]],
    device const bfloat* alt_ckv  [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;

    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    uint cur_pos = is_leaf ? (P.start_pos + P.leaf_depth) : (P.start_pos + m);
    if(P.stop_at && cur_pos+1u>=P.stop_at)return;
    uint win_start = (cur_pos + 1u > P.win_size) ? (cur_pos + 1u - P.win_size) : 0u;

    uint win_mask = 255u;

    for (uint pos = win_start + sg; pos <= cur_pos; pos += 8u) {
        uint kv_slot = (is_leaf && pos == cur_pos) ? ((P.start_pos + m) & win_mask) : (pos & win_mask);
        device const bfloat* kp = win_kv + ulong(kv_slot) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E);
        float p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }

    {
        const uint nkeys=min(P.comp_len, (cur_pos+1u)>>(P.win_base_pos-1u));
        for(uint ci=sg;ci<nkeys;ci+=8u){
            device const bfloat* kp = (is_leaf && uint(ci) == P.alt_comp_pos) ? (alt_ckv + ulong(m - P.trunk_len) * 512u + lane * 16u) : (comp_kv + ulong(ci) * 512u + lane * 16u);
            float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
            float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
            float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
            float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
            float nm = max(m_max, score);
            float alpha = exp2((m_max - nm) * LOG2E);
            float p = exp2((score - nm) * LOG2E);
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
            m_max = nm;
        }
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 512];
    if (lane == 0u) { tg_m[sg] = m_max; tg_l[sg] = l_sum; }
    threadgroup float* my_o = tg_o + sg * 512u + lane * 16u;
    *reinterpret_cast<threadgroup float4*>(my_o + 0u)  = a0;
    *reinterpret_cast<threadgroup float4*>(my_o + 4u)  = a1;
    *reinterpret_cast<threadgroup float4*>(my_o + 8u)  = a2;
    *reinterpret_cast<threadgroup float4*>(my_o + 12u) = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        float g_max = sink[h];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) g_max = max(g_max, tg_m[s]);
        float g_l = exp2((sink[h] - g_max) * LOG2E);
        uint base=(sg*32u+lane)*4u;
        float4 o0(0.f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            float w = (tg_l[s] > 0.0f) ? exp2((tg_m[s] - g_max) * LOG2E) : 0.0f;
            g_l += tg_l[s] * w;
            threadgroup const float* so=tg_o+s*512u+base;
            o0+=(*reinterpret_cast<threadgroup const float4*>(so+0u))*w;
        }
        float inv_l=1.f/g_l;
        o0*=inv_l;
        if(base>=448u){
            device const float* fp=freqs+ulong(cur_pos)*64u+base-448u;
            auto inv_rot4 = [](float4 v, device const float* f) -> float4 {
                float c0=f[0], s0=-f[1], c1=f[2], s1=-f[3];
                return float4(v.x*c0 - v.y*s0, v.x*s0 + v.y*c0, v.z*c1 - v.w*s1, v.z*s1 + v.w*c1);
            };
            o0=inv_rot4(o0,fp+0u);
        }
        device bfloat* op=O+(ulong(m)*P.H+h)*512u+base;
        *reinterpret_cast<device bfloat4*>(op+0u)=bfloat4(o0);
    }
}
kernel void partial100_2_2_1_0_0(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* comp_kv  [[buffer(2)]],
    device const int*    comp_idx [[buffer(3)]],
    device const float*  sink     [[buffer(4)]],
    device const float*  freqs    [[buffer(5)]], // [max_seq, 64]
    device bfloat*       O        [[buffer(6)]],
    constant AttnParams& P        [[buffer(7)]],
    device const bfloat* alt_ckv  [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    constexpr float LOG2E = 1.4426950408889634f;

    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    uint cur_pos = is_leaf ? (P.start_pos + P.leaf_depth) : (P.start_pos + m);
    if(P.stop_at && cur_pos+1u>=P.stop_at)return;
    uint win_start=cur_pos-127u;
    #pragma unroll 2
    for(uint group=0;group<16;++group) {
        uint pos=win_start+group*8u+sg;
        uint kv_slot=(is_leaf && pos==cur_pos ? (P.start_pos+m) : pos)&255u;
        device const bfloat* kp = win_kv + ulong(kv_slot) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E);
        float p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }

    {
        const uint nkeys=min(P.comp_len, (cur_pos+1u)>>(P.win_base_pos-1u));
        #pragma unroll 2
        for(uint ci=sg;ci<nkeys;ci+=8u){
            device const bfloat* kp = (is_leaf && uint(ci) == P.alt_comp_pos) ? (alt_ckv + ulong(m - P.trunk_len) * 512u + lane * 16u) : (comp_kv + ulong(ci) * 512u + lane * 16u);
            float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
            float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
            float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
            float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
            float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
            float nm = max(m_max, score);
            float alpha = exp2((m_max - nm) * LOG2E);
            float p = exp2((score - nm) * LOG2E);
            l_sum = l_sum * alpha + p;
            a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
            m_max = nm;
        }
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 512];
    if (lane == 0u) { tg_m[sg] = m_max; tg_l[sg] = l_sum; }
    threadgroup float* my_o = tg_o + sg * 512u + lane * 16u;
    *reinterpret_cast<threadgroup float4*>(my_o + 0u)  = a0;
    *reinterpret_cast<threadgroup float4*>(my_o + 4u)  = a1;
    *reinterpret_cast<threadgroup float4*>(my_o + 8u)  = a2;
    *reinterpret_cast<threadgroup float4*>(my_o + 12u) = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        float g_max = sink[h];
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) g_max = max(g_max, tg_m[s]);
        float g_l = exp2((sink[h] - g_max) * LOG2E);
        uint base=(sg*32u+lane)*8u;
        float4 o0(0.f);
        float4 o1(0.f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            float w = (tg_l[s] > 0.0f) ? exp2((tg_m[s] - g_max) * LOG2E) : 0.0f;
            g_l += tg_l[s] * w;
            threadgroup const float* so=tg_o+s*512u+base;
            o0+=(*reinterpret_cast<threadgroup const float4*>(so+0u))*w;
            o1+=(*reinterpret_cast<threadgroup const float4*>(so+4u))*w;
        }
        float inv_l=1.f/g_l;
        o0*=inv_l;
        o1*=inv_l;
        if(base>=448u){
            device const float* fp=freqs+ulong(cur_pos)*64u+base-448u;
            auto inv_rot4 = [](float4 v, device const float* f) -> float4 {
                float c0=f[0], s0=-f[1], c1=f[2], s1=-f[3];
                return float4(v.x*c0 - v.y*s0, v.x*s0 + v.y*c0, v.z*c1 - v.w*s1, v.z*s1 + v.w*c1);
            };
            o0=inv_rot4(o0,fp+0u);
            o1=inv_rot4(o1,fp+4u);
        }
        device bfloat* op=O+(ulong(m)*P.H+h)*512u+base;
        *reinterpret_cast<device bfloat4*>(op+0u)=bfloat4(o0);
        *reinterpret_cast<device bfloat4*>(op+4u)=bfloat4(o1);
    }
}
template<uint R,uint H>
inline void q101_2_1_8_2_0body(device const bfloat* Q,device const bfloat* win,device const bfloat* kv,
                       device const int* idx,device const bfloat* alt,device float* S,
                       constant AttnParams& P,uint l,uint3 g){
    uint m=g.z,base=g.x*R*8u,h=g.y*H*8u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 scores[R][H];
    device const bfloat* row[R];
    #pragma unroll
    for(uint i=0;i<R;i++){
        row[i]=key101(P,m,base+8u*i+r,win,kv,idx,alt);
        #pragma unroll
        for(uint j=0;j<H;j++)scores[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    #pragma clang loop unroll_count(8)
    for(uint d=0;d<512u;d+=8u){
        simdgroup_matrix<bfloat,8,8> q[H];
        #pragma unroll
        for(uint j=0;j<H;j++){
            device const bfloat* qp=Q+((m*64u+h+j*8u+c)*512u+d+r);
            q[j].thread_elements()[0]=qp[0];
            q[j].thread_elements()[1]=qp[512];
        }
        #pragma unroll
        for(uint i=0;i<R;i++){
            simdgroup_matrix<bfloat,8,8> k;
            bfloat2 v=*(device const bfloat2*)((row[i]?row[i]:win)+d+c);
            k.thread_elements()[0]=v.x;
            k.thread_elements()[1]=v.y;
            #pragma unroll
            for(uint j=0;j<H;j++)simdgroup_multiply_accumulate(scores[i][j],k,q[j],scores[i][j]);
        }
    }
    #pragma unroll
    for(uint i=0;i<R;i++){
        uint key=base+8u*i+r;
        #pragma unroll
        for(uint j=0;j<H;j++){
            device float* p=S+(m*64u+h+8u*j+c)*640u+key;
            p[0]=row[i]?scores[i][j].thread_elements()[0]*P.scale:-1.e30f;
            p[640]=row[i]?scores[i][j].thread_elements()[1]*P.scale:-1.e30f;
        }
    }
}

kernel void q101_2_1_8_2_0(device const bfloat* Q [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device float* S [[buffer(5)]],constant AttnParams& P [[buffer(6)]],uint l [[thread_index_in_simdgroup]],uint3 t [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]]){
    uint3 g=uint3(t.x,t.y,t.z);
    g.x=g.x*2u+sg;
    if(g.x*16u<((P.topk_comp+128u+31u)&~31u))q101_2_1_8_2_0body<2,1>(Q,win,kv,idx,alt,S,P,l,g);
}

template<uint H,uint D,uint G>
inline void v101_2_2_2_1_0body(device const float* S,device const bfloat* win,device const bfloat* kv,
                        device const int* idx,device const bfloat* alt,device const float* freqs,
                        device bfloat* O,constant AttnParams& P,uint l,uint3 g,uint sg,threadgroup float2* partial){
    uint m=g.z,base=g.x*D*8u,h=g.y*H*8u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 acc[H][D];
    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++)acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    uint N=(P.topk_comp+128u+31u)&~31u;
    #pragma clang loop unroll_count(2)
    for(uint k=8u*sg;k<N;k+=8u*G){
        device const bfloat* kp=key101(P,m,k+r,win,kv,idx,alt);
        simdgroup_float8x8 v[D];
        #pragma unroll
        for(uint j=0;j<D;j++){
            bfloat2 x=*(device const bfloat2*)((kp?kp:win)+base+j*8u+c);
            v[j].thread_elements()[0]=float(x.x);
            v[j].thread_elements()[1]=float(x.y);
        }
        #pragma unroll
        for(uint i=0;i<H;i++){
            simdgroup_float8x8 p;
            float2 y=*(device const float2*)(S+((m*64u+h+i*8u+r)*640u+k+c));
            p.thread_elements()[0]=y.x;
            p.thread_elements()[1]=y.y;
            #pragma unroll
            for(uint j=0;j<D;j++)simdgroup_multiply_accumulate(acc[i][j],p,v[j],acc[i][j]);
        }
    }

    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++){
            uint off=((i*D+j)*G+sg)*32u+l;
            partial[off]=float2(acc[i][j].thread_elements()[0],acc[i][j].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos=P.start_pos+(P.trunk_len!=0 && m>=P.trunk_len?P.leaf_depth:m);
    for(uint pair=sg;pair<H*D;pair+=G){
        uint i=pair/D,j=pair%D;
        uint d=base+j*8u+c;
        float2 v(0.f);
        #pragma unroll
        for(uint a=0;a<G;a++)v+=partial[(pair*G+a)*32u+l];
        float2 rot=d>=448u?*(device const float2*)(freqs+pos*64u+d-448u):float2(1,0);
        float2 z=float2(v.x*rot.x+v.y*rot.y,v.y*rot.x-v.x*rot.y);
        *(device bfloat2*)(O+(m*64u+h+8u*i+r)*512u+d)=bfloat2(z);
    }
}


kernel void v101_2_2_2_1_0(device const float* S [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device const float* freqs [[buffer(5)]],device bfloat* O [[buffer(6)]],constant AttnParams& P [[buffer(7)]],uint l [[thread_index_in_simdgroup]],uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float2 part[1024];
    v101_2_2_2_1_0body<2,2,8>(S,win,kv,idx,alt,freqs,O,P,l,g.yxz,sg,part);
}

template<uint H,uint D,uint G>
inline void v101_4_2_2_0_0body(device const float* S,device const bfloat* win,device const bfloat* kv,
                        device const int* idx,device const bfloat* alt,device const float* freqs,
                        device bfloat* O,constant AttnParams& P,uint l,uint3 g,uint sg,threadgroup float2* partial){
    uint m=g.z,base=g.x*D*8u,h=g.y*H*8u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 acc[H][D];
    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++)acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    uint N=(P.topk_comp+128u+31u)&~31u;
    #pragma clang loop unroll_count(2)
    for(uint k=8u*sg;k<N;k+=8u*G){
        device const bfloat* kp=key101(P,m,k+r,win,kv,idx,alt);
        simdgroup_float8x8 v[D];
        #pragma unroll
        for(uint j=0;j<D;j++){
            bfloat2 x=*(device const bfloat2*)((kp?kp:win)+base+j*8u+c);
            v[j].thread_elements()[0]=float(x.x);
            v[j].thread_elements()[1]=float(x.y);
        }
        #pragma unroll
        for(uint i=0;i<H;i++){
            simdgroup_float8x8 p;
            float2 y=*(device const float2*)(S+((m*64u+h+i*8u+r)*640u+k+c));
            p.thread_elements()[0]=y.x;
            p.thread_elements()[1]=y.y;
            #pragma unroll
            for(uint j=0;j<D;j++)simdgroup_multiply_accumulate(acc[i][j],p,v[j],acc[i][j]);
        }
    }

    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++){
            uint off=((i*D+j)*G+sg)*32u+l;
            partial[off]=float2(acc[i][j].thread_elements()[0],acc[i][j].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos=P.start_pos+(P.trunk_len!=0 && m>=P.trunk_len?P.leaf_depth:m);
    for(uint pair=sg;pair<H*D;pair+=G){
        uint i=pair/D,j=pair%D;
        uint d=base+j*8u+c;
        float2 v(0.f);
        #pragma unroll
        for(uint a=0;a<G;a++)v+=partial[(pair*G+a)*32u+l];
        float2 rot=d>=448u?*(device const float2*)(freqs+pos*64u+d-448u):float2(1,0);
        float2 z=float2(v.x*rot.x+v.y*rot.y,v.y*rot.x-v.x*rot.y);
        *(device bfloat2*)(O+(m*64u+h+8u*i+r)*512u+d)=bfloat2(z);
    }
}


kernel void v101_4_2_2_0_0(device const float* S [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device const float* freqs [[buffer(5)]],device bfloat* O [[buffer(6)]],constant AttnParams& P [[buffer(7)]],uint l [[thread_index_in_simdgroup]],uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float2 part[2048];
    v101_4_2_2_0_0body<4,2,8>(S,win,kv,idx,alt,freqs,O,P,l,g,sg,part);
}


// Only read the row pair already chosen and rejected at the preceding step.
// Four independent similarities share the first embedding dispatch.
kernel void compare107(device const bfloat4 *input [[buffer(0)]],
                       device const bfloat4 *output [[buffer(1)]],
                       device const bfloat4 *mkinput [[buffer(2)]],
                       device const bfloat4 *mkoutput [[buffer(3)]],
                       device float *similarity [[buffer(4)]],
                       constant uint2 &pair [[buffer(5)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint g [[threadgroup_position_in_grid]]){
    device const bfloat4 *src=g==0?input:(g==1?output:(g==2?mkinput:mkoutput));
    uint length=g<2u?1280u:64u;
    float3 v=0;
    for(uint j=tid;j<length;j+=256u){
        float4 a=float4(src[pair.x*length+j]),b=float4(src[pair.y*length+j]);
        v+=float3(dot(a,a),dot(b,b),dot(a,b));
    }
    threadgroup float3 st[8];
    v=simd_sum(v);
    if(!(tid&31u))st[tid/32u]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<32u){
        v=simd_sum(tid<8u?st[tid]:float3(0));
        if(!tid)similarity[g]=4.f*v.z*rsqrt((v.x+length*4.e-12f)*(v.y+length*4.e-12f));
    }
}
// Build all three small bias arrays concurrently with the initial norms.
kernel void bias107(device const float *similarity [[buffer(0)]],
                    device const float *base [[buffer(1)]],
                    device float *adjusted [[buffer(2)]],
                    constant uint &extra [[buffer(3)]],
                    uint i [[thread_position_in_grid]]){
    uint l=i/2112u;
    uint offset=(l*192u+(i%192u))*6u;
    device const float *d=base+6336u+offset;
    float shift=d[0]*float(extra>1u)+d[1];
    for(uint j=0;j<4u;++j)shift+=d[j+2u]*similarity[j];
    adjusted[i]=base[i]+shift;
}


kernel void draft114_8_4_4_0(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* win_kv   [[buffer(1)]],
    device const bfloat* blk_kv   [[buffer(2)]],
    device const float*  sink     [[buffer(3)]],
    device const float*  freqs    [[buffer(4)]], // [max_seq, 64] interleaved (cos, sin)
    device bfloat*       O        [[buffer(5)]],
    constant AttnParams& P        [[buffer(6)]],
    device const bfloat* aux66 [[buffer(7)]],
    device const float* bias66 [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    device const bfloat* qp = Q + (ulong(m) * P.H + h) * 512u + lane * 16u;
    const float sc = P.scale;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u))  * sc;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u))  * sc;
    float4 q2 = float4(*reinterpret_cast<device const bfloat4*>(qp + 8u))  * sc;
    float4 q3 = float4(*reinterpret_cast<device const bfloat4*>(qp + 12u)) * sc;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    uint win_start = (P.start_pos + 1u > P.win_size) ? (P.start_pos + 1u - P.win_size) : 0u;
    #pragma clang loop unroll_count(4)
    for (uint pos = win_start+sg; pos <= P.start_pos; pos+=8u) {
        device const bfloat* kp = win_kv + ulong(pos & 255u) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    uint b_end = (m < 5u) ? min(P.M, 5u) : ((m < 7u) ? min(P.M, 7u) : ((m < 9u) ? min(P.M, 9u) : P.M));
    for (uint b = sg; b < P.stop_at; b+=8u) {
        device const bfloat* kp = aux66 + ulong(b) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        score+=bias66[(m*64u+h)*3u+b];
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    for (uint b = sg; b < b_end; b+=8u) {
        device const bfloat* kp = blk_kv + ulong(b) * 512u + lane * 16u;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float4 k2 = float4(*reinterpret_cast<device const bfloat4*>(kp + 8u));
        float4 k3 = float4(*reinterpret_cast<device const bfloat4*>(kp + 12u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1) + dot(q2, k2) + dot(q3, k3));
        float nm = max(m_max, score);
        float alpha = exp2((m_max - nm) * LOG2E), p = exp2((score - nm) * LOG2E);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * k0; a1 = a1 * alpha + p * k1; a2 = a2 * alpha + p * k2; a3 = a3 * alpha + p * k3;
        m_max = nm;
    }
    threadgroup float2 sums[8];
    threadgroup float4 partial[8*128];
    if(!lane)sums[sg]=float2(m_max,l_sum);
    uint base=sg*128u+lane*4u;
    partial[base]=a0;partial[base+1u]=a1;
    partial[base+2u]=a2;partial[base+3u]=a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg>=4u)return;
    float best=sink[h];
    #pragma unroll
    for(uint j=0u;j<8u;j++)best=max(best,sums[j].x);
    float denom=exp2((sink[h]-best)*LOG2E);
    float4 v[1]={};
    #pragma unroll
    for(uint j=0u;j<8u;j++){
        float w=sums[j].y>0.f?exp2((sums[j].x-best)*LOG2E):0.f;
        denom+=sums[j].y*w;
        #pragma unroll
        for(uint d=0;d<1u;d++)v[d]+=partial[j*128u+(sg*32u+lane)*1u+d]*w;
    }
    uint offset=(sg*32u+lane)*1u;
    float inv=1.f/denom;
    for(uint d=0;d<1u;d++){
        float4 u=v[d]*inv;
        uint col=offset+d;
        if(col>=112u){
            device const float* fp=freqs+(P.start_pos+1u+m)*64u+(col-112u)*4u;
            u=float4(u.x*fp[0]+u.y*fp[1],-u.x*fp[1]+u.y*fp[0],
                     u.z*fp[2]+u.w*fp[3],-u.z*fp[3]+u.w*fp[2]);
        }
        reinterpret_cast<device bfloat4*>(O)[(m*64u+h)*128u+col]=bfloat4(u);
    }
}

// The only values returned by search108 are full precision dot products.
// A fixed interval center C and a per-row residual radius enclose the score
// against the original BF16 vector W. Neither is a replacement weight.
template<uint Bits> inline float unit108(){
    return Bits==8 ? (1.f/128.f) : (Bits==6 ? (5.f/256.f) : (5.f/128.f));
}
template<uint Bits>
inline void interval108(device const bfloat4 *W,device uint *body,device uchar *plane,
                        device float *rho,uint lane,uint row) {
    float ss=0.f,ww=0.f,cc=0.f;
    const float s=unit108<Bits>();
    const float maxcode=float(1<<(Bits-1));
    for(uint k=lane;k<640u;k+=32u){
        uint i=row*640u+k;
        float4 a=float4(W[2*i]),b=float4(W[2*i+1]);
        float4 c=clamp(rint(a/s),-maxcode,maxcode-1.f),d=clamp(rint(b/s),-maxcode,maxcode-1.f);
        float4 e=a-c*s,f=b-d*s;
        ss+=dot(e,e)+dot(f,f);ww+=dot(a,a)+dot(b,b);
        cc+=dot(c,c)+dot(d,d);
        if(Bits==8){
            body[2*i]=as_type<uint>(char4(c));
            body[2*i+1]=as_type<uint>(char4(d));
        }else{
            uint4 u=uint4(c+maxcode),v=uint4(d+maxcode);
            body[i]=as_type<uint>(uchar4((u&15u)|(v<<4u)));
            if(Bits==6){
                uint4 hi=(u>>4u)|((v>>4u)<<2u);
                reinterpret_cast<device ushort*>(plane)[i]=ushort(hi.x+(hi.y<<4)+(hi.z<<8)+(hi.w<<12));
            }else {
                uint4 hi=(u>>4u)|((v>>4u)<<1u);
                plane[i]=uchar(hi.x+(hi.y<<2)+(hi.z<<4)+(hi.w<<6));
            }
        }
    }
    ss=simd_sum(ss);ww=simd_sum(ww);cc=simd_sum(cc);
    if(!lane)rho[row]=1.002f*sqrt(ss)+.001f*(sqrt(ww)+s*sqrt(cc))+.000001f;
}

template<uint Bits> inline void read108(device const uint *body,device const uchar *plane,
                                        uint i,thread float4 &a,thread float4 &b){
    if(Bits==8){
        a=float4(as_type<char4>(body[2*i]));
        b=float4(as_type<char4>(body[2*i+1]));
    }else{
        uint4 z=uint4(as_type<uchar4>(body[i]));
        if(Bits==6){
            uint t=reinterpret_cast<device const ushort*>(plane)[i];
            uint4 r=uint4(t)>>uint4(0,4,8,12);
            a=float4((z&15u)|((r&3u)<<4u))-32.f;
            b=float4((z>>4u)|((r&12u)<<2u))-32.f;
        }else{
            uint4 r=uint4(plane[i])>>uint4(0,2,4,6);
            a=float4((z&15u)|((r&1u)<<4u))-16.f;
            b=float4((z>>4u)|((r&2u)<<3u))-16.f;
        }
    }
}

// Use the original row and the same reduction as the full BF16 projection.
inline float original108(device const bfloat4 *X,device const bfloat4 *W,uint lane){
    float a=0.f;
    for(uint k=2*lane;k<1280u;k+=64u)
        a+=dot(float4(X[k]),float4(W[k]))+dot(float4(X[k+1]),float4(W[k+1]));
    return simd_sum(a);
}
kernel void anchor108(device const bfloat4 *X [[buffer(0)]],
                      device const bfloat4 *W [[buffer(1)]],
                      device const float *z [[buffer(2)]],
                      device float2 *bound [[buffer(3)]],
                      device atomic_uint *work [[buffer(4)]],
                      constant float &margin [[buffer(5)]],
                      uint i [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint m [[threadgroup_position_in_grid]]){
    if(m==0&&!i)atomic_store_explicit(work,0u,memory_order_relaxed);
    float best=-MAXFLOAT;uint arg=0;
    for(uint k=i;k<129280u;k+=1024u){
        float r=z[m*129280u+k];
        if(r>best){best=r;arg=k;}
    }
    threadgroup float highs[32],sums[32];
    threadgroup uint ids[32];
    float top=simd_max(best);
    uint choice=simd_min(top==best?arg:129280u);
    float norm=0.f;
    for(uint k=i;k<1280u;k+=1024u){
        float4 x=float4(X[m*1280u+k]);
        norm+=dot(x,x);
    }
    norm=simd_sum(norm);
    if(!lane){highs[sg]=top;ids[sg]=choice;sums[sg]=norm;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float r=highs[lane];
        float value=simd_max(r);
        uint row=simd_min(r==value?ids[lane]:129280u);
        float q=simd_sum(sums[lane]);
        // Any valid original row provides a lower bound on the maximum.
        float actual=original108(X+m*1280u,W+min(129279u,row)*1280u,lane);
        if(!lane)bound[m]=float2(actual-margin-0.002f,1.002f*sqrt(q)+1.e-7f);
    }
}
kernel void gather108(device const float *rho [[buffer(0)]],
                      device const float *z [[buffer(1)]],
                      device const float2 *bound [[buffer(2)]],
                      device atomic_uint *work [[buffer(3)]],
                      device uint *indices [[buffer(4)]],
                      device float *out [[buffer(5)]],
                      uint2 at [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]){
    uint idx=at.y*129280u+at.x;
    float2 b=bound[at.y];
    bool keep=!(z[idx]+rho[at.x]*b.y<b.x);
    out[idx]=-MAXFLOAT;
    uint n=simd_sum(uint(keep));
    uint rank=simd_prefix_exclusive_sum(uint(keep));
    uint base=0;
    if(!lane && n)base=atomic_fetch_add_explicit(work,n,memory_order_relaxed);
    base=simd_broadcast_first(base);
    if(keep)indices[base+rank]=idx;
}
kernel void refine108(device const bfloat4 *X [[buffer(0)]],
                      device const bfloat4 *W [[buffer(1)]],
                      device const atomic_uint *work [[buffer(2)]],
                      device const uint *indices [[buffer(3)]],
                      device float *out [[buffer(4)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint g [[threadgroup_position_in_grid]]){
    uint n=atomic_load_explicit(work,memory_order_relaxed);
    for(uint i=g*4u+sg;i<n;i+=4096u){
        uint idx=indices[i],m=idx/129280u,row=idx-m*129280u;
        float result=original108(X+m*1280u,W+row*1280u,lane);
        if(!lane)out[idx]=result;
    }
}

kernel void interval108_5(device const bfloat4 *W [[buffer(0)]],device uint *body [[buffer(1)]],
                        device uchar *plane [[buffer(2)]],device float *rho [[buffer(3)]],
                        uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                        uint tg [[threadgroup_position_in_grid]]){
    interval108<5>(W,body,plane,rho,lane,tg*4u+sg);
}

// Read the same interval centers as the vector implementation, permuted
// into the two values consumed by each SIMD-matrix lane per instruction.
// No final candidates are scored with these centers.
template <uint B>
inline void permute109(device const uint *old,device const uchar *bits,
                       device uint *body,device uchar *plane,uint i){
    uint l=i%32, tile=i/32;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    uint src=(tile/160u*8u+r)*640u+(tile%160u)*4u;
    uint4 a,b;
    for(uint j=0;j<4;j++){
        float4 x,y;
        read108<B>(old,bits,src+j,x,y);
        float4 v=c<4u?x:y;
        a[j]=uint(v[c&2u]+float(1<<(B-1)));
        b[j]=uint(v[(c&2u)+1]+float(1<<(B-1)));
    }
    if(B==8){
        body[2*i]=as_type<uint>(char4(int4(a)-128));
        body[2*i+1]=as_type<uint>(char4(int4(b)-128));
    }else{
        body[i]=as_type<uint>(uchar4((a&15u)|(b<<4u)));
        uint step=B-4u;
        uint4 t=(a>>4u)|((b>>4u)<<step);
        uint hi=t.x+(t.y<<(step*2u))+(t.z<<(step*4u))+(t.w<<(step*6u));
        if(B==6)reinterpret_cast<device ushort*>(plane)[i]=ushort(hi);
        else plane[i]=uchar(hi);
    }
}
template<uint B,uint M,uint G,uint T,uint U>
inline void tiled109(device const bfloat *X,device const uint *body,
                     device const uchar *plane,device float *Y,
                     uint l,uint sg,uint tg,threadgroup float2 *part){
    const uint r=((l/4u)&4u)+(l/2u)%4u,c=((l/4u)&2u)*2u+(l%2)*2u;
    const uint base=tg*T;
    simdgroup_float8x8 acc[T][U];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint u=0;u<U;u++)acc[t][u]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for(uint tile=sg;tile<160u;tile+=G){
        bfloat4 a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            float4 x,y;
            read108<B>(body,plane,((base+t)*160u+tile)*32u+l,x,y);
            a[t]=bfloat4(x);b[t]=bfloat4(y);
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_matrix<bfloat,8,8> x[U];
            #pragma unroll
            for(uint u=0;u<U;u++){
                uint idx=(u*5120u+tile*32u+l)*4u+j;
                bfloat2 packed=reinterpret_cast<device const bfloat2*>(X)[idx];
                x[u].thread_elements()[0]=packed.x;
                x[u].thread_elements()[1]=packed.y;
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                simdgroup_matrix<bfloat,8,8> v;
                v.thread_elements()[0]=a[t][j];
                v.thread_elements()[1]=b[t][j];
                #pragma unroll
                for(uint u=0;u<U;u++)simdgroup_multiply_accumulate(acc[t][u],v,x[u],acc[t][u]);
            }
        }
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint u=0;u<U;u++){
            float2 f=float2(acc[t][u].thread_elements()[0],acc[t][u].thread_elements()[1]);
            part[((u*T+t)*G+sg)*32u+l]=f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=sg;j<T*U;j+=G){
        float2 v(0.f);
        #pragma unroll
        for(uint g=0;g<G;g++)v+=part[(j*G+g)*32u+l];
        uint m=(j/T)*8u+c, word=(base+j%T)*8u+r;
        if(m<M)Y[m*129280u+word]=v.x*unit108<B>();
        if(m+1u<M)Y[(m+1u)*129280u+word]=v.y*unit108<B>();
    }
}

// Arrange original BF16 lanes in the order consumed by an 8x8 matrix.
kernel void transpose110(device const bfloat *X [[buffer(0)]],
                         device bfloat2 *P [[buffer(1)]],
                         constant uint &M [[buffer(2)]],
                         uint2 i [[thread_position_in_grid]]){
    uint l=i.x%32u,d=(i.x/32u)*32u;
    uint r=((l/4u)&4u)+(l/2u)%4u,m=((l/4u)&2u)*2u+(l%2)*2u+i.y*8u;
    for(uint j=0;j<4;j++){
        uint k=d+j*8u+r;
        bfloat a=m<M?X[m*5120u+k]:bfloat(0.f);
        bfloat b=m+1u<M?X[(m+1u)*5120u+k]:bfloat(0.f);
        P[4u*(i.x+i.y*5120u)+j]=bfloat2(a,b);
    }
}
kernel void reorder109_5(device const uint *old [[buffer(0)]],device const uchar *bits [[buffer(1)]],
                       device uint *body [[buffer(2)]],device uchar *plane [[buffer(3)]],uint i [[thread_position_in_grid]]){
    permute109<5>(old,bits,body,plane,i);
}

kernel void mul109_5_2(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiled109<5,2,8,4,1>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_3(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiled109<5,3,8,4,1>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_4(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiled109<5,4,8,4,1>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_5(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiled109<5,5,8,4,1>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_6(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiled109<5,6,8,4,1>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_7(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiled109<5,7,8,4,1>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_8(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiled109<5,8,8,4,1>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_9(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[2048];
    tiled109<5,9,8,4,2>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_10(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[2048];
    tiled109<5,10,8,4,2>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_11(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[2048];
    tiled109<5,11,8,4,2>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void mul109_5_12(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[2048];
    tiled109<5,12,8,4,2>(X,codes,bits,z,l,sg,g,tmp);
}


kernel void mark123_4_0(
    device const bfloat* mk_emb   [[buffer(0)]],
    device const bfloat* mk_head  [[buffer(1)]],
    device const int*    argmax   [[buffer(2)]],
    device const float*  logits   [[buffer(3)]],
    device float*        tg_vals  [[buffer(4)]], // [n_tgs * 3]
    device uint*         tg_idxs  [[buffer(5)]], // [n_tgs * 3]
    constant MarkovStepParams& P  [[buffer(6)]],
    device const int* active_ids [[buffer(7)]],
    device float* table [[buffer(8)]],
    device uint* row_key [[buffer(9)]],
    device const bfloat* X [[buffer(10)]],
    device const bfloat* W [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    threadgroup float e_sh[256];
    threadgroup float mk123[128];
    const uint prev_tok = uint(argmax[P.step]);
    // The cached scalar is a dot product of two immutable BF16 model
    // rows. It is independent of the prompt, hidden state and logits.
    // One tag per threadgroup covers 128 output coordinates. Never share
    // tags between differently mapped or dynamically selected vocabularies.
    const uint slot=prev_tok&2047u;
    const uint tag=1u+prev_tok+(P.V==129280u?262144u:0u);
    const uint ti=slot*1010u+tg;
    device float* row=table+slot*129280u;
    threadgroup uint hit;
    if(tid==0u)hit=uint(row_key[ti]==tag);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base_v = tg * 128u + sg_id * 32u;
    device const float* lrow = logits + ulong(P.step) * P.V;
    float b0v = -1e30f, b1v = -1e30f, b2v = -1e30f;
    uint  b0i = 0u,     b1i = 0u,     b2i = 0u;
    if(hit){
        const uint v=base_v+lane;
        float bias=v<P.V?row[v]:0.f;
        mk123[tid]=bias;
        float x=v<P.V ? bias+lrow[v] : -1.e30f;
        b0v=simd_max(x); b0i=simd_min(b0v==x?v:0xffffffffu);
        if(b0i==v)x=-1.e30f;
        b1v=simd_max(x); b1i=simd_min(b1v==x?v:0xffffffffu);
        if(b1i==v)x=-1.e30f;
        b2v=simd_max(x); b2i=simd_min(b2v==x?v:0xffffffffu);
    }else{
        device const bfloat* ep = mk_emb + ulong(prev_tok) * 256u;
        e_sh[tid] = float(ep[tid]);
        e_sh[tid + 128u] = float(ep[tid + 128u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float e0 = e_sh[lane*8u+0u], e1 = e_sh[lane*8u+1u], e2 = e_sh[lane*8u+2u], e3 = e_sh[lane*8u+3u];
        float e4 = e_sh[lane*8u+4u], e5 = e_sh[lane*8u+5u], e6 = e_sh[lane*8u+6u], e7 = e_sh[lane*8u+7u];
        for (uint r = 0u; r < 32u; ++r) {
            uint v = base_v + r;
            if (v < P.V) {
                device const bfloat* hp = mk_head + ulong(P.D==0u?uint(active_ids[v]):v) * 256u + lane * 8u;
                float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp));
                float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + 4u));
                float bias = simd_sum(h0.x*e0+h0.y*e1+h0.z*e2+h0.w*e3 + h1.x*e4+h1.y*e5+h1.z*e6+h1.w*e7);
                if(lane==0u){
                    row[v]=bias;
                    mk123[sg_id*32u+r]=bias;
                }
                float val = bias + lrow[v];
                if (lane == 0u) {
                    if (val > b0v)      { b2v = b1v; b2i = b1i; b1v = b0v; b1i = b0i; b0v = val; b0i = v; }
                    else if (val > b1v) { b2v = b1v; b2i = b1i; b1v = val; b1i = v; }
                    else if (val > b2v) { b2v = val; b2i = v; }
                }
            }
        }
        if(tid==0)row_key[ti]=tag;
    }
    threadgroup float sv[12];
    threadgroup uint  si[12];
    if (lane == 0u) {
        sv[sg_id*3u+0u] = b0v; si[sg_id*3u+0u] = b0i;
        sv[sg_id*3u+1u] = b1v; si[sg_id*3u+1u] = b1i;
        sv[sg_id*3u+2u] = b2v; si[sg_id*3u+2u] = b2i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg_id==3u)return;
    float score=lane<12u?sv[lane]:-1.e30f;
    uint v=0u;
    #pragma unroll
    for(uint j=0;j<3u;++j){
        float hi=simd_max(score);
        uint loc=simd_min(hi==score?lane:0xffffu);
        if(j==sg_id)v=si[loc];
        if(lane==loc)score=-1.e30f;
    }
    uint cell=tg*3u+sg_id;
    float sum=0.f;
    #pragma unroll 4
    for(uint k=lane*8u;k<5120;k+=256u){
        device const bfloat4* a=(device const bfloat4*)(X+P.step*5120+k);
        device const bfloat4* b=(device const bfloat4*)(W+v*5120+k);
        sum+=dot(float4(a[0]),float4(b[0]))+dot(float4(a[1]),float4(b[1]));
    }
    float full=simd_sum(sum);
    if(lane==0u){
        tg_vals[cell]=full+mk123[v&127u];
        tg_idxs[cell]=v;
    }
}

kernel void band125_w13_9(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
             device const DedupExp* d [[buffer(5)]],device bfloat* out [[buffer(6)]],
             constant MoeParams& p [[buffer(7)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(8)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*2u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count,off=0;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31) {
    while(rem){
        if(rem>=4u){band69<2,5,4,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){band69<2,5,3,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){band69<2,5,2,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){band69<2,5,1,true,true,true>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
    }else{
    while(rem){
        if(rem>=4u){band69<2,5,4,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){band69<2,5,3,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){band69<2,5,2,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){band69<2,5,1,true,true,false>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
    }
}

kernel void sum155_13_rs_a_8(
    device const bfloat* sub_out    [[buffer(0)]], // [M, 5120]
    device const bfloat* residual   [[buffer(1)]], // [M, 4, 5120]
    device const float*  post_mix   [[buffer(2)]], // [M, 4]
    device const float*  comb_mix   [[buffer(3)]], // [M, 4, 4]
    device const float*  next_pre   [[buffer(4)]], // [M, 4]
    device const bfloat* next_nw    [[buffer(5)]], // [5120]
    device bfloat*       out_h      [[buffer(6)]], // [M, 4, 5120]
    device float*        out_invrms [[buffer(7)]], // [M] (for next hc_dots!)
    device bfloat*       out_x      [[buffer(8)]], // [M, 5120] (for next sublayer!)
    constant NormParams& P          [[buffer(9)]],
    device float* tmp [[buffer(10)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]]
) {
    const uint tid=tile.x*32u+(local&31u),m=tile.y;
    threadgroup float4 inp[160];
    threadgroup bfloat4 p0[160],p1[160],p2[160],p3[160];
    
    const uint D = 5120u; // 5120
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    uint hbase = uint(m) * 4u * D;
    device const bfloat* sp  = sub_out + uint(m) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    device float4* xp=(device float4*)(tmp+m*5248u);
    float sum_sq_h = 0.0f;
    float sum_sq_x = 0.0f;

    {
        const uint it=local>>5u;
        uint d = (it * 256u + tid) * 4u;
        float4 s  = float4(*reinterpret_cast<device const bfloat4*>(sp + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        xp[d>>2u]=xv;
        inp[local]=xv;
        p0[local]=n0b;p1[local]=n1b;p2[local]=n2b;p3[local]=n3b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(local>=32u)return;
    #pragma unroll
    for(uint j=0;j<5u;j++){
        const uint q=j*32u+local;
        float4 n0 = float4(p0[q]), n1 = float4(p1[q]), n2 = float4(p2[q]), n3 = float4(p3[q]);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);

        float4 xv=inp[q];
        sum_sq_x+=dot(xv,xv);
    }
    float hsum=simd_sum(sum_sq_h);
    float xsum=simd_sum(sum_sq_x);
    if((tid&31u)==0u){
        device float2* totals=(device float2*)(tmp+m*5248u+5120u);
        totals[tid>>5u]=float2(hsum,xsum);
    }
}
kernel void sum155_13_rs_m_8_k6(
    device const bfloat* pair_out   [[buffer(0)]], // [M * topk, 5120]
    device const bfloat* shared_y   [[buffer(1)]], // [M, 5120]
    device const bfloat* residual   [[buffer(2)]], // [M, 4, 5120]
    device const float*  post_mix   [[buffer(3)]], // [M, 4]
    device const float*  comb_mix   [[buffer(4)]], // [M, 4, 4]
    device const float*  next_pre   [[buffer(5)]], // [M, 4]
    device const bfloat* next_nw    [[buffer(6)]], // [5120]
    device bfloat*       out_h      [[buffer(7)]], // [M, 4, 5120]
    device float*        out_invrms [[buffer(8)]], // [M]
    device bfloat*       out_x      [[buffer(9)]], // [M, 5120]
    constant MoeHcFusedParams& P    [[buffer(10)]],
    device float* tmp [[buffer(11)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]]
) {
    const uint tid=tile.x*32u+(local&31u),m=tile.y;
    threadgroup float4 inp[160];
    threadgroup bfloat4 p0[160],p1[160],p2[160],p3[160];
    
    const uint D = 5120u; // 5120
    float pm0 = post_mix[m*4u+0u], pm1 = post_mix[m*4u+1u], pm2 = post_mix[m*4u+2u], pm3 = post_mix[m*4u+3u];
    float np0 = next_pre[m*4u+0u], np1 = next_pre[m*4u+1u], np2 = next_pre[m*4u+2u], np3 = next_pre[m*4u+3u];
    device const float* cm = comb_mix + m * 16u;
    float c00=cm[0],  c01=cm[1],  c02=cm[2],  c03=cm[3];
    float c10=cm[4],  c11=cm[5],  c12=cm[6],  c13=cm[7];
    float c20=cm[8],  c21=cm[9],  c22=cm[10], c23=cm[11];
    float c30=cm[12], c31=cm[13], c32=cm[14], c33=cm[15];

    uint hbase = uint(m) * 4u * D;
    device const bfloat* sh_p = shared_y + uint(m) * D;
    device const bfloat* pr_b = pair_out + uint(m * 6u) * D;
    device const bfloat* hr0 = residual + hbase + 0u * D;
    device const bfloat* hr1 = residual + hbase + 1u * D;
    device const bfloat* hr2 = residual + hbase + 2u * D;
    device const bfloat* hr3 = residual + hbase + 3u * D;
    device bfloat* ho0 = out_h + hbase + 0u * D;
    device bfloat* ho1 = out_h + hbase + 1u * D;
    device bfloat* ho2 = out_h + hbase + 2u * D;
    device bfloat* ho3 = out_h + hbase + 3u * D;

    device float4* xp=(device float4*)(tmp+m*5248u);
    float sum_sq_h = 0.0f, sum_sq_x = 0.0f;

    {
        const uint it=local>>5u;
        uint d = (it * 256u + tid) * 4u;
        float4 s = float4(*reinterpret_cast<device const bfloat4*>(sh_p + d));
        for (uint k = 0u; k < 6u; ++k)
            s += float4(*reinterpret_cast<device const bfloat4*>(pr_b + uint(k) * D + d));
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hr0 + d));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hr1 + d));
        float4 r2 = float4(*reinterpret_cast<device const bfloat4*>(hr2 + d));
        float4 r3 = float4(*reinterpret_cast<device const bfloat4*>(hr3 + d));

        bfloat4 n0b = bfloat4(pm0 * s + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
        bfloat4 n1b = bfloat4(pm1 * s + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
        bfloat4 n2b = bfloat4(pm2 * s + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
        bfloat4 n3b = bfloat4(pm3 * s + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);

        *reinterpret_cast<device bfloat4*>(ho0 + d) = n0b;
        *reinterpret_cast<device bfloat4*>(ho1 + d) = n1b;
        *reinterpret_cast<device bfloat4*>(ho2 + d) = n2b;
        *reinterpret_cast<device bfloat4*>(ho3 + d) = n3b;

        float4 n0 = float4(n0b), n1 = float4(n1b), n2 = float4(n2b), n3 = float4(n3b);
        float4 xv = np0 * n0 + np1 * n1 + np2 * n2 + np3 * n3;
        xp[d>>2u]=xv;
        inp[local]=xv;
        p0[local]=n0b;p1[local]=n1b;p2[local]=n2b;p3[local]=n3b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(local>=32u)return;
    #pragma unroll
    for(uint j=0;j<5u;j++){
        const uint q=j*32u+local;
        float4 n0 = float4(p0[q]), n1 = float4(p1[q]), n2 = float4(p2[q]), n3 = float4(p3[q]);
        sum_sq_h += dot(n0, n0) + dot(n1, n1) + dot(n2, n2) + dot(n3, n3);
        float4 xv=inp[q];
        sum_sq_x+=dot(xv,xv);
    }
    float hsum=simd_sum(sum_sq_h);
    float xsum=simd_sum(sum_sq_x);
    if((tid&31u)==0u){
        device float2* totals=(device float2*)(tmp+m*5248u+5120u);
        totals[tid>>5u]=float2(hsum,xsum);
    }
}

kernel void q163_3(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat*       Y [[buffer(2)]],
    constant NormParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    uint m = tg;

    constexpr uint D=1280u;
    device const bfloat* xp = X + ulong(m) * D;
    device bfloat* yp = Y + ulong(m) * D;
    float data[5],weights[5];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint d = tid; d < D; d += 256u) {
        float v = float(xp[d]);
        data[d>>8u]=v;
        weights[d>>8u]=float(W[d]);
        sum_sq += v * v;
    }
    threadgroup float s_buf[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot=0.f;
    #pragma unroll
    for(uint k=0;k<8u;k++)tot+=s_buf[k];
    float inv_rms=rsqrt(tot/float(D)+P.eps);
    #pragma unroll
    for(uint d=tid;d<D;d+=256u){
        yp[d]=bfloat(weights[d>>8u]*(data[d>>8u]*inv_rms));
    }
}
kernel void kv163_3(
    device const bfloat* kv_in   [[buffer(0)]], // [M, 512]
    device const bfloat* kv_nw   [[buffer(1)]], // [512]
    device const float*  freqs   [[buffer(2)]], // [max_seq, 64]
    device bfloat*       kv_norm [[buffer(3)]], // [M, 512]
    device bfloat*       win_kv  [[buffer(4)]], // [128, 512]
    constant KvFusedParams& P    [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],   // 0..127
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    uint d = tid * 4u;
    float4 v = float4(*reinterpret_cast<device const bfloat4*>(kv_in + ulong(m) * 512u + d));
    float sq = simd_sum(dot(v, v));
    threadgroup float sb[4];
    if ((tid & 31u) == 0u) sb[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv163=rsqrt((sb[0]+sb[1]+sb[2]+sb[3])/512.0f+P.eps);

    float4 nw = float4(*reinterpret_cast<device const bfloat4*>(kv_nw + d));
    float4 y  = nw * (v * inv163);
    // Apply forward RoPE to last 64 dims (d >= 448, i.e., tid >= 112 -> 2 pairs per thread!)
    bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
    uint eff_pos = is_leaf ? (P.start_pos + P.leaf_depth) : (P.start_pos + m);
    if (d >= 448u) {
        uint pos = eff_pos;
        uint roff = d - 448u; // 0, 4, 8, ..., 60
        device const float* fp = freqs + ulong(pos) * 64u + roff;
        float c0 = fp[0], s0 = fp[1], c1 = fp[2], s1 = fp[3];
        // Round to bfloat before RoPE? Match original: rmsnorm wrote bfloat then rope_apply read bfloat!
        bfloat4 yb = bfloat4(y);
        float x0 = float(yb.x), x1 = float(yb.y), x2 = float(yb.z), x3 = float(yb.w);
        y = float4(x0 * c0 - x1 * s0, x0 * s0 + x1 * c0, x2 * c1 - x3 * s1, x2 * s1 + x3 * c1);
    }
    bfloat4 out4 = bfloat4(y);

    // Uncommitted rows live in unused space beyond the logical window.
    if (m >= P.write_ring_start) {
        uint slot = (P.start_pos + m) & (P.win_size - 1u);
        *reinterpret_cast<device bfloat4*>(win_kv + ulong(slot) * 512u + d) = out4;
    }
}

kernel void anchor219(device const bfloat4 *X [[buffer(0)]],
                      device const bfloat4 *W [[buffer(1)]],
                      device const float *z [[buffer(2)]],
                      device float2 *bound [[buffer(3)]],
                      device atomic_uint *work [[buffer(4)]],
                      constant float &margin [[buffer(5)]],
                      device atomic_uint *active [[buffer(6)]],
                      uint i [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint m [[threadgroup_position_in_grid]]){
    if(!i)atomic_store_explicit(active+256u*m,0u,memory_order_relaxed);
    if(m==0&&!i)atomic_store_explicit(work,0u,memory_order_relaxed);
    float best=-MAXFLOAT;uint arg=0;
    for(uint k=i;k<129280u;k+=1024u){
        float r=z[m*129280u+k];
        if(r>best){best=r;arg=k;}
    }
    threadgroup float highs[32],sums[32];
    threadgroup uint ids[32];
    float top=simd_max(best);
    uint choice=simd_min(top==best?arg:129280u);
    float norm=0.f;
    for(uint k=i;k<1280u;k+=1024u){
        float4 x=float4(X[m*1280u+k]);
        norm+=dot(x,x);
    }
    norm=simd_sum(norm);
    if(!lane){highs[sg]=top;ids[sg]=choice;sums[sg]=norm;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg){
        float r=highs[lane];
        float value=simd_max(r);
        uint row=simd_min(r==value?ids[lane]:129280u);
        float q=simd_sum(sums[lane]);
        // Any valid original row provides a lower bound on the maximum.
        float actual=original108(X+m*1280u,W+min(129279u,row)*1280u,lane);
        if(!lane)bound[m]=float2(actual-margin-0.002f,1.002f*sqrt(q)+1.e-7f);
    }
}
kernel void refine219(device const bfloat4 *X [[buffer(0)]],
                      device const bfloat4 *W [[buffer(1)]],
                      device const atomic_uint *work [[buffer(2)]],
                      device const uint *indices [[buffer(3)]],
                      device float *out [[buffer(4)]],
                      device const float2 *bound [[buffer(5)]],
                      device atomic_uint *active [[buffer(6)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint g [[threadgroup_position_in_grid]]){
    uint n=atomic_load_explicit(work,memory_order_relaxed);
    for(uint i=g*4u+sg;i<n;i+=4096u){
        uint idx=indices[i],m=idx/129280u,row=idx-m*129280u;
        float result=original108(X+m*1280u,W+row*1280u,lane);
        if(!lane){
            out[idx]=result;
            // The lower bound is an exact dot minus the maximum search
            // margin and a safety allowance. All scores that might enter
            // either of the existing CPU scans exceed this threshold.
            if(!(result<bound[m].x)){
                uint base=m*256u;
                uint k=atomic_fetch_add_explicit(active+base,1u,memory_order_relaxed);
                if(k<255u)atomic_store_explicit(active+base+1u+k,row,memory_order_relaxed);
            }
        }
    }
}

kernel void solo219(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device const uchar *bits [[buffer(2)]],device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiled109<5,1,8,4,1>(X,codes,bits,z,l,sg,g,tmp);
}

kernel void prime234(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device float* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=5,R=4,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                y[j]=a; y[j+1u]=b;
            }
        }
    }
}
kernel void apply234(device const float2* bank [[buffer(0)]],
                     device const float* freqs [[buffer(1)]],
                     device bfloat2* dest [[buffer(2)]],
                     constant uint* rows [[buffer(3)]],
                     constant WqbRopeParams& p [[buffer(4)]],
                     uint2 loc [[thread_position_in_grid]]){
    uint j=loc.x,m=loc.y;
    float2 v=bank[rows[m]*16384u+j];
    if((j&255u)>=224u){
        uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
        device const float* f=freqs+pos*64u+(j&31u)*2u;
        v=float2(v.x*f[0]-v.y*f[1],v.x*f[1]+v.y*f[0]);
    }
    dest[m*16384u+j]=bfloat2(v);
}

kernel void save234(device uint4* bank [[buffer(0)]],
                    device const uint4* kv [[buffer(1)]],
                    device const uint4* pre [[buffer(2)]],
                    device const uint4* post [[buffer(3)]],
                    device const uint4* comb [[buffer(4)]],
                    uint2 g [[thread_position_in_grid]]){
    uint i=g.x,m=g.y;
    if(i<64u)bank[m*70u+i]=kv[m*64u+i];
    if(i==0u)bank[m*70u+64u]=pre[m];
    if(i==1u)bank[m*70u+65u]=post[m];
    if(i<4u)bank[m*70u+66u+i]=comb[4u*m+i];
}
kernel void get234(device const uint4* bank [[buffer(0)]],
                   device uint4* kv [[buffer(1)]],
                   device uint4* pre [[buffer(2)]],
                   device uint4* post [[buffer(3)]],
                   device uint4* comb [[buffer(4)]],
                   constant uint* pos [[buffer(5)]],
                   uint2 g [[thread_position_in_grid]]){
    uint i=g.x,m=g.y,row=pos[m];
    if(i<64u)kv[m*64u+i]=bank[row*70u+i];
    if(i==0u)pre[m]=bank[row*70u+64u];
    if(i==1u)post[m]=bank[row*70u+65u];
    if(i<4u)comb[4u*m+i]=bank[row*70u+66u+i];
}


constant uint pair254[256]={3278291814u,3278291754u,3278291714u,3278291656u,3278291606u,3278291536u,3278291440u,3278291232u,3278258464u,3278258672u,3278258768u,3278258838u,3278258888u,3278258946u,3278258986u,3278259046u,3274359654u,3274359594u,3274359554u,3274359496u,3274359446u,3274359376u,3274359280u,3274359072u,3274326304u,3274326512u,3274326608u,3274326678u,3274326728u,3274326786u,3274326826u,3274326886u,3271738214u,3271738154u,3271738114u,3271738056u,3271738006u,3271737936u,3271737840u,3271737632u,3271704864u,3271705072u,3271705168u,3271705238u,3271705288u,3271705346u,3271705386u,3271705446u,3267937126u,3267937066u,3267937026u,3267936968u,3267936918u,3267936848u,3267936752u,3267936544u,3267903776u,3267903984u,3267904080u,3267904150u,3267904200u,3267904258u,3267904298u,3267904358u,3264660326u,3264660266u,3264660226u,3264660168u,3264660118u,3264660048u,3264659952u,3264659744u,3264626976u,3264627184u,3264627280u,3264627350u,3264627400u,3264627458u,3264627498u,3264627558u,3260072806u,3260072746u,3260072706u,3260072648u,3260072598u,3260072528u,3260072432u,3260072224u,3260039456u,3260039664u,3260039760u,3260039830u,3260039880u,3260039938u,3260039978u,3260040038u,3253781350u,3253781290u,3253781250u,3253781192u,3253781142u,3253781072u,3253780976u,3253780768u,3253748000u,3253748208u,3253748304u,3253748374u,3253748424u,3253748482u,3253748522u,3253748582u,3240149862u,3240149802u,3240149762u,3240149704u,3240149654u,3240149584u,3240149488u,3240149280u,3240116512u,3240116720u,3240116816u,3240116886u,3240116936u,3240116994u,3240117034u,3240117094u,1092666214u,1092666154u,1092666114u,1092666056u,1092666006u,1092665936u,1092665840u,1092665632u,1092632864u,1092633072u,1092633168u,1092633238u,1092633288u,1092633346u,1092633386u,1092633446u,1106297702u,1106297642u,1106297602u,1106297544u,1106297494u,1106297424u,1106297328u,1106297120u,1106264352u,1106264560u,1106264656u,1106264726u,1106264776u,1106264834u,1106264874u,1106264934u,1112589158u,1112589098u,1112589058u,1112589000u,1112588950u,1112588880u,1112588784u,1112588576u,1112555808u,1112556016u,1112556112u,1112556182u,1112556232u,1112556290u,1112556330u,1112556390u,1117176678u,1117176618u,1117176578u,1117176520u,1117176470u,1117176400u,1117176304u,1117176096u,1117143328u,1117143536u,1117143632u,1117143702u,1117143752u,1117143810u,1117143850u,1117143910u,1120453478u,1120453418u,1120453378u,1120453320u,1120453270u,1120453200u,1120453104u,1120452896u,1120420128u,1120420336u,1120420432u,1120420502u,1120420552u,1120420610u,1120420650u,1120420710u,1124254566u,1124254506u,1124254466u,1124254408u,1124254358u,1124254288u,1124254192u,1124253984u,1124221216u,1124221424u,1124221520u,1124221590u,1124221640u,1124221698u,1124221738u,1124221798u,1126876006u,1126875946u,1126875906u,1126875848u,1126875798u,1126875728u,1126875632u,1126875424u,1126842656u,1126842864u,1126842960u,1126843030u,1126843080u,1126843138u,1126843178u,1126843238u,1130808166u,1130808106u,1130808066u,1130808008u,1130807958u,1130807888u,1130807792u,1130807584u,1130774816u,1130775024u,1130775120u,1130775190u,1130775240u,1130775298u,1130775338u,1130775398u};
constant float points174[16]={-230,-170,-130,-100,-75,-52,-30,-10,10,30,52,75,100,130,170,230};
inline uint4 id174(float4 a){
    uint4 idx=uint4(0);
    #pragma unroll
    for(uint k=1;k<16;k++)
        idx+=select(uint4(0),uint4(1),a*1024.f>=points174[k-1]+points174[k]);
    return idx;
}
inline float4 get174(uint4 d){
    return float4(points174[d.x],points174[d.y],points174[d.z],points174[d.w]);
}

kernel void layout283(device const bfloat4 *W [[buffer(0)]],device uint *body [[buffer(1)]],
                        device float *rho [[buffer(3)]],
                        uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                        uint tg [[threadgroup_position_in_grid]]){
    uint row=tg*4u+sg;
    float ss=0.f,ww=0.f,cc=0.f;
    const float s=(1.f/512.f);
    for(uint k=lane;k<640u;k+=32u){
        uint i=row*640u+k;
        float4 a=float4(W[2*i]),b=float4(W[2*i+1]);
        uint4 ia=id174(a),ib=id174(b);
        float4 u=get174(ia),v=get174(ib);
        float4 ra=a-u*s,rb=b-v*s;
        ss+=dot(ra,ra)+dot(rb,rb);ww+=dot(a,a)+dot(b,b);cc+=dot(u,u)+dot(v,v);
        body[i]=as_type<uint>(uchar4(ia|(ib<<4u)));
    }
    ss=simd_sum(ss);ww=simd_sum(ww);cc=simd_sum(cc);
    if(!lane)rho[row]=1.002f*sqrt(ss)+.001f*(sqrt(ww)+s*sqrt(cc))+.000001f;
}
// If the first bound is inconclusive, use an independently computed
// residual R = W - C - mu*sign(W-C). The original BF16 row is retained.
// No center or partial score can ever become an output logit.
kernel void prepare280(device const bfloat4 *W [[buffer(0)]],
                      device const uint *centers [[buffer(1)]],
                      device uchar *signs [[buffer(2)]],
                      device float *rho [[buffer(3)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint g [[threadgroup_position_in_grid]]){
    uint row=g*4u+sg;
    float total=0.f,ww=0.f,cc=0.f;
    for(uint k=lane;k<640u;k+=32u){
        uint i=row*640u+k;
        float4 a=float4(W[i*2u]),b=float4(W[i*2u+1u]);
        uint4 q=uint4(as_type<uchar4>(centers[i]));
        float4 u=get174(q&15u)*(1.f/512.f),v=get174(q>>4u)*(1.f/512.f);
        float4 da=a-u,db=b-v;
        total+=dot(abs(da)+abs(db),float4(1.f));
        ww+=dot(a,a)+dot(b,b);cc+=dot(u,u)+dot(v,v);
        const uint4 bit=uint4(1,2,4,8);
        uint4 flags=select(uint4(0),bit,da<0.f)|select(uint4(0),bit<<4u,db<0.f);
        signs[i]=uchar(flags.x|flags.y|flags.z|flags.w);
    }
    float mu=simd_sum(total)*(1.f/5120.f);
    ww=simd_sum(ww);cc=simd_sum(cc);
    float ss=0.f;
    for(uint k=lane;k<640u;k+=32u){
        uint i=row*640u+k;
        float4 a=float4(W[i*2u]),b=float4(W[i*2u+1u]);
        uint4 q=uint4(as_type<uchar4>(centers[i]));
        float4 da=abs(a-get174(q&15u)*(1.f/512.f))-mu;
        float4 db=abs(b-get174(q>>4u)*(1.f/512.f))-mu;
        ss+=dot(da,da)+dot(db,db);
    }
    ss=simd_sum(ss);
    if(!lane){
        rho[row+129280u]=mu;
        // Cauchy-Schwarz plus conservative FP32 rounding allowance on
        // original, center and correction dots, including the norm pass.
        rho[row+258560u]=1.003f*sqrt(ss)+.0015f*(sqrt(ww)+sqrt(cc)+72.f*mu)+.000002f;
    }
}
inline float sign280(device const bfloat4 *x,device const uchar *signs,uint lane){
    float acc=0.f;
    for(uint k=lane;k<640u;k+=32u){
        uint s=signs[k];
        const uint4 bit=uint4(1,2,4,8);
        float4 a=float4(x[2*k]),b=float4(x[2*k+1]);
        float4 y=select(a,-a,(uint4(s)&bit)!=0u)+select(b,-b,(uint4(s)&(bit<<4u))!=0u);
        acc+=dot(y,float4(1.f));
    }
    return simd_sum(acc);
}

kernel void order283(device const uint* old [[buffer(0)]],
                     device uint* body [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint l=i%32u,tile=i/32u;
    uint r=((l/4u)&4u)+(l/2u)%4u,c=((l/4u)&2u)*2u+(l%2u)*2u;
    uint src=(tile/160u*8u+r)*640u+(tile%160u)*4u;
    uint4 a,b;
    #pragma unroll
    for(uint j=0;j<4;j++){
        uint v=old[src+j];
        uint shift=8u*(c&2u)+4u*(c/4u);
        a[j]=(v>>shift)&15u;b[j]=(v>>(shift+8u))&15u;
    }
    uint4 q=uint4(a.x,a.z,b.x,b.z)|(uint4(a.y,a.w,b.y,b.w)<<4u);
    body[i]=as_type<uint>(uchar4(q));
}

template<uint M,uint G,uint T,uint U>
inline void tiles283(device const bfloat *X,device const uint *body,
                     device float *Y,
                     uint l,uint sg,uint tg,threadgroup float2 *part){
    const uint r=((l/4u)&4u)+(l/2u)%4u,c=((l/4u)&2u)*2u+(l%2)*2u;
    const uint base=tg*T;
    simdgroup_float8x8 acc[T][U];
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint u=0;u<U;u++)acc[t][u]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for(uint tile=sg;tile<160u;tile+=G){
        bfloat4 a[T],b[T];
        #pragma unroll
        for(uint t=0;t<T;t++){
            uint4 bits174=uint4(as_type<uchar4>(body[((base+t)*160u+tile)*32u+l]));
            bfloat4 u=as_type<bfloat4>(uint2(pair254[bits174.x],pair254[bits174.y]));
            bfloat4 v=as_type<bfloat4>(uint2(pair254[bits174.z],pair254[bits174.w]));
            a[t]=u;
            b[t]=v;
        }
        #pragma unroll
        for(uint j=0;j<4;j++){
            simdgroup_matrix<bfloat,8,8> x[U];
            #pragma unroll
            for(uint u=0;u<U;u++){
                uint idx=(u*5120u+tile*32u+l)*4u+j;
                bfloat2 packed=reinterpret_cast<device const bfloat2*>(X)[idx];
                x[u].thread_elements()[0]=packed.x;
                x[u].thread_elements()[1]=packed.y;
            }
            #pragma unroll
            for(uint t=0;t<T;t++){
                simdgroup_matrix<bfloat,8,8> v;
                v.thread_elements()[0]=a[t][j];
                v.thread_elements()[1]=b[t][j];
                #pragma unroll
                for(uint u=0;u<U;u++)simdgroup_multiply_accumulate(acc[t][u],v,x[u],acc[t][u]);
            }
        }
    }
    #pragma unroll
    for(uint t=0;t<T;t++){
        #pragma unroll
        for(uint u=0;u<U;u++){
            float2 f=float2(acc[t][u].thread_elements()[0],acc[t][u].thread_elements()[1]);
            part[((u*T+t)*G+sg)*32u+l]=f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=sg;j<T*U;j+=G){
        float2 v(0.f);
        #pragma unroll
        for(uint g=0;g<G;g++)v+=part[(j*G+g)*32u+l];
        uint m=(j/T)*8u+c, word=(base+j%T)*8u+r;
        if(m<M)Y[m*129280u+word]=v.x*(1.f/512.f);
        if(m+1u<M)Y[(m+1u)*129280u+word]=v.y*(1.f/512.f);
    }
}


kernel void dot283_1(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiles283<1,16,2,1>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_2(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiles283<2,16,2,1>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_3(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiles283<3,16,2,1>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_4(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiles283<4,16,2,1>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_5(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiles283<5,16,2,1>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_6(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiles283<6,16,2,1>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_7(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiles283<7,16,2,1>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_8(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[1024];
    tiles283<8,16,2,1>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_9(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[2048];
    tiles283<9,16,2,2>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_10(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[2048];
    tiles283<10,16,2,2>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_11(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[2048];
    tiles283<11,16,2,2>(X,codes,z,l,sg,g,tmp);
}
kernel void dot283_12(device const bfloat *X [[buffer(0)]],device const uint* codes [[buffer(1)]],
                           device float *z [[buffer(3)]],
                           uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]){
    threadgroup float2 tmp[2048];
    tiles283<12,16,2,2>(X,codes,z,l,sg,g,tmp);
}
kernel void finish283(device const bfloat4 *X [[buffer(0)]],
                      device const bfloat4 *W [[buffer(1)]],
                      device const atomic_uint *work [[buffer(2)]],
                      device const uint *indices [[buffer(3)]],
                      device float *out [[buffer(4)]],
                      device const float2 *bound [[buffer(5)]],
                      device atomic_uint *active [[buffer(6)]],
                      device const uchar *signs [[buffer(7)]],
                      device const float *rho [[buffer(8)]],
                      device const float *z [[buffer(9)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint g [[threadgroup_position_in_grid]]){
    uint n=atomic_load_explicit(work,memory_order_relaxed);
    for(uint i=g*4u+sg;i<n;i+=4096u){
        uint idx=indices[i],m=idx/129280u,row=idx-m*129280u;
        float s1=sign280(X+m*1280u,signs+row*640u,lane);
        float c=z[idx]+s1*rho[row+129280u];
        float radius=rho[row+258560u]*bound[m].y;
        if(c+radius<bound[m].x)continue;
        float result=original108(X+m*1280u,W+row*1280u,lane);
        if(!lane){
            out[idx]=result;
            // The lower bound is an exact dot minus the maximum search
            // margin and a safety allowance. All scores that might enter
            // either of the existing CPU scans exceed this threshold.
            if(!(result<bound[m].x)){
                uint base=m*256u;
                uint k=atomic_fetch_add_explicit(active+base,1u,memory_order_relaxed);
                if(k<255u)atomic_store_explicit(active+base+1u+k,row,memory_order_relaxed);
            }
        }
    }
}


kernel void pair_gates272(device const uint* a [[buffer(0)]],
                     device const uint* b [[buffer(1)]],
                     device uint* dst [[buffer(2)]],
                     device atomic_uint* errors [[buffer(3)]],
                     constant uint4& p [[buffer(4)]], uint i [[thread_position_in_grid]]){
    uint w=p.x,t=p.y,u=p.z;
    uint at=i%640u,row=i/640u;
    uint sub=(at/32u)%u,chunk=at/(32u*u);
    uint y=(row/w)*w*1280u;
    uint real=((row%w)/t*2u*t+row%t)*u+sub;
    uint offset=y+(chunk*2u*w*u+real)*32u+at%32u;
    if(p.w==0u){dst[offset]=a[i];dst[offset+t*u*32u]=b[i];}
    else if(a[i]!=dst[offset] || b[i]!=dst[offset+t*u*32u])
        atomic_fetch_add_explicit(errors,1u,memory_order_relaxed);
}

template<uint R,uint U,uint C,bool Gate,bool pre,bool short69,uint W,uint T,uint S>
inline void project_gates272(device const bfloat* X,
                  device const uchar* W1,device const uchar* S1,
                  device const uchar* W3,device const uchar* S3,
                  device const DedupExp& D,device bfloat* out,
                  constant MoeParams& P,uint l,uint rb,uint coff) {
    constexpr uint K=Gate?5120:2304;
    constexpr uint N=Gate?2304:5120;
    constexpr uint Z=Gate?R*2:R;
    float acc[Z][C];
    device const bfloat* xp[C];
    const uint base=Gate && P.topk==3?111u:112u;
    static_assert(Gate && N%W==0 && W%T==0 && W%R==0 && (K/256u)%S==0);
    device const uchar* data=D.exp_id<192u?W1:W3;
    const uint er=(D.exp_id<192u?D.exp_id:D.exp_id-192u)*N+rb;
    #pragma unroll
    for(uint i=0;i<C;i++){
        xp[i]=X+(Gate?D.tok[coff+i]:D.pair_id[coff+i])*K;
        #pragma unroll
        for(uint r=0;r<Z;r++)acc[r][i]=0.f;
    }
    for(uint off=0;off<K;off+=256u*U){
        #pragma unroll
        for(uint u=0;u<U;u++){
            if(off+256u*u>=K)break;
            const uint k=off+256u*u+8u*l;
            half4 ax[C],bx[C],wa[Z],wb[Z];
            float sc[Z];
            if(pre){
                #pragma unroll
                for(uint i=0;i<C;i++){
                    device const bfloat4* ptr=(device const bfloat4*)(xp[i]+k);
                    ax[i]=half4(float4(ptr[0]));bx[i]=half4(float4(ptr[1]));
                }
            }
            #pragma unroll
            for(uint r=0;r<Z;r++){
                uint y=er+(r%R);
                uint si=(rb+(r%R))*(K>>5)+(k>>5);
                uint strip=k/256u;
                uint a=(y%W/T)*2u*T+y%T+(r>=R?T:0u);
                uint loc=(strip/S*2u*W+a)*S+strip%S;
                uint wi=(y/W)*W*K+loc*128u+4u*l;
                uchar4 q=*(device const uchar4*)(data+wi);
                device const uchar* src=r>=R?S3:S1;
                uint power=short69?(119u+((uint(src[si>>2])>>((si&3u)*2u))&3u)):(112u+((uint(src[si>>1])>>((si&1u)*4u))&15u));
                sc[r]=as_type<float>(power<<23);
                wa[r]=half4(FP4_PAIR_LUT[q.x],FP4_PAIR_LUT[q.y]);
                wb[r]=half4(FP4_PAIR_LUT[q.z],FP4_PAIR_LUT[q.w]);
                if(pre){
                    #pragma unroll
                    for(uint i=0;i<C;i++)
                        acc[r][i]+=(float(dot(ax[i],wa[r]))+float(dot(bx[i],wb[r])))*sc[r];
                }
            }
            if(!pre){
                #pragma unroll
                for(uint i=0;i<C;i++){
                    device const bfloat4* ptr=(device const bfloat4*)(xp[i]+k);
                    ax[i]=half4(float4(ptr[0]));bx[i]=half4(float4(ptr[1]));
                    #pragma unroll
                    for(uint r=0;r<Z;r++)
                        acc[r][i]+=(float(dot(ax[i],wa[r]))+float(dot(bx[i],wb[r])))*sc[r];
                }
            }
        }
    }
    #pragma unroll
    for(uint i=0;i<C;i++){
        #pragma unroll
        for(uint r=0;r<R;r++){
            float g=simd_sum(acc[r][i]);
            float y=Gate?simd_sum(acc[(r+R)%Z][i]):0.f;
            if(l==0){
                if(Gate){
                    g=min(g,10.f);y=clamp(y,-10.f,10.f);
                    g=(g/(1.f+exp(-g)))*y*D.w[coff+i];
                }
                out[D.pair_id[coff+i]*N+rb+r]=bfloat(g);
            }
        }
    }
}


kernel void apply_gates272(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
             device const DedupExp* d [[buffer(5)]],device bfloat* out [[buffer(6)]],
             constant MoeParams& p [[buffer(7)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(8)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*2u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count,off=0;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31) {
    while(rem){
        if(rem>=4u){project_gates272<2,2,4,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){project_gates272<2,2,3,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){project_gates272<2,2,2,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){project_gates272<2,2,1,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
    }else{
    while(rem){
        if(rem>=4u){project_gates272<2,2,4,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=4u;rem-=4u;}
        else if(rem>=3u){project_gates272<2,2,3,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=3u;rem-=3u;}
        else if(rem>=2u){project_gates272<2,2,2,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=2u;rem-=2u;}
        else if(rem>=1u){project_gates272<2,2,1,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,off);off+=1u;rem-=1u;}
    }
    }
}

// One bank holds both halves for experts 0 through 191, the other holds
// experts 192 through 383. All byte addresses fit in an unsigned word.
// A 16 KiB page holds 64 rows of one projection and 512 MXFP4 inputs.
inline uint gate_address272(uint expert,uint row,uint byte_col){
    uint start=((expert<192u?expert:expert-192u)*36u+(row>>6))*327680u;
    return start+(byte_col>>8)*32768u+(row&63u)*256u+(byte_col&255u);
}
kernel void verify_gates272(device const uint2* gate [[buffer(0)]],
                            device const uint2* up [[buffer(1)]],
                            device const uchar* dst [[buffer(2)]],
                            device atomic_uint* errors [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]){
    uint line=tid/320u;
    uint address=gate_address272(line/2304u,line%2304u,(tid%320u)*8u);
    if(any(gate[tid]!=*(device const uint2*)(dst+address)) ||
       any(up[tid]!=*(device const uint2*)(dst+address+16384u)))
        atomic_fetch_add_explicit(errors,1u,memory_order_relaxed);
}

kernel void prefill_gates272_16(
    device const bfloat*  X          [[buffer(0)]],
    device const uchar*   W1         [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*   W3         [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint*    sorted_tok [[buffer(5)]],
    device const float*   sorted_w   [[buffer(6)]],
    device const MoeTile* tiles      [[buffer(7)]],
    device bfloat*        Out        [[buffer(8)]],
    constant MoeParams&   P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 16, BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    device const uchar* panel = tile.exp_id<192u ? W1 : W3;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * Kb;

    threadgroup float scratch[2304]; // max(As+Bs1+Bs3 = 9216B, C1+C3 = 8192B)
    threadgroup uint tok_ids[BM];
    if (tid < tile.count) tok_ids[tid] = sorted_tok[tile.start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat* As  = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs1 = As + BM * BK;
    threadgroup bfloat* Bs3 = Bs1 + BN * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As,  extents<int32_t, BK, BM>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs1, extents<int32_t, BK, BN>());
    auto tB3 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs3, extents<int32_t, BK, BN>());
    auto c1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB3), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) { c1[i] = 0.0f; c3[i] = 0.0f; }

    for (uint kb = 0; kb < K; kb += BK) {
        if (tid < 64u) {
            uint row = tid >> 2, col = (tid & 3u) * 8u;
            threadgroup bfloat* dst = As + row * BK + col;
            if (row < tile.count)
                *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<device const uint4*>(X + ulong(tok_ids[row]) * K + kb + col);
            else
                *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0);
        }
        {
            uint row = tid >> 1, hi = tid & 1u, gn = n_base + row, col = hi * 16u;
            threadgroup bfloat* d1 = Bs1 + row * BK + col;
            threadgroup bfloat* d3 = Bs3 + row * BK + col;
            if (gn < P.N) {
                ulong so = es + ulong(gn) * Kb + (kb >> 5);
                uint wo = gate_address272(tile.exp_id,gn,(kb >> 1) + hi * 8u);
                bfloat sc1 = decode_e8m0_bf_v8(scale_code(S1,so,112u)), sc3 = decode_e8m0_bf_v8(scale_code(S3,so,112u));
                uint2 v1 = *reinterpret_cast<device const uint2*>(panel + wo);
                uint2 v3 = *reinterpret_cast<device const uint2*>(panel + wo + 16384u);
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v1.x & 255u], FP4_PAIR_LUT_BF[(v1.x >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v1.x >> 16) & 255u], FP4_PAIR_LUT_BF[v1.x >> 24]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v1.y & 255u], FP4_PAIR_LUT_BF[(v1.y >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v1.y >> 16) & 255u], FP4_PAIR_LUT_BF[v1.y >> 24]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v3.x & 255u], FP4_PAIR_LUT_BF[(v3.x >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v3.x >> 16) & 255u], FP4_PAIR_LUT_BF[v3.x >> 24]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v3.y & 255u], FP4_PAIR_LUT_BF[(v3.y >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v3.y >> 16) & 255u], FP4_PAIR_LUT_BF[v3.y >> 24]) * sc3;
            } else {
                *reinterpret_cast<threadgroup uint4*>(d1 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d1 + 8u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(d3 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d3 + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB1, c1);
        op.run(tA, tB3, c3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* C1 = scratch;
    threadgroup float* C3 = scratch + BM * BN;
    auto tC1 = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(C1, extents<int32_t, BN, BM>());
    auto tC3 = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(C3, extents<int32_t, BN, BM>());
    c1.store(tC1);
    c3.store(tC3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N) {
            float g = C1[idx], u = C3[idx];
            if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u * rw);
        }
    }
}
kernel void prefill_gates272_32(
    device const bfloat*  X          [[buffer(0)]],
    device const uchar*   W1         [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*   W3         [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint*    sorted_tok [[buffer(5)]],
    device const float*   sorted_w   [[buffer(6)]],
    device const MoeTile* tiles      [[buffer(7)]],
    device bfloat*        Out        [[buffer(8)]],
    constant MoeParams&   P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 32, BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, Kh = K >> 1, Kb = K >> 5;
    device const uchar* panel = tile.exp_id<192u ? W1 : W3;
    const ulong es = ulong(tile.exp_id) * ulong(P.N) * Kb;

    threadgroup float scratch[2560]; // 10 KB: As(2KB)+Bs1(4KB)+Bs3(4KB) = 10KB; aliased with float Cs[32*64]=8KB!
    threadgroup uint tok_ids[BM];
    if (tid < tile.count) tok_ids[tid] = sorted_tok[tile.start + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat* As  = reinterpret_cast<threadgroup bfloat*>(scratch);
    threadgroup bfloat* Bs1 = As + BM * BK;
    threadgroup bfloat* Bs3 = Bs1 + BN * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As,  extents<int32_t, BK, BM>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs1, extents<int32_t, BK, BN>());
    auto tB3 = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs3, extents<int32_t, BK, BN>());
    auto c1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB3), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) { c1[i] = 0.0f; c3[i] = 0.0f; }

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const uint b_row = tid >> 1, b_hi = tid & 1u, b_col = b_hi * 16u;
    const uint gn = n_base + b_row;

    for (uint kb = 0; kb < K; kb += BK) {
        {
            threadgroup bfloat* dst = As + a_row * BK + a_col;
            if (a_row < tile.count) *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<device const uint4*>(X + ulong(tok_ids[a_row]) * K + kb + a_col);
            else                    *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0);
        }
        {
            threadgroup bfloat* d1 = Bs1 + b_row * BK + b_col;
            threadgroup bfloat* d3 = Bs3 + b_row * BK + b_col;
            if (gn < P.N) {
                ulong so = es + ulong(gn) * Kb + (kb >> 5);
                uint wo = gate_address272(tile.exp_id,gn,(kb >> 1) + b_hi * 8u);
                bfloat sc1 = decode_e8m0_bf_v8(scale_code(S1,so,112u)), sc3 = decode_e8m0_bf_v8(scale_code(S3,so,112u));
                uint2 v1 = *reinterpret_cast<device const uint2*>(panel + wo);
                uint2 v3 = *reinterpret_cast<device const uint2*>(panel + wo + 16384u);
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v1.x & 255u], FP4_PAIR_LUT_BF[(v1.x >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v1.x >> 16) & 255u], FP4_PAIR_LUT_BF[v1.x >> 24]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v1.y & 255u], FP4_PAIR_LUT_BF[(v1.y >> 8) & 255u]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d1 + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v1.y >> 16) & 255u], FP4_PAIR_LUT_BF[v1.y >> 24]) * sc1;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 0u)  = bfloat4(FP4_PAIR_LUT_BF[v3.x & 255u], FP4_PAIR_LUT_BF[(v3.x >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 4u)  = bfloat4(FP4_PAIR_LUT_BF[(v3.x >> 16) & 255u], FP4_PAIR_LUT_BF[v3.x >> 24]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 8u)  = bfloat4(FP4_PAIR_LUT_BF[v3.y & 255u], FP4_PAIR_LUT_BF[(v3.y >> 8) & 255u]) * sc3;
                *reinterpret_cast<threadgroup bfloat4*>(d3 + 12u) = bfloat4(FP4_PAIR_LUT_BF[(v3.y >> 16) & 255u], FP4_PAIR_LUT_BF[v3.y >> 24]) * sc3;
            } else {
                *reinterpret_cast<threadgroup uint4*>(d1 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d1 + 8u) = uint4(0);
                *reinterpret_cast<threadgroup uint4*>(d3 + 0u) = uint4(0); *reinterpret_cast<threadgroup uint4*>(d3 + 8u) = uint4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB1, c1);
        op.run(tA, tB3, c3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // In-register SwiGLU -> store only float Cs[32*64] (8 KB) -> multiply by sorted_w on writeout!
    #pragma unroll
    for (unsigned short i = 0; i < c1.get_capacity(); ++i) {
        float g = c1[i], u = c3[i];
        if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
        c1[i] = (g / (1.0f + exp(-g))) * u;
    }
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(scratch, extents<int32_t, BN, BM>());
    c1.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N) {
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat(scratch[idx] * rw);
        }
    }
}
kernel void single_gates272(
    device const bfloat* X        [[buffer(0)]], // [M, 5120]
    device const uchar*  W1       [[buffer(1)]], // [E, 2304, 2560]
    device const uchar*  S1       [[buffer(2)]], // [E, 2304, 160]
    device const uchar*  W3       [[buffer(3)]], // [E, 2304, 2560]
    device const uchar*  S3       [[buffer(4)]], // [E, 2304, 160]
    device const uint*   pair_tok [[buffer(5)]],
    device const uint*   pair_exp [[buffer(6)]],
    device const float*  pair_w   [[buffer(7)]],
    device bfloat*       Out      [[buffer(8)]], // [num_pairs, 2304]
    constant MoeParams&  P        [[buffer(9)]],
    uint tid [[thread_index_in_simdgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint pair_id = tg.y;
    if (pair_id >= P.num_pairs) return;
    const uint row_base = tg.x * 8u + sg * 2u;
    if (row_base >= P.N) return;
    const uint tok = pair_tok[pair_id];
    const uint exp_id = pair_exp[pair_id];
    const uint K = P.K, K_half = K >> 1, K_blocks = K >> (5u+scale_shift);
    device const uchar* panel = exp_id<192u ? W1 : W3;
    const ulong exp_s_off = ulong(exp_id) * ulong(P.N) * K_blocks;
    const uint r0 = row_base, r1 = min(row_base + 1u, P.N - 1u);



    device const uchar* s1_0 = S1 + exp_s_off + ulong(r0) * K_blocks;
    device const uchar* s1_1 = S1 + exp_s_off + ulong(r1) * K_blocks;


    device const uchar* s3_0 = S3 + exp_s_off + ulong(r0) * K_blocks;
    device const uchar* s3_1 = S3 + exp_s_off + ulong(r1) * K_blocks;
    device const bfloat* xp = X + ulong(tok) * K;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    const uint lane_k_off = tid * 8u, lane_b_off = tid * 4u, lane_sb = tid >> 2;
    for (uint k_base = 0; k_base < K; k_base += 256u) {
        uint k = k_base + lane_k_off;
        uint kb = (k_base >> 1) + lane_b_off;
        uint sb = (k_base >> 5) + lane_sb;
        float4 xlo = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
        float4 xhi = float4(*reinterpret_cast<device const bfloat4*>(xp + k + 4u));
        g0 += dot8_fp4(*reinterpret_cast<device const uchar4*>(panel + gate_address272(exp_id,r0,kb)), xlo, xhi) * decode_e8m0(scale_code(s1_0,sb,(P.topk==3u?111u:112u)));
        g1 += dot8_fp4(*reinterpret_cast<device const uchar4*>(panel + gate_address272(exp_id,r1,kb)), xlo, xhi) * decode_e8m0(scale_code(s1_1,sb,(P.topk==3u?111u:112u)));
        u0 += dot8_fp4(*reinterpret_cast<device const uchar4*>(panel + gate_address272(exp_id,r0,kb) + 16384u), xlo, xhi) * decode_e8m0(scale_code(s3_0,sb,(P.topk==3u?111u:112u)));
        u1 += dot8_fp4(*reinterpret_cast<device const uchar4*>(panel + gate_address272(exp_id,r1,kb) + 16384u), xlo, xhi) * decode_e8m0(scale_code(s3_1,sb,(P.topk==3u?111u:112u)));
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (tid == 0u) {
        float rw = pair_w[pair_id], lim = P.swiglu_limit;
        if (lim > 0.0f) {
            g0 = min(g0, lim); u0 = clamp(u0, -lim, lim);
            g1 = min(g1, lim); u1 = clamp(u1, -lim, lim);
        }
        Out[ulong(pair_id) * P.N + r0] = bfloat((g0 / (1.0f + exp(-g0))) * u0 * rw);
        if (row_base + 1u < P.N) Out[ulong(pair_id) * P.N + r1] = bfloat((g1 / (1.0f + exp(-g1))) * u1 * rw);
    }
}


kernel void common97_1_1_9(device const bfloat* X [[buffer(0)]],
    device const uint2* w1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
    device const uint2* w3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],constant MoeParams& P [[buffer(6)]],
    device const uint2* meta1 [[buffer(7)]],device const uint2* meta3 [[buffer(8)]],
    uint tid [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint ng [[simdgroups_per_threadgroup]],uint group [[threadgroup_position_in_grid]] ){
    uint tg=group*ng+sg;
    const uint r0 = tg * 2u, r1 = r0 + 1u;
    if (r0 >= P.N) return;
    constexpr uint K=5120, Kb=160;
    device const uchar* s1p = S1 + (r0 >> 5) * Kb;
    device const uchar* s3p = S3 + (r0 >> 5) * Kb;
    float g0[1u], g1[1u], u0[1u], u1[1u];
    #pragma unroll
    for (uint m = 0; m < 1u; ++m) { g0[m]=0; g1[m]=0; u0[m]=0; u1[m]=0; }

    const uint lk = tid * 8u, lsb = tid >> 2;
    #pragma unroll 1
    for (uint kb = 0; kb < K; kb += 256u) {
        uint k = kb + lk;
        float sc1 = decode_e8m0(s1p[(kb >> 5) + lsb]);
        float sc3 = decode_e8m0(s3p[(kb >> 5) + lsb]);
        bfloat4 xl[1u], xh[1u];
        #pragma unroll
        for (uint m = 0; m < 1u; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            xl[m] = *reinterpret_cast<device const bfloat4*>(xp);
            xh[m] = *reinterpret_cast<device const bfloat4*>(xp + 4u);
        }
        uint index=((r0*K)>>4u)+(k>>3u);
        uint4 G=read77<9>(w1,meta1,index,tid,2304u*K/512u);
        uint4 U=read77<9>(w3,meta3,index,tid,2304u*K/512u);
        { uint2 q=G.xy;
          float4 wl = float4(lut131<9>(q.x)) * sc1, wh = float4(lut131<9>(q.y)) * sc1;
          #pragma unroll
          for (uint m = 0; m < 1u; ++m) g0[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q=G.zw;
          float4 wl = float4(lut131<9>(q.x)) * sc1, wh = float4(lut131<9>(q.y)) * sc1;
          #pragma unroll
          for (uint m = 0; m < 1u; ++m) g1[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q=U.xy;
          float4 wl = float4(lut131<9>(q.x)) * sc3, wh = float4(lut131<9>(q.y)) * sc3;
          #pragma unroll
          for (uint m = 0; m < 1u; ++m) u0[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q=U.zw;
          float4 wl = float4(lut131<9>(q.x)) * sc3, wh = float4(lut131<9>(q.y)) * sc3;
          #pragma unroll
          for (uint m = 0; m < 1u; ++m) u1[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
    }
    #pragma unroll
    for (uint m = 0; m < 1u; ++m) {
        float sg0 = simd_sum(g0[m]), su0 = simd_sum(u0[m]);
        float sg1 = simd_sum(g1[m]), su1 = simd_sum(u1[m]);
        if (tid == 0u) {
            if (P.swiglu_limit > 0.0f) {
                sg0 = min(sg0, P.swiglu_limit); su0 = clamp(su0, -P.swiglu_limit, P.swiglu_limit);
                sg1 = min(sg1, P.swiglu_limit); su1 = clamp(su1, -P.swiglu_limit, P.swiglu_limit);
            }
            Y[ulong(m) * P.N + r0] = bfloat((sg0 / (1.0f + exp(-sg0))) * su0);
            if (r1 < P.N) Y[ulong(m) * P.N + r1] = bfloat((sg1 / (1.0f + exp(-sg1))) * su1);
        }
    }
}


kernel void dense78_share_1_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=1,R=2,K=2304,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}


kernel void common97_2_1_9(device const bfloat* X [[buffer(0)]],
    device const uint2* w1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
    device const uint2* w3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],constant MoeParams& P [[buffer(6)]],
    device const uint2* meta1 [[buffer(7)]],device const uint2* meta3 [[buffer(8)]],
    uint tid [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint ng [[simdgroups_per_threadgroup]],uint group [[threadgroup_position_in_grid]] ){
    uint tg=group*ng+sg;
    const uint r0 = tg * 2u, r1 = r0 + 1u;
    if (r0 >= P.N) return;
    constexpr uint K=5120, Kb=160;
    device const uchar* s1p = S1 + (r0 >> 5) * Kb;
    device const uchar* s3p = S3 + (r0 >> 5) * Kb;
    float g0[2u], g1[2u], u0[2u], u1[2u];
    #pragma unroll
    for (uint m = 0; m < 2u; ++m) { g0[m]=0; g1[m]=0; u0[m]=0; u1[m]=0; }

    const uint lk = tid * 8u, lsb = tid >> 2;
    #pragma unroll 1
    for (uint kb = 0; kb < K; kb += 256u) {
        uint k = kb + lk;
        float sc1 = decode_e8m0(s1p[(kb >> 5) + lsb]);
        float sc3 = decode_e8m0(s3p[(kb >> 5) + lsb]);
        bfloat4 xl[2u], xh[2u];
        #pragma unroll
        for (uint m = 0; m < 2u; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            xl[m] = *reinterpret_cast<device const bfloat4*>(xp);
            xh[m] = *reinterpret_cast<device const bfloat4*>(xp + 4u);
        }
        uint index=((r0*K)>>4u)+(k>>3u);
        uint4 G=read77<9>(w1,meta1,index,tid,2304u*K/512u);
        uint4 U=read77<9>(w3,meta3,index,tid,2304u*K/512u);
        { uint2 q=G.xy;
          float4 wl = float4(lut131<9>(q.x)) * sc1, wh = float4(lut131<9>(q.y)) * sc1;
          #pragma unroll
          for (uint m = 0; m < 2u; ++m) g0[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q=G.zw;
          float4 wl = float4(lut131<9>(q.x)) * sc1, wh = float4(lut131<9>(q.y)) * sc1;
          #pragma unroll
          for (uint m = 0; m < 2u; ++m) g1[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q=U.xy;
          float4 wl = float4(lut131<9>(q.x)) * sc3, wh = float4(lut131<9>(q.y)) * sc3;
          #pragma unroll
          for (uint m = 0; m < 2u; ++m) u0[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
        { uint2 q=U.zw;
          float4 wl = float4(lut131<9>(q.x)) * sc3, wh = float4(lut131<9>(q.y)) * sc3;
          #pragma unroll
          for (uint m = 0; m < 2u; ++m) u1[m] += dot(float4(xl[m]), wl) + dot(float4(xh[m]), wh); }
    }
    #pragma unroll
    for (uint m = 0; m < 2u; ++m) {
        float sg0 = simd_sum(g0[m]), su0 = simd_sum(u0[m]);
        float sg1 = simd_sum(g1[m]), su1 = simd_sum(u1[m]);
        if (tid == 0u) {
            if (P.swiglu_limit > 0.0f) {
                sg0 = min(sg0, P.swiglu_limit); su0 = clamp(su0, -P.swiglu_limit, P.swiglu_limit);
                sg1 = min(sg1, P.swiglu_limit); su1 = clamp(su1, -P.swiglu_limit, P.swiglu_limit);
            }
            Y[ulong(m) * P.N + r0] = bfloat((sg0 / (1.0f + exp(-sg0))) * su0);
            if (r1 < P.N) Y[ulong(m) * P.N + r1] = bfloat((sg1 / (1.0f + exp(-sg1))) * su1);
        }
    }
}


kernel void dense78_share_2_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=2,R=2,K=2304,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    dense78<M,R,K,N,1,true,9>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}

template<uint R,uint H>
inline void read318_8_1body(device const bfloat* Q,device const bfloat* win,device const bfloat* kv,
                       device const int* idx,device const bfloat* alt,device float* S,
                       constant AttnParams& P,uint l,uint3 g){
    uint m=g.z,base=g.x*R*8u,h=g.y*H*8u;
    constexpr uint W=8u;
    uint first=P.start_pos+(P.trunk_len!=0 && m>=P.trunk_len?P.leaf_depth:m)-127u;
    uint last=P.trunk_len!=0 && m>=P.trunk_len?P.start_pos+m:first+127u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 scores[R][H];
    device const bfloat* row[R];
    #pragma unroll
    for(uint i=0;i<R;i++){
        uint j=base+i*8u+r;
        row[i]=base<128u ?win+((j==127u?last:first+j)&255u)*512u:kv+m*512u*512u+(j-128u)*W;
        #pragma unroll
        for(uint j=0;j<H;j++)scores[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    #pragma clang loop unroll_count(8)
    for(uint d=0;d<512u;d+=8u){
        simdgroup_matrix<bfloat,8,8> q[H];
        #pragma unroll
        for(uint j=0;j<H;j++){
            device const bfloat* qp=Q+((m*64u+h+j*8u+c)*512u+d+r);
            q[j].thread_elements()[0]=qp[0];
            q[j].thread_elements()[1]=qp[512];
        }
        #pragma unroll
        for(uint i=0;i<R;i++){
            simdgroup_matrix<bfloat,8,8> k;
            bfloat2 v=*(device const bfloat2*)(row[i]+(base<128u?d:(d%W)+(d/W)*(W*512u))+c);
            k.thread_elements()[0]=v.x;
            k.thread_elements()[1]=v.y;
            #pragma unroll
            for(uint j=0;j<H;j++)simdgroup_multiply_accumulate(scores[i][j],k,q[j],scores[i][j]);
        }
    }
    #pragma unroll
    for(uint i=0;i<R;i++){
        uint key=base+8u*i+r;
        #pragma unroll
        for(uint j=0;j<H;j++){
            device float* p=S+(m*64u+h+8u*j+c)*640u+key;
            p[0]=scores[i][j].thread_elements()[0]*P.scale;
            p[640]=scores[i][j].thread_elements()[1]*P.scale;
        }
    }
}

kernel void read318_8_1(device const bfloat* Q [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device float* S [[buffer(5)]],constant AttnParams& P [[buffer(6)]],uint l [[thread_index_in_simdgroup]],uint3 t [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]]){
    uint3 g=uint3(t.x,t.y,t.z);
    g.x=g.x*2u+sg;
    if(g.x<40u)read318_8_1body<2,1>(Q,win,kv,idx,alt,S,P,l,g);
}
template<uint H,uint D,uint G>
inline void many318_8_1body(device const float* S,device const bfloat* win,device const bfloat* kv,
                        device const int* idx,device const bfloat* alt,device const float* freqs,
                        device bfloat* O,constant AttnParams& P,uint l,uint3 g,uint sg,threadgroup float2* partial){
    uint m=g.z,base=g.x*D*8u,h=g.y*H*8u;
    constexpr uint W=8u;
    uint first=P.start_pos+(P.trunk_len!=0 && m>=P.trunk_len?P.leaf_depth:m)-127u;
    uint last=P.trunk_len!=0 && m>=P.trunk_len?P.start_pos+m:first+127u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 acc[H][D];
    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++)acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    constexpr uint N=640u;
    #pragma clang loop unroll_count(4)
    for(uint k=8u*sg;k<N;k+=8u*G){
        uint key=k+r;
        device const bfloat* kp=k<128u?win+((key==127u?last:first+key)&255u)*512u:kv+m*512u*512u+(key-128u)*W;
        simdgroup_float8x8 v[D];
        #pragma unroll
        for(uint j=0;j<D;j++){
            bfloat2 x=*(device const bfloat2*)(kp+(k<128u?base+j*8u:((base+j*8u)%W)+((base+j*8u)/W)*(W*512u))+c);
            v[j].thread_elements()[0]=float(x.x);
            v[j].thread_elements()[1]=float(x.y);
        }
        #pragma unroll
        for(uint i=0;i<H;i++){
            simdgroup_float8x8 p;
            float2 y=*(device const float2*)(S+((m*64u+h+i*8u+r)*640u+k+c));
            p.thread_elements()[0]=y.x;
            p.thread_elements()[1]=y.y;
            #pragma unroll
            for(uint j=0;j<D;j++)simdgroup_multiply_accumulate(acc[i][j],p,v[j],acc[i][j]);
        }
    }

    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++){
            uint off=((i*D+j)*G+sg)*32u+l;
            partial[off]=float2(acc[i][j].thread_elements()[0],acc[i][j].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos=P.start_pos+(P.trunk_len!=0 && m>=P.trunk_len?P.leaf_depth:m);
    for(uint pair=sg;pair<H*D;pair+=G){
        uint i=pair/D,j=pair%D;
        uint d=base+j*8u+c;
        float2 v(0.f);
        #pragma unroll
        for(uint a=0;a<G;a++)v+=partial[(pair*G+a)*32u+l];
        float2 rot=d>=448u?*(device const float2*)(freqs+pos*64u+d-448u):float2(1,0);
        float2 z=float2(v.x*rot.x+v.y*rot.y,v.y*rot.x-v.x*rot.y);
        *(device bfloat2*)(O+(m*64u+h+8u*i+r)*512u+d)=bfloat2(z);
    }
}


kernel void many318_8_1(device const float* S [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device const float* freqs [[buffer(5)]],device bfloat* O [[buffer(6)]],constant AttnParams& P [[buffer(7)]],uint l [[thread_index_in_simdgroup]],uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float2 part[2048];
    many318_8_1body<4,2,8>(S,win,kv,idx,alt,freqs,O,P,l,g,sg,part);
}
template<uint H,uint D,uint G>
inline void few318_8_1body(device const float* S,device const bfloat* win,device const bfloat* kv,
                        device const int* idx,device const bfloat* alt,device const float* freqs,
                        device bfloat* O,constant AttnParams& P,uint l,uint3 g,uint sg,threadgroup float2* partial){
    uint m=g.z,base=g.x*D*8u,h=g.y*H*8u;
    constexpr uint W=8u;
    uint first=P.start_pos+(P.trunk_len!=0 && m>=P.trunk_len?P.leaf_depth:m)-127u;
    uint last=P.trunk_len!=0 && m>=P.trunk_len?P.start_pos+m:first+127u;
    uint r=((l/4u)&4u)+(l/2u)%4u, c=((l/4u)&2u)*2u+(l%2)*2u;
    simdgroup_float8x8 acc[H][D];
    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++)acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    constexpr uint N=640u;
    #pragma clang loop unroll_count(5)
    for(uint k=8u*sg;k<N;k+=8u*G){
        uint key=k+r;
        device const bfloat* kp=k<128u?win+((key==127u?last:first+key)&255u)*512u:kv+m*512u*512u+(key-128u)*W;
        simdgroup_float8x8 v[D];
        #pragma unroll
        for(uint j=0;j<D;j++){
            bfloat2 x=*(device const bfloat2*)(kp+(k<128u?base+j*8u:((base+j*8u)%W)+((base+j*8u)/W)*(W*512u))+c);
            v[j].thread_elements()[0]=float(x.x);
            v[j].thread_elements()[1]=float(x.y);
        }
        #pragma unroll
        for(uint i=0;i<H;i++){
            simdgroup_float8x8 p;
            float2 y=*(device const float2*)(S+((m*64u+h+i*8u+r)*640u+k+c));
            p.thread_elements()[0]=y.x;
            p.thread_elements()[1]=y.y;
            #pragma unroll
            for(uint j=0;j<D;j++)simdgroup_multiply_accumulate(acc[i][j],p,v[j],acc[i][j]);
        }
    }

    #pragma unroll
    for(uint i=0;i<H;i++){
        #pragma unroll
        for(uint j=0;j<D;j++){
            uint off=((i*D+j)*G+sg)*32u+l;
            partial[off]=float2(acc[i][j].thread_elements()[0],acc[i][j].thread_elements()[1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos=P.start_pos+(P.trunk_len!=0 && m>=P.trunk_len?P.leaf_depth:m);
    for(uint pair=sg;pair<H*D;pair+=G){
        uint i=pair/D,j=pair%D;
        uint d=base+j*8u+c;
        float2 v(0.f);
        #pragma unroll
        for(uint a=0;a<G;a++)v+=partial[(pair*G+a)*32u+l];
        float2 rot=d>=448u?*(device const float2*)(freqs+pos*64u+d-448u):float2(1,0);
        float2 z=float2(v.x*rot.x+v.y*rot.y,v.y*rot.x-v.x*rot.y);
        *(device bfloat2*)(O+(m*64u+h+8u*i+r)*512u+d)=bfloat2(z);
    }
}


kernel void few318_8_1(device const float* S [[buffer(0)]],device const bfloat* win [[buffer(1)]],device const bfloat* kv [[buffer(2)]],device const int* idx [[buffer(3)]],device const bfloat* alt [[buffer(4)]],device const float* freqs [[buffer(5)]],device bfloat* O [[buffer(6)]],constant AttnParams& P [[buffer(7)]],uint l [[thread_index_in_simdgroup]],uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float2 part[1024];
    few318_8_1body<2,2,8>(S,win,kv,idx,alt,freqs,O,P,l,g.yxz,sg,part);
}
kernel void pack318_8_1(device const bfloat* kv [[buffer(0)]],device const int* ids [[buffer(1)]],
                device const bfloat* alt [[buffer(2)]],device bfloat* out [[buffer(3)]],
                constant AttnParams& P [[buffer(4)]],uint3 g [[thread_position_in_grid]]){
    constexpr uint W=8u;
    uint m=g.z,j=g.y,d=g.x*8u;
    uint key=uint(ids[m*512u+j]);
    bool leaf=(P.trunk_len && m>=P.trunk_len && key==P.alt_comp_pos);
    device const bfloat* row=leaf?alt+(m-P.trunk_len)*512u:kv+key*512u;
    unsigned offset=m*512u*512u+(d/W)*W*512u+j*W+d%W;
    *(device uint4*)(out+offset)=*(device const uint4*)(row+d);
}

constant ushort tags342[256]={1u,3u,5u,9u,17u,33u,65u,129u,257u,513u,1025u,2049u,4097u,8193u,16385u,32769u,3u,2u,6u,10u,18u,34u,66u,130u,258u,514u,1026u,2050u,4098u,8194u,16386u,32770u,5u,6u,4u,12u,20u,36u,68u,132u,260u,516u,1028u,2052u,4100u,8196u,16388u,32772u,9u,10u,12u,8u,24u,40u,72u,136u,264u,520u,1032u,2056u,4104u,8200u,16392u,32776u,17u,18u,20u,24u,16u,48u,80u,144u,272u,528u,1040u,2064u,4112u,8208u,16400u,32784u,33u,34u,36u,40u,48u,32u,96u,160u,288u,544u,1056u,2080u,4128u,8224u,16416u,32800u,65u,66u,68u,72u,80u,96u,64u,192u,320u,576u,1088u,2112u,4160u,8256u,16448u,32832u,129u,130u,132u,136u,144u,160u,192u,128u,384u,640u,1152u,2176u,4224u,8320u,16512u,32896u,257u,258u,260u,264u,272u,288u,320u,384u,256u,768u,1280u,2304u,4352u,8448u,16640u,33024u,513u,514u,516u,520u,528u,544u,576u,640u,768u,512u,1536u,2560u,4608u,8704u,16896u,33280u,1025u,1026u,1028u,1032u,1040u,1056u,1088u,1152u,1280u,1536u,1024u,3072u,5120u,9216u,17408u,33792u,2049u,2050u,2052u,2056u,2064u,2080u,2112u,2176u,2304u,2560u,3072u,2048u,6144u,10240u,18432u,34816u,4097u,4098u,4100u,4104u,4112u,4128u,4160u,4224u,4352u,4608u,5120u,6144u,4096u,12288u,20480u,36864u,8193u,8194u,8196u,8200u,8208u,8224u,8256u,8320u,8448u,8704u,9216u,10240u,12288u,8192u,24576u,40960u,16385u,16386u,16388u,16392u,16400u,16416u,16448u,16512u,16640u,16896u,17408u,18432u,20480u,24576u,16384u,49152u,32769u,32770u,32772u,32776u,32784u,32800u,32832u,32896u,33024u,33280u,33792u,34816u,36864u,40960u,49152u,32768u};
template<uint variant>
inline uint4 read342(device const uint2* data,device const uint2* meta,uint i,uint l,uint groups){
    uint t=i>>5u;
    device const uint2* p=data+56u*t;
    uint2 head=meta[t];
    uint2 a=p[l];
    uint c=((device const uint*)(p+32u))[l];
    uint d=((device const ushort*)(p+48u))[l];
    const uint m=0x40404040u;
    const uint t0=(d&255u)|((d&0xff00u)<<8u);
    const uint f=((a.x&m)<<1u)|((a.y&m)>>1u)|((c&m)>>2u)|(t0&0x000f000fu)|((t0&0x00f000f0u)<<4u);
    const uint4 g=uint4(a,c,f);
    device const uchar* stream=(device const uchar*)(meta+groups);
    uint rank=popcount(head.x&((1u<<l)-1u));
    uint wide=(head.y>>31u);
    uint offset=head.y&0x7fffffffu;
    uint present=(head.x>>l)&1u;
    uint tag=0;
    if((variant&1u)||present){
        device const uchar* start=stream+offset;
        if(variant&4u){
            uint bits=start[rank<<wide];
            uint packed=(variant&2u)?uint(tags342[bits]):((1u<<(bits&15u))|(1u<<(bits>>4u)));
            if(wide)packed=bits|(uint(start[rank*2u+1u])<<8u);
            tag=packed;
        }else if(wide){
            tag=uint(((device const ushort*)start)[rank]);
        }else{
            uint v=start[rank];
            if(variant&2u)tag=uint(tags342[v]);
            else tag=(1u<<(v&15u))|(1u<<(v>>4u));
        }
    }
    tag*=present;
    uint4 z=g|0x40404040u;
    uint4 flag=(uint4(tag,tag>>4u,tag>>8u,tag>>12u)&15u);
    flag=(flag*0x08102040u)&0x40404040u;
    return z^flag;
}
kernel void verify342(device const uint2* src [[buffer(0)]],device const uint2* packed [[buffer(1)]],
                      device const uint2* meta [[buffer(2)]],device atomic_uint* errors [[buffer(3)]],
                      constant uint2& dims [[buffer(4)]],uint i [[thread_position_in_grid]],
                      uint l [[thread_index_in_simdgroup]]){
    uint k=dims.x>>3u;
    uint off=i/k*(k*2u)+i%k;
    uint4 z=read342<1>(packed,meta,i,l,dims.y);
    uint4 a=z;
    if(any(a!=uint4(src[off],src[off+k])) ||
       any(as_type<uchar4>(a.x&0x7f7f7f7fu)==uchar4(127)) || any(as_type<uchar4>(a.y&0x7f7f7f7fu)==uchar4(127)) ||
       any(as_type<uchar4>(a.z&0x7f7f7f7fu)==uchar4(127)) || any(as_type<uchar4>(a.w&0x7f7f7f7fu)==uchar4(127)))atomic_fetch_add_explicit(errors,1u,memory_order_relaxed);
}
// Compact only the exact E4M3 exception masks. Never modify a sign,
// exponent, mantissa or scale. A group with any long mask uses raw words.
kernel void lengths345(device const ushort* masks [[buffer(0)]],
                       device uint2* desc [[buffer(1)]],
                       constant uint2& dims [[buffer(2)]],
                       uint i [[thread_position_in_grid]],uint l [[thread_index_in_simdgroup]]){
    uint v=uint(masks[i]);
    uint live=simd_sum(v?(1u<<l):0u);
    uint wide=simd_max(uint(popcount(v)>2u));
    if(l==0u)desc[i>>5u]=uint2(live,wide);
}
kernel void compact345(device const uint2* desc [[buffer(0)]],device const ushort* masks [[buffer(1)]],
                       device uint2* meta [[buffer(2)]],constant uint2& dims [[buffer(3)]],
                       uint i [[thread_position_in_grid]],uint l [[thread_index_in_simdgroup]]){
    uint2 h=desc[i>>5u];
    if(!l)meta[i>>5u]=h;
    device uchar* stream=(device uchar*)(meta+dims.y);
    if(h.x&(1u<<l)){
        uint v=uint(masks[i]);
        uint rank=popcount(h.x&((1u<<l)-1u));
        device uchar* base=stream+(h.y&0x7fffffffu);
        if(h.y>>31u)((device ushort*)base)[rank]=ushort(v);
        else base[rank]=uchar(ctz(v)|((31u-clz(v))<<4u));
    }
    // Padding for absent lanes, including after the last non-empty group.
    if(i==0u){
        uint2 last=desc[dims.y-1u];
        uint end=(last.y&0x7fffffffu)+(popcount(last.x)<<(last.y>>31u));
        stream[end]=0;stream[end+1u]=0;
    }
}

template<uint M,uint R,uint K,uint N,uint U,bool early,uint V,uint variant>
inline void packed345(device const bfloat* x,device const uint2* packed,device const uint2* meta,device const uchar* s,
                    thread float (&acc)[R][M],uint l,uint rb,uint base){
    #pragma unroll
    for(uint r=0;r<R;r++)
        #pragma unroll
        for(uint m=0;m<M;m++)acc[r][m]=0.f;
    for(uint kb=0;kb<K;kb+=256u*U){
        #pragma unroll
        for(uint u=0;u<U;u++){
            if(kb+u*256u>=K)break;
            uint k=kb+u*256u+l*8u;
            float scale=decode_e8m0(s[(rb>>5u)*(K>>5u)+(k>>5u)]);
            half4 xl[M],xh[M],wl[R],wh[R];
            if(early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                }
            }
            #pragma unroll
            for(uint r=0;r<R;r+=2){
                uint i=((rb+r)*K>>4u)+(k>>3u);
                uint4 v=read342<variant-1u>(packed,meta,i,l,N*K/512u);
                wl[r]=lut131<V>(v.x);wh[r]=lut131<V>(v.y);
                wl[r+1]=lut131<V>(v.z);wh[r+1]=lut131<V>(v.w);
                if(early){
                    #pragma unroll
                    for(uint m=0;m<M;m++){
                        acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                        acc[r+1][m]+=float(dot(xl[m],wl[r+1])+dot(xh[m],wh[r+1]));
                    }
                }
            }
            if(!early){
                #pragma unroll
                for(uint m=0;m<M;m++){
                    device const bfloat4* a=(device const bfloat4*)(x+m*(K==4096?32768:K)+base+k);
                    xl[m]=half4(float4(a[0])*scale);xh[m]=half4(float4(a[1])*scale);
                    #pragma unroll
                    for(uint r=0;r<R;r++)acc[r][m]+=float(dot(xl[m],wl[r])+dot(xh[m],wh[r]));
                }
            }
        }
    }
}
kernel void small345_2_query_1_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=1,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    packed345<M,R,K,N,1,true,9,2>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}
kernel void small345_2_query_2_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=2,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    packed345<M,R,K,N,1,true,9,2>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}
kernel void small345_2_query_3_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device const float* freqs [[buffer(3)]], device bfloat* y [[buffer(4)]], constant WqbRopeParams& p [[buffer(5)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=3,R=2,K=1280,N=32768;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    packed345<M,R,K,N,1,true,9,2>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r+=2u){
            float a=simd_sum(acc[r][m]),b=simd_sum(acc[r+1][m]);
            if(!l){
                uint i=rb+r, j=m*N+i;
                if((i&511u)>=448u) {
                    uint pos=p.start_pos+((p.trunk_len && m>=p.trunk_len)?p.leaf_depth:m);
                    device const float* f=freqs+pos*64u+(i&63u);
                    y[j]=bfloat(a*f[0]-b*f[1]);
                    y[j+1]=bfloat(a*f[1]+b*f[0]);
                }else{y[j]=bfloat(a);y[j+1u]=bfloat(b);}
            }
        }
    }
}




kernel void small345_2_group_1_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=1,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    packed345<M,R,K,N,1,true,9,2>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}
kernel void small345_2_group_2_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=2,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    packed345<M,R,K,N,1,true,9,2>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}
kernel void small345_2_group_3_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=3,R=2,K=4096,N=8192;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    packed345<M,R,K,N,1,true,9,2>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}




kernel void small345_2_project_1_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=1,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    packed345<M,R,K,N,1,true,9,2>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}
kernel void small345_2_project_2_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=2,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    packed345<M,R,K,N,1,true,9,2>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}
kernel void small345_2_project_3_2_1_1_9(
    device const bfloat* x [[buffer(0)]],device const uint2* packed [[buffer(1)]],device const uint2* meta [[buffer(6)]],
    device const uchar* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],constant GemmParams& p [[buffer(4)]],
    uint l [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],
    uint nt [[simdgroups_per_threadgroup]],uint tg [[threadgroup_position_in_grid]]){
    constexpr uint M=3,R=2,K=8192,N=5120;
    float acc[R][M];
    const uint rb=(tg*nt+sg)*R;
    const uint base=(K==4096)?(rb>>10u)*4096u:0u;
    packed345<M,R,K,N,1,true,9,2>(x,packed,meta,scales,acc,l,rb,base);
    #pragma unroll
    for(uint m=0;m<M;m++){

        #pragma unroll
        for(uint r=0;r<R;r++){
            float val=simd_sum(acc[r][m]);
            if(!l)y[m*N+rb+r]=bfloat(val);
        }
    }
}





kernel void g400_2_1_1(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
             device const DedupExp* d [[buffer(5)]],device bfloat* out [[buffer(6)]],
             constant MoeParams& p [[buffer(7)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(8)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*2u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31){
        {
            project_gates272<2,1,1,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
    }else{
        {
            project_gates272<2,1,1,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
    }
}

kernel void g400_2_1_2(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
             device const DedupExp* d [[buffer(5)]],device bfloat* out [[buffer(6)]],
             constant MoeParams& p [[buffer(7)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(8)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*2u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31){
        if(rem==1u){
            project_gates272<2,1,1,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            project_gates272<2,1,2,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
    }else{
        if(rem==1u){
            project_gates272<2,1,1,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            project_gates272<2,1,2,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
    }
}

kernel void g400_2_1_3(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
             device const DedupExp* d [[buffer(5)]],device bfloat* out [[buffer(6)]],
             constant MoeParams& p [[buffer(7)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(8)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*2u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31){
        if(rem==1u){
            project_gates272<2,1,1,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==2u){
            project_gates272<2,1,2,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            project_gates272<2,1,3,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
    }else{
        if(rem==1u){
            project_gates272<2,1,1,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==2u){
            project_gates272<2,1,2,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            project_gates272<2,1,3,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
    }
}

kernel void g400_2_1_4(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],
             device const uchar* W3 [[buffer(3)]],device const uchar* S3 [[buffer(4)]],
             device const DedupExp* d [[buffer(5)]],device bfloat* out [[buffer(6)]],
             constant MoeParams& p [[buffer(7)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(8)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*2u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31){
        if(rem==1u){
            project_gates272<2,1,1,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==2u){
            project_gates272<2,1,2,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==3u){
            project_gates272<2,1,3,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            project_gates272<2,1,4,true,true,true,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
    }else{
        if(rem==1u){
            project_gates272<2,1,1,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==2u){
            project_gates272<2,1,2,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==3u){
            project_gates272<2,1,3,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            project_gates272<2,1,4,true,true,false,64,64,2>(x,W1,S1+offset,W3,S3+offset,e,out,p,l,rb,0u);
            return;
        }
    }
}

kernel void d400_4_1_1(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],

             device const DedupExp* d [[buffer(3)]],device bfloat* out [[buffer(4)]],
             constant MoeParams& p [[buffer(5)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(6)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*4u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31){
        {
            band69<4,1,1,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
    }else{
        {
            band69<4,1,1,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
    }
}

kernel void d400_4_1_2(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],

             device const DedupExp* d [[buffer(3)]],device bfloat* out [[buffer(4)]],
             constant MoeParams& p [[buffer(5)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(6)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*4u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31){
        if(rem==1u){
            band69<4,1,1,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            band69<4,1,2,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
    }else{
        if(rem==1u){
            band69<4,1,1,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            band69<4,1,2,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
    }
}

kernel void d400_4_1_3(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],

             device const DedupExp* d [[buffer(3)]],device bfloat* out [[buffer(4)]],
             constant MoeParams& p [[buffer(5)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(6)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*4u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31){
        if(rem==1u){
            band69<4,1,1,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==2u){
            band69<4,1,2,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            band69<4,1,3,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
    }else{
        if(rem==1u){
            band69<4,1,1,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==2u){
            band69<4,1,2,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            band69<4,1,3,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
    }
}

kernel void d400_4_1_4(device const bfloat* x [[buffer(0)]],
             device const uchar* W1 [[buffer(1)]],device const uchar* S1 [[buffer(2)]],

             device const DedupExp* d [[buffer(3)]],device bfloat* out [[buffer(4)]],
             constant MoeParams& p [[buffer(5)]],uint l [[thread_index_in_simdgroup]],
             uint sg [[simdgroup_index_in_threadgroup]],uint2 tg [[threadgroup_position_in_grid]],
             constant uint* desc [[buffer(6)]],uint nt [[simdgroups_per_threadgroup]]){
    uint rb=(tg.x*nt+sg)*4u;
    device const DedupExp& e=d[tg.y];
    uint rem=e.count;
    uint m=desc[e.exp_id];
    uint offset=m&0x7fffffffu;
    if(m>>31){
        if(rem==1u){
            band69<4,1,1,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==2u){
            band69<4,1,2,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==3u){
            band69<4,1,3,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            band69<4,1,4,false,true,true>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
    }else{
        if(rem==1u){
            band69<4,1,1,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==2u){
            band69<4,1,2,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        if(rem==3u){
            band69<4,1,3,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
        {
            band69<4,1,4,false,true,false>(x,W1,S1+offset,W1,S1+offset,e,out,p,l,rb,0u);
            return;
        }
    }
}

// Compact expert tiles for short text prefills.
kernel void route_short_prefill(
    device const uint*  pair_tok   [[buffer(0)]],
    device const uint*  pair_exp   [[buffer(1)]],
    device const float* pair_w     [[buffer(2)]],
    device uint*        sorted_tok [[buffer(3)]],
    device float*       sorted_w   [[buffer(4)]],
    device uint*        pair_to_s  [[buffer(5)]],
    device MoeTile*     tiles16    [[buffer(6)]],
    device MoeTile*     tiles32    [[buffer(7)]],
    device uint*        ind_w13    [[buffer(8)]],
    device uint*        ind_w2     [[buffer(9)]],
    constant MoeParams& P          [[buffer(10)]],
    device MoeTile*     tiles8     [[buffer(11)]],
    constant uint*      widths     [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384], cursors[384];
    for (uint e = tid; e < 384u; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < P.num_pairs; p += 256u) atomic_fetch_add_explicit(&counts[pair_exp[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc=0, nt32=0, nt16=0, nt8=0;
        // Stable pair order. Only split the last padded tile per expert.
        // Retain the original 16-row SwiGLU path below 256 tokens.
        const uint full=P.M>=256u ? 32u : 16u;
        for(uint e=0;e<384u;++e){
            uint count=atomic_load_explicit(&counts[e],memory_order_relaxed);
            atomic_store_explicit(&cursors[e],acc,memory_order_relaxed);
            for(uint j=0;j<count;j+=full){
                const uint len=min(full,count-j);
                const MoeTile tile={e,acc+j,len,0u};
                if(len>16u)tiles32[nt32++]=tile;
                else if(len>8u)tiles16[nt16++]=tile;
                else tiles8[nt8++]=tile;
            }
            acc+=count;
        }
        for(uint i=0;i<3;++i){
            uint n=i==0 ? nt8 : i==1 ? nt16 : nt32;
            ind_w13[3*i]=2304u/widths[i]; ind_w13[3*i+1]=n; ind_w13[3*i+2]=1;
            ind_w2[3*i]=5120u/widths[3+i]; ind_w2[3*i+1]=n; ind_w2[3*i+2]=1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scatter in ascending pair order so a given token always uses the
    // same matrix tile even when SIMD groups finish in different orders.
    threadgroup atomic_uint bitmap[8*384];
    for(uint start=0;start<P.num_pairs;start+=256u) {
        uint p=start+tid;
        bool valid=p<P.num_pairs;
        uint e=valid?pair_exp[p]:0u;
        uint warp=tid>>5,lane=tid&31u;
        for(uint i=tid;i<8u*384u;i+=256u)atomic_store_explicit(&bitmap[i],0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(valid)atomic_fetch_or_explicit(&bitmap[warp*384u+e],1u<<lane,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix=0,sum=0;
        if(valid){
            #pragma unroll
            for(uint j=0;j<8u;j++){
                uint bits=atomic_load_explicit(&bitmap[j*384+e],memory_order_relaxed);
                sum+=popcount(bits);
                if(j<warp)prefix+=popcount(bits);
                if(j==warp)prefix+=popcount(bits&((1u<<lane)-1u));
            }
            uint target=atomic_load_explicit(&cursors[e],memory_order_relaxed)+prefix;
            sorted_tok[target]=pair_tok[p];
            sorted_w[target]=pair_w[p];
            pair_to_s[p]=target;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(valid && prefix==0u)atomic_fetch_add_explicit(&cursors[e],sum,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Exact E2M1 * power-of-two E8M0. Each component of every product is BF16.
inline void unpack_prefill_fp4(threadgroup bfloat* dst, uint2 bits, uchar scale){
    bfloat sc = decode_e8m0_bf_v8(scale);
    *reinterpret_cast<threadgroup bfloat4*>(dst+ 0u)=bfloat4(FP4_PAIR_LUT_BF[bits.x&255u],FP4_PAIR_LUT_BF[(bits.x>>8)&255u])*sc;
    *reinterpret_cast<threadgroup bfloat4*>(dst+ 4u)=bfloat4(FP4_PAIR_LUT_BF[(bits.x>>16)&255u],FP4_PAIR_LUT_BF[bits.x>>24])*sc;
    *reinterpret_cast<threadgroup bfloat4*>(dst+ 8u)=bfloat4(FP4_PAIR_LUT_BF[bits.y&255u],FP4_PAIR_LUT_BF[(bits.y>>8)&255u])*sc;
    *reinterpret_cast<threadgroup bfloat4*>(dst+12u)=bfloat4(FP4_PAIR_LUT_BF[(bits.y>>16)&255u],FP4_PAIR_LUT_BF[bits.y>>24])*sc;
}

kernel void prefill_gates_8(
    device const bfloat*  X          [[buffer(0)]],
    device const uchar*   W1         [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uchar*   W3         [[buffer(3)]], device const uchar* S3 [[buffer(4)]],
    device const uint*    sorted_tok [[buffer(5)]],
    device const float*   sorted_w   [[buffer(6)]],
    device const MoeTile* tiles      [[buffer(7)]],
    device bfloat*        Out        [[buffer(8)]],
    constant MoeParams&   P          [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {

    constexpr uint BM=8u,BN=16u,SG=1u,BK=32u,NT=32u;
    const MoeTile tile=tiles[tg.y];
    const uint n_base=tg.x*BN;
    const uint K=P.K, Kb=K/32;
    const ulong es=ulong(tile.exp_id)*ulong(P.N)*Kb;
    threadgroup float scratch[640];
    threadgroup bfloat* work=reinterpret_cast<threadgroup bfloat*>(scratch);
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    using FragA=tensor<threadgroup bfloat,extents<int32_t,BK,BM>,tensor_inline>;
    using FragB=tensor<threadgroup bfloat,extents<int32_t,BK,BN>,tensor_inline>;
    auto c1=op.template get_destination_cooperative_tensor<FragA,FragB,float>();
    #pragma unroll
    for(unsigned short i=0;i<c1.get_capacity();++i)c1[i]=0.f;

    auto c3=op.template get_destination_cooperative_tensor<FragA,FragB,float>();
    #pragma unroll
    for(unsigned short i=0;i<c3.get_capacity();++i)c3[i]=0.f;
    device const uchar* panel=tile.exp_id<192u ? W1 : W3;
    threadgroup uint tokens[BM];
    for(uint row=tid;row<tile.count;row+=NT)tokens[row]=sorted_tok[tile.start+row];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for(uint kb=0;kb<K;kb+=BK){
        threadgroup bfloat* As=work;
        threadgroup bfloat* B=As+BM*BK;
        #pragma unroll
        for(uint j=0;j<(BM*4u+NT-1u)/NT;++j){
            uint t=tid+j*NT,row=t>>2u,col=(t&3u)*8u;
            if(row<BM){
                uint4 a=uint4(0);
                if(row<tile.count)a=*reinterpret_cast<device const uint4*>(X+ulong(tokens[row])*K+kb+col);
                *reinterpret_cast<threadgroup uint4*>(As+row*BK+col)=a;
            }
        }
        #pragma unroll
        for(uint j=0;j<(BN*2u+NT-1u)/NT;++j){
            uint t=tid+j*NT,row=t>>1u,hi=t&1u;
            if(row<BN){
                const uint gn=n_base+row;
                const ulong so=es+ulong(gn)*Kb+(kb>>5u);
                threadgroup bfloat* dst=B+row*BK+hi*16u;

                const uint wo=gate_address272(tile.exp_id,gn,(kb>>1u)+hi*8u);
                uint2 v1=*reinterpret_cast<device const uint2*>(panel+wo);
                uint2 v3=*reinterpret_cast<device const uint2*>(panel+wo+16384u);
                unpack_prefill_fp4(dst,v1,scale_code(S1,so,112u));
                unpack_prefill_fp4(dst+BN*BK,v3,scale_code(S3,so,112u));

            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto tA=FragA(As,extents<int32_t,BK,BM>());
        auto tB=FragB(B,extents<int32_t,BK,BN>());
        op.run(tA,tB,c1);

        auto tC=FragB(B+BN*BK,extents<int32_t,BK,BN>());
        op.run(tA,tC,c3);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* C1 = scratch;
    threadgroup float* C3 = scratch + BM * BN;
    auto tC1 = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(C1, extents<int32_t, BN, BM>());
    auto tC3 = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(C3, extents<int32_t, BN, BM>());
    c1.store(tC1);
    c3.store(tC3);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += NT) {
        uint r = idx / BN, c = idx % BN;
        if (r < tile.count && n_base + c < P.N) {
            float g = C1[idx], u = C3[idx];
            if (P.swiglu_limit > 0.0f) { g = min(g, P.swiglu_limit); u = clamp(u, -P.swiglu_limit, P.swiglu_limit); }
            float rw = sorted_w[tile.start + r];
            Out[ulong(tile.start + r) * P.N + (n_base + c)] = bfloat((g / (1.0f + exp(-g))) * u * rw);
        }
    }
}
// Alternate the threadgroup work buffers. The end of each load waits for
// all threads to finish the previous multiplication before reusing its inputs.
kernel void prefill_down_8(
    device const bfloat*  Mid   [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    device bfloat*        Out   [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {

    constexpr uint BM=8u,BN=32u,SG=2u,BK=32u,NT=64u;
    const MoeTile tile=tiles[tg.y];
    const uint n_base=tg.x*BN;
    const uint K=P.K, Kh=K/2, Kb=K/32;
    const ulong es=ulong(tile.exp_id)*ulong(P.N)*Kb;
    threadgroup float scratch[1280];
    threadgroup bfloat* work=reinterpret_cast<threadgroup bfloat*>(scratch);
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    using FragA=tensor<threadgroup bfloat,extents<int32_t,BK,BM>,tensor_inline>;
    using FragB=tensor<threadgroup bfloat,extents<int32_t,BK,BN>,tensor_inline>;
    auto c1=op.template get_destination_cooperative_tensor<FragA,FragB,float>();
    #pragma unroll
    for(unsigned short i=0;i<c1.get_capacity();++i)c1[i]=0.f;
    const ulong ew=ulong(tile.exp_id)*ulong(P.N)*Kh;

    for(uint kb=0;kb<K;kb+=BK){
        constexpr uint step=(BM+1*BN)*BK;
        threadgroup bfloat* As=work+((kb>>5u)&1u)*step;
        threadgroup bfloat* B=As+BM*BK;
        #pragma unroll
        for(uint j=0;j<(BM*4u+NT-1u)/NT;++j){
            uint t=tid+j*NT,row=t>>2u,col=(t&3u)*8u;
            if(row<BM){
                uint4 a=uint4(0);
                if(row<tile.count)a=*reinterpret_cast<device const uint4*>(Mid+ulong(tile.start+row)*K+kb+col);
                *reinterpret_cast<threadgroup uint4*>(As+row*BK+col)=a;
            }
        }
        #pragma unroll
        for(uint j=0;j<(BN*2u+NT-1u)/NT;++j){
            uint t=tid+j*NT,row=t>>1u,hi=t&1u;
            if(row<BN){
                const uint gn=n_base+row;
                const ulong so=es+ulong(gn)*Kb+(kb>>5u);
                threadgroup bfloat* dst=B+row*BK+hi*16u;

                uint2 v=*reinterpret_cast<device const uint2*>(W2+ew+ulong(gn)*Kh+(kb>>1u)+hi*8u);
                unpack_prefill_fp4(dst,v,scale_code(S2,so,112u));

            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA=FragA(As,extents<int32_t,BK,BM>());
        auto tB=FragB(B,extents<int32_t,BK,BN>());
        op.run(tA,tB,c1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto dest=tensor<threadgroup float,extents<int32_t,BN,BM>,tensor_inline>(scratch,extents<int32_t,BN,BM>());
    c1.store(dest);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint idx=tid;idx<BM*BN;idx+=NT){
        uint r=idx/BN,c=idx%BN;
        if(r<tile.count)Out[ulong(tile.start+r)*P.N+n_base+c]=bfloat(scratch[idx]);
    }
}

kernel void prefill_down_16(
    device const bfloat*  Mid   [[buffer(0)]],
    device const uchar*   W2    [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const MoeTile* tiles [[buffer(3)]],
    device bfloat*        Out   [[buffer(4)]],
    constant MoeParams&   P     [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {

    constexpr uint BM=16u,BN=32u,SG=2u,BK=32u,NT=64u;
    const MoeTile tile=tiles[tg.y];
    const uint n_base=tg.x*BN;
    const uint K=P.K, Kh=K/2, Kb=K/32;
    const ulong es=ulong(tile.exp_id)*ulong(P.N)*Kb;
    threadgroup float scratch[1536];
    threadgroup bfloat* work=reinterpret_cast<threadgroup bfloat*>(scratch);
    constexpr auto desc=matmul2d_descriptor(BM,BN,BK,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    using FragA=tensor<threadgroup bfloat,extents<int32_t,BK,BM>,tensor_inline>;
    using FragB=tensor<threadgroup bfloat,extents<int32_t,BK,BN>,tensor_inline>;
    auto c1=op.template get_destination_cooperative_tensor<FragA,FragB,float>();
    #pragma unroll
    for(unsigned short i=0;i<c1.get_capacity();++i)c1[i]=0.f;
    const ulong ew=ulong(tile.exp_id)*ulong(P.N)*Kh;

    for(uint kb=0;kb<K;kb+=BK){
        constexpr uint step=(BM+1*BN)*BK;
        threadgroup bfloat* As=work+((kb>>5u)&1u)*step;
        threadgroup bfloat* B=As+BM*BK;
        #pragma unroll
        for(uint j=0;j<(BM*4u+NT-1u)/NT;++j){
            uint t=tid+j*NT,row=t>>2u,col=(t&3u)*8u;
            if(row<BM){
                uint4 a=uint4(0);
                if(row<tile.count)a=*reinterpret_cast<device const uint4*>(Mid+ulong(tile.start+row)*K+kb+col);
                *reinterpret_cast<threadgroup uint4*>(As+row*BK+col)=a;
            }
        }
        #pragma unroll
        for(uint j=0;j<(BN*2u+NT-1u)/NT;++j){
            uint t=tid+j*NT,row=t>>1u,hi=t&1u;
            if(row<BN){
                const uint gn=n_base+row;
                const ulong so=es+ulong(gn)*Kb+(kb>>5u);
                threadgroup bfloat* dst=B+row*BK+hi*16u;

                uint2 v=*reinterpret_cast<device const uint2*>(W2+ew+ulong(gn)*Kh+(kb>>1u)+hi*8u);
                unpack_prefill_fp4(dst,v,scale_code(S2,so,112u));

            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA=FragA(As,extents<int32_t,BK,BM>());
        auto tB=FragB(B,extents<int32_t,BK,BN>());
        op.run(tA,tB,c1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto dest=tensor<threadgroup float,extents<int32_t,BN,BM>,tensor_inline>(scratch,extents<int32_t,BN,BM>());
    c1.store(dest);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint idx=tid;idx<BM*BN;idx+=NT){
        uint r=idx/BN,c=idx%BN;
        if(r<tile.count)Out[ulong(tile.start+r)*P.N+n_base+c]=bfloat(scratch[idx]);
    }
}
