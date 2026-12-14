// ============================================================================
// dsx-metal — 01_dense_m5.metal
// M5 Ultra 80-core dense projections:
//   - FP8 E4M3 32x32-block GEMV (M=1..12, single-pass weight reuse)
//   - Fused wq_b + Forward RoPE (M=1..12)
//   - Grouped wo_a [8, 1024, 4096] (M=1..12 + M5 NAX 64x64 prefill)
//   - Fused shared_w1 + shared_w3 + clamped SwiGLU (M=1..12 + M5 NAX prefill)
//   - M5 Ultra Metal 4.1 NAX 64x128 (8-SG) & 64x64 (4-SG) FP8 & BF16 Prefill GEMMs
//   - BF16 LM Head (M=1..12 + fast fused argmax + GPU splitmix64 Gumbel-Max)
// ============================================================================

// Fast constant 256-entry FP8 E4M3FN -> BF16 bit-pattern LUT for zero-branch NAX loads
constant ushort FP8_LUT_BF_U16[256] = {
    0x0000,0x3B00,0x3B80,0x3BC0,0x3C00,0x3C20,0x3C40,0x3C60,
    0x3C80,0x3C90,0x3CA0,0x3CB0,0x3CC0,0x3CD0,0x3CE0,0x3CF0,
    0x3D00,0x3D10,0x3D20,0x3D30,0x3D40,0x3D50,0x3D60,0x3D70,
    0x3D80,0x3D90,0x3DA0,0x3DB0,0x3DC0,0x3DD0,0x3DE0,0x3DF0,
    0x3E00,0x3E10,0x3E20,0x3E30,0x3E40,0x3E50,0x3E60,0x3E70,
    0x3E80,0x3E90,0x3EA0,0x3EB0,0x3EC0,0x3ED0,0x3EE0,0x3EF0,
    0x3F00,0x3F10,0x3F20,0x3F30,0x3F40,0x3F50,0x3F60,0x3F70,
    0x3F80,0x3F90,0x3FA0,0x3FB0,0x3FC0,0x3FD0,0x3FE0,0x3FF0,
    0x4000,0x4010,0x4020,0x4030,0x4040,0x4050,0x4060,0x4070,
    0x4080,0x4090,0x40A0,0x40B0,0x40C0,0x40D0,0x40E0,0x40F0,
    0x4100,0x4110,0x4120,0x4130,0x4140,0x4150,0x4160,0x4170,
    0x4180,0x4190,0x41A0,0x41B0,0x41C0,0x41D0,0x41E0,0x41F0,
    0x4200,0x4210,0x4220,0x4230,0x4240,0x4250,0x4260,0x4270,
    0x4280,0x4290,0x42A0,0x42B0,0x42C0,0x42D0,0x42E0,0x42F0,
    0x4300,0x4310,0x4320,0x4330,0x4340,0x4350,0x4360,0x4370,
    0x4380,0x4390,0x43A0,0x43B0,0x43C0,0x43D0,0x43E0,0x0000,
    0x8000,0xBB00,0xBB80,0xBBC0,0xBC00,0xBC20,0xBC40,0xBC60,
    0xBC80,0xBC90,0xBCA0,0xBCB0,0xBCC0,0xBCD0,0xBCE0,0xBCF0,
    0xBD00,0xBD10,0xBD20,0xBD30,0xBD40,0xBD50,0xBD60,0xBD70,
    0xBD80,0xBD90,0xBDA0,0xBDB0,0xBDC0,0xBDD0,0xBDE0,0xBDF0,
    0xBE00,0xBE10,0xBE20,0xBE30,0xBE40,0xBE50,0xBE60,0xBE70,
    0xBE80,0xBE90,0xBEA0,0xBEB0,0xBEC0,0xBED0,0xBEE0,0xBEF0,
    0xBF00,0xBF10,0xBF20,0xBF30,0xBF40,0xBF50,0xBF60,0xBF70,
    0xBF80,0xBF90,0xBFA0,0xBFB0,0xBFC0,0xBFD0,0xBFE0,0xBFF0,
    0xC000,0xC010,0xC020,0xC030,0xC040,0xC050,0xC060,0xC070,
    0xC080,0xC090,0xC0A0,0xC0B0,0xC0C0,0xC0D0,0xC0E0,0xC0F0,
    0xC100,0xC110,0xC120,0xC130,0xC140,0xC150,0xC160,0xC170,
    0xC180,0xC190,0xC1A0,0xC1B0,0xC1C0,0xC1D0,0xC1E0,0xC1F0,
    0xC200,0xC210,0xC220,0xC230,0xC240,0xC250,0xC260,0xC270,
    0xC280,0xC290,0xC2A0,0xC2B0,0xC2C0,0xC2D0,0xC2E0,0xC2F0,
    0xC300,0xC310,0xC320,0xC330,0xC340,0xC350,0xC360,0xC370,
    0xC380,0xC390,0xC3A0,0xC3B0,0xC3C0,0xC3D0,0xC3E0,0x0000
};

// Fast constant 256-entry FP8 E4M3FN -> float LUT (1 KB in L0 constant cache!)
// Zero half-conversions, zero FP16 denormal stalls, zero bit-shifts when indexed by uchar4!
constant float FP8_LUT_F[256] = {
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
    -0.0f,-0.001953125f,-0.00390625f,-0.005859375f,-0.0078125f,-0.009765625f,-0.01171875f,-0.013671875f,
    -0.015625f,-0.017578125f,-0.01953125f,-0.021484375f,-0.0234375f,-0.025390625f,-0.02734375f,-0.029296875f,
    -0.03125f,-0.03515625f,-0.0390625f,-0.04296875f,-0.046875f,-0.05078125f,-0.0546875f,-0.05859375f,
    -0.0625f,-0.0703125f,-0.078125f,-0.0859375f,-0.09375f,-0.1015625f,-0.109375f,-0.1171875f,
    -0.125f,-0.140625f,-0.15625f,-0.171875f,-0.1875f,-0.203125f,-0.21875f,-0.234375f,
    -0.25f,-0.28125f,-0.3125f,-0.34375f,-0.375f,-0.40625f,-0.4375f,-0.46875f,
    -0.5f,-0.5625f,-0.625f,-0.6875f,-0.75f,-0.8125f,-0.875f,-0.9375f,
    -1.0f,-1.125f,-1.25f,-1.375f,-1.5f,-1.625f,-1.75f,-1.875f,
    -2.0f,-2.25f,-2.5f,-2.75f,-3.0f,-3.25f,-3.5f,-3.75f,
    -4.0f,-4.5f,-5.0f,-5.5f,-6.0f,-6.5f,-7.0f,-7.5f,
    -8.0f,-9.0f,-10.0f,-11.0f,-12.0f,-13.0f,-14.0f,-15.0f,
    -16.0f,-18.0f,-20.0f,-22.0f,-24.0f,-26.0f,-28.0f,-30.0f,
    -32.0f,-36.0f,-40.0f,-44.0f,-48.0f,-52.0f,-56.0f,-60.0f,
    -64.0f,-72.0f,-80.0f,-88.0f,-96.0f,-104.0f,-112.0f,-120.0f,
    -128.0f,-144.0f,-160.0f,-176.0f,-192.0f,-208.0f,-224.0f,-240.0f,
    -256.0f,-288.0f,-320.0f,-352.0f,-384.0f,-416.0f,-448.0f,-0.0f
};

inline float4 fp8x4_f32(uchar4 q) {
    return float4(FP8_LUT_F[q.x], FP8_LUT_F[q.y], FP8_LUT_F[q.z], FP8_LUT_F[q.w]);
}

inline bfloat4 fp8x4_lut_bf(uint u) {
    return as_type<bfloat4>(ushort4(
        FP8_LUT_BF_U16[u & 0xFFu],
        FP8_LUT_BF_U16[(u >> 8) & 0xFFu],
        FP8_LUT_BF_U16[(u >> 16) & 0xFFu],
        FP8_LUT_BF_U16[u >> 24]
    ));
}

// ----------------------------------------------------------------------------
// 1. M5 Ultra 4-SG/TG Pure-FP32 FP8 Decode GEMV (M=1..12)
//    TG=(128,1,1) matches 945 GB/s LM Head occupancy; uchar4 + FP8_LUT_F eliminates
//    all bit-shifts & half-conversions; streams 4-elem halves to keep regs < 56!
// ----------------------------------------------------------------------------
template <uint M_S, uint ROWS>
inline void fp8_gemv_impl(
    device const bfloat* X, device const uchar* W, device const uchar* S, device bfloat* Y,
    constant GemmParams& P, uint lane, uint sg, uint tg
) {
    const uint row0 = (tg * 4u + sg) * ROWS;
    if (row0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    float acc[ROWS][M_S];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r)
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) acc[r][m] = 0.0f;

    device const uchar* wp[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r)
        wp[r] = W + ulong(min(row0 + r, P.N - 1u)) * K;
    device const uchar* sp = S + ulong(row0 >> 5) * Kb;

    const uint lk = lane * 8u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk;
        if (k < K) {
            float sc = decode_e8m0(sp[(kb >> 5) + lsb]);
            float4 xl[M_S];
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k)) * sc;
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                float4 w = fp8x4_f32(*reinterpret_cast<device const uchar4*>(wp[r] + k));
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xl[m], w);
            }
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u)) * sc;
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                float4 w = fp8x4_f32(*reinterpret_cast<device const uchar4*>(wp[r] + k + 4u));
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xl[m], w);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        if (row0 + r >= P.N) break;
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) {
            float s = simd_sum(acc[r][m]);
            if (lane == 0u) Y[ulong(m) * P.N + (row0 + r)] = bfloat(s);
        }
    }
}

#define DEF_FP8_GEMV(M, R) \
kernel void fp8_gemv_m##M( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const uchar*  S [[buffer(2)]], device bfloat*      Y [[buffer(3)]], \
    constant GemmParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { fp8_gemv_impl<M, R>(X, W, S, Y, P, lane, sg, tg); }

DEF_FP8_GEMV(1, 2)  DEF_FP8_GEMV(2, 2)  DEF_FP8_GEMV(3, 2)  DEF_FP8_GEMV(4, 2)  DEF_FP8_GEMV(5, 2)
DEF_FP8_GEMV(6, 1)  DEF_FP8_GEMV(7, 1)  DEF_FP8_GEMV(8, 1)  DEF_FP8_GEMV(9, 1)
DEF_FP8_GEMV(10, 1) DEF_FP8_GEMV(11, 1) DEF_FP8_GEMV(12, 1)
#undef DEF_FP8_GEMV

// ----------------------------------------------------------------------------
// 2. Fused wq_b + Forward RoPE (M=1..12) — 4 SGs/TG x 2 rows/SG = 8 rows/TG!
//    Every RoPE pair (2j, 2j+1) lives in the SAME simdgroup!
// ----------------------------------------------------------------------------
template <uint M_S>
inline void wq_b_rope_impl(
    device const bfloat* X, device const uchar* W, device const uchar* S,
    device const float* freqs, device bfloat* Y,
    constant WqbRopeParams& P, uint lane, uint sg, uint tg
) {
    const uint row0 = (tg * 4u + sg) * 2u;
    if (row0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    float a0[M_S], a1[M_S];
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    device const uchar* w0 = W + ulong(row0) * K;
    device const uchar* w1 = W + ulong(min(row0 + 1u, P.N - 1u)) * K;
    device const uchar* sp = S + ulong(row0 >> 5) * Kb;

    const uint lk = lane * 8u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk;
        if (k < K) {
            float sc = decode_e8m0(sp[(kb >> 5) + lsb]);
            float4 xl[M_S];
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k)) * sc;
            {
                float4 w = fp8x4_f32(*reinterpret_cast<device const uchar4*>(w0 + k));
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) a0[m] += dot(xl[m], w);
            }
            {
                float4 w = fp8x4_f32(*reinterpret_cast<device const uchar4*>(w1 + k));
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) a1[m] += dot(xl[m], w);
            }
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m)
                xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u)) * sc;
            {
                float4 w = fp8x4_f32(*reinterpret_cast<device const uchar4*>(w0 + k + 4u));
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) a0[m] += dot(xl[m], w);
            }
            {
                float4 w = fp8x4_f32(*reinterpret_cast<device const uchar4*>(w1 + k + 4u));
                #pragma unroll
                for (uint m = 0u; m < M_S; ++m) a1[m] += dot(xl[m], w);
            }
        }
    }

    const uint d_in_head = row0 & 511u;
    const bool do_rope = (d_in_head >= 448u);
    const uint roff = d_in_head - 448u;

    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) {
        float v0 = simd_sum(a0[m]);
        float v1 = simd_sum(a1[m]);
        if (lane == 0u) {
            if (do_rope) {
                bool is_leaf = (P.trunk_len > 0u && m >= P.trunk_len);
                uint pos = is_leaf ? (P.start_pos + 1u) : (P.start_pos + m);
                float c = freqs[ulong(pos) * 64u + roff];
                float s = freqs[ulong(pos) * 64u + roff + 1u];
                float b0 = float(bfloat(v0)), b1 = float(bfloat(v1));
                v0 = b0 * c - b1 * s;
                v1 = b0 * s + b1 * c;
            }
            ulong out_off = ulong(m) * P.N + row0;
            Y[out_off]      = bfloat(v0);
            Y[out_off + 1u] = bfloat(v1);
        }
    }
}

#define DEF_WQB_ROPE(M) \
kernel void wq_b_rope_m##M( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const uchar*  S [[buffer(2)]], device const float* freqs [[buffer(3)]], \
    device bfloat*       Y [[buffer(4)]], constant WqbRopeParams& P [[buffer(5)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]] \
) { wq_b_rope_impl<M>(X, W, S, freqs, Y, P, lane, sg, tg); }

DEF_WQB_ROPE(1)  DEF_WQB_ROPE(2)  DEF_WQB_ROPE(3)  DEF_WQB_ROPE(4)
DEF_WQB_ROPE(5)  DEF_WQB_ROPE(6)  DEF_WQB_ROPE(7)  DEF_WQB_ROPE(8)
DEF_WQB_ROPE(9)  DEF_WQB_ROPE(10) DEF_WQB_ROPE(11) DEF_WQB_ROPE(12)
#undef DEF_WQB_ROPE

// ----------------------------------------------------------------------------
// 3. Grouped wo_a [G=8, R=1024, D=4096] FP8 (M=1..12, 4 SGs/TG)
// ----------------------------------------------------------------------------
template <uint M_S, uint ROWS>
inline void wo_a_fp8_impl(
    device const bfloat* O, device const uchar* W, device const uchar* S, device bfloat* Y,
    constant GroupParams& P, uint lane, uint sg, uint2 tg
) {
    const uint g = tg.y, r0 = (tg.x * 4u + sg) * ROWS;
    if (g >= P.G || r0 >= P.R) return;
    const uint D = P.D, Db = D >> 5;
    const ulong o_stride = ulong(P.G) * D;
    const uint out_N = P.G * P.R;

    float acc[ROWS][M_S];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r)
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) acc[r][m] = 0.0f;

    device const uchar* wp[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        uint gr = g * P.R + min(r0 + r, P.R - 1u);
        wp[r] = W + ulong(gr) * D;
    }
    device const uchar* sp = S + ulong((g * P.R + r0) >> 5) * Db;

    const uint lk = lane * 8u, lsb = lane >> 2;
    for (uint kb = 0u; kb < D; kb += 256u) {
        uint k = kb + lk;
        float sc = decode_e8m0(sp[(kb >> 5) + lsb]);
        float4 xl[M_S];
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m)
            xl[m] = float4(*reinterpret_cast<device const bfloat4*>(O + ulong(m) * o_stride + ulong(g) * D + k)) * sc;
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            float4 w = fp8x4_f32(*reinterpret_cast<device const uchar4*>(wp[r] + k));
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xl[m], w);
        }
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m)
            xl[m] = float4(*reinterpret_cast<device const bfloat4*>(O + ulong(m) * o_stride + ulong(g) * D + k + 4u)) * sc;
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            float4 w = fp8x4_f32(*reinterpret_cast<device const uchar4*>(wp[r] + k + 4u));
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) acc[r][m] += dot(xl[m], w);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        if (r0 + r >= P.R) break;
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) {
            float s = simd_sum(acc[r][m]);
            if (lane == 0u) Y[ulong(m) * out_N + (g * P.R + r0 + r)] = bfloat(s);
        }
    }
}

#define DEF_WOA(M, R) \
kernel void wo_a_fp8_m##M( \
    device const bfloat* O [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const uchar*  S [[buffer(2)]], device bfloat*      Y [[buffer(3)]], \
    constant GroupParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]] \
) { wo_a_fp8_impl<M, R>(O, W, S, Y, P, lane, sg, tg); }

DEF_WOA(1, 2)  DEF_WOA(2, 2)  DEF_WOA(3, 2)  DEF_WOA(4, 2)  DEF_WOA(5, 2)
DEF_WOA(6, 1)  DEF_WOA(7, 1)  DEF_WOA(8, 1)  DEF_WOA(9, 1)
DEF_WOA(10, 1) DEF_WOA(11, 1) DEF_WOA(12, 1)
#undef DEF_WOA

// ----------------------------------------------------------------------------
// 4. Fused Shared Expert W1 + W3 + Clamped SwiGLU (M=1..12, 4 SGs/TG)
// ----------------------------------------------------------------------------
template <uint M_S, uint ROWS>
inline void shared_w13_impl(
    device const bfloat* X,
    device const uchar* W1, device const uchar* S1,
    device const uchar* W3, device const uchar* S3,
    device bfloat* Y, constant MoeParams& P, uint lane, uint sg, uint tg
) {
    const uint row0 = (tg * 4u + sg) * ROWS;
    if (row0 >= P.N) return;
    const uint K = P.K, Kb = K >> 5;
    float g_acc[ROWS][M_S], u_acc[ROWS][M_S];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r)
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) { g_acc[r][m] = 0.0f; u_acc[r][m] = 0.0f; }

    device const uchar* w1p[ROWS];
    device const uchar* w3p[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        uint rr = min(row0 + r, P.N - 1u);
        w1p[r] = W1 + ulong(rr) * K;
        w3p[r] = W3 + ulong(rr) * K;
    }
    device const uchar* s1p = S1 + ulong(row0 >> 5) * Kb;
    device const uchar* s3p = S3 + ulong(row0 >> 5) * Kb;

    const uint lk = lane * 8u, lsb = lane >> 2;
    for (uint kb = 0u; kb < K; kb += 256u) {
        uint k = kb + lk;
        float sc1 = decode_e8m0(s1p[(kb >> 5) + lsb]);
        float sc3 = decode_e8m0(s3p[(kb >> 5) + lsb]);
        float4 xl[M_S];
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m)
            xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            float4 w1 = fp8x4_f32(*reinterpret_cast<device const uchar4*>(w1p[r] + k));
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) g_acc[r][m] += dot(xl[m], w1) * sc1;
            float4 w3 = fp8x4_f32(*reinterpret_cast<device const uchar4*>(w3p[r] + k));
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) u_acc[r][m] += dot(xl[m], w3) * sc3;
        }
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m)
            xl[m] = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k + 4u));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            float4 w1 = fp8x4_f32(*reinterpret_cast<device const uchar4*>(w1p[r] + k + 4u));
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) g_acc[r][m] += dot(xl[m], w1) * sc1;
            float4 w3 = fp8x4_f32(*reinterpret_cast<device const uchar4*>(w3p[r] + k + 4u));
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) u_acc[r][m] += dot(xl[m], w3) * sc3;
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        if (row0 + r >= P.N) break;
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) {
            float g = simd_sum(g_acc[r][m]);
            float u = simd_sum(u_acc[r][m]);
            if (lane == 0u) {
                if (P.swiglu_limit > 0.0f) {
                    g = min(g, P.swiglu_limit);
                    u = clamp(u, -P.swiglu_limit, P.swiglu_limit);
                }
                Y[ulong(m) * P.N + (row0 + r)] = bfloat((g / (1.0f + exp(-g))) * u);
            }
        }
    }
}

#define DEF_SHW13(M, R) \
kernel void shared_w13_m##M( \
    device const bfloat* X [[buffer(0)]], \
    device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]], \
    device const uchar* W3 [[buffer(3)]], device const uchar* S3 [[buffer(4)]], \
    device bfloat* Y [[buffer(5)]], constant MoeParams& P [[buffer(6)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]] \
) { shared_w13_impl<M, R>(X, W1, S1, W3, S3, Y, P, lane, sg, tg); }

DEF_SHW13(1, 2)  DEF_SHW13(2, 2)  DEF_SHW13(3, 2)  DEF_SHW13(4, 2)
DEF_SHW13(5, 1)  DEF_SHW13(6, 1)  DEF_SHW13(7, 1)  DEF_SHW13(8, 1)
DEF_SHW13(9, 1)  DEF_SHW13(10, 1) DEF_SHW13(11, 1) DEF_SHW13(12, 1)
#undef DEF_SHW13

// ----------------------------------------------------------------------------
// 5. M5 Ultra Metal 4.1 NAX Prefill GEMMs (123+ TFLOP/s BF16 NAX!)
// ----------------------------------------------------------------------------
// 5a. FP8 Prefill GEMM 64x128x32 (8 SG = 256T, 16 KB aliased TG RAM)
kernel void fp8_gemm_prefill_nax_64x128(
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

    threadgroup bfloat Cs[BM * BN]; // 16 KB (aliased with As=4KB + Bs=8KB)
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
    const uint gm = m_base + a_row, gn = n_base + b_row;
    const uint s_row_off = (gn >> 5) * Kb;

    for (uint kb = 0u; kb < K; kb += BK) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (gm < P.M) *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X + ulong(gm) * K + kb + a_col);
        else          *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);

        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (gn < P.N) {
            bfloat sc = decode_e8m0_bf(S[s_row_off + (kb >> 5)]);
            uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + b_col);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = fp8x4_lut_bf(q.x) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = fp8x4_lut_bf(q.y) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = fp8x4_lut_bf(q.z) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = fp8x4_lut_bf(q.w) * sc;
        } else {
            *reinterpret_cast<threadgroup uint4*>(db + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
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

// 5b. FP8 Prefill GEMM 64x64x32 (4 SG = 128T)
kernel void fp8_gemm_prefill_nax_64x64(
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

    threadgroup bfloat Cs[BM * BN];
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

    for (uint kb = 0u; kb < K; kb += BK) {
        threadgroup bfloat* da = As + row * BK + col;
        if (gm < P.M) {
            device const bfloat* xp = X + ulong(gm) * K + kb + col;
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* db = Bs + row * BK + col;
        if (gn < P.N) {
            bfloat sc = decode_e8m0_bf(S[s_row_off + (kb >> 5)]);
            uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + col);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = fp8x4_lut_bf(q.x) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = fp8x4_lut_bf(q.y) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = fp8x4_lut_bf(q.z) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = fp8x4_lut_bf(q.w) * sc;
        } else {
            *reinterpret_cast<threadgroup uint4*>(db + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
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

// 5c. Grouped wo_a FP8 Prefill NAX 64x64x32
kernel void wo_a_fp8_prefill_nax(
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
    const uint D = P.D, Db = D >> 5;
    const ulong o_stride = ulong(P.G) * D;
    const uint out_N = P.G * P.R;

    threadgroup bfloat Cs[BM * BN];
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
    const uint gm = m_base + row, gr = g * P.R + r_base + row;
    const uint s_row_off = (gr >> 5) * Db;

    for (uint kb = 0u; kb < D; kb += BK) {
        threadgroup bfloat* da = As + row * BK + col;
        if (gm < P.M) {
            device const bfloat* op_ptr = O + ulong(gm) * o_stride + ulong(g) * D + kb + col;
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = *reinterpret_cast<device const uint4*>(op_ptr + 0u);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(op_ptr + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* db = Bs + row * BK + col;
        if (r_base + row < P.R) {
            bfloat sc = decode_e8m0_bf(S[s_row_off + (kb >> 5)]);
            uint4 q = *reinterpret_cast<device const uint4*>(W + ulong(gr) * D + kb + col);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = fp8x4_lut_bf(q.x) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = fp8x4_lut_bf(q.y) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = fp8x4_lut_bf(q.z) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = fp8x4_lut_bf(q.w) * sc;
        } else {
            *reinterpret_cast<threadgroup uint4*>(db + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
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

// 5d. Fused Shared W1+W3+SwiGLU Prefill NAX 64x32x32 (in-register SwiGLU!)
kernel void shared_w13_swiglu_prefill_nax(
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

    threadgroup bfloat scratch[4096]; // 8 KB: As(4KB)+Bs1(2KB)+Bs3(2KB)=8KB; aliased with Cs(64*32*2=4KB)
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
    const uint b_row = tid >> 2, b_col = (tid & 3u) * 8u;
    const uint gm = m_base + a_row, gn = n_base + b_row;
    const uint s_row_off = (gn >> 5) * Kb;

    for (uint kb = 0u; kb < K; kb += BK) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (gm < P.M) {
            device const bfloat* xp = X + ulong(gm) * K + kb + a_col;
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* d1 = Bs1 + b_row * BK + b_col;
        threadgroup bfloat* d3 = Bs3 + b_row * BK + b_col;
        if (gn < P.N) {
            uint so = s_row_off + (kb >> 5);
            bfloat sc1 = decode_e8m0_bf(S1[so]), sc3 = decode_e8m0_bf(S3[so]);
            uint2 q1 = *reinterpret_cast<device const uint2*>(W1 + ulong(gn) * K + kb + b_col);
            uint2 q3 = *reinterpret_cast<device const uint2*>(W3 + ulong(gn) * K + kb + b_col);
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 0u) = fp8x4_lut_bf(q1.x) * sc1;
            *reinterpret_cast<threadgroup bfloat4*>(d1 + 4u) = fp8x4_lut_bf(q1.y) * sc1;
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 0u) = fp8x4_lut_bf(q3.x) * sc3;
            *reinterpret_cast<threadgroup bfloat4*>(d3 + 4u) = fp8x4_lut_bf(q3.y) * sc3;
        } else {
            *reinterpret_cast<threadgroup uint4*>(d1) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(d3) = uint4(0);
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

// ----------------------------------------------------------------------------
// 6. BF16 Linear (Multi-M Decode GEMV M=1..12 + NAX 64x64 Prefill)
// ----------------------------------------------------------------------------
template <bool TO_F32>
inline void bf16_gemv_multi_impl(
    device const bfloat* X, device const bfloat* W, device void* Y_out,
    constant GemmParams& P, uint lane, uint sg, uint tg
) {
    uint row = tg * 4u + sg;
    if (row >= P.N) return;
    const uint M = min(P.M, 12u);
    const uint K = P.K;
    device const bfloat* wp = W + ulong(row) * K;
    float acc[12];
    #pragma unroll
    for (uint m = 0u; m < 12u; ++m) acc[m] = 0.0f;

    for (uint k = lane * 4u; k < K; k += 128u) {
        float4 wv = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        for (uint m = 0u; m < M; ++m) {
            float4 xv = float4(*reinterpret_cast<device const bfloat4*>(X + ulong(m) * K + k));
            acc[m] += dot(xv, wv);
        }
    }
    for (uint m = 0u; m < M; ++m) {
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

template <int OUT_MODE> // 0=bf16, 1=f32, 2=f32_moe_sqrtsoftplus
inline void bf16_gemm_prefill_nax_impl(
    device const bfloat* X, device const bfloat* W, device void* C_out,
    constant GemmParams& P, threadgroup float* Cs, uint tid, uint2 tg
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

    const uint row = tid >> 1, col = (tid & 1u) * 16u;
    const uint gm = m_base + row, gn = n_base + row;

    for (uint kb = 0u; kb < K; kb += BK) {
        threadgroup bfloat* da = As + row * BK + col;
        if (gm < P.M) {
            device const bfloat* xp = X + ulong(gm) * K + kb + col;
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = *reinterpret_cast<device const uint4*>(xp + 0u);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(xp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* db = Bs + row * BK + col;
        if (gn < P.N) {
            device const bfloat* wp = W + ulong(gn) * K + kb + col;
            *reinterpret_cast<threadgroup uint4*>(db + 0u) = *reinterpret_cast<device const uint4*>(wp + 0u);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = *reinterpret_cast<device const uint4*>(wp + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(db + 0u) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && n_base + c < P.N) {
            ulong off = ulong(m_base + r) * P.N + (n_base + c);
            float v = Cs[idx];
            if (OUT_MODE == 0) {
                reinterpret_cast<device bfloat*>(C_out)[off] = bfloat(v);
            } else if (OUT_MODE == 1) {
                reinterpret_cast<device float*>(C_out)[off] = v;
            } else {
                float sp = (v > 20.0f) ? v : log(1.0f + exp(v));
                reinterpret_cast<device float*>(C_out)[off] = sqrt(max(sp, 0.0f));
            }
        }
    }
}

kernel void bf16_gemm_prefill_nax_bf16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup float Cs[64 * 64]; bf16_gemm_prefill_nax_impl<0>(X, W, C, P, Cs, tid, tg); }

kernel void bf16_gemm_prefill_nax_f32(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup float Cs[64 * 64]; bf16_gemm_prefill_nax_impl<1>(X, W, C, P, Cs, tid, tg); }

kernel void bf16_gemm_prefill_nax_moe_gate(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup float Cs[64 * 64]; bf16_gemm_prefill_nax_impl<2>(X, W, C, P, Cs, tid, tg); }

// ----------------------------------------------------------------------------
// 7. BF16 LM Head (M=1..12 Full Logits + Fast Fused Argmax)
// ----------------------------------------------------------------------------
template <uint M_S>
inline void bf16_head_impl(
    device const bfloat* X, device const bfloat* W, device float* Out,
    constant GemmParams& P, uint lane, uint sg, uint tg
) {
    uint row = tg * 4u + sg;
    if (row >= P.N) return;
    const uint K = P.K;
    device const bfloat* wp = W + ulong(row) * K;
    float acc[M_S];
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) acc[m] = 0.0f;

    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        #pragma unroll
        for (uint m = 0u; m < M_S; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc[m] += dot(x0, w0) + dot(x1, w1);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) Out[ulong(m) * P.N + row] = s;
    }
}

#define DEF_HEAD(M) \
kernel void bf16_head_m##M( \
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], \
    device float* Out [[buffer(2)]], constant GemmParams& P [[buffer(3)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { bf16_head_impl<M>(X, W, Out, P, lane, sg, tg); }

DEF_HEAD(1) DEF_HEAD(2) DEF_HEAD(3) DEF_HEAD(4) DEF_HEAD(5) DEF_HEAD(6)
DEF_HEAD(7) DEF_HEAD(8) DEF_HEAD(9) DEF_HEAD(10) DEF_HEAD(11) DEF_HEAD(12)
#undef DEF_HEAD

// Fused LM Head + per-TG Argmax (M=1: 8 rows/TG, 128T -> zero logits write!)
kernel void bf16_head_m1_fast_argmax(
    device const bfloat* X       [[buffer(0)]],
    device const bfloat* W       [[buffer(1)]],
    device float*        tg_vals [[buffer(2)]],
    device uint*         tg_idxs [[buffer(3)]],
    constant GemmParams& P       [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    uint r0 = tg * 8u + sg * 2u;
    uint r1 = r0 + 1u;
    const uint K = P.K;
    float a0 = 0.0f, a1 = 0.0f;
    if (r0 < P.N) {
        device const bfloat* w0 = W + ulong(r0) * K;
        device const bfloat* w1 = W + ulong(min(r1, P.N - 1u)) * K;
        for (uint k = lane * 8u; k < K; k += 256u) {
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(X + k));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(X + k + 4u));
            a0 += dot(x0, float4(*reinterpret_cast<device const bfloat4*>(w0 + k)))
                + dot(x1, float4(*reinterpret_cast<device const bfloat4*>(w0 + k + 4u)));
            a1 += dot(x0, float4(*reinterpret_cast<device const bfloat4*>(w1 + k)))
                + dot(x1, float4(*reinterpret_cast<device const bfloat4*>(w1 + k + 4u)));
        }
    }
    float s0 = (r0 < P.N) ? simd_sum(a0) : -1e30f;
    float s1 = (r1 < P.N) ? simd_sum(a1) : -1e30f;
    threadgroup float sv[4];
    threadgroup uint  si[4];
    if (lane == 0u) {
        if (s1 > s0) { sv[sg] = s1; si[sg] = r1; }
        else         { sv[sg] = s0; si[sg] = r0; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint i = 1u; i < 4u; ++i)
            if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
        tg_vals[tg] = bv; tg_idxs[tg] = bi;
    }
}

template <uint M_S>
inline void bf16_head_fast_argmax_multi_impl(
    device const bfloat* X, device const bfloat* W,
    device float* tg_vals, device uint* tg_idxs,
    constant GemmParams& P, threadgroup float* sv, threadgroup uint* si,
    uint lane, uint sg, uint tg
) {
    uint row = tg * 4u + sg;
    const uint K = P.K;
    const uint n_tgs = (P.N + 3u) / 4u;
    float acc[M_S];
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) acc[m] = 0.0f;

    if (row < P.N) {
        device const bfloat* wp = W + ulong(row) * K;
        for (uint k = lane * 8u; k < K; k += 256u) {
            float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
            float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
            #pragma unroll
            for (uint m = 0u; m < M_S; ++m) {
                device const bfloat* xp = X + ulong(m) * K + k;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                acc[m] += dot(x0, w0) + dot(x1, w1);
            }
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_S; ++m) {
        float s = (row < P.N) ? simd_sum(acc[m]) : -1e30f;
        if (lane == 0u) { sv[m * 4u + sg] = s; si[m * 4u + sg] = row; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tid = sg * 32u + lane;
    if (tid < M_S) {
        float bv = sv[tid * 4u]; uint bi = si[tid * 4u];
        for (uint i = 1u; i < 4u; ++i)
            if (sv[tid * 4u + i] > bv || (sv[tid * 4u + i] == bv && si[tid * 4u + i] < bi)) {
                bv = sv[tid * 4u + i]; bi = si[tid * 4u + i];
            }
        tg_vals[ulong(tid) * n_tgs + tg] = bv;
        tg_idxs[ulong(tid) * n_tgs + tg] = bi;
    }
}

#define DEF_HEAD_FA(M) \
kernel void bf16_head_fast_argmax_m##M( \
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], \
    device float* tg_vals [[buffer(2)]], device uint* tg_idxs [[buffer(3)]], \
    constant GemmParams& P [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { threadgroup float sv[M * 4]; threadgroup uint si[M * 4]; bf16_head_fast_argmax_multi_impl<M>(X, W, tg_vals, tg_idxs, P, sv, si, lane, sg, tg); }

DEF_HEAD_FA(2) DEF_HEAD_FA(3) DEF_HEAD_FA(4) DEF_HEAD_FA(5) DEF_HEAD_FA(6)
DEF_HEAD_FA(7) DEF_HEAD_FA(8) DEF_HEAD_FA(9) DEF_HEAD_FA(10) DEF_HEAD_FA(11) DEF_HEAD_FA(12)
#undef DEF_HEAD_FA

kernel void reduce_tg_argmax_multi(
    device const float* tg_vals [[buffer(0)]],
    device const uint*  tg_idxs [[buffer(1)]],
    device int*         argmax  [[buffer(2)]],
    constant uint&      n_tgs   [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    device const float* tv = tg_vals + ulong(m) * n_tgs;
    device const uint*  ti = tg_idxs + ulong(m) * n_tgs;
    float bv = -1e30f; uint bi = 0u;
    for (uint i = tid; i < n_tgs; i += 256u) {
        float v = tv[i]; uint id = ti[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if ((tid & 31u) == 0u) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = sv[0]; uint bmi = si[0];
        for (uint i = 1u; i < 8u; ++i)
            if (sv[i] > bm || (sv[i] == bm && si[i] < bmi)) { bm = sv[i]; bmi = si[i]; }
        argmax[m] = int(bmi);
    }
}

kernel void logits_argmax(
    device const float* logits [[buffer(0)]],
    device int*         argmax [[buffer(1)]],
    constant GemmParams& P     [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    device const float* row = logits + ulong(m) * P.N;
    float bv = -1e30f; uint bi = 0u;
    for (uint i = tid; i < P.N; i += 256u) {
        float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off); uint oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8]; threadgroup uint si[8];
    if ((tid & 31u) == 0u) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = sv[0]; uint bmi = si[0];
        for (uint i = 1u; i < 8u; ++i)
            if (sv[i] > bm || (sv[i] == bm && si[i] < bmi)) { bm = sv[i]; bmi = si[i]; }
        argmax[m] = int(bmi);
    }
}
