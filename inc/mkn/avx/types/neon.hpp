/**
Copyright (c) 2024, Philip Deegan.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
    * Neither the name of Philip Deegan nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
#ifndef _MKN_AVX_TYPES_NEON_HPP_
#define _MKN_AVX_TYPES_NEON_HPP_

// IWYU pragma: private, include "mkn/avx.hpp"
// IWYU pragma: friend ".*mkn/avx/.*"

#include "mkn/avx/def.hpp"
#include "mkn/avx/types/def.hpp"

#if MKN_AVX_NEON_ACTIVE

#include <arm_neon.h>

#include <cstddef>
#include <cstdint>

namespace mkn::avx
{

//////////////////// double ////////////////////
template<>
struct Type_<double, 2>
{
    using internal_type            = float64x2_t;
    auto const static inline add   = [](auto const& a, auto const& b) { return vaddq_f64(a, b); };
    auto const static inline sub   = [](auto const& a, auto const& b) { return vsubq_f64(a, b); };
    auto const static inline mul   = [](auto const& a, auto const& b) { return vmulq_f64(a, b); };
    auto const static inline div   = [](auto const& a, auto const& b) { return vdivq_f64(a, b); };
    auto const static inline store = [](double* p, auto const& v) { vst1q_f64(p, v); };
    auto const static inline set_v = [](double const v) { return vdupq_n_f64(v); };
    auto const static inline unaligned_load  = [](double const* p) { return vld1q_f64(p); };
    auto const static inline unaligned_store = [](double* p, auto const& v) { vst1q_f64(p, v); };
    // a * b + c, fused: vfmaq(c, a, b) is c + a * b
    auto const static inline fma
        = [](auto const& a, auto const& b, auto const& c) { return vfmaq_f64(c, a, b); };

    using mask_type                = uint64x2_t; // all bits set per true lane
    auto const static inline floor = [](auto const& a) { return vrndmq_f64(a); };
    auto const static inline abs   = [](auto const& a) { return vabsq_f64(a); };
    auto const static inline lt    = [](auto const& a, auto const& b) { return vcltq_f64(a, b); };
    auto const static inline gt    = [](auto const& a, auto const& b) { return vcgtq_f64(a, b); };
    auto const static inline mask_and
        = [](mask_type const& a, mask_type const& b) { return vandq_u64(a, b); };
    auto const static inline mask_or
        = [](mask_type const& a, mask_type const& b) { return vorrq_u64(a, b); };
    auto const static inline any
        = [](mask_type const& m) { return vmaxvq_u32(vreinterpretq_u32_u64(m)) != 0; };
    auto const static inline select
        = [](mask_type const& m, auto const& a, auto const& b) { return vbslq_f64(m, a, b); };
    // masked: a false lane neither reads nor writes memory, loads 0
    // (NEON has no masked load or store: one lane at a time)
    auto const static inline mask_load = [](mask_type const& m, double const* p) {
        double out[2]{}; // +0.0 in a false lane
        if (vgetq_lane_u64(m, 0))
            out[0] = p[0];
        if (vgetq_lane_u64(m, 1))
            out[1] = p[1];
        return vld1q_f64(out);
    };
    auto const static inline mask_store = [](mask_type const& m, double* p, auto const& v) {
        if (vgetq_lane_u64(m, 0))
            p[0] = vgetq_lane_f64(v, 0);
        if (vgetq_lane_u64(m, 1))
            p[1] = vgetq_lane_f64(v, 1);
    };
};
//////////////////// double ////////////////////

//////////////////// float ////////////////////
template<>
struct Type_<float, 4>
{
    using internal_type            = float32x4_t;
    auto const static inline add   = [](auto const& a, auto const& b) { return vaddq_f32(a, b); };
    auto const static inline sub   = [](auto const& a, auto const& b) { return vsubq_f32(a, b); };
    auto const static inline mul   = [](auto const& a, auto const& b) { return vmulq_f32(a, b); };
    auto const static inline div   = [](auto const& a, auto const& b) { return vdivq_f32(a, b); };
    auto const static inline store = [](float* p, auto const& v) { vst1q_f32(p, v); };
    auto const static inline set_v = [](float const v) { return vdupq_n_f32(v); };
    auto const static inline unaligned_load  = [](float const* p) { return vld1q_f32(p); };
    auto const static inline unaligned_store = [](float* p, auto const& v) { vst1q_f32(p, v); };
    auto const static inline fma
        = [](auto const& a, auto const& b, auto const& c) { return vfmaq_f32(c, a, b); };
};
//////////////////// float ////////////////////

//////////////////// std::int16_t ////////////////////
template<>
struct Type_<std::int16_t, 8>
{
    using internal_type            = int16x8_t;
    auto const static inline add   = [](auto const& a, auto const& b) { return vaddq_s16(a, b); };
    auto const static inline sub   = [](auto const& a, auto const& b) { return vsubq_s16(a, b); };
    auto const static inline mul   = [](auto const& a, auto const& b) { return vmulq_s16(a, b); };
    auto const static inline set_v = [](std::int16_t const v) { return vdupq_n_s16(v); };
    auto const static inline store = [](std::int16_t* p, auto const& v) { vst1q_s16(p, v); };
    // no integer division instruction: lane by lane
    auto const static inline div = [](int16x8_t const& a, int16x8_t const& b) {
        std::int16_t x[8], y[8];
        vst1q_s16(x, a);
        vst1q_s16(y, b);
        for (std::size_t i = 0; i < 8; ++i)
            x[i] = detail::lane_div(x[i], y[i]);
        return vld1q_s16(x);
    };
    auto const static inline unaligned_load = [](std::int16_t const* p) { return vld1q_s16(p); };
    auto const static inline unaligned_store
        = [](std::int16_t* p, auto const& v) { vst1q_s16(p, v); };
};
//////////////////// std::int16_t ////////////////////

//////////////////// std::int32_t ////////////////////
template<>
struct Type_<std::int32_t, 4>
{
    using internal_type            = int32x4_t;
    auto const static inline add   = [](auto const& a, auto const& b) { return vaddq_s32(a, b); };
    auto const static inline sub   = [](auto const& a, auto const& b) { return vsubq_s32(a, b); };
    auto const static inline mul   = [](auto const& a, auto const& b) { return vmulq_s32(a, b); };
    auto const static inline set_v = [](std::int32_t const v) { return vdupq_n_s32(v); };
    auto const static inline store = [](std::int32_t* p, auto const& v) { vst1q_s32(p, v); };
    // no integer division instruction: lane by lane
    auto const static inline div = [](int32x4_t const& a, int32x4_t const& b) {
        std::int32_t x[4], y[4];
        vst1q_s32(x, a);
        vst1q_s32(y, b);
        for (std::size_t i = 0; i < 4; ++i)
            x[i] = detail::lane_div(x[i], y[i]);
        return vld1q_s32(x);
    };
    auto const static inline unaligned_load = [](std::int32_t const* p) { return vld1q_s32(p); };
    auto const static inline unaligned_store
        = [](std::int32_t* p, auto const& v) { vst1q_s32(p, v); };
};
//////////////////// std::int32_t ////////////////////

} // namespace mkn::avx

#endif // MKN_AVX_NEON_ACTIVE

#endif /* _MKN_AVX_TYPES_NEON_HPP_ */
