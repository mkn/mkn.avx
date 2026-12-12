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
#ifndef _MKN_AVX_TYPES_X86_HPP_
#define _MKN_AVX_TYPES_X86_HPP_

// IWYU pragma: private, include "mkn/avx.hpp"
// IWYU pragma: friend ".*mkn/avx/.*"

#include "mkn/avx/def.hpp"
#include "mkn/avx/types/def.hpp"

#if MKN_AVX_X86

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace mkn::avx
{

//////////////////// double ////////////////////
template<>
struct Type_<double, 2>
{
    using internal_type                      = __m128d;
    auto const static inline add             = [](auto&&... v) { return _mm_add_pd(v...); };
    auto const static inline sub             = [](auto&&... v) { return _mm_sub_pd(v...); };
    auto const static inline mul             = [](auto&&... v) { return _mm_mul_pd(v...); };
    auto const static inline div             = [](auto&&... v) { return _mm_div_pd(v...); };
    auto const static inline store           = [](auto&&... v) { return _mm_store_pd(v...); };
    auto const static inline set_v           = [](auto&&... v) { return _mm_set1_pd(v...); };
    auto const static inline fma             = [](auto&&... v) { return _mm_fmadd_pd(v...); };
    auto const static inline unaligned_load  = [](auto&&... v) { return _mm_loadu_pd(v...); };
    auto const static inline unaligned_store = [](auto&&... v) { return _mm_storeu_pd(v...); };

    using mask_type                = __m128d; // all bits set per true lane
    auto const static inline floor = [](auto const& a) { return _mm_floor_pd(a); };
    auto const static inline abs
        = [](auto const& a) { return _mm_andnot_pd(_mm_set1_pd(-0.0), a); };
    auto const static inline lt = [](auto const& a, auto const& b) { return _mm_cmplt_pd(a, b); };
    auto const static inline gt = [](auto const& a, auto const& b) { return _mm_cmpgt_pd(a, b); };
    auto const static inline mask_and
        = [](auto const& a, auto const& b) { return _mm_and_pd(a, b); };
    auto const static inline mask_or = [](auto const& a, auto const& b) { return _mm_or_pd(a, b); };
    auto const static inline any     = [](auto const& m) { return _mm_movemask_pd(m) != 0; };
    auto const static inline select
        = [](auto const& m, auto const& a, auto const& b) { return _mm_blendv_pd(b, a, m); };
    // masked (AVX): a false lane neither reads nor writes memory, loads 0
    auto const static inline mask_load
        = [](auto const& m, double const* p) { return _mm_maskload_pd(p, _mm_castpd_si128(m)); };
    auto const static inline mask_store = [](auto const& m, double* p, auto const& v) {
        _mm_maskstore_pd(p, _mm_castpd_si128(m), v);
    };
};

template<>
struct Type_<double, 4>
{
    using internal_type                      = __m256d;
    auto const static inline add             = [](auto&&... v) { return _mm256_add_pd(v...); };
    auto const static inline sub             = [](auto&&... v) { return _mm256_sub_pd(v...); };
    auto const static inline mul             = [](auto&&... v) { return _mm256_mul_pd(v...); };
    auto const static inline div             = [](auto&&... v) { return _mm256_div_pd(v...); };
    auto const static inline store           = [](auto&&... v) { return _mm256_store_pd(v...); };
    auto const static inline set_v           = [](auto&&... v) { return _mm256_set1_pd(v...); };
    auto const static inline unaligned_load  = [](auto&&... v) { return _mm256_loadu_pd(v...); };
    auto const static inline unaligned_store = [](auto&&... v) { return _mm256_storeu_pd(v...); };

    using mask_type                = __m256d; // all bits set per true lane
    auto const static inline floor = [](auto const& a) { return _mm256_floor_pd(a); };
    auto const static inline abs
        = [](auto const& a) { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a); };
    auto const static inline lt
        = [](auto const& a, auto const& b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); };
    auto const static inline gt
        = [](auto const& a, auto const& b) { return _mm256_cmp_pd(a, b, _CMP_GT_OQ); };
    auto const static inline mask_and
        = [](auto const& a, auto const& b) { return _mm256_and_pd(a, b); };
    auto const static inline mask_or
        = [](auto const& a, auto const& b) { return _mm256_or_pd(a, b); };
    auto const static inline any = [](auto const& m) { return _mm256_movemask_pd(m) != 0; };
    auto const static inline select
        = [](auto const& m, auto const& a, auto const& b) { return _mm256_blendv_pd(b, a, m); };
    // masked: a false lane neither reads nor writes memory, loads 0
    auto const static inline mask_load = [](auto const& m, double const* p) {
        return _mm256_maskload_pd(p, _mm256_castpd_si256(m));
    };
    auto const static inline mask_store = [](auto const& m, double* p, auto const& v) {
        _mm256_maskstore_pd(p, _mm256_castpd_si256(m), v);
    };
    // truncating, to and from 4 int32 lanes (Type_<std::int32_t, 4>)
    auto const static inline to_int32   = [](auto const& a) { return _mm256_cvttpd_epi32(a); };
    auto const static inline from_int32 = [](auto const& a) { return _mm256_cvtepi32_pd(a); };

    // a lambda, not the intrinsic's address: MSVC's intrinsics have none (LNK2019)
    auto const static inline fma = [](auto&&... v) { return _mm256_fmadd_pd(v...); };
};

template<>
struct Type_<double, 8>
{
    using internal_type                      = __m512d;
    auto const static inline add             = [](auto&&... v) { return _mm512_add_pd(v...); };
    auto const static inline sub             = [](auto&&... v) { return _mm512_sub_pd(v...); };
    auto const static inline mul             = [](auto&&... v) { return _mm512_mul_pd(v...); };
    auto const static inline div             = [](auto&&... v) { return _mm512_div_pd(v...); };
    auto const static inline store           = [](auto&&... v) { return _mm512_store_pd(v...); };
    auto const static inline set_v           = [](auto&&... v) { return _mm512_set1_pd(v...); };
    auto const static inline unaligned_load  = [](auto&&... v) { return _mm512_loadu_pd(v...); };
    auto const static inline unaligned_store = [](auto&&... v) { return _mm512_storeu_pd(v...); };
    auto const static inline fma             = [](auto&&... v) { return _mm512_fmadd_pd(v...); };

    using mask_type                = __mmask8; // a bit per lane
    auto const static inline floor = [](auto const& a) {
        return _mm512_roundscale_pd(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    };
    auto const static inline abs = [](auto const& a) { return _mm512_abs_pd(a); };
    auto const static inline lt
        = [](auto const& a, auto const& b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); };
    auto const static inline gt
        = [](auto const& a, auto const& b) { return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ); };
    auto const static inline mask_and
        = [](__mmask8 const a, __mmask8 const b) { return static_cast<__mmask8>(a & b); };
    auto const static inline mask_or
        = [](__mmask8 const a, __mmask8 const b) { return static_cast<__mmask8>(a | b); };
    auto const static inline any    = [](__mmask8 const m) { return m != 0; };
    auto const static inline select = [](__mmask8 const m, auto const& a, auto const& b) {
        return _mm512_mask_blend_pd(m, b, a);
    };
    // masked: a false lane neither reads nor writes memory, loads 0
    auto const static inline mask_load
        = [](__mmask8 const m, double const* p) { return _mm512_maskz_loadu_pd(m, p); };
    auto const static inline mask_store
        = [](__mmask8 const m, double* p, auto const& v) { _mm512_mask_storeu_pd(p, m, v); };
    // truncating, to and from 8 int32 lanes (Type_<std::int32_t, 8>)
    auto const static inline to_int32   = [](auto const& a) { return _mm512_cvttpd_epi32(a); };
    auto const static inline from_int32 = [](auto const& a) { return _mm512_cvtepi32_pd(a); };
};
//////////////////// double ////////////////////




//////////////////// float ////////////////////
template<>
struct Type_<float, 4>
{
    using internal_type                      = __m128;
    auto const static inline add             = [](auto&&... v) { return _mm_add_ps(v...); };
    auto const static inline sub             = [](auto&&... v) { return _mm_sub_ps(v...); };
    auto const static inline mul             = [](auto&&... v) { return _mm_mul_ps(v...); };
    auto const static inline div             = [](auto&&... v) { return _mm_div_ps(v...); };
    auto const static inline store           = [](auto&&... v) { return _mm_store_ps(v...); };
    auto const static inline set_v           = [](auto&&... v) { return _mm_set1_ps(v...); };
    auto const static inline fma             = [](auto&&... v) { return _mm_fmadd_ps(v...); };
    auto const static inline unaligned_load  = [](auto&&... v) { return _mm_loadu_ps(v...); };
    auto const static inline unaligned_store = [](auto&&... v) { return _mm_storeu_ps(v...); };
};

template<>
struct Type_<float, 8>
{
    using internal_type                      = __m256;
    auto const static inline add             = [](auto&&... v) { return _mm256_add_ps(v...); };
    auto const static inline sub             = [](auto&&... v) { return _mm256_sub_ps(v...); };
    auto const static inline mul             = [](auto&&... v) { return _mm256_mul_ps(v...); };
    auto const static inline div             = [](auto&&... v) { return _mm256_div_ps(v...); };
    auto const static inline store           = [](auto&&... v) { return _mm256_store_ps(v...); };
    auto const static inline set_v           = [](auto&&... v) { return _mm256_set1_ps(v...); };
    auto const static inline fma             = [](auto&&... v) { return _mm256_fmadd_ps(v...); };
    auto const static inline unaligned_load  = [](auto&&... v) { return _mm256_loadu_ps(v...); };
    auto const static inline unaligned_store = [](auto&&... v) { return _mm256_storeu_ps(v...); };
};

template<>
struct Type_<float, 16>
{
    using internal_type                      = __m512;
    auto const static inline add             = [](auto&&... v) { return _mm512_add_ps(v...); };
    auto const static inline sub             = [](auto&&... v) { return _mm512_sub_ps(v...); };
    auto const static inline mul             = [](auto&&... v) { return _mm512_mul_ps(v...); };
    auto const static inline div             = [](auto&&... v) { return _mm512_div_ps(v...); };
    auto const static inline store           = [](auto&&... v) { return _mm512_store_ps(v...); };
    auto const static inline set_v           = [](auto&&... v) { return _mm512_set1_ps(v...); };
    auto const static inline fma             = [](auto&&... v) { return _mm512_fmadd_ps(v...); };
    auto const static inline unaligned_load  = [](auto&&... v) { return _mm512_loadu_ps(v...); };
    auto const static inline unaligned_store = [](auto&&... v) { return _mm512_storeu_ps(v...); };
};

//////////////////// float ////////////////////




//////////////////// std::int16_t ////////////////////
template<>
struct Type_<std::int16_t, 4>
{
    using internal_type          = __m128i;
    auto const static inline add = [](auto&&... v) { return _mm_add_epi16(v...); };
    auto const static inline sub = [](auto&&... v) { return _mm_sub_epi16(v...); };
    // auto const static inline mul = _mm_mul_epi16;
    // auto const static inline fma = _mm256_fmadd_ps;
};
template<>
struct Type_<std::int16_t, 8>
{
    using internal_type          = __m256i;
    auto const static inline add = [](auto&&... v) { return _mm256_add_epi16(v...); };
    auto const static inline sub = [](auto&&... v) { return _mm256_sub_epi16(v...); };
    // auto const static inline mul = _mm256_mul_epi16;
    // auto const static inline fma = _mm256_fmadd_ps;
};
//////////////////// std::int16_t ////////////////////




//////////////////// std::int32_t ////////////////////
template<>
struct Type_<std::int32_t, 4>
{
    using internal_type            = __m128i;
    auto const static inline add   = [](auto&&... v) { return _mm_add_epi32(v...); };
    auto const static inline mul   = [](auto&&... v) { return _mm_mullo_epi32(v...); };
    auto const static inline set_v = [](std::int32_t const v) { return _mm_set1_epi32(v); };
    auto const static inline sub   = [](auto&&... v) { return _mm_sub_epi32(v...); };
    auto const static inline store
        = [](std::int32_t* p, auto const& v) { _mm_store_si128(reinterpret_cast<__m128i*>(p), v); };
    // no integer division instruction: lane by lane
    auto const static inline div = [](__m128i const& a, __m128i const& b) {
        alignas(16) std::int32_t x[4], y[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(x), a);
        _mm_store_si128(reinterpret_cast<__m128i*>(y), b);
        for (std::size_t i = 0; i < 4; ++i)
            x[i] = detail::lane_div(x[i], y[i]);
        return _mm_load_si128(reinterpret_cast<__m128i const*>(x));
    };
    auto const static inline unaligned_load = [](std::int32_t const* p) {
        return _mm_loadu_si128(reinterpret_cast<__m128i const*>(p));
    };
    auto const static inline unaligned_store = [](std::int32_t* p, auto const& v) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
    };
    // auto const static inline fma = _mm256_fmadd_ps;
};
template<>
struct Type_<std::int32_t, 8>
{
    using internal_type            = __m256i;
    auto const static inline add   = [](auto&&... v) { return _mm256_add_epi32(v...); };
    auto const static inline mul   = [](auto&&... v) { return _mm256_mullo_epi32(v...); };
    auto const static inline set_v = [](std::int32_t const v) { return _mm256_set1_epi32(v); };
    auto const static inline sub   = [](auto&&... v) { return _mm256_sub_epi32(v...); };
    auto const static inline store = [](std::int32_t* p, auto const& v) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(p), v);
    };
    // no integer division instruction: lane by lane
    auto const static inline div = [](__m256i const& a, __m256i const& b) {
        alignas(32) std::int32_t x[8], y[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(x), a);
        _mm256_store_si256(reinterpret_cast<__m256i*>(y), b);
        for (std::size_t i = 0; i < 8; ++i)
            x[i] = detail::lane_div(x[i], y[i]);
        return _mm256_load_si256(reinterpret_cast<__m256i const*>(x));
    };
    auto const static inline unaligned_load = [](std::int32_t const* p) {
        return _mm256_loadu_si256(reinterpret_cast<__m256i const*>(p));
    };
    auto const static inline unaligned_store = [](std::int32_t* p, auto const& v) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    };
    // auto const static inline fma = _mm256_fmadd_ps;
};
//////////////////// std::int32_t ////////////////////



// //////////////////// std::uint32_t ////////////////////
// template<>
// struct  Type_<std::uint32_t, 8>
// {
//     using internal_type                = __m256;
//     auto const static inline add = _mm256_add_epu32;
//     auto const static inline mul = _mm256_mul_epu32;
//     // auto const static inline fma = _mm256_fmadd_ps;
// };
// //////////////////// std::int32_t ////////////////////
// //////////////////// std::uint64_t ////////////////////
// template<>
// struct  Type_<std::int64_t, 4>
// {
//     using internal_type                = __m256;
//     auto const static inline add = _mm256_add_epi64;
//     auto const static inline mul = _mm256_mul_epi64;
//     // auto const static inline fma = _mm256_fmadd_ps;
// };
//////////////////// std::uint64_t ////////////////////

} // namespace mkn::avx

#endif // MKN_AVX_X86

#endif /* _MKN_AVX_TYPES_X86_HPP_ */
