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
#ifndef _MKN_AVX_DEF_HPP_
#define _MKN_AVX_DEF_HPP_

// IWYU pragma: private, include "mkn/avx.hpp"
// IWYU pragma: friend ".*mkn/avx/.*"

#include "mkn/kul/alloc.hpp"
#include "mkn/kul/except.hpp"

#include <cstdint>
#include <type_traits>
#include <cstddef>
#include <string>

// try running
//   clang -dM -march=native -E - < /dev/null | grep AVX
//
#if defined(__AVX__) && !defined(MKN_AVX_1_ACTIVE)
#define MKN_AVX_1_ACTIVE 1
#endif

#if !defined(MKN_AVX_1_ACTIVE)
#define MKN_AVX_1_ACTIVE 0
#endif


#if defined(__AVX2__) && !defined(MKN_AVX_2_ACTIVE)
#define MKN_AVX_2_ACTIVE 1
#endif

#if !defined(MKN_AVX_2_ACTIVE)
#define MKN_AVX_2_ACTIVE 0
#endif


#if defined(__AVX512F__) && !defined(MKN_AVX_512_ACTIVE)
#define MKN_AVX_512_ACTIVE 1
#endif

#if !defined(MKN_AVX_512_ACTIVE)
#define MKN_AVX_512_ACTIVE 0
#endif


// x86 intrinsics (immintrin.h) only on x86; elsewhere (e.g. aarch64) NEON or only the scalar
// Type_<T, 1>, which Options::N() selects when no instruction set is active
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define MKN_AVX_X86 1
#else
#define MKN_AVX_X86 0
#endif


// ARM: NEON (Advanced SIMD) is part of every aarch64 CPU, with double lanes;
// 128-bit registers: 2 double, 4 float, 4 int32 lanes
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(MKN_AVX_NEON_ACTIVE)
#define MKN_AVX_NEON_ACTIVE 1
#endif

#if !defined(MKN_AVX_NEON_ACTIVE)
#define MKN_AVX_NEON_ACTIVE 0
#endif


namespace mkn::avx
{
class Exception : public kul::Exception
{
public:
    Exception(char const* f, uint16_t const& l, std::string const& s)
        : kul::Exception(f, l, s)
    {
    }
};

struct Options
{
    bool static constexpr AVX    = MKN_AVX_1_ACTIVE;
    bool static constexpr AVX2   = MKN_AVX_2_ACTIVE;
    bool static constexpr AVX512 = MKN_AVX_512_ACTIVE;
    bool static constexpr NEON   = MKN_AVX_NEON_ACTIVE;

    template<typename AT>
    std::uint16_t static constexpr N()
    {
#if defined(MKN_AVX_FORCE_N)
        return MKN_AVX_FORCE_N;
#endif

        using T = std::decay_t<AT>;
        if constexpr (AVX512)
            return 512 / 8 / sizeof(T);
        else if constexpr (AVX2)
            return 256 / 8 / sizeof(T);
        else if constexpr (AVX or NEON) // 128-bit registers
            return 128 / 8 / sizeof(T);
        else
            return 1;
    }

    std::uint16_t static constexpr ALIGN()
    {
#if defined(MKN_AVX_ALIGN_AS)
        return MKN_AVX_ALIGN_AS;
#endif

        if constexpr (AVX512)
            return 64;
        else if constexpr (AVX2)
            return 32;
        else if constexpr (AVX or NEON)
            return 16;
        else
            return 8;
    }
};

template<typename T, std::uint16_t N>
struct is_aligned_allocator : std::false_type
{
};
template<typename T, std::uint16_t N>
struct is_aligned_allocator<kul::AlignedAllocator<T, N>, N> : std::true_type
{
};

template<typename T, std::uint16_t N>
inline constexpr auto is_aligned_allocator_v = is_aligned_allocator<T, N>::value;



template<typename T, std::uint16_t ALIGN = Options::ALIGN()>
bool is_aligned_pointer(T* t)
{
    return (0 == (((std::size_t)(t)) % ALIGN));
}


} /* namespace mkn::avx */

#endif /* _MKN_AVX_DEF_HPP_ */
