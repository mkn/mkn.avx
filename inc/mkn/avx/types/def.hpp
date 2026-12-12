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
#ifndef _MKN_AVX_TYPES_DEF_HPP_
#define _MKN_AVX_TYPES_DEF_HPP_

// IWYU pragma: private, include "mkn/avx.hpp"
// IWYU pragma: friend ".*mkn/avx/.*"

// what every instruction set's Type_ shares: the primary (scalar) Type_ and TypeDAO

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace mkn::avx::detail
{
// an integer lane of a division: lanes past a vector's end (a lazy expression's last block) hold
// the allocation's padding, so neither x / 0 nor INT_MIN / -1 may trap; x / -1 wraps
template<typename I>
constexpr I lane_div(I const x, I const y) noexcept
{
    using U = std::make_unsigned_t<I>;
    if (y == 0)
        return 0;
    if (y == -1)
        return static_cast<I>(U{0} - static_cast<U>(x));
    return x / y;
}
} // namespace mkn::avx::detail

namespace mkn::avx
{
template<typename T, std::size_t SIZE>
struct Type_
{
    static_assert(SIZE == 1); // otherwise missing impl

    using internal_type = T;

    // default operations without avx
    auto constexpr static add                = [](auto& a, auto& b) { return a + b; };
    auto constexpr static sub                = [](auto& a, auto& b) { return a - b; };
    auto constexpr static mul                = [](auto& a, auto& b) { return a * b; };
    auto constexpr static div                = [](auto& a, auto& b) { return a / b; };
    auto constexpr static store              = [](auto a, auto& b) { return (*a) = b; };
    auto constexpr static set_v              = [](auto& b) { return b; };
    auto const static inline unaligned_load  = [](auto a) { return *a; };
    auto const static inline unaligned_store = [](auto a, auto& b) { return *a = b; };

    auto constexpr static fma = [](auto& a, auto& b, auto& c) { return a * b + c; };

    // masks are bools
    using mask_type                = bool;
    auto constexpr static floor    = [](auto const& a) { return std::floor(a); };
    auto constexpr static abs      = [](auto const& a) { return std::abs(a); };
    auto constexpr static lt       = [](auto const& a, auto const& b) { return a < b; };
    auto constexpr static gt       = [](auto const& a, auto const& b) { return a > b; };
    auto constexpr static mask_and = [](bool const a, bool const b) { return a and b; };
    auto constexpr static mask_or  = [](bool const a, bool const b) { return a or b; };
    auto constexpr static any      = [](bool const m) { return m; };
    auto constexpr static select
        = [](bool const m, auto const& a, auto const& b) { return m ? a : b; };
    auto constexpr static to_int32   = [](auto const& a) { return static_cast<std::int32_t>(a); };
    auto constexpr static from_int32 = [](std::int32_t const a) { return static_cast<T>(a); };
    // masked: a false lane neither reads nor writes memory
    auto constexpr static mask_load  = [](bool const m, auto const* p) { return m ? *p : T{}; };
    auto constexpr static mask_store = [](bool const m, auto* p, auto const& v) {
        if (m)
            *p = v;
    };
};



template<typename T, std::size_t SIZE, typename Impl>
struct TypeDAO
{
    static constexpr std::size_t value_count = SIZE;
    using value_type                         = T;
    using impl_type                          = Impl;
    using array_t                            = typename Impl::internal_type;

    TypeDAO() noexcept = default;

    TypeDAO(array_t&& arr) noexcept
        : array{arr}
    {
    }

    auto& operator[](std::size_t i) noexcept { return reinterpret_cast<T*>(&array)[i]; }
    auto& operator[](std::size_t i) const noexcept { return array[i]; }
    inline auto& operator()() noexcept { return array; }
    inline auto& operator()() const noexcept { return array; }
    inline auto data() { return array.data(); }
    inline auto data() const { return array.data(); }

    array_t array;
};

} // namespace mkn::avx

#endif /* _MKN_AVX_TYPES_DEF_HPP_ */
