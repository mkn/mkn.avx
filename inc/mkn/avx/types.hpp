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
#ifndef _MKN_AVX_TYPES_HPP_
#define _MKN_AVX_TYPES_HPP_

// IWYU pragma: private, include "mkn/avx.hpp"
// IWYU pragma: friend ".*mkn/avx/.*"

// Type_<T, SIZE> per instruction set (types/), Type<T, SIZE> over them

#include "mkn/avx/types/def.hpp"
#include "mkn/avx/types/neon.hpp"
#include "mkn/avx/types/x86.hpp"

#include <cstddef>
#include <cstdint>

namespace mkn::avx
{

template<typename T, std::size_t SIZE>
using SuperType = TypeDAO<T, SIZE, Type_<T, SIZE>>;

template<typename T, std::size_t SIZE>
struct Type : public SuperType<T, SIZE>
{
    using Super      = SuperType<T, SIZE>;
    using value_type = Super::value_type;
    using array_t    = Super::array_t;

    auto const static inline add   = Type_<T, SIZE>::add;
    auto const static inline sub   = Type_<T, SIZE>::sub;
    auto const static inline mul   = Type_<T, SIZE>::mul;
    auto const static inline div   = Type_<T, SIZE>::div;
    auto const static inline store = Type_<T, SIZE>::store;
    auto const static inline set_v = Type_<T, SIZE>::set_v;
    // auto constexpr static fma = Type_<T, SIZE>::fma;

    Type() noexcept = default;

    Type(array_t&& arr) noexcept
        : Super{std::forward<array_t>(arr)}
    {
    }
};


template<typename T, std::size_t SIZE>
struct UnType : public Type<T, SIZE> // Unaligned flag
{
};

template<typename T, std::size_t SIZE>
Type<T, SIZE> inline operator+(Type<T, SIZE> const& a, Type<T, SIZE> const& b) noexcept
{ return {Type<T, SIZE>::add(a(), b())}; }

template<typename T, std::size_t SIZE>
Type<T, SIZE> inline operator-(Type<T, SIZE> const& a, Type<T, SIZE> const& b) noexcept
{ return {Type<T, SIZE>::Super::impl_type::sub(a(), b())}; }

template<typename T, std::size_t SIZE>
Type<T, SIZE> inline operator*(Type<T, SIZE> const& a, Type<T, SIZE> const& b) noexcept
{ return {Type<T, SIZE>::mul(a(), b())}; }

template<typename T, std::size_t SIZE>
Type<T, SIZE> inline operator/(Type<T, SIZE> const& a, Type<T, SIZE> const& b) noexcept
{ return {Type<T, SIZE>::Super::impl_type::div(a(), b())}; }

template<typename T, std::size_t SIZE>
void inline operator+=(Type<T, SIZE>& __restrict a, Type<T, SIZE> const& __restrict b) noexcept
{ a() = Type<T, SIZE>::add(a(), b()); }

template<typename T, std::size_t SIZE>
void inline operator-=(Type<T, SIZE>& __restrict a, Type<T, SIZE> const& __restrict b) noexcept
{ a() = Type<T, SIZE>::sub(a(), b()); }

template<typename T, std::size_t SIZE>
void inline operator*=(Type<T, SIZE>& __restrict a, Type<T, SIZE> const& __restrict b) noexcept
{ a() = Type<T, SIZE>::mul(a(), b()); }

template<typename T, std::size_t SIZE>
void inline operator/=(Type<T, SIZE>& a, Type<T, SIZE> const& b) noexcept
{ a() = Type<T, SIZE>::div(a(), b()); }

template<typename T, std::size_t SIZE>
auto inline load(T const a) noexcept
{ return Type<T, SIZE>::set_v(a); }

template<typename T, std::size_t SIZE>
void inline store(T* __restrict a, Type<T, SIZE> const& __restrict b) noexcept
{ Type<T, SIZE>::Super::impl_type::store(a, b()); }

template<typename T, std::size_t SIZE>
Type<T, SIZE> unaligned_load(T const* __restrict a) noexcept
{ return Type<T, SIZE>::Super::impl_type::unaligned_load(a); }

template<typename T, std::size_t SIZE>
void unaligned_store(T* __restrict a, Type<T, SIZE> const& b) noexcept
{ Type<T, SIZE>::Super::impl_type::unaligned_store(a, b()); }

template<typename T, std::size_t SIZE>
Type<T, SIZE> inline fma(Type<T, SIZE> const& a, Type<T, SIZE> const& b,
                         Type<T, SIZE> const& c) noexcept
{ return {Type<T, SIZE>::Super::impl_type::fma(a(), b(), c())}; }

// a lane mask, from the comparisons: per lane true or false (SSE / AVX: a vector with all bits of
//  a true lane set, AVX-512: a bit per lane, scalar: a bool)
template<typename T, std::size_t SIZE>
struct Mask
{
    using internal_type = typename Type_<T, SIZE>::mask_type;
    internal_type m;
};

template<typename T, std::size_t SIZE>
Type<T, SIZE> inline floor(Type<T, SIZE> const& a) noexcept
{ return {Type_<T, SIZE>::floor(a())}; }

template<typename T, std::size_t SIZE>
Type<T, SIZE> inline abs(Type<T, SIZE> const& a) noexcept
{ return {Type_<T, SIZE>::abs(a())}; }

// a < b and a > b per lane (ordered: false for NaN)
template<typename T, std::size_t SIZE>
Mask<T, SIZE> inline lt(Type<T, SIZE> const& a, Type<T, SIZE> const& b) noexcept
{ return {Type_<T, SIZE>::lt(a(), b())}; }

template<typename T, std::size_t SIZE>
Mask<T, SIZE> inline gt(Type<T, SIZE> const& a, Type<T, SIZE> const& b) noexcept
{ return {Type_<T, SIZE>::gt(a(), b())}; }

template<typename T, std::size_t SIZE>
Mask<T, SIZE> inline operator&(Mask<T, SIZE> const& a, Mask<T, SIZE> const& b) noexcept
{ return {Type_<T, SIZE>::mask_and(a.m, b.m)}; }

template<typename T, std::size_t SIZE>
Mask<T, SIZE> inline operator|(Mask<T, SIZE> const& a, Mask<T, SIZE> const& b) noexcept
{ return {Type_<T, SIZE>::mask_or(a.m, b.m)}; }

// true if any lane is
template<typename T, std::size_t SIZE>
bool inline any(Mask<T, SIZE> const& m) noexcept
{ return Type_<T, SIZE>::any(m.m); }

// per lane: a where m, else b
template<typename T, std::size_t SIZE>
Type<T, SIZE> inline select(Mask<T, SIZE> const& m, Type<T, SIZE> const& a,
                            Type<T, SIZE> const& b) noexcept
{ return {Type_<T, SIZE>::select(m.m, a(), b())}; }

// unaligned, masked: the lanes of m read (0 for the others) or written, the others' memory not
//  touched (may be past the end of an array)
template<typename T, std::size_t SIZE>
Type<T, SIZE> inline mask_load(Mask<T, SIZE> const& m, T const* p) noexcept
{ return {Type_<T, SIZE>::mask_load(m.m, p)}; }

template<typename T, std::size_t SIZE>
void inline mask_store(Mask<T, SIZE> const& m, T* p, Type<T, SIZE> const& v) noexcept
{ Type_<T, SIZE>::mask_store(m.m, p, v()); }

// truncated to std::int32_t lanes, and back
template<std::size_t SIZE>
Type<std::int32_t, SIZE> inline to_int32(Type<double, SIZE> const& a) noexcept
{ return {Type_<double, SIZE>::to_int32(a())}; }

template<std::size_t SIZE>
Type<double, SIZE> inline to_double(Type<std::int32_t, SIZE> const& a) noexcept
{ return {Type_<double, SIZE>::from_int32(a())}; }

} /* namespace mkn::avx */


#endif /* _MKN_AVX_TYPES_HPP_ */
