/**
Copyright (c) 2025, Philip Deegan.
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
#ifndef _MKN_AVX_GRID_HPP_
#define _MKN_AVX_GRID_HPP_

#include "mkn/kul/math.hpp"
#include "mkn/avx/span.hpp"
#include "mkn/avx/vector.hpp"

#include <cassert>
#include <type_traits>
#include <array>
#include <cstddef>
#include <cstdint>

namespace mkn::avx
{
// SpanT controls the tail contract for row slices produced while iterating:
// Span (default) requires every sliced row remainder to divide evenly by N;
// use AsymmetricGrid (SpanT=AsymmetricSpan) when that cannot be guaranteed.
template<typename T, std::size_t dimension = 1, template<typename> typename SpanT = Span>
class Grid : public SpanT<T>
{
    using Super                    = SpanT<T>;
    auto constexpr static is_const = std::is_const_v<T>;

    struct NestedGrid
    {
        using Grid_rt = std::conditional_t<is_const, Grid const&, Grid&>;

        NestedGrid(Grid_rt real, std::size_t const offset)
            : m_real{real}
        {
            for (std::size_t d = 0; d < dimension; ++d)
                m_offset[d] = offset;
            _set_shape();
        }
        NestedGrid(Grid_rt real, std::array<std::size_t, dimension> const offset)
            : m_real{real}
            , m_offset{offset}
        {
            _set_shape();
        }
        // a region of its own shape at offset (not centred: e.g. a row one value shorter)
        NestedGrid(Grid_rt real, std::array<std::size_t, dimension> const offset,
                   std::array<std::size_t, dimension> const shape)
            : m_real{real}
        {
            for (std::size_t d = 0; d < dimension; ++d)
            {
                assert(offset[d] + shape[d] <= real.shape()[d]);
                m_offset[d] = offset[d], m_shape[d] = shape[d];
            }
        }


        Grid_rt m_real;
        std::array<std::size_t, 3> m_offset{0, 0, 0};
        std::array<std::size_t, 3> m_shape{1, 1, 1};
        T* m_data = nullptr;

        // this op= that over the nested shape (the same for both); each operand's rows from its
        //  own grid's shape and its own offsets, so the grids may differ in shape (e.g. one a
        //  value longer per row) and in alignment
        template<typename NestedGrid_t>
        void operator+=(NestedGrid_t const& that)
        {
            rows_(that, [](auto& a, auto const& b) { a += b; });
        }
        template<typename NestedGrid_t>
        void operator-=(NestedGrid_t const& that)
        {
            rows_(that, [](auto& a, auto const& b) { a -= b; });
        }
        template<typename NestedGrid_t>
        void operator*=(NestedGrid_t const& that)
        {
            rows_(that, [](auto& a, auto const& b) { a *= b; });
        }
        template<typename NestedGrid_t>
        void operator/=(NestedGrid_t const& that)
        {
            rows_(that, [](auto& a, auto const& b) { a /= b; });
        }

        // the first value of row (y, z) of the nested shape
        auto row(std::size_t const y, std::size_t const z) const
        {
            auto const& s        = real().shape();
            std::size_t const ny = dimension > 1 ? s[1] : 1;
            return real().data() + m_offset[0] + (y + m_offset[1]) * s[0]
                   + (z + m_offset[2]) * s[0] * ny;
        }

        template<typename NestedGrid_t>
        void rows_(NestedGrid_t const& that, auto const op)
        {
            assert(this->shape() == that.shape());
            using T1 = std::remove_pointer_t<decltype(that.row(0, 0))>;

            for (std::size_t z = 0; z < m_shape[2]; ++z)
                for (std::size_t y = 0; y < m_shape[1]; ++y)
                {
                    auto* p0      = this->row(y, z);
                    auto* p1      = that.row(y, z);
                    std::size_t x = 0, n = m_shape[0];
                    if constexpr (!is_unaligned_span_v<SpanT<T>>)
                        for (; x < n and !(is_aligned(p0 + x) and is_aligned(p1 + x)); ++x)
                            op(p0[x], p1[x]); // until both aligned: never, when they differ
                    if (x < n)
                    {
                        SpanT<T> span0{p0 + x, n - x};
                        op(span0, SpanT<T1>{p1 + x, n - x});
                    }
                }
        }

        auto& shape() const { return m_shape; }
        auto& real() { return m_real; }
        auto& real() const { return m_real; }

        void _set_shape()
        {
            for (std::size_t d = 0; d < dimension; ++d)
            {
                assert(real().shape()[d] - (2 * m_offset[d]) > 0);
                m_shape[d] = real().shape()[d] - (2 * m_offset[d]);
            }
        }
    };

public:
    Grid(T* data, std::array<std::size_t, dimension> const shape)
        : Super{data, mkn::kul::math::product(shape)}
        , m_data{data}
        , m_shape{shape}
    {
    }

    auto operator>>(std::size_t const offset) { return NestedGrid{*this, offset}; }
    auto operator>>(std::array<std::size_t, dimension> const m_offset)
    {
        return NestedGrid{*this, m_offset};
    }
    auto operator>>(std::size_t const offset) const { return NestedGrid{*this, offset}; }
    auto operator>>(std::array<std::size_t, dimension> const m_offset) const
    {
        return NestedGrid{*this, m_offset};
    }

    // the region of this shape at offset
    auto slice(std::array<std::size_t, dimension> const offset,
               std::array<std::size_t, dimension> const shape)
    { return NestedGrid{*this, offset, shape}; }
    auto slice(std::array<std::size_t, dimension> const offset,
               std::array<std::size_t, dimension> const shape) const
    { return NestedGrid{*this, offset, shape}; }

    auto& shape() const { return m_shape; }
    auto data() { return m_data; }
    auto data() const { return m_data; }

    T* m_data;
    std::array<std::size_t, dimension> m_shape;
};

// safe for any shape - row slices are handled via AsymmetricSpan's leftover pass
template<typename T, std::size_t dimension = 1>
using AsymmetricGrid = Grid<T, dimension, AsymmetricSpan>;

// any shape, any alignment: unaligned loads, no scalar peel to an aligned start
template<typename T, std::size_t dimension = 1>
using UnGrid = Grid<T, dimension, UnSpan>;

} // namespace mkn::avx

#endif /* _MKN_AVX_GRID_HPP_ */
