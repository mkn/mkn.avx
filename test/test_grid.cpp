
#include "mkn/kul/log.hpp"
#include "mkn/kul/test.hpp"

#include "mkn/kul/math.hpp"
#include "mkn/kul/float.hpp"

#include "mkn/avx.hpp"
#include "mkn/avx/grid.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <vector>

MKN_KUL_TEST_DECLARE();


// shape is exactly N per dimension, so the whole flattened grid - and every
// full row - is a clean multiple of N: satisfies Grid's exact-division
// contract, no NestedGrid slicing (which would reintroduce a ragged tail).
template<typename T = double>
void grid_clean()
{
    static constexpr std::size_t N = mkn::avx::Options::N<T>();

    mkn::avx::Vector<T> v0(N * N * N, 1), v1(N * N * N, 1);

    mkn::avx::Grid<T, 3> grid0{v0.data(), {N, N, N}};
    mkn::avx::Grid<T, 3> grid1{v1.data(), {N, N, N}};

    grid0 += grid1;

    MKN_KUL_TEST_CHECK(mkn::kul::float_equals(mkn::kul::math::sum(v0), (N * N * N) * 2));
}

// arbitrary shapes / offset slices - row remainders aren't guaranteed to
// divide evenly by N, so these need AsymmetricGrid's leftover handling.
template<typename T = double>
void grid_asymmetric()
{
    {
        mkn::avx::Vector<T> v0(1000, 1), v1(1000, 1);

        mkn::avx::AsymmetricGrid<T, 3> grid0{v0.data(), {10, 10, 10}};
        mkn::avx::AsymmetricGrid<T, 3> grid1{v1.data(), {10, 10, 10}};

        grid0 += grid1;

        MKN_KUL_TEST_CHECK(mkn::kul::float_equals(mkn::kul::math::sum(v0), 2000));
    }

    {
        static constexpr std::size_t S = 12;
        mkn::avx::Vector<T> v0(S * S * S, 1), v1(S * S * S, 1);

        mkn::avx::AsymmetricGrid<T, 3> grid0{v0.data(), {S, S, S}};
        mkn::avx::AsymmetricGrid<T, 3> grid1{v1.data(), {S, S, S}};

        (grid0 >> 0) += (grid1 >> 0);

        MKN_KUL_TEST_CHECK(mkn::kul::float_equals(mkn::kul::math::sum(v0), S * S * S * 2));
    }

    {
        mkn::avx::Vector<T> v0(1000, 0);
        mkn::avx::Vector<T> const v1(1000, 1);

        mkn::avx::AsymmetricGrid<T, 3> grid0{v0.data(), {10, 10, 10}};
        mkn::avx::AsymmetricGrid<T const, 3> const grid1{v1.data(), {10, 10, 10}};

        (grid0 >> 1) += (grid1 >> 1);

        MKN_KUL_TEST_CHECK(mkn::kul::float_equals(mkn::kul::math::sum(v0), 8 * 8 * 8));
    }

    {
        std::vector<T> v0(1000, 0), v1(1000, 2);

        mkn::avx::AsymmetricGrid<T, 3> grid0{v0.data(), {10, 10, 10}};
        mkn::avx::AsymmetricGrid<T, 3> grid1{v1.data(), {10, 10, 10}};

        (grid0 >> 1) += (grid1 >> 1);
        (grid0 >> 1) *= (grid1 >> 1);

        MKN_KUL_TEST_CHECK(mkn::kul::float_equals(mkn::kul::math::sum(v0), 4 * (8 * 8 * 8)));
    }
}

// s - 2 * o == n in every dimension: the nested region of shape s at offset o
constexpr bool nested_is(auto const& s, auto const& o, auto const& n)
{
    for (std::size_t d = 0; d < std::size(n); ++d)
        if (s[d] - 2 * o[d] != n[d])
            return false;
    return true;
}

// grids of different shapes (rows 13 and 11 long) and offsets, so their rows are never aligned
//  together: every value of the nested region against a scalar reference, nothing outside it
//  touched
template<typename T, template<typename, std::size_t> typename Grid_t>
void grid_shapes_differ()
{
    static constexpr std::array<std::size_t, 3> s0{13, 10, 9}, s1{11, 10, 9}, o0{2, 1, 1},
        o1{1, 1, 1};
    static constexpr std::array<std::size_t, 3> n{9, 8, 7}; // s - 2 * o, the same for both
    static_assert(nested_is(s0, o0, n) and nested_is(s1, o1, n));
    auto const at = [](auto const& s, auto const& o, std::size_t x, std::size_t y, std::size_t z) {
        return (x + o[0]) + (y + o[1]) * s[0] + (z + o[2]) * s[0] * s[1];
    };

    auto const run = [&](auto const op, auto const scalar) {
        std::vector<T> v0(s0[0] * s0[1] * s0[2] + 1), v1(s1[0] * s1[1] * s1[2] + 1);
        for (std::size_t i = 0; i < v0.size(); ++i)
            v0[i] = T(1) + T(i % 7);
        for (std::size_t i = 0; i < v1.size(); ++i)
            v1[i] = T(2) + T(i % 5);
        auto const want = [&] {
            auto r = v0;
            for (std::size_t z = 0; z < n[2]; ++z)
                for (std::size_t y = 0; y < n[1]; ++y)
                    for (std::size_t x = 0; x < n[0]; ++x)
                        scalar(r[1 + at(s0, o0, x, y, z)], v1[1 + at(s1, o1, x, y, z)]);
            return r;
        }();

        Grid_t<T, 3> g0{v0.data() + 1, s0}; // one value past the allocation's alignment
        Grid_t<T const, 3> const g1{v1.data() + 1, s1};
        op(g0 >> o0, g1 >> o1);

        bool same = true;
        for (std::size_t i = 0; i < v0.size(); ++i)
            same = same and v0[i] == want[i];
        MKN_KUL_TEST_CHECK(same);
    };
    run([](auto a, auto b) { a += b; }, [](auto& a, auto b) { a += b; });
    run([](auto a, auto b) { a -= b; }, [](auto& a, auto b) { a -= b; });
    run([](auto a, auto b) { a *= b; }, [](auto& a, auto b) { a *= b; });
    run([](auto a, auto b) { a /= b; }, [](auto& a, auto b) { a /= b; });
}

// slice: regions of the same shape in grids whose rows differ by one value (the second's last
//  value per row not in the region), at offset 0
template<typename T, template<typename, std::size_t> typename Grid_t>
void grid_slice_rows_differ()
{
    std::array<std::size_t, 3> const s0{10, 6, 5}, s1{11, 6, 5};
    std::vector<T> v0(s0[0] * s0[1] * s0[2] + 1, 1), v1(s1[0] * s1[1] * s1[2] + 1);
    for (std::size_t i = 0; i < v1.size(); ++i)
        v1[i] = T(i);
    auto want = v0;
    for (std::size_t z = 0; z < s0[2]; ++z)
        for (std::size_t y = 0; y < s0[1]; ++y)
            for (std::size_t x = 0; x < s0[0]; ++x)
                want[1 + x + y * s0[0] + z * s0[0] * s0[1]]
                    += v1[1 + x + y * s1[0] + z * s1[0] * s1[1]];

    Grid_t<T, 3> g0{v0.data() + 1, s0};
    Grid_t<T const, 3> const g1{v1.data() + 1, s1};
    g0.slice({0, 0, 0}, s0) += g1.slice({0, 0, 0}, s0);
    MKN_KUL_TEST_CHECK(v0 == want);
}

template<typename T>
void test()
{
    grid_clean<T>();
    grid_asymmetric<T>();
    grid_shapes_differ<T, mkn::avx::AsymmetricGrid>();
    grid_shapes_differ<T, mkn::avx::UnGrid>();
    grid_slice_rows_differ<T, mkn::avx::AsymmetricGrid>();
    grid_slice_rows_differ<T, mkn::avx::UnGrid>();
}

int main() noexcept
{
    KOUT(NON) << __FILE__;

    test<float>();
    test<double>();

    return 0;
}
