#include <vector>
#include <cstddef>
#include "mkn/avx.hpp"
#include "mkn/kul/test.hpp"

#include "bench.hpp"

MKN_KUL_TEST_DECLARE();

std::size_t constexpr static COUNT = 10000000;

namespace mkn::avx
{

template<typename T>
void test_unaligned()
{
    using Vec_t = std::vector<T>;

    std::vector<T> v0(COUNT, 1), v1(COUNT, 2);

    auto&& [a, b] = make_spans(v0, v1);

    {
        Timer timer{COUNT};
        b += a;
    }

    MKN_KUL_TEST_CHECK(v1.front() == 3);
    MKN_KUL_TEST_CHECK(v1.back() == 3);
}

// a const right hand side, both pointers off alignment, a size with a tail past the last batch
template<typename T>
void test_unaligned_const_rhs()
{
    std::size_t constexpr n = 4 * 16 + 3;
    std::vector<T> v0(n + 1, 1);
    std::vector<T> const v1(n + 1, 2);

    UnSpan<T> a{v0.data() + 1, n};
    a += UnSpan<T const>{v1.data() + 1, n};

    MKN_KUL_TEST_CHECK(v0.front() == 1); // before the span: untouched
    for (std::size_t i = 1; i <= n; ++i)
        MKN_KUL_TEST_CHECK(v0[i] == 3);
}

// every op: pointers off alignment, a tail, against the scalar result
template<typename T>
void test_unaligned_ops()
{
    std::size_t constexpr n = 4 * 16 + 5;
    auto const make         = [&](T const base) {
        std::vector<T> v(n + 1);
        for (std::size_t i = 0; i < v.size(); ++i)
            v[i] = base + T(i % 9);
        return v;
    };
    std::vector<T> const a = make(1), b = make(3), c = make(5);
    auto const check = [&](auto const op, auto const scalar) {
        auto r = make(7), want = r;
        for (std::size_t i = 1; i <= n; ++i)
            want[i] = scalar(want[i], a[i], b[i], c[i]);
        UnSpan<T> s{r.data() + 1, n};
        op(s, UnSpan<T const>{a.data() + 1, n}, UnSpan<T const>{b.data() + 1, n},
           UnSpan<T const>{c.data() + 1, n});
        bool same = true;
        for (std::size_t i = 0; i < r.size(); ++i)
            same = same and r[i] == want[i];
        MKN_KUL_TEST_CHECK(same);
    };
    check([](auto& s, auto const& x, auto const&, auto const&) { s += x; },
          [](T r, T x, T, T) { return r + x; });
    check([](auto& s, auto const& x, auto const&, auto const&) { s -= x; },
          [](T r, T x, T, T) { return r - x; });
    check([](auto& s, auto const& x, auto const&, auto const&) { s *= x; },
          [](T r, T x, T, T) { return r * x; });
    check([](auto& s, auto const& x, auto const&, auto const&) { s /= x; },
          [](T r, T x, T, T) { return r / x; });
    check([](auto& s, auto const& x, auto const& y, auto const&) { s.add(x, y); },
          [](T, T x, T y, T) { return x + y; });
    check([](auto& s, auto const& x, auto const& y, auto const&) { s.sub(x, y); },
          [](T, T x, T y, T) { return x - y; });
    check([](auto& s, auto const& x, auto const& y, auto const&) { s.mul(x, y); },
          [](T, T x, T y, T) { return x * y; });
    check([](auto& s, auto const& x, auto const& y, auto const&) { s.div(x, y); },
          [](T, T x, T y, T) { return x / y; });
    check([](auto& s, auto const& x, auto const& y, auto const& z) { s.fma(x, y, z); },
          [](T, T x, T y, T z) { return x * y + z; });
}

} // namespace mkn::avx

int main() noexcept
{
    std::cout << __FILE__ << std::endl;

    mkn::avx::test_unaligned<double>();
    mkn::avx::test_unaligned_const_rhs<double>();
    mkn::avx::test_unaligned_ops<double>();

    return 0;
}
