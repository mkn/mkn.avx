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

} // namespace mkn::avx

int main() noexcept
{
    std::cout << __FILE__ << std::endl;

    mkn::avx::test_unaligned<double>();
    mkn::avx::test_unaligned_const_rhs<double>();

    return 0;
}
