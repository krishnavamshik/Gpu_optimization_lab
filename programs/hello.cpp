// C++ on the CPU: sum 0..N-1 with one thread per core, timed.
// gpulab: args 400000000
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    long long n = argc > 1 ? atoll(argv[1]) : 100000000LL;
    unsigned cores = std::thread::hardware_concurrency();
    std::vector<long long> part(cores, 0);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    for (unsigned c = 0; c < cores; ++c)
        pool.emplace_back([&, c] { for (long long i = c; i < n; i += cores) part[c] += i; });
    for (auto& t : pool) t.join();
    long long sum = 0;
    for (auto p : part) sum += p;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("sum(0..%lld) = %lld on %u threads in %.1f ms (expect %lld)\n", n - 1, sum, cores, ms, n * (n - 1) / 2);
    return 0;
}
