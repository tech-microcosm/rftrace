#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace rftrace {

// Lightweight persistent thread pool with atomic dynamic chunking.
// Dynamic chunks load-balance heterogeneous ray workloads across hybrid P+E CPU cores,
// while persistent workers avoid OS thread-creation overhead on small ray batches.
class ThreadPool {
public:
    explicit ThreadPool(int num_threads = 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        const int target = num_threads > 0 ? num_threads : static_cast<int>(hw > 0 ? hw : 1);
        num_threads_ = std::max(1, target);
        workers_.reserve(static_cast<std::size_t>(num_threads_ - 1));
        for (int i = 1; i < num_threads_; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int num_threads() const noexcept { return num_threads_; }

    // Calls fn(begin, end) over non-overlapping chunks covering [0, total).
    // Calling thread participates in execution and blocks until all chunks complete.
    template <typename Fn>
    void parallel_for(std::size_t total, std::size_t chunk_size, Fn&& fn) {
        if (total == 0) return;
        chunk_size = std::max<std::size_t>(1, chunk_size);
        if (num_threads_ == 1 || total <= chunk_size) {
            fn(0, total);
            return;
        }

        std::function<void(std::size_t, std::size_t)> task = std::ref(fn);
        {
            std::lock_guard<std::mutex> lk(mu_);
            total_ = total;
            chunk_size_ = chunk_size;
            next_index_.store(0, std::memory_order_relaxed);
            active_workers_ = workers_.size();
            current_fn_ = &task;
            ++generation_;
        }
        cv_work_.notify_all();

        run_chunks();

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return active_workers_ == 0; });
        current_fn_ = nullptr;
    }

private:
    void run_chunks() {
        while (true) {
            const std::size_t begin = next_index_.fetch_add(chunk_size_, std::memory_order_relaxed);
            if (begin >= total_) break;
            const std::size_t end = std::min(begin + chunk_size_, total_);
            (*current_fn_)(begin, end);
        }
    }

    void worker_loop() {
        std::size_t seen_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, seen_gen]() { return stop_ || generation_ != seen_gen; });
                if (stop_) return;
                seen_gen = generation_;
            }
            run_chunks();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--active_workers_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    std::size_t generation_ = 0;
    std::size_t active_workers_ = 0;
    std::size_t total_ = 0;
    std::size_t chunk_size_ = 1;
    std::atomic<std::size_t> next_index_{0};
    std::function<void(std::size_t, std::size_t)>* current_fn_ = nullptr;
};

}  // namespace rftrace
