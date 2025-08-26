#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <iomanip>
#include <cmath>
#include <thread>
#include <mutex>
#include <atomic>
#include <future>
#include <queue>
#include <condition_variable>

#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

// --- 线程安全的任务队列 ---
template<typename T>
class ThreadSafeQueue {
public:
    void push(T value) {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push(std::move(value));
        cond_.notify_one();
    }

    bool pop(T& value) {
        std::unique_lock<std::mutex> lock(mutex_);
        cond_.wait(lock, [this] { return !queue_.empty() || done_; });
        if (queue_.empty()) {
            return false;
        }
        value = std::move(queue_.front());
        queue_.pop();
        return true;
    }

    void done() {
        std::lock_guard<std::mutex> lock(mutex_);
        done_ = true;
        cond_.notify_all();
    }

private:
    std::queue<T> queue_;
    std::mutex mutex_;
    std::condition_variable cond_;
    bool done_ = false;
};

/**
 * @brief 打印动态进度条到控制台
 */
void printProgressBar(float progress, int processed, int total) {
    int barWidth = 70;
    std::cout << "[";
    int pos = static_cast<int>(barWidth * progress);
    for (int i = 0; i < barWidth; ++i) {
        if (i < pos) std::cout << "=";
        else if (i == pos) std::cout << ">";
        else std::cout << " ";
    }
    std::cout << "] " << std::setw(5) << processed << "/" << total << " (" << std::fixed << std::setprecision(1) << progress * 100.0 << "%)\r";
    std::cout.flush();
}

/**
 * @brief 计算图像的拉普拉斯方差
 */
double calculateLaplacianVariance(const cv::Mat& image) {
    cv::Mat grayImage;
    if (image.channels() == 3) {
        cv::cvtColor(image, grayImage, cv::COLOR_BGR2GRAY);
    } else {
        grayImage = image;
    }
    cv::Mat laplacianImage;
    cv::Laplacian(grayImage, laplacianImage, CV_64F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(laplacianImage, mean, stddev);
    return std::pow(stddev.val[0], 2);
}

/**
 * @brief 在指定尺寸的图像上运行分块雾气检测
 * @return 返回有雾图块的百分比
 */
double analyzeImageForFog(const cv::Mat& image, int tileSize, double varianceThreshold) {
    int totalTiles = 0;
    int foggyTiles = 0;
    for (int y = 0; y <= image.rows - tileSize; y += tileSize) {
        for (int x = 0; x <= image.cols - tileSize; x += tileSize) {
            cv::Rect tileRect(x, y, tileSize, tileSize);
            cv::Mat tile = image(tileRect);
            if (tile.empty()) continue;
            totalTiles++;
            if (calculateLaplacianVariance(tile) < varianceThreshold) {
                foggyTiles++;
            }
        }
    }
    return (totalTiles > 0) ? (static_cast<double>(foggyTiles) / totalTiles) * 100.0 : 0.0;
}

/**
 * @brief 工作线程执行的函数
 */
void worker(ThreadSafeQueue<fs::path>& queue, const fs::path& outputDir, double varianceThreshold, double foggyThresholdPercent, const int tileSize, const cv::Size& analysisSize, std::atomic<int>& processedCount, std::atomic<int>& foggyCount) {
    fs::path imagePath;
    while (queue.pop(imagePath)) {
        bool isFoggy = false;

        {
            cv::Mat originalImage = cv::imread(imagePath.string());
            if (originalImage.empty()) {
                processedCount++;
                continue;
            }

            cv::Mat analysisImage;
            if (originalImage.cols > analysisSize.width || originalImage.rows > analysisSize.height) {
                cv::resize(originalImage, analysisImage, analysisSize, 0, 0, cv::INTER_AREA);
            } else {
                analysisImage = originalImage;
            }

            double foggyPercent = analyzeImageForFog(analysisImage, tileSize, varianceThreshold);
            isFoggy = (foggyPercent > foggyThresholdPercent);
        }

        if (isFoggy) {
            foggyCount++;
            fs::path destPath = outputDir / imagePath.filename();
            try {
                fs::rename(imagePath, destPath);
            } catch (const fs::filesystem_error& e) {
                // 错误处理
            }
        }

        processedCount++;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input_folder> <output_folder> [variance_threshold] [percentage_threshold]" << std::endl;
        return -1;
    }

    fs::path inputDir = argv[1];
    fs::path outputDir = argv[2];
    double varianceThreshold = 40.0;
    double foggyThresholdPercent = 25.0;

    if (argc >= 4) try { varianceThreshold = std::stod(argv[3]); } catch (...) {}
    if (argc >= 5) try { foggyThresholdPercent = std::stod(argv[4]); } catch (...) {}

    const int tileSize = 64;
    const cv::Size analysisSize(1920, 1080);

    if (!fs::exists(outputDir)) {
        fs::create_directories(outputDir);
    }

    std::cout << "Scanning images, please wait..." << std::endl;
    ThreadSafeQueue<fs::path> imageQueue;
    int totalImages = 0;
    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (fs::is_regular_file(entry.path())) {
            std::string extension = entry.path().extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
            if (extension == ".jpg" || extension == ".jpeg" || extension == ".png") {
                imageQueue.push(entry.path());
                totalImages++;
            }
        }
    }

    if (totalImages == 0) {
        std::cout << "No images found in the input folder." << std::endl;
        return 0;
    }

    std::cout << "Found " << totalImages << " images. Starting processing..." << std::endl;
    std::cout << "Analysis resolution set to: " << analysisSize.width << "x" << analysisSize.height << std::endl;

    std::atomic<int> processedCount = 0;
    std::atomic<int> foggyCount = 0;

    unsigned int numThreads = std::thread::hardware_concurrency();
    std::cout << "Using " << numThreads << " worker threads." << std::endl;

    std::vector<std::thread> threads;
    for (unsigned int i = 0; i < numThreads; ++i) {
        threads.emplace_back(worker, std::ref(imageQueue), std::ref(outputDir), varianceThreshold, foggyThresholdPercent, tileSize, std::ref(analysisSize), std::ref(processedCount), std::ref(foggyCount));
    }

    while (processedCount < totalImages) {
        printProgressBar(static_cast<float>(processedCount) / totalImages, processedCount, totalImages);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    printProgressBar(1.0f, totalImages, totalImages);
    std::cout << std::endl;

    imageQueue.done();
    for (auto& t : threads) {
        t.join();
    }

    std::cout << "----------------------------------" << std::endl;
    std::cout << "Processing complete." << std::endl;
    std::cout << "Total images processed: " << totalImages << std::endl;
    std::cout << "Foggy images detected: " << foggyCount << std::endl;

    return 0;
}
