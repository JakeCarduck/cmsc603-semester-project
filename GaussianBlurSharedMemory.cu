#include <cuda_runtime.h>
#include <turbojpeg.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

constexpr int WIDTH = 1024;
constexpr int HEIGHT = 1024;
constexpr int CHANNELS = 4;                 // RGBX
constexpr int STRIDE = WIDTH * CHANNELS;

constexpr int BLUR_STRENGTH = 2;
constexpr int BLUR_RADIUS = BLUR_STRENGTH * 3;
constexpr int NUM_WEIGHTS = BLUR_RADIUS * 2 + 1;

constexpr int DEFAULT_BATCH_SIZE = 16;

// Horizontal: 256 output pixels per block, plus 6 halo pixels on each side.
constexpr int H_BLOCK_X = 256;

// Vertical: 32 columns x 8 rows per block, plus 6 halo rows on each side.
constexpr int V_BLOCK_X = 32;
constexpr int V_BLOCK_Y = 8;

// Gaussian coefficients are read by all threads and are a good fit for
// CUDA constant memory.
__constant__ float d_weights[NUM_WEIGHTS];

// -----------------------------------------------------------------------------
// Error checking
// -----------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            throw std::runtime_error(                                        \
                std::string("CUDA error at ") + __FILE__ + ":" +             \
                std::to_string(__LINE__) + " - " + cudaGetErrorString(err__));\
        }                                                                    \
    } while (0)

static void checkTurboJPEG(int status, tjhandle handle, const std::string& operation)
{
    if (status != 0) {
        const char* errorText = tjGetErrorStr2(handle);
        throw std::runtime_error(
            operation + " failed: " +
            (errorText ? std::string(errorText) : std::string("unknown TurboJPEG error")));
    }
}

// -----------------------------------------------------------------------------
// Input-file helpers
// -----------------------------------------------------------------------------

static std::string toLower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

static std::vector<std::string> getJpgPaths(const std::string& folderPath)
{
    if (!fs::exists(folderPath) || !fs::is_directory(folderPath)) {
        throw std::runtime_error("Input directory does not exist: " + folderPath);
    }

    std::vector<std::string> filepaths;

    for (const auto& entry : fs::directory_iterator(folderPath)) {
        if (!entry.is_regular_file()) {
            continue;
        }

        const std::string extension = toLower(entry.path().extension().string());
        if (extension == ".jpg" || extension == ".jpeg") {
            filepaths.push_back(entry.path().string());
        }
    }

    std::sort(filepaths.begin(), filepaths.end());
    return filepaths;
}

static std::vector<unsigned char> readFileBytes(const std::string& filepath)
{
    std::ifstream file(filepath, std::ios::binary | std::ios::ate);

    if (!file) {
        throw std::runtime_error("Could not open input file: " + filepath);
    }

    const std::streamsize fileSize = file.tellg();
    if (fileSize <= 0) {
        throw std::runtime_error("Input file is empty or unreadable: " + filepath);
    }

    std::vector<unsigned char> buffer(static_cast<size_t>(fileSize));

    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(buffer.data()), fileSize)) {
        throw std::runtime_error("Could not read input file: " + filepath);
    }

    return buffer;
}

// -----------------------------------------------------------------------------
// Gaussian weights
// -----------------------------------------------------------------------------

static std::vector<float> calculateGaussianWeights()
{
    std::vector<float> weights(NUM_WEIGHTS);
    float sum = 0.0f;

    for (int i = 0; i < NUM_WEIGHTS; ++i) {
        const float x = static_cast<float>(i - BLUR_RADIUS);
        weights[i] = expf(
            -(x * x) /
            (2.0f * BLUR_STRENGTH * BLUR_STRENGTH)
        );
        sum += weights[i];
    }

    for (float& weight : weights) {
        weight /= sum;
    }

    return weights;
}

// -----------------------------------------------------------------------------
// Device helper: reflected boundary indexing
// This matches the serial reflectPixel() function.
// -----------------------------------------------------------------------------

__device__ __forceinline__ int reflectPixelGPU(int index, int size)
{
    if (size <= 1) {
        return 0;
    }

    while (index < 0 || index >= size) {
        if (index < 0) {
            index = -index;
        }

        if (index >= size) {
            index = 2 * size - index - 2;
        }
    }

    return index;
}

// -----------------------------------------------------------------------------
// Horizontal Gaussian pass
//
// Each block computes one row segment:
//   256 output pixels + 6 left halo pixels + 6 right halo pixels.
//
// Threads cooperatively load the tile into shared memory. Each thread then
// computes one output pixel using the 13 shared-memory samples.
// -----------------------------------------------------------------------------

__global__ void horizontalBlur(
    const uint8_t* __restrict__ input,
    uint8_t* __restrict__ temp,
    int width,
    int height,
    int channels,
    size_t imageSize)
{
    __shared__ uint8_t sharedTile[H_BLOCK_X + 2 * BLUR_RADIUS][4];

    const int tid = threadIdx.x;
    const int x = blockIdx.x * H_BLOCK_X + tid;
    const int y = blockIdx.y;
    const int imageIndex = blockIdx.z;

    const int stride = width * channels;

    const uint8_t* inputImage = input + static_cast<size_t>(imageIndex) * imageSize;
    uint8_t* tempImage = temp + static_cast<size_t>(imageIndex) * imageSize;

    // Load the output segment and its halo.
    // There are 268 tile pixels and 256 threads, so the first 12 threads
    // perform one additional load.
    constexpr int TILE_WIDTH = H_BLOCK_X + 2 * BLUR_RADIUS;

    for (int tileIndex = tid;
         tileIndex < TILE_WIDTH;
         tileIndex += H_BLOCK_X)
    {
        const int globalX =
            blockIdx.x * H_BLOCK_X + tileIndex - BLUR_RADIUS;

        const int reflectedX = reflectPixelGPU(globalX, width);
        const int sourceIndex = y * stride + reflectedX * channels;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sharedTile[tileIndex][c] = inputImage[sourceIndex + c];
        }
    }

    // All shared-memory values must be loaded before any thread uses them.
    __syncthreads();

    // Threads in the final block whose x coordinate is outside the image
    // must not write output. The barrier is deliberately before this return.
    if (x >= width || y >= height) {
        return;
    }

    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;

    const int sharedX = tid + BLUR_RADIUS;

    #pragma unroll
    for (int k = -BLUR_RADIUS; k <= BLUR_RADIUS; ++k) {
        const float weight = d_weights[k + BLUR_RADIUS];
        const int sampleX = sharedX + k;

        r += static_cast<float>(sharedTile[sampleX][0]) * weight;
        g += static_cast<float>(sharedTile[sampleX][1]) * weight;
        b += static_cast<float>(sharedTile[sampleX][2]) * weight;
    }

    const int outputIndex = y * stride + x * channels;

    // Match the serial implementation's uint8_t intermediate rounding.
    tempImage[outputIndex + 0] = static_cast<uint8_t>(roundf(r));
    tempImage[outputIndex + 1] = static_cast<uint8_t>(roundf(g));
    tempImage[outputIndex + 2] = static_cast<uint8_t>(roundf(b));

    // The serial code does not use the fourth channel in either blur pass.
    // Set it deterministically; TurboJPEG's RGBX compressor ignores X.
    tempImage[outputIndex + 3] = 255;
}

// -----------------------------------------------------------------------------
// Vertical Gaussian pass
//
// Each block computes a 32 x 8 output tile. The shared-memory tile contains
// 8 output rows plus 6 halo rows above and below = 20 rows.
// -----------------------------------------------------------------------------

__global__ void verticalBlur(
    const uint8_t* __restrict__ temp,
    uint8_t* __restrict__ output,
    int width,
    int height,
    int channels,
    size_t imageSize)
{
    __shared__ uint8_t
        sharedTile[V_BLOCK_Y + 2 * BLUR_RADIUS][V_BLOCK_X][4];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int x = blockIdx.x * V_BLOCK_X + tx;
    const int y = blockIdx.y * V_BLOCK_Y + ty;
    const int imageIndex = blockIdx.z;

    const int stride = width * channels;

    const uint8_t* tempImage = temp + static_cast<size_t>(imageIndex) * imageSize;
    uint8_t* outputImage = output + static_cast<size_t>(imageIndex) * imageSize;

    constexpr int TILE_ROWS = V_BLOCK_Y + 2 * BLUR_RADIUS;
    constexpr int THREADS_PER_BLOCK = V_BLOCK_X * V_BLOCK_Y;
    constexpr int TILE_ELEMENTS = TILE_ROWS * V_BLOCK_X;

    const int linearTid = ty * V_BLOCK_X + tx;

    // Cooperatively load the vertical tile and halo rows.
    // The linear loop covers all 20 * 32 tile positions.
    for (int i = linearTid;
         i < TILE_ELEMENTS;
         i += THREADS_PER_BLOCK)
    {
        const int localY = i / V_BLOCK_X;
        const int localX = i % V_BLOCK_X;

        const int globalX = blockIdx.x * V_BLOCK_X + localX;
        const int globalY =
            blockIdx.y * V_BLOCK_Y + localY - BLUR_RADIUS;

        const int reflectedX = reflectPixelGPU(globalX, width);
        const int reflectedY = reflectPixelGPU(globalY, height);

        const int sourceIndex =
            reflectedY * stride + reflectedX * channels;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            sharedTile[localY][localX][c] = tempImage[sourceIndex + c];
        }
    }

    __syncthreads();

    if (x >= width || y >= height) {
        return;
    }

    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;

    #pragma unroll
    for (int k = -BLUR_RADIUS; k <= BLUR_RADIUS; ++k) {
        const float weight = d_weights[k + BLUR_RADIUS];
        const int sharedY = ty + BLUR_RADIUS + k;

        r += static_cast<float>(sharedTile[sharedY][tx][0]) * weight;
        g += static_cast<float>(sharedTile[sharedY][tx][1]) * weight;
        b += static_cast<float>(sharedTile[sharedY][tx][2]) * weight;
    }

    const int outputIndex = y * stride + x * channels;

    outputImage[outputIndex + 0] = static_cast<uint8_t>(roundf(r));
    outputImage[outputIndex + 1] = static_cast<uint8_t>(roundf(g));
    outputImage[outputIndex + 2] = static_cast<uint8_t>(roundf(b));
    outputImage[outputIndex + 3] = 255;
}

// -----------------------------------------------------------------------------
// Launch both CUDA passes for a batch already resident in device memory.
// -----------------------------------------------------------------------------

static void launchGaussianBlur(
    const uint8_t* d_input,
    uint8_t* d_temp,
    uint8_t* d_output,
    int batchCount,
    int width,
    int height,
    int channels,
    size_t imageSize)
{
    const dim3 horizontalBlock(H_BLOCK_X);
    const dim3 horizontalGrid(
        (width + H_BLOCK_X - 1) / H_BLOCK_X,
        height,
        batchCount
    );

    const dim3 verticalBlock(V_BLOCK_X, V_BLOCK_Y);
    const dim3 verticalGrid(
        (width + V_BLOCK_X - 1) / V_BLOCK_X,
        (height + V_BLOCK_Y - 1) / V_BLOCK_Y,
        batchCount
    );

    horizontalBlur<<<horizontalGrid, horizontalBlock>>>(
        d_input, d_temp, width, height, channels, imageSize
    );
    CUDA_CHECK(cudaGetLastError());

    verticalBlur<<<verticalGrid, verticalBlock>>>(
        d_temp, d_output, width, height, channels, imageSize
    );
    CUDA_CHECK(cudaGetLastError());
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------

int main(int argc, char* argv[])
{
    if (argc != 3) {
        std::printf(
            "Usage: %s InputImages/dataset CUDAOutputImages/dataset\n",
            argv[0]
        );
        return 1;
    }

    const std::string inputFolder = argv[1];
    const std::string outputFolder = argv[2];

    tjhandle tjDecompressor = nullptr;
    tjhandle tjCompressor = nullptr;

    uint8_t* dInput = nullptr;
    uint8_t* dTemp = nullptr;
    uint8_t* dOutput = nullptr;

    unsigned char* jpegOutputBuffer = nullptr;
    unsigned long jpegOutputSize = 0;

    cudaEvent_t kernelStart = nullptr;
    cudaEvent_t kernelStop = nullptr;

    try {
        // Discover input images.
        const std::vector<std::string> filepaths = getJpgPaths(inputFolder);
        const int numImages = static_cast<int>(filepaths.size());

        if (numImages == 0) {
            std::cout << "No JPG/JPEG images found in " << inputFolder << '\n';
            return 0;
        }

        const int batchCapacity = std::min(DEFAULT_BATCH_SIZE, numImages);

        const size_t imageSize =
            static_cast<size_t>(WIDTH) * HEIGHT * CHANNELS;

        const size_t maxBatchBytes =
            imageSize * static_cast<size_t>(batchCapacity);

        std::cout << "Images found: " << numImages << '\n';
        std::cout << "Image dimensions: " << WIDTH << " x " << HEIGHT
                  << " (RGBX)\n";
        std::cout << "Batch capacity: " << batchCapacity << '\n';
        std::cout << "Gaussian sigma: " << BLUR_STRENGTH
                  << ", radius: " << BLUR_RADIUS
                  << ", weights: " << NUM_WEIGHTS << '\n';

        // Calculate Gaussian weights on the CPU, then upload once.
        const std::vector<float> weights = calculateGaussianWeights();

        // Initialize TurboJPEG handles.
        tjDecompressor = tjInitDecompress();
        if (!tjDecompressor) {
            throw std::runtime_error("Failed to initialize TurboJPEG decompressor");
        }

        tjCompressor = tjInitCompress();
        if (!tjCompressor) {
            throw std::runtime_error("Failed to initialize TurboJPEG compressor");
        }

        // Read all compressed files before timing, matching the serial program,
        // which loads the JPEG bytes before starting its processing timer.
        std::vector<std::vector<unsigned char>> compressedImages(numImages);
        for (int i = 0; i < numImages; ++i) {
            compressedImages[i] = readFileBytes(filepaths[i]);
        }

        // Allocate reusable host batch buffers.
        std::vector<uint8_t> hostInput(maxBatchBytes);
        std::vector<uint8_t> hostOutput(maxBatchBytes);

        // Allocate reusable device buffers once, not once per batch.
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dInput), maxBatchBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dTemp), maxBatchBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dOutput), maxBatchBytes));

        CUDA_CHECK(cudaMemcpyToSymbol(
            d_weights,
            weights.data(),
            NUM_WEIGHTS * sizeof(float)
        ));

        CUDA_CHECK(cudaEventCreate(&kernelStart));
        CUDA_CHECK(cudaEventCreate(&kernelStop));

        // Ensure output directory exists.
        fs::create_directories(outputFolder);

        // End-to-end timer includes output compression and disk writes.
        const auto endToEndStart = std::chrono::steady_clock::now();

        // Processing timer excludes JPEG output compression and disk writes,
        // making it comparable to the serial program's timed region.
        double totalProcessingMs = 0.0;
        float totalKernelMs = 0.0f;

        // Process images in batches.
        for (int batchStart = 0; batchStart < numImages;
             batchStart += batchCapacity)
        {
            const int currentBatch =
                std::min(batchCapacity, numImages - batchStart);

            const size_t currentBatchBytes =
                imageSize * static_cast<size_t>(currentBatch);

            const auto batchProcessingStart = std::chrono::steady_clock::now();

            // Decompress this batch into contiguous RGBX host memory.
            for (int i = 0; i < currentBatch; ++i) {
                const int imageNumber = batchStart + i;
                const std::vector<unsigned char>& compressed =
                    compressedImages[imageNumber];

                uint8_t* destination =
                    hostInput.data() + static_cast<size_t>(i) * imageSize;

                const int status = tjDecompress2(
                    tjDecompressor,
                    compressed.data(),
                    static_cast<unsigned long>(compressed.size()),
                    destination,
                    WIDTH,
                    STRIDE,
                    HEIGHT,
                    TJPF_RGBX,
                    TJFLAG_FASTDCT
                );

                checkTurboJPEG(
                    status,
                    tjDecompressor,
                    "JPEG decompression of " + filepaths[imageNumber]
                );
            }

            // Copy decompressed batch to GPU.
            CUDA_CHECK(cudaMemcpy(
                dInput,
                hostInput.data(),
                currentBatchBytes,
                cudaMemcpyHostToDevice
            ));

            // Measure only the two GPU kernels.
            CUDA_CHECK(cudaEventRecord(kernelStart));

            launchGaussianBlur(
                dInput,
                dTemp,
                dOutput,
                currentBatch,
                WIDTH,
                HEIGHT,
                CHANNELS,
                imageSize
            );

            CUDA_CHECK(cudaEventRecord(kernelStop));
            CUDA_CHECK(cudaEventSynchronize(kernelStop));

            float batchKernelMs = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(
                &batchKernelMs,
                kernelStart,
                kernelStop
            ));
            totalKernelMs += batchKernelMs;

            // Copy blurred batch back to host.
            CUDA_CHECK(cudaMemcpy(
                hostOutput.data(),
                dOutput,
                currentBatchBytes,
                cudaMemcpyDeviceToHost
            ));

            const auto batchProcessingStop = std::chrono::steady_clock::now();
            totalProcessingMs +=
                std::chrono::duration<double, std::milli>(
                    batchProcessingStop - batchProcessingStart
                ).count();

            // Compress and save each output image.
            // Compression and disk writes are excluded from processing time.
            for (int i = 0; i < currentBatch; ++i) {
                const int imageNumber = batchStart + i;

                const uint8_t* blurredImage =
                    hostOutput.data() + static_cast<size_t>(i) * imageSize;

                const int compressStatus = tjCompress2(
                    tjCompressor,
                    blurredImage,
                    WIDTH,
                    STRIDE,
                    HEIGHT,
                    TJPF_RGBX,
                    &jpegOutputBuffer,
                    &jpegOutputSize,
                    TJSAMP_420,
                    80,
                    TJFLAG_FASTDCT
                );

                checkTurboJPEG(
                    compressStatus,
                    tjCompressor,
                    "JPEG compression of " + filepaths[imageNumber]
                );

                const fs::path outputPath =
                    fs::path(outputFolder) /
                    fs::path(filepaths[imageNumber]).filename();

                std::ofstream outputFile(
                    outputPath,
                    std::ios::binary
                );

                if (!outputFile) {
                    throw std::runtime_error(
                        "Could not create output file: " + outputPath.string()
                    );
                }

                outputFile.write(
                    reinterpret_cast<const char*>(jpegOutputBuffer),
                    static_cast<std::streamsize>(jpegOutputSize)
                );

                if (!outputFile) {
                    throw std::runtime_error(
                        "Failed writing output image: " + outputPath.string()
                    );
                }
            }

            std::cout << "Processed batch: "
                      << batchStart + 1 << " - "
                      << batchStart + currentBatch
                      << " of " << numImages << '\n';
        }

        const auto endToEndStop = std::chrono::steady_clock::now();

        const double endToEndMs =
            std::chrono::duration<double, std::milli>(
                endToEndStop - endToEndStart
            ).count();

        std::cout << "\n========== CUDA Gaussian Blur Results ==========\n";
        std::printf(
            "Processed %d images in %.3f ms (processing: decompress + H2D + kernels + D2H)\n",
            numImages,
            totalProcessingMs
        );

        std::printf(
            "CUDA kernel time (both passes): %.3f ms\n",
            totalKernelMs
        );

        std::printf(
            "End-to-end time (including JPEG compression and file writes): %.3f ms\n",
            endToEndMs
        );

        if (totalProcessingMs > 0.0) {
            std::printf(
                "Processing throughput: %.2f images/sec\n",
                numImages * 1000.0 / totalProcessingMs
            );
        }

        if (totalKernelMs > 0.0f) {
            std::printf(
                "Kernel-only throughput: %.2f images/sec\n",
                numImages * 1000.0 / totalKernelMs
            );
        }

        std::cout << "Output directory: " << outputFolder << '\n';

    } catch (const std::exception& error) {
        std::cerr << "\nERROR: " << error.what() << '\n';

        if (jpegOutputBuffer) {
            tjFree(jpegOutputBuffer);
        }
        if (kernelStart) {
            cudaEventDestroy(kernelStart);
        }
        if (kernelStop) {
            cudaEventDestroy(kernelStop);
        }
        if (dInput) {
            cudaFree(dInput);
        }
        if (dTemp) {
            cudaFree(dTemp);
        }
        if (dOutput) {
            cudaFree(dOutput);
        }
        if (tjCompressor) {
            tjDestroy(tjCompressor);
        }
        if (tjDecompressor) {
            tjDestroy(tjDecompressor);
        }

        return 1;
    }

    // Normal cleanup.
    if (jpegOutputBuffer) {
        tjFree(jpegOutputBuffer);
    }
    if (kernelStart) {
        cudaEventDestroy(kernelStart);
    }
    if (kernelStop) {
        cudaEventDestroy(kernelStop);
    }
    if (dInput) {
        cudaFree(dInput);
    }
    if (dTemp) {
        cudaFree(dTemp);
    }
    if (dOutput) {
        cudaFree(dOutput);
    }
    if (tjCompressor) {
        tjDestroy(tjCompressor);
    }
    if (tjDecompressor) {
        tjDestroy(tjDecompressor);
    }

    return 0;
}
