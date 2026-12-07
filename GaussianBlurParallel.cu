// A naive CUDA implementation of Gaussian Blur.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <bits/stdc++.h>
#include <math.h>
#include <sys/stat.h>
#include <filesystem>
#include <vector>
#include <tuple>
#include <fstream>
#include <turbojpeg.h>
#include <time.h>

using namespace std;

//cuda error handler helper
void checkCuda(cudaError_t error) {
    if (error != cudaSuccess) {
        fprintf(
            stderr,
            "CUDA error: %s\n",
            cudaGetErrorString(error)
        );

        exit(EXIT_FAILURE);
    }
}

// CPU wall-clock time, in milliseconds.
double getTimeMs() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1000000.0;
}

// One reusable set of events for the synchronous default stream.
struct BatchEvents {
    cudaEvent_t start;
    cudaEvent_t h2dEnd;
    cudaEvent_t kernelEnd;
    cudaEvent_t d2hEnd;
};

void collectTimings(const BatchEvents& e, double& h2d_ms,
                    double& kernel_ms, double& d2h_ms) {
    float elapsed;
    checkCuda(cudaEventElapsedTime(&elapsed, e.start, e.h2dEnd));
    h2d_ms += elapsed;
    checkCuda(cudaEventElapsedTime(&elapsed, e.h2dEnd, e.kernelEnd));
    kernel_ms += elapsed;
    checkCuda(cudaEventElapsedTime(&elapsed, e.kernelEnd, e.d2hEnd));
    d2h_ms += elapsed;
}

/* Gets the filepaths for all of the images/files in a folder.
 * @param folderPath The path to the folder containing the files.
 * @return A vector containing all of the filepaths.
*/
vector<string> getJpgPaths(const string& folderPath) {
    vector<string> filepaths;
    for (const auto& img : filesystem::directory_iterator(folderPath)) {
        filepaths.push_back(img.path().string());
    }
    sort(filepaths.begin(), filepaths.end()); // ensure consistent order
    return filepaths;
}

/* Counts the number of files/images in a folder.
 * @param filepaths The filepaths for all files in a folder.
 * @return The number of files in the folder.
*/
int getNumImages(vector<string> filepaths) {
    /* Old implementation; getJpgPaths offers a better method
    int numImages = 0;
    for (const auto& image : std::filesystem::directory_iterator(folderPath)) {
        if (image.is_regular_file()) {
            numImages++;
        }
    }
    */
    return filepaths.size();
}

/* Determines the image batch size. If the number of images remaining is
 * lower than the default batch size (16), it uses the number of images
 * remaining instead.
 * @param numImages The number of images remaining to be processed.
 * @return The number of images for the next batch.
*/
int getBatchSize(int numImages) {
    const int DEFAULT_BATCH_SIZE = 16;
    int batchImages = DEFAULT_BATCH_SIZE;
    if (DEFAULT_BATCH_SIZE > numImages) {
        batchImages = numImages;
    }
    return batchImages;
}

/* Read and save a file's raw bytes.
 * @param filepath The path to the file.
 * @return A vector containing the bytes in the file.
*/
vector<unsigned char> readFileBytes(const string& filepath) {
    // open file in raw binary mode and go to the end
    ifstream file(filepath, ios::binary | ios::ate);
    // get cursor location, equivalent to file size since it's at the EOF
    streamsize streamSize = file.tellg();
    // move cursor to beginning of file
    file.seekg(0, ios::beg);
    // read and save entire file ("streamSize" number bytes) into buffer
    vector<unsigned char> buffer(streamSize);
    file.read(reinterpret_cast<char*>(buffer.data()), streamSize);
    return buffer;
}

/* Get a pointer for the start and the raw byte size of each image provided.
 * @param filepaths A vector containing all of the filepaths in the original folder.
 * @return A tuple containing the pointers to the start and raw byte sizes of all of the images.
*/
tuple<vector<const unsigned char*>, vector<size_t>> 
getImgAll(vector<string> filepaths, vector<vector<unsigned char>>& fileBuffers) {
    
    int numImgs = filepaths.size();
    // initialize vectors

    //This has a nicer lifetime if it's declared in main and passed as a reference parameter.
    //vector<vector<unsigned char>> fileBuffers(numImgs); // vector containing vectors containing raw bytes of images
    vector<const unsigned char*> fileStarts(numImgs); // vector containing pointers to the start of images in fileBuffers
    vector<size_t> fileSizes(numImgs); // vector containing the raw bytes of each image in fileBuffers

    for (int i = 0; i < numImgs; i++) {
        // read image and store it
        fileBuffers[i] = readFileBytes(filepaths[i]);
        // store pointers to start of images and their sizes
        fileStarts[i] = fileBuffers[i].data();
        fileSizes[i] = fileBuffers[i].size();
    }

    tuple<vector<const unsigned char*>, vector<size_t>> returnValues(fileStarts, fileSizes);
    return returnValues;
}

/* Get a pointer for the start and the raw byte size of a batch of images.
 * @param batchSize The number of images in the batch.
 * @param fileStarts A vector containing all of the pointers to the start of each file/image.
 * @param fileSizes A vector containing all of the sizes of the files/images.
 * @param startImg The image the batch starts from (0 means the first image).
 * @return A tuple containing the pointers to the start and raw byte sizes of the batch of images.
*/
tuple<vector<const unsigned char*>, vector<size_t>> 
getImgBatch(int batchSize, vector<const unsigned char*>& fileStarts, vector<size_t>& fileSizes, int startImg = 0) {
    // initialize vectors
    vector<const unsigned char*> batchFileStarts(batchSize); // vector containing pointers to the start of images in the batch
    vector<size_t> batchFileSizes(batchSize); // vector containing the raw bytes of each image in the batch
    
    // copy batch's pointers
    for (int i = 0; i < batchSize; i++) {
        int imgIndex = startImg + i;
        batchFileStarts[i] = fileStarts[imgIndex];
        batchFileSizes[i] = fileSizes[imgIndex];
    }

    tuple<vector<const unsigned char*>, vector<size_t>> returnValues(batchFileStarts, batchFileSizes);
    return returnValues;
}

/* Reflects kernel if neighboring pixels fall outside the image; doesn't repeat the edge pixel. Mimics OpenCV2.
 * @param index The index of the pixel.
 * @param size The size of the image dimension (width or height).
 * @return The index of the reflected pixel.
*/


__host__ __device__
int reflectPixel(int index, int size) {
    if (size <= 1){ 
        return 0;
    }
    while (index < 0 || index >= size) { // outside of image
        if (index < 0) { // reflect to opposite side
            index = -index;
        }
        if (index >= size) {
            index = 2 * size - index - 2;
        }
    }

    return index;
}

__global__ void GaussianBlurHorizontal(
    const uint8_t* images,
    uint8_t* temp,
    const float* weights,
    const int BLUR_RADIUS,
    const int WIDTH,
    const int HEIGHT,
    const int CHANNELS
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Ensure thread corresponds to a valid pixel
    if (x >= WIDTH || y >= HEIGHT)
        return;

    const int STRIDE = WIDTH * CHANNELS;

    const uint8_t* rowStart = images + (y * STRIDE);

    float r = 0, g = 0, b = 0;

    for (int k = -BLUR_RADIUS; k <= BLUR_RADIUS; k++) {

        int pixelNumber = reflectPixel(x + k, WIDTH);

        const uint8_t* pixel =
            rowStart + (pixelNumber * CHANNELS);

        float weight = weights[k + BLUR_RADIUS];

        r += pixel[0] * weight;
        g += pixel[1] * weight;
        b += pixel[2] * weight;
    }

    uint8_t* outPixel =
        temp + (y * STRIDE) + (x * CHANNELS);

    outPixel[0] = static_cast<uint8_t>(roundf(r));
    outPixel[1] = static_cast<uint8_t>(roundf(g));
    outPixel[2] = static_cast<uint8_t>(roundf(b));

    if (CHANNELS == 4)
        outPixel[3] = 0;
}

__global__ void GaussianBlurVertical(
    const uint8_t* temp,
    uint8_t* output,
    const float* weights,
    const int BLUR_RADIUS,
    const int WIDTH,
    const int HEIGHT,
    const int CHANNELS
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= WIDTH || y >= HEIGHT)
        return;

    const int STRIDE = WIDTH * CHANNELS;

    float r = 0, g = 0, b = 0;

    for (int k = -BLUR_RADIUS; k <= BLUR_RADIUS; k++) {

        int neighborY = reflectPixel(y + k, HEIGHT);

        const uint8_t* pixel =
            temp + (neighborY * STRIDE)
                 + (x * CHANNELS);

        float weight = weights[k + BLUR_RADIUS];

        r += pixel[0] * weight;
        g += pixel[1] * weight;
        b += pixel[2] * weight;
    }

    uint8_t* outPixel =
        output + (y * STRIDE) + (x * CHANNELS);

    outPixel[0] = static_cast<uint8_t>(roundf(r));
    outPixel[1] = static_cast<uint8_t>(roundf(g));
    outPixel[2] = static_cast<uint8_t>(roundf(b));

    if (CHANNELS == 4)
        outPixel[3] = 0;
}

/* we don't need it
void GaussianBlur(uint8_t* images, uint8_t* output, float* weights, const int BLUR_RADIUS, const int WIDTH, const int HEIGHT, const int CHANNELS) {
    const int STRIDE = WIDTH * CHANNELS;
    // create a temporary array for storing results of horizontal pass (same size as images/output)
    vector<uint8_t> temp(WIDTH * HEIGHT * CHANNELS);
    uint8_t* tempPtr = temp.data();
    
    // Horizontal pass
    for (int y = 0; y < HEIGHT; y++) {
        // get correct row in the image and temp output arrays
        uint8_t* rowStart = images + (y * STRIDE);
        uint8_t* tempStart = tempPtr + (y * STRIDE);
        // iterate through each row
        for (int x = 0; x < WIDTH; x++) {
            float r = 0, g = 0, b = 0; // initialize RGB totals
            for (int k = -BLUR_RADIUS; k <= BLUR_RADIUS; k++) { // look at neighboring pixels
                int pixelNumber = reflectPixel(x + k, WIDTH);
                uint8_t* pixel = rowStart + (pixelNumber * CHANNELS);
                float weight = weights[k + BLUR_RADIUS];
                // apply weight to the pixel's RGB values
                r += pixel[0] * weight;
                g += pixel[1] * weight;
                b += pixel[2] * weight;
            }

            uint8_t* outPixel = tempStart + (x * CHANNELS);
            outPixel[0] = static_cast<uint8_t>(round(r));
            outPixel[1] = static_cast<uint8_t>(round(g));
            outPixel[2] = static_cast<uint8_t>(round(b));
        }
    }

    // Vertical Pass
    for (int y = 0; y < HEIGHT; y++) {

        // get correct row in the image and temp output arrays
        uint8_t* rowStart = images + (y * STRIDE);
        uint8_t* outputStart = output + (y * STRIDE);

        // iterate through each row
        for (int x = 0; x < WIDTH; x++) {

            float r = 0, g = 0, b = 0; // initialize RGB totals

            for (int k = -BLUR_RADIUS; k <= BLUR_RADIUS; k++) { // look at neighboring pixels

                int neighborY = reflectPixel(y + k, HEIGHT);

                uint8_t* pixel = tempPtr + (neighborY * STRIDE) + (x * CHANNELS);

                float weight = weights[k + BLUR_RADIUS];

                // apply weight to the pixel's RGB values
                r += pixel[0] * weight;
                g += pixel[1] * weight;
                b += pixel[2] * weight;

            }

            uint8_t* outPixel = outputStart + (x * CHANNELS);
            outPixel[0] = static_cast<uint8_t>(round(r));
            outPixel[1] = static_cast<uint8_t>(round(g));
            outPixel[2] = static_cast<uint8_t>(round(b));
        }
    }

    return;
}
*/

//Updated for cuda implementation
void GaussianBlur(uint8_t* images, uint8_t* output, float* weights, const int BLUR_RADIUS, const int WIDTH, const int HEIGHT, const int CHANNELS, const int BLOCKDIM,
                  const BatchEvents& timing, double& h2d_ms,
                  double& kernel_ms, double& d2h_ms){
    //declare important constants
    const size_t IMAGE_BYTES = static_cast<size_t>(WIDTH) * HEIGHT * CHANNELS;

    const size_t WEIGHT_BYTES = (2 * BLUR_RADIUS + 1) * sizeof(float);

    // device pointers
    uint8_t* d_images;
    uint8_t* d_temp;
    uint8_t* d_output;
    float* d_weights;

    //allocate GPU memory
    checkCuda(cudaMalloc(&d_images, IMAGE_BYTES));
    checkCuda(cudaMalloc(&d_temp, IMAGE_BYTES));
    checkCuda(cudaMalloc(&d_output, IMAGE_BYTES));
    checkCuda(cudaMalloc(&d_weights, WEIGHT_BYTES));
    
    //block and grid dims
    dim3 block (BLOCKDIM,BLOCKDIM);

    dim3 grid((WIDTH + block.x - 1) / block.x,  (HEIGHT + block.y - 1) / block.y);

    // Time both the image and weight transfers on the default stream.
    checkCuda(cudaEventRecord(timing.start, 0));
    checkCuda(cudaMemcpy(d_images,images,IMAGE_BYTES,cudaMemcpyHostToDevice));
    checkCuda(cudaMemcpy(d_weights,weights,WEIGHT_BYTES,cudaMemcpyHostToDevice));
    checkCuda(cudaEventRecord(timing.h2dEnd, 0));

    //horizontal convo
    GaussianBlurHorizontal<<<grid, block>>>(d_images, d_temp, d_weights, BLUR_RADIUS, WIDTH, HEIGHT, CHANNELS);

    //erm did that work?
    checkCuda(cudaGetLastError());

    //Vertical Convo
    GaussianBlurVertical<<<grid, block>>>(d_temp, d_output, d_weights, BLUR_RADIUS, WIDTH, HEIGHT, CHANNELS);

    //Double check that too
    checkCuda(cudaGetLastError());

    checkCuda(cudaEventRecord(timing.kernelEnd, 0));

    //transfer memory back to CPU
    checkCuda(cudaMemcpy(output, d_output, IMAGE_BYTES, cudaMemcpyDeviceToHost));
    checkCuda(cudaEventRecord(timing.d2hEnd, 0));

    // Wait for the final timing event before reading or reusing the events.
    checkCuda(cudaEventSynchronize(timing.d2hEnd));
    collectTimings(timing, h2d_ms, kernel_ms, d2h_ms);

    // Release GPU memory
    checkCuda(cudaFree(d_images));
    checkCuda(cudaFree(d_temp));
    checkCuda(cudaFree(d_output));
    checkCuda(cudaFree(d_weights));
}


int main(int argc, char *argv[])
{
    if(argc != 4)
    {    
        printf("Usage: ./GaussianBlurParallel InputImages/dataset OutputImages/dataset blockDim");
        exit(0);
    }

    // Get image folder paths
    const string INPUT_IMG_FLDR = argv[1];
    const string OUTPUT_IMG_FLDR = argv[2];

    // Get blockDim
    const int blockDim = stoi(argv[3]);

    const double totalStart = getTimeMs();
    double decode_ms = 0.0;
    double encode_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double kernel_ms = 0.0;

    // all images have 1024x1024, RGB
    const int WIDTH = 1024;
    const int HEIGHT = 1024;
    const int CHANNELS = 4; // RGB + X, where X is a dummy padding byte to achieve multiple of 4 for coalesce
    const int STRIDE = WIDTH * CHANNELS;
    const size_t UNCOMPRESSED_BYTES = WIDTH * HEIGHT * CHANNELS; // ~3 mb per image

    // Get input image filepaths
    vector<string> filepaths = getJpgPaths(INPUT_IMG_FLDR);

    // Ensure proper batch size; if number of images in input folder smaller than batchSize, use smaller number
    int numImages = getNumImages(filepaths);
    int batchSize = getBatchSize(numImages);

    // get all images' info
    // declare fileBuffer vector in main to retain ownership
    vector<vector<unsigned char>> fileBuffers(numImages);

    auto [fileStarts, fileSizes] = getImgAll(filepaths,fileBuffers);


    // Calculate Gaussian weights
    const int BLUR_STRENGTH = 4;
    const int BLUR_RADIUS = BLUR_STRENGTH * 3; // 4 * 3 = 12
    const int NUM_WEIGHTS = BLUR_RADIUS * 2 + 1; // 12 * 2 + 1 = 25
    // weights
    float w[NUM_WEIGHTS]; // weight = e^-(x^2 / 2sigma^2)
    float sum = 0.0f;
    for (int i = 0; i < NUM_WEIGHTS; i++) {
        float x = i - BLUR_RADIUS;

        w[i] = expf(-(x * x) / (2.0f * BLUR_STRENGTH * BLUR_STRENGTH));

        sum += w[i];
    }
        // negative of BLUR_RADIUS used so array flows from left/bottom weight to right/top weight
    for (int i = 0; i < NUM_WEIGHTS; i++) {
        w[i] /= sum;
    }

    // prepare for decompressing images
    tjhandle tjd = tjInitDecompress();
    vector<uint8_t> decompBuffer(UNCOMPRESSED_BYTES);
    uint8_t* decompPtr = decompBuffer.data();
    vector<uint8_t> blurredImages(numImages * UNCOMPRESSED_BYTES);


    // Include resource allocation and cleanup in processing time.
    const double processingStart = getTimeMs();

    BatchEvents events;
    checkCuda(cudaEventCreate(&events.start));
    checkCuda(cudaEventCreate(&events.h2dEnd));
    checkCuda(cudaEventCreate(&events.kernelEnd));
    checkCuda(cudaEventCreate(&events.d2hEnd));
    
    // program
    for (int i = 0; i < numImages; i++) {
        // get location in output image buffer
        uint8_t* output = blurredImages.data() + (i * UNCOMPRESSED_BYTES);
        // decompress the jpg image
        double decodeStart = getTimeMs();
        tjDecompress2(tjd, fileStarts[i], fileSizes[i], decompPtr, WIDTH, STRIDE, HEIGHT, TJPF_RGBX, TJFLAG_FASTDCT);
        decode_ms += getTimeMs() - decodeStart;

        // perform Gaussian blur on the image (store in output)
        GaussianBlur(decompPtr, output, w, BLUR_RADIUS, WIDTH, HEIGHT,
                     CHANNELS, blockDim, events, h2d_ms, kernel_ms, d2h_ms);
    }

    checkCuda(cudaEventDestroy(events.start));
    checkCuda(cudaEventDestroy(events.h2dEnd));
    checkCuda(cudaEventDestroy(events.kernelEnd));
    checkCuda(cudaEventDestroy(events.d2hEnd));

    // Stop timer
    const double processing_ms = getTimeMs() - processingStart;

    // Create output directory if it doesn't exist
    filesystem::create_directories(OUTPUT_IMG_FLDR);

    
    // compress the blurred images into jpegs and save them to OutputImages folder
    tjhandle tjc = tjInitCompress();
    unsigned char* destBuf = nullptr; // NULL lets TurboJPEG allocate the output buffer
    unsigned long destSize = 0;
    int quality = 80; // 1 = worst, 100 = best

    if (!tjc){
        fprintf(stderr, "Failed to initalize JPEG compressor\n");
        return 1;
    }

    for (int i = 0; i < numImages; i++) {
        // get location in output image buffer
        uint8_t* output = blurredImages.data() + (i * UNCOMPRESSED_BYTES);
        // compress the jpg image
        double encodeStart = getTimeMs();
        int result = tjCompress2(tjc, output, WIDTH, STRIDE, HEIGHT,
                                 TJPF_RGBX, &destBuf, &destSize,
                                 TJSAMP_420, quality, TJFLAG_FASTDCT);
        encode_ms += getTimeMs() - encodeStart;

        if (result != 0) {
            fprintf(stderr, "compression failed for image %d\n", i);
        tjFree(destBuf);
        tjDestroy(tjc);
        tjDestroy(tjd);
        return 1;
        }
        //create output filepath
        filesystem::path outputPath = filesystem::path(OUTPUT_IMG_FLDR) / filesystem::path(filepaths[i]).filename();
        
        // write jpeg bytes to disk
        ofstream outputFile(outputPath, ios::binary);

        outputFile.write(reinterpret_cast<const char*> (destBuf),destSize);

        if (!outputFile) {
            fprintf(stderr, "failed to write image %d\n", i);
            tjFree(destBuf);
            tjDestroy(tjc);
            tjDestroy(tjd);
            return 1;

        }


    }
    // Clean up JPEG resources exactly once.
    tjFree(destBuf);
    tjDestroy(tjc);
    tjDestroy(tjd);

    const double total_ms = getTimeMs() - totalStart;
    const double non_kernel_ms = decode_ms + encode_ms + h2d_ms + d2h_ms;

    printf(

        "Block dimension arg:    %d\n"
        "Threads per block:      %d\n"
        "Total runtime:          %10.3f ms\n"
        "Non-kernel execution:   %10.3f ms\n"
        "Kernel execution:       %10.3f ms\n"
        "\n",
        blockDim,
        blockDim * blockDim,
        total_ms,
        non_kernel_ms,
        kernel_ms
    );

    return 0;
}