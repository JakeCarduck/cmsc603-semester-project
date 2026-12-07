// A CUDA implementation of Gaussian Blur that uses tiles and shared memory.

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

//timer
double getTimeMs() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);

    return t.tv_sec * 1000.0 + t.tv_nsec / 1000000.0;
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

//wight constant memory and constant memory for other things that are only calculated once
constexpr int BLUR_STRENGTH = 4;
constexpr int BLUR_RADIUS = BLUR_STRENGTH * 3; // 4 * 3 = 12
constexpr int NUM_WEIGHTS = BLUR_RADIUS * 2 + 1; // 12 * 2 + 1 = 25

// const expressions for tile dimensions
//constexpr int H_BLOCK_X = 256;

//constexpr int V_BLOCK_X = 32;
//constexpr int V_BLOCK_Y = 8;


__constant__ float d_weights[NUM_WEIGHTS];

__global__ void GaussianBlurHorizontal(
    const uint8_t* images,
    uint8_t* temp,
    //const float* weights,
    //const int BLUR_RADIUS,
    const int WIDTH,
    const int HEIGHT,
    const int CHANNELS
) {

    //tile width declaration
    const int TILE_WIDTH = blockDim.x + 2 * BLUR_RADIUS;

    extern __shared__ uint8_t sharedTile[];

    const size_t IMAGE_BYTES =
    static_cast<size_t>(WIDTH) * HEIGHT * CHANNELS;

    const size_t imageOffset = blockIdx.z * IMAGE_BYTES;

    images += imageOffset;
    temp += imageOffset;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Ensure thread corresponds to a valid pixel
    /*if (x >= WIDTH || y >= HEIGHT)
        return;
    */
    const int STRIDE = WIDTH * CHANNELS;

    const uint8_t* rowStart = images + (y * STRIDE);

    float r = 0, g = 0, b = 0;

    int tileStartX = x - threadIdx.x;

    for (int i = threadIdx.x; i < TILE_WIDTH; i += blockDim.x) {

        int globalX = tileStartX + i - BLUR_RADIUS;
        int reflectedX = reflectPixel(globalX, WIDTH);

        const uint8_t* pixel = rowStart + reflectedX * CHANNELS;

        for (int c = 0; c < 4; c++) {
           sharedTile[i * 4 + c] = pixel[c];
        }
    }

    __syncthreads();

    if (x >= WIDTH || y >= HEIGHT)
        return;


    for (int k = -BLUR_RADIUS; k <= BLUR_RADIUS; k++) {

    int sharedX = threadIdx.x + BLUR_RADIUS + k;

    const uint8_t* pixel = sharedTile + sharedX * 4;

        float weight = d_weights[k + BLUR_RADIUS];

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
    //const float* weights,
    //const int BLUR_RADIUS,
    const int WIDTH,
    const int HEIGHT,
    const int CHANNELS
) {
    const int TILE_HEIGHT = blockDim.y + 2 * BLUR_RADIUS;

    extern __shared__ uint8_t sharedTile[];

    const int THREADS_PER_BLOCK = blockDim.x * blockDim.y;
    const int TILE_PIXELS = TILE_HEIGHT * blockDim.x;

    const size_t IMAGE_BYTES =
    static_cast<size_t>(WIDTH) * HEIGHT * CHANNELS;

    const size_t imageOffset = blockIdx.z * IMAGE_BYTES;

    temp += imageOffset;
    output += imageOffset;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int tileStartX = x - threadIdx.x;
    int tileStartY = y - threadIdx.y;


    const int STRIDE = WIDTH * CHANNELS;

    for (int i = tid; i < TILE_PIXELS; i += THREADS_PER_BLOCK) {

        int localX = i % blockDim.x;
        int localY = i / blockDim.x;

        int globalX = tileStartX + localX;
        int globalY = tileStartY + localY - BLUR_RADIUS;

        int reflectedX = reflectPixel(globalX, WIDTH);
        int reflectedY = reflectPixel(globalY, HEIGHT);

        const uint8_t* pixel =
            temp + reflectedY * STRIDE + reflectedX * CHANNELS;

        for (int c = 0; c < 4; c++) {
            sharedTile[(localY * blockDim.x + localX) * 4 + c] = pixel[c];
        }
    }
    __syncthreads();
    if (x >= WIDTH || y >= HEIGHT)
        return;
    

    float r = 0, g = 0, b = 0;

    for (int k = -BLUR_RADIUS; k <= BLUR_RADIUS; k++) {

        int sharedY = threadIdx.y + BLUR_RADIUS + k;

        const uint8_t* pixel = sharedTile + (sharedY * blockDim.x + threadIdx.x) * 4;

        float weight = d_weights[k + BLUR_RADIUS];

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

struct BatchEvents {
    cudaEvent_t start;
    cudaEvent_t h2dEnd;
    cudaEvent_t kernelEnd;
    cudaEvent_t d2hEnd;
};

void collectTimings(
    const BatchEvents& e,
    double& h2d_ms,
    double& kernel_ms,
    double& d2h_ms
) {
    float elapsed;

    checkCuda(cudaEventElapsedTime(&elapsed, e.start, e.h2dEnd));
    h2d_ms += elapsed;

    checkCuda(cudaEventElapsedTime(&elapsed, e.h2dEnd, e.kernelEnd));
    kernel_ms += elapsed;

    checkCuda(cudaEventElapsedTime(
        &elapsed, e.kernelEnd, e.d2hEnd
    ));
    d2h_ms += elapsed;
}


//Updated for cuda implementation
void GaussianBlur(uint8_t* images, uint8_t* output, uint8_t* d_images, uint8_t* d_temp, uint8_t* d_output, const int BLUR_RADIUS, const int WIDTH, 
    const int HEIGHT, const int CHANNELS, const int BLOCKDIM, const int batchSize, cudaStream_t stream, const BatchEvents& timing)
    {
    //declare important constants
    const size_t IMAGE_BYTES = static_cast<size_t>(WIDTH) * HEIGHT * CHANNELS;
    const size_t BATCH_BYTES = IMAGE_BYTES * batchSize;

    //const size_t WEIGHT_BYTES = (2 * BLUR_RADIUS + 1) * sizeof(float);


    // timer for the whole kernel
    checkCuda(cudaEventRecord(timing.start, stream));

    
    //transfer input image to the GPU. This will be done with batches later.
    checkCuda(cudaMemcpyAsync(d_images, images, BATCH_BYTES,cudaMemcpyHostToDevice, stream));

    // timer for host to device transfer
    checkCuda(cudaEventRecord(timing.h2dEnd, stream));


    //transer the weights too
    //checkCuda(cudaMemcpy(d_weights,weights,WEIGHT_BYTES,cudaMemcpyHostToDevice));

    //block and grid dims
    const int THREADS_PER_BLOCK = BLOCKDIM * BLOCKDIM;
    dim3 hBlock(THREADS_PER_BLOCK, 1);

    dim3 hGrid(
    (WIDTH + hBlock.x - 1) / hBlock.x,HEIGHT,batchSize);

    dim3 vBlock(32, THREADS_PER_BLOCK / 32);

    dim3 vGrid((WIDTH + vBlock.x - 1) / vBlock.x,(HEIGHT + vBlock.y - 1) / vBlock.y,batchSize);

    const size_t H_SHARED_BYTES = (hBlock.x + 2 * BLUR_RADIUS) * CHANNELS;

    const size_t V_SHARED_BYTES = (vBlock.y + 2 * BLUR_RADIUS) * vBlock.x * CHANNELS;

    //horizontal convo
    GaussianBlurHorizontal<<<hGrid, hBlock, H_SHARED_BYTES, stream>>>(d_images, d_temp, WIDTH, HEIGHT, CHANNELS);

    //erm did that work?
    checkCuda(cudaGetLastError());

    //Vertical Convo
    GaussianBlurVertical<<<vGrid, vBlock, V_SHARED_BYTES, stream>>>(d_temp, d_output, WIDTH, HEIGHT, CHANNELS);

    //Double check that too
    checkCuda(cudaGetLastError());

    //how long did that take?
    checkCuda(cudaEventRecord(timing.kernelEnd, stream));

    //transfer memory back to CPU
    checkCuda(cudaMemcpyAsync(output, d_output, BATCH_BYTES, cudaMemcpyDeviceToHost, stream));


    // final time check I think
    checkCuda(cudaEventRecord(timing.d2hEnd, stream));

    // Release GPU memory
    //checkCuda(cudaFree(d_images));
    //checkCuda(cudaFree(d_temp));
    //checkCuda(cudaFree(d_output));
    //checkCuda(cudaFree(d_weights));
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
    if (blockDim != 8 && blockDim != 16 &&
        blockDim != 24 && blockDim != 32) {

        fprintf(stderr, "Block dimension must be 8, 16, 24 or 32\n");
        return 1;
    }

    // Performance timers
    const double totalStart = getTimeMs();

    double decode_ms = 0.0;
    double encode_ms = 0.0;

    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double kernel_ms = 0.0;



    // device pointers
    int numGPUs = 0;

    checkCuda(cudaGetDeviceCount(&numGPUs));

    if (numGPUs == 0) {
        fprintf(stderr, "No CUDA devices available\n");
        return 1;
    }

    constexpr int STREAMS_PER_GPU = 2;

    const int NUM_STREAMS = numGPUs * STREAMS_PER_GPU;

    printf("Using %d GPUs and %d total streams\n",numGPUs, NUM_STREAMS);

    //vector for timing the proram
    vector<BatchEvents> events(NUM_STREAMS);

    vector<cudaStream_t> streams(NUM_STREAMS);

    vector<uint8_t*> d_images(NUM_STREAMS);
    vector<uint8_t*> d_temp(NUM_STREAMS);
    vector<uint8_t*> d_output(NUM_STREAMS);

    vector<uint8_t*> h_input(NUM_STREAMS);
    vector<uint8_t*> h_output(NUM_STREAMS);
    //float* d_weights; don't need it if declared globally

    // all images have 1024x1024, RGB
    const int WIDTH = 1024;
    const int HEIGHT = 1024;
    const int CHANNELS = 4; // RGB + X, where X is a dummy padding byte to achieve multiple of 4 for coalesce
    const int STRIDE = WIDTH * CHANNELS;
    const size_t UNCOMPRESSED_BYTES = WIDTH * HEIGHT * CHANNELS; // ~3 mb per image
    const size_t WEIGHT_BYTES = (2 * BLUR_RADIUS + 1) * sizeof(float);
    const size_t IMAGE_BYTES = static_cast<size_t>(WIDTH) * HEIGHT * CHANNELS;


    // Get input image filepaths
    vector<string> filepaths = getJpgPaths(INPUT_IMG_FLDR);

    // Ensure proper batch size; if number of images in input folder smaller than batchSize, use smaller number
    int numImages = getNumImages(filepaths);
    int batchCapacity = getBatchSize(numImages);
    const size_t MAX_BATCH_BYTES = IMAGE_BYTES * batchCapacity;

    

    // get all images' info
    // declare fileBuffer vector in main to retain ownership
    vector<vector<unsigned char>> fileBuffers(numImages);

    auto [fileStarts, fileSizes] = getImgAll(filepaths,fileBuffers);


    // Calculate Gaussian weights
    //const int BLUR_STRENGTH = 2;
    //const int BLUR_RADIUS = BLUR_STRENGTH * 3; // 2 * 3 = 6
    //const int NUM_WEIGHTS = BLUR_RADIUS * 2 + 1; // 6 * 2 + 1 = 13
 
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
    //vector<uint8_t> decompBuffer(MAX_BATCH_BYTES);
    //uint8_t* decompPtr = decompBuffer.data();
    vector<uint8_t> blurredImages(numImages * UNCOMPRESSED_BYTES);

    // Start timer
    double processingStart = getTimeMs();

    //allocate GPU memory
    for (int s = 0; s < NUM_STREAMS; s++) {

        int gpuIndex = s % numGPUs;

        checkCuda(cudaSetDevice(gpuIndex));

        checkCuda(cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking));

        checkCuda(cudaEventCreate(&events[s].start));
        checkCuda(cudaEventCreate(&events[s].h2dEnd));
        checkCuda(cudaEventCreate(&events[s].kernelEnd));
        checkCuda(cudaEventCreate(&events[s].d2hEnd));

        checkCuda(cudaMalloc(&d_images[s], MAX_BATCH_BYTES));
        checkCuda(cudaMalloc(&d_temp[s], MAX_BATCH_BYTES));
        checkCuda(cudaMalloc(&d_output[s], MAX_BATCH_BYTES));

        checkCuda(cudaMallocHost(&h_input[s], MAX_BATCH_BYTES));
        checkCuda(cudaMallocHost(&h_output[s], MAX_BATCH_BYTES));
    }


    for (int g = 0; g < numGPUs; g++) {

        checkCuda(cudaSetDevice(g));

        checkCuda(cudaMemcpyToSymbol(
            d_weights, w, WEIGHT_BYTES
    ));

        checkCuda(cudaDeviceSynchronize());
    }

    //checkCuda(cudaMemcpy(d_weights, w, WEIGHT_BYTES,cudaMemcpyHostToDevice));


    int batchNumber = 0;
    
    vector<int> pendingStart(NUM_STREAMS, 0);
    vector<int> pendingCount(NUM_STREAMS, 0);

    // program
    for (int i = 0; i < numImages; i += batchCapacity) {

        int currentBatch = min(batchCapacity, numImages - i);
        int s = batchNumber % NUM_STREAMS;

        int gpuIndex = s % numGPUs;

        checkCuda(cudaSetDevice(gpuIndex));

        if (pendingCount[s] > 0) {

            checkCuda(cudaStreamSynchronize(streams[s]));

            collectTimings(events[s], h2d_ms, kernel_ms, d2h_ms);

    memcpy(
        blurredImages.data() + pendingStart[s] * IMAGE_BYTES,
        h_output[s],
        pendingCount[s] * IMAGE_BYTES
    );

    pendingCount[s] = 0;
}


    double decodeStart = getTimeMs();

    for (int j = 0; j < currentBatch; j++) {

        int imageIndex = i + j;

         uint8_t* destination =
            h_input[s] + j * IMAGE_BYTES;

        tjDecompress2(tjd, fileStarts[imageIndex], fileSizes[imageIndex], destination, WIDTH, STRIDE, HEIGHT, TJPF_RGBX, TJFLAG_FASTDCT);}

    decode_ms += getTimeMs() - decodeStart;
        
        // get location in output image buffer
        //uint8_t* output = blurredImages.data() + (i * UNCOMPRESSED_BYTES);

        // perform Gaussian blur on the image (store in output)        
        GaussianBlur(h_input[s], h_output[s], d_images[s], d_temp[s], d_output[s], BLUR_RADIUS, WIDTH, HEIGHT, CHANNELS, blockDim, currentBatch,streams[s],events[s]);
        pendingStart[s] = i;
        pendingCount[s] = currentBatch;
        batchNumber++;
    }

    for (int s = 0; s < NUM_STREAMS; s++) {

    checkCuda(cudaSetDevice(s % numGPUs));

    if (pendingCount[s] > 0) {

        checkCuda(cudaStreamSynchronize(streams[s]));

        collectTimings(events[s], h2d_ms, kernel_ms, d2h_ms);

        memcpy(
            blurredImages.data() + pendingStart[s] * IMAGE_BYTES,
            h_output[s],
            pendingCount[s] * IMAGE_BYTES
        );

        pendingCount[s] = 0;
        }
    }


        // free the memory before stopping the timer
        for (int s = 0; s < NUM_STREAMS; s++) {

            checkCuda(cudaSetDevice(s % numGPUs));

            checkCuda(cudaFree(d_images[s]));
            checkCuda(cudaFree(d_temp[s]));
            checkCuda(cudaFree(d_output[s]));

            checkCuda(cudaFreeHost(h_input[s]));
            checkCuda(cudaFreeHost(h_output[s]));

            checkCuda(cudaStreamDestroy(streams[s]));

            checkCuda(cudaEventDestroy(events[s].start));
            checkCuda(cudaEventDestroy(events[s].h2dEnd));
            checkCuda(cudaEventDestroy(events[s].kernelEnd));
            checkCuda(cudaEventDestroy(events[s].d2hEnd));
        }
    //checkCuda(cudaFree(d_weights));

    // Stop timer
    double processing_ms = getTimeMs() - processingStart;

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


    /* bro what? was this duplicated on accident?
    for (int i = 0; i < numImages; i++){

        uint8_t* output = blurredImages.data() + (i * UNCOMPRESSED_BYTES);
        // compress the blured image
        tjCompress2(tjc, output, WIDTH, STRIDE, HEIGHT, TJPF_RGBX, &destBuf, &destSize, TJSAMP_420, quality, TJFLAG_FASTDCT);
    }
    */
    for (int i = 0; i < numImages; i++) {
        // get location in output image buffer
        
        uint8_t* output = blurredImages.data() + (i * UNCOMPRESSED_BYTES);


        // compress the jpg image
        // Compress and time the JPEG encoding
        double encodeStart = getTimeMs();

        int result = tjCompress2(
    tjc, output, WIDTH, STRIDE, HEIGHT,
    TJPF_RGBX, &destBuf, &destSize,
    TJSAMP_420, quality, TJFLAG_FASTDCT
        );

        encode_ms += getTimeMs() - encodeStart;

        if (result != 0) {fprintf(stderr, "compression failed for image %d\n", i);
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
    // clean up
    //tjFree(destBuf);
    //tjDestroy(tjc);



// Clean up JPEG resources
tjFree(destBuf);
tjDestroy(tjc);
tjDestroy(tjd);

// Stop the end-to-end timer
double total_ms = getTimeMs() - totalStart;



double non_kernel_ms = decode_ms + encode_ms + h2d_ms + d2h_ms;

printf(
    "Block dimension arg:    %d\n"
    "Threads per block:      %d\n"
    "Total runtime:          %10.3f ms\n"
    //"Processing time:        %10.3f ms\n"
    "Non-kernel execution:   %10.3f ms\n"
    "Kernel execution:       %10.3f ms\n",
    blockDim,
    blockDim * blockDim,
    total_ms,
    //processing_ms,
    non_kernel_ms,
    kernel_ms
);

return 0;
}