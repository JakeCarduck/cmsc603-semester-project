// TODO: Details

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

using namespace std;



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
tuple<vector<const unsigned char*>, vector<size_t>> getImgAll(vector<string> filepaths) {
    int numImgs = filepaths.size();
    // initialize vectors
    vector<vector<unsigned char>> fileBuffers(numImgs); // vector containing vectors containing raw bytes of images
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
tuple<vector<const unsigned char*>, vector<size_t>> getImgBatch(int batchSize, vector<const unsigned char*> fileStarts, vector<size_t> fileSizes, int startImg = 0) {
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

/* TODO
 *
*/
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
                g += pixel[0] * weight;
                b += pixel[0] * weight;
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
                int pixelNumber = reflectPixel(y + k, HEIGHT);
                uint8_t* pixel = rowStart + (pixelNumber * STRIDE);
                float weight = weights[k + BLUR_RADIUS];
                // apply weight to the pixel's RGB values
                r += pixel[0] * weight;
                g += pixel[0] * weight;
                b += pixel[0] * weight;
            }

            uint8_t* outPixel = outputStart + (x * CHANNELS);
            outPixel[0] = static_cast<uint8_t>(round(r));
            outPixel[1] = static_cast<uint8_t>(round(g));
            outPixel[2] = static_cast<uint8_t>(round(b));
        }
    }

    return;
}



int main(int argc, char *argv[])
{
    if(argc != 4)
    {    
        printf("Usage: ./GaussianBlurSerial InputImages/dataset OutputImages/dataset TestOutputImages/dataset");
        exit(0);
    }

    // Get image folder paths
    const string INPUT_IMG_FLDR = argv[1];
    const string OUTPUT_IMG_FLDR = argv[2];
    const string TESTING_IMG_FLDR = argv[3];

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
    auto[fileStarts, fileSizes] = getImgAll(filepaths);

    // Calculate Gaussian weights
    const int BLUR_STRENGTH = 2;
    const int BLUR_RADIUS = BLUR_STRENGTH * 3; // 2 * 3 = 6
    const int NUM_WEIGHTS = BLUR_RADIUS * 2 + 1; // 6 * 2 + 1 = 13
    // weights
    float w[NUM_WEIGHTS]; // weight = e^-(x^2 / 2sigma^2)
    for (int i = 0; i < NUM_WEIGHTS; i++) {
        // negative of BLUR_RADIUS used so array flows from left/bottom weight to right/top weight
        int a = -pow(-BLUR_RADIUS + i, 2);
        int b = 2 * pow(BLUR_STRENGTH, 2);
        w[i] = exp(a / b);
    }

    // prepare for decompressing images
    tjhandle tjd = tjInitDecompress();
    vector<uint8_t> decompBuffer(UNCOMPRESSED_BYTES);
    uint8_t* decompPtr = decompBuffer.data();
    vector<uint8_t> blurredImages(numImages * UNCOMPRESSED_BYTES);


    struct timespec start, end;
    // Start timer
    clock_gettime(CLOCK_MONOTONIC_RAW, &start);
    
    // program
    for (int i = 0; i < numImages; i++) {
        // get location in output image buffer
        uint8_t* output = blurredImages.data() + (i * UNCOMPRESSED_BYTES);
        // decompress the jpg image
        tjDecompress2(tjd, fileStarts[i], fileSizes[i], decompPtr, WIDTH, STRIDE, HEIGHT, TJPF_RGBX, TJFLAG_FASTDCT);
        // perform Gaussian blur on the image (store in output)
        GaussianBlur(decompPtr, output, w, BLUR_RADIUS, WIDTH, HEIGHT, CHANNELS);
    }

    // Stop timer
    clock_gettime(CLOCK_MONOTONIC_RAW, &end);

    
    // compress the blurred images into jpegs and save them to OutputImages folder
    tjhandle tjc = tjInitDecompress();
    unsigned char *destBuf = NULL; // NULL lets TurboJPEG allocate the output buffer
    unsigned long destSize = 0;
    int quality = 80; // 1 = worst, 100 = best

    for (int i = 0; i < numImages; i++) {
        // get location in output image buffer
        //uint8_t* output = blurredImages.data() + (i * UNCOMPRESSED_BYTES);
        // compress the jpg image
        tjCompress2(tjc, decompPtr, WIDTH, STRIDE, HEIGHT, TJPF_RGBX, &destBuf, &destSize, TJSAMP_420, TJFLAG_FASTDCT);
    }



    // clean up
    tjDestroy(tjd);
    tjDestroy(tjc);


    // Compute the confusion matrix
    //int* confusionMatrix = computeConfusionMatrix(predictions, test);
    // Calculate the accuracy
    //float accuracy = computeAccuracy(confusionMatrix, test);

    uint64_t time_difference = (1000000000L * (end.tv_sec - start.tv_sec) + end.tv_nsec - start.tv_nsec) / 1e6;

    //printf("The %i-NN classifier for %lu test instances and %lu train instances required %llu ms CPU time for OpenMP. Accuracy was %.2f\%\n", k, test->num_instances(), train->num_instances(), (long long unsigned int) time_difference, accuracy);
}