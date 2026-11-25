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

/* TODO
 *
*/
void GaussianBlur(vector<unsigned char> images, unsigned char* output, float* weights) {
    // TODO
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
    const int CHANNELS = 3;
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
    tjhandle tj = tjInitDecompress();
    vector<unsigned char> decompBuffer(UNCOMPRESSED_BYTES);
    vector<unsigned char> blurredImages(numImages * UNCOMPRESSED_BYTES);


    struct timespec start, end;
    // Start timer
    clock_gettime(CLOCK_MONOTONIC_RAW, &start);
    
    // program
    for (int i = 0; i < numImages; i++) {
        // get location in output image buffer
        unsigned char* output = blurredImages.data() + (i * UNCOMPRESSED_BYTES);
        // decompress the jpg image
        tjDecompress2(tj, fileStarts[i], fileSizes[i], decompBuffer.data(), WIDTH, WIDTH * CHANNELS, HEIGHT, TJPF_RGB, TJFLAG_FASTDCT);
        // perform Gaussian blur on the image (store in output)
        GaussianBlur(decompBuffer, output, w);
    }

    // Stop timer
    clock_gettime(CLOCK_MONOTONIC_RAW, &end);

    
    // compress the blurred images into jpegs and save them to OutputImages folder
    // TODO

    // clean up
    tjDestroy(tj);


    // Compute the confusion matrix
    //int* confusionMatrix = computeConfusionMatrix(predictions, test);
    // Calculate the accuracy
    //float accuracy = computeAccuracy(confusionMatrix, test);

    uint64_t time_difference = (1000000000L * (end.tv_sec - start.tv_sec) + end.tv_nsec - start.tv_nsec) / 1e6;

    //printf("The %i-NN classifier for %lu test instances and %lu train instances required %llu ms CPU time for OpenMP. Accuracy was %.2f\%\n", k, test->num_instances(), train->num_instances(), (long long unsigned int) time_difference, accuracy);
}