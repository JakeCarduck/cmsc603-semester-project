#!/bin/bash
#SBATCH --job-name Slurm_GB_Naive_1GPU
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --mem 1G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output gb_naive_1gpu.log

module load cuda
nvcc -O3 -std=c++17 -arch=sm_89 ../GaussianBlurParallel.cu -o ../GaussianBlurParallel -I../TurboJPEG/usr/include -L../TurboJPEG/usr/lib/x86_64-linux-gnu -lturbojpeg
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(realpath ../TurboJPEG/usr/lib/x86_64-linux-gnu)

# Ensure all directories are empty
rm -rf OutputImages
for dir in "SmallDataset" "MediumDataset" "LargeDataset"; do
    mkdir -p "../OutputImages/${dir}"
done

echo "===== Running CUDA Gaussian Blur Naive Implementation with 1 GPU (Second) ====="

echo "== Small Dataset =="
for p in 8 16 24 32; do
    for i in 1 2 3; do
        ../GaussianBlurParallel ../InputImages/SmallDataset ../OutputImages/SmallDataset ../SerialOutputImages/SmallDataset $p
    done
done

echo "== Medium Dataset =="
for p in 8 16 24 32; do
    for i in 1 2 3; do
        ../GaussianBlurParallel ../InputImages/MediumDataset ../OutputImages/MediumDataset ../SerialOutputImages/MediumDataset $p
    done
done

echo "== Large Dataset =="
for p in 8 16 24 32; do
    for i in 1 2 3; do
        ../GaussianBlurParallel ../InputImages/LargeDataset ../OutputImages/LargeDataset ../SerialOutputImages/LargeDataset $p
    done
done