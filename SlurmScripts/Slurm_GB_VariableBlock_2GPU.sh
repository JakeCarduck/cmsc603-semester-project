#!/bin/bash
#SBATCH --job-name Slurm_GB_VariableBlock_2GPU
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --mem 16G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --output gb_variableblock_2gpu.log

module load cuda

nvcc -O3 -std=c++17 -arch=native ../GaussianBlurParallelVariableBlock.cu -o ../GaussianBlurPVB -I../TurboJPEG/usr/include ../TurboJPEG/usr/lib/x86_64-linux-gnu/libturbojpeg.a

# Ensure all directories are empty
rm -rf ../OutputImages
for dir in "SmallDataset" "MediumDataset" "LargeDataset"; do
    mkdir -p "../OutputImages/${dir}"
done

echo "===== Running CUDA Gaussian Blur Variable Block Implementation with 2 GPUs (Fifth) ====="

echo "== Small Dataset =="
for p in 8 16 24 32; do
    for i in 1 2 3; do
        ../GaussianBlurPVB ../InputImages/SmallDataset ../OutputImages/SmallDataset ../SerialOutputImages/SmallDataset $p
    done
done

echo "== Medium Dataset =="
for p in 8 16 24 32; do
    for i in 1 2 3; do
        ../GaussianBlurPVB ../InputImages/MediumDataset ../OutputImages/MediumDataset ../SerialOutputImages/MediumDataset $p
    done
done

echo "== Large Dataset =="
for p in 8 16 24 32; do
    for i in 1 2 3; do
        ../GaussianBlurPVB ../InputImages/LargeDataset ../OutputImages/LargeDataset ../SerialOutputImages/LargeDataset $p
    done
done