#!/bin/bash
#SBATCH --job-name Slurm_GB_2GPU
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --mem 1G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --output gb_2gpu.log

module load cuda

# Ensure all directories are empty
for dir in "SmallDataset" "MediumDataset" "LargeDataset"; do
    rm -rf "../OutputImages/${dir:?}/"*
    mkdir -p "../OutputImages/${dir}"
done

echo "===== Running CUDA Gaussian Blur Implementation with 2 GPUs (Third) ====="

echo "== Small Dataset =="
for p in 64 128 256 512 1024; do
    for i in 1 2 3; do
        ../GaussianBlurParallel ../InputImages/SmallDataset ../OutputImages/SmallDataset ../SerialOutputImages/SmallDataset $p
    done
done

echo "== Medium Dataset =="
for p in 64 128 256 512 1024; do
    for i in 1 2 3; do
        ../GaussianBlurParallel ../InputImages/MediumDataset ../OutputImages/MediumDataset ../SerialOutputImages/MediumDataset $p
    done
done

echo "== Large Dataset =="
for p in 64 128 256 512 1024; do
    for i in 1 2 3; do
        ../GaussianBlurParallel ../InputImages/LargeDataset ../OutputImages/LargeDataset ../SerialOutputImages/LargeDataset $p
    done
done