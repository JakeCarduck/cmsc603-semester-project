#!/bin/bash
#SBATCH --job-name Slurm_GB_VariableBlock_1GPU
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --mem 1G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output gb_variableblock_1gpu.log

module load cuda

# Ensure all directories are empty
for dir in "SmallDataset" "MediumDataset" "LargeDataset"; do
    rm -rf "../OutputImages/${dir:?}/"*
    mkdir -p "../OutputImages/${dir}"
done

echo "===== Running CUDA Gaussian Blur Variable Block Implementation with 1 GPU (Fourth) ====="

echo "== Small Dataset =="
for p in 8 16 24 32; do
    for i in 1 2 3; do
        ../GaussianBlurParallelVariableBlock ../InputImages/SmallDataset ../OutputImages/SmallDataset ../SerialOutputImages/SmallDataset $p
    done
done

echo "== Medium Dataset =="
for p in 8 16 24 32; do
    for i in 1 2 3; do
        ../GaussianBlurParallelVariableBlock ../InputImages/MediumDataset ../OutputImages/MediumDataset ../SerialOutputImages/MediumDataset $p
    done
done

echo "== Large Dataset =="
for p in 8 16 24 32; do
    for i in 1 2 3; do
        ../GaussianBlurParallelVariableBlock ../InputImages/LargeDataset ../OutputImages/LargeDataset ../SerialOutputImages/LargeDataset $p
    done
done