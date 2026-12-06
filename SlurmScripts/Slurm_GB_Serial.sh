#!/bin/bash
#SBATCH --job-name Slurm_GB_Serial
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --mem 1G
#SBATCH --partition=cpu
#SBATCH --output gb_serial.log

echo "===== Running Gaussian Blur Serial Implementation (First) ====="

echo "== Small Dataset =="
for i in 1 2 3; do
    ../GaussianBlurSerial ../InputImages/SmallDataset ../SerialOutputImages/SmallDataset    
done

echo "== Medium Dataset =="
for i in 1 2 3; do
    ../GaussianBlurSerial ../InputImages/MediumDataset ../SerialOutputImages/MediumDataset
done

echo "== Large Dataset =="
for i in 1 2 3; do
    ../GaussianBlurSerial ../InputImages/LargeDataset ../SerialOutputImages/LargeDataset
done