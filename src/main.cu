#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <ratio>
#include <utility>

using std::chrono::duration;
using std::chrono::high_resolution_clock;

__constant__ int gpuFilter[3][3];

__global__ void saveBorders(const int* matrix, int* aboveRows, int* belowRows, int rows, int cols, int bandSize) {
    int band = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col >= cols) {
        return;
    }

    int firstRow = band * bandSize;
    int lastRow = min(firstRow + bandSize, rows) - 1;
    int aboveRow = max(firstRow - 1, 0);
    int belowRow = min(lastRow + 1, rows - 1);

    aboveRows[band * cols + col] = matrix[aboveRow * cols + col];
    belowRows[band * cols + col] = matrix[belowRow * cols + col];
}

__global__ void saveCurrent(const int* matrix, int* currentRows, int rows, int cols, int bandSize, int step) {
    int band = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = band * bandSize + step;

    if (col >= cols || row >= rows) {
        return;
    }

    currentRows[band * cols + col] = matrix[row * cols + col];
}

__global__ void applyFilter(int* matrix, const int* aboveRows, const int* currentRows, const int* belowRows,
                            int rows, int cols, int bandSize, int step) {
    int band = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = band * bandSize + step;

    if (col >= cols || row >= rows) {
        return;
    }

    int lastRow = min((band + 1) * bandSize, rows) - 1;

    const int* above = aboveRows + band * cols;
    const int* current = currentRows + band * cols;
    const int* below = (row < lastRow) ? matrix + (row + 1) * cols : belowRows + band * cols;

    int sum = 0;

    for (int filterCol = 0; filterCol < 3; filterCol++) {
        int neighbor = min(max(col + filterCol - 1, 0), cols - 1);
        sum += above[neighbor] * gpuFilter[0][filterCol];
        sum += current[neighbor] * gpuFilter[1][filterCol];
        sum += below[neighbor] * gpuFilter[2][filterCol];
    }

    matrix[row * cols + col] = sum;
}

int main(int argc, char* argv[]) {
    std::ifstream fileIn(argv[1]);
    if (!fileIn) {
        std::cerr << "cannot open " << argv[1] << '\n';
        return 1;
    }

    int rows, cols;
    fileIn >> rows >> cols;

    int* matrix = new int[rows * cols];

    for (int row = 0; row < rows; row++) {
        for (int col = 0; col < cols; col++) {
            fileIn >> matrix[row * cols + col];
        }
    }

    int filterSize;
    fileIn >> filterSize;

    int filter[3][3];

    for (int filterRow = 0; filterRow < 3; filterRow++) {
        for (int filterCol = 0; filterCol < 3; filterCol++) {
            fileIn >> filter[filterRow][filterCol];
        }
    }

    fileIn.close();

    int bandSize = std::atoi(argv[3]);
    bandSize = std::min(bandSize, rows);
    int bands = (rows + bandSize - 1) / bandSize;

    size_t matrixBytes = sizeof(int) * rows * cols;
    size_t savedBytes = sizeof(int) * bands * cols;

    int* gpuMatrix;
    int* gpuAbove;
    int* gpuCurrent;
    int* gpuBelow;

    cudaMalloc(&gpuMatrix, matrixBytes);
    cudaMalloc(&gpuAbove, savedBytes);
    cudaMalloc(&gpuCurrent, savedBytes);
    cudaMalloc(&gpuBelow, savedBytes);

    cudaMemcpy(gpuMatrix, matrix, matrixBytes, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(gpuFilter, filter, sizeof(filter));

    int threads = 256;
    dim3 blocks((cols + threads - 1) / threads, bands);

    auto startTimeCompute = high_resolution_clock::now();

    saveBorders<<<blocks, threads>>>(gpuMatrix, gpuAbove, gpuBelow, rows, cols, bandSize);

    for (int step = 0; step < bandSize; step++) {
        saveCurrent<<<blocks, threads>>>(gpuMatrix, gpuCurrent, rows, cols, bandSize, step);
        applyFilter<<<blocks, threads>>>(gpuMatrix, gpuAbove, gpuCurrent, gpuBelow, rows, cols, bandSize, step);
        std::swap(gpuAbove, gpuCurrent);
    }

    cudaDeviceSynchronize();

    auto endTimeCompute = high_resolution_clock::now();

    cudaMemcpy(matrix, gpuMatrix, matrixBytes, cudaMemcpyDeviceToHost);

    cudaFree(gpuMatrix);
    cudaFree(gpuAbove);
    cudaFree(gpuCurrent);
    cudaFree(gpuBelow);

    std::ofstream fileOut(argv[2]);
    for (int row = 0; row < rows; row++, fileOut << '\n') {
        for (int col = 0; col < cols; col++) {
            fileOut << matrix[row * cols + col] << ' ';
        }
    }
    fileOut.close();

    duration<double, std::milli> computeMs = endTimeCompute - startTimeCompute;

    std::cout << computeMs.count() << '\n';

    delete[] matrix;

    return 0;
}
