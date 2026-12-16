#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <ratio>

using std::chrono::duration;
using std::chrono::high_resolution_clock;

const int threadsPerBand = 1024;

__constant__ int gpuFilter[3][3];

__global__ void saveBorders(const int* matrix, int* aboveRows, int* currentRows, int* belowRows,
                            int rows, int cols, int bands) {
    int band = blockIdx.x;
    int firstRow = band * rows / bands;
    int lastRow = (band + 1) * rows / bands - 1;
    int aboveRow = max(firstRow - 1, 0);
    int belowRow = min(lastRow + 1, rows - 1);

    for (int col = threadIdx.x; col < cols; col += threadsPerBand) {
        aboveRows[band * cols + col] = matrix[aboveRow * cols + col];
        currentRows[band * cols + col] = matrix[firstRow * cols + col];
        belowRows[band * cols + col] = matrix[belowRow * cols + col];
    }
}

__global__ void applyFilter(int* matrix, int* aboveRows, int* currentRows, int* nextRows, const int* belowRows,
                            int rows, int cols, int bands) {
    int band = blockIdx.x;
    int firstRow = band * rows / bands;
    int lastRow = (band + 1) * rows / bands - 1;

    int* above = aboveRows + band * cols;
    int* current = currentRows + band * cols;
    int* next = nextRows + band * cols;

    for (int row = firstRow; row <= lastRow; row++) {
        const int* below = (row < lastRow) ? matrix + (row + 1) * cols : belowRows + band * cols;

        for (int col = threadIdx.x; col < cols; col += threadsPerBand) {
            int sum = 0;

            for (int filterCol = 0; filterCol < 3; filterCol++) {
                int neighbor = min(max(col + filterCol - 1, 0), cols - 1);
                sum += above[neighbor] * gpuFilter[0][filterCol];
                sum += current[neighbor] * gpuFilter[1][filterCol];
                sum += below[neighbor] * gpuFilter[2][filterCol];
            }

            next[col] = below[col];
            matrix[row * cols + col] = sum;
        }

        __syncthreads();

        int* oldAbove = above;
        above = current;
        current = next;
        next = oldAbove;
    }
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

    int bands = std::atoi(argv[3]);
    bands = std::min(bands, rows);

    size_t matrixBytes = sizeof(int) * rows * cols;
    size_t savedBytes = sizeof(int) * bands * cols;

    int* gpuMatrix;
    int* gpuAbove;
    int* gpuCurrent;
    int* gpuNext;
    int* gpuBelow;

    cudaMalloc(&gpuMatrix, matrixBytes);
    cudaMalloc(&gpuAbove, savedBytes);
    cudaMalloc(&gpuCurrent, savedBytes);
    cudaMalloc(&gpuNext, savedBytes);
    cudaMalloc(&gpuBelow, savedBytes);

    cudaMemcpy(gpuMatrix, matrix, matrixBytes, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(gpuFilter, filter, sizeof(filter));

    auto startTimeCompute = high_resolution_clock::now();

    saveBorders<<<bands, threadsPerBand>>>(gpuMatrix, gpuAbove, gpuCurrent, gpuBelow, rows, cols, bands);
    applyFilter<<<bands, threadsPerBand>>>(gpuMatrix, gpuAbove, gpuCurrent, gpuNext, gpuBelow, rows, cols, bands);

    cudaDeviceSynchronize();

    auto endTimeCompute = high_resolution_clock::now();

    cudaMemcpy(matrix, gpuMatrix, matrixBytes, cudaMemcpyDeviceToHost);

    cudaFree(gpuMatrix);
    cudaFree(gpuAbove);
    cudaFree(gpuCurrent);
    cudaFree(gpuNext);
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
