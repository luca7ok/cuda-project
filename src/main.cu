#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <ratio>

using std::chrono::duration;
using std::chrono::high_resolution_clock;

const int tileWidth = 256;

__constant__ int gpuFilter[3][3];

__global__ void saveBorders(const int* matrix, int* aboveRows, int* belowRows, int* leftCols, int* rightCols,
                            int rows, int cols, int bandSize) {
    int band = blockIdx.y;
    int tile = band * gridDim.x + blockIdx.x;
    int firstCol = blockIdx.x * tileWidth;
    int col = firstCol + threadIdx.x;

    int firstRow = band * bandSize;
    int lastRow = min(firstRow + bandSize, rows) - 1;
    int aboveRow = max(firstRow - 1, 0);
    int belowRow = min(lastRow + 1, rows - 1);

    if (col < cols) {
        aboveRows[band * cols + col] = matrix[aboveRow * cols + col];
        belowRows[band * cols + col] = matrix[belowRow * cols + col];
    }

    for (int row = firstRow + threadIdx.x; row <= lastRow; row += tileWidth) {
        if (firstCol > 0) {
            leftCols[tile * bandSize + row - firstRow] = matrix[row * cols + firstCol - 1];
        }
        if (firstCol + tileWidth < cols) {
            rightCols[tile * bandSize + row - firstRow] = matrix[row * cols + firstCol + tileWidth];
        }
    }
}

__global__ void applyFilter(int* matrix, const int* aboveRows, const int* belowRows, const int* leftCols,
                            const int* rightCols, int rows, int cols, int bandSize) {
    __shared__ int tileRows[3][tileWidth + 2];

    int band = blockIdx.y;
    int tile = band * gridDim.x + blockIdx.x;
    int firstCol = blockIdx.x * tileWidth;
    int col = firstCol + threadIdx.x;

    int firstRow = band * bandSize;
    int lastRow = min(firstRow + bandSize, rows) - 1;

    bool inside = col < cols;
    bool loadsLeft = threadIdx.x == 0 && firstCol > 0;
    bool loadsRight = threadIdx.x == tileWidth - 1 && firstCol + tileWidth < cols;
    int slot = threadIdx.x + 1;

    int* above = tileRows[0];
    int* current = tileRows[1];
    int* below = tileRows[2];

    if (inside) {
        above[slot] = aboveRows[band * cols + col];
        current[slot] = matrix[firstRow * cols + col];
    }
    if (loadsLeft) {
        above[0] = aboveRows[band * cols + firstCol - 1];
        current[0] = leftCols[tile * bandSize];
    }
    if (loadsRight) {
        above[tileWidth + 1] = aboveRows[band * cols + firstCol + tileWidth];
        current[tileWidth + 1] = rightCols[tile * bandSize];
    }

    for (int row = firstRow; row <= lastRow; row++) {
        if (row < lastRow) {
            int nextIndex = tile * bandSize + row + 1 - firstRow;
            if (inside) {
                below[slot] = matrix[(row + 1) * cols + col];
            }
            if (loadsLeft) {
                below[0] = leftCols[nextIndex];
            }
            if (loadsRight) {
                below[tileWidth + 1] = rightCols[nextIndex];
            }
        } else {
            if (inside) {
                below[slot] = belowRows[band * cols + col];
            }
            if (loadsLeft) {
                below[0] = belowRows[band * cols + firstCol - 1];
            }
            if (loadsRight) {
                below[tileWidth + 1] = belowRows[band * cols + firstCol + tileWidth];
            }
        }

        __syncthreads();

        if (inside) {
            int sum = 0;

            for (int filterCol = 0; filterCol < 3; filterCol++) {
                int neighbor = min(max(col + filterCol - 1, 0), cols - 1) - firstCol + 1;
                sum += above[neighbor] * gpuFilter[0][filterCol];
                sum += current[neighbor] * gpuFilter[1][filterCol];
                sum += below[neighbor] * gpuFilter[2][filterCol];
            }

            matrix[row * cols + col] = sum;
        }

        __syncthreads();

        int* oldAbove = above;
        above = current;
        current = below;
        below = oldAbove;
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

    int bandSize = std::atoi(argv[3]);
    bandSize = std::min(bandSize, rows);
    int bands = (rows + bandSize - 1) / bandSize;
    int tilesPerRow = (cols + tileWidth - 1) / tileWidth;

    size_t matrixBytes = sizeof(int) * rows * cols;
    size_t savedRowsBytes = sizeof(int) * bands * cols;
    size_t savedColsBytes = sizeof(int) * bands * tilesPerRow * bandSize;

    int* gpuMatrix;
    int* gpuAbove;
    int* gpuBelow;
    int* gpuLeft;
    int* gpuRight;

    cudaMalloc(&gpuMatrix, matrixBytes);
    cudaMalloc(&gpuAbove, savedRowsBytes);
    cudaMalloc(&gpuBelow, savedRowsBytes);
    cudaMalloc(&gpuLeft, savedColsBytes);
    cudaMalloc(&gpuRight, savedColsBytes);

    cudaMemcpy(gpuMatrix, matrix, matrixBytes, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(gpuFilter, filter, sizeof(filter));

    dim3 blocks(tilesPerRow, bands);

    auto startTimeCompute = high_resolution_clock::now();

    saveBorders<<<blocks, tileWidth>>>(gpuMatrix, gpuAbove, gpuBelow, gpuLeft, gpuRight, rows, cols, bandSize);
    applyFilter<<<blocks, tileWidth>>>(gpuMatrix, gpuAbove, gpuBelow, gpuLeft, gpuRight, rows, cols, bandSize);

    cudaDeviceSynchronize();

    auto endTimeCompute = high_resolution_clock::now();

    cudaMemcpy(matrix, gpuMatrix, matrixBytes, cudaMemcpyDeviceToHost);

    cudaFree(gpuMatrix);
    cudaFree(gpuAbove);
    cudaFree(gpuBelow);
    cudaFree(gpuLeft);
    cudaFree(gpuRight);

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
