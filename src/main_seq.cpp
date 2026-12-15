#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <ratio>
#include <vector>

using std::chrono::duration;
using std::chrono::high_resolution_clock;

int** allocMatrix(int rows, int cols) {
    int** m = new int*[rows];
    for (int i = 0; i < rows; i++) {
        m[i] = new int[cols];
    }
    return m;
}

void freeMatrix(int** m, int rows) {
    for (int i = 0; i < rows; i++) {
        delete[] m[i];
    }
    delete[] m;
}

int main(int argc, char* argv[]) {
    std::ifstream fileIn(argv[1]);
    if (!fileIn) {
        std::cerr << "cannot open " << argv[1] << '\n';
        return 1;
    }

    int n, m;
    fileIn >> n >> m;

    int** mat = allocMatrix(n, m);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            fileIn >> mat[i][j];
        }
    }

    int k;
    fileIn >> k;

    int kernel[3][3];

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            fileIn >> kernel[i][j];
        }
    }

    fileIn.close();

    std::vector<int> prev(mat[0], mat[0] + m);
    std::vector<int> current(m);
    std::vector<int> last(mat[n - 1], mat[n - 1] + m);

    auto startTimeCompute = high_resolution_clock::now();

    for (int i = 0; i < n; i++) {
        std::copy(mat[i], mat[i] + m, current.begin());

        const int* below = (i + 1 < n) ? mat[i + 1] : last.data();

        for (int j = 0; j < m; j++) {
            int sum = 0;

            for (int kj = 0; kj < 3; kj++) {
                int c = j + kj - 1;
                if (c < 0) {
                    c = 0;
                } else if (c >= m) {
                    c = m - 1;
                }
                sum += prev[c] * kernel[0][kj];
                sum += current[c] * kernel[1][kj];
                sum += below[c] * kernel[2][kj];
            }

            mat[i][j] = sum;
        }

        std::swap(prev, current);
    }

    auto endTimeCompute = high_resolution_clock::now();

    std::ofstream fileOut(argv[2]);
    for (int i = 0; i < n; i++, fileOut << '\n') {
        for (int j = 0; j < m; j++) {
            fileOut << mat[i][j] << ' ';
        }
    }
    fileOut.close();

    duration<double, std::milli> computeMs = endTimeCompute - startTimeCompute;

    std::cout << computeMs.count() << '\n';

    freeMatrix(mat, n);

    return 0;
}
