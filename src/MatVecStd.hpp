#ifndef MAT_VEC_STD_HPP
#define MAT_VEC_STD_HPP

#include <vector>

struct MatVecStd {
    // A: rows x cols, row-major
    static void multiply(const std::vector<float>& A,
                         const std::vector<float>& x,
                         std::vector<float>& y,
                         int rows, int cols)
    {
        y.assign(rows, 0.0f);
        for (int r = 0; r < rows; ++r) {
            float sum = 0.0f;
            const float* arow = &A[r * cols];
            for (int c = 0; c < cols; ++c) {
                sum += arow[c] * x[c];
            }
            y[r] = sum;
        }
    }
};

#endif
