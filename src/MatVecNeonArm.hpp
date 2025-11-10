#ifndef MAT_VEC_NEON_ARM_HPP
#define MAT_VEC_NEON_ARM_HPP

#include <vector>
#include <arm_neon.h>

// This expects A in COLUMN-MAJOR: A_colmajor[c*rows + r]
// y = A * x
struct MatVecNeonArm {
    static void multiply(const std::vector<float>& A_colmajor,
                         const std::vector<float>& x,
                         std::vector<float>& y,
                         int rows, int cols)
    {
        y.assign(rows, 0.0f);

        int r = 0;
        // process 4 rows at a time, like the Arm 4x4 example
        for (; r + 4 <= rows; r += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);

            // for each column: acc += col(c)[r..r+3] * x[c]
            for (int c = 0; c < cols; ++c) {
                const float* col = &A_colmajor[c * rows];     // start of column c
                float32x4_t colvec = vld1q_f32(col + r);      // 4 elements of that column
                float xc = x[c];
                // acc += colvec * xc
                acc = vfmaq_n_f32(acc, colvec, xc);           // AArch64: FMLA vector, scalar
                // if your compiler doesn’t have vfmaq_n_f32, use:
                // float32x4_t tmp = vmulq_n_f32(colvec, xc);
                // acc = vaddq_f32(acc, tmp);
            }

            // store 4 results
            vst1q_f32(&y[r], acc);
        }

        // tail rows (not multiple of 4)
        for (; r < rows; ++r) {
            float sum = 0.0f;
            for (int c = 0; c < cols; ++c) {
                sum += A_colmajor[c * rows + r] * x[c];
            }
            y[r] = sum;
        }
    }
};

#endif
