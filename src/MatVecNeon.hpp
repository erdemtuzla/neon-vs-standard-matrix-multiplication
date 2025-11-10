#ifndef MAT_VEC_NEON_HPP
#define MAT_VEC_NEON_HPP

#include <vector>
#include <arm_neon.h>

struct MatVecNeon {
    static void multiply(const std::vector<float>& A,
                         const std::vector<float>& x,
                         std::vector<float>& y,
                         int rows, int cols)
    {
        y.assign(rows, 0.0f);

        for (int r = 0; r < rows; ++r) {
            const float* arow = &A[r * cols];

            float32x4_t acc4 = vdupq_n_f32(0.0f);
            int c = 0;
            for (; c + 4 <= cols; c += 4) {
                float32x4_t va = vld1q_f32(arow + c);
                float32x4_t vx = vld1q_f32(x.data() + c);
                acc4 = vmlaq_f32(acc4, va, vx); // acc4 += va * vx
            }

            // horizontal reduce acc4
            float32x2_t vlow  = vget_low_f32(acc4);
            float32x2_t vhigh = vget_high_f32(acc4);
            float32x2_t vsum2 = vpadd_f32(vlow, vhigh);
            float sum = vget_lane_f32(vsum2, 0) + vget_lane_f32(vsum2, 1);

            // tail
            for (; c < cols; ++c) {
                sum += arow[c] * x[c];
            }

            y[r] = sum;
        }
    }
};

#endif
