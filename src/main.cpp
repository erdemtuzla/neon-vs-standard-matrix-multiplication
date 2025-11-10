#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <iomanip>

#include "MatVecStd.hpp"
#include "MatVecNeon.hpp"       // old row-wise version
#include "MatVecNeonArm.hpp"    // Arm-style column algorithm

struct MatrixFile {
    int rows = 0;
    int cols = 0;
    std::vector<float> row;
    std::vector<float> col;
};

MatrixFile read_matrix_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path);
    MatrixFile m;
    in >> m.rows >> m.cols;
    m.row.resize(m.rows * m.cols);
    for (int r = 0; r < m.rows; ++r)
        for (int c = 0; c < m.cols; ++c)
            in >> m.row[r * m.cols + c];

    m.col.resize(m.rows * m.cols);
    for (int r = 0; r < m.rows; ++r)
        for (int c = 0; c < m.cols; ++c)
            m.col[c * m.rows + r] = m.row[r * m.cols + c];
    return m;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./matvec <matrix_file> <vector_file>\n";
        return 1;
    }

    MatrixFile A = read_matrix_file(argv[1]);
    MatrixFile v = read_matrix_file(argv[2]);
    if (v.cols != 1 || v.rows != A.cols)
        throw std::runtime_error("Dimension mismatch");

    std::vector<float> y_std, y_neon_row, y_neon_arm;
    int iters = 1000;

    auto now = std::chrono::high_resolution_clock::now;

    // 1. STD
    auto t1 = now();
    for (int i = 0; i < iters; ++i)
        MatVecStd::multiply(A.row, v.row, y_std, A.rows, A.cols);
    auto t2 = now();

    // 2. NEON row-wise
    auto t3 = now();
    for (int i = 0; i < iters; ++i)
        MatVecNeon::multiply(A.row, v.row, y_neon_row, A.rows, A.cols);
    auto t4 = now();

    // 3. NEON Arm-style column
    auto t5 = now();
    for (int i = 0; i < iters; ++i)
        MatVecNeonArm::multiply(A.col, v.row, y_neon_arm, A.rows, A.cols);
    auto t6 = now();

    auto dur_std  = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
    auto dur_neon = std::chrono::duration_cast<std::chrono::microseconds>(t4 - t3).count();
    auto dur_arm  = std::chrono::duration_cast<std::chrono::microseconds>(t6 - t5).count();

    auto check = [&](const std::vector<float>& a, const std::vector<float>& b) {
        for (size_t i = 0; i < a.size(); ++i)
            if (std::abs(a[i] - b[i]) > 1e-3f) return false;
        return true;
    };

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Time STD       (" << iters << "×): " << dur_std  << " µs\n";
    std::cout << "Time NEON row  (" << iters << "×): " << dur_neon << " µs\n";
    std::cout << "Time NEON ARM  (" << iters << "×): " << dur_arm  << " µs\n";

    if (!check(y_std, y_neon_row)) std::cout << "Row-wise NEON differs!\n";
    if (!check(y_std, y_neon_arm)) std::cout << "Arm-style NEON differs!\n";

    /*

    std::cout << "\nFirst 10 results (STD):\n";
    for (int i = 0; i < std::min<int>(10, y_std.size()); ++i)
        std::cout << i << ": " << y_std[i] << "\n";

    std::cout << "\nFirst 10 results (NEON-row):\n";
    for (int i = 0; i < std::min<int>(10, y_neon_row.size()); ++i)
        std::cout << i << ": " << y_neon_row[i] << "\n";

    std::cout << "\nFirst 10 results (NEON-ARM):\n";
    for (int i = 0; i < std::min<int>(10, y_neon_arm.size()); ++i)
        std::cout << i << ": " << y_neon_arm[i] << "\n";

    */

    return EXIT_SUCCESS;
}
