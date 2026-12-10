#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* Traverse packed forest trees and write leaf values into out_vs (n_rows x n_trees).
 * Mean reduction is left to NumPy out.mean(axis=1) for bit-identical parity.
 */
EXPORT void traverse_forest_idx(
    const int32_t *offsets,
    const int32_t *fs,
    const double *ts,
    const int32_t *ls,
    const int32_t *rs,
    const double *vs,
    int32_t max_depth,
    int32_t n_trees,
    const double *X,
    int32_t n_rows,
    int32_t n_cols,
    double *out_vs
) {
    for (int32_t i = 0; i < n_rows; ++i) {
        const double *row = X + (size_t)i * (size_t)n_cols;
        double *out_row = out_vs + (size_t)i * (size_t)n_trees;
        for (int32_t j = 0; j < n_trees; ++j) {
            int32_t node = offsets[j];
            for (int32_t d = 0; d < max_depth; ++d) {
                if (row[fs[node]] <= ts[node]) {
                    node = ls[node];
                } else {
                    node = rs[node];
                }
            }
            out_row[j] = vs[node];
        }
    }
}
