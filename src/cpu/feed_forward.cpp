#include "cpu/feed_forward.h"
#include "cpu/ops.h"

#include <cmath>
#include <vector>

void feed_forward(float* out, const float* x, const float* w1, const float* w2,
                  const float* w3, int dim, int hidden_dim) {
        
    std::vector<float> a(hidden_dim);
    std::vector<float> b(hidden_dim);
    matvec(a.data(), w1, x, hidden_dim, dim);
    matvec(b.data(), w3, x, hidden_dim, dim);

    for(int i=0;i<hidden_dim;i++){
        a[i] = (a[i]*b[i])/(1.0f + std::exp(-a[i])); // silu(a[i]) * b[i]
    }
    matvec(out, w2, a.data(), dim, hidden_dim) ;
}
