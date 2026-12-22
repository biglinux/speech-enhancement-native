#include "common.glsl"

// y = act(W x + bias), as `matmul.comp` and `matmul_shared.comp` compute it.

// Eight half floats a load.
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Half8 { uvec4 v[]; };

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Half2 { f16vec2 v[]; };

layout(push_constant) uniform Push {
    Half2 x;
    Half8 w; // [rows / 4][cols][4]: a column's four rows together
    Float4 bias;
    Half4 y;
    uint cols;
    uint rows;
    uint tokens;
    uint x_stride;
    uint y_stride;
    uint gelu;
};

vec4 erf4(vec4 v) {
    vec4 a = abs(v);
    vec4 t = 1.0 / (1.0 + 0.3275911 * a);
    vec4 p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return sign(v) * (1.0 - p * exp(-a * a));
}

f16vec4 half4(uvec2 v) {
    return f16vec4(unpackFloat2x16(v.x), unpackFloat2x16(v.y));
}

// Row run `r` of token `t`, from its sums of products.
void store(uint t, uint r, vec4 v) {
    if (t >= tokens || r >= rows) {
        return;
    }
    v += bias.v[r];
    if (gelu != 0) {
        v *= 0.5 + 0.5 * erf4(v * 0.70710678);
    }
    y.v[t * y_stride + r] = f16vec4(v);
}
