#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require

layout(buffer_reference, std430, buffer_reference_align = 8) buffer Half4 { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Float4 { vec4 v[]; };

// Four signed normalized bytes a word, and vectors of such words.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Bytes4 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Bytes16 { uvec4 v[]; };
// The attention past's scales, a key's and a value's, [band][head][slot].
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Scales { vec2 v[]; };

const uint BANDS = 46;
const uint WINDOW = 1200;
// Positions the attention past holds: the window and the frames of one call.
const uint SLOTS = 1208;
// Frames of inputs the time convolution keeps, a power of two.
const uint TAIL = 16;

// What changes from call to call.
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Position {
    // The first frame's slot of the attention past and of the convolution's tail.
    uint slot;
    uint tail;
    // Frames the first frame may attend to but for the window, itself included.
    uint seen;
    uint pad;
    // Per frame, 32 cosines, then 32 sines.
    vec4 rotation[];
};
