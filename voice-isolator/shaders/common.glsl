#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require

layout(buffer_reference, std430, buffer_reference_align = 2) buffer Half1 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Half4 { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Float4 { vec4 v[]; };

// Signed bytes: one, four a word, and vectors of such words.
layout(buffer_reference, std430, buffer_reference_align = 1) buffer Byte { int8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Bytes4 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Bytes16 { uvec4 v[]; };
// The attention past's scales, a key's and a value's, [band][head][slot].
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Scales { vec2 v[]; };

const uint BANDS = 46;
// Frames the attention sees, as `history` of `vulkan.rs` says.
layout(constant_id = 0) const uint WINDOW = 1200;
// Positions the attention past holds: the window and the frames of one call, by
// whole loads of `attend.comp`.
const uint SLOTS = (WINDOW + 8 + 63) / 64 * 64;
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
