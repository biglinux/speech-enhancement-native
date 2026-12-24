//! The checkpoint's tensors as the engine computes with them: every matrix of
//! the backbone, the band encoders and the decoder heads as int8 rows ([`Linear`]),
//! the rest in f32. The backbone's matrices take uint8 activations, int16 without
//! AVX-VNNI, after a Hadamard rotation of their inputs, their rows rotated to match;
//! those of the encoders and heads, whose inputs are no power of two wide or lose
//! most to 8 bits, take int16.

use crate::{BANDS, CONV, DT_RANK, FFN, INNER, LOOKAHEADS, STATES, WIDTH, band_edges};
use ops::linear::Linear;
use ops::safetensors::{Stored, Tensors};

/// How the engine reads tensor `name`, of `dtype` and `shape`: as int8 rows
/// every matrix of a product, the only f32 matrices that are no embedding, the
/// decoder's conditioning or a Mamba's step projection; the backbone's
/// (`blocks.`) rotated.
pub fn stored(name: &str, dtype: &str, shape: &[usize]) -> Stored {
    let int8 = dtype == "F32"
        && shape.len() == 2
        && name.ends_with("weight")
        && !name.starts_with("lookahead_embedding.")
        && !name.starts_with("denoise_decoder.condition.")
        && !name.ends_with(".dt_proj.weight");
    if !int8 {
        Stored::Copied
    } else if name.starts_with("blocks.") {
        Stored::RotatedInt8
    } else {
        Stored::Int8
    }
}

pub struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Norm {
    fn load(t: &Tensors, name: &str, width: usize) -> Result<Self, String> {
        Ok(Self {
            weight: t.get(&format!("{name}.weight"), &[width])?,
            bias: t.get(&format!("{name}.bias"), &[width])?,
        })
    }
}

/// `name.bias`, `rows` values, when `bias`; else none.
fn bias(t: &Tensors, name: &str, rows: usize, bias: bool) -> Result<Vec<f32>, String> {
    if bias {
        t.get(&format!("{name}.bias"), &[rows])
    } else {
        Ok(Vec::new())
    }
}

/// The int8 rows of `name.weight`, `rows × cols`, with `name.bias` when `bias`,
/// taking int16 activations.
fn linear(
    t: &Tensors,
    name: &str,
    rows: usize,
    cols: usize,
    has_bias: bool,
) -> Result<Linear, String> {
    let w = t.int8(&format!("{name}.weight"), &[rows, cols])?;
    Ok(Linear::new(&w, bias(t, name, rows, has_bias)?, false))
}

/// [`linear`] for the backbone: rotated rows and rotated uint8 activations.
fn rotated(
    t: &Tensors,
    name: &str,
    rows: usize,
    cols: usize,
    has_bias: bool,
) -> Result<Linear, String> {
    let w = t.int8_rotated(&format!("{name}.weight"), &[rows, cols])?;
    Ok(Linear::rotated(&w, bias(t, name, rows, has_bias)?))
}

/// A pre-norm transformer layer: along time within a band, or across the bands
/// of a frame.
pub struct Transformer {
    pub norm1: Norm,
    /// Queries, keys and values: `[3][HEADS][HEAD_DIM]` outputs.
    pub qkv: Linear,
    pub proj: Linear,
    pub norm2: Norm,
    pub ffn1: Linear,
    pub ffn2: Linear,
}

impl Transformer {
    fn time(t: &Tensors, block: &str) -> Result<Self, String> {
        let p = format!("{block}.time_transformer");
        Ok(Self {
            norm1: Norm::load(t, &format!("{p}.norm1"), WIDTH)?,
            qkv: rotated(t, &format!("{p}.attn.qkv"), 3 * WIDTH, WIDTH, true)?,
            proj: rotated(t, &format!("{p}.attn.proj"), WIDTH, WIDTH, true)?,
            norm2: Norm::load(t, &format!("{p}.norm2"), WIDTH)?,
            ffn1: rotated(t, &format!("{p}.ffn.0"), FFN, WIDTH, true)?,
            ffn2: rotated(t, &format!("{p}.ffn.3"), WIDTH, FFN, true)?,
        })
    }

    fn band(t: &Tensors, block: &str) -> Result<Self, String> {
        let p = format!("{block}.band_transformer");
        let qkv = t.int8_rotated(
            &format!("{p}.self_attn.in_proj_weight"),
            &[3 * WIDTH, WIDTH],
        )?;
        Ok(Self {
            norm1: Norm::load(t, &format!("{p}.norm1"), WIDTH)?,
            qkv: Linear::rotated(
                &qkv,
                t.get(&format!("{p}.self_attn.in_proj_bias"), &[3 * WIDTH])?,
            ),
            proj: rotated(t, &format!("{p}.self_attn.out_proj"), WIDTH, WIDTH, true)?,
            norm2: Norm::load(t, &format!("{p}.norm2"), WIDTH)?,
            ffn1: rotated(t, &format!("{p}.linear1"), FFN, WIDTH, true)?,
            ffn2: rotated(t, &format!("{p}.linear2"), WIDTH, FFN, true)?,
        })
    }
}

/// One direction of a selective state-space layer.
pub struct Mamba {
    /// The input `u` and the gate `z`, `[2][INNER]` outputs.
    pub in_proj: Linear,
    /// `[CONV][INNER]`, the oldest input first, transposed from the checkpoint.
    pub conv_weight: Vec<f32>,
    pub conv_bias: Vec<f32>,
    /// The step rank, then `B` and `C`: `DT_RANK + 2 · STATES` outputs.
    pub x_proj: Linear,
    /// `[INNER / 32][DT_RANK][32]`: each run of 32 channels' weights together,
    /// so the step sizes read them without 4 KiB strides.
    pub dt_weight: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)`, `[INNER / 8][STATES][8]`: a run of eight channels'
    /// states one after another, which keeps the scan's rows off the 4 KiB
    /// strides whose loads would wait on the stores before them.
    pub decay: Vec<f32>,
    pub skip: Vec<f32>,
    pub out_proj: Linear,
}

impl Mamba {
    fn load(t: &Tensors, p: &str) -> Result<Self, String> {
        let dt = t.get(&format!("{p}.dt_proj.weight"), &[INNER, DT_RANK])?;
        let mut dt_weight = vec![0.0; DT_RANK * INNER];
        for c in 0..INNER {
            for j in 0..DT_RANK {
                dt_weight[c / 32 * DT_RANK * 32 + j * 32 + c % 32] = dt[c * DT_RANK + j];
            }
        }
        let conv = t.get(&format!("{p}.conv1d.weight"), &[INNER, 1, CONV])?;
        let mut conv_weight = vec![0.0; CONV * INNER];
        for c in 0..INNER {
            for j in 0..CONV {
                conv_weight[j * INNER + c] = conv[c * CONV + j];
            }
        }
        let log = t.get(&format!("{p}.A_log"), &[INNER, STATES])?;
        let mut decay = vec![0.0; STATES * INNER];
        for c in 0..INNER {
            for n in 0..STATES {
                decay[c / 8 * STATES * 8 + n * 8 + c % 8] = -log[c * STATES + n].exp();
            }
        }
        Ok(Self {
            in_proj: rotated(t, &format!("{p}.in_proj"), 2 * INNER, WIDTH, false)?,
            conv_weight,
            conv_bias: t.get(&format!("{p}.conv1d.bias"), &[INNER])?,
            x_proj: rotated(
                t,
                &format!("{p}.x_proj"),
                DT_RANK + 2 * STATES,
                INNER,
                false,
            )?,
            dt_weight,
            dt_bias: t.get(&format!("{p}.dt_proj.bias"), &[INNER])?,
            decay,
            skip: t.get(&format!("{p}.D"), &[INNER])?,
            out_proj: rotated(t, &format!("{p}.out_proj"), WIDTH, INNER, false)?,
        })
    }
}

/// The Mamba along time, causal, and the Mamba across bands, both directions.
pub struct DualMamba {
    pub time: Mamba,
    pub time_out: Linear,
    pub time_norm: Norm,
    pub forward: Mamba,
    pub backward: Mamba,
    /// Over `[forward + x, backward + x]`.
    pub band_out: Linear,
    pub band_norm: Norm,
}

impl DualMamba {
    fn load(t: &Tensors, block: &str) -> Result<Self, String> {
        let time = format!("{block}.time_mamba");
        let band = format!("{block}.freq_mamba");
        Ok(Self {
            time: Mamba::load(t, &format!("{time}.forward_blocks"))?,
            time_out: rotated(t, &format!("{time}.output_proj"), WIDTH, WIDTH, true)?,
            time_norm: Norm::load(t, &format!("{time}.norm"), WIDTH)?,
            forward: Mamba::load(t, &format!("{band}.forward_blocks"))?,
            backward: Mamba::load(t, &format!("{band}.backward_blocks"))?,
            band_out: rotated(t, &format!("{band}.output_proj"), WIDTH, 2 * WIDTH, true)?,
            band_norm: Norm::load(t, &format!("{band}.norm"), WIDTH)?,
        })
    }
}

pub enum Block {
    Attention {
        time: Box<Transformer>,
        band: Box<Transformer>,
    },
    Mamba(Box<DualMamba>),
}

/// A band's encoder (norm over its interleaved real and imaginary parts, then a
/// projection to a token) and the norm its decoder head starts with.
pub struct Band {
    pub start: usize,
    pub end: usize,
    pub norm: Norm,
    pub encode: Linear,
    pub head_norm: Norm,
}

pub struct Weights {
    pub bands: Vec<Band>,
    /// `[BANDS][WIDTH]`.
    pub band_embedding: Vec<f32>,
    /// `[LOOKAHEADS][WIDTH]`.
    pub lookahead_embedding: Vec<f32>,
    pub blocks: Vec<Block>,
    /// Each band's decoder head: a hidden layer, then `[bins][4]` outputs, the
    /// mask's real and imaginary parts and the residual's.
    pub heads: Vec<[Linear; 2]>,
    /// The decoder's conditioning at its released controls, `1 + scale` and
    /// `shift`.
    pub decoder_scale: Vec<f32>,
    pub decoder_shift: Vec<f32>,
}

/// The checkpoint's block order: attention, then Mamba, alternating.
pub const BLOCK_KINDS: [bool; 7] = [true, false, true, false, true, false, true];

impl Weights {
    /// The weights, without the blocks and the heads unless `backbone`: a GPU holds
    /// its own.
    pub fn load(t: &Tensors, backbone: bool) -> Result<Self, String> {
        let mut bands = Vec::with_capacity(BANDS);
        let mut heads = Vec::new();
        for (b, (start, end)) in band_edges().into_iter().enumerate() {
            let inputs = 2 * (end - start);
            let bins = end - start;
            bands.push(Band {
                start,
                end,
                norm: Norm::load(t, &format!("encoders.{b}.0"), inputs)?,
                encode: linear(t, &format!("encoders.{b}.1"), WIDTH, inputs, true)?,
                head_norm: Norm::load(t, &format!("denoise_decoder.heads.{b}.0"), WIDTH)?,
            });
            if backbone {
                let layer = |i, outputs| {
                    let name = format!("denoise_decoder.heads.{b}.{i}");
                    linear(t, &name, outputs, WIDTH, true)
                };
                heads.push([layer(1, WIDTH)?, layer(3, 4 * bins)?]);
            }
        }
        let mut blocks = Vec::with_capacity(BLOCK_KINDS.len());
        let kinds: &[bool] = if backbone { &BLOCK_KINDS } else { &[] };
        for (i, &attention) in kinds.iter().enumerate() {
            let p = format!("blocks.{i}");
            blocks.push(if attention {
                Block::Attention {
                    time: Box::new(Transformer::time(t, &p)?),
                    band: Box::new(Transformer::band(t, &p)?),
                }
            } else {
                Block::Mamba(Box::new(DualMamba::load(t, &p)?))
            });
        }
        let condition = t.get("denoise_decoder.condition.weight", &[2 * WIDTH, 2])?;
        let condition_bias = t.get("denoise_decoder.condition.bias", &[2 * WIDTH])?;
        // The released controls are (1, 0): the first column and the bias.
        let conditioned: Vec<f32> = (0..2 * WIDTH)
            .map(|i| condition[2 * i] + condition_bias[i])
            .collect();
        Ok(Self {
            bands,
            band_embedding: t.get("band_embedding", &[BANDS, WIDTH])?,
            lookahead_embedding: t.get("lookahead_embedding.weight", &[LOOKAHEADS.len(), WIDTH])?,
            blocks,
            heads,
            decoder_scale: conditioned[..WIDTH].iter().map(|s| 1.0 + s).collect(),
            decoder_shift: conditioned[WIDTH..].to_vec(),
        })
    }
}
