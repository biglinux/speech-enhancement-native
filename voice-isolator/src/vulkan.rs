//! The network on a GPU, through Vulkan. The weights are the int8 rows the CPU
//! engine multiplies, turned back and widened to half floats, which GPUs
//! multiply twice as fast as floats; activations are half floats too, sums and
//! the Mamba states floats, past keys and values int8 per head with a scale.
//! The band encoders stay on the CPU; everything after them, the decoders
//! included, is one submission a call.

mod device;

use crate::attention::Rotation;
use crate::lanes::{add, layer_norm};
use crate::weights::{BLOCK_KINDS, Weights};
use crate::{
    BANDS, BINS, CONV, DT_RANK, FFN, HEAD_DIM, HEADS, INNER, MAX_BAND, MAX_FRAMES, STATES, WIDTH,
    WINDOW,
};
use device::{Buffer, Commands, Device, Place, Push};
use ops::linear::{Int8, Work};
use ops::safetensors::Tensors;
use realfft::num_complex::Complex;
use std::arch::x86_64::*;
use std::sync::{Arc, Mutex, PoisonError};

/// Positions the attention's past holds for a `window`, as `SLOTS` of the shaders.
fn slots(window: usize) -> usize {
    (window + MAX_FRAMES).next_multiple_of(64)
}

/// Frames the attention sees on `device`. An integrated GPU reads the past from
/// the memory the processor uses too, and slowly: it sees half of [`WINDOW`], at
/// almost no loss of quality (`docs/voice-isolator.md`).
fn history(device: &Device) -> usize {
    if device.integrated() {
        WINDOW / 2
    } else {
        WINDOW
    }
}

/// Frames of the time convolution's inputs, as `TAIL` of the shaders.
const TAIL: usize = 16;
/// Tokens and rows one workgroup of a product takes, and the columns of one of
/// its steps, as `matmul.comp` has them.
const PRODUCT_TOKENS: usize = 16;
const PRODUCT_ROWS: usize = 64;
const PRODUCT_STEP: usize = 64;
/// Channels one workgroup of a convolution or a scan takes.
const CHANNELS: usize = 256;
const HALF: usize = 2;
const FLOAT: usize = 4;
/// Values of the widest band's decoder output.
const RAW: usize = 4 * MAX_BAND;
/// Where the tokens start in the upload buffer, after the call's position.
const TOKENS_AT: usize = 4096;

/// The PCI vendor id of NVIDIA's GPUs.
const NVIDIA: u32 = 0x10de;

/// The program that empties a stream's state; the others are each a call of as
/// many frames.
const CLEAR: usize = 0;

// The passes of `norm.comp`.
const ADD: usize = 1;
const ADD2: usize = 2;
const POST: usize = 4;
const FILM: usize = 8;
const NORM: usize = 16;
const BANDED: usize = 32;

macro_rules! shaders {
    ($($name:ident = $file:literal),* $(,)?) => {
        #[derive(Clone, Copy)]
        enum Shader { $($name),* }
        const SHADERS: &[&[u8]] = &[$(include_bytes!(concat!(env!("OUT_DIR"), "/", $file, ".spv"))),*];
    };
}

shaders! {
    Across = "across",
    Attend = "attend",
    AttendUnrolled = "attend_unrolled",
    Convolve = "convolve",
    Matmul = "matmul",
    Norm = "norm",
    Remember = "remember",
    Scan = "scan",
}

/// The weights as the GPU's buffer holds them; each part is known by its
/// offset, a multiple of 256.
#[derive(Default)]
struct Packed(Vec<u8>);

impl Packed {
    fn half(&mut self, values: &[f32]) -> u64 {
        let at = self.start();
        for v in values.chunks(8) {
            let mut lanes = [0f32; 8];
            lanes[..v.len()].copy_from_slice(v);
            // SAFETY: `Backbone::load` found F16C.
            let halves = unsafe { to_half(&lanes) };
            for h in &halves[..v.len()] {
                self.0.extend_from_slice(&h.to_le_bytes());
            }
        }
        at
    }

    fn float(&mut self, values: &[f32]) -> u64 {
        let at = self.start();
        for v in values {
            self.0.extend_from_slice(&v.to_le_bytes());
        }
        at
    }

    fn start(&mut self) -> u64 {
        self.0.resize(self.0.len().next_multiple_of(256), 0);
        self.0.len() as u64
    }
}

/// The parts of a stream's buffer, by their offsets, as [`Packed`]'s.
#[derive(Default)]
struct Rooms(usize);

impl Rooms {
    fn take(&mut self, bytes: usize) -> u64 {
        let at = self.0.next_multiple_of(256);
        self.0 = at + bytes;
        at as u64
    }
}

#[target_feature(enable = "avx,f16c")]
fn to_half(v: &[f32; 8]) -> [u16; 8] {
    let mut out = [0u16; 8];
    // SAFETY: both arrays hold eight values.
    unsafe {
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(v.as_ptr()));
        _mm_storeu_si128(out.as_mut_ptr().cast(), h);
    }
    out
}

#[target_feature(enable = "avx,f16c")]
fn from_half(v: &[u16; 4]) -> [f32; 4] {
    let mut out = [0f32; 4];
    // SAFETY: both arrays hold four values.
    unsafe {
        let f = _mm_cvtph_ps(_mm_loadl_epi64(v.as_ptr().cast()));
        _mm_storeu_ps(out.as_mut_ptr(), f);
    }
    out
}

/// A matrix product's weights and bias, and its shape in groups of four:
/// `[rows][cols][4][4]` halves, a column's four rows together.
#[derive(Clone, Copy)]
struct Matrix {
    w: u64,
    bias: u64,
    rows: usize,
    cols: usize,
}

struct Scan {
    in_proj: Matrix,
    conv: u64,
    x_proj: Matrix,
    w: u64,
}

struct Layer {
    norm1: u64,
    qkv: Matrix,
    proj: Matrix,
    norm2: u64,
    ffn1: Matrix,
    ffn2: Matrix,
}

struct Mixer {
    time: Scan,
    /// The time Mamba's two projections as one, of its output, and the second
    /// alone, of `x`; as `band_out` and `band_x` are the band Mambas'.
    time_out: Matrix,
    time_x: Matrix,
    time_norm: u64,
    forward: Scan,
    backward: Scan,
    band_out: Matrix,
    band_x: Matrix,
    band_norm: u64,
}

enum Block {
    Attention { time: Box<Layer>, band: Box<Layer> },
    Mamba(Box<Mixer>),
}

fn dequantized(m: &Int8) -> Vec<f32> {
    m.q.chunks_exact(m.cols)
        .zip(&m.scale)
        .flat_map(|(row, s)| row.iter().map(move |&q| f32::from(q) * s))
        .collect()
}

/// Reads tensors and lays them out as the shaders do.
struct Loader<'a> {
    t: &'a Tensors,
    packed: Packed,
}

impl Loader<'_> {
    /// The backbone's matrix `name` in f32, from its rotated int8 rows.
    fn dense(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
        let m = self.t.int8_rotated(name, &[rows, cols])?;
        let mut w = dequantized(&m);
        for row in w.chunks_exact_mut(cols) {
            ops::rotation::unrotate(row);
        }
        Ok(w)
    }

    fn matrix(&mut self, w: &[f32], bias: &[f32], rows: usize, cols: usize) -> Matrix {
        assert!(
            rows.is_multiple_of(4) && cols.is_multiple_of(PRODUCT_STEP) && w.len() == rows * cols
        );
        let mut packed = Vec::with_capacity(w.len());
        for r in (0..rows).step_by(4) {
            for c in (0..cols).step_by(4) {
                for k in c..c + 4 {
                    packed.extend((r..r + 4).map(|r| w[r * cols + k]));
                }
            }
        }
        let w = self.packed.half(&packed);
        let zeros = vec![0.0; rows];
        let bias = self
            .packed
            .float(if bias.is_empty() { &zeros } else { bias });
        Matrix {
            w,
            bias,
            rows: rows / 4,
            cols: cols / 4,
        }
    }

    fn load(
        &mut self,
        w: &str,
        b: Option<&str>,
        rows: usize,
        cols: usize,
    ) -> Result<Matrix, String> {
        let weights = self.dense(w, rows, cols)?;
        let bias = match b {
            Some(b) => self.t.get(b, &[rows])?,
            None => Vec::new(),
        };
        Ok(self.matrix(&weights, &bias, rows, cols))
    }

    fn linear(&mut self, name: &str, rows: usize, cols: usize) -> Result<Matrix, String> {
        self.load(
            &format!("{name}.weight"),
            Some(&format!("{name}.bias")),
            rows,
            cols,
        )
    }

    fn norm(&mut self, name: &str) -> Result<u64, String> {
        let mut v = self.t.get(&format!("{name}.weight"), &[WIDTH])?;
        v.extend(self.t.get(&format!("{name}.bias"), &[WIDTH])?);
        Ok(self.packed.float(&v))
    }

    fn time_layer(&mut self, p: &str) -> Result<Layer, String> {
        Ok(Layer {
            norm1: self.norm(&format!("{p}.norm1"))?,
            qkv: self.linear(&format!("{p}.attn.qkv"), 3 * WIDTH, WIDTH)?,
            proj: self.linear(&format!("{p}.attn.proj"), WIDTH, WIDTH)?,
            norm2: self.norm(&format!("{p}.norm2"))?,
            ffn1: self.linear(&format!("{p}.ffn.0"), FFN, WIDTH)?,
            ffn2: self.linear(&format!("{p}.ffn.3"), WIDTH, FFN)?,
        })
    }

    fn band_layer(&mut self, p: &str) -> Result<Layer, String> {
        Ok(Layer {
            norm1: self.norm(&format!("{p}.norm1"))?,
            qkv: self.load(
                &format!("{p}.self_attn.in_proj_weight"),
                Some(&format!("{p}.self_attn.in_proj_bias")),
                3 * WIDTH,
                WIDTH,
            )?,
            proj: self.linear(&format!("{p}.self_attn.out_proj"), WIDTH, WIDTH)?,
            norm2: self.norm(&format!("{p}.norm2"))?,
            ffn1: self.linear(&format!("{p}.linear1"), FFN, WIDTH)?,
            ffn2: self.linear(&format!("{p}.linear2"), WIDTH, FFN)?,
        })
    }

    fn scan(&mut self, p: &str) -> Result<Scan, String> {
        let t = self.t;
        let conv = t.get(&format!("{p}.conv1d.weight"), &[INNER, 1, CONV])?;
        let mut taps = vec![0.0; CONV * INNER];
        for c in 0..INNER {
            for j in 0..CONV {
                taps[j * INNER + c] = conv[c * CONV + j];
            }
        }
        taps.extend(t.get(&format!("{p}.conv1d.bias"), &[INNER])?);
        let steps = t.get(&format!("{p}.dt_proj.weight"), &[INNER, DT_RANK])?;
        let bias = t.get(&format!("{p}.dt_proj.bias"), &[INNER])?;
        let log = t.get(&format!("{p}.A_log"), &[INNER, STATES])?;
        let skip = t.get(&format!("{p}.D"), &[INNER])?;
        let mut w = Vec::with_capacity(INNER * (DT_RANK + STATES + 2));
        for c in (0..INNER).step_by(4) {
            for k in 0..DT_RANK {
                w.extend((c..c + 4).map(|c| steps[c * DT_RANK + k]));
            }
            w.extend_from_slice(&bias[c..c + 4]);
            for n in 0..STATES {
                w.extend((c..c + 4).map(|c| -log[c * STATES + n].exp()));
            }
            w.extend_from_slice(&skip[c..c + 4]);
        }
        Ok(Scan {
            in_proj: self.load(&format!("{p}.in_proj.weight"), None, 2 * INNER, WIDTH)?,
            conv: self.packed.float(&taps),
            x_proj: self.load(
                &format!("{p}.x_proj.weight"),
                None,
                DT_RANK + 2 * STATES,
                INNER,
            )?,
            w: self.packed.float(&w),
        })
    }

    fn mixer(&mut self, block: &str) -> Result<Mixer, String> {
        let time = format!("{block}.time_mamba");
        let band = format!("{block}.freq_mamba");
        let along = [format!("{time}.forward_blocks")];
        let sides = [
            format!("{band}.forward_blocks"),
            format!("{band}.backward_blocks"),
        ];
        let (time_out, time_x) = self.folded(&format!("{time}.output_proj"), &along)?;
        let (band_out, band_x) = self.folded(&format!("{band}.output_proj"), &sides)?;
        Ok(Mixer {
            time: self.scan(&along[0])?,
            time_out,
            time_x,
            time_norm: self.norm(&format!("{time}.norm"))?,
            forward: self.scan(&sides[0])?,
            backward: self.scan(&sides[1])?,
            band_out,
            band_x,
            band_norm: self.norm(&format!("{band}.norm"))?,
        })
    }

    /// A product of a band's decoder, whose int8 rows are not rotated.
    fn head(&mut self, name: &str, rows: usize) -> Result<Matrix, String> {
        let m = self.t.int8(&format!("{name}.weight"), &[rows, WIDTH])?;
        let bias = self.t.get(&format!("{name}.bias"), &[rows])?;
        Ok(self.matrix(&dequantized(&m), &bias, rows, WIDTH))
    }

    /// `out · [scans' own projections]` over the scans' joined outputs, and
    /// `out` of `x`, which each scan's projection is added to before `out`.
    fn folded(&mut self, out: &str, scans: &[String]) -> Result<(Matrix, Matrix), String> {
        let sides = scans.len();
        let w = self.dense(&format!("{out}.weight"), WIDTH, sides * WIDTH)?;
        let bias = self.t.get(&format!("{out}.bias"), &[WIDTH])?;
        let mut joined = vec![0.0; WIDTH * sides * INNER];
        let mut of_x = vec![0.0; WIDTH * WIDTH];
        for (side, scan) in scans.iter().enumerate() {
            let inner = self.dense(&format!("{scan}.out_proj.weight"), WIDTH, INNER)?;
            for r in 0..WIDTH {
                let row = &mut joined[(r * sides + side) * INNER..][..INNER];
                for k in 0..WIDTH {
                    let c = w[r * sides * WIDTH + side * WIDTH + k];
                    of_x[r * WIDTH + k] += c;
                    for (o, v) in row.iter_mut().zip(&inner[k * INNER..(k + 1) * INNER]) {
                        *o += c * v;
                    }
                }
            }
        }
        Ok((
            self.matrix(&joined, &bias, WIDTH, sides * INNER),
            self.matrix(&of_x, &[], WIDTH, WIDTH),
        ))
    }
}

/// Bytes of an attention block's past keys, `[band][head][slot][HEAD_DIM]`, and
/// of its values, `[band][head][slot / 16][HEAD_DIM][16]`.
fn past_size(window: usize) -> usize {
    BANDS * HEADS * slots(window) * HEAD_DIM
}

/// Bytes of the time Mamba's past inputs, `[TAIL][band][INNER]` halves.
const PAST_INPUTS: usize = TAIL * BANDS * INNER * HALF;

/// The GPU [`Backbone::load`] would open.
pub fn device_name() -> Result<String, String> {
    check_f16c()?;
    Ok(Device::open()?.name())
}

fn check_f16c() -> Result<(), String> {
    if std::is_x86_feature_detected!("f16c") {
        Ok(())
    } else {
        Err("the voice isolator on a GPU needs a CPU with F16C".into())
    }
}

/// The network's weights on a GPU, shared by its streams.
pub struct Backbone {
    device: Arc<Device>,
    /// Frames the attention sees.
    pub window: usize,
    weights: Buffer,
    /// The first stream's memory, taken before the weights': of an integrated GPU's
    /// few hundred MB of its own, what comes last may get none, and the memory
    /// outside them can be half as fast, which the attention feels most.
    first: Mutex<Option<Memory>>,
    blocks: Vec<Block>,
    heads: Vec<(Matrix, Matrix)>,
    /// The pass of the attention over the past, the faster on the GPU's make.
    attend: Shader,
    /// Each band's decoder norm, `[band][2][WIDTH]`.
    head_norms: u64,
    /// The decoder's conditioning: scales, then shifts.
    film: u64,
}

impl Backbone {
    /// Opens a GPU and moves the weights there.
    pub fn load(t: &Tensors, edges: &Weights) -> Result<Self, String> {
        check_f16c()?;
        let mut device = Device::open()?;
        let window = history(&device);
        device.compile(SHADERS, &[Shader::Matmul as usize], window as u32)?;
        let device = Arc::new(device);
        let mut l = Loader {
            t,
            packed: Packed::default(),
        };
        let mut blocks = Vec::with_capacity(BLOCK_KINDS.len());
        for (i, &attention) in BLOCK_KINDS.iter().enumerate() {
            let p = format!("blocks.{i}");
            blocks.push(if attention {
                Block::Attention {
                    time: Box::new(l.time_layer(&format!("{p}.time_transformer"))?),
                    band: Box::new(l.band_layer(&format!("{p}.band_transformer"))?),
                }
            } else {
                Block::Mamba(Box::new(l.mixer(&p)?))
            });
        }
        let mut heads = Vec::with_capacity(BANDS);
        let mut norms = Vec::with_capacity(BANDS * 2 * WIDTH);
        for (b, band) in edges.bands.iter().enumerate() {
            norms.extend_from_slice(&band.head_norm.weight);
            norms.extend_from_slice(&band.head_norm.bias);
            let p = format!("denoise_decoder.heads.{b}");
            let rows = 4 * (band.end - band.start);
            heads.push((
                l.head(&format!("{p}.1"), WIDTH)?,
                l.head(&format!("{p}.3"), rows)?,
            ));
        }
        let head_norms = l.packed.float(&norms);
        let film = l
            .packed
            .float(&[&edges.decoder_scale[..], &edges.decoder_shift[..]].concat());

        let first = Mutex::new(Some(Memory::new(&device, &blocks, window, MAX_FRAMES)?));
        let packed = l.packed.0;
        let weights = Buffer::new(&device, packed.len(), Place::Device)?;
        let mut staging = Buffer::new(&device, packed.len(), Place::Upload)?;
        staging.write(0, &packed);
        let mut commands = Commands::new(&device, 1)?;
        commands.begin(0)?;
        commands.copy(&staging, 0, &weights, 0, packed.len());
        commands.barrier();
        commands.end()?;
        commands.submit([0])?;
        let attend = if device.vendor() == NVIDIA {
            Shader::AttendUnrolled
        } else {
            Shader::Attend
        };
        Ok(Self {
            device,
            window,
            weights,
            first,
            blocks,
            heads,
            attend,
            head_norms,
            film,
        })
    }
}

/// A stream's memory on the GPU.
struct Memory {
    /// What the passes of a call hand on, laid out as [`Parts`].
    passes: Buffer,
    /// What each block keeps between calls: the attention's keys, as many values
    /// ([`past_size`]) and the scales of the two, `[band][head][slot][2]` floats; or
    /// the time Mamba's [`PAST_INPUTS`] and states, `[band][INNER][STATES]` floats. A
    /// buffer each: one that does not fit the GPU's own memory goes outside it whole.
    kept: Vec<Buffer>,
}

impl Memory {
    fn new(
        device: &Arc<Device>,
        blocks: &[Block],
        window: usize,
        capacity: usize,
    ) -> Result<Self, String> {
        let passes = Buffer::new(device, Parts::plan(capacity).1, Place::Device)?;
        let kept = blocks.iter().map(|block| {
            let size = match block {
                Block::Attention { .. } => {
                    2 * past_size(window) + BANDS * HEADS * slots(window) * 2 * FLOAT
                }
                Block::Mamba(_) => PAST_INPUTS + BANDS * INNER * STATES * FLOAT,
            };
            Buffer::new(device, size, Place::Device)
        });
        Ok(Self {
            passes,
            kept: kept.collect::<Result<_, _>>()?,
        })
    }
}

/// The parts of [`Memory::passes`], `[token][width]` halves but for `x`.
struct Parts {
    /// The residual stream, floats.
    x: u64,
    normed: u64,
    /// Queries, keys and values, the feed-forward's hidden layer, or both band
    /// Mambas' inputs and gates.
    wide: u64,
    /// What `x` takes next, in one part or two.
    y1: u64,
    y2: u64,
    /// By band direction, the time Mamba's first.
    convolved: [u64; 2],
    projected: [u64; 2],
    /// Attention outputs, or both band Mambas'.
    inner: u64,
    raw: u64,
}

impl Parts {
    fn plan(capacity: usize) -> (Self, usize) {
        let mut rooms = Rooms::default();
        let tokens = capacity * BANDS;
        let mut halves = |width: usize| rooms.take(tokens * width * HALF);
        let parts = Self {
            normed: halves(WIDTH),
            wide: halves(4 * INNER),
            y1: halves(WIDTH),
            y2: halves(WIDTH),
            convolved: [halves(INNER), halves(INNER)],
            projected: [halves(PROJECTED), halves(PROJECTED)],
            inner: halves(2 * INNER),
            raw: halves(RAW),
            x: halves(2 * WIDTH),
        };
        (parts, rooms.0)
    }
}

const PROJECTED: usize = DT_RANK + 2 * STATES;

/// One stream's network on a GPU.
pub struct Gpu {
    // Dropped first: it waits for work that uses the buffers.
    commands: Commands,
    backbone: Arc<Backbone>,
    memory: Memory,
    /// The call's position (`Position` of the shaders), then its tokens.
    upload: Buffer,
    download: Buffer,
    parts: Parts,
    position: u64,
    capacity: usize,
    lookahead: usize,
    work: Work,
    encoded: Vec<f32>,
    normed: Vec<f32>,
    /// Makes the next call fail as a lost device does.
    #[cfg(test)]
    pub lost: bool,
    /// The band tokens, `[token][WIDTH]`.
    tokens: Vec<f32>,
}

/// A run of tokens' values: where they start and how far apart they lie, in
/// groups of four.
type Rows = (u64, usize);

/// Which way a Mamba scans.
#[derive(Clone, Copy)]
enum Order {
    Time = 0,
    Up = 1,
    Down = 2,
}

/// The steps of a Mamba: each reads what the one before wrote.
#[derive(Clone, Copy)]
enum Stage {
    Input,
    Convolve,
    Project,
    Scan,
}

const STAGES: [Stage; 4] = [Stage::Input, Stage::Convolve, Stage::Project, Stage::Scan];

impl Gpu {
    /// A stream from its first frame; as `Network::new` on the CPU.
    pub fn new(
        backbone: &Arc<Backbone>,
        capacity: usize,
        lookahead: usize,
    ) -> Result<Self, String> {
        let device = &backbone.device;
        let tokens = capacity * BANDS;
        let first = backbone
            .first
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let memory = match first {
            Some(memory) => memory,
            None => Memory::new(device, &backbone.blocks, backbone.window, capacity)?,
        };
        Ok(Self {
            commands: Commands::new(device, 1 + capacity)?,
            backbone: Arc::clone(backbone),
            memory,
            upload: Buffer::new(device, TOKENS_AT + tokens * WIDTH * FLOAT, Place::Upload)?,
            download: Buffer::new(device, tokens * RAW * HALF, Place::Download)?,
            parts: Parts::plan(capacity).0,
            position: 0,
            capacity,
            lookahead,
            work: Work::new(1, 2 * MAX_BAND, WIDTH),
            encoded: vec![0.0; 2 * MAX_BAND],
            #[cfg(test)]
            lost: false,
            normed: vec![0.0; 2 * MAX_BAND],
            tokens: vec![0.0; tokens * WIDTH],
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn lookahead(&self) -> usize {
        self.lookahead
    }

    /// A new stream from its first frame: its first call clears the state.
    pub fn restart(&mut self, lookahead: usize) {
        self.position = 0;
        self.lookahead = lookahead;
    }

    /// Runs `spectra.len() / BINS` new frames, at most the capacity, and writes
    /// each one's decoder output, `[frame][bin][4]`, to `raw`. An error is the
    /// GPU's: this stream's state is lost with it.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn run(
        &mut self,
        weights: &Weights,
        spectra: &[Complex<f32>],
        raw: &mut [f32],
    ) -> Result<(), String> {
        let frames = spectra.len() / BINS;
        assert!((1..=self.capacity).contains(&frames) && raw.len() >= frames * BINS * 4);
        #[cfg(test)]
        if std::mem::take(&mut self.lost) {
            return Err("injected fault".into());
        }
        self.commands.idle()?;
        let p = self.position;
        let window = self.backbone.window;
        self.upload.write(
            0,
            &[
                (p % slots(window) as u64) as u32,
                (p % TAIL as u64) as u32,
                (p + 1).min(window as u64) as u32,
                0,
            ],
        );
        for f in 0..frames {
            let turn = Rotation::at(p + f as u64);
            let at = (4 + f * HEAD_DIM) * FLOAT;
            self.upload.write(at, &turn.cos);
            self.upload.write(at + HEAD_DIM / 2 * FLOAT, &turn.sin);
        }
        self.encode(weights, spectra);
        #[cfg(test)]
        crate::plugin_faults::hit(&mut self.tokens);
        self.upload
            .write(TOKENS_AT, &self.tokens[..frames * BANDS * WIDTH]);
        if self.commands.begin(frames)? {
            // SAFETY: `frames` is within the capacity the buffers hold.
            unsafe { self.record(frames) };
            self.commands.end()?;
        }
        if self.position == 0 {
            if self.commands.begin(CLEAR)? {
                self.commands.clear(&self.memory.passes);
                for kept in &self.memory.kept {
                    self.commands.clear(kept);
                }
                self.commands.barrier();
                self.commands.end()?;
            }
            self.commands.submit([CLEAR, frames])?;
        } else {
            self.commands.submit([frames])?;
        }
        self.position += frames as u64;

        let out = self.download.halves(frames * BANDS * RAW);
        for (raw, out) in raw
            .as_chunks_mut::<{ BINS * 4 }>()
            .0
            .iter_mut()
            .zip(out.as_chunks::<{ BANDS * RAW }>().0)
        {
            for (band, row) in weights.bands.iter().zip(out.as_chunks::<RAW>().0) {
                let bins = &mut raw.as_chunks_mut::<4>().0[band.start..band.end];
                for (bin, v) in bins.iter_mut().zip(row.as_chunks::<4>().0) {
                    // SAFETY: `Backbone::load` found F16C.
                    *bin = unsafe { from_half(v) };
                }
            }
        }
        Ok(())
    }

    /// The band tokens, embedded.
    #[target_feature(enable = "avx2,fma")]
    fn encode(&mut self, w: &Weights, spectra: &[Complex<f32>]) {
        let lookahead = &w.lookahead_embedding[self.lookahead * WIDTH..][..WIDTH];
        for (spectrum, frame) in spectra
            .as_chunks::<BINS>()
            .0
            .iter()
            .zip(self.tokens.as_chunks_mut::<{ BANDS * WIDTH }>().0)
        {
            for (b, x) in frame.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                let band = &w.bands[b];
                let bins = &spectrum[band.start..band.end];
                for (pair, v) in self.encoded.as_chunks_mut::<2>().0.iter_mut().zip(bins) {
                    *pair = [v.re, v.im];
                }
                let n = 2 * bins.len();
                let (gain, bias) = (&band.norm.weight, &band.norm.bias);
                layer_norm(&self.encoded[..n], gain, bias, &mut self.normed[..n]);
                band.encode
                    .apply(&self.normed, n, x, WIDTH, 1, &mut self.work);
                add(x, &w.band_embedding[b * WIDTH..(b + 1) * WIDTH]);
                add(x, lookahead);
            }
        }
    }

    fn weight(&self, offset: u64) -> u64 {
        self.backbone.weights.address + offset
    }

    fn part(&self, offset: u64) -> u64 {
        self.memory.passes.address + offset
    }

    /// `y = m · x + bias`, through GELU if `gelu`, for `tokens` vectors.
    ///
    /// # Safety
    /// As [`Gpu::record`], as every pass below.
    unsafe fn product(&self, m: &Matrix, x: Rows, y: Rows, tokens: usize, gelu: bool) {
        let push = Push::new(
            &[
                self.part(x.0),
                self.weight(m.w),
                self.weight(m.bias),
                self.part(y.0),
            ],
            &[m.cols, m.rows, tokens, x.1, y.1, usize::from(gelu)],
        );
        let groups = [
            tokens.div_ceil(PRODUCT_TOKENS),
            (4 * m.rows).div_ceil(PRODUCT_ROWS),
            1,
        ];
        // SAFETY: as this function's.
        unsafe {
            self.commands
                .dispatch(Shader::Matmul as usize, &push, groups)
        };
    }

    /// `x` takes `y1` and `y2` as `mode` says, normalized by `post`, and
    /// `normed` is `x`, normalized by `norm`.
    unsafe fn settle(&self, mode: usize, post: u64, norm: u64, tokens: usize) {
        let p = &self.parts;
        let push = Push::new(
            &[
                self.part(p.x),
                self.part(p.y1),
                self.part(p.y2),
                self.weight(post),
                self.weight(self.backbone.film),
                self.weight(norm),
                self.part(p.normed),
            ],
            &[mode],
        );
        // SAFETY: as this function's.
        unsafe {
            self.commands
                .dispatch(Shader::Norm as usize, &push, [tokens, 1, 1]);
        }
    }

    /// One stage of Mamba `s`, from `normed` to its side of `inner`.
    unsafe fn scan(&self, stage: Stage, s: &Scan, kept: &Buffer, order: Order, frames: usize) {
        let p = &self.parts;
        let side = usize::from(matches!(order, Order::Down));
        let tokens = frames * BANDS;
        // Each token's inputs and gates, one side's after the other's.
        let wide = p.wide + (side * 2 * INNER * HALF) as u64;
        let stride = INNER;
        let (convolved, projected) = (p.convolved[side], p.projected[side]);
        // SAFETY: as this function's.
        unsafe {
            match stage {
                Stage::Input => {
                    let x = (p.normed, WIDTH / 4);
                    self.product(&s.in_proj, x, (wide, stride), tokens, false);
                }
                Stage::Convolve => {
                    let push = Push::new(
                        &[
                            self.upload.address,
                            self.part(wide),
                            self.weight(s.conv),
                            kept.address,
                            self.part(convolved),
                        ],
                        &[stride, order as usize],
                    );
                    let groups = [INNER / CHANNELS, tokens, 1];
                    self.commands
                        .dispatch(Shader::Convolve as usize, &push, groups);
                }
                Stage::Project => {
                    let x = (convolved, INNER / 4);
                    let y = (projected, PROJECTED / 4);
                    self.product(&s.x_proj, x, y, tokens, false);
                }
                Stage::Scan => {
                    let push = Push::new(
                        &[
                            self.part(convolved),
                            self.part(projected),
                            self.part(wide + (INNER * HALF) as u64),
                            self.weight(s.w),
                            kept.address + PAST_INPUTS as u64,
                            self.part(p.inner + (side * INNER * HALF) as u64),
                        ],
                        &[stride, 2 * INNER / 4, order as usize, frames],
                    );
                    let sequences = if matches!(order, Order::Time) {
                        BANDS
                    } else {
                        frames
                    };
                    let groups = [INNER / CHANNELS, sequences, 1];
                    self.commands.dispatch(Shader::Scan as usize, &push, groups);
                }
            }
        }
    }

    /// A transformer layer from its normalized input on, along time if `kept`
    /// holds its past, else across the bands; `next` settles what follows.
    unsafe fn transform(
        &self,
        layer: &Layer,
        kept: Option<&Buffer>,
        frames: usize,
        next: (usize, u64),
    ) {
        let (p, c) = (&self.parts, &self.commands);
        let tokens = frames * BANDS;
        let width = WIDTH / 4;
        let (normed, y1) = ((p.normed, width), (p.y1, width));
        let (qkv, hidden) = ((p.wide, 3 * width), (p.wide, FFN / 4));
        // SAFETY: as this function's.
        unsafe {
            self.product(&layer.qkv, normed, qkv, tokens, false);
            c.barrier();
            if let Some(kept) = kept {
                let size = past_size(self.backbone.window) as u64;
                let values = kept.address + size;
                let past = [
                    self.upload.address,
                    self.part(p.wide),
                    kept.address,
                    values,
                    values + size,
                    self.part(p.inner),
                ];
                let push = Push::new(&past[..5], &[qkv.1]);
                c.dispatch(Shader::Remember as usize, &push, [tokens, 1, 1]);
                c.barrier();
                let push = Push::new(&past, &[qkv.1, frames]);
                let groups = [BANDS, HEADS, 1];
                c.dispatch(self.backbone.attend as usize, &push, groups);
            } else {
                let push = Push::new(&[self.part(p.wide), self.part(p.inner)], &[qkv.1]);
                c.dispatch(Shader::Across as usize, &push, [frames, HEADS, 1]);
            }
            c.barrier();
            self.product(&layer.proj, (p.inner, width), y1, tokens, false);
            c.barrier();
            self.settle(ADD | NORM, 0, layer.norm2, tokens);
            c.barrier();
            self.product(&layer.ffn1, normed, hidden, tokens, true);
            c.barrier();
            self.product(&layer.ffn2, hidden, y1, tokens, false);
            c.barrier();
            self.settle(ADD | next.0, 0, next.1, tokens);
            c.barrier();
        }
    }

    /// Both Mambas of a block, from `normed`, `x` as it is.
    unsafe fn mix(&self, m: &Mixer, kept: &Buffer, frames: usize, next: (usize, u64)) {
        let (p, c) = (&self.parts, &self.commands);
        let tokens = frames * BANDS;
        let width = WIDTH / 4;
        let (inner, normed) = ((p.inner, 2 * INNER / 4), (p.normed, width));
        let (y1, y2) = ((p.y1, width), (p.y2, width));
        // SAFETY: as this function's.
        unsafe {
            for stage in STAGES {
                self.scan(stage, &m.time, kept, Order::Time, frames);
                c.barrier();
            }
            self.product(&m.time_out, inner, y1, tokens, false);
            self.product(&m.time_x, normed, y2, tokens, false);
            c.barrier();
            self.settle(ADD | ADD2 | POST, m.time_norm, 0, tokens);
            c.barrier();
            for stage in STAGES {
                self.scan(stage, &m.forward, kept, Order::Up, frames);
                self.scan(stage, &m.backward, kept, Order::Down, frames);
                c.barrier();
            }
            self.product(&m.band_out, inner, y1, tokens, false);
            self.product(&m.band_x, normed, y2, tokens, false);
            c.barrier();
            self.settle(ADD | ADD2 | POST | next.0, m.band_norm, next.1, tokens);
            c.barrier();
        }
    }

    /// The whole call: from the uploaded tokens to the downloaded outputs.
    ///
    /// # Safety
    /// `frames` must be at most the capacity: the passes write that many.
    unsafe fn record(&self, frames: usize) {
        let (p, c, backbone) = (&self.parts, &self.commands, &self.backbone);
        let tokens = frames * BANDS;
        let size = tokens * WIDTH * FLOAT;
        c.copy(
            &self.upload,
            TOKENS_AT as u64,
            &self.memory.passes,
            p.x,
            size,
        );
        c.barrier();
        // What a block reads of `x`: normalized, or as it is; the decoders
        // each by a norm of its band's.
        let entry = |i: usize| match backbone.blocks.get(i) {
            Some(Block::Attention { time, .. }) => (NORM, time.norm1),
            Some(Block::Mamba(_)) => (0, 0),
            None => (FILM | NORM | BANDED, backbone.head_norms),
        };
        let (mode, norm) = entry(0);
        // SAFETY: `frames` is at most the capacity, so every pass stays in the
        // parts `Parts::plan` sized for it; the products' tokens past the last
        // are not written.
        unsafe {
            self.settle(mode, 0, norm, tokens);
            c.barrier();
            for (i, (block, kept)) in backbone.blocks.iter().zip(&self.memory.kept).enumerate() {
                let next = entry(i + 1);
                match block {
                    Block::Attention { time, band } => {
                        self.transform(time, Some(kept), frames, (NORM, band.norm1));
                        self.transform(band, None, frames, next);
                    }
                    Block::Mamba(m) => self.mix(m, kept, frames, next),
                }
            }
            // A band's tokens lie `BANDS` apart, one a frame.
            let of = |part: u64, b: usize, width: usize| -> Rows {
                (part + (b * width * HALF) as u64, BANDS * width / 4)
            };
            for (b, (hidden, _)) in backbone.heads.iter().enumerate() {
                let (x, y) = (of(p.normed, b, WIDTH), of(p.wide, b, WIDTH));
                self.product(hidden, x, y, frames, true);
            }
            c.barrier();
            for (b, (_, out)) in backbone.heads.iter().enumerate() {
                let (x, y) = (of(p.wide, b, WIDTH), of(p.raw, b, RAW));
                self.product(out, x, y, frames, false);
            }
            c.barrier();
        }
        c.copy(
            &self.memory.passes,
            p.raw,
            &self.download,
            0,
            tokens * RAW * HALF,
        );
        c.barrier();
    }
}
