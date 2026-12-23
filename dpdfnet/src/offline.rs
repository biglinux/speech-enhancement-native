//! Whole-recording enhancement on several threads, for converters rather than
//! live audio.
//!
//! Every channel runs through the network as a pipeline: the stages of
//! `Model::into_stages` are spread over threads,
//! and while a later stage works on hop t an earlier one already works on hop
//! t+1. Each stage keeps only its own state and does the same arithmetic in the
//! same order, so the output is bit-identical to the LADSPA plugin for any
//! thread count. The recording is preceded by its opening half second played
//! backwards, the lead-in the converters put in front of the plugin.
//!
//! With `speech_only`, the writer also hears the raw input and keeps the enhanced
//! audio only where speech is heard ([`SpeechOnly`], at the sensitivity level it
//! gives), for finding pauses.
use crate::{
    AudioProcessor, Bundle, HOP, Result,
    audio::{Analysis, DRAIN_HOP, LATENCY, Silence, Step, Synthesis},
    model::{Frame, Stage},
};
use firered_vad::SpeechOnly;
use ops::DenormalGuard;
use std::{
    collections::VecDeque,
    io::{ErrorKind, Read, Write},
    sync::{
        Arc,
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, Scope},
};

/// Opening samples played backwards in front of the recording.
pub const LEAD_IN: usize = 24_000;
/// Samples per message between the reader, the channels and the writer.
const BLOCK: usize = 50 * HOP;

enum Hop {
    Frame(Box<Frame>),
    /// End of the recording, with its length in samples.
    End(usize),
}

enum Output {
    Samples(usize, Vec<f32>),
    End(usize),
}

type Sink = SyncSender<Result<Output>>;

/// Reads interleaved f32 little-endian 48 kHz frames until end of input and
/// writes the enhanced frames, same length and channel count, without the
/// plugin's latency. Each channel gets `threads / channels` stage threads. After a
/// failed write it returns once `input` gives more or ends.
///
/// # Errors
/// If `channels` or `threads` is 0, `speech_only` is outside 1 to 5, or reading,
/// processing or writing fails, or a thread cannot start.
pub fn enhance(
    bundle: &Arc<Bundle>,
    input: impl Read + Send,
    mut output: impl Write,
    channels: usize,
    threads: usize,
    attenuation_db: f32,
    speech_only: Option<u8>,
) -> Result<()> {
    if channels == 0 || threads == 0 {
        return Err("channels and threads must be at least 1".into());
    }
    if speech_only.is_some_and(|level| !(1..=5).contains(&level)) {
        return Err("the voice sensitivity must be 1 to 5".into());
    }
    let groups = (threads / channels).max(1);
    let cpus = ops::cpus::by_speed().0;
    thread::scope(|scope| {
        let (out_tx, out_rx) = mpsc::sync_channel(4 * channels);
        let mut feeds = Vec::with_capacity(channels);
        for channel in 0..channels {
            let (feed_tx, feed_rx) = mpsc::sync_channel(4);
            feeds.push(feed_tx);
            // Stage threads of every channel take the best CPUs in turn. With one thread
            // the scheduler places it, so that several files at once do not share a core.
            let pins: Vec<Option<usize>> = (0..groups)
                .map(|g| match cpus.len() {
                    0 => None,
                    _ if threads == 1 => None,
                    n => Some(cpus[(channel * groups + g) % n]),
                })
                .collect();
            start_channel(
                scope,
                bundle,
                channel,
                &pins,
                attenuation_db,
                feed_rx,
                &out_tx,
            )?;
        }
        let errors = out_tx.clone();
        drop(out_tx);
        // Unbounded: the stages bound how far the reader runs ahead.
        let (raw_tx, raw_rx) = mpsc::channel();
        let raw_tx = speech_only.is_some().then_some(raw_tx);
        spawn(scope, move || {
            if let Err(e) = read(input, &feeds, raw_tx.as_ref()) {
                let _ = errors.send(Err(e));
            }
        })?;
        let speech = speech_only.map(|level| Speech {
            filters: (0..channels)
                .map(|_| SpeechOnly::with_sensitivity(level))
                .collect(),
            raw: vec![VecDeque::new(); channels],
            blocks: raw_rx,
        });
        write(&mut output, channels, &out_rx, speech)
    })
}

fn start_channel<'scope>(
    scope: &'scope Scope<'scope, '_>,
    bundle: &Arc<Bundle>,
    channel: usize,
    pins: &[Option<usize>],
    attenuation_db: f32,
    feed: Receiver<Option<Vec<f32>>>,
    out: &Sink,
) -> Result<()> {
    // Activate, then the control of the first run, as the plugin sees them.
    let mut processor = AudioProcessor::new(bundle.clone())?;
    processor.reset();
    processor.set_attenuation_db(attenuation_db);
    let (analysis, model, synthesis, dry_mix) = processor.into_parts();
    let stages = group(model.into_stages(), pins.len());
    let (free_tx, free_rx) = mpsc::sync_channel(stages.len() + 3);
    let (first_tx, mut rx) = mpsc::sync_channel(1);
    let errors = out.clone();
    let frames = stages.len() + 3;
    spawn(scope, move || {
        let result = source(feed, analysis, dry_mix, frames, &free_rx, &first_tx);
        report(result, &errors);
    })?;
    for (i, mut stages) in stages.into_iter().enumerate() {
        let (tx, next_rx) = mpsc::sync_channel(1);
        let input = std::mem::replace(&mut rx, next_rx);
        let cpu = pins.get(i).copied().flatten();
        spawn(scope, move || {
            if let Some(cpu) = cpu {
                ops::cpus::pin(&[cpu]);
            }
            let _denormals = DenormalGuard::new();
            while let Ok(hop) = input.recv() {
                if let Hop::Frame(mut frame) = hop {
                    if !frame.rest {
                        for stage in &mut stages {
                            stage.run(&mut frame);
                        }
                    }
                    if tx.send(Hop::Frame(frame)).is_err() {
                        return;
                    }
                } else if tx.send(hop).is_err() {
                    return;
                }
            }
        })?;
    }
    let out = out.clone();
    spawn(scope, move || {
        let result = sink(channel, &rx, synthesis, &free_tx, &out);
        report(result, &out);
    })
}

/// [`Scope::spawn`], but a thread that cannot start is an error, not a panic.
fn spawn<'scope>(
    scope: &'scope Scope<'scope, '_>,
    body: impl FnOnce() + Send + 'scope,
) -> Result<()> {
    thread::Builder::new()
        .spawn_scoped(scope, body)
        .map_err(|e| format!("starting a thread: {e}"))?;
    Ok(())
}

/// Stage threads to use by default: one per physical core of the fastest kind,
/// at most 256.
pub fn default_threads() -> usize {
    let n = match ops::cpus::by_speed().1 {
        0 => thread::available_parallelism().map_or(1, usize::from),
        n => n,
    };
    n.min(256)
}

fn report(result: Result<()>, out: &Sink) {
    if let Err(e) = result {
        let _ = out.send(Err(e));
    }
}

/// Splits the stages into at most `groups` runs of neighbours, keeping the
/// costliest run as cheap as possible.
fn group(stages: Vec<Stage>, groups: usize) -> Vec<Vec<Stage>> {
    let costs: Vec<u32> = stages.iter().map(Stage::cost).collect();
    let runs = |cap: u32| {
        let mut runs = 1;
        let mut sum = 0;
        for &c in &costs {
            if sum + c > cap {
                runs += 1;
                sum = 0;
            }
            sum += c;
        }
        runs
    };
    let mut cap = costs.iter().copied().max().unwrap_or(0);
    while runs(cap) > groups {
        cap += 1;
    }
    let mut out = vec![Vec::new()];
    let mut sum = 0;
    for (stage, c) in stages.into_iter().zip(costs) {
        if sum + c > cap {
            out.push(Vec::new());
            sum = 0;
        }
        sum += c;
        if let Some(run) = out.last_mut() {
            run.push(stage);
        }
    }
    out
}

/// Lead-in, recording and latency padding, hop by hop through the analysis.
fn source(
    feed: Receiver<Option<Vec<f32>>>,
    mut analysis: Analysis,
    dry_mix: f32,
    frames: usize,
    free: &Receiver<Box<Frame>>,
    first: &SyncSender<Hop>,
) -> Result<()> {
    let _denormals = DenormalGuard::new();
    let mut spare: Vec<Box<Frame>> = (0..frames).map(|_| Box::default()).collect();
    let mut pending: Vec<f32> = Vec::with_capacity(BLOCK + LEAD_IN + HOP);
    let mut head: Option<Vec<f32>> = Some(Vec::with_capacity(LEAD_IN));
    let mut length = 0;
    let mut silence = Silence::default();
    let mut push = |samples: &[f32], pending: &mut Vec<f32>| -> Result<bool> {
        pending.extend(samples.iter().map(|&x| plugin_guard::input_sample(x)));
        let mut used = 0;
        while pending.len() - used >= HOP {
            let Some(mut frame) = spare.pop().or_else(|| free.recv().ok()) else {
                return Ok(false);
            };
            let hop = &pending[used..used + HOP];
            let step = silence.step(hop);
            let heard: &[f32] = match step {
                Step::Drain => &DRAIN_HOP,
                Step::Run | Step::Rest => hop,
            };
            let spec = analysis.run(heard).ok_or("the FFT failed")?;
            frame.rest = matches!(step, Step::Rest);
            if frame.rest {
                frame.spec.fill(0.0);
            } else {
                frame.spec.copy_from_slice(spec);
            }
            frame.dry_mix = dry_mix;
            if first.send(Hop::Frame(frame)).is_err() {
                return Ok(false);
            }
            used += HOP;
        }
        pending.drain(..used);
        Ok(true)
    };
    loop {
        // A closed feed means the reader failed; it reports why.
        let Ok(block) = feed.recv() else {
            return Ok(());
        };
        let ended = block.is_none();
        let block = block.unwrap_or_default();
        length += block.len();
        if let Some(h) = &mut head {
            h.extend_from_slice(&block);
            if h.len() < LEAD_IN && !ended {
                continue;
            }
            let mut lead: Vec<f32> = h[..LEAD_IN.min(h.len())].to_vec();
            lead.resize(LEAD_IN, 0.0);
            lead.reverse();
            if !push(&lead, &mut pending)? || !push(h, &mut pending)? {
                return Ok(());
            }
            head = None;
        } else if !push(&block, &mut pending)? {
            return Ok(());
        }
        if ended {
            if !push(&[0.0; LATENCY], &mut pending)? {
                return Ok(());
            }
            let _ = first.send(Hop::End(length));
            return Ok(());
        }
    }
}

/// Synthesis and the plugin's one-hop output delay. Drops the lead-in and the
/// latency, and holds back the last hop until the length is known.
fn sink(
    channel: usize,
    hops: &Receiver<Hop>,
    mut synthesis: Synthesis,
    free: &SyncSender<Box<Frame>>,
    out: &Sink,
) -> Result<()> {
    let _denormals = DenormalGuard::new();
    let mut skip = LEAD_IN + LATENCY;
    let mut sent = 0;
    let mut block = Vec::with_capacity(BLOCK + 2 * HOP);
    let mut hop = [0.0f32; HOP];
    let mut emit = |samples: &[f32], block: &mut Vec<f32>| {
        let dropped = skip.min(samples.len());
        skip -= dropped;
        block.extend_from_slice(&samples[dropped..]);
    };
    // The plugin emits a hop's result while it reads the next one.
    emit(&hop, &mut block);
    while let Ok(next) = hops.recv() {
        match next {
            Hop::Frame(frame) => {
                if !synthesis.run(&frame.spec, &mut hop) {
                    return Err(format!("processing fault in channel {channel}"));
                }
                let _ = free.send(frame);
                emit(&hop, &mut block);
                if block.len() >= BLOCK + HOP {
                    let ready: Vec<f32> = block.drain(..block.len() - HOP).collect();
                    sent += ready.len();
                    if out.send(Ok(Output::Samples(channel, ready))).is_err() {
                        return Ok(());
                    }
                }
            }
            Hop::End(length) => {
                block.truncate(length.saturating_sub(sent));
                let _ = out.send(Ok(Output::Samples(channel, block)));
                let _ = out.send(Ok(Output::End(length)));
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Reads until `buf` is full or the input ends; returns the bytes read.
fn fill(input: &mut impl Read, buf: &mut [u8]) -> Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match input.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(format!("reading the input: {e}")),
        }
    }
    Ok(filled)
}

fn read(
    mut input: impl Read,
    feeds: &[SyncSender<Option<Vec<f32>>>],
    raw: Option<&mpsc::Sender<Vec<Vec<f32>>>>,
) -> Result<()> {
    let frame = 4 * feeds.len();
    let mut bytes = vec![0u8; frame * BLOCK];
    loop {
        let n = fill(&mut input, &mut bytes)?;
        if n % frame != 0 {
            return Err("the input ends inside a frame".into());
        }
        let blocks: Vec<Vec<f32>> = (0..feeds.len())
            .map(|channel| {
                bytes[..n]
                    .chunks_exact(frame)
                    .map(|f| {
                        let s = &f[4 * channel..4 * channel + 4];
                        f32::from_le_bytes([s[0], s[1], s[2], s[3]])
                    })
                    .collect()
            })
            .collect();
        // The writer must hold the raw samples before their enhanced ones can reach it.
        if let Some(raw) = raw
            && raw.send(blocks.clone()).is_err()
        {
            return Ok(());
        }
        for (feed, samples) in feeds.iter().zip(blocks) {
            if feed.send(Some(samples)).is_err() {
                return Ok(());
            }
        }
        if n < bytes.len() {
            for feed in feeds {
                let _ = feed.send(None);
            }
            return Ok(());
        }
    }
}

/// The writer's speech-only state: one filter and the raw samples not yet paired
/// with their enhanced ones, per channel.
struct Speech {
    filters: Vec<SpeechOnly>,
    raw: Vec<VecDeque<f32>>,
    blocks: Receiver<Vec<Vec<f32>>>,
}

impl Speech {
    /// Filters the next `clean` samples of `channel` against the raw input.
    fn filter(&mut self, channel: usize, clean: &[f32], out: &mut Vec<f32>) -> Result<()> {
        while self.raw[channel].len() < clean.len() {
            let blocks = self
                .blocks
                .recv()
                .map_err(|_| "the input stopped unexpectedly")?;
            for (queue, block) in self.raw.iter_mut().zip(blocks) {
                queue.extend(block);
            }
        }
        let raw: Vec<f32> = self.raw[channel].drain(..clean.len()).collect();
        self.filters[channel].push(&raw, clean, out);
        Ok(())
    }
}

fn write(
    output: &mut impl Write,
    channels: usize,
    results: &Receiver<Result<Output>>,
    mut speech: Option<Speech>,
) -> Result<()> {
    let mut queues = vec![VecDeque::<f32>::new(); channels];
    let mut ready = vec![Vec::<f32>::new(); channels];
    let mut length = None;
    let mut ended = 0;
    let mut written = 0;
    let mut bytes = Vec::new();
    let mut send = |ready: &mut [Vec<f32>], written: &mut usize| -> Result<()> {
        // Every channel's filter releases the same number of samples.
        let take = ready.iter().map(Vec::len).min().unwrap_or(0);
        bytes.clear();
        for i in 0..take {
            for column in ready.iter() {
                bytes.extend_from_slice(&column[i].to_le_bytes());
            }
        }
        ready.iter_mut().for_each(|column| {
            column.drain(..take);
        });
        output
            .write_all(&bytes)
            .map_err(|e| format!("writing the output: {e}"))?;
        *written += take;
        Ok(())
    };
    while ended < channels {
        match results
            .recv()
            .map_err(|_| "the enhancement threads stopped unexpectedly")??
        {
            Output::Samples(channel, samples) => queues[channel].extend(samples),
            Output::End(n) => {
                length = Some(n);
                ended += 1;
            }
        }
        let take = queues.iter().map(VecDeque::len).min().unwrap_or(0);
        for (channel, queue) in queues.iter_mut().enumerate() {
            let clean = queue.drain(..take);
            match &mut speech {
                Some(speech) => {
                    let clean: Vec<f32> = clean.collect();
                    speech.filter(channel, &clean, &mut ready[channel])?;
                }
                None => ready[channel].extend(clean),
            }
        }
        send(&mut ready, &mut written)?;
    }
    if let Some(speech) = &mut speech {
        for (filter, column) in speech.filters.iter_mut().zip(&mut ready) {
            filter.finish(column);
        }
        send(&mut ready, &mut written)?;
    }
    if length != Some(written) {
        return Err("the enhancement ended early".into());
    }
    output
        .flush()
        .map_err(|e| format!("writing the output: {e}"))
}
