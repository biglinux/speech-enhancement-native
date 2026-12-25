//! Who speaks when in a recording, among speakers whose voice samples are known,
//! and a track per speaker. pyannote's segmentation tells, in 10 s windows every
//! 2.5 s, how many speak and when they overlap; the speaker embedding of each
//! window's speakers names them, or leaves unnamed someone not enrolled;
//! VoxLock extracts each speaker only where they talk over someone, so the
//! track elsewhere is the recording itself.

use crate::{Model, Voice, isolate};
use pyannote_segmentation::{CLASSES, FIELD, FRAMES, POWERSET, STEP, WINDOW, segment};

/// Samples per frame of [`Diarization::talks`].
pub const FRAME: usize = STEP;
/// Samples between windows: 2.5 s, which costs a quarter of pyannote's 1 s and
/// gave 22.5% diarization error against 21.8% on an AMI meeting.
const HOP: usize = 40_000;
/// Windows per call of the segmentation.
const BATCH: usize = 8;
/// The least a window's speaker must talk alone to be named: 0.5 s.
const ALONE: usize = 8_000;
/// Context VoxLock takes before an overlap, to lock onto the voice: 1 s, which
/// gave the tracks of 3 s on an AMI meeting in half the time.
const LEAD: usize = 16_000;
/// Cross-fade between the recording and VoxLock's extraction: 50 ms.
const FADE: usize = 800;
/// Clusters merge while their centroids' cosine is this or more.
const MERGE: f32 = 0.6;
/// Windows a cluster needs to stand for a speaker.
const BIG: usize = 10;
/// The least cosine of a known voice to the cluster it claims, and to a window
/// outside every such cluster.
const CLAIM: f32 = 0.5;

pub struct Diarization {
    /// Per speaker, whether they talk in each frame of [`FRAME`] samples.
    pub talks: Vec<Vec<bool>>,
    /// Per speaker, the recording with them alone: the recording where they talk
    /// alone, VoxLock's extraction where they talk over someone, silence
    /// elsewhere.
    pub tracks: Vec<Vec<f32>>,
}

/// Maps `0..n` on `threads` threads, each taking the next index when it is free,
/// since items differ in cost; results come back in order.
fn parallel<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = std::thread::scope(|s| {
        let runs: Vec<_> = (0..threads.clamp(1, n.max(1)))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            return mine;
                        }
                        mine.push((i, f(i)));
                    }
                })
            })
            .collect();
        runs.into_iter()
            .flat_map(|h| h.join().expect("a diarization thread panicked"))
            .collect()
    });
    out.sort_unstable_by_key(|(i, _)| *i);
    out.into_iter().map(|(_, v)| v).collect()
}

/// Who speaks when in `audio`, 16 kHz, among the speakers of `voices` and their
/// `samples` (each at least 3 s), on `threads` threads.
///
/// # Errors
/// If `audio` holds a sample that is not finite or beyond ±1e10, or for what
/// [`Model::embed`] and [`isolate`] refuse.
///
/// # Panics
/// If `voices` and `samples` differ in length.
pub fn diarize(
    model: &Model,
    voices: &[Voice],
    samples: &[&[f32]],
    audio: &[f32],
    threads: usize,
) -> Result<Diarization, String> {
    assert_eq!(voices.len(), samples.len());
    crate::check_samples("the recording", audio)?;
    let known = samples
        .iter()
        .map(|s| model.embed(s))
        .collect::<Result<Vec<_>, _>>()?;
    let n = audio.len();
    let starts: Vec<usize> = (0..n.saturating_sub(WINDOW).div_ceil(HOP) + 1)
        .map(|i| (i * HOP).min(n.saturating_sub(WINDOW)))
        .collect();
    let window = |a: usize| {
        let mut w = vec![0.0; WINDOW];
        let end = (a + WINDOW).min(n);
        w[..end - a].copy_from_slice(&audio[a..end]);
        w
    };

    // The classes of each window's frames.
    let batches = parallel(starts.len().div_ceil(BATCH), threads, |b| {
        let first = b * BATCH;
        let these = &starts[first..(first + BATCH).min(starts.len())];
        let wav: Vec<f32> = these.iter().flat_map(|&a| window(a)).collect();
        let mut logp = vec![0.0; these.len() * FRAMES * CLASSES];
        segment(&wav, &mut logp);
        logp.as_chunks::<CLASSES>()
            .0
            .iter()
            .map(|r| {
                (0..CLASSES)
                    .max_by(|&i, &j| r[i].total_cmp(&r[j]))
                    .unwrap_or(0)
            })
            .collect::<Vec<usize>>()
    });
    let classes: Vec<usize> = batches.into_iter().flatten().collect();

    // The embedding of each window's speakers' lone speech; `None` for one that
    // talks alone too little to tell.
    let jobs: Vec<(usize, usize)> = (0..starts.len())
        .flat_map(|w| (0..3).map(move |k| (w, k)))
        .collect();
    let embeddings = parallel(jobs.len(), threads, |j| {
        let (w, k) = jobs[j];
        let mut lone = Vec::new();
        for f in 0..FRAMES {
            if POWERSET[classes[w * FRAMES + f]] == std::array::from_fn(|i| i == k) {
                // Each frame's own hop of samples, at the centre of what it hears.
                let at = starts[w] + f * STEP + (FIELD - STEP) / 2;
                lone.extend_from_slice(&audio[at.min(n)..(at + STEP).min(n)]);
            }
        }
        if lone.len() < ALONE {
            return Ok(None);
        }
        model.embed(&lone).map(Some)
    })
    .into_iter()
    .collect::<Result<Vec<_>, String>>()?;
    let names = name(&known, &embeddings);

    // Per frame of the recording: each speaker's activation over the windows
    // that cover it, and the mean number of speakers they hear.
    let frames = n.div_ceil(FRAME);
    let speakers = known.len();
    let (mut score, mut cover, mut count) = (
        vec![0.0f32; frames * speakers],
        vec![0u32; frames],
        vec![0u32; frames],
    );
    for (w, &a) in starts.iter().enumerate() {
        for f in 0..FRAMES {
            let g = (a + f * STEP + FIELD / 2) / FRAME;
            if g >= frames || a + f * STEP >= n {
                continue;
            }
            let who = POWERSET[classes[w * FRAMES + f]];
            cover[g] += 1;
            count[g] += who.iter().filter(|&&v| v).count() as u32;
            let mut seen = vec![false; speakers];
            for k in 0..3 {
                if let (true, Some(s)) = (who[k], names[w * 3 + k]) {
                    seen[s] = true;
                }
            }
            for (s, v) in seen.into_iter().enumerate() {
                score[g * speakers + s] += f32::from(u8::from(v));
            }
        }
    }
    // As pyannote does: the frame's speakers are the rounded mean count of them,
    // those with the most activation.
    let mut talks = vec![vec![false; frames]; speakers];
    // How many speakers each frame hears, the unnamed ones included.
    let mut heard = vec![0usize; frames];
    for g in 0..frames {
        if cover[g] == 0 {
            continue;
        }
        let k = (f64::from(count[g]) / f64::from(cover[g])).round() as usize;
        heard[g] = k;
        let row = &score[g * speakers..(g + 1) * speakers];
        let mut order: Vec<usize> = (0..speakers).collect();
        order.sort_by(|&i, &j| row[j].total_cmp(&row[i]));
        for &s in order.iter().take(k) {
            if row[s] > 0.0 {
                talks[s][g] = true;
            }
        }
    }
    // Overlapped wherever two speakers talk, named or not: VoxLock then
    // extracts the named one instead of the mixture being copied.
    let overlap: Vec<bool> = heard.iter().map(|&k| k >= 2).collect();

    let mut tracks = Vec::with_capacity(speakers);
    for s in 0..speakers {
        let mut alone = vec![0.0f32; n];
        let mut over = vec![0.0f32; n];
        for g in 0..frames {
            if talks[s][g] {
                let dst = if overlap[g] { &mut over } else { &mut alone };
                dst[g * FRAME..((g + 1) * FRAME).min(n)].fill(1.0);
            }
        }
        let (alone, over) = (smooth(&alone), smooth(&over));
        let mut track: Vec<f32> = audio.iter().zip(&alone).map(|(x, a)| x * a).collect();
        // VoxLock over each run of this speaker's overlaps, with its lead-in.
        let mut i = 0;
        while i < n {
            if over[i] == 0.0 {
                i += 1;
                continue;
            }
            // Overlaps closer than the lead-in share one run.
            let mut end = i;
            loop {
                while end < n && over[end] > 0.0 {
                    end += 1;
                }
                match over[end..(end + LEAD).min(n)].iter().position(|&v| v > 0.0) {
                    Some(gap) => end += gap,
                    None => break,
                }
            }
            let (a, b) = (i.saturating_sub(LEAD), (end + FADE).min(n));
            let part = isolate(model, &voices[s], &audio[a..b], threads)?;
            for (t, v) in (a..b).zip(part) {
                track[t] += over[t] * v;
            }
            i = end;
        }
        tracks.push(track);
    }
    Ok(Diarization { talks, tracks })
}

type Embedding = [f32; crate::EMBEDDING];

fn cos(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Names each embedding by the known voice it is nearest to, or `None` where it
/// is nearer someone unknown, or, outside the clusters the known voices claim,
/// less like the voice than [`CLAIM`]: a guest too brief for a big cluster has
/// nothing else to stand for them. The embeddings are clustered first; each
/// known voice claims the big cluster most like it, and every other big cluster
/// stands for an unknown speaker, however close to a known voice: with each
/// window taking its nearest known voice, an AMI speaker not enrolled passed in
/// a track at 0 dB.
fn name(known: &[Embedding], embeddings: &[Option<Embedding>]) -> Vec<Option<usize>> {
    let (at, present): (Vec<usize>, Vec<&Embedding>) = embeddings
        .iter()
        .enumerate()
        .filter_map(|(i, e)| Some((i, e.as_ref()?)))
        .unzip();
    let mut big = cluster(&present);
    big.retain(|(_, members)| members.len() >= BIG);
    let mut claimed = vec![false; big.len()];
    for v in known {
        let best = (0..big.len()).max_by(|&i, &j| cos(v, &big[i].0).total_cmp(&cos(v, &big[j].0)));
        if let Some(i) = best.filter(|&i| cos(v, &big[i].0) >= CLAIM) {
            claimed[i] = true;
        }
    }
    let mut unknown: Vec<&[f32]> = Vec::new();
    let mut in_claimed = vec![false; embeddings.len()];
    for ((centroid, members), claimed) in big.iter().zip(claimed) {
        if claimed {
            members.iter().for_each(|&m| in_claimed[at[m]] = true);
        } else {
            unknown.push(centroid);
        }
    }
    embeddings
        .iter()
        .zip(in_claimed)
        .map(|(e, in_claimed)| {
            let e = e.as_ref()?;
            let (best, sim) = known
                .iter()
                .enumerate()
                .map(|(i, v)| (i, cos(e, v)))
                .max_by(|a, b| a.1.total_cmp(&b.1))?;
            let floor = if in_claimed { f32::MIN } else { CLAIM };
            let stranger = unknown.iter().map(|u| cos(e, u)).fold(floor, f32::max);
            (sim >= stranger).then_some(best)
        })
        .collect()
}

/// Centroid-linkage agglomerative clustering on cosine, merging while two
/// clusters' centroids score [`MERGE`] or more: each cluster's unit centroid and
/// the indices of its embeddings.
fn cluster(embeddings: &[&Embedding]) -> Vec<(Vec<f32>, Vec<usize>)> {
    let unit = |v: &[f32]| {
        let norm = cos(v, v).sqrt();
        v.iter().map(|x| x / norm).collect::<Vec<f32>>()
    };
    let mut sums: Vec<Option<(Vec<f32>, Vec<usize>)>> = embeddings
        .iter()
        .enumerate()
        .map(|(i, e)| Some((e.to_vec(), vec![i])))
        .collect();
    let mut centroids: Vec<Vec<f32>> = embeddings.iter().map(|e| e.to_vec()).collect();
    // Each cluster's nearest other cluster, recomputed when it changes.
    let nearest = |i: usize, centroids: &[Vec<f32>], sums: &[Option<(Vec<f32>, Vec<usize>)>]| {
        (0..centroids.len())
            .filter(|&j| j != i && sums[j].is_some())
            .map(|j| (cos(&centroids[i], &centroids[j]), j))
            .max_by(|a, b| a.0.total_cmp(&b.0))
    };
    let mut near: Vec<Option<(f32, usize)>> = (0..centroids.len())
        .map(|i| nearest(i, &centroids, &sums))
        .collect();
    while let Some((i, (_, j))) = near
        .iter()
        .enumerate()
        .filter(|(i, _)| sums[*i].is_some())
        .filter_map(|(i, n)| n.map(|n| (i, n)))
        .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
        .filter(|(_, (sim, _))| *sim >= MERGE)
    {
        let (sj, mut mj) = sums[j].take().expect("a live cluster");
        let (si, mi) = sums[i].as_mut().expect("a live cluster");
        si.iter_mut().zip(&sj).for_each(|(a, b)| *a += b);
        mi.append(&mut mj);
        centroids[i] = unit(si);
        near[j] = None;
        near[i] = nearest(i, &centroids, &sums);
        for k in 0..centroids.len() {
            if k == i || sums[k].is_none() {
                continue;
            }
            let to_i = cos(&centroids[k], &centroids[i]);
            match near[k] {
                Some((_, t)) if t == i || t == j => near[k] = nearest(k, &centroids, &sums),
                Some((best, _)) if to_i <= best => {}
                _ => near[k] = Some((to_i, i)),
            }
        }
    }
    sums.into_iter()
        .zip(centroids)
        .filter_map(|(s, c)| s.map(|(_, members)| (c, members)))
        .collect()
}

/// `g` averaged over [`FADE`] samples centred on each: gates that ramp in and out.
fn smooth(g: &[f32]) -> Vec<f32> {
    let mut sum = vec![0.0f64; g.len() + 1];
    for (i, &v) in g.iter().enumerate() {
        sum[i + 1] = sum[i] + f64::from(v);
    }
    (0..g.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(FADE / 2), (i + FADE / 2).min(g.len()));
            ((sum[b] - sum[a]) / FADE as f64) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{skipped, synthetic_embedder, synthetic_speech};

    /// A recording too short for any big cluster names a window only as like
    /// the enrolled voice as a claimed cluster must be: another speaker's stays
    /// unnamed, the enrolled one's is named.
    #[test]
    fn short_recording_names_only_the_voice() {
        let mut voice = [0.0f32; crate::EMBEDDING];
        voice[0] = 1.0;
        let mut other = [0.0f32; crate::EMBEDDING];
        other[1] = 1.0;
        let named = name(&[voice], &[Some(voice), Some(other), None]);
        assert_eq!(named, [Some(0), None, None]);
    }

    /// `n` unit vectors scattered around axis `axis`, deterministically.
    fn around(axis: usize, n: usize, seed: u32) -> Vec<Embedding> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                let mut v = [0.0f32; crate::EMBEDDING];
                for x in &mut v {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *x = ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.08;
                }
                v[axis] += 1.0;
                let norm = cos(&v, &v).sqrt();
                v.map(|x| x / norm)
            })
            .collect()
    }

    /// `seconds` of silence, the test speech at 16 kHz, and that silence again.
    fn speech_between_silences(seconds: usize) -> Vec<f32> {
        let high = crate::tests::recorded_speech();
        let mut audio = vec![0.0; seconds * crate::SAMPLE_RATE];
        let mut speech = Vec::new();
        ops::resample::Down3::new(high.len()).process(&high, &mut speech);
        audio.extend_from_slice(&speech);
        audio.resize(audio.len() + seconds * crate::SAMPLE_RATE, 0.0);
        audio
    }

    // A recording shorter than a window, with one enrolled speaker who talks
    // between silences: the track is the recording where they talk and silence
    // elsewhere, past the fade at each change.
    #[test]
    fn lone_speaker_keeps_the_recording() {
        if skipped() {
            return;
        }
        let model = synthetic_embedder();
        let sample = synthetic_speech(crate::VOICE_LEN);
        let voice = model.enroll(&sample).unwrap();
        let audio = speech_between_silences(1);
        let found = diarize(&model, &[voice], &[&sample], &audio, 2).unwrap();
        let (talks, track) = (&found.talks[0], &found.tracks[0]);
        assert_eq!(
            (
                found.talks.len(),
                talks.len(),
                found.tracks.len(),
                track.len()
            ),
            (1, audio.len().div_ceil(FRAME), 1, audio.len())
        );
        let second = crate::SAMPLE_RATE / FRAME;
        let spoken = talks[second..talks.len() - second].iter().filter(|&&t| t);
        assert!(spoken.count() > 2 * second, "{talks:?}");
        assert!(!talks[..second / 2].contains(&true), "{talks:?}");
        for (i, (&kept, &heard)) in track.iter().zip(&audio).enumerate() {
            let around = i.saturating_sub(FADE) / FRAME..=((i + FADE) / FRAME).min(talks.len() - 1);
            if talks[around.clone()].iter().all(|&t| t) {
                assert_eq!(kept, heard, "sample {i}, talking");
            } else if !talks[around].contains(&true) {
                assert_eq!(kept, 0.0, "sample {i}, silent");
            }
        }
    }

    // Nobody talks in silence: no frame is anyone's, and every track is silent.
    #[test]
    fn silence_has_no_speaker() {
        if skipped() {
            return;
        }
        let model = synthetic_embedder();
        let sample = synthetic_speech(crate::VOICE_LEN);
        let voices = [
            model.enroll(&sample).unwrap(),
            model.enroll(&sample).unwrap(),
        ];
        let audio = vec![0.0; 12 * crate::SAMPLE_RATE + 100];
        let found = diarize(&model, &voices, &[&sample, &sample], &audio, 2).unwrap();
        assert_eq!(
            found.talks,
            [
                vec![false; audio.len().div_ceil(FRAME)],
                vec![false; audio.len().div_ceil(FRAME)]
            ]
        );
        assert_eq!(
            found.tracks,
            [vec![0.0; audio.len()], vec![0.0; audio.len()]]
        );
    }

    #[test]
    fn unusable_recordings_are_refused() {
        if skipped() {
            return;
        }
        let model = synthetic_embedder();
        let sample = synthetic_speech(crate::VOICE_LEN);
        let voice = model.enroll(&sample).unwrap();
        for wrong in [f32::NAN, 1.1 * crate::MAX_SAMPLE] {
            let mut audio = speech_between_silences(1);
            audio[100] = wrong;
            let found = diarize(&model, std::slice::from_ref(&voice), &[&sample], &audio, 2);
            assert!(found.is_err(), "{wrong}");
        }
    }

    /// A guest too brief for a big cluster of their own, unlike the only voice enrolled.
    #[test]
    fn brief_guest_stays_unnamed() {
        let mut all: Vec<Option<Embedding>> = around(0, 12, 1).into_iter().map(Some).collect();
        all.extend(around(1, 3, 2).into_iter().map(Some));
        let names = name(&[around(0, 1, 9)[0]], &all);
        assert!(names[..12].iter().all(|n| *n == Some(0)));
        assert!(names[12..].iter().all(Option::is_none));
    }

    // A speaker nobody enrolled keeps no name, even beside the enrolled ones.
    #[test]
    fn strangers_stay_unnamed() {
        let mut all: Vec<Option<Embedding>> = Vec::new();
        for (axis, seed) in [(0, 1), (1, 2), (2, 3)] {
            all.extend(around(axis, 12, seed).into_iter().map(Some));
        }
        all.push(None);
        let known = [around(0, 1, 9)[0], around(1, 1, 8)[0]];
        let names = name(&known, &all);
        assert!(names[..12].iter().all(|n| *n == Some(0)));
        assert!(names[12..24].iter().all(|n| *n == Some(1)));
        assert!(names[24..].iter().all(Option::is_none));
    }
}
