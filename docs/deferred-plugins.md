# Plugins on a worker thread

A host such as PipeWire's filter-chain runs a plugin on its audio thread, where a
model that takes longer than the host's period makes the whole audio server late.
The labels that end in `_deferred` run the same plugin on a worker thread of its
own ([plugin-deferred](../plugin-deferred/src/lib.rs)): the host's thread only copies
samples, so a model late under load delays the voice instead.

Hosts that run a plugin faster than real time, such as ffmpeg and mpv, keep the
plain labels: the worker keeps time.

| Label | Runs, at least | Starting delay over the plain label |
|---|---:|---|
| `deep_filter_net3_rs_mono_deferred` | 10 ms | the largest host block + 20 ms |
| `dpdfnet_native_48hr_deferred` | 10 ms | the largest host block + 20 ms |
| `voxlock_native_deferred`, `voxlock_native_raw_deferred` | 40 ms | the largest host block + 50 ms |
| `voice_isolator_native_deferred`, `voice_isolator_vulkan_deferred` | 40 ms | the largest host block + 80 ms |
| `voice_isolator_native_deferred_20ms` | 20 ms | the largest host block + 40 ms |

- **Host block.** At most 32768 samples: a queue holds 131072 samples for all of a
  label's channels, three in `voxlock_native_raw_deferred`, and must hold the delay
  too. Nothing refuses a longer block, but it can lose sound.
- **Late worker.** The delay grows while the worker is behind, by up to about 200 ms;
  past that the oldest sound is skipped, never played. It returns to its
  starting value in quiet stretches, once the worker has kept up through 5 s of
  sound.
- **Catching up.** A VoxLock or Voice Isolator worker that is behind runs every 10 ms
  block waiting, up to 80 ms, at once, which costs less per second. Past 60 ms behind,
  VoxLock rests its separator until it catches up.
- **`latency`.** The port reports the plain plugin's latency and the starting delay,
  from the first blocks on: the delay depends on the host's block, which activation
  does not tell. PipeWire's filter-chain reads the port on activation only, so it
  counts nothing for a new stream, and the whole delay once the stream is suspended
  and starts again. The plain labels report theirs on activation.
- **`Input (delayed)`.** One more audio output per audio input carries that input as
  late as the output, for a later plugin that compares the two, as VoxLock's `Raw`
  does ([VoxLock](voxlock.md#plugin)).
- **Priority.** The worker takes real-time priority 1, by itself or through RTKit.
