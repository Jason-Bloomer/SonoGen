# sono

A tiny, headless audio workstation for language models: synthesis, layering, sequencing, effects,
transposing and remixing, all driven by short text scripts. It's one Rust file with no dependencies
and builds to a single ~600 KB binary.

```
cargo build --release          # → target/release/sono
sono help                      # the full language reference (~1.8k tokens), meant to be read by the model
sono examples/laser_battle.sono
sono -e 'explosion | pitch -5 | verb .8 .4; out boom.wav'
```

## Why it's shaped this way

The user of this tool can't hear, so every design choice aims to cut how much the model has to
write, and to give it some way to check the result.

- **Units pick the parameter.** `delay 250ms .4`, `sine 2s A4`, `lp cutoff 2k res 4`,
  `sine 440 for 2s volume -6db` all work, so the model doesn't have to remember argument order.
- **Anything can change over time.** `200>2k` is a sweep, `150>40:.08` finishes sweeping at 80 ms
  and then holds, and `500~2k@4` is an LFO. This works for any numeric parameter: filter cutoff,
  volume, pan, pitch, PWM width, FM index, distortion amount.
- **Layers are indentation.** A named block of lines is a mixed stack of layers. A `| ...` line
  processes the whole block, and the same rules apply at the top level for the main mix.
- **Musical time is built in.** Times can be given as `2b`, `1bar` or `16th`. `pat x..x` builds drum
  patterns, `notes inst C4 E G` builds melodies (with octave memory and chords), and `then` places
  sounds one after another. Sequencing uses each sound's *nominal* length, so reverb and echo tails
  overlap naturally.
- **Templates and reusable effect chains.** `lead = saw | lp *4 | adsr ...` is an instrument whose
  pitch and length come from `notes`. `dirty = dist 3 | lp 2k` can be used anywhere with `| dirty`.
- **A "hearing" report** comes after every render: peak and RMS dB, spectral centroid, a YIN pitch
  estimate as a note name with cents, stereo width, a dB amplitude sparkline, and energy per band.
  `info` adds an ASCII spectrogram, so the model can check a sweep, a decay or a rhythm without
  listening.
- **Forgiving and explanatory.** Errors give line numbers, "did you mean" suggestions and the list
  of valid parameters. Clipping is caught and reported, and a script with no `out` line still
  writes `out.wav`.
- **Presets written in the language itself** (`sono help presets`): drums, game SFX, cinematic
  sounds and instruments. They work as ready-to-use sounds and as worked examples to learn from.

## Features
Generators: sine, saw, square, tri, pulse (all with unison and detune), noise (white, pink, brown,
crackle), Karplus-Strong pluck, 2-operator FM, silence, and WAV load (8/16/24/32-bit, float,
resampled on load).
Effects: vol, env, adsr, fade, lp/hp/bp/notch/peak/shelf biquads, vowel formant (with sweeps),
delay (ping-pong), reverb, distortion, bitcrush, ring mod, tremolo, vibrato, chorus, flanger, phaser,
pan, width, mono, reverse, pitch/speed (variable rate, e.g. tape stop), time-stretch (WSOLA),
pitch-shift that keeps length, cut, len, pad, repeat, chop/re-order, normalize, compressor, trim.
Output: 16/24/32-float WAV, stereo or mono.

## Files
- `src/main.rs`: everything (lexer, parser, engine, DSP, WAV I/O, analysis)
- `src/help.txt`: the language reference printed by `sono help`
- `src/presets.sono`: built-in sounds, written in sono
- `examples/*.sono`: a layered blaster, drum groove, short song, talking robot, a remix of the song,
  and a storm ambience. `examples/run_all.sh` renders all of them.
