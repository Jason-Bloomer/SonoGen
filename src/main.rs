//! sono — a tiny headless audio workstation, scripted in a compact language built for LLMs.
//! Zero dependencies. See `sono help`.
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};

type R<T> = Result<T, String>;
macro_rules! bail { ($($t:tt)*) => { return Err(format!($($t)*)) } }

// ───────────────────────────── buffers & signals ─────────────────────────────

/// Stereo buffer. `nom` = nominal (musical) length; tails (reverb, echo) may run past it.
#[derive(Clone, Default)]
struct Buf { l: Vec<f64>, r: Vec<f64>, nom: usize }
impl Buf {
    fn new(n: usize) -> Self { Buf { l: vec![0.; n], r: vec![0.; n], nom: n } }
    fn len(&self) -> usize { self.l.len() }
    fn grow(&mut self, n: usize) { if n > self.len() { self.l.resize(n, 0.); self.r.resize(n, 0.); } }
    fn set_len(&mut self, n: usize) { self.l.resize(n, 0.); self.r.resize(n, 0.); self.nom = self.nom.min(n); }
    fn add(&mut self, o: &Buf, at: usize, g: f64) {
        self.grow(at + o.len());
        for i in 0..o.len() { self.l[at + i] += o.l[i] * g; self.r[at + i] += o.r[i] * g; }
        self.nom = self.nom.max(at + o.nom);
    }
    fn peak(&self) -> f64 { self.l.iter().chain(&self.r).fold(0., |m, x| m.max(x.abs())) }
    fn scale(&mut self, g: f64) { for x in self.l.iter_mut().chain(self.r.iter_mut()) { *x *= g } }
    fn trim_tail(&mut self, thr: f64) {
        let mut n = self.len();
        while n > self.nom && self.l[n - 1].abs() < thr && self.r[n - 1].abs() < thr { n -= 1 }
        self.l.truncate(n); self.r.truncate(n);
    }
    fn mid(&self) -> Vec<f64> { self.l.iter().zip(&self.r).map(|(a, b)| (a + b) * 0.5).collect() }
    /// per-sample gain function g(t, dur) -> (gl, gr)
    fn gain(&mut self, sr: f64, mut g: impl FnMut(f64, f64) -> (f64, f64)) {
        let d = self.len() as f64 / sr;
        for i in 0..self.len() { let (a, b) = g(i as f64 / sr, d); self.l[i] *= a; self.r[i] *= b; }
    }
    fn declick(&mut self, sr: f64, fin: f64, fout: f64) {
        let n = self.len(); let (a, b) = ((fin * sr) as usize, (fout * sr) as usize);
        for i in 0..a.min(n) { let g = i as f64 / a as f64; self.l[i] *= g; self.r[i] *= g; }
        for i in 0..b.min(n) { let g = i as f64 / b as f64; self.l[n - 1 - i] *= g; self.r[n - 1 - i] *= g; }
    }
}

/// A parameter value that may change over time: constant, sweep (glide), or LFO.
#[derive(Clone, Debug)]
enum Sig { C(f64), G(Vec<f64>, f64, bool), L(f64, f64, f64) }
impl Sig {
    fn at(&self, t: f64, dur: f64) -> f64 {
        match self {
            Sig::C(v) => *v,
            Sig::G(p, end, ex) => {
                let e = if *end > 0. { *end } else { dur.max(1e-9) };
                let x = (t / e).clamp(0., 1.) * (p.len() - 1) as f64;
                let i = (x as usize).min(p.len() - 2); let f = x - i as f64;
                if *ex { p[i] * (p[i + 1] / p[i]).powf(f) } else { p[i] + (p[i + 1] - p[i]) * f }
            }
            Sig::L(lo, hi, rate) => lo + (hi - lo) * (0.5 - 0.5 * (TAU * rate * t).cos()),
        }
    }
    fn is_c(&self) -> bool { matches!(self, Sig::C(_)) }
    fn v0(&self) -> f64 { self.at(0., 1.) }
}

struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self { let mut z = s.wrapping_add(0x9E3779B97F4A7C15); z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); Rng((z ^ (z >> 31)) | 1) }
    fn f(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 53) as f64 }
    fn bi(&mut self) -> f64 { self.f() * 2. - 1. }
}

fn db(x: f64) -> f64 { 20. * x.max(1e-12).log10() }
fn undb(d: f64) -> f64 { 10f64.powf(d / 20.) }
fn mtof(m: f64) -> f64 { 440. * 2f64.powf((m - 69.) / 12.) }
const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

/// Parse a note name (C4, F#3, Bb2, c-1). Without an octave, uses/needs `mem`.
fn note_midi(s: &str, mem: Option<&mut i32>) -> Option<f64> {
    let c: Vec<char> = s.chars().collect();
    let base = match c.first()?.to_ascii_uppercase() { 'C' => 0, 'D' => 2, 'E' => 4, 'F' => 5, 'G' => 7, 'A' => 9, 'B' => 11, _ => return None };
    let (mut i, mut acc) = (1, 0);
    while i < c.len() && (c[i] == '#' || c[i] == 'b') { acc += if c[i] == '#' { 1 } else { -1 }; i += 1 }
    let rest: String = c[i..].iter().collect();
    let o = if rest.is_empty() { *mem? } else { let o: i32 = rest.parse().ok()?; if let Some(m) = mem { *m = o }; o };
    Some(((o + 1) * 12 + base + acc) as f64)
}

// ───────────────────────────── lexer & parser ─────────────────────────────

#[derive(Clone, Debug, PartialEq)]
enum Tok { W(String), Q(String), Pipe, LP, RP, Plus, At, Then, Eq }
#[derive(Clone, Debug)]
enum Arg { T(String), Kv(String, String), E(Node) }
type Op = (String, Vec<Arg>);
#[derive(Clone, Debug)]
enum Node { Call(String, Vec<Arg>), Pipe(Box<Node>, Vec<Op>), Mix(Vec<Node>), Seq(Vec<Node>) }

fn lex(s: &str) -> R<Vec<Tok>> {
    let c: Vec<char> = s.chars().collect();
    let (mut t, mut i) = (vec![], 0);
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() { i += 1; continue }
        if ch == '#' || (ch == '/' && c.get(i + 1) == Some(&'/')) { break }
        if ch == '"' {
            let st = i + 1; i += 1;
            while i < c.len() && c[i] != '"' { i += 1 }
            if i >= c.len() { bail!("unclosed quote") }
            t.push(Tok::Q(c[st..i].iter().collect())); i += 1; continue;
        }
        let single = match ch { '|' => Some(Tok::Pipe), '(' => Some(Tok::LP), ')' => Some(Tok::RP), _ => None };
        if let Some(k) = single { t.push(k); i += 1; continue }
        let st = i;
        while i < c.len() && !c[i].is_whitespace() && !"|()\"".contains(c[i]) { i += 1 }
        let w: String = c[st..i].iter().collect();
        match w.as_str() {
            "+" => t.push(Tok::Plus), "@" | "at" => t.push(Tok::At), "then" => t.push(Tok::Then), "=" => t.push(Tok::Eq),
            _ if w.starts_with('@') => { t.push(Tok::At); t.push(Tok::W(w[1..].into())) }
            _ => t.push(Tok::W(w)),
        }
    }
    Ok(t)
}

fn show(t: Option<&Tok>) -> String {
    match t { None => "end of line".into(), Some(Tok::W(s)) => format!("'{s}'"), Some(Tok::Q(s)) => format!("\"{s}\""), Some(Tok::Pipe) => "'|'".into(), Some(Tok::LP) => "'('".into(), Some(Tok::RP) => "')'".into(), Some(Tok::Plus) => "'+'".into(), Some(Tok::At) => "'@'".into(), Some(Tok::Then) => "'then'".into(), Some(Tok::Eq) => "'='".into() }
}

struct Ps { t: Vec<Tok>, i: usize }
impl Ps {
    fn peek(&self) -> Option<&Tok> { self.t.get(self.i) }
    fn eat(&mut self, k: &Tok) -> bool { if self.peek() == Some(k) { self.i += 1; true } else { false } }
    fn done(&self) -> R<()> { if self.i < self.t.len() { bail!("unexpected {}", show(self.peek())) } Ok(()) }
    fn expr(&mut self) -> R<Node> {
        let mut v = vec![self.mix()?];
        while self.eat(&Tok::Then) { v.push(self.mix()?) }
        Ok(if v.len() == 1 { v.pop().unwrap() } else { Node::Seq(v) })
    }
    fn mix(&mut self) -> R<Node> {
        let mut v = vec![self.pipe()?];
        while self.eat(&Tok::Plus) { v.push(self.pipe()?) }
        Ok(if v.len() == 1 { v.pop().unwrap() } else { Node::Mix(v) })
    }
    fn pipe(&mut self) -> R<Node> {
        let h = self.atom()?; let ops = self.ops()?;
        Ok(if ops.is_empty() { h } else { Node::Pipe(Box::new(h), ops) })
    }
    fn ops(&mut self) -> R<Vec<Op>> {
        let mut ops = vec![];
        loop {
            if self.eat(&Tok::Pipe) {
                match self.peek().cloned() {
                    Some(Tok::W(n)) => { self.i += 1; let a = self.args()?; ops.push((n, a)) }
                    o => bail!("expected an effect name after '|', got {}", show(o.as_ref())),
                }
            } else if self.eat(&Tok::At) {
                match self.peek().cloned() {
                    Some(Tok::W(s)) | Some(Tok::Q(s)) => { self.i += 1; ops.push(("@".into(), vec![Arg::T(s)])) }
                    o => bail!("expected a time after '@', got {}", show(o.as_ref())),
                }
            } else { break }
        }
        Ok(ops)
    }
    fn atom(&mut self) -> R<Node> {
        match self.peek().cloned() {
            Some(Tok::LP) => { self.i += 1; let e = self.expr()?; if !self.eat(&Tok::RP) { bail!("missing ')'") } Ok(e) }
            Some(Tok::W(n)) => { self.i += 1; Ok(Node::Call(n, self.args()?)) }
            o => bail!("expected a sound, got {}", show(o.as_ref())),
        }
    }
    fn args(&mut self) -> R<Vec<Arg>> {
        let mut a = vec![];
        loop {
            match self.peek().cloned() {
                Some(Tok::W(s)) => {
                    self.i += 1;
                    a.push(match s.split_once('=') {
                        Some((k, v)) if !k.is_empty() && !v.is_empty() && k.chars().all(|c| c.is_alphanumeric() || c == '_') => Arg::Kv(k.into(), v.into()),
                        _ => Arg::T(s),
                    })
                }
                Some(Tok::Q(s)) => { self.i += 1; a.push(Arg::T(s)) }
                Some(Tok::LP) => { self.i += 1; let e = self.expr()?; if !self.eat(&Tok::RP) { bail!("missing ')'") } a.push(Arg::E(e)) }
                _ => break,
            }
        }
        Ok(a)
    }
}

enum St { Def(String, Node), Layer(Node), Master(Vec<Op>), Set(String, f64), Out(Option<Node>, Vec<String>), Info(Option<Node>) }

fn split_semis(s: &str) -> Vec<&str> {
    let (mut v, mut st, mut q) = (vec![], 0, false);
    for (i, ch) in s.char_indices() { if ch == '"' { q = !q } else if ch == ';' && !q { v.push(&s[st..i]); st = i + 1 } }
    v.push(&s[st..]); v
}

fn parse_script(src: &str) -> R<Vec<(usize, St)>> {
    let mut lines: Vec<(usize, usize, Vec<Tok>)> = vec![];
    for (ln, raw) in src.lines().enumerate() {
        let ind: usize = raw.chars().take_while(|c| c.is_whitespace()).map(|c| if c == '\t' { 4 } else { 1 }).sum();
        for seg in split_semis(raw) {
            let mut t = lex(seg).map_err(|e| format!("line {}: {e}", ln + 1))?;
            // allow `name=expr` without spaces
            if let Some(Tok::W(w)) = t.first().cloned() {
                if let Some((k, v)) = w.split_once('=') {
                    if !k.is_empty() && k.chars().all(|c| c.is_alphanumeric() || c == '_') && t.get(1) != Some(&Tok::Eq) {
                        t.remove(0); if !v.is_empty() { t.insert(0, Tok::W(v.into())) } t.insert(0, Tok::Eq); t.insert(0, Tok::W(k.into()));
                    }
                }
            }
            if !t.is_empty() { lines.push((ln + 1, ind, t)) }
        }
    }
    let mut out = vec![]; let mut i = 0;
    while i < lines.len() {
        let (ln, ind, t) = lines[i].clone(); i += 1;
        let er = |e: String| format!("line {ln}: {e}");
        let words: Vec<String> = t.iter().map(|x| match x { Tok::W(s) | Tok::Q(s) => s.clone(), _ => String::new() }).collect();
        let st = match (&t[0], t.get(1)) {
            (Tok::Pipe, _) => { let mut p = Ps { t, i: 0 }; let o = p.ops().map_err(er)?; p.done().map_err(er)?; St::Master(o) }
            (Tok::W(name), Some(Tok::Eq)) => {
                let name = name.clone(); let mut layers = vec![]; let mut master = vec![];
                if t.len() > 2 { let mut p = Ps { t: t[2..].to_vec(), i: 0 }; layers.push(p.expr().map_err(er)?); p.done().map_err(er)?; }
                while i < lines.len() && lines[i].1 > ind {
                    let (l2, _, t2) = lines[i].clone(); i += 1;
                    let er2 = |e: String| format!("line {l2}: {e}");
                    let mut p = Ps { t: t2.clone(), i: 0 };
                    if t2[0] == Tok::Pipe { master.extend(p.ops().map_err(er2)?) } else { layers.push(p.expr().map_err(er2)?) }
                    p.done().map_err(er2)?;
                }
                if layers.is_empty() { return Err(er(format!("'{name}' is empty — put an expression after '=' or indented layer lines below"))) }
                let body = if layers.len() == 1 { layers.pop().unwrap() } else { Node::Mix(layers) };
                St::Def(name, if master.is_empty() { body } else { Node::Pipe(Box::new(body), master) })
            }
            (Tok::W(k), _) if matches!(k.as_str(), "bpm" | "tempo" | "rate" | "sr" | "seed") && t.len() == 2 => {
                let v: f64 = words[1].parse().map_err(|_| er(format!("{k} needs a number")))?;
                St::Set(k.clone(), v)
            }
            (Tok::W(k), _) if matches!(k.as_str(), "out" | "save" | "write" | "render" | "export") => {
                let (mut t, mut opts, mut has_file) = (t[1..].to_vec(), vec![], false);
                while let Some(Tok::W(w)) = t.last().cloned() {
                    let lw = w.to_lowercase();
                    if (lw.ends_with(".wav") && !has_file) || matches!(lw.as_str(), "mono" | "stereo" | "16" | "16bit" | "24" | "24bit" | "32" | "32f" | "float") {
                        has_file |= lw.ends_with(".wav"); opts.push(w); t.pop();
                    } else { break }
                }
                let e = if t.is_empty() { None } else { let mut p = Ps { t, i: 0 }; let e = p.expr().map_err(er)?; p.done().map_err(er)?; Some(e) };
                St::Out(e, opts)
            }
            (Tok::W(k), _) if matches!(k.as_str(), "info" | "show" | "analyze") => {
                if t.len() == 1 { St::Info(None) } else { let mut p = Ps { t: t[1..].to_vec(), i: 0 }; let e = p.expr().map_err(er)?; p.done().map_err(er)?; St::Info(Some(e)) }
            }
            _ => { let mut p = Ps { t, i: 0 }; let e = p.expr().map_err(er)?; p.done().map_err(er)?; St::Layer(e) }
        };
        out.push((ln, st));
    }
    Ok(out)
}

// ───────────────────────────── op specs ─────────────────────────────

#[derive(Clone, Copy, PartialEq, Debug)]
enum K { F, T, G, D, N, W }
fn kname(k: K) -> &'static str { match k { K::F => "frequency", K::T => "time", K::G => "gain", K::D => "dB", K::N => "number", K::W => "word" } }

/// (names, g=generator/e=effect, params "name:Kind=default", help)
const OPS: &[(&str, char, &str, &str)] = &[
    ("sine sin", 'g', "f:F d:T v:G=1 uni:N=1 det:N=20", "sine oscillator (uni=voices, det=detune cents)"),
    ("saw", 'g', "f:F d:T v:G=1 uni:N=1 det:N=20", "band-limited sawtooth"),
    ("square sqr", 'g', "f:F d:T v:G=1 uni:N=1 det:N=20", "band-limited square"),
    ("tri", 'g', "f:F d:T v:G=1 uni:N=1 det:N=20", "triangle"),
    ("pulse", 'g', "f:F d:T w:N=.25 v:G=1 uni:N=1 det:N=20", "pulse, w=width 0..1 (sweepable = PWM)"),
    ("noise", 'g', "c:W d:T v:G=1", "noise; c=white|pink|brown|crackle"),
    ("pluck", 'g', "f:F d:T v:G=1 b:N=.6", "plucked string (Karplus-Strong), b=brightness 0..1, rings ~d"),
    ("fm", 'g', "f:F d:T v:G=1 r:N=2 i:N=3", "2-op FM: r=mod ratio, i=index (sweep i for bells/brass)"),
    ("rest silence", 'g', "d:T", "silence"),
    ("load", 'g', "p:W", "load a .wav (path relative to script)"),
    ("vol gain", 'e', "v:G=1", "volume (sweepable: vol 0>1>0)"),
    ("env", 'e', "a:T=.005 d:T=.3", "percussive attack/decay envelope; cuts sound at a+d"),
    ("adsr", 'e', "a:T=.01 d:T=.1 s:N=.7 r:T=.2", "ADSR over the sound's length (release at end)"),
    ("fade", 'e', "in:T=0 out:T=0", "fade in/out: fade in .1 out .5"),
    ("lp lowpass", 'e', "f:F=1000 q:N=.707", "low-pass (sweepable f & q; q>2 = resonant)"),
    ("hp highpass", 'e', "f:F=200 q:N=.707", "high-pass"),
    ("bp bandpass", 'e', "f:F=1000 q:N=1", "band-pass"),
    ("notch", 'e', "f:F=1000 q:N=1", "notch"),
    ("peak eq", 'e', "f:F=1000 g:D=6 q:N=1", "peaking EQ, g in dB"),
    ("bass", 'e', "g:D=6 f:F=200", "low shelf, g in dB"),
    ("treble", 'e', "g:D=6 f:F=4000", "high shelf, g in dB"),
    ("formant vowel", 'e', "v:W q:N=8", "vowel filter: a e i o u, sweep with a>o>i"),
    ("delay echo", 'e', "t:T=.25 fb:N=.4 mix:N=.5 pp:N=0", "echo; pp=ping-pong 0..1; extends tail"),
    ("reverb verb", 'e', "size:N=.6 mix:N=.3 damp:N=.5 pre:T=0", "reverb (size 0..1); extends tail"),
    ("dist drive", 'e', "amt:N=4", "tanh saturation (sweepable)"),
    ("crush", 'e', "bits:N=8 down:N=1", "bitcrush + sample-rate reduction factor"),
    ("ring", 'e', "f:F=30 mix:N=1", "ring modulator"),
    ("trem", 'e', "rate:F=6 depth:N=.6", "tremolo"),
    ("vib", 'e', "rate:F=5 depth:N=.3", "vibrato, depth in semitones"),
    ("chorus", 'e', "rate:F=.8 depth:N=.5 mix:N=.5", "chorus (stereo)"),
    ("flange", 'e', "rate:F=.25 depth:N=.7 fb:N=.6 mix:N=.5", "flanger"),
    ("phaser", 'e', "rate:F=.4 depth:N=.8 fb:N=.5 mix:N=.7", "phaser"),
    ("pan", 'e', "p:N=0", "pan -1..1 (sweepable: pan -1>1)"),
    ("wide", 'e', "w:N=1.6", "stereo width (0=mono, >1 wider)"),
    ("mono", 'e', "", "sum to mono"),
    ("rev reverse", 'e', "", "reverse"),
    ("pitch transpose", 'e', "semi:N=0", "resample by semitones; changes length (sweep: pitch 0>-24 = tape stop)"),
    ("speed", 'e', "x:N=1", "playback rate (resample), sweepable"),
    ("stretch", 'e', "x:N=1", "time-stretch by factor, pitch kept"),
    ("tune shift", 'e', "semi:N=0", "pitch-shift by semitones, length kept"),
    ("cut slice", 'e', "from:T=0 to:T", "keep from..to (negative from = from end)"),
    ("len", 'e', "d:T", "force length (truncate or pad)"),
    ("pad", 'e', "pre:T=0 post:T=0", "add silence before/after"),
    ("repeat loop", 'e', "n:N=2 every:T", "repeat n times every (default: its length)"),
    ("chop", 'e', "n:N=4", "slice into n equal parts and re-order: chop 4 1 3 2 4 (_ = silent slot)"),
    ("norm", 'e', "peak:G=.9", "normalize peak"),
    ("comp", 'e', "thr:G=.25 ratio:N=4 att:T=.005 rel:T=.1", "compressor with auto makeup"),
    ("trim", 'e', "thr:G=.001", "remove leading/trailing silence"),
];
const ALIAS: &[(&str, &str)] = &[("freq", "f"), ("frequency", "f"), ("hz", "f"), ("cutoff", "f"), ("dur", "d"), ("duration", "d"), ("length", "d"), ("vol", "v"), ("volume", "v"), ("gain", "v"), ("level", "v"),
    ("attack", "a"), ("decay", "d"), ("sustain", "s"), ("release", "r"), ("res", "q"), ("resonance", "q"), ("time", "t"), ("feedback", "fb"), ("wet", "mix"), ("amount", "amt"), ("width", "w"),
    ("voices", "uni"), ("detune", "det"), ("ratio", "r"), ("index", "i"), ("color", "c"), ("predelay", "pre"), ("times", "n"), ("count", "n"), ("start", "from"), ("end", "to"), ("semitones", "semi"), ("factor", "x")];
const FILLER: &[&str] = &["for", "of", "with", "by", "and", "a", "an", "the", "over", "lasting"];

#[derive(Clone)]
struct Spec { names: Vec<&'static str>, gen: bool, ps: Vec<(String, K, Option<f64>)>, help: &'static str, raw: &'static str }
fn specs() -> Vec<Spec> {
    OPS.iter().map(|(n, g, p, h)| Spec {
        names: n.split(' ').collect(), gen: *g == 'g', help: h, raw: p,
        ps: p.split_whitespace().map(|x| {
            let (nm, rest) = x.split_once(':').unwrap();
            let (k, d) = match rest.split_once('=') { Some((k, d)) => (k, d.parse().ok()), None => (rest, None) };
            (nm.to_string(), match k { "F" => K::F, "T" => K::T, "G" => K::G, "D" => K::D, "W" => K::W, _ => K::N }, d)
        }).collect(),
    }).collect()
}

#[derive(Default)]
struct A { v: HashMap<String, Sig>, w: HashMap<String, String>, extra: Vec<String> }
impl A {
    fn s(&self, k: &str, d: f64) -> Sig { self.v.get(k).cloned().unwrap_or(Sig::C(d)) }
    fn n(&self, k: &str, d: f64) -> f64 { self.v.get(k).map(|s| s.v0()).unwrap_or(d) }
}

/// split "300ms" -> ("300","ms")
fn split_unit(l: &str) -> (&str, &str) {
    let b = l.as_bytes(); let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        let ok = c.is_ascii_digit() || ".+-/".contains(c) || (c == 'e' && i > 0 && b.get(i + 1).is_some_and(|n| n.is_ascii_digit() || *n == b'-'));
        if !ok { break } i += 1;
    }
    (&l[..i], &l[i..])
}
fn num(s: &str) -> Option<f64> {
    if let Some((a, b)) = s.split_once('/') { return Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?) }
    s.parse().ok()
}
/// None = a word; Some(None) = plain number; Some(Some(k)) = number carrying a unit of kind k
fn hint(s: &str) -> Option<Option<K>> {
    let c = s.split(['>', '~', '@', ':']).next().unwrap_or("");
    if let Some(r) = c.strip_prefix('*') { return num(r).map(|_| None) }
    if note_midi(c, None).is_some() { return Some(Some(K::F)) }
    let l = c.to_lowercase(); let (b, u) = split_unit(&l);
    num(b)?;
    match u {
        "hz" | "khz" => Some(Some(K::F)),
        "s" | "ms" | "b" | "bar" | "bars" | "th" | "nd" | "rd" | "st" => Some(Some(K::T)),
        "db" => Some(Some(K::G)),
        "" | "%" | "x" | "k" => Some(None),
        _ => None,
    }
}
fn fits(h: K, p: K) -> bool { h == p || (h == K::G && p == K::D) }

fn lev(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect(); let mut p: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut c = vec![i + 1];
        for j in 0..b.len() { c.push((p[j] + (ca != b[j]) as usize).min(p[j + 1] + 1).min(c[j] + 1)) }
        p = c;
    }
    p[b.len()]
}

// ───────────────────────────── engine ─────────────────────────────

#[derive(Clone, Copy)]
struct Ctx { f: f64, d: f64 }

struct Eng {
    sr: f64, bpm: f64, seed: u64, calls: u64, depth: usize,
    defs: HashMap<String, (Node, String)>, cache: HashMap<String, Buf>, specs: Vec<Spec>,
    dir: PathBuf, verbose: bool, quiet: bool, stack: Vec<String>,
}

impl Eng {
    fn new() -> Self {
        Eng { sr: 44100., bpm: 120., seed: 1, calls: 0, depth: 0, defs: HashMap::new(), cache: HashMap::new(), specs: specs(), dir: ".".into(), verbose: false, quiet: false, stack: vec![] }
    }
    fn spec(&self, n: &str) -> Option<Spec> { self.specs.iter().find(|s| s.names.contains(&n)).cloned() }
    fn ns(&self, t: f64) -> usize { (t.max(0.) * self.sr).round() as usize }
    fn rng(&mut self) -> Rng { self.calls += 1; Rng::new(self.seed.wrapping_mul(1_000_003).wrapping_add(self.calls)) }

    fn unknown(&self, n: &str) -> String {
        let mut c: Vec<(usize, String)> = self.specs.iter().flat_map(|s| s.names.iter().map(|x| x.to_string())).chain(self.defs.keys().cloned()).chain(["pat", "notes"].map(String::from)).map(|x| (lev(n, &x), x)).collect();
        c.sort();
        match c.first() { Some((d, s)) if *d <= 2 => format!("unknown sound/effect '{n}' — did you mean '{s}'?"), _ => format!("unknown sound/effect '{n}' (run `sono help`)") }
    }

    // ---- values ----
    fn sc(&self, s: &str, k: K, ctx: Ctx) -> R<f64> {
        let err = || format!("bad {} value '{}'", kname(k), s);
        if let Some(r) = s.strip_prefix('*') { let m = num(r).ok_or_else(err)?; return Ok(match k { K::F => ctx.f * m, K::T => ctx.d * m, _ => m }) }
        if let Some(m) = note_midi(s, None) { return if k == K::F { Ok(mtof(m)) } else { Err(format!("note '{s}' used where a {} is expected", kname(k))) } }
        let l = s.to_lowercase(); let (b, u) = split_unit(&l);
        let x = num(b).ok_or_else(err)?; let beat = 60. / self.bpm;
        Ok(match (u, k) {
            ("" | "s", K::T) => x, ("ms", K::T) => x / 1000., ("b", K::T) => x * beat, ("bar" | "bars", K::T) => x * 4. * beat,
            ("th" | "nd" | "rd" | "st", K::T) => 4. / x * beat,
            ("hz", K::F) => x, ("khz" | "k", K::F) => x * 1000., ("k", _) => x * 1000.,
            ("db", K::G) => undb(x), ("db", K::D) => x, ("%", _) => x / 100., ("x" | "", _) => x,
            _ => bail!("'{s}': unit '{u}' doesn't fit a {} parameter", kname(k)),
        })
    }
    fn sig(&self, s: &str, k: K, ctx: Ctx) -> R<Sig> {
        if s.contains('~') {
            let (rg, rate) = match s.split_once('@') { Some((a, b)) => (a, self.sc(b, K::F, ctx)?), None => (s, 1.) };
            let (a, b) = rg.split_once('~').unwrap();
            return Ok(Sig::L(self.sc(a, k, ctx)?, self.sc(b, k, ctx)?, rate));
        }
        if s.contains('>') {
            let (body, end) = match s.rsplit_once(':') { Some((b, e)) => (b, self.sc(e, K::T, ctx)?), None => (s, -1.) };
            let pts = body.split('>').map(|p| self.sc(p, k, ctx)).collect::<R<Vec<_>>>()?;
            if pts.len() < 2 { bail!("sweep '{s}' needs at least two points") }
            let ex = k == K::F && pts.iter().all(|&p| p > 0.);
            return Ok(Sig::G(pts, end, ex));
        }
        Ok(Sig::C(self.sc(s, k, ctx)?))
    }
    /// Map call arguments onto an op's parameters. Units route values; bare values fill in order.
    fn pargs(&self, sp: &Spec, args: &[Arg], ctx: Ctx) -> R<A> {
        let nm = sp.names[0]; let ps = &sp.ps; let n = ps.len();
        let pnames = || ps.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(" ");
        let pname = |k: &str| -> Option<String> {
            let k = k.to_lowercase();
            if ps.iter().any(|p| p.0 == k) { return Some(k) }
            ALIAS.iter().filter(|(a, _)| *a == k).map(|(_, t)| t.to_string()).find(|t| ps.iter().any(|p| &p.0 == t))
        };
        let mut kv: Vec<(Option<String>, String)> = vec![]; let mut i = 0;
        while i < args.len() {
            match &args[i] {
                Arg::Kv(k, v) => kv.push((Some(pname(k).unwrap_or(k.clone())), v.clone())),
                Arg::T(s) if hint(s).is_none() && pname(s).is_some() && matches!(args.get(i + 1), Some(Arg::T(_))) => {
                    if let Some(Arg::T(v)) = args.get(i + 1) { kv.push((pname(s), v.clone())) } i += 1;
                }
                Arg::T(s) => kv.push((None, s.clone())),
                Arg::E(_) => bail!("'{nm}' doesn't take a sub-expression in ( )"),
            }
            i += 1;
        }
        let mut a = A::default(); let mut filled = vec![false; n];
        for (key, val) in kv {
            let pi = match key {
                Some(k) => ps.iter().position(|p| p.0 == k).ok_or_else(|| format!("'{nm}' has no parameter '{k}' (params: {})", pnames()))?,
                None => match hint(&val) {
                    None => match (0..n).find(|&j| !filled[j] && ps[j].1 == K::W) {
                        Some(j) => j,
                        None if FILLER.contains(&val.to_lowercase().as_str()) => continue,
                        None => { a.extra.push(val); continue }
                    },
                    Some(Some(h)) => match (0..n).find(|&j| !filled[j] && fits(h, ps[j].1)) {
                        Some(j) => j,
                        None => { if nm == "chop" { a.extra.push(val); continue } bail!("'{nm}' has no (free) {} parameter for '{val}' (params: {})", kname(h), pnames()) }
                    },
                    Some(None) => match (0..n).find(|&j| !filled[j] && ps[j].1 != K::W) { Some(j) => j, None => { a.extra.push(val); continue } },
                },
            };
            filled[pi] = true; let (pn, k, _) = &ps[pi];
            if *k == K::W { a.w.insert(pn.clone(), val); } else { a.v.insert(pn.clone(), self.sig(&val, *k, ctx).map_err(|e| format!("{nm} {pn}: {e}"))?); }
        }
        if !a.extra.is_empty() && nm != "chop" { bail!("'{nm}': don't know what to do with '{}' (params: {})", a.extra.join(" "), pnames()) }
        for (j, (pn, _, d)) in ps.iter().enumerate() { if !filled[j] { if let Some(d) = d { a.v.insert(pn.clone(), Sig::C(*d)); } } }
        Ok(a)
    }

    // ---- evaluation ----
    fn is_fx(&self, n: &Node, depth: usize) -> bool {
        if depth > 50 { return false }
        match n {
            Node::Call(name, _) => match self.defs.get(name) { Some((d, _)) => self.is_fx(d, depth + 1), None => self.spec(name).is_some_and(|s| !s.gen) },
            Node::Pipe(h, _) => self.is_fx(h, depth + 1),
            Node::Mix(v) => v.iter().all(|x| self.is_fx(x, depth + 1)),
            Node::Seq(_) => false,
        }
    }
    fn eval(&mut self, n: &Node, ctx: Ctx) -> R<Buf> {
        self.depth += 1;
        if self.depth > 200 { self.depth = 0; bail!("recursion too deep (does a sound reference itself?)") }
        let r = match n {
            Node::Call(name, args) => self.call(name, args, ctx),
            Node::Pipe(h, ops) => (|| { let mut b = self.eval(h, ctx)?; for (nm, a) in ops { b = self.fx(b, nm, a, ctx)? } Ok(b) })(),
            Node::Mix(v) => (|| { let mut o = Buf::new(0); for x in v { let b = self.eval(x, ctx)?; o.add(&b, 0, 1.) } Ok(o) })(),
            Node::Seq(v) => (|| {
                let (mut o, mut cur) = (Buf::new(0), 0);
                for x in v { let b = self.eval(x, ctx)?; o.add(&b, cur, 1.); cur += b.nom; o.nom = cur; }
                Ok(o)
            })(),
        };
        self.depth -= 1; r
    }
    fn call(&mut self, name: &str, args: &[Arg], ctx: Ctx) -> R<Buf> {
        if let Some((def, loc)) = self.defs.get(name).cloned() {
            if self.is_fx(&def, 0) { bail!("'{name}' is an effect chain — use it after a pipe: `sound | {name}`") }
            let (c, g) = self.ref_args(name, args, ctx)?;
            let key = format!("{name}\u{0}{}\u{0}{}", c.f, c.d);
            let mut b = match self.cache.get(&key) {
                Some(b) => b.clone(),
                None => {
                    if self.stack.iter().any(|s| s == name) { bail!("'{name}' refers to itself ({})", self.stack.join(" → ")) }
                    self.stack.push(name.into()); let r = self.eval(&def, c); self.stack.pop();
                    let b = r.map_err(|e| format!("{e}\n  in '{name}' ({loc})"))?; self.cache.insert(key, b.clone()); b
                }
            };
            if g != 1. { b.scale(g) }
            return Ok(b);
        }
        match name {
            "pat" | "beat" => self.pat(args, ctx),
            "notes" | "melody" | "seq" => self.notes(args, ctx),
            _ => self.gen(name, args, ctx),
        }
    }
    /// Arguments when referencing a defined sound: freq/note -> template f, time -> template d, dB -> gain.
    fn ref_args(&self, name: &str, args: &[Arg], ctx: Ctx) -> R<(Ctx, f64)> {
        let (mut c, mut g, mut nf, mut nd) = (ctx, 1., false, false);
        for a in args {
            let (k, v) = match a { Arg::T(s) => (None, s.as_str()), Arg::Kv(k, v) => (Some(k.as_str()), v.as_str()), Arg::E(_) => bail!("'{name}': unexpected ( ) argument") };
            let kind = match k { Some("f") => Some(K::F), Some("d") => Some(K::T), Some("v") => Some(K::G), Some(o) => bail!("'{name}' is a defined sound; it accepts f=, d=, v= (got {o}=)"), None => hint(v).ok_or_else(|| format!("'{name}': unexpected word '{v}'"))? };
            let kind = kind.unwrap_or(if !nf { K::F } else { K::T });
            match kind {
                K::F => { c.f = self.sc(v, K::F, ctx)?; nf = true }
                K::T => { c.d = self.sc(v, K::T, ctx)?; nd = true }
                _ => g = self.sc(v, K::G, ctx)?,
            }
        }
        let _ = nd; Ok((c, g))
    }

    fn gen(&mut self, name: &str, args: &[Arg], ctx: Ctx) -> R<Buf> {
        let sp = self.spec(name).ok_or_else(|| self.unknown(name))?;
        if !sp.gen { bail!("'{name}' is an effect; use it after a pipe: `sound | {name} ...`") }
        // chords: comma-separated values => one voice each, mixed
        if let Some(i) = args.iter().position(|a| matches!(a, Arg::T(s) if s.contains(','))) {
            let Arg::T(s) = &args[i] else { unreachable!() };
            let parts: Vec<String> = s.split(',').map(String::from).collect(); let g = 1. / (parts.len() as f64).sqrt();
            let mut o = Buf::new(0);
            for p in parts { let mut a2 = args.to_vec(); a2[i] = Arg::T(p); let b = self.gen(name, &a2, ctx)?; o.add(&b, 0, g) }
            return Ok(o);
        }
        let a = self.pargs(&sp, args, ctx)?;
        let sr = self.sr; let d = a.n("d", ctx.d); let n = self.ns(d); let f = a.s("f", ctx.f); let v = a.s("v", 1.);
        let mut b = match sp.names[0] {
            w @ ("sine" | "saw" | "square" | "tri" | "pulse") => {
                let kind = ["sine", "saw", "square", "tri", "pulse"].iter().position(|x| *x == w).unwrap() as u8;
                let uni = a.n("uni", 1.).round().clamp(1., 16.) as usize; let det = a.n("det", 20.); let pw = a.s("w", 0.25);
                let mut rng = self.rng(); let mut b = Buf::new(n); let g = if uni > 1 { 0.7 } else { 1. } / (uni as f64).sqrt();
                for k in 0..uni {
                    let x = if uni > 1 { k as f64 / (uni - 1) as f64 * 2. - 1. } else { 0. };
                    let ratio = 2f64.powf(x * det / 2. / 1200.); let th = (x * 0.7 + 1.) * PI / 4.;
                    let (gl, gr) = (th.cos() * 2f64.sqrt() * g, th.sin() * 2f64.sqrt() * g);
                    let mut ph = if uni > 1 { rng.f() } else if kind == 3 { 0.25 } else { 0. };
                    for i in 0..n {
                        let t = i as f64 / sr; let dt = (f.at(t, d) * ratio / sr).min(0.5);
                        let y = osc(kind, ph, dt, pw.at(t, d)) * v.at(t, d);
                        b.l[i] += y * gl; b.r[i] += y * gr; ph += dt; ph -= ph.floor();
                    }
                }
                b
            }
            "noise" => {
                let c = a.w.get("c").map(|s| s.as_str()).unwrap_or("white");
                let mut rng = self.rng(); let mut st = [0f64; 3]; let mut x = vec![0.; n];
                for (i, s) in x.iter_mut().enumerate() {
                    let w = rng.bi();
                    *s = match c {
                        "white" => w,
                        "pink" => { st[0] = 0.99765 * st[0] + w * 0.0990460; st[1] = 0.96300 * st[1] + w * 0.2965164; st[2] = 0.57000 * st[2] + w * 1.0526913; (st[0] + st[1] + st[2] + w * 0.1848) * 0.2 }
                        "brown" | "red" => { st[0] = (st[0] + 0.02 * w) / 1.02; st[0] * 3.5 }
                        "crackle" | "dust" => if rng.f() < 0.0012 { rng.bi() } else { 0. },
                        _ => bail!("noise color '{c}'? use white|pink|brown|crackle"),
                    } * v.at(i as f64 / sr, d);
                }
                Buf { l: x.clone(), r: x, nom: n }
            }
            "pluck" => {
                let fr = f.v0().clamp(20., sr / 4.); let p = sr / fr; let mut l = (p + 0.5).floor() as usize; let mut dl = p + 0.5 - l as f64;
                if dl < 0.1 && l > 2 { l -= 1; dl += 1. }
                let cf = (1. - dl) / (1. + dl); let gfb = 0.001f64.powf(1. / (fr * d.max(0.05))).min(0.9999);
                let br = a.n("b", 0.6).clamp(0., 1.); let mut rng = self.rng();
                let mut lpz = 0.; let mut buf: Vec<f64> = (0..l).map(|_| { let w = rng.bi(); lpz += (w - lpz) * (0.1 + 0.9 * br); lpz }).collect();
                let mean = buf.iter().sum::<f64>() / l as f64; let pk = buf.iter().fold(1e-9, |m: f64, x| m.max((x - mean).abs())); for x in buf.iter_mut() { *x = (*x - mean) / pk }
                let (mut x1, mut y1, mut j) = (0., 0., 0); let mut o = vec![0.; n];
                for (i, s) in o.iter_mut().enumerate() {
                    let cur = buf[j]; let nxt = buf[(j + 1) % l];
                    let avg = gfb * 0.5 * (cur + nxt);
                    let y = cf * avg + x1 - cf * y1; x1 = avg; y1 = y;
                    buf[j] = y; j = (j + 1) % l; *s = cur * v.at(i as f64 / sr, d);
                }
                Buf { l: o.clone(), r: o, nom: n }
            }
            "fm" => {
                let r = a.n("r", 2.); let ix = a.s("i", 3.); let (mut pc, mut pm) = (0., 0.); let mut o = vec![0.; n];
                for (i, s) in o.iter_mut().enumerate() {
                    let t = i as f64 / sr; let fr = f.at(t, d);
                    *s = (TAU * pc + ix.at(t, d) * (TAU * pm).sin()).sin() * v.at(t, d);
                    pc = (pc + fr / sr).fract(); pm = (pm + fr * r / sr).fract();
                }
                Buf { l: o.clone(), r: o, nom: n }
            }
            "rest" => return Ok(Buf::new(n)),
            "load" => {
                let p = a.w.get("p").ok_or("load needs a file path")?.clone();
                let key = format!("load\u{0}{p}");
                if let Some(b) = self.cache.get(&key) { return Ok(b.clone()) }
                let path = if Path::new(&p).is_absolute() || Path::new(&p).exists() { PathBuf::from(&p) } else { self.dir.join(&p) };
                let b = read_wav(&path, sr)?; self.cache.insert(key, b.clone()); return Ok(b);
            }
            _ => unreachable!(),
        };
        b.declick(sr, 0.0005, 0.002);
        Ok(b)
    }

    fn pat(&mut self, args: &[Arg], ctx: Ctx) -> R<Buf> {
        let (mut pattern, mut snd, mut map) = (None::<String>, None::<Node>, HashMap::<char, Node>::new());
        let (mut step, mut swing) = (0.25 * 60. / self.bpm, 0.);
        for a in args {
            match a {
                Arg::Kv(k, v) if k == "step" => step = self.sc(v, K::T, ctx)?,
                Arg::Kv(k, v) if k == "swing" => swing = self.sc(v, K::N, ctx)?,
                Arg::Kv(k, v) if k.chars().count() == 1 => { map.insert(k.chars().next().unwrap().to_ascii_lowercase(), Node::Call(v.clone(), vec![])); }
                Arg::Kv(k, _) => bail!("pat: unknown option '{k}=' (use step=, swing=, or single-letter sound maps like k=kick)"),
                Arg::T(s) if pattern.is_none() => pattern = Some(s.clone()),
                Arg::T(s) => snd = Some(Node::Call(s.clone(), vec![])),
                Arg::E(e) => snd = Some(e.clone()),
            }
        }
        let pattern = pattern.ok_or("pat needs a pattern, e.g. pat x...x... kick")?;
        let steps: Vec<char> = pattern.chars().filter(|c| !c.is_whitespace() && *c != '|').collect();
        let mut o = Buf::new(0); let mut memo: HashMap<char, Buf> = HashMap::new();
        for (i, &c) in steps.iter().enumerate() {
            if ".-_".contains(c) { continue }
            let (key, vel) = if !map.is_empty() {
                (c.to_ascii_lowercase(), if c.is_ascii_uppercase() { 1.4 } else { 1. })
            } else {
                match c { 'x' | 'o' => ('x', 1.), 'X' | 'O' => ('x', 1.4), '1'..='9' => ('x', (c as u8 - b'0') as f64 / 9.), _ => bail!("pat: unexpected step '{c}' (use x X 1-9 . or letters mapped like k=kick)") }
            };
            if !memo.contains_key(&key) {
                let node = if map.is_empty() { snd.clone().ok_or("pat needs a sound after the pattern, e.g. pat x... kick")? } else { map.get(&key).cloned().ok_or_else(|| format!("pat: letter '{c}' isn't mapped (add {key}=sound)"))? };
                let b = self.eval(&node, ctx)?; memo.insert(key, b);
            }
            let t = i as f64 * step + if i % 2 == 1 { swing * step } else { 0. };
            o.add(&memo[&key], self.ns(t), vel);
        }
        o.nom = self.ns(steps.len() as f64 * step); o.grow(o.nom);
        Ok(o)
    }

    fn notes(&mut self, args: &[Arg], ctx: Ctx) -> R<Buf> {
        let (mut inst, mut step, mut gate, mut tr) = (None::<Node>, 60. / self.bpm, 1., 0.);
        let mut toks = vec![];
        for a in args {
            match a {
                Arg::Kv(k, v) => match k.as_str() {
                    "step" => step = self.sc(v, K::T, ctx)?, "gate" | "legato" => gate = self.sc(v, K::N, ctx)?, "tr" | "transpose" => tr = self.sc(v, K::N, ctx)?,
                    _ => bail!("notes: unknown option '{k}=' (step= gate= tr=)"),
                },
                Arg::E(e) if inst.is_none() => inst = Some(e.clone()),
                Arg::T(s) if inst.is_none() => inst = Some(Node::Call(s.clone(), vec![])),
                Arg::T(s) => toks.push(s.clone()),
                Arg::E(_) => bail!("notes: only one instrument allowed"),
            }
        }
        let inst = inst.ok_or("notes needs an instrument, e.g. notes pluck C4 E G")?;
        let (mut o, mut pos, mut oct) = (Buf::new(0), 0., 4);
        for tk in toks {
            let (body, mult) = match tk.split_once(':') { Some((b, m)) => (b, num(m).ok_or_else(|| format!("notes: bad length in '{tk}'"))?), None => (tk.as_str(), 1.) };
            let dur = step * mult;
            if !matches!(body, "." | "_" | "r" | "-" | "~") {
                let ns: Vec<&str> = body.split(',').collect(); let g = 1. / (ns.len() as f64).sqrt();
                for nt in ns {
                    let m = note_midi(nt, Some(&mut oct)).ok_or_else(|| format!("notes: '{nt}' isn't a note (C4, F#3, Bb, or . for rest)"))?;
                    let b = self.eval(&inst, Ctx { f: mtof(m + tr), d: dur * gate })?;
                    o.add(&b, self.ns(pos), g);
                }
            }
            pos += dur;
        }
        o.nom = self.ns(pos); o.grow(o.nom);
        Ok(o)
    }

    fn fx_node(&mut self, b: Buf, n: &Node, ctx: Ctx) -> R<Buf> {
        match n {
            Node::Call(nm, a) => self.fx(b, nm, a, ctx),
            Node::Pipe(h, ops) => { let mut b = self.fx_node(b, h, ctx)?; for (nm, a) in ops { b = self.fx(b, nm, a, ctx)? } Ok(b) }
            Node::Mix(v) => { let nom = b.nom; let mut o = Buf::new(0); for x in v { let y = self.fx_node(b.clone(), x, ctx)?; o.add(&y, 0, 1.) } o.nom = nom; Ok(o) }
            Node::Seq(_) => bail!("an effect chain can't contain 'then'"),
        }
    }

    fn fx(&mut self, mut b: Buf, name: &str, args: &[Arg], ctx: Ctx) -> R<Buf> {
        let sr = self.sr;
        if name == "@" {
            let Some(Arg::T(s)) = args.first() else { bail!("@ needs a time") };
            let t = self.sc(s, K::T, ctx)?; let mut o = Buf::new(0); o.add(&b, self.ns(t), 1.); return Ok(o);
        }
        if let Some((def, loc)) = self.defs.get(name).cloned() {
            if !self.is_fx(&def, 0) { bail!("'{name}' is a sound, not an effect — mix it with + instead of |") }
            self.depth += 1; if self.depth > 200 { bail!("effect chain '{name}' recurses") }
            let r = self.fx_node(b, &def, ctx).map_err(|e| format!("{e}\n  in '{name}' ({loc})")); self.depth -= 1; return r;
        }
        let sp = self.spec(name).ok_or_else(|| self.unknown(name))?;
        if sp.gen { bail!("'{name}' makes a sound and can't follow '|' — layer it with + instead") }
        let a = self.pargs(&sp, args, ctx)?;
        let n = b.len(); let dur = n as f64 / sr;
        match sp.names[0] {
            "vol" => { let v = a.s("v", 1.); b.gain(sr, |t, d| { let g = v.at(t, d); (g, g) }) }
            "env" => {
                let (at, de) = (a.n("a", 0.005).max(1e-4), a.n("d", 0.3).max(1e-3));
                let m = self.ns(at + de); if m < n { b.set_len(m) }
                b.gain(sr, |t, _| { let g = if t < at { t / at } else { let x = ((t - at) / de).min(1.); (-4. * x).exp() * (1. - x) }; (g, g) })
            }
            "adsr" => {
                let (at, de, s, r) = (a.n("a", 0.01).max(1e-4), a.n("d", 0.1).max(1e-4), a.n("s", 0.7), a.n("r", 0.2).max(1e-4));
                let rs = (dur - r).max(0.);
                b.gain(sr, |t, _| { let mut g = if t < at { t / at } else if t < at + de { 1. - (1. - s) * (t - at) / de } else { s }; if t > rs { g *= (1. - (t - rs) / r).max(0.) } (g, g) })
            }
            "fade" => { let (fi, fo) = (a.n("in", 0.), a.n("out", 0.)); b.gain(sr, |t, d| { let mut g = 1.; if fi > 0. { g *= (t / fi).min(1.) } if fo > 0. { g *= ((d - t) / fo).clamp(0., 1.) } (g, g) }) }
            k @ ("lp" | "hp" | "bp" | "notch" | "peak" | "bass" | "treble") => {
                let kind = match k { "lp" => 0, "hp" => 1, "bp" => 2, "notch" => 3, "peak" => 4, "bass" => 5, _ => 6 };
                let g = a.s("g", 0.); filt(&mut b, sr, kind, &a.s("f", 1000.), &a.s("q", 0.707), &g);
            }
            "formant" => {
                let v = a.w.get("v").cloned().unwrap_or("a".into()); let q = a.n("q", 8.);
                let tab = |c: &str| -> R<[f64; 3]> { Ok(match c { "a" => [800., 1150., 2900.], "e" => [400., 1700., 2600.], "i" => [270., 2140., 2950.], "o" => [450., 800., 2830.], "u" => [325., 700., 2530.], _ => bail!("formant: vowel '{c}'? use a e i o u") }) };
                let vs = v.split('>').map(tab).collect::<R<Vec<_>>>()?; let gains = [1., 0.6, 0.3];
                let mut o = Buf::new(0);
                for (fi, g) in gains.iter().enumerate() {
                    let fs = if vs.len() == 1 { Sig::C(vs[0][fi]) } else { Sig::G(vs.iter().map(|x| x[fi]).collect(), -1., true) };
                    let mut c = b.clone(); filt(&mut c, sr, 2, &fs, &Sig::C(q), &Sig::C(0.)); o.add(&c, 0, *g * 2.);
                }
                o.nom = b.nom; b = o;
            }
            "delay" => {
                let (t, fb, mix, pp) = (a.n("t", 0.25), a.n("fb", 0.4).clamp(0., 0.98), a.n("mix", 0.5), a.n("pp", 0.).clamp(0., 1.));
                let ds = self.ns(t).max(1); let tail = if fb > 0.001 { (t * (0.001f64.ln() / fb.ln())).min(12.) } else { t };
                b.grow(n + self.ns(tail) + ds);
                let (mut dl, mut dr, mut j) = (vec![0.; ds], vec![0.; ds], 0);
                for i in 0..b.len() {
                    let (xl, xr, yl, yr) = (b.l[i], b.r[i], dl[j], dr[j]);
                    dl[j] = xl * (1. - pp * 0.5) + xr * pp * 0.5 + fb * ((1. - pp) * yl + pp * yr);
                    dr[j] = xr * (1. - pp) + fb * ((1. - pp) * yr + pp * yl);
                    b.l[i] = xl + mix * yl; b.r[i] = xr + mix * yr; j = (j + 1) % ds;
                }
                b.trim_tail(1e-4);
            }
            "reverb" => {
                let (size, mix, damp, pre) = (a.n("size", 0.6).clamp(0., 1.), a.n("mix", 0.3).clamp(0., 1.), a.n("damp", 0.5).clamp(0., 1.), a.n("pre", 0.));
                b.grow(n + self.ns(pre + 0.5 + 7. * size)); reverb(&mut b, sr, size, mix, damp, self.ns(pre)); b.trim_tail(1e-4);
            }
            "dist" => { let am = a.s("amt", 4.); let d = dur; for i in 0..n { let k = am.at(i as f64 / sr, d).max(0.01); let nz = k.tanh(); b.l[i] = (b.l[i] * k).tanh() / nz; b.r[i] = (b.r[i] * k).tanh() / nz; } }
            "crush" => {
                let (bits, down) = (a.n("bits", 8.).clamp(1., 24.), a.n("down", 1.).max(1.)); let q = 2f64.powf(bits - 1.);
                for x in [&mut b.l, &mut b.r] { let (mut ph, mut h) = (down, 0.); for s in x.iter_mut() { ph += 1.; if ph >= down { ph -= down; h = (*s * q).round() / q } *s = h } }
            }
            "ring" => { let (f, mix) = (a.s("f", 30.), a.n("mix", 1.)); let mut ph = 0.; for i in 0..n { let m = (TAU * ph).sin(); ph = (ph + f.at(i as f64 / sr, dur) / sr).fract(); let g = 1. - mix + mix * m; b.l[i] *= g; b.r[i] *= g; } }
            "trem" => { let (r, dp) = (a.s("rate", 6.), a.n("depth", 0.6)); let mut ph = 0.; for i in 0..n { let g = 1. - dp * (0.5 + 0.5 * (TAU * ph).sin()); ph = (ph + r.at(i as f64 / sr, dur) / sr).fract(); b.l[i] *= g; b.r[i] *= g; } }
            "vib" => { let (r, dp) = (a.n("rate", 5.).max(0.1), a.n("depth", 0.3)); let amp = 2. * (2f64.powf(dp / 12.) - 1.) / (TAU * r); moddelay(&mut b, sr, 0.0005, amp, r, 0., 1., 0., 1, 0.) }
            "chorus" => { let (r, dp, mix) = (a.n("rate", 0.8), a.n("depth", 0.5), a.n("mix", 0.5)); moddelay(&mut b, sr, 0.01, 0.012 * dp, r, 0., mix, 1., 3, 0.25) }
            "flange" => { let (r, dp, fb, mix) = (a.n("rate", 0.25), a.n("depth", 0.7), a.n("fb", 0.6).clamp(-0.95, 0.95), a.n("mix", 0.5)); moddelay(&mut b, sr, 0.0007, 0.005 * dp, r, fb, mix, 1., 1, 0.1) }
            "phaser" => {
                let (r, dp, fb, mix) = (a.n("rate", 0.4), a.n("depth", 0.8), a.n("fb", 0.5).clamp(-0.95, 0.95), a.n("mix", 0.7));
                for (ch, x) in [&mut b.l, &mut b.r].into_iter().enumerate() {
                    let (mut z, mut fbv) = ([0f64; 6], 0.);
                    for (i, s) in x.iter_mut().enumerate() {
                        let lfo = 0.5 + 0.5 * (TAU * (r * i as f64 / sr + ch as f64 * 0.15)).sin();
                        let fc = 200. * 2f64.powf(dp * 5. * lfo); let tn = (PI * fc / sr).tan(); let c = (tn - 1.) / (tn + 1.);
                        let mut y = *s + fb * fbv;
                        for zz in z.iter_mut() { let o = c * y + *zz; *zz = y - c * o; y = o }
                        fbv = y; *s = (*s + mix * y) / (1. + mix * 0.5);
                    }
                }
            }
            "pan" => { let p = a.s("p", 0.); b.gain(sr, |t, d| { let th = (p.at(t, d).clamp(-1., 1.) + 1.) * PI / 4.; (th.cos() * 2f64.sqrt(), th.sin() * 2f64.sqrt()) }) }
            "wide" => {
                // M/S scaling, plus a mono-compatible complementary-comb (Haas) spread so mono sources widen too
                let w = a.n("w", 1.6).max(0.); let k = ((w - 1.) * 0.35).clamp(0., 0.5); let dd = self.ns(0.011).max(1);
                let m: Vec<f64> = b.mid();
                for i in 0..n { let (mm, s) = (m[i], (b.l[i] - b.r[i]) * 0.5 * w); let h = if i >= dd { k * m[i - dd] } else { 0. }; b.l[i] = mm + s + h; b.r[i] = mm - s - h; }
            }
            "mono" => { for i in 0..n { let m = (b.l[i] + b.r[i]) * 0.5; b.l[i] = m; b.r[i] = m; } }
            "rev" => { b.l.reverse(); b.r.reverse(); b.nom = n; }
            "pitch" => { let s = a.s("semi", 0.); b = resample(&b, sr, |t, d| 2f64.powf(s.at(t, d) / 12.)) }
            "speed" => { let s = a.s("x", 1.); b = resample(&b, sr, |t, d| s.at(t, d)) }
            "stretch" => { let x = a.n("x", 1.).clamp(0.05, 20.); b = stretch(&b, sr, x) }
            "tune" => {
                let r = 2f64.powf(a.n("semi", 0.) / 12.); let nom = b.nom;
                let s = stretch(&b, sr, r); b = resample(&s, sr, |_, _| r); b.set_len(n); b.nom = nom.min(n);
            }
            "cut" => {
                let mut fr = a.n("from", 0.); if fr < 0. { fr += dur } let to = a.n("to", dur).min(dur);
                let (s, e) = (self.ns(fr).min(n), self.ns(to).min(n)); if e <= s { bail!("cut: empty range {fr:.3}s..{to:.3}s (sound is {dur:.3}s)") }
                b = Buf { l: b.l[s..e].to_vec(), r: b.r[s..e].to_vec(), nom: e - s }; b.declick(sr, 0.001, 0.002);
            }
            "len" => { let m = self.ns(a.n("d", dur)); b.set_len(m); b.nom = m; b.declick(sr, 0., 0.002) }
            "pad" => { let (p, q) = (self.ns(a.n("pre", 0.)), self.ns(a.n("post", 0.))); let mut o = Buf::new(0); o.add(&b, p, 1.); o.nom = p + b.nom + q; o.grow(o.nom); b = o }
            "repeat" => {
                let k = a.n("n", 2.).round().max(1.) as usize; let ev = a.v.get("every").map(|s| self.ns(s.v0())).unwrap_or(b.nom).max(1);
                let mut o = Buf::new(0); for i in 0..k { o.add(&b, i * ev, 1.) } o.nom = k * ev; b = o;
            }
            "chop" => {
                let k = a.n("n", 4.).round().max(1.) as usize; let sl = (b.nom.max(1) / k).max(1); let fade = self.ns(0.002);
                let mut o = Buf::new(0);
                let order: Vec<String> = if a.extra.is_empty() { (1..=k).map(|i| i.to_string()).collect() } else { a.extra.clone() };
                for (pos, t) in order.iter().enumerate() {
                    if matches!(t.as_str(), "_" | "." | "-" | "0") { continue }
                    let i: usize = t.parse().map_err(|_| format!("chop: slice '{t}' should be 1..{k} or _"))?;
                    if i < 1 || i > k { bail!("chop: slice {i} out of range 1..{k}") }
                    let st = (i - 1) * sl; let e = (st + sl).min(b.len());
                    let mut c = Buf { l: b.l[st..e].to_vec(), r: b.r[st..e].to_vec(), nom: e - st };
                    c.declick(sr, fade as f64 / sr, fade as f64 / sr); o.add(&c, pos * sl, 1.);
                }
                o.nom = order.len() * sl; o.grow(o.nom); b = o;
            }
            "norm" => { let p = b.peak(); if p > 0. { b.scale(a.n("peak", 0.9) / p) } }
            "comp" => {
                let (thr, ratio) = (a.n("thr", 0.25).max(1e-6), a.n("ratio", 4.).max(1.));
                let (ca, cr) = ((-1. / (a.n("att", 0.005).max(1e-4) * sr)).exp(), (-1. / (a.n("rel", 0.1).max(1e-4) * sr)).exp());
                let (td, mk) = (db(thr), undb(-db(thr) * (1. - 1. / ratio) * 0.5)); let mut env = 0.;
                for i in 0..n { let x = b.l[i].abs().max(b.r[i].abs()); let c = if x > env { ca } else { cr }; env = x + c * (env - x); let ed = db(env); let gr = if ed > td { (td - ed) * (1. - 1. / ratio) } else { 0. }; let g = undb(gr) * mk; b.l[i] *= g; b.r[i] *= g; }
            }
            "trim" => {
                let thr = a.n("thr", 0.001); let lo = (0..n).find(|&i| b.l[i].abs().max(b.r[i].abs()) > thr).unwrap_or(0);
                let hi = (0..n).rev().find(|&i| b.l[i].abs().max(b.r[i].abs()) > thr).map(|i| i + 1).unwrap_or(n).max(lo);
                b = Buf { l: b.l[lo..hi].to_vec(), r: b.r[lo..hi].to_vec(), nom: hi - lo };
            }
            o => bail!("effect '{o}' not implemented"),
        }
        Ok(b)
    }

    // ---- statements ----
    fn run(&mut self, src: &str, prelude: bool) -> R<()> {
        let sts = parse_script(src).map_err(|e| if prelude { format!("preset {e}") } else { e })?;
        let (mut main, mut master, mut wrote): (Vec<(usize, Node)>, Vec<Op>, bool) = (vec![], vec![], false);
        let ctx = Ctx { f: 440., d: 1. };
        for (ln, st) in sts {
            let er = |e: String| format!("line {ln}: {e}");
            match st {
                St::Def(n, node) => {
                    if self.spec(&n).is_some() || matches!(n.as_str(), "pat" | "notes") { return Err(er(format!("'{n}' is a built-in name; pick another"))) }
                    self.defs.insert(n, (node, if prelude { "preset".into() } else { format!("line {ln}") })); self.cache.clear();
                }
                St::Layer(nd) => main.push((ln, nd)),
                St::Master(o) => master.extend(o),
                St::Set(k, v) => {
                    match k.as_str() { "bpm" | "tempo" => self.bpm = v.clamp(1., 2000.), "rate" | "sr" => self.sr = v.clamp(4000., 384000.), _ => self.seed = v as u64 }
                    self.cache.clear();
                }
                St::Out(..) | St::Info(_) if prelude => return Err(er("out/info not allowed in presets".into())),
                St::Out(nd, w) => {
                    let (mut file, mut bits, mut mono) = (None, 16, false);
                    for x in &w {
                        match x.to_lowercase().as_str() { "mono" => mono = true, "24" | "24bit" => bits = 24, "32" | "32f" | "float" => bits = 32, s if s.ends_with(".wav") => file = Some(x.clone()), _ => {} }
                    }
                    let mut b = match &nd { Some(nd) => self.eval(nd, ctx), None => self.render(None, &main, &master, ctx) }.map_err(er)?;
                    let file = file.unwrap_or_else(|| match &nd { Some(Node::Call(n, a)) if a.is_empty() => format!("{n}.wav"), _ => "out.wav".into() });
                    let pk = b.peak(); let mut note = String::new();
                    if pk > 1. { b.scale(0.98 / pk); note = format!("  [clip-guard: scaled {:.1}dB]", db(0.98 / pk)) }
                    write_wav(Path::new(&file), &b, self.sr, bits, mono).map_err(er)?;
                    wrote = true;
                    if !self.quiet { println!("→ {file}{note}\n{}", analyze(&b, self.sr, self.verbose)) }
                }
                St::Info(nd) => {
                    let b = match &nd { Some(nd) => self.eval(nd, ctx), None => self.render(None, &main, &master, ctx) }.map_err(er)?;
                    println!("■ {}\n{}", match &nd { Some(Node::Call(n, a)) if a.is_empty() => n.clone(), Some(_) => format!("line {ln}"), None => "main".into() }, analyze(&b, self.sr, true));
                }
            }
        }
        if !prelude && !wrote && !main.is_empty() {
            let mut b = self.render(None, &main, &master, ctx)?; let pk = b.peak(); if pk > 1. { b.scale(0.98 / pk) }
            write_wav(Path::new("out.wav"), &b, self.sr, 16, false)?;
            if !self.quiet { println!("→ out.wav (no `out` given)\n{}", analyze(&b, self.sr, self.verbose)) }
        }
        Ok(())
    }
    fn render(&mut self, name: Option<&str>, main: &[(usize, Node)], master: &[Op], ctx: Ctx) -> R<Buf> {
        if let Some(n) = name { return self.call(n, &[], ctx) }
        if main.is_empty() { bail!("nothing to render: no top-level sound lines (or name a sound: out kick kick.wav)") }
        let mut o = Buf::new(0);
        for (ln, nd) in main { let b = self.eval(nd, ctx).map_err(|e| format!("{e}\n  (layer on line {ln})"))?; o.add(&b, 0, 1.) }
        for (nm, a) in master { o = self.fx(o, nm, a, ctx)? }
        Ok(o)
    }
}

// ───────────────────────────── DSP helpers ─────────────────────────────

fn blep(t: f64, dt: f64) -> f64 {
    if dt <= 0. { 0. } else if t < dt { let x = t / dt; x + x - x * x - 1. } else if t > 1. - dt { let x = (t - 1.) / dt; x * x + x + x + 1. } else { 0. }
}
fn osc(kind: u8, p: f64, dt: f64, w: f64) -> f64 {
    match kind {
        0 => (TAU * p).sin(),
        1 => 2. * p - 1. - blep(p, dt),
        2 | 4 => { let w = if kind == 2 { 0.5 } else { w.clamp(0.02, 0.98) }; (if p < w { 1. } else { -1. }) + blep(p, dt) - blep((p - w).rem_euclid(1.), dt) }
        _ => 1. - 4. * (p - 0.5).abs(),
    }
}

/// RBJ biquads; kinds: 0 lp 1 hp 2 bp 3 notch 4 peak 5 lowshelf 6 highshelf. f,q,g(dB) may be time-varying.
fn filt(b: &mut Buf, sr: f64, kind: u8, f: &Sig, q: &Sig, g: &Sig) {
    let n = b.len(); let dur = n as f64 / sr; let cst = f.is_c() && q.is_c() && g.is_c();
    let mut c = [0f64; 5]; let mut z = [[0f64; 4]; 2];
    for i in 0..n {
        if i == 0 || (!cst && i % 16 == 0) {
            let t = i as f64 / sr;
            let w0 = TAU * f.at(t, dur).clamp(10., sr * 0.49) / sr; let (sn, cs) = w0.sin_cos(); let qq = q.at(t, dur).max(0.05);
            let al = sn / (2. * qq); let a = undb(g.at(t, dur) / 2.); let sa = a.sqrt() * sn * 2f64.sqrt();
            let (b0, b1, b2, a0, a1, a2) = match kind {
                0 => ((1. - cs) / 2., 1. - cs, (1. - cs) / 2., 1. + al, -2. * cs, 1. - al),
                1 => ((1. + cs) / 2., -(1. + cs), (1. + cs) / 2., 1. + al, -2. * cs, 1. - al),
                2 => (al, 0., -al, 1. + al, -2. * cs, 1. - al),
                3 => (1., -2. * cs, 1., 1. + al, -2. * cs, 1. - al),
                4 => (1. + al * a, -2. * cs, 1. - al * a, 1. + al / a, -2. * cs, 1. - al / a),
                5 => (a * ((a + 1.) - (a - 1.) * cs + sa), 2. * a * ((a - 1.) - (a + 1.) * cs), a * ((a + 1.) - (a - 1.) * cs - sa), (a + 1.) + (a - 1.) * cs + sa, -2. * ((a - 1.) + (a + 1.) * cs), (a + 1.) + (a - 1.) * cs - sa),
                _ => (a * ((a + 1.) + (a - 1.) * cs + sa), -2. * a * ((a - 1.) + (a + 1.) * cs), a * ((a + 1.) + (a - 1.) * cs - sa), (a + 1.) - (a - 1.) * cs + sa, 2. * ((a - 1.) - (a + 1.) * cs), (a + 1.) - (a - 1.) * cs - sa),
            };
            c = [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
        }
        for (ch, x) in [&mut b.l, &mut b.r].into_iter().enumerate() {
            let s = x[i]; let zz = &mut z[ch];
            let y = c[0] * s + c[1] * zz[0] + c[2] * zz[1] - c[3] * zz[2] - c[4] * zz[3];
            zz[1] = zz[0]; zz[0] = s; zz[3] = zz[2]; zz[2] = y; x[i] = y;
        }
    }
}

/// Modulated delay (vibrato/chorus/flanger). delay = base + amp*(0.5+0.5 sin)
#[allow(clippy::too_many_arguments)]
fn moddelay(b: &mut Buf, sr: f64, base: f64, amp: f64, rate: f64, fb: f64, mix: f64, dry: f64, voices: usize, chph: f64) {
    let len = ((base + amp) * sr) as usize + 4;
    for (ch, x) in [&mut b.l, &mut b.r].into_iter().enumerate() {
        let (mut line, mut w, mut fbv) = (vec![0.; len], 0usize, 0.);
        for (i, s) in x.iter_mut().enumerate() {
            let t = i as f64 / sr; line[w] = *s + fb * fbv; let mut acc = 0.;
            for v in 0..voices {
                let ph = v as f64 / voices as f64 + ch as f64 * chph;
                let d = (base + amp * (0.5 + 0.5 * (TAU * (rate * t + ph)).sin())) * sr;
                let rp = (w as f64 - d).rem_euclid(len as f64); let i0 = rp as usize % len; let fr = rp - rp.floor();
                acc += line[i0] * (1. - fr) + line[(i0 + 1) % len] * fr;
            }
            acc /= voices as f64; fbv = acc; *s = *s * dry + acc * mix; w = (w + 1) % len;
        }
    }
}

/// Freeverb-style stereo reverb.
fn reverb(b: &mut Buf, sr: f64, size: f64, mix: f64, damp: f64, pre: usize) {
    let sc = sr / 44100.; let fbk = 0.7 + 0.28 * size; let dmp = damp * 0.4;
    let combs = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617]; let aps = [556, 441, 341, 225];
    let mk = |l: usize, sp: usize| vec![0f64; (((l + sp) as f64) * sc) as usize];
    let mut cb: Vec<[(Vec<f64>, usize, f64); 2]> = combs.iter().map(|&l| [(mk(l, 0), 0, 0.), (mk(l, 23), 0, 0.)]).collect();
    let mut ab: Vec<[(Vec<f64>, usize); 2]> = aps.iter().map(|&l| [(mk(l, 0), 0), (mk(l, 23), 0)]).collect();
    let mut pd = vec![0f64; pre + 1]; let mut pj = 0;
    for i in 0..b.len() {
        let x = (b.l[i] + b.r[i]) * 0.015;
        pd[pj] = x; pj = (pj + 1) % pd.len(); let inp = pd[pj];
        let mut out = [0f64; 2];
        for ch in 0..2 {
            for c in cb.iter_mut() {
                let (buf, j, fs) = &mut c[ch]; let y = buf[*j]; *fs = y * (1. - dmp) + *fs * dmp; buf[*j] = inp + *fs * fbk; *j = (*j + 1) % buf.len(); out[ch] += y;
            }
            for a in ab.iter_mut() { let (buf, j) = &mut a[ch]; let bo = buf[*j]; let y = -out[ch] + bo; buf[*j] = out[ch] + bo * 0.5; *j = (*j + 1) % buf.len(); out[ch] = y; }
        }
        b.l[i] = b.l[i] * (1. - mix) + out[0] * 3. * mix; b.r[i] = b.r[i] * (1. - mix) + out[1] * 3. * mix;
    }
}

/// Variable-rate resampling (cubic). rate(t_in, dur_in) = playback speed.
fn resample(b: &Buf, sr: f64, rate: impl Fn(f64, f64) -> f64) -> Buf {
    let n = b.len(); let dur = n as f64 / sr; let mut o = Buf::new(0); let mut nom = None;
    if n < 2 { return b.clone() }
    let h = |x: &[f64], i: isize, f: f64| { let g = |k: isize| x[k.clamp(0, n as isize - 1) as usize]; let (a, b0, c, d) = (g(i - 1), g(i), g(i + 1), g(i + 2)); b0 + 0.5 * f * (c - a + f * (2. * a - 5. * b0 + 4. * c - d + f * (3. * (b0 - c) + d - a))) };
    let mut p = 0.;
    while p < (n - 1) as f64 && o.l.len() < (sr * 600.) as usize {
        let i = p as isize; let f = p - i as f64;
        o.l.push(h(&b.l, i, f)); o.r.push(h(&b.r, i, f));
        if nom.is_none() && p >= b.nom as f64 { nom = Some(o.l.len()) }
        p += rate(p / sr, dur).max(0.02);
    }
    o.nom = nom.unwrap_or(o.l.len()); o
}

/// WSOLA time-stretch (x = length factor), pitch preserved.
fn stretch(b: &Buf, sr: f64, x: f64) -> Buf {
    let n = b.len(); let w = (((0.04 * sr) as usize).max(64)) & !1; let hs = w / 2; let tol = (w / 4) as isize;
    if n < w { return resample(b, sr, |_, _| 1. / x) }
    let outn = (n as f64 * x) as usize; let m = b.mid();
    let win: Vec<f64> = (0..w).map(|i| 0.5 - 0.5 * (TAU * i as f64 / w as f64).cos()).collect();
    let mut o = Buf::new(outn + w); let mut prev: isize = 0; let mut k = 0;
    loop {
        let op = k * hs; if op >= outn { break }
        let nominal = (op as f64 / x) as isize;
        let pos = if k == 0 { 0 } else {
            let tgt = prev + hs as isize; let (mut best, mut bv) = (nominal, f64::MIN);
            for d in (-tol..=tol).step_by(2) {
                let c = nominal + d; if c < 0 || c as usize + hs >= n || tgt as usize + hs >= n { continue }
                let mut s = 0.; let (mut e1, mut e2) = (1e-9, 1e-9);
                for j in (0..hs).step_by(4) { let (p1, p2) = (m[c as usize + j], m[tgt as usize + j]); s += p1 * p2; e1 += p1 * p1; e2 += p2 * p2; }
                let v = s / (e1 * e2).sqrt(); if v > bv { bv = v; best = c }
            }
            best.max(0)
        };
        if pos as usize >= n { break }
        for j in 0..w { let s = pos as usize + j; if s < n { o.l[op + j] += b.l[s] * win[j]; o.r[op + j] += b.r[s] * win[j]; } }
        prev = pos; k += 1;
    }
    o.l.truncate(outn); o.r.truncate(outn); o.nom = ((b.nom as f64 * x) as usize).min(outn); o
}

// ───────────────────────────── WAV I/O ─────────────────────────────

fn read_wav(p: &Path, sr: f64) -> R<Buf> {
    let d = std::fs::read(p).map_err(|e| format!("can't read {}: {e}", p.display()))?;
    if d.len() < 12 || &d[0..4] != b"RIFF" || &d[8..12] != b"WAVE" { bail!("{} is not a WAV file", p.display()) }
    let u16le = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]); let u32le = |b: &[u8], o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let (mut i, mut fmt, mut ch, mut rate, mut bits, mut data) = (12, 0u16, 0u16, 0u32, 0u16, &d[0..0]);
    while i + 8 <= d.len() {
        let sz = u32le(&d, i + 4) as usize; let body = &d[i + 8..(i + 8 + sz).min(d.len())];
        if &d[i..i + 4] == b"fmt " && body.len() >= 16 { fmt = u16le(body, 0); ch = u16le(body, 2); rate = u32le(body, 4); bits = u16le(body, 14); if fmt == 0xFFFE && body.len() >= 26 { fmt = u16le(body, 24) } }
        else if &d[i..i + 4] == b"data" { data = body }
        i += 8 + sz + (sz & 1);
    }
    if ch == 0 || bits == 0 { bail!("{}: missing fmt chunk", p.display()) }
    let bp = (bits / 8) as usize; let fr = data.len() / (bp * ch as usize);
    let smp = |o: usize| -> f64 {
        let s = &data[o..o + bp];
        match (fmt, bits) {
            (1, 8) => (s[0] as f64 - 128.) / 128., (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f64 / 32768.,
            (1, 24) => ((i32::from_le_bytes([0, s[0], s[1], s[2]])) >> 8) as f64 / 8388608., (1, 32) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64 / 2147483648.,
            (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64, (3, 64) => f64::from_le_bytes(s.try_into().unwrap()), _ => 0.,
        }
    };
    if !matches!((fmt, bits), (1, 8 | 16 | 24 | 32) | (3, 32 | 64)) { bail!("{}: unsupported WAV format {fmt}/{bits}bit", p.display()) }
    let mut b = Buf::new(fr);
    for f in 0..fr { let o = f * bp * ch as usize; b.l[f] = smp(o); b.r[f] = if ch > 1 { smp(o + bp) } else { b.l[f] } }
    if (rate as f64 - sr).abs() > 0.5 { let r = rate as f64 / sr; b = resample(&b, sr, |_, _| r); b.nom = b.len() }
    Ok(b)
}

fn write_wav(p: &Path, b: &Buf, sr: f64, bits: u16, mono: bool) -> R<()> {
    let ch: u16 = if mono { 1 } else { 2 }; let bp = (bits / 8) as u32; let n = b.len() as u32; let dl = n * ch as u32 * bp;
    let mut v = Vec::with_capacity(44 + dl as usize);
    v.extend(b"RIFF"); v.extend((36 + dl).to_le_bytes()); v.extend(b"WAVEfmt "); v.extend(16u32.to_le_bytes());
    v.extend((if bits == 32 { 3u16 } else { 1u16 }).to_le_bytes()); v.extend(ch.to_le_bytes()); v.extend((sr as u32).to_le_bytes());
    v.extend((sr as u32 * ch as u32 * bp).to_le_bytes()); v.extend((ch * bits / 8).to_le_bytes()); v.extend(bits.to_le_bytes());
    v.extend(b"data"); v.extend(dl.to_le_bytes());
    for i in 0..b.len() {
        let fr: Vec<f64> = if mono { vec![(b.l[i] + b.r[i]) * 0.5] } else { vec![b.l[i], b.r[i]] };
        for s in fr {
            let s = s.clamp(-1., 1.);
            match bits { 16 => v.extend(((s * 32767.).round() as i16).to_le_bytes()), 24 => v.extend(&((s * 8388607.).round() as i32).to_le_bytes()[..3]), _ => v.extend((s as f32).to_le_bytes()) }
        }
    }
    if let Some(d) = p.parent() { if !d.as_os_str().is_empty() { std::fs::create_dir_all(d).map_err(|e| e.to_string())? } }
    std::fs::write(p, v).map_err(|e| format!("can't write {}: {e}", p.display()))
}

// ───────────────────────────── analysis (how an LLM "hears") ─────────────────────────────

fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len(); let mut j = 0;
    for i in 1..n { let mut bit = n >> 1; while j & bit != 0 { j ^= bit; bit >>= 1 } j |= bit; if i < j { re.swap(i, j); im.swap(i, j) } }
    let mut len = 2;
    while len <= n {
        let ang = -TAU / len as f64;
        for i in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos(); let (a, b) = (i + k, i + k + len / 2);
                let (vr, vi) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                re[b] = re[a] - vr; im[b] = im[a] - vi; re[a] += vr; im[a] += vi;
            }
        }
        len <<= 1;
    }
}

fn yin(x: &[f64], sr: f64) -> Option<f64> {
    let w = 1024; let maxt = ((sr / 50.) as usize).min(x.len().saturating_sub(w)); let mint = (sr / 2000.) as usize;
    if maxt <= mint + 2 { return None }
    let d: Vec<f64> = (0..=maxt).map(|t| (0..w).map(|j| { let e = x[j] - x[j + t]; e * e }).sum()).collect();
    let mut cm = vec![1.; maxt + 1]; let mut run = 0.;
    for t in 1..=maxt { run += d[t]; cm[t] = d[t] * t as f64 / run.max(1e-12) }
    let mut t = mint.max(2);
    while t < maxt { if cm[t] < 0.2 { while t + 1 < maxt && cm[t + 1] < cm[t] { t += 1 } break } t += 1 }
    if t >= maxt { t = (mint.max(2)..maxt).min_by(|&a, &b| cm[a].total_cmp(&cm[b]))?; if cm[t] > 0.3 { return None } }
    let (a, b, c) = (cm[t - 1], cm[t], cm[t + 1]); let den = a - 2. * b + c;
    let tt = if den.abs() > 1e-12 { t as f64 + 0.5 * (a - c) / den } else { t as f64 };
    Some(sr / tt)
}

fn fmt_hz(f: f64) -> String { if f >= 1000. { let k = f / 1000.; if (k - k.round()).abs() < 0.05 { format!("{:.0}k", k) } else { format!("{:.1}k", k) } } else { format!("{:.0}", f) } }

fn analyze(b: &Buf, sr: f64, full: bool) -> String {
    let n = b.len(); if n == 0 { return "  (empty: 0 samples)".into() }
    let mut s = String::new(); let m = b.mid(); let pk = b.peak();
    let rms = (b.l.iter().chain(&b.r).map(|x| x * x).sum::<f64>() / (2 * n) as f64).sqrt();
    let (me, se) = b.l.iter().zip(&b.r).fold((0., 0.), |(a, c), (l, r)| (a + (l + r) * (l + r), c + (l - r) * (l - r)));
    let cols = 48.min(n); let bars = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let lvl = |d: f64| bars[(((d + 60.) / 60. * 8.).ceil().clamp(0., 8.)) as usize];
    let edges = [20., 80., 200., 500., 1200., 3000., 7000., 14000., 1e9]; let names = ["sub", "bass", "lowmid", "mid", "himid", "pres", "brill", "air"];
    let nf = 2048; let mut grid = vec![[0f64; 8]; cols]; let mut tot = [0f64; 8]; let (mut cw, mut cp) = (0., 0.);
    let win: Vec<f64> = (0..nf).map(|i| 0.5 - 0.5 * (TAU * i as f64 / nf as f64).cos()).collect();
    let mut env = vec![0f64; cols]; let mut loud = (0., 0usize);
    for c in 0..cols {
        let (a, e) = (c * n / cols, ((c + 1) * n / cols).max(c * n / cols + 1));
        env[c] = b.l[a..e].iter().chain(&b.r[a..e]).fold(0., |x: f64, y| x.max(y.abs()));
        let ctr = (a + e) / 2; let st = ctr as isize - nf as isize / 2;
        let mut re: Vec<f64> = (0..nf).map(|j| { let k = st + j as isize; if k >= 0 && (k as usize) < n { m[k as usize] * win[j] } else { 0. } }).collect();
        let e2: f64 = re.iter().map(|x| x * x).sum(); if e2 > loud.0 { loud = (e2, ctr) }
        let mut im = vec![0.; nf]; fft(&mut re, &mut im);
        for k in 1..nf / 2 {
            let f = k as f64 * sr / nf as f64; let p = re[k] * re[k] + im[k] * im[k];
            let bi = edges.iter().position(|&x| f < x).unwrap_or(8).saturating_sub(1).min(7);
            if f >= 20. { grid[c][bi] += p; tot[bi] += p; cw += f * p; cp += p; }
        }
    }
    let _ = writeln_s(&mut s, format!("  {:.3}s  peak {:.1}dB  rms {:.1}dB  {}{}{}",
        n as f64 / sr, db(pk), db(rms),
        if cp > 0. { format!("centroid {}Hz  ", fmt_hz(cw / cp)) } else { String::new() },
        { let st = loud.1.saturating_sub(512); yin(&m[st..(st + 2048).min(n)], sr).filter(|_| pk > 1e-3).map(|f| { let mi = 69. + 12. * (f / 440.).log2(); let r = mi.round(); format!("pitch≈{}{} ({}Hz{:+.0}c)  ", NOTE_NAMES[(r as i64).rem_euclid(12) as usize], (r as i64).div_euclid(12) - 1, fmt_hz(f), (mi - r) * 100.) }).unwrap_or_default() },
        if se > me * 0.01 { format!("stereo width {:.0}%", 100. * se / (me + se)) } else { "mono/centered".into() }));
    let _ = writeln_s(&mut s, format!("  amp  |{}|  ({:.0}ms/col, dB -60..0)", env.iter().map(|&x| lvl(db(x))).collect::<String>(), n as f64 / sr / cols as f64 * 1000.));
    let mx = tot.iter().cloned().fold(1e-30, f64::max);
    let _ = writeln_s(&mut s, format!("  spec {}", (0..8).map(|i| format!("{}{}", names[i], lvl(10. * (tot[i] / mx).max(1e-12).log10()))).collect::<Vec<_>>().join(" ")));
    if pk < 1e-3 { s.push_str("  ⚠ nearly silent\n") }
    if full {
        let gm = grid.iter().flat_map(|r| r.iter()).cloned().fold(1e-30, f64::max); let sh = [' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];
        s.push_str("  spectrogram (time →, dB -60..0 rel. max)\n");
        for bi in (0..8).rev() {
            let row: String = (0..cols).map(|c| sh[(((10. * (grid[c][bi] / gm).max(1e-12).log10() + 60.) / 60. * 9.).round().clamp(0., 9.)) as usize]).collect();
            let _ = writeln_s(&mut s, format!("  {:>8} |{}|", if bi == 7 { "14k+".into() } else { format!("{}-{}", fmt_hz(edges[bi]), fmt_hz(edges[bi + 1])) }, row));
        }
        let _ = writeln_s(&mut s, format!("           0s{:>w$}", format!("{:.2}s", n as f64 / sr), w = cols - 1));
    }
    s.trim_end().to_string()
}
fn writeln_s(s: &mut String, l: String) -> std::fmt::Result { s.push_str(&l); s.push('\n'); Ok(()) }

// ───────────────────────────── presets & help ─────────────────────────────

const PRESETS: &str = include_str!("presets.sono");
const HELP: &str = include_str!("help.txt");

fn help(e: &Eng, topic: &str) -> String {
    if topic == "presets" { return PRESETS.to_string() }
    let mut s = HELP.to_string(); s.push_str("\nOPS (params in order; unit-tagged values find their param anywhere; `key=val` or `key val` also work)\n");
    for sp in &e.specs {
        let ps: Vec<String> = sp.raw.split_whitespace().map(|p| { let (n, r) = p.split_once(':').unwrap(); match r.split_once('=') { Some((_, d)) => format!("{n}={d}"), None => n.to_string() } }).collect();
        s.push_str(&format!("  {} {} {} — {}\n", if sp.gen { "◆" } else { "|" }, sp.names.join("/"), ps.join(" "), sp.help));
    }
    let mut names: Vec<&String> = e.defs.keys().collect(); names.sort();
    s.push_str(&format!("\nPRESETS (built-in sounds, override by redefining; `sono help presets` shows source):\n  {}\n", names.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ")));
    s
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut e = Eng::new();
    if let Err(er) = e.run(PRESETS, true) { eprintln!("internal preset error: {er}"); std::process::exit(2) }
    e.cache.clear();
    let (mut src, mut file) = (None, None);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-v" | "--verbose" => e.verbose = true,
            "-q" | "--quiet" => e.quiet = true,
            "-e" => { i += 1; src = args.get(i).cloned() }
            "-" => { let mut s = String::new(); std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).ok(); src = Some(s) }
            "help" | "-h" | "--help" => { println!("{}", help(&e, args.get(i + 1).map(|s| s.as_str()).unwrap_or(""))); return }
            f => file = Some(f.to_string()),
        }
        i += 1;
    }
    if src.is_none() {
        match &file {
            Some(f) => match std::fs::read_to_string(f) {
                Ok(s) => { src = Some(s); e.dir = Path::new(f).parent().map(|p| p.to_path_buf()).unwrap_or_default(); if e.dir.as_os_str().is_empty() { e.dir = ".".into() } }
                Err(er) => { eprintln!("error: can't read {f}: {er}"); std::process::exit(1) }
            },
            None => { println!("{}", help(&e, "")); return }
        }
    }
    if let Err(er) = e.run(&src.unwrap(), false) { eprintln!("error: {er}"); std::process::exit(1) }
}
