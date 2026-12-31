use std::env;
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tinyasr::{Models, Transcription};

fn read_u32(r: &mut impl Read) -> io::Result<Option<u32>> {
    let mut b = [0u8; 4];
    match r.read_exact(&mut b) {
        Ok(()) => Ok(Some(u32::from_le_bytes(b))),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(e),
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn transcribe_one(models: &Models, lang: &str, beam: usize, emit_words: bool, pcm: &[f32]) -> Result<String, String> {
    let t0 = Instant::now();
    let mut tr = Transcription::new(models, lang, beam)
        .map_err(|e| format!("Transcription::new failed: {e}"))?;
    tr.push(pcm);
    tr.finish();
    let mut full_text = String::new();
    let mut words_json = String::new();
    if emit_words {
        words_json.push('[');
    }
    let mut first_w = true;
    for piece in tr {
        for w in piece {
            let t = w.text.trim();
            if t.is_empty() {
                continue;
            }
            if !full_text.is_empty() && !w.join {
                full_text.push(' ');
            }
            full_text.push_str(t);
            if emit_words {
                if !first_w {
                    words_json.push(',');
                }
                first_w = false;
                words_json.push_str(&format!(
                    "{{\"t\":\"{}\",\"s\":{:.3},\"e\":{:.3}}}",
                    json_escape(t),
                    w.start,
                    w.end
                ));
            }
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    if emit_words {
        words_json.push(']');
        Ok(format!(
            "{{\"text\":\"{}\",\"elapsed_s\":{:.6},\"audio_s\":{:.4},\"words\":{}}}",
            json_escape(&full_text),
            elapsed,
            (pcm.len() as f64) / 16000.0,
            words_json
        ))
    } else {
        Ok(format!(
            "{{\"text\":\"{}\",\"elapsed_s\":{:.6},\"audio_s\":{:.4}}}",
            json_escape(&full_text),
            elapsed,
            (pcm.len() as f64) / 16000.0
        ))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: tinyasr-eval <model.tzf> <silero_vad.onnx> <lang> [beam=4] [threads=4] [emit_words=0] [jobs=1]");
        std::process::exit(2);
    }
    let model_path = &args[1];
    let vad_path = &args[2];
    let lang = &args[3];
    let beam: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);
    let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
    let emit_words: bool = args.get(6).map(|s| s == "1" || s == "words").unwrap_or(false);
    let jobs: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);

    let mut models = Models::load_file(model_path, vad_path)
        .map_err(|e| format!("load_file failed: {e}"))?;
    models.set_threads(threads);
    eprintln!(
        "[tinyasr-eval] loaded {} | langs={:?} | chunk_ms={} | beam={} | threads={} | jobs={} | words={}",
        model_path,
        models.langs(),
        models.chunk_ms(),
        beam,
        threads,
        jobs,
        emit_words
    );

    let mut stdin = io::stdin().lock();
    let mut stdout = io::BufWriter::new(io::stdout().lock());

    if jobs == 1 {
        while let Some(n) = read_u32(&mut stdin)? {
            let mut raw = vec![0u8; (n as usize) * 4];
            stdin.read_exact(&mut raw)?;
            let pcm: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let line = transcribe_one(&models, lang, beam, emit_words, &pcm)?;
            writeln!(stdout, "{line}")?;
            stdout.flush()?;
        }
        return Ok(());
    }

    // Parallel batch mode: read all queued PCM clips from stdin, process concurrently across `jobs` threads,
    // and emit ordered JSON lines (with total batch wall time logged on stderr).
    let mut clips: Vec<Vec<f32>> = Vec::new();
    while let Some(n) = read_u32(&mut stdin)? {
        let mut raw = vec![0u8; (n as usize) * 4];
        stdin.read_exact(&mut raw)?;
        let pcm: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        clips.push(pcm);
    }

    let n_clips = clips.len();
    let total_audio_s: f64 = clips.iter().map(|c| c.len() as f64 / 16000.0).sum();
    // Longest-Processing-Time-First scheduling eliminates tail stragglers on uneven-length recordings
    // while still writing output in exact original input order.
    let mut order: Vec<usize> = (0..n_clips).collect();
    order.sort_unstable_by(|&a, &b| clips[b].len().cmp(&clips[a].len()));
    let next = AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<Result<String, String>>>> = (0..n_clips).map(|_| std::sync::Mutex::new(None)).collect();
    let t_batch0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..jobs.min(n_clips.max(1)) {
            s.spawn(|| loop {
                let pos = next.fetch_add(1, Ordering::Relaxed);
                if pos >= n_clips {
                    break;
                }
                let idx = order[pos];
                let res = transcribe_one(&models, lang, beam, emit_words, &clips[idx]);
                *results[idx].lock().unwrap() = Some(res);
            });
        }
    });
    let batch_wall_s = t_batch0.elapsed().as_secs_f64();
    eprintln!(
        "[tinyasr-eval] batch_done clips={} audio_s={:.2} wall_s={:.4} throughput={:.2}x RT (jobs={} threads={})",
        n_clips,
        total_audio_s,
        batch_wall_s,
        total_audio_s / batch_wall_s.max(1e-9),
        jobs,
        threads
    );

    for slot in results {
        let line = slot.into_inner().unwrap().expect("missing clip result")?;
        writeln!(stdout, "{line}")?;
    }
    stdout.flush()?;
    Ok(())
}
