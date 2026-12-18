//! Capture a window, upscale it (bicubic, #13) and present it: the #10
//! spike, plus the click-through overlay and frame pacing from #12. The
//! trained network replaces bicubic in #14.

use std::error::Error;
use std::time::{Duration, Instant};

use xrender_gpu::{
    CursorLock, EdgeProbe, EdgeStats, FrameGenMode, Gpu, Network, OutputWindow, Presenter,
    RepeatCheck, SystemCursor, TargetWindow, WindowCapture, catch_ctrl_c, now_100ns,
    process_memory, refresh_period, scaled_position, set_dpi_aware, stop_requested,
};
use xrender_pack::Pack;

use crate::pacing::{Cadence, Timeline, should_generate};
use crate::soak::{Soak, Verdict};
use crate::watch::{Pass, Watch};

pub const USAGE: &str =
    "usage: xrender-runtime [--window TITLE] [--seconds N] [--pack DIR [--compare]] [--windowed [--scale F]] [--no-border] [--no-cursor] [--probe] [--framegen | --framegen-mix] [--soak] [--debug | --no-debug]

  --window TITLE   exact title of the window to capture (default: Sekiro)
  --seconds N      stop after N seconds (default: until the window closes or Ctrl+C)
  --pack DIR       upscale with this model pack (#14) instead of bicubic. It
                   is used when output = captured size x its scale (e.g.
                   1280x720 -> 1920x1080 for a 1.5x pack); otherwise bicubic
  --compare        with --pack: left half bicubic, right half the model,
                   split by a white line (#83). Nothing is saved
  --windowed       show the output in a normal window instead of the
                   click-through overlay over the game's monitor
  --scale F        with --windowed: output size = captured size x F
                   (default 1.5; the overlay always fills the monitor)
  --no-border      hide the green frame that shows XRender is running
  --no-cursor      overlay: leave the mouse cursor alone. By default, while
                   the game has the keyboard, the cursor is kept inside the
                   game and drawn at its scaled position, so clicks land
                   where the cursor shows (#85)
  --probe          print how hard the game's edges are, once a second (#75):
                   numbers only, nothing is saved. Compare with
                   `python -m xrender_train.edges`
  --framegen       frame generation (#61): when the game runs well below
                   the monitor's refresh rate (e.g. capped at 30 fps on
                   60 Hz), show a frame between every two game frames,
                   made by following the motion between them. Costs one
                   refresh of added latency. Turn off the game's motion
                   blur for it (XRender never changes game settings)
  --framegen-mix   frame generation with a plain 50/50 mix instead (ghosts
                   on motion), to compare
  --soak           memory soak test (#20): exit with code 3 if RAM or VRAM
                   grew from the second minute to the last one. The
                   check is printed after any run of 3 minutes or more;
                   meant for runs of an hour
  --debug          force the D3D debug layer on (default: on in debug builds)
  --no-debug       force it off";

#[derive(Debug, PartialEq)]
pub struct Args {
    pub window: String,
    pub seconds: Option<u64>,
    pub pack: Option<String>,
    pub compare: bool,
    pub windowed: bool,
    pub scale: f32,
    pub border: bool,
    pub cursor: bool,
    pub probe: bool,
    /// Frame generation (#61) and how in-between frames are made.
    pub framegen: Option<FrameGenMode>,
    pub soak: bool,
    pub debug: bool,
}

impl Args {
    pub fn parse(mut it: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut args = Args {
            window: "Sekiro".into(),
            seconds: None,
            pack: None,
            compare: false,
            windowed: false,
            scale: 1.5,
            border: true,
            cursor: true,
            probe: false,
            framegen: None,
            soak: false,
            debug: cfg!(debug_assertions),
        };
        while let Some(a) = it.next() {
            match a.as_str() {
                "--window" => args.window = it.next().ok_or("--window needs a title")?,
                "--seconds" => {
                    let n = it.next().ok_or("--seconds needs a number")?;
                    args.seconds = Some(
                        n.parse()
                            .map_err(|_| format!("--seconds: {n:?} is not a number"))?,
                    );
                }
                "--pack" => args.pack = Some(it.next().ok_or("--pack needs a directory")?),
                "--compare" => args.compare = true,
                "--windowed" => args.windowed = true,
                "--scale" => {
                    let f = it.next().ok_or("--scale needs a number")?;
                    args.scale = f
                        .parse()
                        .ok()
                        .filter(|s: &f32| (1.0..=4.0).contains(s))
                        .ok_or_else(|| format!("--scale: {f:?} is not a number from 1 to 4"))?;
                }
                "--no-border" => args.border = false,
                "--no-cursor" => args.cursor = false,
                "--probe" => args.probe = true,
                "--framegen" => args.framegen = Some(FrameGenMode::Motion),
                "--framegen-mix" => args.framegen = Some(FrameGenMode::Mix),
                "--soak" => args.soak = true,
                "--debug" => args.debug = true,
                "--no-debug" => args.debug = false,
                "-h" | "--help" => return Err("help".into()),
                other => return Err(format!("unknown argument {other:?}")),
            }
        }
        if args.compare && args.pack.is_none() {
            return Err("--compare needs --pack (it shows bicubic next to the model)".into());
        }
        Ok(args)
    }
}

/// Average and maximum of a set of durations. Plain numbers, so the frame
/// loop does no heap allocation.
#[derive(Clone, Copy, Default)]
struct Timing {
    sum: Duration,
    max: Duration,
    count: u32,
}

impl Timing {
    fn add(&mut self, d: Duration) {
        self.sum += d;
        self.max = self.max.max(d);
        self.count += 1;
    }

    fn merge(&mut self, other: Timing) {
        self.sum += other.sum;
        self.max = self.max.max(other.max);
        self.count += other.count;
    }
}

/// Prints "avg X ms, max Y ms", or "n/a" without samples. Formatting
/// happens in `Display`, so printing allocates no temporary strings.
impl std::fmt::Display for Timing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.count == 0 {
            return f.write_str("n/a");
        }
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        write!(
            f,
            "avg {:.2} ms, max {:.2} ms",
            ms(self.sum) / f64::from(self.count),
            ms(self.max)
        )
    }
}

/// "used / budget MB" for [`Gpu::vram`]'s answer, formatted without
/// allocating.
struct Vram(Option<(u64, u64)>);

impl std::fmt::Display for Vram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some((used, budget)) => write!(f, "{} / {} MB", used >> 20, budget >> 20),
            None => f.write_str("n/a"),
        }
    }
}

/// "N MB" for a byte count, or "n/a".
struct Mb(Option<u64>);

impl std::fmt::Display for Mb {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(b) => write!(f, "{:.1} MB", b as f64 / f64::from(1u32 << 20)),
            None => f.write_str("n/a"),
        }
    }
}

/// "median 0.97, hard steps 87.3% (N edges)" for an edge histogram (#75).
struct Edges(EdgeStats);

impl std::fmt::Display for Edges {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.median() {
            Some(m) => write!(
                f,
                "median steepness {m:.2}, hard steps {:.1}% ({} edges)",
                100.0 * self.0.hard_share(),
                self.0.edges()
            ),
            None => f.write_str("no strong edges"),
        }
    }
}

/// Per-second counters, printed and reset once a second.
#[derive(Clone, Copy, Default)]
struct Stats {
    presented: u32,
    /// New game frames received (= presented without frame generation).
    game: u32,
    /// Presents that were generated frames (#61).
    generated: u32,
    /// While generating, refreshes that reached the newest frame (t = 1)
    /// because the next one was not in yet: the picture stops there (#109).
    late: u32,
    /// Captured frames skipped because they repeated the previous picture
    /// (games that hand Windows each frame twice; frame generation only).
    repeats: u32,
    /// CPU wait for the repeat check's answer from the GPU.
    repeat_wait: Timing,
    /// CPU time of upscale + Present. Both only queue GPU work, so this is
    /// not GPU cost; `upscale_gpu` is.
    present_cpu: Timing,
    /// GPU time of the upscale pass, from timestamp queries (#15).
    upscale_gpu: Timing,
    /// Added latency: the vblank where DWM would have shown the game frame
    /// (WGC's timestamp) -> the vblank where our copy went on screen.
    added: Timing,
}

impl Stats {
    fn merge(&mut self, other: Stats) {
        self.presented += other.presented;
        self.game += other.game;
        self.generated += other.generated;
        self.late += other.late;
        self.repeats += other.repeats;
        self.repeat_wait.merge(other.repeat_wait);
        self.present_cpu.merge(other.present_cpu);
        self.upscale_gpu.merge(other.upscale_gpu);
        self.added.merge(other.added);
    }
}

/// Printed at start with frame generation. In-game motion blur smears the
/// edges the motion search matches, so in-between frames come out worse
/// (DECISIONS, 2026-12-17). XRender must not change game settings, so it
/// can only ask.
const MOTION_BLUR_HINT: &str = "frame generation: tip: turn off the game's motion blur. Blurred edges are hard to follow, so in-between frames come out smeared (XRender doesn't change game settings)";

/// " | game N fps, generated M%, late L, repeats R" for the stats line with --framegen, or
/// nothing without it.
struct FrameGen(Option<Stats>);

impl std::fmt::Display for FrameGen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Some(s) = self.0 else { return Ok(()) };
        let share = if s.presented == 0 {
            0.0
        } else {
            100.0 * f64::from(s.generated) / f64::from(s.presented)
        };
        write!(
            f,
            " | game {} fps, generated {share:.0}%, late {}, repeats {} (check {})",
            s.game, s.late, s.repeats, s.repeat_wait
        )
    }
}

/// `size` x `factor`, rounded, at least 1x1.
fn scaled(size: (u32, u32), factor: f32) -> (u32, u32) {
    let s = |v: u32| ((v as f32 * factor).round() as u32).max(1);
    (s(size.0), s(size.1))
}

/// Runs until the window closes, Ctrl+C or `--seconds`. Returns false when
/// `--soak` was given and memory grew (#20).
pub fn run(args: &Args) -> Result<bool, Box<dyn Error>> {
    set_dpi_aware();
    // Ctrl+C ends the loop instead of the process, so the cursor is always
    // given back (#85) and the summary is printed.
    catch_ctrl_c()?;
    let target = TargetWindow::find(&args.window).ok_or_else(|| {
        format!(
            "no window titled {:?}. Is it open? The title must match exactly.",
            args.window
        )
    })?;
    if target.is_minimized() {
        return Err("the target window is minimized; restore it first".into());
    }

    let gpu = Gpu::new(args.debug)?;
    println!("D3D11 device created (debug layer: {})", gpu.debug_layer());
    let mut capture = WindowCapture::new(&gpu, target)?;

    // Wait for the first frame to learn the size before opening our window.
    let started = Instant::now();
    let (width, height) = loop {
        if let Some(f) = capture.latest_frame()? {
            break (f.width, f.height);
        }
        if started.elapsed() > Duration::from_secs(3) {
            return Err("no frame from Windows Graphics Capture in 3 s".into());
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    println!("capturing {:?}: client area {width}x{height}", args.window);

    let window = if args.windowed {
        let (w, h) = scaled((width, height), args.scale);
        OutputWindow::new("XRender (capture -> upscale -> present)", w, h)?
    } else {
        OutputWindow::overlay("XRender", target)?
    };
    // Our window is click-through and never takes focus, but the console
    // this was started from still has it: hand the keyboard to the game.
    if target.bring_to_front() {
        println!("output is click-through; the game has the keyboard. Stop: click here, Ctrl+C.");
    } else {
        println!(
            "output is click-through. Click the game (or Alt+Tab to it) to play. Stop: Ctrl+C here."
        );
    }
    let (ow, oh) = window.size();
    let mut presenter = Presenter::new(&gpu, &window)?;
    match &args.pack {
        Some(dir) => {
            let pack = Pack::load_dir(dir).map_err(|e| format!("model pack {dir:?}: {e}"))?;
            let net = Network::new(&gpu, &pack)?;
            match net.output_size(width, height) {
                Some(size) if size == (ow, oh) => println!(
                    "upscaling {width}x{height} -> {ow}x{oh} with model {:?}",
                    net.name()
                ),
                other => println!(
                    "model {:?} makes {other:?} from {width}x{height}, not {ow}x{oh}: using bicubic until the size fits",
                    net.name()
                ),
            }
            presenter.set_network(Some(net));
            if args.compare {
                presenter.set_compare(&gpu, true)?;
                println!("side by side: LEFT = bicubic, RIGHT = model (white line between)");
            }
        }
        None => println!("upscaling {width}x{height} -> {ow}x{oh} (bicubic)"),
    }
    presenter.set_border(args.border);
    // Frame generation (#61): generate only while the game is well below
    // the monitor's refresh rate.
    let refresh = refresh_period();
    if args.framegen.is_some() {
        let motion = presenter.set_framegen(&gpu, args.framegen)?;
        let how = if motion {
            "frames follow the motion"
        } else {
            "50/50 mix (ghosts on motion)"
        };
        match refresh {
            Some(r) => println!(
                "frame generation: on when the game runs at {:.0} fps or less ({:.1} Hz monitor); {how}",
                1.0 / (1.5 * r.as_secs_f64()),
                1.0 / r.as_secs_f64()
            ),
            None => println!("frame generation: monitor refresh rate unknown, so it stays off"),
        }
        println!("{MOTION_BLUR_HINT}");
    }
    let mut cadence = Cadence::new();
    let mut soak = Soak::new();
    let mut generating = false;
    let mut repeats = match args.framegen {
        Some(_) => Some(RepeatCheck::new(&gpu)?),
        None => None,
    };
    // Overlay: keep the cursor in the game and draw it scaled (#85).
    let mut cursor_lock = (args.cursor && !args.windowed).then(CursorLock::new);
    if let Some(lock) = &cursor_lock {
        if lock.can_hide() {
            println!(
                "cursor: kept inside the game and drawn at its scaled position (--no-cursor: off)"
            );
        } else {
            println!(
                "cursor: kept inside the game; Windows' cursor can't be hidden here (Magnification API unavailable)"
            );
        }
    }
    let mut cursor_showing = None;
    let mut probe = if args.probe {
        println!(
            "edge probe on: median edge steepness ~1.0 = no anti-aliasing, ~0.7 = supersampled, ~0.5 = blurred (FXAA/TAA)"
        );
        Some(EdgeProbe::new(&gpu)?)
    } else {
        None
    };
    let mut probe_total = EdgeStats {
        counts: [0; xrender_gpu::EDGE_BINS],
    };
    if let Some(first) = capture.frame() {
        presenter.present(&gpu, first)?;
    }
    let mut size = (width, height);

    let deadline = args.seconds.map(|s| started + Duration::from_secs(s));
    let mut stats = Stats::default();
    let mut total = Stats::default();
    let mut second = Instant::now();
    let mut seconds = 0u64;
    // Frame pacing: wait until the swap chain has room for one frame, then
    // take the newest captured frame and present it. Waiting first means the
    // frame we pick is as fresh as possible when it goes on screen.
    let mut slot = false;
    // Which picture each refresh shows while generating (#109), and the
    // pending new frame's own timestamp (None without one) and whether it
    // follows a gap or resize (then it must not be mixed with the one
    // before). With the repeat check, a frame is new once its answer says so.
    let mut timeline = Timeline::new();
    let mut pending: Option<(Option<i64>, bool)> = None;
    // Timestamped lines for unusual events: frame gaps, stalls, focus (#72).
    let mut watch = Watch::new(started);
    watch.title(Instant::now(), &args.window, target);

    loop {
        let pass_start = Instant::now();
        let mut pass = Pass::default();
        let open = window.pump();
        pass.pump = pass_start.elapsed();
        if !(open
            && !stop_requested()
            && target.is_alive()
            && deadline.is_none_or(|d| Instant::now() < d))
        {
            break;
        }
        watch.windows(Instant::now(), target);
        if !slot {
            let t = Instant::now();
            // A short timeout keeps the window responsive if nothing shows.
            // With the repeat check, an arriving frame wakes the loop too,
            // so its check runs on the GPU before the slot opens.
            let wait = Duration::from_millis(50);
            slot = if repeats.is_some() {
                presenter.wait_for_slot_or_frame(&capture, wait)
            } else {
                presenter.wait_for_slot(wait)
            };
            pass.wait = t.elapsed();
        }
        if let Some(lock) = &mut cursor_lock {
            let focused = TargetWindow::foreground() == Some(target);
            let game = target
                .client_on_screen()
                .filter(|g| focused && g.width > 0 && g.height > 0);
            lock.hold(game);
            let cursor = SystemCursor::read();
            let draw = game
                .zip(cursor)
                .and_then(|(g, c)| scaled_position((c.x, c.y), g, (ow, oh)).map(|at| (c, at)));
            presenter.set_cursor(&gpu, draw);
            let showing = draw.map(|(c, _)| c.showing);
            if showing != cursor_showing {
                cursor_showing = showing;
                let state = match showing {
                    Some(true) => "over the game, shown",
                    Some(false) => "over the game, hidden by the game",
                    None => "not over the game (or the game is not focused)",
                };
                println!(
                    "[{:>8.3} s] cursor: {state}",
                    started.elapsed().as_secs_f64()
                );
            }
        }
        // With the repeat check, frames are pulled (and their check
        // submitted) as they arrive; otherwise only when a slot is free.
        // The newest new frame this pass, by its timestamp (only the newest
        // matters: the capture holds only it).
        let mut newest: Option<Option<i64>> = None;
        if slot || repeats.is_some() {
            let t = Instant::now();
            let latest = capture.latest_frame()?;
            pass.capture = t.elapsed();
            if let Some(frame) = latest {
                match &mut repeats {
                    Some(check) => check.submit(&gpu, frame)?,
                    None => newest = Some(frame.captured()),
                }
            }
        }
        if let Some(check) = &mut repeats {
            // A repeat of the last picture is not a game frame: skip it, or
            // a game sending each frame twice looks like 60 fps and frame
            // generation never runs. Take the answers the GPU has; when a
            // frame may be shown, wait for all of them.
            while let Some(c) = check.next(&gpu, slot)? {
                if c.repeat {
                    // The picture in `capture` is unchanged, so a new frame
                    // pulled before it is still the one to show.
                    stats.repeats += 1;
                } else {
                    newest = Some(c.captured);
                }
            }
            if slot {
                stats.repeat_wait.add(check.take_wait());
            }
        }
        if let Some(captured) = newest {
            // A new game frame: it is the pending one until shown.
            let now = now_100ns();
            let continuous = captured.is_some_and(|c| cadence.push(c));
            timeline.arrive(captured.unwrap_or(now), now);
            let resized = capture.frame().is_some_and(|f| (f.width, f.height) != size);
            pending = Some((captured, !continuous || resized));
            let generate = args.framegen.is_some()
                && refresh.is_some_and(|r| should_generate(cadence.interval(), r));
            if generate != generating {
                generating = generate;
                let fps = cadence.fps().unwrap_or(0.0);
                println!(
                    "[{:>8.3} s] frame generation: {} (game ~{fps:.0} fps)",
                    started.elapsed().as_secs_f64(),
                    if generate { "generating" } else { "paused" }
                );
            }
        }
        if slot {
            let t = Instant::now();
            // The game time this refresh shows: while generating, behind
            // the newest frame by the measured delay; otherwise as soon as
            // a frame is in.
            let g = if generating {
                let fallback = cadence.interval().map_or(500_000, |i| i * 3 / 2);
                now_100ns() - timeline.delay(fallback)
            } else {
                i64::MAX
            };
            let mut presented = false;
            if timeline.should_push(g)
                && let Some((captured, fresh_start)) = pending.take()
            {
                // A repeat pulled after the new frame replaced it in
                // `capture`: same picture, so give it back its time.
                capture.restamp(captured);
                let frame = capture.frame().expect("a frame was pulled");
                watch.frame(Instant::now(), frame.age_ms());
                if (frame.width, frame.height) != size {
                    size = (frame.width, frame.height);
                    println!("resized: {}x{}", size.0, size.1);
                }
                let was = presenter.using_network();
                if !(generating && presenter.push_frame(&gpu, frame)?) {
                    presenter.present(&gpu, frame)?;
                    presented = true;
                }
                timeline.push();
                if fresh_start || presented {
                    // Not mixed with the frame before a gap or resize; a
                    // frame shown as is starts over too.
                    presenter.forget_previous();
                    timeline.forget_previous();
                }
                if presented {
                    timeline.shown(1.0);
                }
                if args.pack.is_some() && presenter.using_network() != was {
                    let now = if presenter.using_network() {
                        "model"
                    } else {
                        "bicubic"
                    };
                    println!("now upscaling with: {now}");
                }
                if let Some(p) = &probe {
                    p.add(&gpu, frame);
                }
                stats.game += 1;
            }
            if !presented
                && generating
                && !timeline.idle()
                && let (Some((tpos, shown)), Some(frame)) = (timeline.position(g), capture.frame())
            {
                presenter.present_between(&gpu, frame, tpos, Some(shown))?;
                timeline.shown(tpos);
                if tpos > 0.0 && tpos < 1.0 {
                    stats.generated += 1;
                } else if tpos >= 1.0 {
                    stats.late += 1;
                }
                presented = true;
            }
            if presented {
                pass.present = t.elapsed();
                stats.present_cpu.add(pass.present);
                stats.presented += 1;
                slot = false;
            } else {
                // Nothing new (a static window sends no frames): keep the
                // slot and sleep until a frame comes, instead of spinning.
                capture.wait_for_frame(Duration::from_millis(50));
            }
        }
        if let Some(d) = presenter.displayed_latency() {
            stats.added.add(d);
            watch.latency(Instant::now(), d);
        }
        if let Some(d) = presenter.upscale_gpu_time(&gpu) {
            stats.upscale_gpu.add(d);
        }
        if let Some(e) = probe.as_mut().and_then(|p| p.poll(&gpu)) {
            for (t, c) in probe_total.counts.iter_mut().zip(e.counts) {
                *t += c;
            }
            println!(
                "[{:>8.3} s] edges: {}",
                started.elapsed().as_secs_f64(),
                Edges(e)
            );
        }
        let now = Instant::now();
        watch.pass(now, now - pass_start, &pass);
        if second.elapsed() >= Duration::from_secs(1) {
            watch.title(now, &args.window, target);
            if let Some(p) = &mut probe {
                p.flush(&gpu);
            }
            let ram = process_memory();
            let vram = gpu.vram();
            soak.second(ram.unwrap_or(0), vram.map_or(0, |v| v.0));
            println!(
                "[{:>8.3} s] {:>3} fps | upscale GPU: {} | upscale+Present CPU: {} | added latency: {} | VRAM: {} | RAM: {}{}",
                now.duration_since(started).as_secs_f64(),
                stats.presented,
                stats.upscale_gpu,
                stats.present_cpu,
                stats.added,
                Vram(vram),
                Mb(ram),
                FrameGen(args.framegen.is_some().then_some(stats)),
            );
            total.merge(stats);
            seconds += 1;
            stats = Stats::default();
            second = Instant::now();
        }
    }
    println!(
        "done: {} frames in {seconds} s, frame texture created {} time(s)",
        total.presented,
        capture.resizes()
    );
    if args.framegen.is_some() {
        println!(
            "frame generation: {} game frames, {} generated ({} shown in all), {} late, {} repeated captures skipped (check wait {})",
            total.game,
            total.generated,
            total.presented,
            total.late,
            total.repeats,
            total.repeat_wait
        );
    }
    println!(
        "added latency (game frame's vblank -> ours): {} ({} samples)",
        total.added, total.added.count
    );
    println!(
        "upscale GPU time: {} ({} samples)",
        total.upscale_gpu, total.upscale_gpu.count
    );
    if probe.is_some() {
        println!("edges over the run: {}", Edges(probe_total));
    }
    let verdict = soak.verdict();
    match &verdict {
        Verdict::TooShort => {
            if args.soak {
                println!(
                    "soak: too short for a verdict (needs {} s; meant for an hour)",
                    Soak::MIN_SECONDS
                );
            }
        }
        Verdict::Done {
            ram,
            vram,
            ram_flat,
            vram_flat,
        } => {
            let word = |flat: bool| if flat { "flat" } else { "GREW" };
            println!(
                "soak: RAM {} -> {} ({}), VRAM {} -> {} ({}); minute 2 vs last minute, medians; RAM peak {}",
                Mb(Some(ram.0)),
                Mb(Some(ram.1)),
                word(*ram_flat),
                Mb(Some(vram.0)),
                Mb(Some(vram.1)),
                word(*vram_flat),
                Mb(Some(soak.peak_ram())),
            );
        }
    }
    Ok(!(args.soak && matches!(verdict, Verdict::Done { .. }) && !verdict.flat()))
}

#[cfg(test)]
mod tests {
    use super::{Args, scaled};
    use xrender_gpu::FrameGenMode;

    fn parse(a: &[&str]) -> Result<Args, String> {
        Args::parse(a.iter().map(|s| s.to_string()))
    }

    #[test]
    fn defaults() {
        let a = parse(&[]).unwrap();
        assert_eq!(a.window, "Sekiro");
        assert_eq!(a.seconds, None);
        assert_eq!(a.pack, None);
        assert!(!a.compare);
        assert!(!a.windowed);
        assert_eq!(a.scale, 1.5);
        assert!(a.border);
        assert!(a.cursor);
        assert!(!a.probe);
        assert!(a.framegen.is_none());
        assert!(!a.soak);
        assert_eq!(a.debug, cfg!(debug_assertions));
    }

    #[test]
    fn flags() {
        let a = parse(&[
            "--window",
            "Untitled - Notepad",
            "--seconds",
            "5",
            "--pack",
            "packs/m",
            "--compare",
            "--windowed",
            "--scale",
            "2",
            "--no-border",
            "--no-cursor",
            "--probe",
            "--framegen",
            "--soak",
            "--no-debug",
        ])
        .unwrap();
        assert_eq!(
            a,
            Args {
                window: "Untitled - Notepad".into(),
                seconds: Some(5),
                pack: Some("packs/m".into()),
                compare: true,
                windowed: true,
                scale: 2.0,
                border: false,
                cursor: false,
                probe: true,
                framegen: Some(FrameGenMode::Motion),
                soak: true,
                debug: false
            }
        );
    }

    #[test]
    fn errors() {
        assert!(parse(&["--seconds", "x"]).is_err());
        assert!(parse(&["--window"]).is_err());
        assert!(parse(&["--pack"]).is_err());
        assert!(parse(&["--compare"]).is_err()); // needs --pack
        assert!(parse(&["--bogus"]).is_err());
        assert!(parse(&["--scale", "0.5"]).is_err());
        assert!(parse(&["--scale", "x"]).is_err());
    }

    #[test]
    fn scaling() {
        assert_eq!(scaled((1280, 720), 1.5), (1920, 1080));
        assert_eq!(scaled((960, 540), 2.0), (1920, 1080));
        assert_eq!(scaled((0, 0), 2.0), (1, 1));
    }
}
