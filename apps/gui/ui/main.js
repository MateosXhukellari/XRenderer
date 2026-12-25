// The page: fills the form, starts and stops the runtime through the Rust
// side (src/app.rs) and shows its stats twice a second.
const { invoke } = window.__TAURI__.core;
const $ = (id) => document.getElementById(id);
const CHECKS = ["framegen", "steady", "border", "cursor", "compare", "windowed"];

// The upscaler list's value for FSR 1. A colon can't be in a folder name,
// so no pack can clash with it.
const FSR = ":fsr";

let running = false;
let busy = false; // a start or stop is on its way

function showError(text) {
  $("error").textContent = text || "";
  $("error").hidden = !text;
}

function fill(select, options, chosen) {
  select.replaceChildren(...options.map(([value, text]) => new Option(text, value)));
  if (options.some(([value]) => value === chosen)) select.value = chosen;
}

async function loadChoices(game, upscaler) {
  try {
    const { windows, packs } = await invoke("choices");
    const games = windows.map((w) => [w, w]);
    // Last time's game, even if it isn't open yet.
    if (game && !windows.includes(game)) games.unshift([game, `${game} (not open)`]);
    if (!games.length) games.push(["", "No open windows found"]);
    else if (!game) games.unshift(["", "Choose a game"]);
    fill($("window"), games, game);
    const options = [["", "Bicubic (fastest)"], [FSR, "FSR 1 (sharper, about as fast)"], ...packs.map((p) => [p, p])];
    fill($("pack"), options, upscaler ?? "");
  } catch (e) {
    showError(String(e));
  }
  update();
}

function readForm() {
  const upscaler = $("pack").value;
  const sharpness = $("sharpness").value;
  const s = {
    window: $("window").value,
    pack: upscaler && upscaler !== FSR ? upscaler : null,
    fsr: upscaler === FSR,
    sharpness: sharpness === "off" ? null : Number(sharpness),
    scale: Number($("scale").value),
  };
  for (const id of CHECKS) s[id] = $(id).checked;
  return s;
}

function update() {
  $("options").disabled = running || busy;
  $("compare").disabled = !$("pack").value;
  $("steady").disabled = !$("framegen").checked;
  $("sharpness-row").hidden = $("pack").value !== FSR;
  $("scale-row").hidden = !$("windowed").checked;
  $("scale").disabled = !$("windowed").checked;
  $("toggle").textContent = running ? "Stop" : "Start";
  $("toggle").classList.toggle("stop", running);
  $("toggle").disabled = busy || (!running && !$("window").value);
}

const show = (id, value, unit, digits = 0) => {
  $(id).textContent = value == null ? "–" : `${value.toFixed(digits)} ${unit}`;
};

function render(s) {
  running = s.running;
  $("state").className = `state${running ? (s.away ? " away" : " on") : ""}`;
  const text = !running ? "Stopped" : s.away ? "Paused: game in the background" : "Running";
  // Only on a change: screen readers announce every write.
  if ($("state-text").textContent !== text) $("state-text").textContent = text;
  $("stats").hidden = !s.stats;
  if (s.stats) {
    show("s-fps", s.stats.fps, "fps");
    show("s-game", s.stats.game_fps, "fps");
    show("s-latency", s.stats.latency_ms, "ms", 1);
    show("s-gpu", s.stats.gpu_ms, "ms", 1);
    show("s-vram", s.stats.vram_mb, "MB");
    show("s-ram", s.stats.ram_mb, "MB");
  }
  const log = $("log");
  const lines = s.lines.join("\n");
  if (log.textContent !== lines) {
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    log.textContent = lines;
    if (atEnd) log.scrollTop = log.scrollHeight;
  }
}

let lastError = null;
async function poll() {
  try {
    const s = await invoke("status");
    render(s);
    // Only when it changes, so it doesn't replace a newer message.
    if (s.error !== lastError) showError(s.error);
    lastError = s.error;
  } catch (e) {
    showError(String(e));
  }
  update();
}

async function pollForever() {
  await poll();
  setTimeout(pollForever, 500);
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  const stopping = running;
  const settings = readForm();
  busy = true;
  showError("");
  update();
  try {
    if (stopping) {
      await invoke("stop");
      // It finishes its frame and prints a summary first.
      for (let i = 0; i < 20 && running; i++) {
        await new Promise((r) => setTimeout(r, 250));
        await poll();
      }
      if (running) showError("XRender hasn't stopped yet. Try again in a moment.");
    } else {
      await invoke("start", { settings });
      lastError = null;
      await poll();
    }
  } catch (e) {
    showError(String(e));
  }
  busy = false;
  update();
});

$("refresh").addEventListener("click", () => loadChoices($("window").value, $("pack").value));
$("form").addEventListener("change", update);

(async () => {
  const s = await invoke("load_settings");
  for (const id of CHECKS) $(id).checked = s[id];
  $("scale").value = s.scale;
  $("sharpness").value = s.sharpness == null ? "off" : String(s.sharpness);
  // A value the list doesn't have (an edited file): the default.
  if (!$("sharpness").value) $("sharpness").value = "0.2";
  await loadChoices(s.window, s.fsr ? FSR : s.pack);
  pollForever();
})();
