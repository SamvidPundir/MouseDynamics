// Live demo client: records page-coordinate mouse events, asks the server to
// score the most recent 0.5/1/2 s, and drives the simulated bot.
// Extra controls (human-timing bot, recording) appear with ?advanced in the URL.
(function () {
  const SCORE_EVERY_MS = 250, KEEP_MS = 6000, IDLE_MS = 2500, TASK = "web";
  const NAMES = { gbm: "Feature model (GBM)", mimnet: "Sequence model (MIM-Net)" };

  let live = [];               // recent events [x, y, t_ms]
  let mode = "live";           // live | bot
  let collect = null;          // {kind: "calibrate"|"record", events: [], until, timer}
  let bot = null;              // {steps, i, vt, next, raf, type}
  let lastSent = 0, inflight = false;
  let thresholds = {}, models = [], history = [];

  const $ = (id) => document.getElementById(id);
  const panel = $("panel");
  const msg = (text) => { $("msg").textContent = text || ""; };
  if (/[?&#]advanced\b/.test(location.href)) panel.classList.add("advanced");

  function push(x, y, t) {
    const e = [x, y, Math.round(t * 10) / 10];
    live.push(e);
    const cutoff = t - KEEP_MS;
    while (live.length && live[0][2] < cutoff) live.shift();
    if (collect) collect.events.push(e);
  }

  document.addEventListener("mousemove", (ev) => {
    if (mode !== "live") return;
    push(ev.pageX, ev.pageY, ev.timeStamp || performance.now());
  }, { passive: true });

  // ---------- server calls ----------
  async function post(path, body) {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
                                  body: JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    return data;
  }

  async function init() {
    const s = await (await fetch("/status")).json();
    models = s.models; thresholds = s.thresholds;
    $("models").innerHTML = models.map((m) => `
      <div class="model" id="m_${m}">
        <div class="name"><span>${NAMES[m] || m}</span><span class="val">–</span></div>
        <div class="meter"><div class="fill"></div><div class="thr"></div></div>
      </div>`).join("");
    renderCalibration(s.calibrated);
  }

  function renderCalibration(calibrated) {
    $("cal").textContent = calibrated
      ? "Threshold calibrated to your mouse."
      : "Using the default threshold. Calibrating to your own mouse makes alerts more reliable.";
  }

  function setStatus(kind, title, sub) {
    $("status").className = kind;
    $("verdict").textContent = title;
    $("sub").textContent = sub || "";
  }

  // Pick the longest window that has a score (2 s > 1 s > 0.5 s).
  function best(scores) {
    for (const w of ["2", "1", "0.5"]) if (scores && scores[w] !== undefined) return w;
    return null;
  }

  function render(result) {
    let flagged = 0, voters = 0;
    const point = {};
    for (const m of models) {
      const s = result.scores[m] || {};
      const w = best(s), el = $("m_" + m);
      if (!w) { el.querySelector(".val").textContent = "collecting…"; continue; }
      const p = s[w], thr = (result.thresholds[m] || {})[w] ?? 0.5;
      el.querySelector(".val").textContent = `${(p * 100).toFixed(0)}%`;
      el.querySelector(".fill").style.width = (p * 100).toFixed(1) + "%";
      el.querySelector(".thr").style.left = (thr * 100).toFixed(1) + "%";
      voters += 1; if (p >= thr) flagged += 1;
      point[m] = { p, thr };
    }
    history.push(point); if (history.length > 120) history.shift();
    drawSpark();
    if (!voters) { setStatus("idle", "Checking…", "Keep moving the mouse."); return; }
    if (flagged === voters) setStatus("bot", "Looks automated", "Movement matches scripted cursor patterns.");
    else if (flagged === 0) setStatus("human", "Looks human", "Movement looks natural.");
    else setStatus("unsure", "Not sure", "The two models disagree — still watching.");
  }

  function drawSpark() {
    const c = $("spark"), g = c.getContext("2d"), W = c.width, H = c.height;
    g.clearRect(0, 0, W, H);
    const shades = ["#24365d", "#8a94a6"];
    models.forEach((m, k) => {
      g.strokeStyle = shades[k % shades.length]; g.lineWidth = 1.5; g.beginPath();
      let started = false;
      history.forEach((pt, i) => {
        if (!pt[m]) { started = false; return; }
        const x = (i / 119) * W, y = H - 2 - pt[m].p * (H - 4);
        if (!started) { g.moveTo(x, y); started = true; } else g.lineTo(x, y);
      });
      g.stroke();
    });
    const last = [...history].reverse().find((pt) => Object.keys(pt).length);
    if (last) {
      const thr = Object.values(last)[0].thr;
      g.strokeStyle = "#7a1f2b"; g.setLineDash([3, 3]); g.beginPath();
      const y = H - 2 - thr * (H - 4); g.moveTo(0, y); g.lineTo(W, y); g.stroke(); g.setLineDash([]);
    }
  }

  async function scoreLoop() {
    const now = performance.now();
    const lastT = live.length ? live[live.length - 1][2] : -Infinity;
    const clock = mode === "bot" && bot ? bot.vt : now;
    if (!inflight && live.length >= 4 && lastT > lastSent) {
      if (clock - lastT > IDLE_MS) {
        setStatus("idle", "Waiting for movement", "Use the page normally.");
      } else {
        inflight = true; lastSent = lastT;
        const recent = live.filter((e) => e[2] >= lastT - 2500);
        try { render(await post("/score", { events: recent, task: TASK })); }
        catch (err) { msg("Scoring error: " + err.message); }
        finally { inflight = false; }
      }
    } else if (mode === "live" && live.length && now - lastT > IDLE_MS) {
      setStatus("idle", "Waiting for movement", "Use the page normally.");
    }
    setTimeout(scoreLoop, SCORE_EVERY_MS);
  }

  // ---------- calibration / recording ----------
  function startCollect(kind, seconds) {
    stopAll();
    collect = { kind, events: [], until: performance.now() + seconds * 1000 };
    collect.timer = setInterval(async () => {
      const left = Math.ceil((collect.until - performance.now()) / 1000);
      if (left > 0) {
        msg(kind === "calibrate" ? `Calibrating — browse normally (${left} s)` : `Recording — browse normally (${left} s)`);
        return;
      }
      const job = collect; clearInterval(job.timer); collect = null;
      try {
        if (job.kind === "calibrate") {
          msg("Setting threshold…");
          const s = await post("/calibrate", { events: job.events, task: TASK });
          thresholds = s.thresholds; renderCalibration(true);
          msg("Calibration done.");
        } else {
          const r = await post("/record", { label: "human", events: job.events, task: TASK });
          msg(`Saved ${r.saved}.`);
        }
      } catch (err) { msg("Error: " + err.message); }
    }, 500);
  }

  // ---------- simulated bot ----------
  function startBot(type) {
    stopAll();
    const start = { x: window.scrollX + window.innerWidth * 0.4, y: window.scrollY + window.innerHeight * 0.5 };
    const steps = window.DemoBots.plan(type, 25, start, panel);
    if (!steps.length) { msg("Nothing to click in view — scroll up a little."); return; }
    mode = "bot"; live = []; lastSent = 0;
    const v0 = performance.now();
    bot = { steps, i: 0, vt: v0, next: v0 + steps[0].dt, type };
    $("fakecursor").style.display = "block";
    $("btnBot").textContent = "Stop simulation";
    msg("A script is moving the cursor and clicking links. Your mouse is ignored until it stops.");
    const tick = () => {
      if (!bot) return;
      const now = performance.now();
      // Emit every step whose scheduled time has passed; timestamps follow the
      // bot's own schedule, not the browser's frame timing.
      while (bot.i < bot.steps.length && bot.next <= now) {
        const s = bot.steps[bot.i];
        bot.vt = bot.next;
        if (s.x === null) {
          if (s.el) { s.el.classList.add("flash"); setTimeout(() => s.el.classList.remove("flash"), 250); }
        } else {
          push(s.x, s.y, bot.vt);
          $("fakecursor").style.left = s.x + "px"; $("fakecursor").style.top = s.y + "px";
        }
        bot.i += 1;
        if (bot.i < bot.steps.length) bot.next += bot.steps[bot.i].dt;
      }
      if (bot.i >= bot.steps.length) { stopAll(); msg("Simulation finished."); return; }
      bot.raf = requestAnimationFrame(tick);
    };
    bot.raf = requestAnimationFrame(tick);
  }

  function stopAll() {
    if (bot) { cancelAnimationFrame(bot.raf); bot = null; }
    if (collect) { clearInterval(collect.timer); collect = null; }
    $("fakecursor").style.display = "none";
    $("btnBot").textContent = "Simulate a bot";
    if (mode !== "live") { mode = "live"; live = []; lastSent = 0; }
    msg("");
  }

  // ---------- page content ----------
  const books = [
    ["Deep Learning", "Goodfellow, I., Bengio, Y. & Courville, A.", "006.31 GOO", "Available — 2nd floor"],
    ["Pattern Recognition and Machine Learning", "Bishop, C. M.", "006.4 BIS", "On loan — due 24 Nov"],
    ["Designing Data-Intensive Applications", "Kleppmann, M.", "005.74 KLE", "Available — 2nd floor"],
    ["The Elements of Statistical Learning", "Hastie, T., Tibshirani, R. & Friedman, J.", "519.5 HAS", "Reference only"],
    ["Operating System Concepts, 10th ed.", "Silberschatz, A. et al.", "005.43 SIL", "Available — 1st floor"],
    ["Computer Networks, 6th ed.", "Tanenbaum, A. S. & Feamster, N.", "004.6 TAN", "On loan — due 19 Nov"],
    ["Introduction to Algorithms, 4th ed.", "Cormen, T. H. et al.", "005.1 COR", "Available — 1st floor"],
    ["Human-Computer Interaction, 3rd ed.", "Dix, A. et al.", "004.019 DIX", "Available — 2nd floor"],
  ];
  $("books").innerHTML = books.map(([t, a, c, s]) => `
    <tr><td><a href="#" data-target>${t}</a><br><span style="color:var(--muted)">${a}</span></td>
        <td class="callno">${c}</td>
        <td class="${s.startsWith("On loan") ? "loan" : "avail"}">${s}</td></tr>`).join("");
  document.querySelectorAll('a[href="#"]').forEach((a) => a.addEventListener("click", (e) => e.preventDefault()));
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
  }));

  // ---------- widget controls ----------
  $("btnBot").onclick = () => (bot ? (stopAll(), msg("Simulation stopped.")) : startBot("bezier"));
  $("botHuman").onclick = () => startBot("human_timing");
  $("btnCal").onclick = () => startCollect("calibrate", 30);
  $("btnRec").onclick = () => startCollect("record", 120);
  $("btnMore").onclick = () => {
    panel.classList.toggle("open");
    $("btnMore").textContent = panel.classList.contains("open") ? "Hide details" : "Details";
  };
  $("btnMin").onclick = () => {
    panel.classList.toggle("min");
    $("btnMin").textContent = panel.classList.contains("min") ? "+" : "–";
  };

  init().then(scoreLoop).catch((err) => msg("Server not reachable: " + err.message));
})();
