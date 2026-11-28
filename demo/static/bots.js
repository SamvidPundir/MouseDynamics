// Synthetic cursor bots — mirror of demo/bots.py.
//  linear:       straight lines, constant speed, fixed 16 ms tick (scripted / Selenium-like)
//  bezier:       curved paths, ease-in-out speed, fixed 16 ms tick (pyHM-like)
//  human_timing: bezier paths with human-like jittered intervals (evasion attempt)
// Each plan is a list of steps {x, y, dt} in page pixels; dwell steps have x = null.
(function () {
  const TICK_MS = 16;

  function rand(a, b) { return a + Math.random() * (b - a); }
  function gauss() { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function ease(u) { return u * u * (3 - 2 * u); }
  function humanDt() {
    let dt = Math.exp(Math.log(16.5) + 0.25 * gauss());
    if (Math.random() < 0.02) dt += rand(60, 300);
    return Math.max(4, dt);
  }

  function targetCenters(avoid) {
    const box = avoid ? avoid.getBoundingClientRect() : null;
    const nodes = Array.from(document.querySelectorAll("[data-target]"));
    return nodes.map((el) => {
      const r = el.getBoundingClientRect();
      return { el, vx: r.left + r.width / 2, vy: r.top + r.height / 2,
               x: r.left + window.scrollX + r.width / 2, y: r.top + window.scrollY + r.height / 2,
               visible: r.width > 0 && r.height > 0 };
    }).filter((t) => t.visible && t.vy > 20 && t.vy < window.innerHeight - 20 &&
                     t.vx > 0 && t.vx < window.innerWidth &&
                     !(box && t.vx > box.left - 30 && t.vy > box.top - 30));  // keep clear of the widget
  }

  function segment(type, from, to) {
    const dx = to.x - from.x, dy = to.y - from.y, dist = Math.hypot(dx, dy) || 1;
    const pts = [];
    if (type === "linear") {
      const steps = Math.max(2, Math.floor(dist / rand(12, 20)));
      for (let i = 1; i <= steps; i++) {
        const u = i / steps; pts.push({ x: Math.round(from.x + u * dx), y: Math.round(from.y + u * dy) });
      }
    } else {
      const nx = -dy / dist, ny = dx / dist;
      const k1 = gauss() * 0.25 * dist, k2 = gauss() * 0.25 * dist;
      const c1 = { x: from.x + dx * 0.3 + nx * k1, y: from.y + dy * 0.3 + ny * k1 };
      const c2 = { x: from.x + dx * 0.7 + nx * k2, y: from.y + dy * 0.7 + ny * k2 };
      const steps = Math.max(4, Math.floor(dist / rand(8, 14)));
      for (let i = 1; i <= steps; i++) {
        const u = ease(i / steps), a = (1 - u) ** 3, b = 3 * (1 - u) ** 2 * u, c = 3 * (1 - u) * u * u, d = u ** 3;
        pts.push({ x: Math.round(a * from.x + b * c1.x + c * c2.x + d * to.x),
                   y: Math.round(a * from.y + b * c1.y + c * c2.y + d * to.y) });
      }
    }
    return pts;
  }

  // Returns [{x, y, dt, el}] for `seconds` of bot activity starting at `start`.
  function plan(type, seconds, start, avoid) {
    const targets = targetCenters(avoid);
    if (!targets.length) return [];
    const steps = [];
    let pos = start, elapsed = 0;
    while (elapsed < seconds * 1000) {
      const t = targets[Math.floor(Math.random() * targets.length)];
      for (const p of segment(type === "human_timing" ? "bezier" : type, pos, t)) {
        const dt = type === "human_timing" ? humanDt() : TICK_MS;
        steps.push({ x: p.x, y: p.y, dt }); elapsed += dt;
      }
      const dwell = rand(150, 400);
      steps.push({ x: null, y: null, dt: dwell, el: t.el }); elapsed += dwell;  // "click"
      pos = t;
    }
    return steps;
  }

  window.DemoBots = { plan, TICK_MS };
})();
