"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const menu = $("#menu-button");
function menuState(open) {
  menu.setAttribute("aria-expanded", String(open));
  $("#nav").classList.toggle("open", open);
  menu.querySelector("use").setAttribute("href", open ? "#cross" : "#menu");
}
menu.onclick = () => menuState(!$("#nav").classList.contains("open"));
$("#nav").onclick = () => menuState(false);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && $("#nav").classList.contains("open")) {
    menuState(false);
    menu.focus();
  }
});

// Each sheet has eleven cells per row. The goal follows the last recorded frame.
const film = $("#film");
const dialog = $("#inspector");
const [nowCanvas, goalCanvas] = $$("#inspector .comparison canvas");
const strip = $("#paper-frames");
const shell = createShellView(examples, shellTraces, inspect, () => {
  display();
  schedule();
});
const allControls = $("#rollouts .transport");
const oneControls = $("#inspector .transport");
const state = { tick: 0, goal: false, playing: !motion.matches, active: -1, visible: true };
const ticksPerInterval = 20;
const endTick = (examples[0].paperFrames.length - 1) * ticksPerInterval;
let timer;
let loaded = 0;

// The overview aligns all seven paper frames across tasks. Between them,
// replay the original observations. The inspector uses actual environment steps.
function frameAt(entry, tick) {
  const i = Math.floor(tick / ticksPerInterval);
  const [first, next] = entry.paperFrames.slice(i, i + 2);
  if (next === undefined) return first;
  return Math.round(first + (next - first) * (tick % ticksPerInterval) / ticksPerInterval);
}
function tickAt(entry, step) {
  if (step === 0) return 0;
  const i = entry.paperFrames.findIndex(s => s >= step);
  const left = entry.paperFrames[i - 1];
  return Math.round((i - 1 + (step - left) / (entry.paperFrames[i] - left)) * ticksPerInterval);
}
function paint(canvas, source, i) {
  if (!source.complete || !source.naturalWidth) return;
  const size = source.naturalWidth / 11;
  canvas.getContext("2d").drawImage(source, i % 11 * size, Math.floor(i / 11) * size, size, size,
                                    0, 0, canvas.width, canvas.height);
}

const reels = examples.map((example, index) => {
  const button = document.createElement("button");
  button.className = "reel";
  button.disabled = true;
  button.setAttribute("aria-label", "Inspect " + example.title + " rollout and goal");
  button.type = "button";
  button.innerHTML = '<canvas width="224" height="224" aria-hidden="true"></canvas>' +
    '<span><b></b><small></small><svg aria-hidden="true"><use href="#expand"/></svg></span>';
  button.querySelector("b").textContent = example.title;
  button.onclick = () => inspect(index);
  film.appendChild(button);
  const image = new Image();
  image.onload = () => {
    button.disabled = false;
    loaded++;
    display();
    if (loaded === examples.length) schedule();
  };
  image.onerror = () => {
    button.disabled = true;
    button.querySelector("b").textContent += " · unavailable";
    loaded++;
    if (loaded === examples.length) schedule();
  };
  image.src = "assets/rollouts/" + example.id + ".webp";
  return { canvas: button.querySelector("canvas"), label: button.querySelector("small"), image };
});

function progress(controls, step, limit, text) {
  const input = controls.querySelector("input");
  input.max = limit;
  input.value = step;
  input.style.setProperty("--progress", (100 * step / limit) + "%");
  input.setAttribute("aria-valuetext", text);
  controls.querySelector("output").value = text;
}
function display() {
  shell.paint(state, frameAt);
  if (state.active < 0) {
    reels.forEach((reel, i) => {
      const entry = examples[i];
      const step = frameAt(entry, state.tick);
      paint(reel.canvas, reel.image, state.goal ? entry.endStep + 1 : step);
      reel.label.textContent = state.goal ? "Goal" : step + " / " + entry.endStep;
    });
    progress(allControls, state.tick, endTick, state.goal ? "Goal" : Math.round(state.tick / endTick * 100) + "%");
    return;
  }
  const entry = examples[state.active];
  const frame = frameAt(entry, state.tick);
  const source = reels[state.active].image;
  paint(nowCanvas, source, frame);
  paint(goalCanvas, source, entry.endStep + 1);
  progress(oneControls, frame, entry.endStep, "Step " + frame + " / " + entry.endStep);
  for (const button of strip.children) {
    button.setAttribute("aria-pressed", String(frame === Number(button.dataset.step)));
  }
  const r = Math.min(entry.terminalL2.length - 1, Math.floor(frame / 25));
  const near = entry.terminalL2[r];
  const distance = entry.terminalDistance?.[r];
  $("#round").textContent = "Planning round " + (r + 1);
  $("#rule").textContent = near ? "Terminal ℓ₂" : "Terminal Vϕ";
  const reason = Number.isFinite(distance)
    ? "The closest predicted endpoint is " + distance.toFixed(2) + " latent units from the goal, " +
      (near ? "below" : "above") + " √192 ≈ 13.86."
    : (near ? "At least one predicted endpoint lies within √192 of the goal." :
              "Every predicted endpoint is at least √192 from the goal.");
  $("#detail").textContent = reason + " LeShell selects the candidate with " +
    (near ? "the smallest Euclidean distance." : "the fewest estimated steps remaining.");
}
function schedule() {
  clearTimeout(timer);
  if (!state.playing || document.hidden || (state.active === -1 && !state.visible && !shell.visible()) ||
      loaded !== examples.length) return;
  const delay = state.tick === endTick ? 1600 : state.tick === 0 ? 600 : state.active < 0 ? 50 : 90;
  timer = setTimeout(() => {
    if (state.active === -1) {
      state.tick = (state.tick + 1) % (endTick + 1);
    } else {
      const e = examples[state.active];
      state.tick = tickAt(e, (frameAt(e, state.tick) + 1) % (e.endStep + 1));
    }
    display();
    schedule();
  }, delay);
}
function setPlaying(on) {
  state.playing = on;
  for (const button of $$(".toggle, .shell-play")) {
    button.querySelector("use").setAttribute("href", on ? "#pause" : "#play");
    button.setAttribute("aria-label", (on ? "Pause" : "Play") + " rollouts");
  }
  schedule();
}
function goalView(active) {
  state.goal = active;
  $("#show-goal").setAttribute("aria-pressed", String(active));
  $("#show-rollout").setAttribute("aria-pressed", String(!active));
  if (active) setPlaying(false);
  display();
}
function seek(step) {
  setPlaying(false);
  state.tick = state.active === -1 ? step : tickAt(examples[state.active], step);
  goalView(false);
}
function inspect(index) {
  if (!reels[index].image.naturalWidth) return;
  const task = examples[index];
  setPlaying(false);
  goalView(false);
  state.active = index;
  shell.select(index);
  $(".projection-info").open = false;
  $("#task-title").textContent = task.title;
  $("#example-caption").textContent = "The paper shows seven frames from step 0 to step " + task.endStep +
    ". The evaluation first recorded success at step " + task.firstSuccess + ".";
  strip.replaceChildren(...task.paperFrames.map(step => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.step = step;
    button.setAttribute("aria-label", "Show paper frame at step " + step);
    button.onclick = () => seek(step);
    const tile = document.createElement("canvas");
    tile.height = tile.width = 224;
    paint(tile, reels[index].image, step);
    button.append(tile, String(step));
    return button;
  }));
  dialog.showModal();
  dialog.scrollTop = 0;
  display();
}
$("#close").onclick = () => dialog.close();
dialog.addEventListener("click", e => {
  const rect = dialog.getBoundingClientRect();
  if (e.target === dialog && (e.clientX < rect.left || e.clientX > rect.right ||
      e.clientY < rect.top || e.clientY > rect.bottom)) dialog.close();
});
dialog.onclose = () => {
  state.active = -1;
  display();
  schedule();
};
$("#show-goal").onclick = () => goalView(true);
$("#show-rollout").onclick = () => goalView(false);
for (const button of $$(".toggle, .shell-play")) {
  button.onclick = () => {
    if (state.goal) goalView(false);
    if (!state.playing && state.tick === endTick) state.tick = 0;
    setPlaying(!state.playing);
    display();
  };
}
for (const input of $$('.transport input')) input.oninput = () => seek(Number(input.value));
motion.addEventListener("change", e => { if (e.matches) setPlaying(false); });
document.addEventListener("visibilitychange", schedule);
new IntersectionObserver(([entry]) => {
  state.visible = entry.isIntersecting;
  schedule();
}).observe(film);
display();
setPlaying(state.playing);

// The time column is fixed at the 25-step goal offset, as in Table 1.
const taskNames = ["TwoRoom", "Push-T", "Reacher", "Cube", "Average"];
function methodRow(planner) {
  const tr = document.createElement("tr");
  tr.classList.toggle("ours", planner.method === "LeShell");
  const name = document.createElement("th");
  name.scope = "row";
  name.textContent = planner.method;
  tr.appendChild(name);
  return tr;
}

function results(offset) {
  for (const button of $$("#offsets button")) {
    button.setAttribute("aria-pressed", String(button.dataset.offset === offset));
  }
  const score = row => row.success[offset][taskNames.length - 1][0];
  const ours = score(planners.find(row => row.method === "LeShell"));
  const runner = planners.filter(row => row.method !== "LeShell").sort((a,b) => score(b) - score(a))[0];
  $("#result-lead").textContent = "LeShell plans 25 actions at a time with 116 predictor calls. At the " +
    offset + "-step offset, its " + ours.toFixed(1) + "% average exceeds " + runner.method + " by " +
    (ours-score(runner)).toFixed(1) + " percentage points.";
  const best = taskNames.map((_, j) => Math.max(...planners.map(row => row.success[offset][j][0])));
  $("#numbers").replaceChildren(...planners.map(planner => {
    const tr = methodRow(planner);
    for (const [j, [mean, deviation]] of planner.success[offset].entries()) {
      const cell = tr.insertCell();
      cell.dataset.label = taskNames[j];
      if (mean === best[j]) cell.classList.add("best");
      const std = document.createElement("small");
      std.textContent = " ± " + deviation.toFixed(1);
      cell.append(mean.toFixed(1), std);
    }
    const time = tr.insertCell();
    time.className = "latency";
    const ms = planner.latency25;
    time.textContent = ms.toLocaleString("en-US", {minimumFractionDigits:1, maximumFractionDigits:2}) + " ms";
    return tr;
  }));
  $("#results-note").textContent = "Mean ± sample standard deviation over five seeds. At the " +
    offset + "-step offset, each method has 1,000 episodes and a budget of " +
    (2 * Number(offset)) + " steps per episode. Bold marks the highest success rate in each column.";
}

$("#efficiency-rows").replaceChildren(...planners.map(planner => {
  const tr = methodRow(planner);
  for (const h of [25,50,75]) {
    for (const metric of ["strict","steps"]) {
      const cell = tr.insertCell();
      const values = planners.map(p => p[metric][h]);
      const opt = metric === "strict" ? Math.max(...values) : Math.min(...values);
      cell.textContent = planner[metric][h].toFixed(1);
      cell.dataset.label = metric === "strict" ? "≤" + h + " (%)" : "Steps";
      if (planner[metric][h] === opt) cell.classList.add("best");
    }
  }
  return tr;
}));
$$("#offsets button").forEach(b => { b.onclick = () => results(b.dataset.offset); });
results("25");

for (const button of $$(".copy")) {
  const saved = button.innerHTML;
  let reset;
  button.addEventListener("click", async () => {
    const source = document.getElementById(button.dataset.copy);
    function selectText() {
      const range = document.createRange();
      range.selectNodeContents(source);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
    }
    let ok = true;
    try {
      await navigator.clipboard.writeText(source.textContent);
    } catch {
      selectText();
      try { ok = document.execCommand("copy"); } catch { ok = false; }
      if (ok) window.getSelection().removeAllRanges();
    }
    button.textContent = ok ? "Copied" : "Text selected";
    clearTimeout(reset);
    reset = setTimeout(() => { button.innerHTML = saved; }, 2100);
  });
}
