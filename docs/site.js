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

// Each sheet contains the 76 consecutive RGB observations and the held-out goal.
const film = $("#film");
const dialog = $("#inspector");
const [nowCanvas, goalCanvas] = $$("#inspector canvas");
const sliders = $$('input[type="range"]');
const transport = $$(".toggle");
const limit = 75;
const state = { step: 0, goal: false, playing: !motion.matches, active: -1, visible: true };
let timer;
let loaded = 0;

function paint(canvas, source, i) {
  if (!source.complete || !source.naturalWidth) return;
  const side = canvas.width;
  canvas.getContext("2d").drawImage(source, i % 11 * side, Math.floor(i / 11) * side, side, side,
                                    0, 0, side, side);
}

const reels = examples.map((example, index) => {
  const button = document.createElement("button");
  button.className = "reel";
  button.setAttribute("aria-label", "Inspect " + example.title + " rollout and goal");
  button.type = "button";
  button.innerHTML = '<canvas width="224" height="224" aria-hidden="true"></canvas>' +
    '<span><b></b><svg aria-hidden="true"><use href="#expand"/></svg></span>';
  button.querySelector("b").textContent = example.title;
  button.onclick = () => inspect(index);
  film.appendChild(button);
  const image = new Image();
  image.onload = () => {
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
  return { canvas: button.querySelector("canvas"), image };
});

function display() {
  const frame = state.step;
  if (state.active < 0) {
    for (const reel of reels) paint(reel.canvas, reel.image, state.goal ? 76 : frame);
  } else {
    const entry = examples[state.active];
    const source = reels[state.active].image;
    paint(nowCanvas, source, frame);
    paint(goalCanvas, source, 76);
    const r = Math.min(2, Math.floor(frame / 25));
    const minDistance = entry.terminalDistance[r];
    const near = minDistance < Math.sqrt(192);
    $("#round").textContent = "Planning round " + (r + 1) + " of 3";
    $("#rule").textContent = near ? "Terminal ℓ₂" : "Terminal Vϕ";
    $("#detail").textContent = "The closest predicted endpoint is " + minDistance.toFixed(2) +
      " latent units from the goal, " + (near ? "below" : "above") +
      " √192 ≈ 13.86. LeShell selects the candidate with " +
      (near ? "the smallest Euclidean distance." : "the fewest estimated steps remaining.");
  }
  for (const input of sliders) {
    input.value = frame;
    input.style.setProperty("--progress", (100 * frame / limit) + "%");
    input.setAttribute("aria-valuetext", "Step " + frame + " of " + limit);
  }
  for (const label of $$(".counter")) {
    label.value = state.goal ? "Goal image" : "Step " + String(frame).padStart(2, "0") + " / 75";
  }
}
function schedule() {
  clearTimeout(timer);
  if (!state.playing || document.hidden || (state.active === -1 && !state.visible) ||
      loaded !== examples.length) return;
  const delay = state.step === limit ? 1550 : state.step === 0 ? 680 : 90;
  timer = setTimeout(() => {
    state.step = (state.step + 1) % (limit + 1);
    display();
    schedule();
  }, delay);
}
function setPlaying(on) {
  state.playing = on;
  for (const button of transport) {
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
function inspect(index) {
  const task = examples[index];
  setPlaying(false);
  goalView(false);
  state.active = index;
  $("#task-title").textContent = task.title;
  $("#example-caption").textContent = "First success at step " + task.firstSuccess +
    ". This example continues through step 75 to show all three plans. Evaluation stops at first success.";
  dialog.showModal();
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
transport.forEach(button => {
  button.onclick = () => {
    if (state.goal) goalView(false);
    if (!state.playing && state.step === limit) state.step = 0;
    setPlaying(!state.playing);
    display();
  };
});
sliders.forEach(input => {
  input.oninput = () => {
    state.step = Number(input.value);
    setPlaying(false);
    goalView(false);
  };
});
motion.addEventListener("change", e => { if (e.matches) setPlaying(false); });
document.addEventListener("visibilitychange", schedule);
new IntersectionObserver(([entry]) => {
  state.visible = entry.isIntersecting;
  schedule();
}).observe(film);
display();
setPlaying(state.playing);

// The latency column always measures the standard 25-step offset.
function results(offset) {
  for (const button of $$("#offsets button")) {
    button.setAttribute("aria-pressed", String(button.dataset.offset === offset));
  }
  $("#numbers").replaceChildren(...planners.map(planner => {
    const tr = document.createElement("tr");
    tr.classList.toggle("ours", planner.method === "LeShell");
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = planner.method;
    tr.appendChild(name);
    for (const [mean, deviation] of planner.success[offset]) {
      const cell = tr.insertCell();
      const std = document.createElement("small");
      std.textContent = " ± " + deviation.toFixed(1);
      cell.append(mean.toFixed(1), std);
    }
    tr.insertCell().textContent = planner.latency25.toFixed(1) + " ms";
    return tr;
  }));
  $("#results-note").textContent = "Mean ± sample standard deviation across five seeds. Each offset includes 1,000 episodes across four tasks. At the " +
    offset + "-step offset, the execution budget is " + (2 * Number(offset)) + " environment steps.";
}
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
