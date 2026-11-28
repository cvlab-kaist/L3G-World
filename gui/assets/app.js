"use strict";
const $ = (id) => document.getElementById(id),
  clone = (x) => JSON.parse(JSON.stringify(x)),
  canvas = $("view");
let K = null,
  points = null,
  camera = null,
  gl = null,
  glReady = false,
  needDraw = true,
  lastSort = 0,
  memoryScale = 1;
let medianDepth = 1,
  trajectoryMode = "keyframes",
  denseK = null,
  keys = [{ c2w: identity(), frames: 0 }],
  dense = [identity()],
  frame = 0,
  playing = false,
  last = 0,
  dragging = false;
let currentState = null,
  loadedSeed = null,
  promptEdited = false,
  previewRevision = 0,
  previewTimer = null;
const held = new Set();
function identity() {
  return [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
}
function status(message) {
  $("status").textContent = message;
}
function previewMessage(message) {
  $("message").hidden = !message;
  $("message").textContent = message || "";
}
async function api(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options }),
    data = await response.json();
  if (!response.ok) throw Error(data.error || response.statusText);
  return data;
}
function guard(fn) {
  return async (...args) => {
    try {
      return await fn(...args);
    } catch (error) {
      status(error.message);
      console.error(error);
    }
  };
}
function body(value) {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(value),
  };
}
function parameters() {
  return {
    keyframes: keys,
    mode: trajectoryMode,
    translation_scale: Number($("scale").value),
    frame_gap: Number($("frameGap").value),
    prompt: $("prompt").value,
  };
}
function drawKeys() {
  const list = $("keyframes");
  list.replaceChildren();
  const imported = trajectoryMode === "imported";
  $("add").disabled = imported;
  $("frameGap").disabled = imported;
  $("resetKeys").textContent = "Reset keyframes";
  $("resetKeys").disabled = !points;
  $("save").disabled = !points || dense.length < 2;
  $("trajectoryInfo").textContent = imported ? "Loaded" : "Keyframes";
  if (imported) return;
  keys.forEach((key, index) => {
    const row = document.createElement("div");
    row.className = "key";
    const info = document.createElement("div");
    info.className = "key-info";
    const controls = document.createElement("div");
    controls.className = "key-controls";
    row.append(info, controls);
    const label = document.createElement("span");
    label.textContent = index ? "Camera " + index : "Input view";
    info.append(label);
    if (index) {
      const input = document.createElement("input");
      input.type = "number";
      input.min = "1";
      input.max = "8000";
      input.step = "1";
      input.value = key.frames;
      input.setAttribute(
        "aria-label",
        "Interpolation frames for keyframe " + index,
      );
      input.onchange = () => {
        key.frames = Number(input.value);
        changed();
      };
      info.append(input);
      const unit = document.createElement("span");
      unit.textContent = "frames";
      unit.style.minWidth = "0";
      info.append(unit);
    }
    const view = document.createElement("button");
    view.textContent = "View";
    view.onclick = () => {
      camera = clone(key.c2w);
      if (currentState?.K) K = clone(currentState.K);
      for (let j = 0; j < 3; j++) camera[j][3] *= Number($("scale").value);
      playing = false;
      needDraw = true;
    };
    controls.append(view);
    if (index) {
      const update = document.createElement("button");
      update.textContent = "Update";
      update.onclick = () => {
        key.c2w = unscaledCamera();
        changed();
      };
      const remove = document.createElement("button");
      remove.textContent = "Remove";
      remove.onclick = () => {
        keys.splice(index, 1);
        drawKeys();
        changed();
      };
      controls.append(update, remove);
    }
    list.append(row);
  });
}
function unscaledCamera() {
  const result = clone(camera),
    scale = Number($("scale").value);
  for (let j = 0; j < 3; j++) result[j][3] /= scale;
  return result;
}
function changed() {
  playing = false;
  $("command").textContent = "";
  status("Unsaved trajectory changes.");
  clearTimeout(previewTimer);
  previewTimer = setTimeout(guard(updatePath), 180);
}
async function updatePath() {
  const revision = ++previewRevision;
  const result = await api("/api/path", body(parameters()));
  if (revision !== previewRevision) return;
  dense = result.c2w;
  denseK = result.K;
  frame = Math.min(frame, dense.length - 1);
  $("time").max = dense.length - 1;
  $("time").value = frame;
  $("summary").textContent =
    `${dense.length} frames · ${(dense.length / 24).toFixed(1)} s`;
  drawKeys();
  needDraw = true;
}
function seedKey(state) {
  return [
    state.image_sha256,
    state.fov,
    state.seed,
    state.seed_gaussians,
    JSON.stringify(state.K),
  ].join(":");
}
async function poll() {
  const state = await api("/api/state");
  currentState = state;
  $("fov").disabled = state.has_camera_file;
  $("cameraStatus").textContent = state.trajectory?.mode === "imported"
    ? `${state.imported_frames} cameras · FOV from input`
    : state.has_camera_file
      ? "FOV from input"
      : "Changing FOV rebuilds memory and resets keyframes.";
  if (state.imported_K)
    $("fov").value = (
      (2 * Math.atan(832 / (2 * state.imported_K[0][0])) * 180) /
      Math.PI
    ).toFixed(2);
  if (!promptEdited) $("prompt").value = state.prompt;
  if (state.has_image) {
    $("input").hidden = false;
    const src = "/api/image?version=" + state.image_sha256;
    if ($("input").getAttribute("src") !== src) $("input").src = src;
  }
  $("initialize").disabled = state.status === "initializing";
  $("initialize").textContent = state.status === "ready" ? "Rebuild memory" : "Initialize memory";
  if (state.status === "initializing") {
    $("save").disabled = true;
    previewMessage("Reconstructing 3D Gaussian memory…");
    return;
  }
  if (state.status === "error") {
    $("save").disabled = true;
    previewMessage(state.error);
    return;
  }
  if (state.status !== "ready") {
    $("save").disabled = true;
    points = null;
    previewMessage("Initialize memory to begin.");
    return;
  }
  const fingerprint = seedKey(state);
  if (fingerprint === loadedSeed) return;
  loadedSeed = fingerprint;
  K = state.K;
  medianDepth = state.median_depth;
  camera = identity();
  $("fov").value = state.fov;
  const saved = state.trajectory;
  trajectoryMode = saved?.mode || "keyframes";
  keys = saved?.keyframes || [{ c2w: identity(), frames: 0 }];
  $("scale").value = saved?.translation_scale || 1;
  $("frameGap").value = saved?.frame_gap ?? 80;
  const response = await fetch("/api/memory", { cache: "no-store" });
  if (!response.ok) {
    loadedSeed = null;
    throw Error((await response.json()).error);
  }
  const buffer = await response.arrayBuffer(),
    count = new Uint32Array(buffer, 0, 1)[0];
  points = new Float32Array(buffer, 4);
  if (points.length !== count * 22) throw Error("Incomplete Gaussian memory");
  $("count").textContent = count.toLocaleString() + " Gaussians";
  status("");
  lastSort = 0;
  await updatePath();
  needDraw = true;
}
function rotate(yaw, pitch) {
  const c = Math.cos,
    s = Math.sin,
    ry = [
      [c(yaw), 0, s(yaw)],
      [0, 1, 0],
      [-s(yaw), 0, c(yaw)],
    ],
    rx = [
      [1, 0, 0],
      [0, c(pitch), -s(pitch)],
      [0, s(pitch), c(pitch)],
    ];
  const mul = (a, b) =>
    a.map((row) =>
      b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)),
    );
  const r = mul(
    ry,
    mul(
      camera.slice(0, 3).map((row) => row.slice(0, 3)),
      rx,
    ),
  );
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) camera[i][j] = r[i][j];
  needDraw = true;
}
function translate(x, y, z) {
  for (let i = 0; i < 3; i++)
    camera[i][3] += camera[i][0] * x + camera[i][1] * y + camera[i][2] * z;
  needDraw = true;
}
function norm(v) {
  const n = Math.hypot(...v);
  return v.map((x) => x / n);
}
function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function overview() {
  if (!points) return;
  const values = [[], [], []];
  for (let i = 0; i < points.length; i += 22)
    for (let j = 0; j < 3; j++) values[j].push(points[i + j]);
  const centers = dense.map((p) => p.slice(0, 3).map((row) => row[3]));
  let lo = [],
    hi = [];
  for (let j = 0; j < 3; j++) {
    values[j].sort((a, b) => a - b);
    lo[j] = Math.min(
      ...centers.map((p) => p[j]),
      values[j][Math.floor(values[j].length * 0.1)],
    );
    hi[j] = Math.max(
      ...centers.map((p) => p[j]),
      values[j][Math.floor(values[j].length * 0.9)],
    );
  }
  const center = lo.map((v, j) => (v + hi[j]) / 2),
    span = Math.max(medianDepth, Math.hypot(...hi.map((v, j) => v - lo[j]))),
    eye = center.map((v, j) => v + [0.65, -0.5, -1.4][j] * span);
  const f = norm(center.map((v, j) => v - eye[j])),
    r = norm(cross([0, 1, 0], f)),
    d = cross(f, r);
  camera = identity();
  for (let i = 0; i < 3; i++) camera[i] = [r[i], d[i], f[i], eye[i]];
  K = clone(currentState.K);
  playing = false;
  needDraw = true;
}
function project(point) {
  const delta = point.map((v, j) => v - camera[j][3]),
    p = [0, 1, 2].map((j) =>
      delta.reduce((sum, v, i) => sum + v * camera[i][j], 0),
    );
  return p[2] > 0.01
    ? [(K[0][0] * p[0]) / p[2] + K[0][2], (K[1][1] * p[1]) / p[2] + K[1][2]]
    : null;
}
function drawMap() {
  drawOverlay();
}
function drawOverlay() {
  const ctx = $("overlay").getContext("2d");
  ctx.clearRect(0, 0, 832, 480);
  if (!camera || !K || !dense.length) return;
  function line(a, b, color, width = 2) {
    a = project(a);
    b = project(b);
    if (!a || !b) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.stroke();
  }
  const center = (p) => p.slice(0, 3).map((row) => row[3]),
    stride = Math.max(1, Math.ceil(dense.length / 400));
  for (let i = stride; i < dense.length; i += stride)
    line(center(dense[i - stride]), center(dense[i]), "#13a989");
  const target = dense[Math.min(dense.length - 1, Math.floor(frame))],
    targetK = pathIntrinsics(Math.min(dense.length - 1, Math.floor(frame))),
    depth = 0.04 * medianDepth,
    corners = [
      [0, 0],
      [832, 0],
      [832, 480],
      [0, 480],
    ].map(([x, y]) => {
      const p = [
        ((x - targetK[0][2]) / targetK[0][0]) * depth,
        ((y - targetK[1][2]) / targetK[1][1]) * depth,
        depth,
      ];
      return [0, 1, 2].map(
        (i) =>
          target[i][3] + p.reduce((sum, v, j) => sum + v * target[i][j], 0),
      );
    });
  for (let i = 0; i < 4; i++) {
    line(center(target), corners[i], "#73aaff");
    line(corners[i], corners[(i + 1) % 4], "#73aaff");
  }
}
function pathIntrinsics(index) {
  return Array.isArray(denseK?.[0]?.[0])
    ? denseK[index]
    : denseK || currentState.K;
}
function followPathFrame() {
  const index = Math.min(dense.length - 1, Math.floor(frame));
  camera = clone(dense[index]);
  K = clone(pathIntrinsics(index));
}
function tick(now) {
  const dt = Math.min((now - last) / 1000, 0.05);
  last = now;
  $("play").disabled = !points || dense.length < 2;
  $("play").setAttribute("aria-pressed", String(playing));
  $("playLabel").textContent = playing ? "Pause path" : "Play path";
  $("playIcon").textContent = playing ? "Ⅱ" : "▶";
  $("stop").disabled = !points || dense.length < 2;
  if (camera) {
    if (playing) {
      frame += 24 * dt;
      if (frame >= dense.length - 1) {
        frame = dense.length - 1;
        playing = false;
      }
      $("time").value = frame;
      followPathFrame();
      needDraw = true;
    }
    if (held.size) {
      playing = false;
      const speed =
        Number($("speed").value) *
        medianDepth *
        dt *
        (held.has("Shift") ? 3 : 1);
      translate(
        (held.has("d") - held.has("a")) * speed,
        (held.has("q") - held.has("e")) * speed,
        (held.has("w") - held.has("s")) * speed,
      );
      rotate(
        (held.has("ArrowRight") - held.has("ArrowLeft")) * dt * 0.7,
        (held.has("ArrowUp") - held.has("ArrowDown")) * dt * 0.7,
      );
    }
    if (needDraw) {
      if (glReady && points) render(now);
      drawOverlay();
    }
    $("frameLabel").textContent =
      `Frame ${Math.floor(frame)} / ${dense.length - 1}`;
  }
  requestAnimationFrame(tick);
}
$("initialize").onclick = guard(async () => {
  if (
    keys.length > 1 &&
    !confirm("Reinitialize memory and reset the keyframes?")
  )
    return;
  await api("/api/initialize", body({ fov: Number($("fov").value) }));
  loadedSeed = null;
  points = null;
  keys = [{ c2w: identity(), frames: 0 }];
  dense = [identity()];
  drawKeys();
  await poll();
});
$("prompt").oninput = () => {
  promptEdited = true;
  $("command").textContent = "";
  status("Unsaved changes.");
};
$("home").onclick = () => {
  camera = identity();
  if (currentState?.K) K = clone(currentState.K);
  playing = false;
  needDraw = true;
};
$("overview").onclick = overview;
$("add").onclick = guard(async () => {
  if (!points || !camera) throw Error("Initialize memory first");
  const gap = Number($("frameGap").value);
  if (!Number.isInteger(gap) || gap < 1 || gap > 8000)
    throw Error("Frame gap must be an integer between 1 and 8000");
  keys.push({ c2w: unscaledCamera(), frames: gap });
  $("command").textContent = "";
  drawKeys();
  await updatePath();
  status("Keyframe added.");
});
$("resetKeys").onclick = guard(async () => {
  if (
    (trajectoryMode === "imported" || keys.length > 1) &&
    !confirm("Start a new keyframe path?")
  )
    return;
  if (trajectoryMode === "imported") $("scale").value = 1;
  playing = false;
  $("command").textContent = "";
  trajectoryMode = "keyframes";
  keys = [{ c2w: identity(), frames: 0 }];
  frame = 0;
  await updatePath();
});
$("scale").oninput = changed;
$("play").onclick = () => {
  if (dense.length < 2) return;
  if (playing) {
    playing = false;
    return;
  }
  if (frame >= dense.length - 1) frame = 0;
  followPathFrame();
  needDraw = true;
  playing = true;
};
$("stop").onclick = () => {
  playing = false;
  frame = 0;
  $("time").value = 0;
  followPathFrame();
  needDraw = true;
};
$("time").oninput = () => {
  playing = false;
  frame = Number($("time").value);
  followPathFrame();
  needDraw = true;
};
$("save").onclick = guard(async () => {
  clearTimeout(previewTimer);
  const result = await api("/api/export", body(parameters()));
  status(
    `Saved ${result.frames} frames to\n${result.workspace}`,
  );
  const quote = (s) => "'" + s.replaceAll("'", "'\\''") + "'",
    w = result.workspace;
  const command = [
    "python scripts/generate.py",
    `  --image ${quote(w + "/input.png")}`,
    `  --text-prompt ${quote(w + "/prompt.txt")}`,
    `  --cameras ${quote(w + "/cameras.npz")}`,
  ];
  if (!currentState.default_checkpoints)
    command.push(`  --checkpoints ${quote(currentState.checkpoints)}`);
  command.push(
    "  --output outputs/custom_world",
    `  --seed ${currentState.seed} --seed-gaussians ${currentState.seed_gaussians}`,
  );
  $("command").textContent = command.join(" \\" + "\n");
});
canvas.onkeydown = (e) => {
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (
    [
      "w",
      "a",
      "s",
      "d",
      "q",
      "e",
      "ArrowLeft",
      "ArrowRight",
      "ArrowUp",
      "ArrowDown",
      "Shift",
    ].includes(key)
  ) {
    e.preventDefault();
    held.add(key);
  }
};
canvas.onkeyup = (e) =>
  held.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key);
canvas.onblur = () => held.clear();
canvas.onpointerdown = (e) => {
  canvas.focus();
  canvas.setPointerCapture(e.pointerId);
  dragging = true;
};
canvas.onpointerup = () => {
  dragging = false;
};
canvas.onpointermove = (e) => {
  if (dragging && camera) {
    playing = false;
    rotate(e.movementX * 0.003, -e.movementY * 0.003);
  }
};
try {
  gl = canvas.getContext("webgl2", { antialias: false });
  setupGL();
  gl.viewport(0, 0, 832, 480);
  glReady = true;
} catch (error) {
  previewMessage(error.message);
}
window.addEventListener("error", (e) => status("Viewer error: " + e.message));
window.addEventListener("unhandledrejection", (e) =>
  status("Viewer error: " + e.reason),
);
drawKeys();
requestAnimationFrame(tick);
guard(poll)();
setInterval(guard(poll), 2000);
