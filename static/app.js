/* Front-end logic for the Image Processing Playground.
   It only talks to the Flask API: upload an image, run the chosen goal (or a
   chain of goals), and show the result next to the original. */

const state = {
  options: [],
  params: {},
  goal: null,
  choice: null,
  values: {},
  imageId: null,      // the image the filters run on (may be the noisy version)
  sourceId: null,     // the image as uploaded, used by Reset
  sourcePreview: null,
  resultId: null,
  chain: [],
  busy: false,
};

const el = (id) => document.getElementById(id);

/* Which sliders make sense for the selected goal + sub-choice. */
function paramsFor(option, choice) {
  if (!option) return [];
  if (option.id === "blur") {
    if (choice === "butterworth") return ["cutoff", "order"];
    return ["size"];
  }
  if (option.id === "frequency") {
    return choice && choice.startsWith("butterworth") ? ["cutoff", "order"] : ["cutoff"];
  }
  if (option.id === "segmentation") {
    return choice === "knn" ? ["clusters"] : ["edge_threshold"];
  }
  if (option.id === "contrast") {
    return choice === "equalize" ? [] : ["stretch"];
  }
  return option.params || [];
}

function currentOption() {
  return state.options.find((option) => option.id === state.goal) || null;
}

function toast(message, isError = false) {
  const box = el("toast");
  box.textContent = message;
  box.className = "toast" + (isError ? " error" : "");
  box.hidden = false;
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => { box.hidden = true; }, 4200);
}

async function api(path, options) {
  const response = await fetch(path, options);
  let data = null;
  try { data = await response.json(); } catch (err) { data = null; }
  if (!response.ok) {
    throw new Error((data && data.error) || ("Request failed (" + response.status + ")"));
  }
  return data;
}

/* ------------------------------------------------------------------ goals */
function renderGoals() {
  const grid = el("goalGrid");
  grid.innerHTML = "";
  state.options.forEach((option) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "goal";
    button.dataset.id = option.id;
    button.innerHTML = "<strong></strong><span></span>";
    button.querySelector("strong").textContent = option.label;
    button.querySelector("span").textContent = option.hint;
    button.addEventListener("click", () => selectGoal(option.id));
    grid.appendChild(button);
  });
}

function selectGoal(id) {
  state.goal = id;
  const option = currentOption();
  state.choice = option.choices.length ? option.choices[0][0] : null;
  (option.params || []).forEach((key) => {
    if (state.values[key] === undefined) state.values[key] = state.params[key].default;
  });
  document.querySelectorAll(".goal").forEach((node) => {
    node.classList.toggle("active", node.dataset.id === id);
  });
  updateHint();
  renderChoices();
  renderParams();
  updateButtons();
}

function renderChoices() {
  const row = el("choiceRow");
  row.innerHTML = "";
  const option = currentOption();
  if (!option || !option.choices.length) return;
  option.choices.forEach(([value, label]) => {
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = "pill" + (state.choice === value ? " active" : "");
    pill.textContent = label;
    pill.addEventListener("click", () => {
      state.choice = value;
      updateHint();
      renderChoices();
      renderParams();
    });
    row.appendChild(pill);
  });
}

function renderParams() {
  const row = el("paramRow");
  row.innerHTML = "";
  const option = currentOption();
  paramsFor(option, state.choice).forEach((key) => {
    const spec = state.params[key];
    const wrap = document.createElement("div");
    wrap.className = "param";

    const label = document.createElement("label");
    label.textContent = spec.label;

    const output = document.createElement("output");
    const input = document.createElement("input");
    input.type = "range";
    input.min = spec.min;
    input.max = spec.max;
    input.step = spec.step;
    const value = state.values[key] !== undefined ? state.values[key] : spec.default;
    input.value = value;
    output.textContent = formatValue(key, value);

    input.addEventListener("input", () => {
      const next = parseFloat(input.value);
      state.values[key] = next;
      output.textContent = formatValue(key, next);
    });

    wrap.append(label, output, input);
    row.appendChild(wrap);
  });
}

function updateHint() {
  const option = currentOption();
  if (!option) {
    el("goalHint").textContent = "Choose one of the results above.";
    return;
  }
  const choice = (option.choices || []).find(([value]) => value === state.choice);
  el("goalHint").textContent = "Runs: " + option.label + (choice ? " · " + choice[1] : "") + ".";
}

function formatValue(key, value) {
  if (key === "gamma" || key === "gain") return Number(value).toFixed(2);
  return String(Math.round(value));
}

/* --------------------------------------------------------------- pipeline */
function currentStep() {
  const option = currentOption();
  const params = {};
  paramsFor(option, state.choice).forEach((key) => {
    params[key] = state.values[key] !== undefined ? state.values[key] : state.params[key].default;
  });
  return { op: option.id, choice: state.choice, params };
}

function stepLabel(step) {
  const option = state.options.find((item) => item.id === step.op);
  if (!option) return step.op;
  const choice = (option.choices || []).find(([value]) => value === step.choice);
  return choice ? choice[1] : option.label;
}

function setBusy(busy, button) {
  state.busy = busy;
  document.body.style.cursor = busy ? "progress" : "";
  if (button) {
    button.dataset.label = button.dataset.label || button.textContent;
    button.textContent = busy ? "Working…" : button.dataset.label;
  }
  updateButtons();
}

function updateButtons() {
  const hasImage = Boolean(state.imageId);
  const hasGoal = Boolean(state.goal);
  el("applyBtn").disabled = state.busy || !hasImage || !hasGoal;
  el("chainBtn").disabled = state.busy || !hasImage || !hasGoal;
  el("noiseBtn").disabled = state.busy || !state.sourceId;
  el("resetBtn").disabled = state.busy || !state.sourceId || state.imageId === state.sourceId;
  el("clearBtn").disabled = state.busy || !state.resultId;
  el("chainClear").disabled = state.busy || state.chain.length === 0;
}

async function runPipeline(steps, button) {
  if (!state.imageId) { toast("Upload an image first.", true); return; }
  if (!steps.length) { toast("Pick a result first.", true); return; }
  setBusy(true, button);
  try {
    const data = await api("/api/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: state.imageId, steps }),
    });
    showResult(data, steps);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false, button);
  }
}

function apply() {
  const step = currentStep();
  state.chain = [step];
  renderChain();
  runPipeline(state.chain, el("applyBtn"));
}

function addToChain() {
  if (state.chain.length >= 10) { toast("Ten steps is the limit for one chain.", true); return; }
  state.chain.push(currentStep());
  renderChain();
  runPipeline(state.chain, el("chainBtn"));
}

function showResult(data, steps) {
  state.resultId = data.result_id;
  const img = el("resImg");
  img.src = data.preview;
  img.classList.add("show");
  el("resEmpty").style.display = "none";

  const meta = data.meta;
  el("resMeta").textContent = meta.width + "×" + meta.height + (meta.is_gray ? " · grey" : " · RGB");

  const list = el("reportSteps");
  list.innerHTML = "";
  (data.steps || []).forEach((text) => {
    const item = document.createElement("li");
    item.textContent = text;
    list.appendChild(item);
  });
  el("reportEmpty").style.display = "none";

  const time = el("reportTime");
  time.hidden = false;
  time.textContent = data.elapsed_ms + " ms";

  const notes = [];
  if (data.converted_to_gray) {
    notes.push("The upload was a colour photo, so it was converted to grayscale automatically for this result.");
  }
  if (state.downscaleNote) notes.push(state.downscaleNote);
  if (steps.length > 1) notes.push("Chained: each step ran on the output of the one before it.");
  el("reportNotes").textContent = notes.join(" ");

  const download = el("downloadBtn");
  const name = (state.goal || "result") + "-" + (steps.length > 1 ? "chain" : (state.choice || "result")) + ".png";
  download.href = data.download_url + "?name=" + encodeURIComponent(name);
  download.classList.remove("is-disabled");
  updateButtons();
}

function renderChain() {
  const box = el("chainChips");
  box.innerHTML = "";
  if (!state.chain.length) {
    const empty = document.createElement("span");
    empty.className = "chip muted-chip";
    empty.textContent = "no steps yet";
    box.appendChild(empty);
    updateButtons();
    return;
  }
  state.chain.forEach((step, index) => {
    if (index > 0) {
      const arrow = document.createElement("span");
      arrow.className = "chip muted-chip";
      arrow.textContent = "→";
      box.appendChild(arrow);
    }
    const chip = document.createElement("span");
    chip.className = "chip";
    const text = document.createElement("span");
    text.textContent = stepLabel(step);
    const remove = document.createElement("button");
    remove.className = "x";
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "Remove this step";
    remove.addEventListener("click", () => {
      state.chain.splice(index, 1);
      renderChain();
      if (state.chain.length) runPipeline(state.chain, null);
      else clearResult();
    });
    chip.append(text, remove);
    box.appendChild(chip);
  });
  updateButtons();
}

/* ----------------------------------------------------------------- upload */
async function uploadBlob(blob, filename) {
  const form = new FormData();
  form.append("image", blob, filename || "upload.png");
  setBusy(true, null);
  try {
    const data = await api("/api/upload", { method: "POST", body: form });
    state.imageId = data.image_id;
    state.sourceId = data.image_id;
    state.sourcePreview = data.preview;
    state.downscaleNote = data.meta.downscale_note || "";
    state.chain = [];
    state.resultId = null;
    renderChain();
    clearResult();

    const img = el("origImg");
    img.src = data.preview;
    img.classList.add("show");
    el("origEmpty").style.display = "none";
    const meta = data.meta;
    el("origMeta").textContent = meta.width + "×" + meta.height + (meta.is_gray ? " · grey" : " · RGB");
    el("fileInfo").textContent = data.name + " · " + meta.width + "×" + meta.height +
      (meta.is_gray ? " · grayscale" : " · colour") +
      (meta.downscale_note ? " · scaled down from " + meta.original_width + "×" + meta.original_height : "");
    if (meta.downscale_note) toast(meta.downscale_note);
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false, null);
  }
}

function clearResult() {
  state.resultId = null;
  const img = el("resImg");
  img.classList.remove("show");
  img.removeAttribute("src");
  el("resEmpty").style.display = "flex";
  el("resMeta").textContent = "";
  el("reportSteps").innerHTML = "";
  el("reportEmpty").style.display = "block";
  el("reportTime").hidden = true;
  el("reportNotes").textContent = "";
  const download = el("downloadBtn");
  download.href = "#";
  download.classList.add("is-disabled");
  updateButtons();
}

function clearAll() {
  state.chain = [];
  renderChain();
  clearResult();
}

async function addNoise() {
  if (!state.imageId) return;
  const kind = el("noiseKind").value;
  const amount = parseFloat(el("noiseAmount").value);
  setBusy(true, el("noiseBtn"));
  try {
    const data = await api("/api/noise", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: state.imageId, kind, amount, sigma: amount * 4 }),
    });
    state.imageId = data.image_id;
    const img = el("origImg");
    img.src = data.preview;
    const meta = data.meta;
    el("origMeta").textContent = meta.width + "×" + meta.height + (meta.is_gray ? " · grey" : " · RGB") + " · noisy";
    clearAll();
    toast(data.note + " Now try Remove noise.");
  } catch (err) {
    toast(err.message, true);
  } finally {
    setBusy(false, el("noiseBtn"));
  }
}

function reset() {
  if (!state.sourceId) return;
  state.imageId = state.sourceId;
  el("origImg").src = state.sourcePreview;
  el("origMeta").textContent = el("origMeta").textContent.replace(" · noisy", "");
  clearAll();
  toast("Back to the uploaded image.");
}

/* ------------------------------------------------------------------- init */
async function init() {
  try {
    const data = await api("/api/options");
    state.options = data.options;
    state.params = data.params;
  } catch (err) {
    toast("Could not load the options from the server.", true);
    return;
  }
  renderGoals();
  renderChain();

  el("applyBtn").addEventListener("click", apply);
  el("chainBtn").addEventListener("click", addToChain);
  el("noiseBtn").addEventListener("click", addNoise);
  el("resetBtn").addEventListener("click", reset);
  el("clearBtn").addEventListener("click", clearAll);
  el("chainClear").addEventListener("click", clearAll);
  el("noiseAmount").addEventListener("input", (event) => {
    el("noiseAmountLabel").textContent = event.target.value + "%";
  });

  el("fileInput").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (file) uploadBlob(file, file.name);
    event.target.value = "";
  });

  const dropzone = el("dropzone");
  ["dragenter", "dragover"].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.add("drag");
    });
  });
  ["dragleave", "drop"].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.remove("drag");
    });
  });
  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files[0];
    if (file) uploadBlob(file, file.name);
  });

  document.querySelectorAll("[data-sample]").forEach((button) => {
    button.addEventListener("click", async () => {
      const name = button.dataset.sample;
      try {
        const response = await fetch("/sample/" + name);
        if (!response.ok) throw new Error("Sample not available.");
        const blob = await response.blob();
        uploadBlob(blob, name + "-sample.png");
      } catch (err) {
        toast(err.message, true);
      }
    });
  });

  updateButtons();
}

init();
