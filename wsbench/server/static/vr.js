// WSBench 3D / VR view. The model stands in the room as a tower; every drag becomes one op of a WSL statement,
// and the server measures the statement exactly as the Editor does. Works with a mouse, with touch and in WebXR
// (controllers or hand pinch): all three feed the same press / move / release functions with a ray.
import * as THREE from '/static/three.min.js';

const $ = id => document.getElementById(id);
const STATUS_COLOR = { CONFIRMED: '#2fbf8f', REFUTED: '#e5484d', MEASURED: '#f2a93b', ERROR: '#e5484d',
                       PENDING: '#8fa0b8', RUNNING: '#8fa0b8' };
const CLAIMS = ['auto', 'gauge', 'reparam', 'approx(0.05)', 'edit'];

// A tool chip is dragged onto a target. `targets` maps the kind of target to the op text it produces;
// `kind` drives the automatic claim: edit > gauge > reparam.
const TOOLS = [
  { id: 'fold_ln', group: 'stream', text: 'fold LayerNorm', kind: 'reparam', targets: { stream: () => 'fold_ln()' } },
  { id: 'center', group: 'stream', text: 'center writers', kind: 'reparam', targets: { stream: () => 'center_writers()' } },
  { id: 'ln_to_rms', group: 'stream', text: 'LN → RMSNorm', kind: 'reparam', targets: { stream: () => 'ln_to_rms()' } },
  { id: 'rot1', group: 'stream', text: 'rotate (R·1 = 1)', kind: 'gauge', targets: { stream: () => 'rotate(resid, orth1)' } },
  { id: 'rot', group: 'stream', text: 'rotate (any R)', kind: 'gauge', layerKind: 'edit',
    targets: { stream: () => 'rotate(resid, orth)',
               layer: i => `rotate(resid, orth, layers=[${i}], embed=false, unembed=false)` } },
  { id: 'scale2', group: 'stream', text: 'scale × 2', kind: 'gauge', targets: { stream: () => 'scale(resid, 2)' } },
  { id: 'mlp_perm', group: 'MLP', text: 'permute neurons', kind: 'gauge', targets: { mlp: i => `permute(L[${i}].mlp, randperm)` } },
  { id: 'mlp_rot', group: 'MLP', text: 'rotate neurons', kind: 'gauge', targets: { mlp: i => `rotate(L[${i}].mlp, orth)` } },
  { id: 'mlp_scale', group: 'MLP', text: 'rescale neurons', kind: 'gauge', targets: { mlp: i => `scale(L[${i}].mlp, uniform(0.5, 2))` } },
  { id: 'vo', group: 'head', text: 'V/O basis', kind: 'gauge', targets: { head: (i, h) => `vo(L[${i}].H[${h}], gl)` } },
  { id: 'qk', group: 'head', text: 'Q/K basis', kind: 'gauge', targets: { head: (i, h) => `qk(L[${i}].H[${h}], gl, dims=pass)` } },
];

const state = { models: [], shape: null, ops: [], claim: 'auto', verdict: null, history: [], runToken: 0, busy: false };

// ---------- statement ----------

function autoClaim(ops) {
  if (ops.some(op => op.kind === 'edit')) return 'edit';
  if (ops.length && ops.every(op => op.kind === 'reparam')) return 'reparam';
  return 'gauge';
}

function statement() {
  if (!state.ops.length) return '';
  const claim = state.claim === 'auto' ? autoClaim(state.ops) : state.claim;
  return claim + ' ' + state.ops.map(op => op.wsl).join('; ');
}

// ---------- scene ----------

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.xr.enabled = true;
renderer.xr.setReferenceSpaceType('local-floor');
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
const BACKGROUND = new THREE.Color('#0d1420');
scene.background = BACKGROUND;
const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.05, 30);
scene.add(new THREE.HemisphereLight('#dfe8ff', '#1a2233', 1.5));
const sun = new THREE.DirectionalLight('#ffffff', 1.6);
sun.position.set(1, 3, 2);
scene.add(sun);
const floor = new THREE.GridHelper(8, 32, '#2a3a55', '#182336');
scene.add(floor);

// Everything the user handles hangs on the rig, so that the "move" puck moves the whole bench.
const rig = new THREE.Group();
rig.position.set(0, 0, -1.0);
scene.add(rig);
let tower = null;
const interactables = [];          // meshes the rays test; userData.kind says what each one is
const named = new Map();           // 'layer:2', 'head:1:0', 'tool:vo', 'bin', 'stream' -> mesh (for tests and glow)

function textTexture(lines, { w = 256, h = 64, size = 30, color = '#e6ebf2', bg = null, mono = false, align = 'center' } = {}) {
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const g = canvas.getContext('2d');
  if (bg) { g.fillStyle = bg; g.fillRect(0, 0, w, h); }
  g.fillStyle = color;
  g.font = `${mono ? '' : '600 '}${size}px ${mono ? 'monospace' : 'system-ui, sans-serif'}`;
  g.textAlign = align; g.textBaseline = 'middle';
  const list = [].concat(lines);
  list.forEach((line, k) => g.fillText(line, align === 'center' ? w / 2 : 10, h * (k + 0.5) / list.length));
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

function label(text, width, height, options = {}) {
  const px = 512;
  const texture = textTexture(text, { w: px, h: Math.max(32, Math.round(px * height / width)),
                                      size: options.size || Math.round(px * height / width * 0.55), ...options });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height),
                              new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false }));
  mesh.renderOrder = 2;
  return mesh;
}

function solid(geometry, color, extra = {}) {
  return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.1, ...extra }));
}

function register(mesh, kind, data = {}, name = null) {
  Object.assign(mesh.userData, { kind, base: mesh.material.color.clone(), glow: null, glowAmount: 0, ...data });
  interactables.push(mesh);
  if (name) named.set(name, mesh);
  return mesh;
}

function unregister(root) {
  root.traverse(node => {
    const at = interactables.indexOf(node);
    if (at >= 0) interactables.splice(at, 1);
    for (const [key, mesh] of named) if (mesh === node) named.delete(key);
    if (node.geometry) node.geometry.dispose();
    if (node.material) { if (node.material.map) node.material.map.dispose(); node.material.dispose(); }
  });
}

const SLAB_H = 0.085, PITCH = 0.125, Y0 = 0.92;
const slotY = i => Y0 + i * PITCH;
let layers = [];                   // one entry per original layer: { group, slab, heads: [mesh], mlp, order, deleted }
let slots = [];                    // slots[i] = index into `layers` of the layer that now sits at position i

function buildTower(shape) {
  if (tower) { unregister(tower); rig.remove(tower); }
  tower = new THREE.Group();
  rig.add(tower);
  layers = [];
  const top = slotY(shape.n_layers - 1);
  const stream = register(solid(new THREE.CylinderGeometry(0.028, 0.028, top - Y0 + 0.42, 20), '#3f7df0'),
                          'stream', { rest: new THREE.Color('#12357f') }, 'stream');
  stream.position.set(-0.33, (top + Y0) / 2, 0);
  tower.add(stream);
  for (const [name, y] of [['embed', Y0 - 0.15], ['unembed', top + 0.15]]) {
    const block = register(solid(new THREE.BoxGeometry(0.6, 0.06, 0.2), '#27406e'), 'stream', {}, name);
    block.position.set(0, y, 0);
    const text = label(name, 0.2, 0.045);
    text.position.set(0.1, 0, 0.101);
    block.add(text);
    tower.add(block);
  }
  for (let i = 0; i < shape.n_layers; i++) {
    const group = new THREE.Group();
    group.position.set(0, slotY(i), 0);
    const slab = register(solid(new THREE.BoxGeometry(0.56, SLAB_H, 0.2), '#3a4d70'), 'layer', { layer: i }, 'layer:' + i);
    slab.position.x = 0.02;
    const name = label('layer ' + i, 0.13, 0.04);
    name.position.set(0.215, 0, 0.101);
    group.add(slab, name);
    const heads = [];
    for (let h = 0; h < shape.n_heads; h++) {
      const head = register(solid(new THREE.BoxGeometry(0.05, 0.05, 0.05), '#22a6b8'), 'head', { layer: i, head: h },
                            `head:${i}:${h}`);
      const number = label('H' + h, 0.045, 0.03);
      number.position.z = 0.026;
      head.add(number);
      group.add(head);
      heads.push(head);
    }
    const mlp = register(solid(new THREE.BoxGeometry(0.15, 0.05, 0.05), '#8b62d9'), 'mlp', { layer: i }, 'mlp:' + i);
    mlp.position.set(0.075, 0, 0.126);
    const mlpText = label('MLP', 0.09, 0.032);
    mlpText.position.z = 0.026;
    mlp.add(mlpText);
    group.add(mlp);
    tower.add(group);
    const slot = label(`L[${i}]`, 0.1, 0.04, { color: '#8fa0b8', mono: true });
    slot.position.set(-0.44, slotY(i), 0);
    tower.add(slot);
    layers.push({ group, slab, heads, mlp, order: heads.map((_, h) => h), deleted: false });
  }
  arrange();
  for (const layer of layers) settle(layer, 1);
}

// Replays the ops over the original arrangement: undo is "drop the last op and replay".
function arrange() {
  slots = layers.map((_, i) => i);
  for (const layer of layers) { layer.deleted = false; layer.order = layer.heads.map((_, h) => h); }
  for (const op of state.ops) if (op.apply) op.apply();
  slots.forEach((k, i) => { layers[k].slot = i; });
}

const headX = position => -0.215 + position * 0.062;

function settle(layer, t) {
  const move = (object, x, y, z) => { if (!object.userData.held) object.position.lerp(new THREE.Vector3(x, y, z), t); };
  move(layer.group, 0, slotY(layer.slot), 0);
  layer.order.forEach((h, position) => move(layer.heads[h], headX(position), 0, 0.126));
  for (const mesh of [layer.slab, layer.mlp, ...layer.heads]) {
    mesh.material.transparent = layer.deleted;
    mesh.material.opacity = layer.deleted ? 0.18 : 1;
  }
}

function buildBench() {
  const bin = register(solid(new THREE.BoxGeometry(0.2, 0.2, 0.2), '#e5484d', { transparent: true, opacity: 0.16 }),
                       'bin', {}, 'bin');
  bin.position.set(-0.56, 0.78, 0.22);
  bin.add(new THREE.LineSegments(new THREE.EdgesGeometry(bin.geometry), new THREE.LineBasicMaterial({ color: '#e5484d' })));
  const binText = label('delete layer', 0.2, 0.04, { color: '#ff9a9d' });
  binText.position.y = 0.13;
  bin.add(binText);
  rig.add(bin);

  const puck = register(solid(new THREE.CylinderGeometry(0.11, 0.11, 0.03, 32), '#56657d'), 'base', {}, 'base');
  puck.position.set(0, 0.64, 0.12);
  const puckText = label('move bench', 0.18, 0.04, { color: '#c8d2e0' });
  puckText.rotation.x = -Math.PI / 2;
  puckText.position.y = 0.016;
  puck.add(puckText);
  rig.add(puck);

  const shelf = new THREE.Group();
  shelf.position.set(0.66, 1.2, 0.16);
  shelf.rotation.y = -0.55;
  rig.add(shelf);
  let y = 0.3, column = 0, group = null;
  for (const tool of TOOLS) {
    if (tool.group !== group) {
      if (column) { y -= 0.066; column = 0; }
      group = tool.group;
      const header = label('drop on ' + (group === 'stream' ? 'the stream' : group === 'MLP' ? 'an MLP' : 'a head'),
                           0.42, 0.038, { color: '#8fa0b8' });
      header.position.set(0, y, 0);
      shelf.add(header);
      y -= 0.058;
    }
    const chip = register(solid(new THREE.BoxGeometry(0.2, 0.052, 0.03),
                                group === 'stream' ? '#2c5bc4' : group === 'MLP' ? '#6d48b8' : '#1b8493'),
                          'tool', { tool, home: new THREE.Vector3(column ? 0.108 : -0.108, y, 0) }, 'tool:' + tool.id);
    chip.position.copy(chip.userData.home);
    const text = label(tool.text, 0.19, 0.04, { size: 52 });
    text.position.z = 0.016;
    chip.add(text);
    shelf.add(chip);
    if (column) y -= 0.066;
    column = 1 - column;
  }
  if (column) y -= 0.066;
  y -= 0.03;
  const buttons = [['undo', 'Undo', undo], ['reset', 'Reset', reset], ['claim', 'claim: auto', cycleClaim],
                   ['model', 'model', nextModel]];
  buttons.forEach(([id, text, action], k) => {
    const button = register(solid(new THREE.BoxGeometry(0.2, 0.052, 0.02), '#34435c'), 'button', { action }, 'button:' + id);
    button.position.set(k % 2 ? 0.108 : -0.108, y - Math.floor(k / 2) * 0.066, 0);
    button.userData.setText = value => {
      const old = button.children[0];
      if (old) { old.material.map.dispose(); old.material.dispose(); old.geometry.dispose(); button.remove(old); }
      const caption = label(value, 0.19, 0.04, { size: 50 });
      caption.position.z = 0.011;
      button.add(caption);
    };
    button.userData.setText(text);
    shelf.add(button);
  });
}

// ---------- panels (drawn on canvases) ----------

function canvasPanel(width, height, px, x, y, z) {
  const canvas = document.createElement('canvas');
  canvas.width = px; canvas.height = Math.round(px * height / width);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), new THREE.MeshBasicMaterial({ map: texture }));
  mesh.position.set(x, y, z);
  mesh.rotation.y = 0.55;
  rig.add(mesh);
  return { canvas, texture, g: canvas.getContext('2d') };
}

const verdictPanel = canvasPanel(0.74, 0.5, 1024, -0.84, 1.42, 0.12);
const heatPanel = canvasPanel(0.34, 0.38, 512, -0.98, 0.94, 0.3);

function wrap(g, text, x, y, width, lineHeight, maxLines = 4) {
  const words = text.split(' ');
  let line = '', count = 0;
  for (const word of words) {
    if (line && g.measureText(line + ' ' + word).width > width) {
      if (++count === maxLines) { g.fillText(line + ' …', x, y); return y + lineHeight; }
      g.fillText(line, x, y); y += lineHeight; line = word;
    } else line = line ? line + ' ' + word : word;
  }
  g.fillText(line, x, y);
  return y + lineHeight;
}

const signed = (v, digits = 4) => (v >= 0 ? '+' : '') + v.toFixed(digits);
const sci = v => v === 0 ? '0' : Math.abs(v) < 1e-3 ? v.toExponential(1) : v.toPrecision(3);

function metricLines(verdict) {
  const m = verdict.metrics || {};
  if (verdict.error) return [verdict.error.code + ': ' + verdict.error.message];
  if (m.dloss === undefined) return [];
  const lines = [`Δloss ${signed(m.dloss)} nats   (${m.loss0.toFixed(4)} → ${m.loss1.toFixed(4)})`,
                 `relative logit change ${sci(m.rel)}   ·   weights moved ${sci(m.param_dist)}`];
  if (m.control) lines.push(`random change of equal size: Δloss ${signed(m.control.dloss)}`);
  if (m.new_params && m.new_params.length) lines.push('adds ' + m.new_params.join(', '));
  return lines;
}

function drawVerdict() {
  const { g, canvas, texture } = verdictPanel;
  const W = canvas.width, H = canvas.height;
  g.fillStyle = '#131d2e'; g.fillRect(0, 0, W, H);
  g.strokeStyle = '#2a3a55'; g.lineWidth = 4; g.strokeRect(2, 2, W - 4, H - 4);
  g.textAlign = 'left'; g.textBaseline = 'top';
  g.fillStyle = '#8fa0b8'; g.font = '26px system-ui, sans-serif';
  g.fillText(`WSBench · ${state.shape ? state.shape.name : ''} · claim ${state.claim}`, 30, 24);
  const text = statement();
  g.fillStyle = '#e6ebf2'; g.font = '30px monospace';
  let y = wrap(g, text || 'Drag a layer, a head or a tool chip.', 30, 72, W - 60, 40, 4) + 14;
  const verdict = state.verdict;
  if (text && verdict) {
    const color = STATUS_COLOR[verdict.status] || '#8fa0b8';
    g.fillStyle = color; g.font = '600 54px system-ui, sans-serif';
    const word = verdict.status === 'PENDING' || verdict.status === 'RUNNING' ? 'measuring…' : verdict.status;
    g.fillText(word, 30, y);
    if (verdict.measured) {
      const x = 56 + g.measureText(word).width;
      g.font = '32px system-ui, sans-serif';
      g.fillText('measured: ' + verdict.measured, x, y + 16);
    }
    y += 76;
    g.fillStyle = '#c8d2e0'; g.font = '27px system-ui, sans-serif';
    for (const line of metricLines(verdict)) y = wrap(g, line, 30, y, W - 60, 36, 3);
  }
  g.font = '22px monospace';
  let row = H - 26 - 30 * Math.min(4, state.history.length);
  for (const entry of state.history.slice(0, 4)) {
    g.fillStyle = STATUS_COLOR[entry.status] || '#8fa0b8';
    g.fillText('●', 30, row);
    g.fillStyle = '#8fa0b8';
    const line = entry.text.length > 66 ? entry.text.slice(0, 65) + '…' : entry.text;
    g.fillText(line, 60, row);
    row += 30;
  }
  texture.needsUpdate = true;
  $('vr-statement').textContent = text || '(no statement yet)';
  const status = $('vr-status');
  status.textContent = !text ? 'Ready.' : !verdict ? '' : verdict.status + (verdict.measured ? ' · ' + verdict.measured : '');
  status.style.color = verdict && text ? STATUS_COLOR[verdict.status] : '';
  $('vr-metrics').textContent = text && verdict ? metricLines(verdict).join('  ·  ') : '';
}

function drawHeat(view, title) {
  const { g, canvas, texture } = heatPanel;
  const W = canvas.width, H = canvas.height;
  g.fillStyle = '#131d2e'; g.fillRect(0, 0, W, H);
  g.fillStyle = '#8fa0b8'; g.font = '20px monospace'; g.textAlign = 'left'; g.textBaseline = 'top';
  if (!view) {
    wrap(g, title || 'The weight change of the last gesture appears here.', 16, 16, W - 32, 26, 6);
    texture.needsUpdate = true;
    return;
  }
  const short = view.name.replace('gpt_neox.', '');
  g.fillText(short.length > 40 ? '…' + short.slice(-39) : short, 16, 12);
  g.fillText(`after − before   [${view.shape.join(' × ')}]`, 16, 38);
  const rows = view.data.length, cols = view.data[0].length;
  const top = 72, size = Math.min((W - 32) / cols, (H - top - 16) / rows);
  const scale = view.scale || 1, left = (W - cols * size) / 2;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = Math.max(-1, Math.min(1, view.data[r][c] / scale));
      const k = Math.round(255 * (1 - Math.abs(v)));
      g.fillStyle = v >= 0 ? `rgb(255,${k},${k})` : `rgb(${k},${k},255)`;
      g.fillRect(left + c * size, top + r * size, Math.ceil(size), Math.ceil(size));
    }
  }
  texture.needsUpdate = true;
}

// ---------- running a statement ----------

async function api(path, body) {
  const response = await fetch(path, body === undefined ? undefined
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ? data.error.message : response.statusText);
  return data;
}

function clearGlow() {
  for (const mesh of interactables) { mesh.userData.glow = null; mesh.userData.glowAmount = 0; }
}

function glowFrom(verdict) {
  clearGlow();
  const color = new THREE.Color(STATUS_COLOR[verdict.status] || '#8fa0b8');
  const mark = (mesh, amount) => {
    if (!mesh) return;
    mesh.userData.glow = color;
    mesh.userData.glowAmount = Math.max(mesh.userData.glowAmount, Math.min(1, 0.25 + amount));
  };
  for (const tensor of (verdict.metrics && verdict.metrics.changed_tensors) || []) {
    const match = /^gpt_neox\.layers\.(\d+)\.(\w+)/.exec(tensor.name);
    if (!match) { mark(named.get(tensor.name.startsWith('embed_out') ? 'unembed' : 'embed'), tensor.rel_change); continue; }
    const layer = layers[slots[+match[1]]];
    if (!layer) continue;
    if (match[2] === 'attention') layer.heads.forEach(head => mark(head, tensor.rel_change));
    else if (match[2] === 'mlp') mark(layer.mlp, tensor.rel_change);
    else mark(layer.slab, tensor.rel_change);
  }
}

async function measure() {
  const token = ++state.runToken;
  const text = statement();
  state.verdict = null;
  clearGlow();
  drawHeat(null);
  drawVerdict();
  if (!text) return;
  state.verdict = { status: 'PENDING' };
  drawVerdict();
  try {
    const script = `model ${state.shape.name}\nseed 0\nVR: ${text}\n`;
    const { run_id } = await api('/api/run', { script, source: 'vr' });
    let verdict;
    for (;;) {
      const run = await api('/api/runs/' + run_id);
      if (token !== state.runToken) return;
      verdict = run.verdicts[run.verdicts.length - 1];
      if (run.status === 'done' || run.status === 'cancelled') break;
      await new Promise(resolve => setTimeout(resolve, 250));
    }
    state.verdict = verdict;
    state.history.unshift({ text, status: verdict.status });
    glowFrom(verdict);
    drawVerdict();
    const changed = ((verdict.metrics && verdict.metrics.changed_tensors) || []).filter(t => t.shape.length === 2);
    if (changed.length) {
      const query = new URLSearchParams({ run_id, line: verdict.line, name: changed[0].name, which: 'diff', max: 64 });
      const view = await api('/api/tensor?' + query);
      if (token === state.runToken) drawHeat(view);
    } else drawHeat(null, verdict.status === 'ERROR' ? 'No measurement.' : 'No weight matrix changed.');
  } catch (error) {
    if (token !== state.runToken) return;
    state.verdict = { status: 'ERROR', error: { code: 'E_CLIENT', message: String(error.message || error) } };
    drawVerdict();
  }
}

function push(op) {
  state.ops.push(op);
  arrange();
  measure();
}

function undo() {
  if (!state.ops.length) return;
  state.ops.pop();
  arrange();
  measure();
}

function reset() {
  state.ops = [];
  arrange();
  measure();
}

function cycleClaim() {
  state.claim = CLAIMS[(CLAIMS.indexOf(state.claim) + 1) % CLAIMS.length];
  named.get('button:claim').userData.setText('claim: ' + state.claim);
  measure();
}

function setModel(shape) {
  state.shape = shape;
  state.ops = [];
  state.history = [];
  buildTower(shape);
  named.get('button:model').userData.setText(shape.name);
  measure();
}

function nextModel() {
  const usable = state.models.filter(m => m.local);
  setModel(usable[(usable.indexOf(state.shape) + 1) % usable.length]);
}

// ---------- gestures ----------

const raycaster = new THREE.Raycaster();
const pointers = new Map();        // id -> { ray, held, distance, offset, target, hover }

function pointer(id) {
  if (!pointers.has(id)) pointers.set(id, { ray: new THREE.Ray(), held: null, target: null, hover: null });
  return pointers.get(id);
}

function hit(ray, meshes) {
  raycaster.set(ray.origin, ray.direction);
  return raycaster.intersectObjects(meshes, false)[0] || null;
}

// What moves when a mesh is grabbed: a slab carries its whole layer, the puck carries the bench.
function movable(mesh) {
  const kind = mesh.userData.kind;
  if (kind === 'layer') return layers[mesh.userData.layer].group;
  if (kind === 'base') return rig;
  return kind === 'head' || kind === 'tool' ? mesh : null;
}

function accepts(held, mesh) {
  const a = held.userData, b = mesh.userData;
  if (mesh === held) return false;
  if (a.kind === 'layer') return b.kind === 'bin' || (b.kind === 'layer' && b.layer !== a.layer);
  if (a.kind === 'head') return b.kind === 'head' && b.layer === a.layer;
  if (a.kind === 'tool') return b.kind in a.tool.targets;
  return false;
}

const box = new THREE.Box3(), point = new THREE.Vector3();

function dropTarget(p) {
  const candidates = interactables.filter(mesh => accepts(p.held, mesh));
  p.held.getWorldPosition(point);
  let best = null, nearest = 0.07;
  for (const mesh of candidates) {
    const distance = box.setFromObject(mesh).distanceToPoint(point);
    if (distance < nearest) { nearest = distance; best = mesh; }
  }
  if (best) return best;
  const behind = hit(p.ray, candidates);
  return behind ? behind.object : null;
}

function press(p) {
  const found = hit(p.ray, interactables);
  if (!found) return false;
  const mesh = found.object;
  if (mesh.userData.kind === 'button') { mesh.userData.action(); return true; }
  const object = movable(mesh);
  if (!object) return true;
  for (const other of pointers.values()) if (other.held === mesh) return true;
  p.held = mesh;
  p.distance = found.distance;
  p.offset = object.getWorldPosition(new THREE.Vector3()).sub(found.point);
  object.userData.held = true;
  return true;
}

function move(p) {
  if (!p.held) {
    const found = hit(p.ray, interactables);
    p.hover = found ? found.object : null;
    return;
  }
  const object = movable(p.held);
  const world = p.ray.at(p.distance, new THREE.Vector3()).add(p.offset);
  object.position.copy(object.parent.worldToLocal(world));
  p.target = dropTarget(p);
}

function release(p) {
  if (!p.held) return;
  const held = p.held, target = p.held.userData.kind === 'base' ? null : dropTarget(p);
  movable(held).userData.held = false;
  p.held = null;
  p.target = null;
  if (target) perform(held.userData, target.userData);
}

function perform(a, b) {
  if (a.kind === 'layer' && b.kind === 'bin') {
    const i = layers[a.layer].slot;
    push({ wsl: `delete(L[${i}])`, kind: 'edit', apply: () => { layers[slots[i]].deleted = true; } });
  } else if (a.kind === 'layer') {
    const i = layers[a.layer].slot, j = layers[b.layer].slot;
    push({ wsl: `swap(L[${Math.min(i, j)}], L[${Math.max(i, j)}])`, kind: 'edit',
           apply: () => { [slots[i], slots[j]] = [slots[j], slots[i]]; } });
  } else if (a.kind === 'head') {
    const layer = layers[a.layer], i = layer.slot;
    const x = layer.order.indexOf(a.head), y = layer.order.indexOf(b.head);
    const perm = layer.order.map((_, k) => k === x ? y : k === y ? x : k);
    push({ wsl: `permute(L[${i}].heads, perm([${perm.join(', ')}]))`, kind: 'gauge',
           apply: () => { const order = layers[slots[i]].order; [order[x], order[y]] = [order[y], order[x]]; } });
  } else if (a.kind === 'tool') {
    const tool = a.tool;
    if (b.kind === 'stream') push({ wsl: tool.targets.stream(), kind: tool.kind });
    else if (b.kind === 'head') {
      const layer = layers[b.layer];
      push({ wsl: tool.targets.head(layer.slot, layer.order.indexOf(b.head)), kind: tool.kind });
    } else push({ wsl: tool.targets[b.kind](layers[b.layer].slot), kind: b.kind === 'layer' ? tool.layerKind : tool.kind });
  }
}

// ---------- mouse and touch ----------

const orbit = { target: new THREE.Vector3(0, 1.2, -1.0), radius: 1.9, yaw: 0, pitch: 0.12, drag: null };

function placeCamera() {
  const { target, radius, yaw, pitch } = orbit;
  camera.position.set(target.x + radius * Math.sin(yaw) * Math.cos(pitch), target.y + radius * Math.sin(pitch),
                      target.z + radius * Math.cos(yaw) * Math.cos(pitch));
  camera.lookAt(target);
}

function screenRay(event, ray) {
  const ndc = new THREE.Vector2(event.clientX / window.innerWidth * 2 - 1, -(event.clientY / window.innerHeight) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  ray.copy(raycaster.ray);
}

const canvas = renderer.domElement;
const touches = new Map();
canvas.addEventListener('pointerdown', event => {
  if (renderer.xr.isPresenting) return;
  canvas.setPointerCapture(event.pointerId);
  touches.set(event.pointerId, { x: event.clientX, y: event.clientY });
  const p = pointer('screen' + event.pointerId);
  screenRay(event, p.ray);
  if (touches.size > 1 || !press(p)) orbit.drag = { x: event.clientX, y: event.clientY };
});
canvas.addEventListener('pointermove', event => {
  if (renderer.xr.isPresenting) return;
  const p = pointer('screen' + event.pointerId);
  screenRay(event, p.ray);
  const before = touches.get(event.pointerId);
  if (before && touches.size === 2 && !p.held) {            // pinch to zoom
    const [a, b] = [...touches.values()];
    const old = Math.hypot(a.x - b.x, a.y - b.y);
    before.x = event.clientX; before.y = event.clientY;
    const now = Math.hypot(a.x - b.x, a.y - b.y);
    if (old > 0) orbit.radius = Math.max(0.6, Math.min(5, orbit.radius * old / now));
    placeCamera();
    return;
  }
  if (before) { before.x = event.clientX; before.y = event.clientY; }
  if (orbit.drag && !p.held) {
    orbit.yaw -= (event.clientX - orbit.drag.x) * 0.005;
    orbit.pitch = Math.max(-0.4, Math.min(1.2, orbit.pitch + (event.clientY - orbit.drag.y) * 0.005));
    orbit.drag = { x: event.clientX, y: event.clientY };
    placeCamera();
  }
  move(p);
});
const lift = event => {
  touches.delete(event.pointerId);
  const p = pointer('screen' + event.pointerId);
  release(p);
  if (event.pointerType !== 'mouse') pointers.delete('screen' + event.pointerId);
  if (!touches.size) orbit.drag = null;
};
canvas.addEventListener('pointerup', lift);
canvas.addEventListener('pointercancel', lift);
canvas.addEventListener('wheel', event => {
  event.preventDefault();
  orbit.radius = Math.max(0.6, Math.min(5, orbit.radius * Math.exp(event.deltaY * 0.001)));
  placeCamera();
}, { passive: false });
window.addEventListener('resize', () => {
  if (renderer.xr.isPresenting) return;
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ---------- WebXR: controllers and pinching hands both arrive as target-ray "controllers" ----------

const controllers = [0, 1].map(index => {
  const controller = renderer.xr.getController(index);
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, -1)]),
                              new THREE.LineBasicMaterial({ color: '#9db7ff' }));
  controller.add(line);
  scene.add(controller);
  const p = pointer('xr' + index);
  let buttons = 0;                 // trigger and grip both grab; the grab ends when the last one is let go
  const aim = () => {
    controller.updateMatrixWorld();
    p.ray.origin.setFromMatrixPosition(controller.matrixWorld);
    p.ray.direction.set(0, 0, -1).transformDirection(controller.matrixWorld);
  };
  const down = () => { aim(); if (buttons++ === 0) press(p); };
  const up = () => { aim(); buttons = Math.max(0, buttons - 1); if (!buttons) release(p); };
  controller.addEventListener('selectstart', down);
  controller.addEventListener('selectend', up);
  controller.addEventListener('squeezestart', down);
  controller.addEventListener('squeezeend', up);
  controller.addEventListener('disconnected', () => { buttons = 0; release(p); });
  return { controller, line, p, aim };
});

async function enter(mode) {
  try {
    const session = await navigator.xr.requestSession(mode, { optionalFeatures: ['local-floor', 'hand-tracking'] });
    const passthrough = mode === 'immersive-ar';
    scene.background = passthrough ? null : BACKGROUND;
    floor.visible = !passthrough;
    rig.position.set(0, 0, -0.9);
    session.addEventListener('end', () => {
      scene.background = BACKGROUND;
      floor.visible = true;
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      placeCamera();
    });
    await renderer.xr.setSession(session);
  } catch (error) {
    $('xr-note').textContent = 'Could not start the session: ' + (error.message || error);
  }
}

async function offerXR() {
  const note = $('xr-note');
  if (!navigator.xr) {
    note.textContent = window.isSecureContext ? 'This browser has no WebXR. Mouse and touch work here.'
      : 'WebXR needs HTTPS or localhost. Mouse and touch work here.';
    return;
  }
  if (await navigator.xr.isSessionSupported('immersive-vr').catch(() => false)) {
    $('enter-vr').disabled = false;
    $('enter-vr').addEventListener('click', () => enter('immersive-vr'));
  } else note.textContent = 'No headset found. Mouse and touch work here.';
  if (await navigator.xr.isSessionSupported('immersive-ar').catch(() => false)) {
    $('enter-ar').hidden = false;
    $('enter-ar').addEventListener('click', () => enter('immersive-ar'));
  }
}

// ---------- frame ----------

const white = new THREE.Color('#ffffff'), black = new THREE.Color('#000000'), mixed = new THREE.Color();

function paint() {
  const hovered = new Set(), targeted = new Set(), held = new Set();
  for (const p of pointers.values()) {
    if (p.hover) hovered.add(p.hover);
    if (p.target) targeted.add(p.target);
    if (p.held) held.add(p.held);
  }
  for (const mesh of interactables) {
    const data = mesh.userData;
    mixed.copy(data.rest || black);
    if (data.glow) mixed.lerp(data.glow, data.glowAmount * 0.5);
    if (targeted.has(mesh)) mixed.lerp(white, 0.6);
    else if (held.has(mesh) || hovered.has(mesh)) mixed.lerp(white, 0.22);
    mesh.material.emissive.copy(mixed);
    mesh.material.emissiveIntensity = 1;
  }
}

renderer.setAnimationLoop(() => {
  if (renderer.xr.isPresenting) {
    for (const { controller, line, p, aim } of controllers) {
      if (!controller.visible) continue;
      aim();
      move(p);
      const found = p.held ? null : hit(p.ray, interactables);
      line.scale.z = p.held ? p.distance : found ? found.distance : 2.5;
    }
  }
  for (const layer of layers) settle(layer, 0.2);
  for (const mesh of interactables) {
    if (mesh.userData.kind === 'tool' && !mesh.userData.held) mesh.position.lerp(mesh.userData.home, 0.2);
  }
  paint();
  renderer.render(scene, camera);
});

// ---------- start ----------

$('undo').addEventListener('click', undo);
$('reset').addEventListener('click', reset);
buildBench();
placeCamera();
drawVerdict();
drawHeat(null);
offerXR();

// For browser checks: where a named object is on the screen, and the current state.
window.wsbvr = {
  state,
  statement,
  names: () => [...named.keys()],
  screen(name) {
    const v = named.get(name).getWorldPosition(new THREE.Vector3()).project(camera);
    return { x: (v.x + 1) / 2 * window.innerWidth, y: (1 - v.y) / 2 * window.innerHeight };
  },
  // Feeds a ray-based grab through the same code path the XR controllers use.
  grab(from, to) {
    const p = pointer('probe'), eye = new THREE.Vector3(0.1, 1.5, 0.2);
    const toward = name => named.get(name).getWorldPosition(new THREE.Vector3());
    p.ray.set(eye, toward(from).sub(eye).normalize()); press(p);
    p.ray.set(eye, toward(to).sub(eye).normalize()); move(p); release(p);
    pointers.delete('probe');
  },
};

api('/api/models').then(models => {
  state.models = models;
  const wanted = new URLSearchParams(location.search).get('model');
  setModel(models.find(m => m.local && m.name === wanted) || models.find(m => m.local && m.name === 'pythia-14m')
           || models.find(m => m.local));
}).catch(error => { $('vr-status').textContent = 'Could not load the models: ' + error.message; });
