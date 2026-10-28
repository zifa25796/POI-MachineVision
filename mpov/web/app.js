import { drawBox, drawLabel } from "./vendor/hud.js";
import { FX } from "./vendor/fx.js";

const picture = document.querySelector("#picture");
const overlay = document.querySelector("#overlay");
const ctx = overlay.getContext("2d");
const message = document.querySelector("#message");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
let fx;
try { fx = new FX(picture); }
catch (error) { message.textContent = `WebGL is required: ${error.message}`; throw error; }
let state = null;
let stopped = false;
let sequence = 0;
let receivedAt = 0;
let ended = false;
const positions = new Map();

async function readFrames() {
  while (!stopped) {
    try {
      const response = await fetch(`/api/frame?after=${sequence}`, { cache: "no-store" });
      if (!response.ok) throw new Error(`Camera server returned ${response.status}`);
      const packet = await response.json();
      if (packet.jpeg) {
        const bytes = Uint8Array.from(atob(packet.jpeg), char => char.charCodeAt(0));
        const bitmap = await createImageBitmap(new Blob([bytes], { type: "image/jpeg" }));
        fx.upload(bitmap);
        bitmap.close();
        state = packet;
        sequence = packet.seq;
        receivedAt = performance.now() / 1000;
        message.textContent = "";
      } else if (packet.status === "failed" || packet.status === "stopped") {
        message.textContent = packet.error || "FEED CLOSED";
        ended = true;
        stopped = true;
      } else {
        await new Promise(resolve => setTimeout(resolve, 80));
      }
    } catch (error) {
      message.textContent = `CAMERA DISCONNECTED · ${error.message}`;
      ended = true;
      stopped = true;
    }
  }
}

function render(milliseconds) {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const width = Math.round(innerWidth * dpr), height = Math.round(innerHeight * dpr);
  if (overlay.width !== width || overlay.height !== height) {
    picture.width = overlay.width = width;
    picture.height = overlay.height = height;
  }
  const scale = state ? Math.min(width / state.width, height / state.height) : 1;
  const rect = state ? { x: (width - state.width * scale) / 2, y: (height - state.height * scale) / 2, w: state.width * scale, h: state.height * scale } : { x: 0, y: 0, w: width, h: height };
  const now = state ? state.clock + milliseconds / 1000 - receivedAt : 0;
  const fresh = state && !ended && milliseconds / 1000 - receivedAt < 1.5;
  const flash = fresh && state.tracks.some(track => track.changed_at && now - track.changed_at < .35);
  fx.render(rect, reducedMotion ? 0 : milliseconds / 1000, !reducedMotion && flash ? .16 : 0);
  ctx.clearRect(0, 0, width, height);
  if (state) {
    ctx.save();
    ctx.beginPath(); ctx.rect(rect.x, rect.y, rect.w, rect.h); ctx.clip();
    const active = new Set();
    for (const track of fresh ? state.tracks : []) {
      active.add(track.id);
      const target = track.box;
      const old = positions.get(track.id) || target;
      const box = old.map((value, i) => value + (target[i] - value) * .45);
      positions.set(track.id, box);
      const age = Math.max(0, track.age + now - state.clock);
      const acquire = reducedMotion ? 1 : 1 + .35 * Math.max(0, 1 - age / .25);
      const side = (box[2] - box[0]) * scale * acquire;
      const x = rect.x + (box[0] + box[2]) / 2 * scale - side / 2;
      const y = rect.y + (box[1] + box[3]) / 2 * scale - side / 2;
      const blink = !reducedMotion && track.changed_at && now - track.changed_at < .45 && Math.floor((now - track.changed_at) / .06) % 2 === 0;
      const style = track.role === "ADMIN" && !blink ? "yellow" : "white";
      const alpha = Math.max(0, 1 - (track.missing + now - state.clock) / .3);
      drawBox(ctx, x, y, side, side, style, alpha);
      if (track.role) drawLabel(ctx, track.role, x, y, side, side, style, alpha, rect.x + rect.w, 11 * dpr);
    }
    for (const id of positions.keys()) if (!active.has(id)) positions.delete(id);
    const admin = fresh && state.tracks.find(track => track.role === "ADMIN" && track.missing === 0);
    if (admin && rect.w > 650 * dpr) {
      const cardW = Math.min(300 * dpr, rect.w * .28);
      const cardX = rect.x + rect.w - cardW - 30 * dpr;
      const cardY = rect.y + rect.h - 168 * dpr;
      ctx.fillStyle = "rgba(3,5,7,.84)"; ctx.fillRect(cardX, cardY, cardW, 117 * dpr);
      ctx.strokeStyle = "#a7acb2"; ctx.lineWidth = dpr; ctx.strokeRect(cardX, cardY, cardW, 117 * dpr);
      ctx.font = `600 ${15 * dpr}px "Century Gothic", Futura, sans-serif`;
      ctx.fillStyle = "#f2e02a"; ctx.fillText("ADMIN IDENTIFIED", cardX + 14 * dpr, cardY + 29 * dpr);
      ctx.fillStyle = "#d3d6d8"; ctx.fillRect(cardX, cardY + 42 * dpr, cardW, 22 * dpr);
      ctx.fillStyle = "#111"; ctx.font = `${11 * dpr}px "Century Gothic", sans-serif`;
      ctx.fillText("SUBJECT: ADMIN", cardX + 14 * dpr, cardY + 57 * dpr);
      ctx.fillStyle = "#f2f2f2";
      ctx.fillText(`TRACK ${String(admin.id).padStart(3, "0")}     ${admin.face ? "FACE ACQUIRED" : "TRACKING"}`, cardX + 14 * dpr, cardY + 88 * dpr);
      ctx.fillText(state.demo ? "SIMULATED IDENTIFICATION" : "LOCAL IDENTITY MATCH", cardX + 14 * dpr, cardY + 106 * dpr);
    }
    const compact = rect.w < 600 * dpr;
    ctx.font = `${(compact ? 12 : 17) * dpr}px "Lucida Console", monospace`;
    ctx.fillStyle = "#f2f2f2"; ctx.shadowColor = "#030507"; ctx.shadowBlur = 5;
    ctx.fillText(state.demo ? (compact ? "FAC ALPH 01 / DEMO" : "FAC ALPH 01 / DEMONSTRATION") : "FAC ALPH 01", rect.x + (compact ? 14 : 26) * dpr, rect.y + (compact ? 24 : 35) * dpr);
    const timestamp = new Date().toLocaleTimeString("en-GB", { hour12: false });
    ctx.textAlign = "right"; ctx.fillText(timestamp, rect.x + rect.w - (compact ? 14 : 26) * dpr, rect.y + (compact ? 24 : 35) * dpr);
    ctx.restore();
  }
  requestAnimationFrame(render);
}

document.querySelector("#grade").onclick = () => {
  fx.enabled = !fx.enabled;
  document.querySelector("#grade").setAttribute("aria-pressed", String(fx.enabled));
};
document.querySelector("#fullscreen").onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
document.querySelector("#stop").onclick = async () => {
  const response = await fetch("/api/stop", { method: "POST" });
  if (!response.ok) { message.textContent = "Unable to stop the camera"; return; }
  stopped = true; ended = true;
  message.textContent = "FEED CLOSED";
  document.body.classList.add("stopped");
};
addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey || /input|textarea/i.test(event.target.tagName)) return;
  const id = { x: "grade", f: "fullscreen", q: "stop" }[event.key.toLowerCase()];
  if (id) document.getElementById(id).click();
});
addEventListener("pagehide", () => { stopped = true; });
readFrames();
requestAnimationFrame(render);
