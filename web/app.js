/* 贵阳捉鸡麻将超级混合 AI 前端交互逻辑 */

const SUIT_CN = ["筒", "条", "万"];
const SUIT_CLS = ["suit-p", "suit-s", "suit-m"];
const SUIT_CODE = ["p", "s", "m"];
const SUIT_PNG_PREFIX = [20, 30, 10]; // Ce_lEst1al HK Mahjong Face: 21-29筒, 31-39条(索), 11-19万
const RANK_CN = ["一", "二", "三", "四", "五", "六", "七", "八", "九"];
const SEAT_NAMES = ["南家(你)", "东家(AI)", "北家(AI)", "西家(AI)"];
const ACTION_CN = {
  discard: "打出",
  zimo: "自摸胡",
  ron: "点炮胡",
  pong: "碰",
  diandou: "点豆",
  mendou: "闷豆",
  papodou: "爬坡豆",
  baoting: "报听打出",
  pass: "过",
};
const MELD_CN = {
  pong: "碰",
  diandou: "点豆",
  mendou: "闷豆",
  papodou: "爬坡豆",
};

let state = {
  sessionId: null,
  gameState: null,
  lastResp: null,
  advisor: null,
  revealAI: false,
  aiLastAudit: null,
  aiAuditHistory: [],
  auditFilterSeat: "all",
  thinkingSeat: -1,
  aiLoopId: 0,
  advisorSeq: 0,
  spectator: false,
  spectatorTimer: null,
  soundOn: true,
  voiceMode: (typeof localStorage !== "undefined" && localStorage.getItem("gy_voice_mode")) || "mix",
  audioCtx: null,
  voiceCache: new Map(),
  voicePreloaded: false,
  voiceSeqToken: 0,
  voiceQueueEndTime: 0,
  activeVoiceSources: [],
  busy: false,
};

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// ---------------- Web Audio 音效 + 贵阳麻将神经语音引擎 ----------------
function ensureAudioCtx() {
  if (!state.audioCtx) {
    state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (state.audioCtx.state === "suspended") {
    state.audioCtx.resume().catch(() => {});
  }
  return state.audioCtx;
}

function voicePackForSeat(seat) {
  if (state.voiceMode === "sfx") return null;
  if (state.voiceMode === "female") return "female";
  if (state.voiceMode === "male") return "male";
  // 四人混音: 南家(你) & 北家 = 甜美女声, 东家 & 西家 = 豪爽男声
  return seat === 0 || seat === 2 ? "female" : "male";
}

function stopActiveVoices() {
  state.voiceSeqToken++;
  state.activeVoiceSources.forEach((src) => {
    try { src.stop(); } catch (_) {}
  });
  state.activeVoiceSources = [];
  state.voiceQueueEndTime = 0;
}

async function loadVoiceBuffer(pack, key) {
  if (!pack || !key) return null;
  const cacheKey = `${pack}/${key}`;
  if (state.voiceCache.has(cacheKey)) {
    return await state.voiceCache.get(cacheKey);
  }
  const p = (async () => {
    try {
      const ctx = ensureAudioCtx();
      const resp = await fetch(`/assets/audio/${pack}/${key}.mp3`);
      if (!resp.ok) return null;
      const arr = await resp.arrayBuffer();
      return await ctx.decodeAudioData(arr);
    } catch (_) {
      return null;
    }
  })();
  state.voiceCache.set(cacheKey, p);
  const buf = await p;
  state.voiceCache.set(cacheKey, buf);
  return buf;
}

function preloadCoreVoices() {
  if (state.voicePreloaded || state.voiceMode === "sfx") return;
  state.voicePreloaded = true;
  const packs = state.voiceMode === "mix" ? ["female", "male"] : [state.voiceMode];
  const coreKeys = [
    "act_pong", "act_minggang", "act_angang", "act_bugang",
    "act_hu", "act_zimo", "act_baojiao", "ji_chongfeng", "ji_hengji",
  ];
  for (let s = 0; s < 3; s++) {
    for (let r = 1; r <= 9; r++) {
      coreKeys.push(`tile_${r}${SUIT_CODE[s]}`);
    }
  }
  // 错峰后台静默预加载 (约 120-240 KB), 保证出牌零延迟
  setTimeout(() => {
    packs.forEach((pk) => {
      coreKeys.forEach((k) => { loadVoiceBuffer(pk, k); });
    });
  }, 250);
}

async function playVoiceSequence(seat, keys, opts = {}) {
  if (!state.soundOn || state.voiceMode === "sfx" || !keys || !keys.length) return;
  const pack = voicePackForSeat(seat);
  if (!pack) return;
  const { interrupt = false, append = false, volume = 0.92 } = opts;

  preloadCoreVoices();
  const ctx = ensureAudioCtx();
  const token = interrupt ? ++state.voiceSeqToken : state.voiceSeqToken;
  if (interrupt) {
    state.activeVoiceSources.forEach((src) => {
      try { src.stop(); } catch (_) {}
    });
    state.activeVoiceSources = [];
    state.voiceQueueEndTime = 0;
  }

  const buffers = (await Promise.all(keys.map((k) => loadVoiceBuffer(pack, k)))).filter(Boolean);
  if (!buffers.length || !state.soundOn || state.voiceMode === "sfx") return;
  if (interrupt && token !== state.voiceSeqToken) return;

  const now = ctx.currentTime;
  let startAt;
  if (append) {
    startAt = Math.max(now + 0.08, state.voiceQueueEndTime + 0.14);
  } else if (interrupt) {
    startAt = now + 0.01;
  } else {
    // 顺序出牌自然衔接, 最多等待前一声 0.22 秒以防音画滞后
    startAt = Math.max(now + 0.01, Math.min(state.voiceQueueEndTime + 0.03, now + 0.22));
  }

  buffers.forEach((buf) => {
    const src = ctx.createBufferSource();
    const gain = ctx.createGain();
    src.buffer = buf;
    gain.gain.setValueAtTime(volume, startAt);
    src.connect(gain);
    gain.connect(ctx.destination);
    src.onended = () => {
      const idx = state.activeVoiceSources.indexOf(src);
      if (idx >= 0) state.activeVoiceSources.splice(idx, 1);
    };
    state.activeVoiceSources.push(src);
    src.start(startAt);
    startAt += buf.duration + 0.065;
  });
  state.voiceQueueEndTime = Math.max(state.voiceQueueEndTime, startAt);
}

function fallbackVoiceTagsForEvent(ev, wuguOn) {
  if (!ev) return [];
  if (ev.voice_tags && ev.voice_tags.length) return ev.voice_tags;
  if (ev.kind === "discard" || ev.kind === "baoting") {
    const tags = [];
    if (ev.tile >= 0 && ev.tile < 27) {
      tags.push(wuguOn && ev.tile === 7 ? "tile_8p_wugu" : `tile_${tileCode(ev.tile)}`);
    }
    if (ev.kind === "baoting") tags.push("act_baoting");
    return tags;
  }
  const map = {
    pong: "act_pong",
    diandou: "act_minggang",
    mendou: "act_angang",
    papodou: "act_bugang",
    zimo: "act_zimo",
    ron: "act_hu",
  };
  return map[ev.kind] ? [map[ev.kind]] : [];
}

function playEventVoices(events) {
  if (!state.soundOn || state.voiceMode === "sfx" || !events || !events.length) return;
  const wuguOn = !!state.gameState?.rules?.enable_wugu_chicken;
  events.forEach((ev, idx) => {
    const tags = fallbackVoiceTagsForEvent(ev, wuguOn);
    if (!tags.length) return;
    const isMajor = ev.kind === "zimo" || ev.kind === "ron" || ev.kind === "pong" || ev.kind === "diandou" || ev.kind === "mendou" || ev.kind === "papodou";
    playVoiceSequence(ev.player, tags, {
      interrupt: isMajor && idx === 0,
      append: idx > 0,
    });
  });
}

function playSettlementVoices(settle) {
  if (!state.soundOn || state.voiceMode === "sfx" || !settle) return;
  if (settle.is_draw) {
    playVoiceSequence(0, ["ev_huangzhuang"], { append: true });
    return;
  }
  const tags = [];
  if (settle.quad_gold_tiles && settle.quad_gold_tiles.length > 0) {
    tags.push("ji_jinji4");
  } else if (settle.gold_yaoji || settle.gold_wugu || (settle.gold_tiles && settle.gold_tiles.length > 0)) {
    tags.push("ji_jinji");
  }
  if (settle.void_player !== null && settle.void_player !== undefined) {
    tags.push("ev_quanshao");
  } else if (settle.transfers && settle.transfers.some((tr) => tr.label && tr.label.includes("包鸡"))) {
    tags.push("ev_baoji");
  }
  if (tags.length) {
    const winnerSeat = settle.winners && settle.winners.length ? settle.winners[0] : 0;
    playVoiceSequence(winnerSeat, tags, { append: true });
  }
}

function playTone(type) {
  if (!state.soundOn) return;
  try {
    const ctx = ensureAudioCtx();
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);

    if (type === "click") {
      osc.type = "triangle";
      osc.frequency.setValueAtTime(520, now);
      osc.frequency.exponentialRampToValueAtTime(140, now + 0.055);
      gain.gain.setValueAtTime(0.18, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
      osc.start(now);
      osc.stop(now + 0.065);
    } else if (type === "meld") {
      osc.type = "sine";
      osc.frequency.setValueAtTime(660, now);
      osc.frequency.exponentialRampToValueAtTime(980, now + 0.14);
      gain.gain.setValueAtTime(0.16, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
      osc.start(now);
      osc.stop(now + 0.19);
    } else if (type === "win") {
      [523.25, 659.25, 783.99, 1046.5].forEach((freq, i) => {
        const o = ctx.createOscillator();
        const g = ctx.createGain();
        o.connect(g);
        g.connect(ctx.destination);
        o.type = "triangle";
        o.frequency.setValueAtTime(freq, now + i * 0.07);
        g.gain.setValueAtTime(0.16, now + i * 0.07);
        g.gain.exponentialRampToValueAtTime(0.001, now + i * 0.07 + 0.35);
        o.start(now + i * 0.07);
        o.stop(now + i * 0.07 + 0.36);
      });
    }
  } catch (_) {}
}

// ---------------- 工具函数 ----------------
function tileSuit(t) { return Math.floor(t / 9); }
function tileRank(t) { return t % 9; }
function tileCn(t) { return t >= 0 && t < 27 ? RANK_CN[tileRank(t)] + SUIT_CN[tileSuit(t)] : ""; }
function tileCode(t) { return `${tileRank(t) + 1}${SUIT_CODE[tileSuit(t)]}`; }
function tileImgUrl(t) {
  return `/assets/tiles/${SUIT_PNG_PREFIX[tileSuit(t)] + tileRank(t) + 1}.png`;
}

function makeTileEl(t, cls = "tile-river", opts = {}) {
  const s = tileSuit(t);
  const el = document.createElement("div");
  el.className = `tile ${cls} ${SUIT_CLS[s]}`;
  if (t === 9) el.classList.add("is-yaoji");
  if (t === 7 && opts.wuguEnabled) el.classList.add("is-wugu");
  if (opts.drawnGap) el.classList.add("drawn-gap");
  if (opts.drawIn) el.classList.add("tile-draw-in");
  if (opts.dropIn) el.classList.add("tile-drop-in");
  if (opts.aiBest) el.classList.add("ai-best");
  if (opts.lastDiscard) el.classList.add("last-discard");
  if (opts.auditDiscarded) el.classList.add("audit-discarded");

  const img = document.createElement("img");
  img.className = "tile-img";
  img.src = tileImgUrl(t);
  img.alt = tileCn(t);
  img.draggable = false;
  el.appendChild(img);

  if (t === 9) {
    const ck = document.createElement("span");
    ck.className = "ck-tag";
    ck.textContent = "鸡";
    el.appendChild(ck);
  } else if (t === 7 && opts.wuguEnabled) {
    const ck = document.createElement("span");
    ck.className = "ck-tag";
    ck.style.background = "#1d4ed8";
    ck.textContent = "乌";
    el.appendChild(ck);
  }

  if (typeof opts.danger === "number" && opts.showDanger) {
    const dot = document.createElement("span");
    const dCls = opts.danger >= 1.3 ? "danger-high" : (opts.danger >= 0.45 ? "danger-mid" : "danger-low");
    dot.className = `danger-dot ${dCls}`;
    dot.title = `放炮期望损失: ${opts.danger.toFixed(2)} 分`;
    el.appendChild(dot);
  }

  el.title = opts.title || tileCn(t);
  if (opts.onClick) el.addEventListener("click", opts.onClick);
  return el;
}

async function apiPost(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || "请求失败");
  return data;
}

async function apiGet(url) {
  const resp = await fetch(url);
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || "请求失败");
  return data;
}

function getRulesOverrides() {
  const keys = [
    "pinghu_ron_needs_bean",
    "enable_wugu_chicken",
    "enable_yaobai_chicken",
    "enable_mantang_chicken",
    "baojiao_auto",
    "end_baoji",
    "first_round_follow",
    "huang_baodapai",
  ];
  const out = {};
  keys.forEach((k) => {
    const el = document.getElementById(`rule_${k}`);
    if (el) out[k] = el.checked;
  });
  if (typeof out.enable_yaobai_chicken === "boolean") {
    out.jiesuan_fanji = out.enable_yaobai_chicken ? "both" : "up";
  }
  return out;
}

function applyPresetToCheckboxes(presetObj) {
  if (!presetObj) return;
  Object.entries(presetObj).forEach(([k, v]) => {
    const el = document.getElementById(`rule_${k}`);
    if (el && typeof v === "boolean") el.checked = v;
  });
}

// ---------------- 初始化与全局信息加载 ----------------
let PRESETS_CACHE = {};

async function loadSystemInfo() {
  try {
    const info = await apiGet("/api/info");
    PRESETS_CACHE = info.presets || {};
    const pill = document.getElementById("neuralStatusPill");
    if (info.rl_loaded) {
      pill.className = "pill pill-ok";
      const paramsM = info.rl_params ? `${(info.rl_params / 1e6).toFixed(2)}M` : (info.rl_meta?.arch === "suphx_dual_v2_v3" ? "18.95M" : (info.rl_meta?.arch === "suphx_tx_v3" ? "10.90M" : (info.rl_meta?.arch === "suphx_tx_v2" ? "8.05M" : "3.63M")));
      const rlGames = info.rl_meta?.ppo_total_games ? `${Math.round(info.rl_meta.ppo_total_games / 1000)}k局PPO` : "RL";
      const top1 = info.rl_meta?.val_top1 ? `Top1 ${(info.rl_meta.val_top1 * 100).toFixed(1)}%` : "";
      pill.textContent = `Lv6 棋神就绪 · ${paramsM} Transformer (${rlGames} ${top1})`;
    } else if (info.neural_loaded && info.opp_net_loaded) {
      pill.className = "pill pill-ok";
      const tpAcc = info.opp_net_meta?.val_tenpai_acc ? `${(info.opp_net_meta.val_tenpai_acc * 100).toFixed(1)}%` : "";
      pill.textContent = `Lv5 双神经就绪 · 读牌听准 ${tpAcc}${info.tuned_params_loaded ? " · SPSA" : ""}`;
    } else if (info.neural_loaded) {
      pill.className = "pill pill-ok";
      const top1 = info.neural_meta?.val_policy_top1 ? `${(info.neural_meta.val_policy_top1 * 100).toFixed(1)}%` : "就绪";
      pill.textContent = `PyTorch 神经网已加载 (Top1 ${top1})`;
    } else {
      pill.className = "pill pill-muted";
      pill.textContent = "解析+PIMC引擎就绪";
    }
    renderNeuralDashboard(info.rl_loaded, info.rl_meta, info.rl_params, info.neural_loaded, info.neural_meta, info.opp_net_loaded, info.opp_net_meta, info.cpu_count);
  } catch (e) {
    console.error(e);
  }
}

function renderNeuralDashboard(rlLoaded, rlMeta, rlParams, loaded, meta, oppLoaded, oppMeta, cpuCount) {
  const dash = document.getElementById("netDashboard");
  const oppDash = document.getElementById("oppNetDashboard");
  const chartWrap = document.getElementById("netChartWrap");
  if (rlLoaded && rlMeta) {
    const paramsM = rlParams ? `${(rlParams / 1e6).toFixed(2)}M` : (rlMeta.arch === "suphx_dual_v2_v3" ? "18.95M" : (rlMeta.arch === "suphx_tx_v3" ? "10.90M" : (rlMeta.arch === "suphx_tx_v2" ? "8.05M" : "3.63M")));
    const archLbl = rlMeta.arch === "suphx_dual_v2_v3"
      ? `GuiyangDualSuphxNet (${paramsM})`
      : (rlMeta.arch === "suphx_tx_v3"
        ? `GuiyangSuphxNetV3 (${paramsM})`
        : (rlMeta.arch === "suphx_tx_v2" ? `GuiyangSuphxNetV2 (${paramsM})` : `GuiyangSuphxNet (${paramsM})`));
    const p48Txt = typeof rlMeta.heldout_net_vs_p48 === "number"
      ? ` · P48 ${rlMeta.heldout_net_vs_p48 >= 0 ? "+" : ""}${rlMeta.heldout_net_vs_p48.toFixed(2)}`
      : "";
    dash.innerHTML = `
      <div class="stat-card"><div class="st-lbl">${archLbl}</div><div class="st-val" style="color:#ffd982">${(rlMeta.ppo_total_games || 0).toLocaleString()} 局 PPO</div></div>
      <div class="stat-card"><div class="st-lbl">蒸馏 Top-1 / Top-3</div><div class="st-val" style="color:#4ade80">${((rlMeta.val_top1 || 0) * 100).toFixed(2)}% / ${((rlMeta.val_top3 || 0) * 100).toFixed(2)}%</div></div>
      <div class="stat-card"><div class="st-lbl">留出净分 vs Lv3.5${p48Txt ? " / P48" : ""}</div><div class="st-val" style="color:#4ade80">${(rlMeta.heldout_net_vs_lv35 || 0) >= 0 ? "+" : ""}${(rlMeta.heldout_net_vs_lv35 || 0).toFixed(2)}${p48Txt}</div></div>
      <div class="stat-card"><div class="st-lbl">和牌 / 听牌 / 放炮</div><div class="st-val">${((rlMeta.heldout_win_rate || 0) * 100).toFixed(1)}% / ${((rlMeta.heldout_tenpai_rate || 0) * 100).toFixed(1)}% / ${((rlMeta.heldout_dealin_rate || 0) * 100).toFixed(1)}%</div></div>
    `;
  } else if (!loaded || !meta) {
    dash.innerHTML = `<div class="muted-tip" style="grid-column:span 2">尚未检测到策略/价值网权重 <code>data/guiyang_rl_net.pt</code>，请在命令行执行 <code>python run.py train-rl</code>。</div>`;
    chartWrap.innerHTML = "";
  } else {
    dash.innerHTML = `
      <div class="stat-card"><div class="st-lbl">${meta.arch || "GuiyangResNet"} 样本</div><div class="st-val">${(meta.num_samples || 0).toLocaleString()}</div></div>
      <div class="stat-card"><div class="st-lbl">策略 Top-1 / Top-3</div><div class="st-val">${((meta.val_policy_top1 || 0) * 100).toFixed(1)}% / ${((meta.val_policy_top3 || 0) * 100).toFixed(1)}%</div></div>
      <div class="stat-card"><div class="st-lbl">净分 MAE · 算力</div><div class="st-val">${(meta.val_value_mae || 0).toFixed(2)}分 · ${cpuCount}核</div></div>
      <div class="stat-card"><div class="st-lbl">和牌 / 听牌预测</div><div class="st-val">${((meta.val_win_acc || 0) * 100).toFixed(1)}% / ${((meta.val_tenpai_acc || 0) * 100).toFixed(1)}%</div></div>
    `;
  }

  if (oppDash) {
    if (oppLoaded && oppMeta) {
      oppDash.innerHTML = `
        <div class="stat-card"><div class="st-lbl">读牌网真实暗牌样本</div><div class="st-val" style="color:#5eead4">${(oppMeta.num_samples || 0).toLocaleString()}</div></div>
        <div class="stat-card"><div class="st-lbl">跨局听牌预测准确</div><div class="st-val" style="color:#5eead4">${((oppMeta.val_tenpai_acc || 0) * 100).toFixed(1)}%</div></div>
        <div class="stat-card"><div class="st-lbl">放炮牌 Top-5 召回</div><div class="st-val" style="color:#5eead4">${((oppMeta.val_ron_top5_recall || 0) * 100).toFixed(1)}%</div></div>
        <div class="stat-card"><div class="st-lbl">番数 MAE / 持对准确</div><div class="st-val" style="color:#5eead4">${(oppMeta.val_fan_mae || 0).toFixed(2)}番 / ${((oppMeta.val_pong_acc || 0) * 100).toFixed(1)}%</div></div>
      `;
    } else {
      oppDash.innerHTML = "";
    }
  }

  const hist = meta?.history || [];
  if (hist.length >= 2) {
    const W = 440, H = 155, pad = 26;
    const maxL = Math.max(...hist.map((r) => Math.max(r.train_loss, r.val_loss))) * 1.05;
    const minL = Math.min(...hist.map((r) => Math.min(r.train_loss, r.val_loss))) * 0.92;
    const xOf = (i) => pad + (i / (hist.length - 1)) * (W - pad * 2);
    const yOf = (v) => H - pad - ((v - minL) / Math.max(0.01, maxL - minL)) * (H - pad * 2);
    const trPts = hist.map((r, i) => `${xOf(i).toFixed(1)},${yOf(r.train_loss).toFixed(1)}`).join(" ");
    const vaPts = hist.map((r, i) => `${xOf(i).toFixed(1)},${yOf(r.val_loss).toFixed(1)}`).join(" ");
    const accPts = hist.map((r, i) => `${xOf(i).toFixed(1)},${(H - pad - r.val_top1 * (H - pad * 2)).toFixed(1)}`).join(" ");

    chartWrap.innerHTML = `
      <div style="font-size:11px;color:#93b5a8;margin-bottom:4px">训练收敛曲线（<span style="color:#f0c56b">━ 验证Loss</span> · <span style="color:#38bdf8">━ 训练Loss</span> · <span style="color:#4ade80">━ 策略Top1%</span>）</div>
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
        <line x1="${pad}" y1="${H-pad}" x2="${W-pad}" y2="${H-pad}" stroke="rgba(255,255,255,0.18)" />
        <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H-pad}" stroke="rgba(255,255,255,0.18)" />
        <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${trPts}" />
        <polyline fill="none" stroke="#f0c56b" stroke-width="2.2" points="${vaPts}" />
        <polyline fill="none" stroke="#4ade80" stroke-width="2" stroke-dasharray="4 3" points="${accPts}" />
        <text x="${pad}" y="14" fill="#93b5a8" font-size="10">Loss ${maxL.toFixed(2)}</text>
        <text x="${W-pad-58}" y="${H-6}" fill="#93b5a8" font-size="10">Epoch ${hist.length}</text>
      </svg>
    `;
  }
}

function setThinkingSeat(seat) {
  state.thinkingSeat = seat;
  for (let p = 1; p <= 3; p++) {
    const sEl = document.getElementById(`seat-${p}`);
    const tEl = document.getElementById(`thinking-${p}`);
    const isThis = p === seat;
    if (sEl) sEl.classList.toggle("is-thinking", isThis);
    if (tEl) tEl.classList.toggle("hidden", !isThis);
  }
  if (seat >= 1 && seat <= 3) {
    const banner = document.getElementById("hubBanner");
    if (banner) {
      banner.innerHTML = `<span class="mini-spinner"></span> ${SEAT_NAMES[seat]} 正在思考…`;
    }
  }
}

function showSeatCallout(player, text, isHighlight = false) {
  const el = document.getElementById(`callout-${player}`);
  if (!el) return;
  el.className = "seat-callout";
  el.textContent = text;
  // 强制重排以重启 CSS 弹幕动画
  void el.offsetWidth;
  el.classList.add("show");
  if (isHighlight) el.classList.add("hl");
}

// ---------------- 渲染实战牌桌 ----------------
function renderGameResponse(resp, animOpts = {}) {
  if (typeof animOpts === "boolean") {
    animOpts = { isFreshRound: animOpts };
  }
  const { isFreshRound = false, dropPlayer = -1, drawHuman = false, skipSound = false } = animOpts;

  state.sessionId = resp.session_id;
  state.gameState = resp.state;
  state.lastResp = resp;
  if (resp.advisor !== undefined) state.advisor = resp.advisor;
  if (typeof resp.reveal_ai === "boolean") {
    state.revealAI = resp.reveal_ai;
    const chk = document.getElementById("chkRevealAI");
    if (chk) chk.checked = resp.reveal_ai;
  }
  if (resp.ai_last_audit !== undefined) state.aiLastAudit = resp.ai_last_audit;
  if (resp.ai_audit_history !== undefined) state.aiAuditHistory = resp.ai_audit_history || [];

  const st = resp.state;
  const wuguOn = !!st.rules?.enable_wugu_chicken;
  const showXray = document.getElementById("chkAdvisor").checked && !state.spectator;
  const revealActive = state.revealAI || state.spectator || st.phase === "finished";

  const midEl = document.getElementById("tableMiddle");
  if (midEl) midEl.classList.toggle("reveal-mode", revealActive);

  document.getElementById("hubRound").textContent = resp.round_count;
  document.getElementById("hubWall").textContent = st.wall_remaining;
  document.getElementById("hubTurn").textContent = st.turn_number;

  // 冲锋鸡/横鸡轮/责任鸡/同轮跟打徽章
  const hubCk = document.getElementById("hubChickens");
  hubCk.innerHTML = "";
  if (st.chongfeng_yaoji_owner >= 0) {
    hubCk.innerHTML += `<span class="badge badge-chicken">冲锋鸡: ${SEAT_NAMES[st.chongfeng_yaoji_owner]}</span>`;
  } else if (st.zeren_yaoji_pair) {
    hubCk.innerHTML += `<span class="badge badge-dealer">责任鸡: ${SEAT_NAMES[st.zeren_yaoji_pair[0]]}↔${SEAT_NAMES[st.zeren_yaoji_pair[1]]}</span>`;
  } else {
    hubCk.innerHTML += `<span class="badge" style="background:rgba(255,255,255,0.12);color:#fde68a">冲锋幺鸡待抢</span>`;
  }
  if (st.hengji_active && st.hengji_active.length > 0) {
    hubCk.innerHTML += `<span class="badge badge-chicken">横鸡轮: ${st.hengji_active.map(tileCn).join("/")}</span>`;
  }
  if (st.follow_dealer && st.follow_tile !== null && st.follow_tile !== undefined) {
    hubCk.innerHTML += `<span class="badge badge-dealer">同轮跟打: ${tileCn(st.follow_tile)}×4</span>`;
  }
  if (wuguOn && st.chongfeng_wugu_owner >= 0) {
    hubCk.innerHTML += `<span class="badge badge-bean">冲锋乌骨: ${SEAT_NAMES[st.chongfeng_wugu_owner]}</span>`;
  }

  // 顶部提示语 + 响应中悬空亮牌展示
  const banner = document.getElementById("hubBanner");
  banner.innerHTML = "";
  if (st.phase === "finished") {
    banner.textContent = st.settlement?.is_draw ? "黄庄查叫 · 本局结束" : "和牌结算 · 本局结束";
  } else if (state.thinkingSeat >= 1 && state.thinkingSeat <= 3) {
    banner.innerHTML = `<span class="mini-spinner"></span> ${SEAT_NAMES[state.thinkingSeat]} 正在思考…`;
  } else if (st.active_players.includes(0) && !state.spectator && resp.next_ai_player === null) {
    if (st.phase === "self_turn") {
      banner.textContent = "轮到你出牌（点击手牌打出）";
    } else {
      const verb = st.phase === "claim_qianggang" ? "补杠" : "打出";
      const wrap = document.createElement("div");
      wrap.style.cssText = "display:flex;align-items:center;justify-content:center;gap:8px;margin-top:4px;";
      const txt = document.createElement("span");
      txt.textContent = `${SEAT_NAMES[st.last_discard_player]}${verb}`;
      wrap.appendChild(txt);
      if (st.last_discard_tile >= 0) {
        wrap.appendChild(makeTileEl(st.last_discard_tile, "tile-meld", { wuguEnabled: wuguOn, lastDiscard: true }));
      }
      banner.appendChild(wrap);
    }
  } else if (resp.next_ai_player !== null && resp.next_ai_player !== undefined) {
    banner.innerHTML = `<span class="mini-spinner"></span> 即将轮到 ${SEAT_NAMES[resp.next_ai_player]}…`;
  } else {
    banner.textContent = `当前回合: ${SEAT_NAMES[st.current_player]}`;
  }

  // 推荐最佳牌 (用于手牌高亮)
  let bestDiscardTile = -1;
  if (showXray && state.advisor?.actions?.length) {
    const topAct = state.advisor.actions[0].action;
    if (topAct.kind === "discard" || topAct.kind === "baoting") {
      bestDiscardTile = topAct.tile;
    }
  }
  const tileDanger = showXray && state.advisor?.tile_danger ? state.advisor.tile_danger : null;

  // 渲染 4 位玩家
  for (let p = 0; p < 4; p++) {
    const pData = st.players[p];
    const seatEl = document.getElementById(`seat-${p}`);
    seatEl.classList.toggle("is-active", st.active_players.includes(p));

    // 累计积分
    const sc = resp.scores_cumulative[p] || 0;
    const scEl = document.getElementById(`score-${p}`);
    scEl.textContent = sc >= 0 ? `+${sc}` : `${sc}`;
    scEl.className = `seat-score ${sc > 0 ? "pos" : (sc < 0 ? "neg" : "")}`;

    // 徽章 (庄 / 豆 / 报听)
    const bEl = document.getElementById(`badges-${p}`);
    bEl.innerHTML = "";
    if (pData.is_dealer) bEl.innerHTML += `<span class="badge badge-dealer">庄</span>`;
    if (pData.valid_beans > 0) bEl.innerHTML += `<span class="badge badge-bean">${pData.valid_beans}豆</span>`;
    if (pData.baoting) bEl.innerHTML += `<span class="badge badge-baoting">${st.rules?.baojiao_auto ? "报叫" : "报听"}</span>`;

    // 贝叶斯对手情报 (对手 1/2/3)
    if (p > 0) {
      const intelEl = document.getElementById(`intel-${p}`);
      const prof = showXray && state.advisor?.opponents ? state.advisor.opponents[String(p)] : null;
      if (prof) {
        const pct = Math.round(prof.p_tenpai * 100);
        const col = pct >= 65 ? "#ef4444" : (pct >= 35 ? "#f59e0b" : "#22c55e");
        intelEl.innerHTML = `
          <div class="tp-bar-wrap">
            <span>听牌率 ${pct}%</span>
            <div class="tp-bar"><div class="tp-fill" style="width:${pct}%;background:${col}"></div></div>
          </div>
          <div>${prof.threat_label}</div>
        `;
      } else {
        intelEl.innerHTML = "";
      }
    }

    // 副露
    const meldsEl = document.getElementById(`melds-${p}`);
    meldsEl.innerHTML = "";
    pData.melds.forEach((m) => {
      const grp = document.createElement("div");
      const isBean = m.type !== "pong";
      grp.className = `meld-group ${isBean ? "is-bean" : ""} ${m.burned ? "is-burned" : ""}`;
      const lbl = document.createElement("span");
      lbl.className = "meld-label";
      lbl.textContent = (MELD_CN[m.type] || m.type) + (m.burned ? "·烧" : "");
      grp.appendChild(lbl);
      const cnt = isBean ? 4 : 3;
      for (let i = 0; i < cnt; i++) {
        grp.appendChild(makeTileEl(m.tile, "tile-meld", { wuguEnabled: wuguOn }));
      }
      meldsEl.appendChild(grp);
    });

    // 牌河 (若刚打出的牌正处于 claim_discard 悬空响应期, 也立即显示在该家牌河末尾!)
    const rivEl = document.getElementById(`river-${p}`);
    rivEl.innerHTML = "";
    const inFlightDiscard =
      st.phase === "claim_discard" && p === st.last_discard_player && st.last_discard_tile >= 0;
    const riverTiles = inFlightDiscard ? [...pData.discards, st.last_discard_tile] : pData.discards;
    riverTiles.forEach((dt, idx) => {
      const isNewest = idx === riverTiles.length - 1;
      const isLast = p === st.last_discard_player && dt === st.last_discard_tile && isNewest;
      const shouldDrop = isNewest && p === dropPlayer;
      rivEl.appendChild(
        makeTileEl(dt, "tile-river", { wuguEnabled: wuguOn, lastDiscard: isLast, dropIn: shouldDrop })
      );
    });

    // 手牌
    const handEl = document.getElementById(`hand-${p}`);
    handEl.innerHTML = "";
    if (p === 0) {
      const counts = pData.hand || [];
      const canDiscard =
        !state.spectator &&
        !state.busy &&
        st.phase === "self_turn" &&
        st.active_players.includes(0) &&
        resp.next_ai_player === null;
      const legalDiscards = new Set(
        (st.legal_actions || []).filter((a) => a.kind === "discard").map((a) => a.tile)
      );
      // 拆出最后摸到的那张放到最右侧显示经典摸牌间距
      let drawnTile = st.last_drawn_tile;
      let drawnReserved = false;
      const flatTiles = [];
      for (let t = 0; t < 27; t++) {
        for (let k = 0; k < counts[t]; k++) {
          if (!drawnReserved && t === drawnTile && st.current_player === 0 && st.phase === "self_turn") {
            drawnReserved = true;
          } else {
            flatTiles.push(t);
          }
        }
      }
      if (drawnReserved) flatTiles.push(drawnTile);

      let highlightedBest = false;
      flatTiles.forEach((t, idx) => {
        const isDrawnSlot = drawnReserved && idx === flatTiles.length - 1;
        const isBest = !highlightedBest && t === bestDiscardTile && canDiscard;
        if (isBest) highlightedBest = true;
        const clickable = canDiscard && legalDiscards.has(t);
        const tileNode = makeTileEl(t, "tile-hand", {
          wuguEnabled: wuguOn,
          drawnGap: isDrawnSlot,
          drawIn: isDrawnSlot && drawHuman,
          aiBest: isBest,
          danger: tileDanger ? tileDanger[t] : undefined,
          showDanger: !!(tileDanger && canDiscard),
          title: clickable ? `点击打出 ${tileCn(t)}` : tileCn(t),
          onClick: clickable ? (ev) => submitHumanAction("discard", t, ev.currentTarget) : null,
        });
        if (!clickable && canDiscard) tileNode.style.opacity = "0.55";
        handEl.appendChild(tileNode);
      });

      // 显示我方当前听牌提示
      const waitsPill = document.getElementById("myWaitsPill");
      if (pData.waits && pData.waits.length > 0) {
        waitsPill.textContent = `已听牌: ${pData.waits.map(tileCn).join(" / ")}`;
      } else {
        waitsPill.textContent = "";
      }
    } else {
      const shEl = document.getElementById(`shanten-${p}`);
      const thEl = document.getElementById(`thought-${p}`);
      if (pData.hand) {
        // 透视明牌 / 观战 / 终局明牌
        for (let t = 0; t < 27; t++) {
          for (let k = 0; k < pData.hand[t]; k++) {
            handEl.appendChild(makeTileEl(t, "tile-opp", { wuguEnabled: wuguOn }));
          }
        }
        if (shEl) {
          if (pData.waits && pData.waits.length > 0) {
            shEl.textContent = `听: ${pData.waits.map(tileCn).join("/")}`;
            shEl.className = "ai-shanten-pill tenpai";
          } else if (typeof pData.shanten === "number") {
            shEl.textContent = pData.shanten <= 0 ? "和/听" : `${pData.shanten}向听`;
            shEl.className = "ai-shanten-pill";
          } else {
            shEl.textContent = "";
          }
        }
        const audit = state.aiLastAudit ? state.aiLastAudit[String(p)] : null;
        if (thEl && audit && audit.chosen) {
          const ch = audit.chosen;
          const actLabel = `${ACTION_CN[ch.action.kind] || ch.action.kind}${ch.action.kind === "pass" ? "" : " " + (ch.action.tile_cn || "")}`;
          const alt2 = audit.top4 && audit.top4[1]
            ? ` · 次选 ${ACTION_CN[audit.top4[1].action.kind] || ""}${audit.top4[1].action.tile_cn || ""}(${audit.top4[1].total_ev.toFixed(1)})`
            : "";
          thEl.innerHTML = `刚<strong>${actLabel}</strong> (EV ${ch.total_ev >= 0 ? "+" : ""}${ch.total_ev.toFixed(1)})${alt2}<div style="color:#93b5a8;margin-top:2px">${ch.reason}</div>`;
          thEl.classList.remove("hidden");
          thEl.title = "点击在右侧审查面板定位该 AI 的全部弃牌记录";
          thEl.onclick = () => {
            state.auditFilterSeat = String(p);
            syncAuditFilterButtons();
            renderAiAuditPanel(state.aiAuditHistory, wuguOn);
            document.getElementById("aiAuditCard")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
          };
        } else if (thEl) {
          thEl.classList.add("hidden");
        }
      } else {
        if (shEl) shEl.textContent = "";
        if (thEl) thEl.classList.add("hidden");
        const n = pData.hand_count || 0;
        for (let i = 0; i < n; i++) {
          const bk = document.createElement("span");
          bk.className = `tile-back ${p === 1 || p === 3 ? "sm" : ""}`;
          handEl.appendChild(bk);
        }
      }
    }
  }

  // 渲染特殊操作按钮条 (自摸 / 荣和 / 报听 / 碰 / 点豆 / 闷豆 / 爬坡豆 / 过)
  renderActionBar(st);

  // 渲染右侧参谋、AI 弃牌透视审查与战报
  renderAdvisorPanel(showXray ? state.advisor : null);
  const auditCard = document.getElementById("aiAuditCard");
  if (auditCard) {
    if (revealActive) {
      auditCard.classList.remove("hidden");
      renderAiAuditPanel(state.aiAuditHistory, wuguOn);
    } else {
      auditCard.classList.add("hidden");
    }
  }
  renderEventLog(resp.recent_events || []);

  // 音效
  if (!skipSound) {
    if (st.phase === "finished") {
      playTone("win");
    } else if (!isFreshRound && resp.new_events?.some((e) => e.highlight)) {
      playTone("meld");
    }
  }
  if (st.phase === "finished") {
    setThinkingSeat(-1);
    stopSpectatorLoop();
    showSettlementModal(st.settlement, st);
  }
}

function renderActionBar(st) {
  const bar = document.getElementById("actionBar");
  bar.innerHTML = "";
  if (
    state.spectator ||
    state.busy ||
    st.phase === "finished" ||
    !st.active_players.includes(0) ||
    (state.lastResp && state.lastResp.next_ai_player !== null && state.lastResp.next_ai_player !== undefined)
  ) {
    return;
  }

  const specials = (st.legal_actions || []).filter((a) => a.kind !== "discard");
  if (!specials.length) return;

  specials.forEach((a) => {
    const btn = document.createElement("button");
    let cls = "act-pass";
    if (a.kind === "zimo" || a.kind === "ron") cls = "act-hu";
    else if (a.kind === "mendou" || a.kind === "papodou" || a.kind === "diandou") cls = "act-bean";
    else if (a.kind === "pong") cls = "act-pong";
    else if (a.kind === "baoting") cls = "act-bt";

    btn.className = `act-btn ${cls}`;
    const tStr = a.kind === "pass" ? "" : ` ${a.tile_cn || tileCn(a.tile)}`;
    btn.textContent = `${ACTION_CN[a.kind] || a.kind}${tStr}`;
    btn.addEventListener("click", () => submitHumanAction(a.kind, a.tile));
    bar.appendChild(btn);
  });
}

function renderAdvisorPanel(advisor) {
  const hud = document.getElementById("neuralHud");
  const list = document.getElementById("advisorList");
  if (!advisor || !advisor.actions?.length) {
    hud.classList.add("hidden");
    list.innerHTML = `<div class="muted-tip">${
      state.spectator
        ? "当前为 4 AI 互搏观战模式，正在高速推演对局。"
        : "等待你的回合或开启「实时AI参谋透视」查看五层融合决策分析。"
    }</div>`;
    return;
  }

  if (advisor.neural_aux) {
    hud.classList.remove("hidden");
    const nv = advisor.neural_value ?? 0;
    hud.innerHTML = `
      <div class="hud-box"><div class="hud-lbl">神经估值</div><div class="hud-val">${nv >= 0 ? "+" : ""}${nv.toFixed(1)}分</div></div>
      <div class="hud-box"><div class="hud-lbl">预测和牌</div><div class="hud-val">${Math.round(advisor.neural_aux.p_win * 100)}%</div></div>
      <div class="hud-box"><div class="hud-lbl">预测听牌</div><div class="hud-val">${Math.round(advisor.neural_aux.p_tenpai * 100)}%</div></div>
      <div class="hud-box"><div class="hud-lbl">放炮预警</div><div class="hud-val" style="color:${advisor.neural_aux.p_dealin > 0.15 ? "#f87171" : "#5eead4"}">${Math.round(advisor.neural_aux.p_dealin * 100)}%</div></div>
    `;
  } else {
    hud.classList.add("hidden");
  }

  list.innerHTML = "";
  const topN = advisor.actions.slice(0, 6);
  topN.forEach((ev, idx) => {
    const item = document.createElement("div");
    item.className = `adv-item ${idx === 0 ? "rank-1" : ""}`;
    const a = ev.action;
    const label = `${idx === 0 ? "★ " : `#${idx + 1} `}${ACTION_CN[a.kind] || a.kind} ${a.kind === "pass" ? "" : (a.tile_cn || "")}`;
    const pimcTag = ev.rollout_ev !== null && ev.rollout_ev !== undefined
      ? `<span class="metric-chip pimc">PIMC ${ev.rollout_ev >= 0 ? "+" : ""}${ev.rollout_ev.toFixed(1)}</span>`
      : "";
    const nnTag = ev.neural_score !== null && ev.neural_score !== undefined
      ? `<span class="metric-chip nn">神经 ${ev.neural_score.toFixed(0)}%</span>`
      : "";

    item.innerHTML = `
      <div class="adv-head">
        <span class="adv-action">${label}</span>
        <span class="adv-ev">EV ${ev.total_ev >= 0 ? "+" : ""}${ev.total_ev.toFixed(2)}</span>
      </div>
      <div class="adv-metrics">
        <span class="metric-chip pos">进攻 ${ev.win_ev >= 0 ? "+" : ""}${ev.win_ev.toFixed(2)}</span>
        <span class="metric-chip">鸡豆 ${ev.chicken_bean_ev >= 0 ? "+" : ""}${ev.chicken_bean_ev.toFixed(2)}</span>
        <span class="metric-chip ${ev.danger_ev < -0.5 ? "neg" : ""}">风险 ${ev.danger_ev.toFixed(2)}</span>
        ${pimcTag}${nnTag}
      </div>
      <div class="adv-reason">${ev.reason}</div>
    `;
    item.title = "点击直接执行该推荐动作";
    item.addEventListener("click", () => submitHumanAction(a.kind, a.tile));
    list.appendChild(item);
  });
}

function syncAuditFilterButtons() {
  document.querySelectorAll("#auditFilter .chip-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.seat === state.auditFilterSeat);
  });
}

function renderAiAuditPanel(history, wuguOn) {
  const listEl = document.getElementById("aiAuditList");
  if (!listEl) return;
  const rows = (history || []).filter((item) => {
    if (state.auditFilterSeat === "all") return true;
    return String(item.player) === state.auditFilterSeat;
  });
  if (!rows.length) {
    listEl.innerHTML = `<div class="muted-tip">暂无该方位的 AI 弃牌记录，继续对局后将实时展示其每步弃牌前手牌与 EV 决策拆解。</div>`;
    return;
  }

  listEl.innerHTML = "";
  [...rows].reverse().slice(0, 12).forEach((item) => {
    const card = document.createElement("div");
    card.className = "audit-card";
    const ch = item.chosen;
    const act = ch.action;
    const actStr = `${ACTION_CN[act.kind] || act.kind}${act.kind === "pass" ? "" : " " + (act.tile_cn || "")}`;
    const phaseNote = item.phase === "claim_discard" ? `响应 ${tileCn(item.last_discard_tile)}` : "出牌决策";

    card.innerHTML = `
      <div class="audit-head">
        <span class="audit-who">第${item.turn_number}巡 · ${SEAT_NAMES[item.player]} <span style="font-weight:400;color:#93b5a8">(${phaseNote} · 余${item.wall_remaining})</span></span>
        <span class="audit-chosen-tag">${actStr}</span>
      </div>
    `;

    // 渲染 AI 决策前的完整手牌 (高亮标出被它打掉的那 1 张牌!)
    const handRow = document.createElement("div");
    handRow.className = "audit-hand-row";
    let markedDiscard = false;
    const hCounts = item.hand_before || [];
    for (let t = 0; t < 27; t++) {
      for (let k = 0; k < (hCounts[t] || 0); k++) {
        const isDisc = !markedDiscard && (act.kind === "discard" || act.kind === "baoting") && t === act.tile;
        if (isDisc) markedDiscard = true;
        handRow.appendChild(makeTileEl(t, "tile-audit", { wuguEnabled: wuguOn, auditDiscarded: isDisc }));
      }
    }
    if (item.melds_before && item.melds_before.length) {
      const mSpan = document.createElement("span");
      mSpan.style.cssText = "font-size:10px;color:#e6b85c;margin-left:4px;";
      mSpan.textContent = item.melds_before.map((m) => `[${MELD_CN[m.type] || m.type}${m.tile_cn}]`).join(" ");
      handRow.appendChild(mSpan);
    }
    card.appendChild(handRow);

    // 渲染 AI 内部排名前 3 的候选动作对比
    const candsEl = document.createElement("div");
    candsEl.className = "audit-cands";
    (item.top4 || []).slice(0, 3).forEach((ev, idx) => {
      const ea = ev.action;
      const eStr = `${idx === 0 ? "★" : "#" + (idx + 1)} ${ACTION_CN[ea.kind] || ea.kind}${ea.kind === "pass" ? "" : " " + (ea.tile_cn || "")}`;
      const pimcTxt = ev.rollout_ev !== null && ev.rollout_ev !== undefined ? ` · PIMC ${ev.rollout_ev >= 0 ? "+" : ""}${ev.rollout_ev.toFixed(1)}` : "";
      const line = document.createElement("div");
      line.className = `audit-cand-line ${idx === 0 ? "is-picked" : ""}`;
      line.innerHTML = `<span>${eStr} <span style="color:#93b5a8;font-weight:400">(${ev.reason})</span></span><span style="white-space:nowrap">EV ${ev.total_ev >= 0 ? "+" : ""}${ev.total_ev.toFixed(2)}${pimcTxt}</span>`;
      candsEl.appendChild(line);
    });
    card.appendChild(candsEl);
    listEl.appendChild(card);
  });
}

function renderEventLog(events) {
  const el = document.getElementById("eventLog");
  el.innerHTML = "";
  [...events].reverse().forEach((e) => {
    const div = document.createElement("div");
    div.className = `ev-line ${e.highlight ? "hl" : ""}`;
    div.textContent = e.text;
    el.appendChild(div);
  });
}

// ---------------- 非阻塞异步参谋 + 顺序 AI 队列 ----------------
async function fetchAdvisorAsync(sessionId, deep = false, worlds = 20) {
  if (!sessionId || state.spectator || !document.getElementById("chkAdvisor").checked) return;
  const seq = ++state.advisorSeq;
  const listEl = document.getElementById("advisorList");
  if (listEl) {
    listEl.innerHTML = `<div class="advisor-loading"><span class="mini-spinner"></span> 贵阳神算推演中（解析EV + 神经网 + PIMC前瞻）…</div>`;
  }
  try {
    const resp = await apiPost("/api/game/advisor", {
      session_id: sessionId,
      deep,
      worlds,
    });
    if (seq !== state.advisorSeq || sessionId !== state.sessionId) return;
    if (resp.advisor && state.lastResp && state.gameState && state.gameState.phase !== "finished") {
      state.advisor = resp.advisor;
      const merged = { ...state.lastResp, advisor: resp.advisor, new_events: [] };
      renderGameResponse(merged, { isFreshRound: true, skipSound: true });
    }
  } catch (e) {
    if (seq === state.advisorSeq && listEl) {
      listEl.innerHTML = `<div class="muted-tip">参谋暂不可用: ${e.message}</div>`;
    }
  }
}

async function driveAiQueue(initialResp, loopId) {
  let curResp = initialResp;
  try {
    while (
      loopId === state.aiLoopId &&
      curResp &&
      curResp.state &&
      curResp.state.phase !== "finished" &&
      curResp.next_ai_player !== null &&
      curResp.next_ai_player !== undefined
    ) {
      const aiSeat = curResp.next_ai_player;
      setThinkingSeat(aiSeat);
      const t0 = performance.now();

      const nextResp = await apiPost("/api/game/ai_step", {
        session_id: state.sessionId,
        reveal_ai: document.getElementById("chkRevealAI").checked,
      });
      if (loopId !== state.aiLoopId) return;

      const elapsed = performance.now() - t0;
      setThinkingSeat(-1);

      const evs = nextResp.new_events || [];
      let dropPlayer = -1;
      let hasHl = false;
      evs.forEach((ev) => {
        if (ev.highlight) hasHl = true;
        if (ev.kind === "discard" || ev.kind === "baoting") {
          dropPlayer = ev.player;
        }
        const shortTxt =
          ev.kind === "discard"
            ? `打出 ${ev.tile_cn}`
            : `${ACTION_CN[ev.kind] || ev.kind}${ev.tile_cn ? " " + ev.tile_cn : ""}${ev.text.includes("冲锋") ? " · 冲锋鸡!" : ""}`;
        showSeatCallout(ev.player, shortTxt, !!ev.highlight);
      });

      if (nextResp.state.phase === "finished") {
        playTone("win");
      } else if (hasHl) {
        playTone("meld");
      } else if (evs.length > 0) {
        playTone("click");
      }
      if (evs.length > 0) {
        playEventVoices(evs);
      }

      const backToHuman =
        !state.spectator &&
        nextResp.state.phase !== "finished" &&
        nextResp.next_ai_player === null &&
        nextResp.state.active_players.includes(0);

      // 若已轮回真人回合, 先把 busy 放开以便立即渲染可点击手牌与摸牌动画
      if (backToHuman) {
        state.busy = false;
      }

      renderGameResponse(nextResp, {
        dropPlayer,
        drawHuman: backToHuman && nextResp.state.phase === "self_turn",
        skipSound: true,
      });

      curResp = nextResp;

      // 若后续仍有其他 AI 行动, 保持清晰的顺时针视觉与报牌语音节奏
      if (
        curResp.state.phase !== "finished" &&
        curResp.next_ai_player !== null &&
        curResp.next_ai_player !== undefined
      ) {
        if (evs.length > 0) {
          const voiceOn = state.soundOn && state.voiceMode !== "sfx";
          const minVisualPause = hasHl ? (voiceOn ? 560 : 380) : (voiceOn ? 340 : 210);
          const targetTotal = hasHl ? (voiceOn ? 760 : 580) : (voiceOn ? 500 : 380);
          const waitMs = Math.max(minVisualPause, targetTotal - elapsed);
          await sleep(waitMs);
          if (loopId !== state.aiLoopId) return;
        }
      }
    }
  } catch (e) {
    setThinkingSeat(-1);
    if (loopId === state.aiLoopId) {
      alert(e.message);
    }
  } finally {
    if (loopId === state.aiLoopId) {
      setThinkingSeat(-1);
      const wasBusy = state.busy;
      state.busy = false;
      if (curResp && curResp.state && curResp.state.phase !== "finished") {
        if (wasBusy) {
          renderGameResponse(curResp, { isFreshRound: true, skipSound: true });
        }
        if (
          !state.spectator &&
          curResp.state.active_players.includes(0) &&
          curResp.next_ai_player === null &&
          document.getElementById("chkAdvisor").checked
        ) {
          fetchAdvisorAsync(state.sessionId, false, 20);
        }
      }
    }
  }
}

// ---------------- 对战交互动作 ----------------
async function startNewGame(spectator = false, keepSession = false) {
  stopSpectatorLoop();
  stopActiveVoices();
  const loopId = ++state.aiLoopId;
  state.advisorSeq++;
  setThinkingSeat(-1);
  state.spectator = spectator;
  state.advisor = null;
  document.getElementById("settlementModal").classList.add("hidden");
  try {
    state.busy = true;
    const payload = {
      opp_ai: document.getElementById("playOppAI").value,
      preset: document.getElementById("playPreset").value,
      rules: getRulesOverrides(),
      show_advisor: false,
      advance_ai: false,
      reveal_ai: document.getElementById("chkRevealAI").checked,
      spectator,
      session_id: keepSession ? state.sessionId : undefined,
    };
    const resp = await apiPost("/api/game/new", payload);
    if (loopId !== state.aiLoopId) return;
    playTone("click");

    const humanImmediate =
      !spectator && resp.next_ai_player === null && resp.state.active_players.includes(0);
    if (humanImmediate) {
      state.busy = false;
    }
    renderGameResponse(resp, { isFreshRound: true, drawHuman: humanImmediate, skipSound: true });

    if (spectator) {
      state.busy = false;
      startSpectatorLoop();
    } else if (resp.next_ai_player !== null && resp.next_ai_player !== undefined) {
      await sleep(220);
      await driveAiQueue(resp, loopId);
    } else if (humanImmediate && document.getElementById("chkAdvisor").checked) {
      fetchAdvisorAsync(resp.session_id, false, 20);
    }
  } catch (e) {
    state.busy = false;
    alert(e.message);
  }
}

async function submitHumanAction(kind, tile, clickedTileEl = null) {
  if (state.busy || !state.sessionId || state.spectator) return;
  const loopId = ++state.aiLoopId;
  state.advisorSeq++;
  state.advisor = null;
  state.busy = true;

  try {
    // 1. 立即播放玩家弃牌出手动画与清脆音效 (零卡顿!)
    playTone(kind === "discard" ? "click" : "meld");
    if (clickedTileEl && kind === "discard") {
      clickedTileEl.classList.add("tile-throwing");
    }
    if (kind !== "pass") {
      const txt = kind === "discard" ? `打出 ${tileCn(tile)}` : `${ACTION_CN[kind] || kind}${tile >= 0 ? " " + tileCn(tile) : ""}`;
      showSeatCallout(0, txt, kind !== "discard");
    }

    // 2. 毫秒级提交玩家本人动作 (advance_ai: false 绝不阻塞等待AI!)
    const [resp] = await Promise.all([
      apiPost("/api/game/action", {
        session_id: state.sessionId,
        kind,
        tile,
        advance_ai: false,
        show_advisor: false,
        reveal_ai: document.getElementById("chkRevealAI").checked,
      }),
      clickedTileEl && kind === "discard" ? sleep(120) : Promise.resolve(),
    ]);
    if (loopId !== state.aiLoopId) return;

    // 3. 立即播放玩家动作精准语音并动画落入牌河!
    if (resp.new_events && resp.new_events.length) {
      playEventVoices(resp.new_events);
    }
    const isDiscard = kind === "discard" || kind === "baoting";
    const stillHuman =
      resp.state.phase !== "finished" &&
      resp.next_ai_player === null &&
      resp.state.active_players.includes(0);
    if (stillHuman) {
      state.busy = false;
    }
    renderGameResponse(resp, {
      dropPlayer: isDiscard ? 0 : -1,
      drawHuman: stillHuman && resp.state.phase === "self_turn",
      skipSound: true,
    });

    if (resp.state.phase === "finished") {
      state.busy = false;
      return;
    }

    // 4. 若轮到 AI, 稍微停顿 140ms 让玩家看清自己的牌落河, 再顺时针逐家思考出牌!
    if (resp.next_ai_player !== null && resp.next_ai_player !== undefined) {
      await sleep(140);
      await driveAiQueue(resp, loopId);
    } else if (stillHuman && document.getElementById("chkAdvisor").checked) {
      fetchAdvisorAsync(state.sessionId, false, 20);
    }
  } catch (e) {
    state.busy = false;
    setThinkingSeat(-1);
    alert(e.message);
  }
}

async function toggleRevealAI() {
  const checked = document.getElementById("chkRevealAI").checked;
  state.revealAI = checked;
  if (!state.sessionId) return;
  try {
    const resp = await apiPost("/api/game/reveal", {
      session_id: state.sessionId,
      reveal_ai: checked,
    });
    resp.advisor = state.advisor;
    renderGameResponse(resp, { isFreshRound: true, skipSound: true });
  } catch (e) {
    alert(e.message);
  }
}

async function triggerAiStep() {
  if (state.busy || !state.sessionId) return;
  const loopId = ++state.aiLoopId;
  state.advisorSeq++;
  try {
    state.busy = true;
    const isSpectating = state.spectator;
    if (isSpectating && state.lastResp?.next_ai_player !== null && state.lastResp?.next_ai_player !== undefined) {
      setThinkingSeat(state.lastResp.next_ai_player);
    }
    const resp = await apiPost("/api/game/autoplay_step", {
      session_id: state.sessionId,
      advance_ai: false,
      show_advisor: false,
      reveal_ai: document.getElementById("chkRevealAI").checked,
    });
    if (loopId !== state.aiLoopId) return;
    setThinkingSeat(-1);

    const evs = resp.new_events || [];
    let dropPlayer = -1;
    evs.forEach((ev) => {
      if (ev.kind === "discard" || ev.kind === "baoting") dropPlayer = ev.player;
      const txt = ev.kind === "discard" ? `打出 ${ev.tile_cn}` : `${ACTION_CN[ev.kind] || ev.kind} ${ev.tile_cn || ""}`;
      showSeatCallout(ev.player, txt, !!ev.highlight);
    });
    playTone(evs.some((e) => e.highlight) ? "meld" : "click");
    if (evs.length > 0) {
      playEventVoices(evs);
    }

    const backToHuman =
      !isSpectating &&
      resp.state.phase !== "finished" &&
      resp.next_ai_player === null &&
      resp.state.active_players.includes(0);
    if (isSpectating || backToHuman || resp.state.phase === "finished") {
      state.busy = false;
    }
    renderGameResponse(resp, { dropPlayer, drawHuman: backToHuman, skipSound: true });

    if (!isSpectating && resp.state.phase !== "finished" && resp.next_ai_player !== null && resp.next_ai_player !== undefined) {
      await sleep(160);
      await driveAiQueue(resp, loopId);
    } else if (backToHuman && document.getElementById("chkAdvisor").checked) {
      fetchAdvisorAsync(state.sessionId, false, 20);
    }
  } catch (e) {
    state.busy = false;
    setThinkingSeat(-1);
    alert(e.message);
  }
}

async function triggerDeepThink() {
  if (state.busy || !state.sessionId || state.spectator) return;
  const btn = document.getElementById("btnDeepThink");
  btn.disabled = true;
  btn.textContent = "48世界推演中...";
  try {
    await fetchAdvisorAsync(state.sessionId, true, 48);
  } finally {
    btn.disabled = false;
    btn.textContent = "深度48世界";
  }
}

function startSpectatorLoop() {
  stopSpectatorLoop();
  state.spectatorTimer = setInterval(async () => {
    if (!state.spectator || state.busy || !state.gameState || state.gameState.phase === "finished") {
      if (state.gameState?.phase === "finished") stopSpectatorLoop();
      return;
    }
    await triggerAiStep();
  }, 560);
}

function stopSpectatorLoop() {
  if (state.spectatorTimer) {
    clearInterval(state.spectatorTimer);
    state.spectatorTimer = null;
  }
}

// ---------------- 终局结算弹窗 ----------------
function showSettlementModal(settle, fullState) {
  if (!settle) return;
  const modal = document.getElementById("settlementModal");
  const title = document.getElementById("settleTitle");
  title.textContent = settle.is_draw ? "黄庄查叫 · 单局结算" : "和牌捉鸡 · 单局结算";

  const ckEl = document.getElementById("settleChickens");
  if (settle.flipped_tile !== null && settle.flipped_tile !== undefined) {
    ckEl.innerHTML = `
      <strong>翻牌:</strong> <span class="badge badge-dealer">${settle.flipped_tile_cn}</span>
      <strong>本局鸡牌:</strong> ${settle.chicken_tiles_cn.map((c) => `<span class="badge badge-chicken">${c}</span>`).join(" ")}
      ${settle.gold_yaoji ? '<span class="badge" style="background:#f59e0b;color:#111">★ 金幺鸡 (×2倍!)</span>' : ""}
      ${settle.gold_wugu ? '<span class="badge badge-bean">★ 金乌骨鸡 (×2倍!)</span>' : ""}
    `;
  } else {
    ckEl.innerHTML = `<strong>黄庄无翻牌</strong> · 已叫牌: ${settle.tenpai_players.map((p) => SEAT_NAMES[p]).join("、") || "无"} · 烧鸡烧豆: ${settle.burned_players.map((p) => SEAT_NAMES[p]).join("、") || "无"}`;
  }

  const plEl = document.getElementById("settlePlayers");
  plEl.innerHTML = "";
  const wuguOn = !!fullState.rules?.enable_wugu_chicken;
  for (let p = 0; p < 4; p++) {
    const pData = fullState.players[p];
    const delta = settle.deltas[p];
    const isWin = settle.winners.includes(p);
    const isBurned = settle.burned_players.includes(p);
    const row = document.createElement("div");
    row.className = `sp-row ${isWin ? "winner" : ""}`;
    row.innerHTML = `
      <div class="sp-top">
        <div>
          <strong>${SEAT_NAMES[p]}</strong>
          ${isWin ? '<span class="badge badge-dealer">和牌</span>' : ""}
          ${!isWin && !isBurned ? '<span class="badge badge-bean">已听牌(保鸡豆)</span>' : ""}
          ${isBurned ? '<span class="badge" style="background:#475569;color:#e2e8f0">未叫(烧鸡烧豆)</span>' : ""}
        </div>
        <span class="sp-delta ${delta >= 0 ? "pos" : "neg"}">${delta >= 0 ? "+" : ""}${delta}</span>
      </div>
      <div class="sp-tiles" id="sp-tiles-${p}"></div>
    `;
    plEl.appendChild(row);
    const tilesBox = row.querySelector(`#sp-tiles-${p}`);
    if (pData.hand) {
      for (let t = 0; t < 27; t++) {
        for (let k = 0; k < pData.hand[t]; k++) {
          tilesBox.appendChild(makeTileEl(t, "tile-river", { wuguEnabled: wuguOn }));
        }
      }
    }
    pData.melds.forEach((m) => {
      const sep = document.createElement("span");
      sep.style.margin = "0 4px";
      sep.style.fontSize = "11px";
      sep.style.color = "#e6b85c";
      sep.textContent = `[${MELD_CN[m.type]} ${m.tile_cn}${m.burned ? "·烧" : ""}]`;
      tilesBox.appendChild(sep);
    });
  }

  const led = document.getElementById("settleLedger");
  if (settle.transfers.length) {
    led.innerHTML = settle.transfers
      .map((tr) => `<div>• <strong>[${tr.label}]</strong> ${SEAT_NAMES[tr.from]} 支付给 ${SEAT_NAMES[tr.to]} <strong style="color:#ffd982">${tr.points}</strong> 分</div>`)
      .join("");
  } else {
    led.innerHTML = `<div class="muted-tip">本局无得分往来。</div>`;
  }

  const dupBox = document.getElementById("settleDuplicateBox");
  if (dupBox) {
    dupBox.classList.add("hidden");
    dupBox.innerHTML = "";
  }
  const dupBtn = document.getElementById("btnDupCompare");
  if (dupBtn) {
    dupBtn.classList.toggle("hidden", state.spectator);
    dupBtn.disabled = false;
    dupBtn.textContent = "⚔️ 让 Lv6 棋神打这副完全相同的牌";
  }

  modal.classList.remove("hidden");
  playSettlementVoices(settle);
}

async function runDuplicateCompare() {
  if (!state.sessionId) return;
  const btn = document.getElementById("btnDupCompare");
  const box = document.getElementById("settleDuplicateBox");
  btn.disabled = true;
  btn.textContent = "Lv6 棋神正在同墙重打中...";
  try {
    const data = await apiPost("/api/game/duplicate_replay", {
      session_id: state.sessionId,
      ai_key: "lv6",
    });
    const cur = data.current;
    const cum = data.cumulative;
    const fmt = (v) => (v >= 0 ? `+${v}` : `${v}`);
    const diffCol = cur.diff > 0 ? "#4ade80" : (cur.diff < 0 ? "#f87171" : "#fde68a");
    const cumCol = cum.net_diff > 0 ? "#4ade80" : (cum.net_diff < 0 ? "#f87171" : "#fde68a");
    box.innerHTML = `
      <div style="font-weight:800;color:#5eead4;margin-bottom:4px">⚔️ 人机同墙复式对比（完全相同的108张牌墙与三家对手）</div>
      <div class="dup-grid">
        <div class="dup-cell"><div class="d-lbl">你的得分</div><div class="d-val" style="color:${cur.human_delta>=0?"#4ade80":"#f87171"}">${fmt(cur.human_delta)}</div><div class="d-lbl">${cur.human_won?"和牌":(cur.human_tenpai?"听牌":"未叫")}</div></div>
        <div class="dup-cell"><div class="d-lbl">${cur.ai_name} 得分</div><div class="d-val" style="color:${cur.ai_delta>=0?"#4ade80":"#f87171"}">${fmt(cur.ai_delta)}</div><div class="d-lbl">${cur.ai_won?"和牌":(cur.ai_tenpai?"听牌":"未叫")}</div></div>
        <div class="dup-cell"><div class="d-lbl">本副净胜差 (你-AI)</div><div class="d-val" style="color:${diffCol}">${fmt(cur.diff)}</div><div class="d-lbl">累计${cum.rounds}副: <strong style="color:${cumCol}">${fmt(cum.net_diff)}</strong> (均${fmt(cum.avg_diff)})</div></div>
      </div>
      <div class="muted-tip">• 你的结果: ${cur.human_summary || "—"}<br/>• ${cur.ai_name} 同牌结果: ${cur.ai_summary || "—"}</div>
    `;
    box.classList.remove("hidden");
    btn.textContent = "✅ 已完成同墙复式对比";
  } catch (e) {
    alert(e.message);
    btn.disabled = false;
    btn.textContent = "⚔️ 让 Lv6 棋神打这副完全相同的牌";
  }
}

// ---------------- MODE 2: 牌局参谋 ----------------
const SOLVER_SCENARIOS = {
  chongfeng: {
    hand: "1s456s234p789m55p88m",
    my_melds: "",
    incoming: "",
    seen: "",
    wall: 54,
    cf: "-1",
    opp1: [0, 0, false],
    opp2: [0, 0, false],
    opp3: [0, 0, false],
    wugu: false,
  },
  nobean: {
    hand: "223344m55p66p77s8s9s",
    my_melds: "",
    incoming: "",
    seen: "1m9m1p9p",
    wall: 38,
    cf: "1",
    opp1: [1, 0, false],
    opp2: [0, 0, false],
    opp3: [0, 1, false],
    wugu: false,
  },
  papodou: {
    hand: "5m123p456p789s2s",
    my_melds: "pong:5m",
    incoming: "",
    seen: "19m28p37s46m19p",
    wall: 18,
    cf: "0",
    opp1: [1, 1, true],
    opp2: [0, 2, false],
    opp3: [0, 0, false],
    wugu: false,
  },
  endgame: {
    hand: "123m456p78s222s6p9m9p",
    my_melds: "",
    incoming: "",
    seen: "1s19m19p28m37p46s258m369p",
    wall: 10,
    cf: "0",
    opp1: [1, 1, false],
    opp2: [1, 0, false],
    opp3: [0, 2, false],
    wugu: false,
  },
};

function initSolverPicker() {
  const picker = document.getElementById("solverPicker");
  picker.innerHTML = "";
  for (let s = 0; s < 3; s++) {
    const row = document.createElement("div");
    row.className = "picker-row";
    const lbl = document.createElement("span");
    lbl.className = "picker-suit-lbl";
    lbl.textContent = SUIT_CN[s];
    row.appendChild(lbl);
    for (let r = 0; r < 9; r++) {
      const t = s * 9 + r;
      const el = makeTileEl(t, "picker-tile", {
        wuguEnabled: true,
        title: `点击添加 ${tileCn(t)}`,
        onClick: () => {
          const inp = document.getElementById("solverHandText");
          inp.value = (inp.value.trim() ? inp.value.trim() + " " : "") + tileCode(t);
          playTone("click");
        },
      });
      row.appendChild(el);
    }
    picker.appendChild(row);
  }
}

function parseMeldsStr(str) {
  if (!str || !str.trim()) return [];
  return str.split(/[,，]/).map((item) => item.trim()).filter(Boolean).map((item) => {
    const [typ, tile] = item.split(":");
    return { type: (typ || "pong").trim(), tile: (tile || "").trim() };
  });
}

async function runManualSolver() {
  const btn = document.getElementById("btnSolveNow");
  const sumEl = document.getElementById("solverSummary");
  const resEl = document.getElementById("solverResults");
  btn.disabled = true;
  btn.textContent = "神算推演中...";
  resEl.innerHTML = "";
  try {
    const payload = {
      hand: document.getElementById("solverHandText").value,
      my_melds: parseMeldsStr(document.getElementById("solverMyMelds").value),
      incoming_tile: document.getElementById("solverIncoming").value.trim(),
      seen_tiles: document.getElementById("solverSeen").value.trim(),
      wall_remaining: Number(document.getElementById("solverWall").value),
      chongfeng_yaoji_owner: Number(document.getElementById("solverChongfeng").value),
      rollout_worlds: Number(document.getElementById("solverWorlds").value),
      can_baoting: document.getElementById("solverCanBt").checked,
      rules: { enable_wugu_chicken: document.getElementById("solverWugu").checked },
      opponents: [1, 2, 3].map((i) => ({
        beans: Number(document.getElementById(`sOpp${i}Beans`).value),
        pongs: Number(document.getElementById(`sOpp${i}Pongs`).value),
        baoting: document.getElementById(`sOpp${i}Bt`).checked,
      })),
    };
    const data = await apiPost("/api/advisor/solve", payload);
    const an = data.analysis;
    const nnTxt = an.neural_aux
      ? ` | 神经预测: 净分 ${(an.neural_value >= 0 ? "+" : "") + an.neural_value} · 和牌 ${Math.round(an.neural_aux.p_win * 100)}% · 听牌 ${Math.round(an.neural_aux.p_tenpai * 100)}%`
      : "";
    sumEl.innerHTML = `当前向听: <strong style="color:#ffd982">${data.shanten <= 0 ? "已听/和" : data.shanten + "向听"}</strong>${
      data.waits_cn?.length ? ` | 听牌: <strong>${data.waits_cn.join(" / ")}</strong>` : ""
    }${an.pimc_triggered ? ` | 已执行 ${an.pimc_worlds} 组配对贝叶斯蒙特卡洛前瞻` : ""}${nnTxt}`;

    an.actions.slice(0, 8).forEach((ev, idx) => {
      const a = ev.action;
      const div = document.createElement("div");
      div.className = `adv-item ${idx === 0 ? "rank-1" : ""}`;
      div.innerHTML = `
        <div class="adv-head">
          <span class="adv-action">${idx === 0 ? "★ 最优推荐: " : `#${idx + 1} `}${ACTION_CN[a.kind] || a.kind} ${a.kind === "pass" ? "" : a.tile_cn}</span>
          <span class="adv-ev">总 EV ${ev.total_ev >= 0 ? "+" : ""}${ev.total_ev.toFixed(2)}</span>
        </div>
        <div class="adv-metrics">
          <span class="metric-chip pos">进攻/查叫 ${ev.win_ev >= 0 ? "+" : ""}${ev.win_ev.toFixed(2)}</span>
          <span class="metric-chip">鸡豆净值 ${ev.chicken_bean_ev >= 0 ? "+" : ""}${ev.chicken_bean_ev.toFixed(2)}</span>
          <span class="metric-chip ${ev.danger_ev < -0.5 ? "neg" : ""}">放炮/抢杠风险 ${ev.danger_ev.toFixed(2)}</span>
          ${ev.rollout_ev !== null ? `<span class="metric-chip pimc">PIMC前瞻 ${ev.rollout_ev >= 0 ? "+" : ""}${ev.rollout_ev.toFixed(2)}分</span>` : ""}
          ${ev.neural_score !== null ? `<span class="metric-chip nn">神经先验 ${ev.neural_score.toFixed(1)}%</span>` : ""}
        </div>
        <div class="adv-reason">${ev.reason}</div>
      `;
      resEl.appendChild(div);
    });
  } catch (e) {
    sumEl.innerHTML = `<span style="color:#f87171">错误: ${e.message}</span>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ 立即神算最优解";
  }
}

// ---------------- MODE 3: 复盘分析 ----------------
async function loadReplayReport() {
  const sumEl = document.getElementById("replaySummary");
  const tlEl = document.getElementById("replayTimeline");
  if (!state.sessionId) {
    sumEl.innerHTML = `<div class="muted-tip">请先在「实战对战」进行一局游戏。</div>`;
    return;
  }
  sumEl.innerHTML = `<div class="muted-tip">AI 正在逐回合运行五层融合评估并检测恶手...</div>`;
  tlEl.innerHTML = "";
  try {
    const rep = await apiGet(`/api/game/replay?session_id=${encodeURIComponent(state.sessionId)}`);
    sumEl.innerHTML = `
      <div class="stat-card"><div class="st-lbl">综合精准度评分</div><div class="st-val">${rep.accuracy_score} / 100</div></div>
      <div class="stat-card"><div class="st-lbl">手均 EV 损失</div><div class="st-val">${rep.avg_ev_loss.toFixed(2)} 分</div></div>
      <div class="stat-card"><div class="st-lbl">神手次数</div><div class="st-val" style="color:#4ade80">${rep.optimal_count} / ${rep.total_decisions}</div></div>
      <div class="stat-card"><div class="st-lbl">疑手 / 恶手</div><div class="st-val" style="color:#f87171">${rep.inaccuracy_count} / ${rep.blunder_count}</div></div>
    `;
    if (!rep.steps.length) {
      tlEl.innerHTML = `<div class="muted-tip">本局暂无非唯一决策可供复盘。</div>`;
      return;
    }
    rep.steps.forEach((st) => {
      const row = document.createElement("div");
      row.className = `rep-row grade-${st.grade}`;
      const hAct = `${ACTION_CN[st.human_action.kind] || st.human_action.kind} ${st.human_action.tile_cn || ""}`;
      const bAct = `${ACTION_CN[st.best_action.kind] || st.best_action.kind} ${st.best_action.tile_cn || ""}`;
      row.innerHTML = `
        <div class="rep-top">
          <div><strong>第 ${st.turn_number} 巡</strong>（余牌 ${st.wall_remaining}）· 你的选择: <strong style="color:#fff">${hAct}</strong> (EV ${st.human_ev.toFixed(2)})</div>
          <div>
            <span class="grade-tag ${st.grade}">${st.grade}</span>
            <span style="margin-left:8px;font-size:12px;color:${st.ev_loss >= 1.0 ? "#fca5a5" : "#86efac"}">损失 -${st.ev_loss.toFixed(2)}</span>
          </div>
        </div>
        <div class="adv-reason">AI 最优解: <strong style="color:#5eead4">${bAct}</strong> (EV ${st.best_ev.toFixed(2)}) — ${st.best_reason}</div>
      `;
      tlEl.appendChild(row);
    });
  } catch (e) {
    sumEl.innerHTML = `<span style="color:#f87171">${e.message}</span>`;
  }
}

// ---------------- MODE 4: AI 天梯评测 ----------------
async function runArenaBenchmark() {
  const btn = document.getElementById("btnRunBenchmark");
  const out = document.getElementById("arenaResult");
  btn.disabled = true;
  btn.textContent = "多核并行评测中...";
  out.innerHTML = `<div class="muted-tip">正在调用多核 CPU 进行复式牌墙 4 方位轮换实战评测，请稍候（约 3~15 秒）...</div>`;
  try {
    const data = await apiPost("/api/arena/benchmark", {
      subject: document.getElementById("arenaSubject").value,
      opponent: document.getElementById("arenaOpponent").value,
      num_walls: Number(document.getElementById("arenaWalls").value),
      preset: document.getElementById("arenaPreset").value,
    });
    const s = data.stats;
    out.innerHTML = `
      <div class="bench-grid">
        <div class="stat-card"><div class="st-lbl">场均净胜分</div><div class="st-val" style="color:${s.avg_net_score >= 0 ? "#4ade80" : "#f87171"}">${s.avg_net_score >= 0 ? "+" : ""}${s.avg_net_score.toFixed(2)}</div></div>
        <div class="stat-card"><div class="st-lbl">配对 t 统计量</div><div class="st-val">${s.t_stat >= 0 ? "+" : ""}${s.t_stat.toFixed(2)}</div></div>
        <div class="stat-card"><div class="st-lbl">和牌率 (对手均值)</div><div class="st-val">${(s.win_rate * 100).toFixed(1)}% <span style="font-size:12px;color:#93b5a8">(${(s.opp_avg_win_rate * 100).toFixed(1)}%)</span></div></div>
        <div class="stat-card"><div class="st-lbl">放炮率 / 听牌率</div><div class="st-val">${(s.deal_in_rate * 100).toFixed(1)}% / ${(s.tenpai_rate * 100).toFixed(1)}%</div></div>
      </div>
      <div class="bench-pre">${data.report}</div>
    `;
  } catch (e) {
    out.innerHTML = `<span style="color:#f87171">评测失败: ${e.message}</span>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "🚀 开始多核评测";
  }
}

// ---------------- 绑定事件与启动 ----------------
function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
}

document.addEventListener("DOMContentLoaded", () => {
  initSolverPicker();
  loadSystemInfo();

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("btnSound").addEventListener("click", (e) => {
    state.soundOn = !state.soundOn;
    e.currentTarget.textContent = state.soundOn ? "🔊" : "🔇";
    if (!state.soundOn) stopActiveVoices();
  });

  const voiceSel = document.getElementById("voiceModeSelect");
  if (voiceSel) {
    voiceSel.value = state.voiceMode;
    voiceSel.addEventListener("change", (e) => {
      state.voiceMode = e.target.value;
      try { localStorage.setItem("gy_voice_mode", state.voiceMode); } catch (_) {}
      stopActiveVoices();
      state.voicePreloaded = false;
      if (state.soundOn && state.voiceMode !== "sfx") {
        // 切换语音包时立即试听一声「冲锋鸡!」
        const previewSeat = state.voiceMode === "male" ? 1 : 0;
        playVoiceSequence(previewSeat, ["ji_chongfeng"], { interrupt: true });
      }
    });
  }

  document.getElementById("btnRuleToggle").addEventListener("click", () => {
    document.getElementById("rulesDrawer").classList.toggle("hidden");
  });

  document.getElementById("playPreset").addEventListener("change", (e) => {
    applyPresetToCheckboxes(PRESETS_CACHE[e.target.value]);
  });

  document.getElementById("btnNewGame").addEventListener("click", () => startNewGame(false, false));
  document.getElementById("btnSpectate").addEventListener("click", () => startNewGame(true, false));
  document.getElementById("btnAiStep").addEventListener("click", triggerAiStep);
  document.getElementById("btnDeepThink").addEventListener("click", triggerDeepThink);

  document.getElementById("chkAdvisor").addEventListener("change", () => {
    if (state.lastResp && state.gameState) {
      const show = document.getElementById("chkAdvisor").checked;
      renderGameResponse({ ...state.lastResp, new_events: [] }, { isFreshRound: true, skipSound: true });
      if (show && !state.advisor && state.sessionId && !state.busy && state.gameState.active_players.includes(0)) {
        fetchAdvisorAsync(state.sessionId, false, 20);
      }
    }
  });

  document.getElementById("chkRevealAI").addEventListener("change", toggleRevealAI);

  document.querySelectorAll("#auditFilter .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.auditFilterSeat = btn.dataset.seat;
      syncAuditFilterButtons();
      renderAiAuditPanel(state.aiAuditHistory, !!state.gameState?.rules?.enable_wugu_chicken);
    });
  });

  document.getElementById("btnCloseSettle").addEventListener("click", () => {
    document.getElementById("settlementModal").classList.add("hidden");
  });
  document.getElementById("btnDupCompare").addEventListener("click", runDuplicateCompare);
  document.getElementById("btnNextRound").addEventListener("click", () => startNewGame(state.spectator, true));
  document.getElementById("btnGoReplay").addEventListener("click", () => {
    document.getElementById("settlementModal").classList.add("hidden");
    switchTab("replay");
    loadReplayReport();
  });

  // Solver 事件
  document.getElementById("btnSolverClear").addEventListener("click", () => {
    document.getElementById("solverHandText").value = "";
  });
  document.getElementById("btnSolveNow").addEventListener("click", runManualSolver);
  document.querySelectorAll(".chip-btn").forEach((b) => {
    b.addEventListener("click", () => {
      const sc = SOLVER_SCENARIOS[b.dataset.scenario];
      if (!sc) return;
      document.getElementById("solverHandText").value = sc.hand;
      document.getElementById("solverMyMelds").value = sc.my_melds;
      document.getElementById("solverIncoming").value = sc.incoming;
      document.getElementById("solverSeen").value = sc.seen;
      document.getElementById("solverWall").value = sc.wall;
      document.getElementById("solverChongfeng").value = sc.cf;
      document.getElementById("solverWugu").checked = sc.wugu;
      [1, 2, 3].forEach((i) => {
        const arr = sc[`opp${i}`];
        document.getElementById(`sOpp${i}Beans`).value = arr[0];
        document.getElementById(`sOpp${i}Pongs`).value = arr[1];
        document.getElementById(`sOpp${i}Bt`).checked = arr[2];
      });
      runManualSolver();
    });
  });

  // Replay & Arena
  document.getElementById("btnLoadReplay").addEventListener("click", loadReplayReport);
  document.getElementById("btnRunBenchmark").addEventListener("click", runArenaBenchmark);

  // 自动开一局让用户打开页面就能玩
  startNewGame(false, false);
});
