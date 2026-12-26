// ORIGIN-0 project page script.
// Benchmark numbers below are copied from Tables 6-10 of UniPretrainer1223.pdf.

const BENCH = {
  wod: {
    metric: "RFS (overall)", higher: true, min: 7.4, max: 8.3, digits: 2,
    columns: ["Method", "RFS Overall ↑", "RFS Spotlight ↑", "ADE 3s ↓", "ADE 5s ↓"],
    rows: [
      ["EMMA", 7.53, 6.60, 1.32, 3.02],
      ["AutoVLA", 7.56, 6.94, 1.35, 2.95],
      ["dVLM-AD", 7.63, 6.56, 1.28, 3.02],
      ["Qwen-Drive-1.0", 7.91, null, 1.19, 2.67],
      ["Poutine", 7.99, 6.89, 1.21, 2.74],
      ["RAP", 8.04, 7.20, 1.17, 2.65],
      ["NTR", 8.05, 7.12, 1.17, 2.64],
      ["DriveMA-2B", 8.06, 7.25, 1.15, 2.62],
      ["DriveMA-4B", 8.08, 7.17, 1.17, 2.67],
      ["ORIGIN-0", 8.22, 7.50, 1.11, 2.56, "ours"],
    ],
  },
  alpasim: {
    metric: "AlpaSim score (zero-shot)", higher: true, min: 0, max: 100, digits: 1,
    columns: ["Method", "Score ↑", "km/Incident ↑", "Offroad ↓", "Collision ↓", "Corridor ↓", "Progress ↑"],
    rows: [
      ["VaVAM", 31.4, "0.35", "15.2%", "16.4%", "26.6%", 68.1],
      ["Alpamayo 1", 56.0, "0.96 ± 0.05", "10.3%", "5.4%", "24.3%", 75.3],
      ["Alpamayo 1.5", 55.3, "0.94 ± 0.06", "11.3%", "5.2%", "25.4%", 76.3],
      ["TransFuser-K1", 78.4, "1.44", "5.8%", "7.0%", "3.3%", 84.6],
      ["ORIGIN-0 (Pretrain)", 80.5, "1.59", "7.0%", "4.9%", "4.1%", 87.1, "ours"],
      ["ORIGIN-0 (Post-Train)", 85.2, "2.02", "4.5%", "4.1%", "2.7%", 88.5, "ours"],
    ],
  },
  liberoplus: {
    metric: "Overall success rate (%), 10,030 perturbed tasks", higher: true, min: 0, max: 100, digits: 1,
    columns: ["Method", "Type", "Background", "Camera", "Language", "Light", "Layout", "Robot", "Noise", "Overall"],
    rows: [
      ["π0", "VLA", 81.4, 13.8, 58.8, 85.0, 68.9, 6.0, 79.0, 53.6],
      ["π0-Fast", "VLA", 73.2, 65.1, 61.0, 73.2, 68.8, 21.6, 74.4, 61.6],
      ["X-VLA", "VLA", 96.0, 23.4, 75.7, 88.2, 71.8, 89.7, 62.7, 71.4],
      ["π0.5", "VLA", 94.1, 78.4, 80.8, 96.2, 84.5, 73.6, 89.0, 84.4],
      ["Fast-WAM", "WAM", 53.7, 16.4, 68.9, 78.2, 60.7, 44.5, 37.7, 51.5],
      ["OpenWAM-α", "WAM", 87.1, 33.8, 88.0, 97.0, 77.5, 76.1, 39.8, 69.2],
      ["LingBot-VA", "WAM", 53.1, 40.9, 86.4, 82.3, 76.2, 83.0, 64.4, 69.5],
      ["ORIGIN-0", "Ours", 94.1, 78.0, 26.4, 97.4, 81.7, 73.2, 96.3, 78.1, "ours"],
    ],
    chartCol: 9,
  },
  robotwin: {
    metric: "Average success rate (%), clean + random", higher: true, min: 0, max: 100, digits: 2,
    columns: ["Method", "Type", "Size", "Clean", "Random", "Avg", "N80"],
    rows: [
      ["GalaxeaVLA", "VLA", "3B†", 62.72, 12.72, 37.72, 14],
      ["Xiaomi-Robotics-0", "VLA", "4.7B", 62.86, 18.22, 40.54, 15],
      ["ABot-M0", "VLA", "4B†", 57.40, 30.36, 43.88, 11],
      ["X-VLA", "VLA", "0.9B", 67.96, 20.95, 44.46, 24],
      ["π0.5", "VLA", "3.6B", 70.66, 46.00, 58.33, 20],
      ["GigaBrain-0.7", "VLA", "3.5B", 66.80, 67.92, 67.36, 21],
      ["FastWAM", "WAM", "6B", 77.76, 1.92, 39.84, 33],
      ["X-WAM", "WAM", "5B†", 69.98, 25.84, 47.91, 22],
      ["4D-WAM", "WAM", "5.1B†", 81.50, 41.80, 61.65, 31],
      ["WorldScape Policy 2.0", "WAM", "5B†", 84.92, 38.50, 61.71, 37],
      ["OpenWAM-α", "WAM", "6B", 89.4, 48.7, 69.0, "–"],
      ["UniWAM", "WAM", "8B", 75.12, 67.56, 71.34, 26],
      ["ViGAR", "WAM", "16B†", 82.00, 67.02, 74.51, 31],
      ["EWAM", "WAM", "5B+2B†", 82.16, 72.08, 77.12, 36],
      ["ORIGIN-0", "Ours", "1.3B", 85.04, 69.52, 77.28, 37, "ours"],
    ],
    chartCol: 5,
  },
  robodojo: {
    metric: "Overall success rate (%), 42 tasks, 3 seeds", higher: true, min: 0, max: 25, digits: 2,
    columns: ["Method", "Type", "Generalization", "Precision", "Long-Horizon", "Memory", "Open", "Overall (SR / Score)"],
    rows: [
      ["GR00T-N1.7", "VLA", "1.22 / 2.16", "0.67 / 2.54", "3.58 / 8.30", "0.89 / 1.06", "0.17 / 0.18", "1.31 / 2.85", null, 1.31],
      ["π0", "VLA", "2.56 / 3.95", "0.75 / 3.56", "2.00 / 6.19", "2.11 / 3.47", "0.25 / 0.25", "1.53 / 3.48", null, 1.53],
      ["X-VLA", "VLA", "6.78 / 10.47", "12.00 / 18.32", "9.75 / 16.53", "3.56 / 4.76", "0.50 / 0.55", "6.52 / 10.13", null, 6.52],
      ["InternVLA-A1.5", "VLA", "6.84 / 10.36", "10.17 / 15.23", "13.75 / 23.80", "3.56 / 4.93", "1.42 / 1.43", "7.14 / 11.15", null, 7.14],
      ["π0.5", "VLA", "8.17 / 13.38", "5.50 / 12.40", "14.67 / 23.54", "4.67 / 5.89", "1.67 / 1.98", "6.93 / 11.44", null, 6.93],
      ["Hy-Embodied-0.5-VLA", "VLA", "8.39 / 11.78", "8.00 / 13.81", "14.92 / 25.74", "12.11 / 13.37", "0.58 / 0.65", "8.80 / 13.07", null, 8.80],
      ["Xiaomi-Robotics-1", "VLA", "17.00 / 23.55", "18.83 / 26.69", "23.67 / 38.39", "6.56 / 7.81", "3.58 / 3.94", "13.93 / 20.07", null, 13.93],
      ["GalaxeaVLA (G0.5)", "VLA", "12.83 / 18.46", "20.42 / 28.25", "32.25 / 44.12", "7.33 / 8.61", "1.58 / 1.73", "14.88 / 20.23", null, 14.88],
      ["Meituan-Robotics-0", "VLA", "10.50 / 16.31", "11.17 / 21.24", "13.92 / 27.07", "39.22 / 39.52", "3.83 / 4.28", "15.73 / 21.68", null, 15.73],
      ["DM0.5", "VLA", "10.95 / 15.78", "16.75 / 24.82", "19.50 / 33.70", "47.44 / 47.74", "2.08 / 2.43", "19.34 / 24.90", null, 19.34],
      ["Fast-WAM", "WAM", "1.11 / 2.34", "0.00 / 1.96", "5.17 / 9.14", "3.44 / 3.55", "0.42 / 0.42", "2.03 / 3.48", null, 2.03],
      ["GigaWorld-Policy-0", "WAM", "2.89 / 5.35", "1.83 / 6.15", "8.92 / 15.51", "2.22 / 3.46", "0.50 / 0.54", "3.27 / 6.20", null, 3.27],
      ["X-WAM", "WAM", "3.33 / 7.39", "1.83 / 6.72", "9.08 / 17.47", "4.67 / 6.32", "0.25 / 0.57", "3.83 / 7.69", null, 3.83],
      ["HWM-CogWAM", "WAM", "9.28 / 12.78", "14.58 / 20.54", "18.17 / 27.35", "7.00 / 8.18", "2.67 / 2.86", "10.34 / 14.34", null, 10.34],
      ["OpenWAM-α", "WAM", "14.84 / 20.71", "9.25 / 18.45", "25.33 / 34.93", "9.11 / 10.41", "1.08 / 1.41", "11.92 / 17.18", null, 11.92],
      ["MachEmbodied-U0", "WAM", "8.78 / 16.08", "16.67 / 24.20", "22.25 / 36.66", "6.67 / 8.16", "3.17 / 3.78", "11.51 / 17.78", null, 11.51],
      ["GPT-6 Astra", "–", "30.50 / 33.36", "4.00 / 12.65", "8.25 / 21.45", "38.67 / 43.04", "31.00 / 34.36", "22.48 / 28.97", null, 22.48],
      ["ORIGIN-0", "Ours", "22.00 / 27.71", "21.67 / 26.68", "25.42 / 39.91", "48.44 / 48.73", "1.08 / 1.18", "23.72 / 28.84", "ours", 23.72],
    ],
    chartCol: 9, // hidden numeric column used only for the bar chart
    hideCols: [8, 9],
    oursFlagCol: 8,
  },
};

const make = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

const isOurs = (b, row) => row[b.oursFlagCol ?? b.columns.length] === "ours";

function fmt(v, digits) {
  return typeof v === "number" ? v.toFixed(digits) : v ?? "–";
}

// Horizontal bar chart: top-N rows by chart value, ours always included.
function renderBars(el, b) {
  const col = b.chartCol ?? 1;
  const topN = Number(el.dataset.top || 8);
  const sorted = [...b.rows].sort((r1, r2) => r2[col] - r1[col]);
  const ours = sorted.filter((r) => isOurs(b, r));
  const others = sorted.filter((r) => !isOurs(b, r)).slice(0, Math.max(0, topN - ours.length));
  const shown = [...ours, ...others].sort((r1, r2) => r2[col] - r1[col]);
  const typeCol = b.columns.indexOf("Type");

  const bars = make("div", "bars");
  shown.forEach((r) => {
    const row = make("div", "bar-row" + (isOurs(b, r) ? " ours" : ""));
    const pct = ((r[col] - b.min) / (b.max - b.min)) * 100;
    const fill = make("div", "fill" + (typeCol > 0 && r[typeCol] === "WAM" ? " wam" : ""));
    fill.style.width = Math.max(1, Math.min(100, pct)) + "%";
    const track = make("div", "track");
    track.appendChild(fill);
    row.append(make("div", "label", r[0]), track, make("div", "value", fmt(r[col], b.digits)));
    row.querySelector(".label").title = r[0];
    bars.appendChild(row);
  });
  if (b.min > 0) {
    const note = make("div", "axis-note");
    const label = make("span", null, "Axis starts at");
    label.dataset.i18n = "ui.axisFrom";
    note.append(label, ` ${b.min}`);
    bars.appendChild(note);
  }
  el.appendChild(bars);
  if (typeCol > 0) {
    const lg = make("div", "legend");
    [["VLA", "#3a4266"], ["WAM", "#3d4f6e"], ["ORIGIN-0", "linear-gradient(90deg,#8b7cff,#5ec8ff)"]].forEach(([n, c]) => {
      const s = make("span", null, n);
      const i = make("i");
      i.style.background = c;
      s.prepend(i);
      lg.appendChild(s);
    });
    el.appendChild(lg);
  }
}

function renderTable(el, b) {
  const hide = new Set(b.hideCols || []);
  const wrap = make("div", "table-wrap");
  const t = make("table");
  const thead = make("thead");
  const hr = make("tr");
  b.columns.forEach((c, i) => !hide.has(i) && hr.appendChild(make("th", null, c)));
  thead.appendChild(hr);
  const tbody = make("tbody");
  b.rows.forEach((r) => {
    const tr = make("tr", isOurs(b, r) ? "ours" : "");
    b.columns.forEach((_, i) => !hide.has(i) && tr.appendChild(make("td", null, fmt(r[i], b.digits))));
    tbody.appendChild(tr);
  });
  t.append(thead, tbody);
  wrap.appendChild(t);
  const det = make("details", "full");
  const sum = make("summary", null, "Show full table");
  sum.dataset.i18n = "ui.fulltable";
  det.appendChild(sum);
  det.appendChild(wrap);
  el.appendChild(det);
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-bench]").forEach((el) => {
    const b = BENCH[el.dataset.bench];
    const chart = el.querySelector(".chart");
    renderBars(chart, b);
    renderTable(el.querySelector(".full-table"), b);
  });

  const MATH_OPTS = {
    delimiters: [
      { left: "\\[", right: "\\]", display: true },
      { left: "\\(", right: "\\)", display: false },
    ],
    throwOnError: false,
  };
  const renderMath = (el) => window.renderMathInElement?.(el, MATH_OPTS);
  // 语言切换要先拿到未渲染的原文，所以先初始化 i18n，再渲染其余公式
  I18N.init(renderMath);
  renderMath(document.body);

  // Tabs
  document.querySelectorAll("[data-tabs]").forEach((group) => {
    const tabs = group.querySelectorAll(".tab");
    const panels = group.querySelectorAll(".tab-panel");
    tabs.forEach((tab, i) =>
      tab.addEventListener("click", () => {
        tabs.forEach((t) => t.classList.toggle("active", t === tab));
        panels.forEach((p, j) => p.classList.toggle("active", i === j));
      })
    );
  });

  // Rollout reels: 每个视频进入视口就自动播放，离开就暂停；用户手动暂停过的不再自动播放。
  document.querySelectorAll(".reels video").forEach((v) => {
    let inView = false;
    let autoPausing = false;
    let userPaused = false;
    const sync = () => {
      if (inView && !userPaused) {
        if (v.preload === "none") v.preload = "auto";
        v.play().catch(() => {});
      } else if (!v.paused) {
        autoPausing = true;
        v.pause();
        autoPausing = false;
      }
    };
    v.addEventListener("pause", () => { if (!autoPausing && inView) userPaused = true; });
    v.addEventListener("play", () => { userPaused = false; });
    new IntersectionObserver(
      ([e]) => {
        inView = e.isIntersecting;
        sync();
      },
      { threshold: 0.35 }
    ).observe(v);
  });

  // Hero 背景混剪：按播放时间显示当前片段的领域标签（顺序与 tools/build_hero.py 的 SHOTS 一致）
  const hero = document.querySelector(".hero-bg");
  const heroTag = document.querySelector(".hero-tag");
  if (hero && heroTag) {
    const STEP = 3.4; // 每段 4 s，段间交叉淡化 0.6 s
    const D = { drive: ["Driving", "驾驶"], nav: ["Navigation", "导航"], manip: ["Manipulation", "操作"] };
    const SHOTS = [
      ["drive", "NVIDIA AlpaSim · closed-loop", "NVIDIA AlpaSim · 闭环仿真"],
      ["nav", "Unitree Go2-W · real robot", "宇树 Go2-W · 真机"],
      ["manip", "AgileX PiPER · real robot", "AgileX PiPER · 真机"],
      ["manip", "RoboDojo · bimanual", "RoboDojo · 双臂"],
      ["drive", "NVIDIA AlpaSim · closed-loop", "NVIDIA AlpaSim · 闭环仿真"],
      ["nav", "Unitree Go2-W · real robot", "宇树 Go2-W · 真机"],
      ["manip", "AgileX PiPER · real robot", "AgileX PiPER · 真机"],
      ["manip", "RoboDojo · bimanual", "RoboDojo · 双臂"],
    ];
    let shown = "";
    const update = () => {
      const i = Math.min(SHOTS.length - 1, Math.max(0, Math.floor((hero.currentTime - 0.3) / STEP)));
      const zh = I18N.lang === "zh";
      const [k, en, cn] = SHOTS[i];
      const key = `${i}|${zh}`;
      if (key === shown) return;
      shown = key;
      heroTag.className = `hero-tag d-${k}`;
      heroTag.style.animation = "none";
      void heroTag.offsetWidth; // 重新触发入场动画
      heroTag.style.animation = "";
      heroTag.innerHTML = `<i></i><b>${D[k][zh ? 1 : 0]}</b><span>${zh ? cn : en}</span>`;
    };
    hero.addEventListener("timeupdate", update);
    document.querySelectorAll(".lang-switch [data-lang]").forEach((b) => b.addEventListener("click", () => setTimeout(update, 0)));
    update();
  }

  // Nav scrollspy
  const links = [...document.querySelectorAll(".nav-links a")];
  const targets = links.map((a) => document.querySelector(a.hash)).filter(Boolean);
  const spy = new IntersectionObserver(
    (entries) =>
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        links.forEach((a) => a.classList.toggle("active", a.hash === "#" + e.target.id));
      }),
    { rootMargin: "-30% 0px -65% 0px" }
  );
  targets.forEach((t) => spy.observe(t));

  // Lightbox
  const box = document.getElementById("lightbox");
  const boxImg = box.querySelector("img");
  document.querySelectorAll("figure img").forEach((img) =>
    img.addEventListener("click", () => {
      boxImg.src = img.src;
      box.classList.add("open");
    })
  );
  box.addEventListener("click", () => box.classList.remove("open"));
  document.addEventListener("keydown", (e) => e.key === "Escape" && box.classList.remove("open"));

  // Copy BibTeX
  const copyBtn = document.getElementById("copy-bib");
  copyBtn?.addEventListener("click", async () => {
    await navigator.clipboard.writeText(document.getElementById("bibtex").textContent);
    copyBtn.textContent = I18N.t("c.copied", "Copied");
    setTimeout(() => (copyBtn.textContent = I18N.t("c.copy", "Copy")), 1500);
  });

  // Review mode (?review=1, served by review_server.py)
  if (new URLSearchParams(location.search).has("review")) {
    const css = make("link");
    css.rel = "stylesheet";
    css.href = "css/review.css";
    document.head.appendChild(css);
    const js = make("script");
    js.src = "js/review.js";
    document.body.appendChild(js);
  }
});
