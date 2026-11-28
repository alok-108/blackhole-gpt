// Theme persistence
const root = document.documentElement;
const themeBtn = document.getElementById("themeToggle");
const savedTheme = localStorage.getItem("bhgpt_theme");
if (savedTheme) root.setAttribute("data-theme", savedTheme);

function updateThemeIcon() {
  if (!themeBtn) return;
  const dark = root.getAttribute("data-theme") === "dark";
  themeBtn.textContent = dark ? "Light" : "Dark";
}
updateThemeIcon();

if (themeBtn) {
  themeBtn.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    localStorage.setItem("bhgpt_theme", next);
    updateThemeIcon();
  });
}

// Mobile sidebar toggle
const menuBtn = document.getElementById("menuToggle");
const sidebar = document.getElementById("sidebar");
if (menuBtn && sidebar) {
  menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
  sidebar.querySelectorAll("a").forEach((a) => {
    a.addEventListener("click", () => sidebar.classList.remove("open"));
  });
}

// Copy-to-clipboard buttons
document.querySelectorAll(".copy-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const pre = btn.closest(".code-wrap")?.querySelector("pre");
    if (!pre) return;
    navigator.clipboard.writeText(pre.innerText).then(() => {
      const orig = btn.textContent;
      btn.textContent = "Copied!";
      setTimeout(() => (btn.textContent = orig), 1400);
    });
  });
});

// Tab switcher
document.querySelectorAll(".tab-group").forEach((group) => {
  const buttons = group.querySelectorAll(".tab-btn");
  const panels = group.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-tab");
      buttons.forEach((b) => b.classList.toggle("active", b === btn));
      panels.forEach((p) => p.classList.toggle("active", p.id === target));
    });
  });
});

// Active sidebar link on scroll
const sections = document.querySelectorAll("main section[id]");
const navLinks = document.querySelectorAll(".sidebar .nav-link");
const observer = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        const id = entry.target.getAttribute("id");
        navLinks.forEach((l) => l.classList.toggle("active", l.getAttribute("href") === `#${id}`));
      }
    });
  },
  { rootMargin: "-20% 0px -68% 0px" }
);
sections.forEach((sec) => observer.observe(sec));

// Sidebar quick-search filter
const searchInput = document.getElementById("docSearch");
if (searchInput) {
  searchInput.addEventListener("input", () => {
    const q = searchInput.value.trim().toLowerCase();
    navLinks.forEach((link) => {
      const text = link.textContent.toLowerCase();
      link.style.display = !q || text.includes(q) ? "block" : "none";
    });
  });
}

// Interactive General-Relativistic Peters-Mathews Inspiral Calculator
function updateGRCalc() {
  const m1El = document.getElementById("calcM1");
  const m2El = document.getElementById("calcM2");
  const chiEl = document.getElementById("calcChi");
  if (!m1El || !m2El || !chiEl) return;

  const m1 = parseFloat(m1El.value);
  const m2 = parseFloat(m2El.value);
  const chi = parseFloat(chiEl.value);

  document.getElementById("valM1").textContent = `${m1.toFixed(1)} M☉`;
  document.getElementById("valM2").textContent = `${m2.toFixed(1)} M☉`;
  document.getElementById("valChi").textContent = `${chi >= 0 ? "+" : ""}${chi.toFixed(2)}`;

  const G_c3 = 4.92549095e-6;
  const mtot = m1 + m2;
  const mc = Math.pow(m1 * m2, 0.6) / Math.pow(mtot, 0.2);
  const mcSec = mc * G_c3;

  const fPeakRaw = (0.058 / (G_c3 * mtot)) * (1.0 + 0.25 * chi);
  const fPeak = Math.max(125.0, Math.min(245.0, fPeakRaw));

  const fLow = 30.0;
  const tau30 = (5.0 / 256.0) * Math.pow(Math.PI * fLow, -8.0 / 3.0) * Math.pow(mcSec, -5.0 / 3.0);
  const tauPeak = (5.0 / 256.0) * Math.pow(Math.PI * fPeak, -8.0 / 3.0) * Math.pow(mcSec, -5.0 / 3.0);
  const dur30 = Math.max(0.02, tau30 - tauPeak);
  const tauQnmMs = Math.max(4.0, 12.0 * mtot * G_c3 * (1.0 + 0.35 * chi) * 1000.0);

  document.getElementById("outMc").textContent = `${mc.toFixed(2)} M☉`;
  document.getElementById("outFpeak").textContent = `${fPeak.toFixed(0)} Hz`;
  document.getElementById("outDur").textContent = dur30 > 2.0 ? `${dur30.toFixed(2)} s (>2s window)` : `${dur30.toFixed(2)} s`;
  document.getElementById("outQnm").textContent = `${tauQnmMs.toFixed(1)} ms`;
}

["calcM1", "calcM2", "calcChi"].forEach((id) => {
  const el = document.getElementById(id);
  if (el) el.addEventListener("input", updateGRCalc);
});
updateGRCalc();
