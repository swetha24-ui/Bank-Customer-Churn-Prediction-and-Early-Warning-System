/**
 * ChurnGuard Banking AI — Shared Client Interactivity
 * Clean vanilla JS for navigation, keyboard shortcuts, Chart.js theming,
 * form presets, CSV validation/stepper, table filters, modals & toasts.
 */

const SIDEBAR_STORAGE_KEY = "churnguard_sidebar_collapsed";
const MAX_CSV_BYTES = 16 * 1024 * 1024;

window.ChurnGuardCharts = {
  applyDefaults() {
    if (typeof Chart === "undefined") return;
    Chart.defaults.font.family = '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    Chart.defaults.font.size = 11.5;
    Chart.defaults.color = "#64748B";
    Chart.defaults.borderColor = "#EEF2F6";
  },
  tooltipOptions() {
    return {
      backgroundColor: "#0F172A",
      titleColor: "#F8FAFC",
      bodyColor: "#E2E8F0",
      borderColor: "rgba(255, 255, 255, 0.08)",
      borderWidth: 1,
      padding: 10,
      cornerRadius: 6,
      displayColors: true,
      boxWidth: 8,
      boxHeight: 8,
    };
  },
};

window.showToast = function showToast(message) {
  const container = document.getElementById("toastContainer");
  if (!container) return;
  const toast = document.createElement("div");
  toast.className = "toast-ent";
  toast.innerHTML = `<i data-lucide="check-circle-2"></i><span>${escapeHtml(message)}</span>`;
  container.appendChild(toast);
  initIcons();
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 0.2s ease";
    setTimeout(() => toast.remove(), 220);
  }, 2400);
};

document.addEventListener("DOMContentLoaded", () => {
  initIcons();
  initSidebar();
  initKeyboardShortcuts();
  initSampleProfileButtons();
  initPredictionForm();
  initDropzone();
  initBatchTableFilter();
  initChartLightbox();
  initSettingsControls();
});

function initIcons() {
  if (typeof lucide !== "undefined" && typeof lucide.createIcons === "function") {
    lucide.createIcons();
  }
}

function initSidebar() {
  const collapseBtn = document.getElementById("sidebarCollapseBtn");
  const mobileBtn = document.getElementById("mobileMenuBtn");
  const backdrop = document.getElementById("sidebarBackdrop");

  const syncAria = () => {
    if (!collapseBtn) return;
    const isCollapsed = document.body.classList.contains("sidebar-collapsed");
    collapseBtn.setAttribute("aria-expanded", isCollapsed ? "false" : "true");
  };

  if (localStorage.getItem(SIDEBAR_STORAGE_KEY) === "1" && window.innerWidth >= 992) {
    document.body.classList.add("sidebar-collapsed");
  }
  syncAria();

  if (collapseBtn) {
    collapseBtn.addEventListener("click", () => {
      document.body.classList.toggle("sidebar-collapsed");
      const collapsed = document.body.classList.contains("sidebar-collapsed");
      localStorage.setItem(SIDEBAR_STORAGE_KEY, collapsed ? "1" : "0");
      syncAria();
    });
  }

  const closeMobile = () => document.body.classList.remove("sidebar-mobile-open");

  if (mobileBtn) {
    mobileBtn.addEventListener("click", () => {
      document.body.classList.toggle("sidebar-mobile-open");
    });
  }

  if (backdrop) backdrop.addEventListener("click", closeMobile);

  window.addEventListener("resize", () => {
    if (window.innerWidth >= 992) closeMobile();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeMobile();
  });
}

function initKeyboardShortcuts() {
  const searchInput = document.getElementById("globalSearchInput");
  if (!searchInput) return;

  document.addEventListener("keydown", (e) => {
    const tag = (document.activeElement && document.activeElement.tagName || "").toLowerCase();
    const isTyping = tag === "input" || tag === "textarea" || tag === "select";

    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      searchInput.focus();
      searchInput.select();
    } else if (e.key === "/" && !isTyping) {
      e.preventDefault();
      searchInput.focus();
    }
  });
}

function initSampleProfileButtons() {
  const buttons = document.querySelectorAll("[data-sample-profile]");
  if (!buttons.length) return;

  const profiles = {
    low: {
      CreditScore: 760,
      Geography: "France",
      Gender: "Male",
      Age: 31,
      Tenure: 7,
      Balance: 55000,
      NumOfProducts: 2,
      HasCrCard: 1,
      IsActiveMember: 1,
      EstimatedSalary: 88000,
    },
    medium: {
      CreditScore: 615,
      Geography: "Spain",
      Gender: "Female",
      Age: 44,
      Tenure: 3,
      Balance: 118000,
      NumOfProducts: 1,
      HasCrCard: 1,
      IsActiveMember: 0,
      EstimatedSalary: 102000,
    },
    high: {
      CreditScore: 540,
      Geography: "Germany",
      Gender: "Female",
      Age: 52,
      Tenure: 2,
      Balance: 142000,
      NumOfProducts: 3,
      HasCrCard: 0,
      IsActiveMember: 0,
      EstimatedSalary: 135000,
    },
  };

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-sample-profile");
      const data = profiles[key];
      if (!data) return;
      Object.entries(data).forEach(([field, val]) => {
        const el = document.querySelector(`[name="${field}"]`);
        if (el) el.value = val;
      });
      if (window.showToast) window.showToast(`Loaded ${key}-risk sample profile`);
    });
  });
}

function initPredictionForm() {
  const form = document.getElementById("predictionForm");
  const loading = document.getElementById("predictLoadingState");
  const submitBtn = document.getElementById("predictSubmitBtn");
  if (!form) return;

  form.addEventListener("submit", (e) => {
    if (!form.checkValidity()) {
      e.preventDefault();
      e.stopPropagation();
      form.classList.add("was-validated");
      return;
    }
    if (loading) loading.classList.add("active");
    if (submitBtn) submitBtn.disabled = true;
  });
}

function initDropzone() {
  const dropzone = document.getElementById("csvDropzone");
  const fileInput = document.getElementById("csvFileInput");
  const fileLabel = document.getElementById("selectedFileName");
  const previewEl = document.getElementById("fileValidationPreview");
  const clearWrap = document.getElementById("clearFileWrap");
  const clearBtn = document.getElementById("clearFileBtn");
  const form = document.getElementById("batchUploadForm");
  const submitBtn = document.getElementById("batchSubmitBtn");
  const stepper = document.getElementById("batchProcessingState");

  if (!dropzone || !fileInput) return;

  const requiredCols = (fileInput.getAttribute("data-required-cols") || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  const resetFile = () => {
    fileInput.value = "";
    dropzone.classList.remove("has-file");
    if (fileLabel) fileLabel.textContent = "No file selected";
    if (previewEl) previewEl.innerHTML = "";
    if (clearWrap) clearWrap.classList.add("d-none");
  };

  const inspectCsvHeader = (file) => {
    if (!previewEl || !requiredCols.length) return;
    const reader = new FileReader();
    reader.onload = (evt) => {
      const text = String(evt.target.result || "");
      const firstLine = text.split(/\r?\n/)[0] || "";
      const headers = firstLine.split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
      const missing = requiredCols.filter((c) => !headers.includes(c));
      if (missing.length) {
        previewEl.innerHTML = `<span class="text-risk-high fw-medium">Missing required column(s): ${escapeHtml(missing.join(", "))}</span>`;
      } else {
        previewEl.innerHTML = `<span class="text-risk-low fw-medium">Schema check passed (${headers.length} columns detected)</span>`;
      }
    };
    reader.readAsText(file.slice(0, 8192));
  };

  const showFile = (files) => {
    if (!files || !files.length) return;
    const f = files[0];
    const ext = f.name.split(".").pop().toLowerCase();
    const sizeKb = (f.size / 1024).toFixed(1);

    if (ext !== "csv") {
      resetFile();
      fileLabel.innerHTML = `<span class="text-risk-high fw-semibold">Invalid file type (${escapeHtml(f.name)}). Please select a .csv file.</span>`;
      return;
    }

    if (f.size > MAX_CSV_BYTES) {
      resetFile();
      fileLabel.innerHTML = `<span class="text-risk-high fw-semibold">File exceeds 16 MB limit (${(f.size / (1024 * 1024)).toFixed(2)} MB).</span>`;
      return;
    }

    dropzone.classList.add("has-file");
    fileLabel.innerHTML = `<strong class="text-teal">${escapeHtml(f.name)}</strong> &middot; ${sizeKb} KB ready`;
    if (clearWrap) clearWrap.classList.remove("d-none");
    inspectCsvHeader(f);
  };

  dropzone.addEventListener("click", (e) => {
    if (e.target.closest("#clearFileBtn")) return;
    fileInput.click();
  });

  if (clearBtn) {
    clearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      resetFile();
    });
  }

  fileInput.addEventListener("change", () => showFile(fileInput.files));

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files.length) {
      fileInput.files = e.dataTransfer.files;
      showFile(e.dataTransfer.files);
    }
  });

  if (form) {
    form.addEventListener("submit", (e) => {
      if (!fileInput.files || !fileInput.files.length) {
        e.preventDefault();
        fileLabel.innerHTML = `<span class="text-risk-high fw-semibold">Please choose a CSV file before submitting.</span>`;
        return;
      }
      if (submitBtn) submitBtn.disabled = true;
      if (stepper) {
        stepper.classList.add("active");
        const nodes = Array.from(stepper.querySelectorAll(".step-node"));
        let current = 0;
        const advance = () => {
          nodes.forEach((n, idx) => {
            n.classList.toggle("done", idx < current);
            n.classList.toggle("active", idx === current);
          });
          if (current < nodes.length - 1) {
            current += 1;
            setTimeout(advance, 320);
          }
        };
        advance();
      }
    });
  }
}

function initBatchTableFilter() {
  const searchInput = document.getElementById("batchSearchInput");
  const tabBtns = document.querySelectorAll("[data-batch-risk]");
  const table = document.getElementById("batchResultsTable");
  const badge = document.getElementById("visibleRowCount");
  const emptyBox = document.getElementById("batchFilterEmpty");

  if (!table) return;
  const rows = Array.from(table.querySelectorAll("tbody tr"));
  let activeRisk = "ALL";

  const apply = () => {
    const q = (searchInput ? searchInput.value : "").trim().toLowerCase();
    let shown = 0;

    rows.forEach((tr) => {
      const matchText = !q || tr.innerText.toLowerCase().includes(q);
      const matchRisk = activeRisk === "ALL" || tr.getAttribute("data-risk") === activeRisk;
      const visible = matchText && matchRisk;
      tr.style.display = visible ? "" : "none";
      if (visible) shown += 1;
    });

    if (badge) badge.textContent = `${shown} shown`;
    if (emptyBox) emptyBox.classList.toggle("d-none", shown > 0);
  };

  if (searchInput) searchInput.addEventListener("input", apply);
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeRisk = btn.getAttribute("data-batch-risk") || "ALL";
      apply();
    });
  });
}

function initChartLightbox() {
  const thumbs = document.querySelectorAll(".chart-thumb");
  const modalEl = document.getElementById("chartLightboxModal");
  const modalImg = document.getElementById("lightboxImg");
  const modalTitle = document.getElementById("lightboxTitle");

  if (!thumbs.length || !modalEl || typeof bootstrap === "undefined") return;
  const modal = new bootstrap.Modal(modalEl);

  thumbs.forEach((img) => {
    img.addEventListener("click", () => {
      modalImg.src = img.src;
      modalTitle.textContent = img.getAttribute("data-title") || img.alt || "Chart Preview";
      modal.show();
    });
  });
}

function initSettingsControls() {
  const prefToggle = document.getElementById("prefCompactSidebar");
  if (prefToggle) {
    prefToggle.checked = localStorage.getItem(SIDEBAR_STORAGE_KEY) === "1";
    prefToggle.addEventListener("change", () => {
      const val = prefToggle.checked;
      localStorage.setItem(SIDEBAR_STORAGE_KEY, val ? "1" : "0");
      document.body.classList.toggle("sidebar-collapsed", val && window.innerWidth >= 992);
      if (window.showToast) window.showToast(val ? "Compact sidebar enabled" : "Expanded sidebar enabled");
    });
  }

  const healthBtn = document.getElementById("checkHealthBtn");
  const healthBadge = document.getElementById("healthBadge");
  const latencyText = document.getElementById("healthLatencyText");
  if (healthBtn && healthBadge) {
    healthBtn.addEventListener("click", async () => {
      healthBtn.disabled = true;
      const start = performance.now();
      try {
        const res = await fetch("/health");
        const data = await res.json();
        const ms = Math.round(performance.now() - start);
        if (res.ok && data.status === "healthy") {
          healthBadge.className = "risk-pill low";
          healthBadge.textContent = "Healthy";
          if (latencyText) latencyText.textContent = `${ms} ms · ${data.model_loaded}`;
          if (window.showToast) window.showToast(`API healthy (${ms} ms)`);
        } else {
          healthBadge.className = "risk-pill high";
          healthBadge.textContent = "Degraded";
          if (latencyText) latencyText.textContent = "";
        }
      } catch {
        healthBadge.className = "risk-pill high";
        healthBadge.textContent = "Unreachable";
        if (latencyText) latencyText.textContent = "";
      } finally {
        healthBtn.disabled = false;
      }
    });
  }

  const copyBtn = document.getElementById("copyCurlBtn");
  const curlBlock = document.getElementById("curlSample");
  if (copyBtn && curlBlock) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(curlBlock.innerText);
        if (window.showToast) window.showToast("cURL snippet copied to clipboard");
      } catch {
        if (window.showToast) window.showToast("Unable to copy to clipboard");
      }
    });
  }
}

function escapeHtml(text) {
  const map = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" };
  return String(text ?? "").replace(/[&<>"']/g, (m) => map[m]);
}
