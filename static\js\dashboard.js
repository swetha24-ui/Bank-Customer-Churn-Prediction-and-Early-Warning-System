/**
 * ChurnGuard Banking AI — Overview Dashboard Charts
 * Renders Tenure Cohort Trend (Rate/Volume toggle), Risk Distribution Doughnut,
 * Churn vs. Retained bar, Geography churn, and Age Band analysis using real backend data.
 */

document.addEventListener("DOMContentLoaded", () => {
  if (typeof Chart === "undefined" || !window.CHURNGUARD_OVERVIEW_DATA) return;
  ChurnGuardCharts.applyDefaults();

  const { tenureStats = [], portfolio = {}, eda = {} } = window.CHURNGUARD_OVERVIEW_DATA;

  // 1. Tenure Trend Chart with Rate (%) vs Volume toggle
  const trendCanvas = document.getElementById("tenureTrendChart");
  if (tenureStats.length && trendCanvas) {
    let trendChart = null;
    const subtitle = document.getElementById("tenureChartSubtitle");

    const buildTrend = (mode) => {
      if (trendChart) trendChart.destroy();
      if (mode === "rate") {
        if (subtitle) subtitle.textContent = "Actual attrition rate vs. model predicted probability across tenure years (0–10y)";
        trendChart = new Chart(trendCanvas, {
          type: "line",
          data: {
            labels: tenureStats.map((d) => d.tenure),
            datasets: [
              {
                label: "Actual Churn Rate (%)",
                data: tenureStats.map((d) => d.actual_churn_rate),
                borderColor: "#10243A",
                backgroundColor: "rgba(16, 36, 58, 0.05)",
                borderWidth: 2,
                pointRadius: 3.5,
                pointBackgroundColor: "#10243A",
                tension: 0.25,
                fill: true,
              },
              {
                label: "Predicted Avg Prob. (%)",
                data: tenureStats.map((d) => d.predicted_avg_prob),
                borderColor: "#0D9488",
                borderWidth: 2,
                borderDash: [5, 4],
                pointRadius: 3,
                pointBackgroundColor: "#0D9488",
                tension: 0.25,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
              legend: { position: "top", align: "end", labels: { boxWidth: 10, usePointStyle: true, padding: 14 } },
              tooltip: { ...ChurnGuardCharts.tooltipOptions(), callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(2)}%` } },
            },
            scales: {
              x: { grid: { display: false }, title: { display: true, text: "Customer Tenure" } },
              y: { beginAtZero: true, max: 35, grid: { color: "#EEF2F6" }, ticks: { callback: (v) => `${v}%` } },
            },
          },
        });
      } else {
        if (subtitle) subtitle.textContent = "Total customers vs. high-risk accounts across tenure cohorts (0–10y)";
        trendChart = new Chart(trendCanvas, {
          type: "bar",
          data: {
            labels: tenureStats.map((d) => d.tenure),
            datasets: [
              { label: "Total Accounts", data: tenureStats.map((d) => d.total), backgroundColor: "#CBD5E1", borderRadius: 4, maxBarThickness: 28 },
              { label: "High-Risk Accounts", data: tenureStats.map((d) => d.high_risk), backgroundColor: "#DC2626", borderRadius: 4, maxBarThickness: 28 },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
              legend: { position: "top", align: "end", labels: { boxWidth: 10, usePointStyle: true, padding: 14 } },
              tooltip: ChurnGuardCharts.tooltipOptions(),
            },
            scales: {
              x: { grid: { display: false }, title: { display: true, text: "Customer Tenure" } },
              y: { beginAtZero: true, grid: { color: "#EEF2F6" } },
            },
          },
        });
      }
    };

    buildTrend("rate");
    document.querySelectorAll("[data-tenure-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-tenure-mode]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        buildTrend(btn.getAttribute("data-tenure-mode"));
      });
    });
  }

  // 2. Risk Distribution Doughnut
  const riskCanvas = document.getElementById("overviewRiskChart");
  if (riskCanvas) {
    new Chart(riskCanvas, {
      type: "doughnut",
      data: {
        labels: ["High Risk", "Medium Risk", "Low Risk"],
        datasets: [{
          data: [portfolio.high_risk || 0, portfolio.medium_risk || 0, portfolio.low_risk || 0],
          backgroundColor: ["#DC2626", "#D97706", "#059669"],
          borderColor: "#FFFFFF",
          borderWidth: 2,
          hoverOffset: 4,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "74%",
        plugins: { legend: { display: false }, tooltip: ChurnGuardCharts.tooltipOptions() },
      },
    });
  }

  // 3. Actual Churn Distribution Bar
  const churnDistEl = document.getElementById("overviewChurnDistChart");
  if (churnDistEl) {
    new Chart(churnDistEl, {
      type: "bar",
      data: {
        labels: ["Retained (0)", "Churned (1)"],
        datasets: [{
          label: "Customers",
          data: [eda.retained_customers || 0, eda.churned_customers || 0],
          backgroundColor: ["#0D9488", "#DC2626"],
          borderRadius: 5,
          maxBarThickness: 56,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false }, tooltip: ChurnGuardCharts.tooltipOptions() },
        scales: { x: { grid: { display: false } }, y: { beginAtZero: true, grid: { color: "#EEF2F6" } } },
      },
    });
  }

  // 4. Geography-Wise Churn Rate Bar
  const geoEl = document.getElementById("overviewGeoChart");
  const geoStats = eda.geography_stats || [];
  if (geoEl && geoStats.length) {
    new Chart(geoEl, {
      type: "bar",
      data: {
        labels: geoStats.map((d) => d.geography),
        datasets: [{
          label: "Churn Rate (%)",
          data: geoStats.map((d) => d.churn_rate),
          backgroundColor: geoStats.map((d) => (d.churn_rate >= 25 ? "#DC2626" : "#0D9488")),
          borderRadius: 5,
          maxBarThickness: 44,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: { ...ChurnGuardCharts.tooltipOptions(), callbacks: { label: (c) => `${c.parsed.y.toFixed(2)}% churn` } },
        },
        scales: {
          x: { grid: { display: false } },
          y: { beginAtZero: true, grid: { color: "#EEF2F6" }, ticks: { callback: (v) => `${v}%` } },
        },
      },
    });
  }

  // 5. Customer Age Analysis Bar
  const ageEl = document.getElementById("overviewAgeChart");
  const ageStats = eda.age_stats || [];
  if (ageEl && ageStats.length) {
    new Chart(ageEl, {
      type: "bar",
      data: {
        labels: ageStats.map((d) => d.band),
        datasets: [{
          label: "Churn Rate (%)",
          data: ageStats.map((d) => d.churn_rate),
          backgroundColor: ageStats.map((d) => (d.churn_rate >= 40 ? "#DC2626" : d.churn_rate >= 25 ? "#D97706" : "#0D9488")),
          borderRadius: 5,
          maxBarThickness: 38,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: { ...ChurnGuardCharts.tooltipOptions(), callbacks: { label: (c) => `${c.parsed.y.toFixed(2)}% churn` } },
        },
        scales: {
          x: { grid: { display: false } },
          y: { beginAtZero: true, grid: { color: "#EEF2F6" }, ticks: { callback: (v) => `${v}%` } },
        },
      },
    });
  }
});
