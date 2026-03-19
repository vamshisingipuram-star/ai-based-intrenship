const form = document.getElementById("rec-form");
const result = document.getElementById("result");
const errorBox = document.getElementById("error");
const downloadBtn = document.getElementById("download-report");
const downloadCareerBtn = document.getElementById("download-career-report");
const reportSuccess = document.getElementById("report-success");

const modeRadios = document.querySelectorAll("input[name='input_mode']");
const manualFields = document.getElementById("manual-fields");
const fileFields = document.getElementById("file-fields");
const imageFields = document.getElementById("image-fields");

const skillMatchPercent = document.getElementById("skill-match-percent");
const missingSkillsCount = document.getElementById("missing-skills-count");
const readinessStatus = document.getElementById("readiness-status");
const progressBar = document.getElementById("skill-progress-bar");

const pieCanvas = document.getElementById("skills-pie");
const radarCanvas = document.getElementById("skills-radar");
const cvCanvas = document.getElementById("cv-score-ring");

let pieChart;
let radarChart;
let cvChart;

const platformIcon = (platform = "") => {
  const p = platform.toLowerCase();
  if (p.includes("linkedin")) return "fa-brands fa-linkedin";
  if (p.includes("internshala")) return "fa-solid fa-graduation-cap";
  if (p.includes("indeed")) return "fa-solid fa-briefcase";
  return "fa-solid fa-building-columns";
};

const toggleMode = () => {
  const mode = document.querySelector("input[name='input_mode']:checked")?.value || "manual";
  manualFields?.classList.toggle("hidden", mode !== "manual");
  fileFields?.classList.toggle("hidden", mode !== "resume_file");
  imageFields?.classList.toggle("hidden", mode !== "resume_image");
};

const ensureCharts = () => {
  if (!window.Chart) return;

  if (pieCanvas && !pieChart) {
    pieChart = new Chart(pieCanvas, {
      type: "doughnut",
      data: {
        labels: ["Matching", "Missing"],
        datasets: [{
          data: [0, 100],
          backgroundColor: ["#34d399", "#fb923c"],
          borderWidth: 0
        }]
      },
      options: {
        cutout: "65%",
        plugins: { legend: { labels: { color: "#cbd5e1" } } }
      }
    });
  }

  if (radarCanvas && !radarChart) {
    radarChart = new Chart(radarCanvas, {
      type: "radar",
      data: {
        labels: ["Keyword", "Semantic", "Market", "CV", "Readiness"],
        datasets: [{
          data: [0, 0, 0, 0, 0],
          borderColor: "#8b5cf6",
          backgroundColor: "rgba(139, 92, 246, 0.25)",
          pointBackgroundColor: "#22d3ee"
        }]
      },
      options: {
        scales: {
          r: {
            suggestedMin: 0,
            suggestedMax: 100,
            angleLines: { color: "rgba(148,163,184,0.25)" },
            grid: { color: "rgba(148,163,184,0.25)" },
            pointLabels: { color: "#cbd5e1" },
            ticks: { backdropColor: "transparent", color: "#94a3b8" }
          }
        },
        plugins: { legend: { display: false } }
      }
    });
  }

  if (cvCanvas && !cvChart) {
    cvChart = new Chart(cvCanvas, {
      type: "doughnut",
      data: {
        labels: ["CV Score", "Remaining"],
        datasets: [{
          data: [0, 100],
          backgroundColor: ["#22d3ee", "rgba(148,163,184,0.2)"],
          borderWidth: 0
        }]
      },
      options: {
        cutout: "78%",
        plugins: { legend: { display: false } }
      }
    });
  }
};

const setList = (id, values, fallback) => {
  const el = document.getElementById(id);
  if (!el) return;
  el.innerHTML = "";
  const items = values && values.length ? values : [fallback];
  items.forEach((v) => {
    const li = document.createElement("li");
    li.textContent = v;
    el.appendChild(li);
  });
};

const renderTimeline = (data) => {
  const core = data.skill_gap?.core || [];
  const tools = data.skill_gap?.tools || data.skill_gap?.supporting || [];
  const adv = data.skill_gap?.advanced || [];

  setList("timeline-foundation", [
    data.roadmap?.what || "Build domain fundamentals.",
    core[0] ? `Master ${core[0]} basics.` : "Reinforce core technical understanding.",
    core[1] ? `Practice ${core[1]} exercises.` : "Solve guided concept exercises."
  ], "Strengthen foundation skills.");

  setList("timeline-practice", [
    data.roadmap?.why || "Convert knowledge into projects.",
    tools[0] ? `Build mini projects with ${tools[0]}.` : "Build practical mini projects.",
    tools[1] ? `Add tooling depth in ${tools[1]}.` : "Improve implementation depth."
  ], "Build practical projects.");

  setList("timeline-ready", [
    data.roadmap?.how || "Prepare for internship applications.",
    adv[0] ? `Showcase ${adv[0]} in portfolio.` : "Add one advanced project capability.",
    "Apply to internships and rehearse interviews weekly."
  ], "Become internship ready.");
};

const renderOpportunities = (opps = [], fallbackScore = 70) => {
  const links = document.getElementById("links");
  if (!links) return;
  links.innerHTML = "";

  opps.forEach((opp, idx) => {
    const score = Math.max(45, Math.min(98, Number(opp.match_score ?? fallbackScore)));
    const card = document.createElement("article");
    card.className = "opportunity-card";
    card.style.animation = `fadeInUp 0.4s ease ${idx * 0.06}s both`;
    card.innerHTML = `
      <div class="opportunity-head">
        <i class="${platformIcon(opp.platform)}"></i>
        <div class="opportunity-title">${opp.title || "Internship Opportunity"}</div>
      </div>
      <div class="opportunity-meta">Platform: ${opp.platform || "Career Platform"}</div>
      ${opp.reason ? `<div class="opportunity-reason">${opp.reason}</div>` : ""}
      <span class="match-pill">Match Score: ${score}%</span>
      <a class="opportunity-cta" href="${opp.url}" target="_blank" rel="noopener">Apply Now</a>
    `;
    links.appendChild(card);
  });
};

const updateDashboard = (data) => {
  document.getElementById("domain").textContent = data.domain || "";
  const matchLevel = document.getElementById("match-level");
  if (matchLevel) matchLevel.textContent = data.match_level || "";

  const secondary = document.getElementById("secondary-domain");
  if (secondary) secondary.textContent = data.secondary_domain || "";

  const why = document.getElementById("why");
  if (why) {
    why.innerHTML = "";
    (data.why || []).forEach((reason) => {
      const li = document.createElement("li");
      li.textContent = reason;
      why.appendChild(li);
    });
  }

  const matchPct = Number(data.skill_analysis?.match_percentage ?? data.match_score ?? 0);
  const missingCount = Number(data.skill_analysis?.missing_skills_count ?? data.missing_skills?.length ?? 0);
  const totalReq = Number(data.skill_analysis?.total_required_skills ?? Math.max(1, missingCount + 1));
  const readiness = data.visual_analytics?.readiness_status || data.skill_analysis?.readiness_level || "Developing";

  if (skillMatchPercent) skillMatchPercent.textContent = `${matchPct}%`;
  if (missingSkillsCount) missingSkillsCount.textContent = `${missingCount}`;
  if (readinessStatus) readinessStatus.textContent = readiness;

  if (progressBar) {
    progressBar.style.width = "0%";
    requestAnimationFrame(() => {
      progressBar.style.width = `${Math.max(0, Math.min(100, matchPct))}%`;
    });
  }

  ensureCharts();

  const matchingCount = Math.max(0, totalReq - missingCount);
  if (pieChart) {
    pieChart.data.datasets[0].data = [matchingCount, Math.max(0, missingCount)];
    pieChart.update();
  }

  if (radarChart) {
    radarChart.data.datasets[0].data = data.visual_analytics?.radar || [matchPct, 0, 0, data.cv_score || 0, data.readiness_score || 0];
    radarChart.update();
  }

  const cvScore = Number(data.cv_score ?? 0);
  const cvEl = document.getElementById("cv-score");
  if (cvEl) cvEl.textContent = `${cvScore}`;

  if (cvChart) {
    cvChart.data.datasets[0].data = [Math.max(0, Math.min(100, cvScore)), Math.max(0, 100 - cvScore)];
    cvChart.update();
  }

  const breakdown = document.getElementById("cv-breakdown");
  if (breakdown) {
    breakdown.innerHTML = "";
    Object.entries(data.cv_breakdown || {}).forEach(([k, v]) => {
      const div = document.createElement("div");
      div.className = "score-item";
      div.innerHTML = `<div class="score-key">${k}</div><div class="score-val">${v}</div>`;
      breakdown.appendChild(div);
    });
  }

  const msg = document.getElementById("skill-gap-message");
  if (msg) msg.textContent = data.skill_gap?.message || "";

  setList("missing-essential", data.skill_gap?.core, "No core skills missing.");
  setList("missing-nice", data.skill_gap?.tools || data.skill_gap?.supporting, "No tool gaps.");
  setList("missing-advanced", data.skill_gap?.advanced, "No advanced gaps.");

  renderTimeline(data);
  renderOpportunities(data.opportunities || [], matchPct);
};

modeRadios.forEach((radio) => radio.addEventListener("change", toggleMode));
toggleMode();
ensureCharts();

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorBox.classList.add("hidden");
  result.classList.add("hidden");
  if (reportSuccess) reportSuccess.classList.add("hidden");

  const education = document.getElementById("education").value.trim();
  const skills = document.getElementById("skills").value.trim();
  const mode = document.querySelector("input[name='input_mode']:checked")?.value || "manual";

  try {
    let res;
    if (mode === "manual") {
      res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ education, skills })
      });
    } else {
      res = await fetch("/api/predict", { method: "POST", body: new FormData(form) });
    }

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || "Request failed");
    }

    const data = await res.json();
    window.latestAnalysis = data;
    updateDashboard(data);
    result.classList.remove("hidden");
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  }
});

if (downloadBtn) {
  downloadBtn.addEventListener("click", async () => {
    const mode = document.querySelector("input[name='input_mode']:checked")?.value || "manual";
    try {
      let res;
      if (mode === "manual") {
        const education = document.getElementById("education").value.trim();
        const skills = document.getElementById("skills").value.trim();
        res = await fetch("/api/report", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ education, skills })
        });
      } else {
        res = await fetch("/api/report", { method: "POST", body: new FormData(form) });
      }

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || "Report generation failed");
      }

      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "career-intelligence-report.pdf";
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
      if (reportSuccess) {
        reportSuccess.textContent = "Report downloaded successfully.";
        reportSuccess.classList.remove("hidden");
      }
    } catch (err) {
      errorBox.textContent = err.message;
      errorBox.classList.remove("hidden");
    }
  });
}

if (downloadCareerBtn) {
  downloadCareerBtn.addEventListener("click", async () => {
    try {
      const latest = window.latestAnalysis;
      if (!latest) throw new Error("Run a recommendation first to generate the report.");

      const payload = {
        education: document.getElementById("education").value.trim(),
        skills: document.getElementById("skills").value.trim(),
        predicted_domain: latest.domain,
        why: latest.why || [],
        skill_gap: latest.mentor?.extra_skills || latest.skill_gap || {},
        roadmap: latest.mentor?.roadmap || latest.career_roadmap || {},
        videos: latest.mentor?.resources || {},
        projects: latest.mentor?.projects || {},
        study_plan: latest.mentor?.timeline || {}
      };

      const res = await fetch("/generate-report", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || "Career report generation failed");
      }

      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "ai-internship-career-report.pdf";
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
      if (reportSuccess) {
        reportSuccess.textContent = "Career report downloaded successfully.";
        reportSuccess.classList.remove("hidden");
      }
    } catch (err) {
      errorBox.textContent = err.message;
      errorBox.classList.remove("hidden");
    }
  });
}
