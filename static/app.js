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

const toggleMode = () => {
  const mode = document.querySelector("input[name='input_mode']:checked")?.value || "manual";
  manualFields.classList.toggle("hidden", mode !== "manual");
  fileFields.classList.toggle("hidden", mode !== "resume_file");
  imageFields.classList.toggle("hidden", mode !== "resume_image");
};

modeRadios.forEach((radio) => radio.addEventListener("change", toggleMode));
toggleMode();

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorBox.classList.add("hidden");
  result.classList.add("hidden");
  if (reportSuccess) {
    reportSuccess.classList.add("hidden");
  }

  const education = document.getElementById("education").value.trim();
  const skills = document.getElementById("skills").value.trim();
  const mode = document.querySelector("input[name='input_mode']:checked")?.value || "manual";

  console.log("Submitting form", { education, skills });

  try {
    let res;
    if (mode === "manual") {
      res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ education, skills })
      });
    } else {
      const formData = new FormData(form);
      res = await fetch("/api/predict", {
        method: "POST",
        body: formData
      });
    }

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || "Request failed");
    }

    const data = await res.json();
    console.log("API response", data);
    window.latestAnalysis = data;

    document.getElementById("domain").textContent = data.domain;
    const matchLevel = document.getElementById("match-level");
    if (matchLevel && data.match_level) {
      matchLevel.textContent = data.match_level;
    }

    const secondary = document.getElementById("secondary-domain");
    if (secondary && data.secondary_domain) {
      secondary.textContent = data.secondary_domain;
    }

    const why = document.getElementById("why");
    why.innerHTML = "";
    data.why.forEach((p) => {
      const li = document.createElement("li");
      li.textContent = p;
      why.appendChild(li);
    });

    if (data.skill_gap) {
      const message = document.getElementById("skill-gap-message");
      if (message) {
        message.textContent = data.skill_gap.message || "";
        if (!data.skill_gap.message) {
          message.classList.add("hidden");
        } else {
          message.classList.remove("hidden");
        }
      }

      const essential = document.getElementById("missing-essential");
      if (essential) {
        essential.innerHTML = "";
        const list = data.skill_gap.core.length
          ? data.skill_gap.core
          : ["None needed at this time."];
        list.forEach((s) => {
          const li = document.createElement("li");
          li.textContent = s;
          essential.appendChild(li);
        });
      }

      const nice = document.getElementById("missing-nice");
      if (nice) {
        nice.innerHTML = "";
        const list = data.skill_gap.supporting.length
          ? data.skill_gap.supporting
          : ["No additional skills suggested."];
        list.forEach((s) => {
          const li = document.createElement("li");
          li.textContent = s;
          nice.appendChild(li);
        });
      }

      const advanced = document.getElementById("missing-advanced");
      if (advanced) {
        advanced.innerHTML = "";
        const list = data.skill_gap.advanced.length
          ? data.skill_gap.advanced
          : ["No advanced skills suggested yet."];
        list.forEach((s) => {
          const li = document.createElement("li");
          li.textContent = s;
          advanced.appendChild(li);
        });
      }
    } else {
      const missing = document.getElementById("missing");
      if (missing) {
        missing.classList.add("hidden");
      }
    }

    const roadmapWhat = document.getElementById("roadmap-what");
    const roadmapWhy = document.getElementById("roadmap-why");
    const roadmapHow = document.getElementById("roadmap-how");
    if (data.roadmap) {
      if (roadmapWhat) {
        roadmapWhat.innerHTML = `<strong>Next Focus:</strong> ${data.roadmap.what}`;
      }
      if (roadmapWhy) {
        roadmapWhy.innerHTML = `<strong>Why It Matters:</strong> ${data.roadmap.why}`;
      }
      if (roadmapHow) {
        roadmapHow.innerHTML = `<strong>Employability Impact:</strong> ${data.roadmap.how}`;
      }
    }

    const trendSummary = document.getElementById("trend-summary");
    if (trendSummary && data.trend) {
      trendSummary.textContent = data.trend.summary;
    }

    const cvScore = document.getElementById("cv-score");
    if (cvScore && data.cv_score !== undefined) {
      cvScore.textContent = data.cv_score;
    }
    const breakdown = document.getElementById("cv-breakdown");
    if (breakdown && data.cv_breakdown) {
      breakdown.innerHTML = "";
      Object.entries(data.cv_breakdown).forEach(([key, value]) => {
        const div = document.createElement("div");
        div.className = "score-item";
        div.innerHTML = `<div class="score-metric">${key}</div><div class="score-number">${value}</div>`;
        breakdown.appendChild(div);
      });
    }

    if (data.improvements) {
      const resumeList = document.getElementById("improve-resume");
      if (resumeList) {
        resumeList.innerHTML = "";
        const list = data.improvements.resume_level.length
          ? data.improvements.resume_level
          : ["No resume structure gaps detected."];
        list.forEach((item) => {
          const li = document.createElement("li");
          li.textContent = item;
          resumeList.appendChild(li);
        });
      }

      const skillList = document.getElementById("improve-skills");
      if (skillList) {
        skillList.innerHTML = "";
        const list = data.improvements.skill_level.length
          ? data.improvements.skill_level
          : ["No immediate skill gaps detected."];
        list.forEach((item) => {
          const li = document.createElement("li");
          li.textContent = item;
          skillList.appendChild(li);
        });
      }

      const projectList = document.getElementById("improve-projects");
      if (projectList) {
        projectList.innerHTML = "";
        const list = data.improvements.project_level.length
          ? data.improvements.project_level
          : ["No project gaps detected."];
        list.forEach((item) => {
          const li = document.createElement("li");
          li.textContent = item;
          projectList.appendChild(li);
        });
      }
    }

    const links = document.getElementById("links");
    links.innerHTML = "";
    data.opportunities.forEach((opp) => {
      const div = document.createElement("div");
      div.className = "link-item";
      div.innerHTML = `
        <div class="opportunity-title">${opp.title}</div>
        <div class="opportunity-meta">Platform: ${opp.platform}</div>
        ${opp.reason ? `<div class="opportunity-reason">${opp.reason}</div>` : ""}
        <a class="opportunity-cta" href="${opp.url}" target="_blank" rel="noopener">View & Apply</a>
      `;
      links.appendChild(div);
    });

    result.classList.remove("hidden");
  } catch (err) {
    console.error("Prediction error", err);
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
        const formData = new FormData(form);
        res = await fetch("/api/report", {
          method: "POST",
          body: formData
        });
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
      console.error("Report error", err);
      errorBox.textContent = err.message;
      errorBox.classList.remove("hidden");
    }
  });
}

if (downloadCareerBtn) {
  downloadCareerBtn.addEventListener("click", async () => {
    try {
      const latest = window.latestAnalysis;
      if (!latest) {
        throw new Error("Run a recommendation first to generate the report.");
      }

      const education = document.getElementById("education").value.trim();
      const skills = document.getElementById("skills").value.trim();
      const payload = {
        education,
        skills,
        predicted_domain: latest.domain,
        why: latest.why || [],
        skill_gap: latest.mentor?.extra_skills || {},
        roadmap: latest.mentor?.roadmap || {},
        videos: latest.mentor?.resources || {},
        projects: latest.mentor?.projects || {},
        study_plan: latest.mentor?.timeline || {},
      };

      const res = await fetch("/generate-report", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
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
      console.error("Career report error", err);
      errorBox.textContent = err.message;
      errorBox.classList.remove("hidden");
    }
  });
}
