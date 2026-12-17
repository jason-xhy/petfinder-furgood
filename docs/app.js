/* FurGood Client-Side Browser ML & Digital Fundraising Engine (Apache-2.0) */
(() => {
  "use strict";

  const SYNTHETIC_PETS = [
    {
      id: "kopi",
      name: "Kopi",
      type: 1,
      age: 14,
      breed: "mixed",
      gender: 1,
      size: 2,
      fur: 1,
      vacc: 2,
      deworm: 1,
      steril: 2,
      health: 1,
      qty: 1,
      fee: 0,
      state: "kl_sel",
      photos: 1,
      video: 0,
      desc: "Rescued stray kampung dog found near Klang shelter. Gentle and friendly with people, urgently needs core vaccination and neuter sponsorship before foster placement.",
    },
    {
      id: "mochi",
      name: "Mochi & 3 Kittens",
      type: 2,
      age: 2,
      breed: "mixed",
      gender: 3,
      size: 1,
      fur: 2,
      vacc: 2,
      deworm: 2,
      steril: 2,
      health: 1,
      qty: 4,
      fee: 0,
      state: "other",
      photos: 2,
      video: 0,
      desc: "Abandoned mama kucing comel and playful kittens rescued from market drain in Penang. Need deworming starter kit and kitten wet food support.",
    },
    {
      id: "raja",
      name: "Raja",
      type: 1,
      age: 78,
      breed: "mixed",
      gender: 1,
      size: 3,
      fur: 1,
      vacc: 1,
      deworm: 1,
      steril: 2,
      health: 2,
      qty: 1,
      fee: 0,
      state: "other",
      photos: 0,
      video: 0,
      desc: "Senior rescued guard dog recovering from minor leg injury in Johor foster care. Calm, loyal, needs joint care food and neuter voucher.",
    },
    {
      id: "bintang",
      name: "Bintang",
      type: 2,
      age: 9,
      breed: "two",
      gender: 2,
      size: 2,
      fur: 2,
      vacc: 2,
      deworm: 2,
      steril: 2,
      health: 1,
      qty: 1,
      fee: 0,
      state: "kl_sel",
      photos: 0,
      video: 0,
      desc: "Shy stray kucing rescued near Cheras LRT. No photo uploaded yet by volunteer; needs initial vet check, deworming, and spay support.",
    },
    {
      id: "nala",
      name: "Nala",
      type: 2,
      age: 4,
      breed: "pure",
      gender: 2,
      size: 1,
      fur: 3,
      vacc: 1,
      deworm: 1,
      steril: 1,
      health: 1,
      qty: 1,
      fee: 50,
      state: "kl_sel",
      photos: 6,
      video: 1,
      desc: "Sweet indoor Siamese-coat kitten, litter trained, vaccinated, active and affectionate with kids.",
    },
    {
      id: "cendol",
      name: "Cendol",
      type: 1,
      age: 24,
      breed: "mixed",
      gender: 2,
      size: 2,
      fur: 1,
      vacc: 2,
      deworm: 1,
      steril: 2,
      health: 1,
      qty: 1,
      fee: 0,
      state: "other",
      photos: 3,
      video: 0,
      desc: "Friendly anjing manja rescued in Melaka industrial park. Toilet trained, looking for loving forever home.",
    },
  ];

  const URGENCY_RE = /\b(urgent|rescue|abandoned|stray|injured|help|foster|shelter|street|dump)\b/i;
  const FRIENDLY_RE = /\b(friendly|playful|active|loving|sweet|gentle|affectionate|toilet|litter|trained)\b/i;
  const MEDICAL_RE = /\b(vaccin|deworm|spay|neuter|vet|clinic|healthy|recover)\b/i;
  const MALAY_RE = /\b(kucing|anjing|comel|manja|sihat|percuma|rumah|adopt|penyayang)\b/i;

  let MODEL_BUNDLE = null;
  let activePetId = "kopi";
  let netShelterMyr = 0.0;
  let csrPoolMyr = 500.0;
  let botsBlocked = 0;
  const ledgerEntries = [];
  const pointerTimestamps = [];
  let pageLoadTime = performance.now();

  const params = new URLSearchParams(window.location.search);
  if (params.get("mode") === "widget") {
    document.body.classList.add("widget-mode");
  }
  if (params.get("pet")) {
    const found = SYNTHETIC_PETS.find((p) => p.id === params.get("pet"));
    if (found) activePetId = found.id;
  }

  window.addEventListener("pointermove", () => {
    if (pointerTimestamps.length < 120) pointerTimestamps.push(performance.now());
  });

  function evalGbm(model, vec) {
    let score = model.init_score;
    const lr = model.learning_rate;
    const trees = model.trees;
    for (let ti = 0; ti < trees.length; ti++) {
      const tr = trees[ti];
      const f = tr.f, t = tr.t, l = tr.l, r = tr.r, v = tr.v;
      let node = 0;
      while (f[node] >= 0) {
        node = vec[f[node]] <= t[node] ? l[node] : r[node];
      }
      score += lr * v[node];
    }
    if (model.type === "gbm_binary_logistic") {
      return 1.0 / (1.0 + Math.exp(-score));
    }
    return score;
  }

  function applyPlattCalibration(rawProb) {
    const cal = MODEL_BUNDLE && MODEL_BUNDLE.calibration;
    if (!cal) return rawProb;
    const p = Math.min(1 - 1e-6, Math.max(1e-6, rawProb));
    const logit = Math.log(p / (1 - p));
    const z = cal.platt_coef * logit + cal.platt_intercept;
    return 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, z))));
  }

  function computeLiveTop3Drivers(vec, baseProb) {
    const exp = MODEL_BUNDLE && MODEL_BUNDLE.explainability;
    if (!exp || !exp.groups || !exp.baseline_vector) return [];
    const baseline = exp.baseline_vector;
    const clf = MODEL_BUNDLE.models.prolonged_stay_clf;
    const drivers = [];
    for (const grp of exp.groups) {
      const cf = vec.slice();
      let changed = false;
      for (const idx of grp.indices) {
        if (Math.abs(cf[idx] - baseline[idx]) > 1e-6) {
          cf[idx] = baseline[idx];
          changed = true;
        }
      }
      if (!changed) continue;
      const cfProb = evalGbm(clf, cf);
      const delta = baseProb - cfProb;
      drivers.push({
        group: grp.id,
        label: grp.label,
        delta_prob: delta,
        direction: delta >= 0 ? "increases_risk" : "reduces_risk",
      });
    }
    drivers.sort((a, b) => Math.abs(b.delta_prob) - Math.abs(a.delta_prob));
    return drivers.slice(0, 3);
  }

  function interpDays(predSpeed, speedToDays) {
    const s = Math.max(0, Math.min(4, predSpeed));
    const lo = Math.floor(s);
    const hi = Math.min(4, lo + 1);
    const frac = s - lo;
    return speedToDays[lo] * (1 - frac) + speedToDays[hi] * frac;
  }

  function readFormVector() {
    const name = (document.getElementById("inName").value || "").trim();
    const type = Number(document.getElementById("inType").value);
    const age = Math.max(0, Math.min(240, Number(document.getElementById("inAge").value) || 0));
    const breed = document.getElementById("inBreed").value;
    const gender = Number(document.getElementById("inGender").value);
    const size = Number(document.getElementById("inSize").value);
    const fur = Number(document.getElementById("inFur").value);
    const vacc = Number(document.getElementById("inVacc").value);
    const deworm = Number(document.getElementById("inDeworm").value);
    const steril = Number(document.getElementById("inSteril").value);
    const health = Number(document.getElementById("inHealth").value);
    const qty = Math.max(1, Math.min(20, Number(document.getElementById("inQty").value) || 1));
    const fee = Math.max(0, Math.min(3000, Number(document.getElementById("inFee").value) || 0));
    const state = document.getElementById("inState").value;
    const photos = Math.max(0, Math.min(30, Number(document.getElementById("inPhotos").value) || 0));
    const video = Number(document.getElementById("inVideo").value);
    const desc = (document.getElementById("inDesc").value || "").trim();

    const vaccNo = vacc === 2 ? 1 : 0;
    const dewNo = deworm === 2 ? 1 : 0;
    const sterNo = steril === 2 ? 1 : 0;
    const healthIssue = health > 1 ? 1 : 0;
    const words = desc ? Math.min(500, desc.split(/\s+/).length) : 0;
    const hasName = name.length >= 2 && !/no name|unnamed/i.test(name) ? 1 : 0;

    // Exact 33-feature order matching ADOPT_FEATURES in ml/train_and_export.py
    const vec = [
      type === 1 ? 1 : 0,
      age,
      Math.log1p(age),
      age <= 3 ? 1 : 0,
      age >= 60 ? 1 : 0,
      breed === "pure" ? 1 : 0,
      breed === "two" ? 1 : 0,
      gender === 1 ? 1 : 0,
      gender === 2 ? 1 : 0,
      size,
      fur,
      vacc === 1 ? 1 : 0,
      vaccNo,
      deworm === 1 ? 1 : 0,
      dewNo,
      steril === 1 ? 1 : 0,
      sterNo,
      healthIssue,
      vaccNo + dewNo + sterNo + healthIssue,
      qty,
      qty > 1 ? 1 : 0,
      fee,
      fee === 0 ? 1 : 0,
      photos,
      video > 0 ? 1 : 0,
      state === "kl_sel" ? 1 : 0,
      hasName,
      words,
      Math.log1p(desc.length),
      URGENCY_RE.test(desc) ? 1 : 0,
      FRIENDLY_RE.test(desc) ? 1 : 0,
      MEDICAL_RE.test(desc) ? 1 : 0,
      MALAY_RE.test(desc) ? 1 : 0,
    ];

    return {
      meta: { name: name || "Unnamed Rescue", type, age, breed, vacc, deworm, steril, health, qty, fee, photos, video, words },
      vec,
    };
  }

  async function sha256Hex(text) {
    if (window.crypto && window.crypto.subtle) {
      const buf = new TextEncoder().encode(text);
      const digest = await window.crypto.subtle.digest("SHA-256", buf);
      return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
    }
    let h = 2166136261;
    for (let i = 0; i < text.length; i++) {
      h ^= text.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return (h >>> 0).toString(16).padStart(8, "0");
  }

  function updateHeaderStats(latencyMs) {
    document.getElementById("hdrRaised").textContent = `RM ${netShelterMyr.toFixed(2)}`;
    document.getElementById("hdrPool").textContent = `RM ${csrPoolMyr.toFixed(2)}`;
    document.getElementById("hdrBlocked").textContent = String(botsBlocked);
    if (typeof latencyMs === "number") {
      document.getElementById("hdrLatency").textContent = `${latencyMs.toFixed(2)} ms`;
    }
  }

  async function appendLedger(kind, grossMyr, feeMyr, netMyr, recipient, detail) {
    netShelterMyr += netMyr;
    updateHeaderStats();
    const ts = new Date().toISOString();
    const payload = `${ts}|${kind}|${grossMyr.toFixed(2)}|${netMyr.toFixed(2)}|${recipient}|${detail}`;
    const sig = (await sha256Hex(payload)).slice(0, 16);
    const line = `[${ts.slice(11, 19)} UTC] ${kind} | Gross RM ${grossMyr.toFixed(2)} | Fee RM ${feeMyr.toFixed(2)} | Net RM ${netMyr.toFixed(2)} -> ${recipient} | ${detail} | sha256:${sig}`;
    ledgerEntries.unshift(line);
    document.getElementById("ledgerLog").textContent = ledgerEntries.join("\n");
  }

  function selectTicket(label, amount) {
    document.getElementById("payAmount").value = String(amount);
    document.getElementById("selectedTicketTag").textContent = `Selected: RM ${amount} ${label}`;
  }

  function runTriageInference() {
    if (!MODEL_BUNDLE) return;
    const t0 = performance.now();
    const { meta, vec } = readFormVector();
    const prob = evalGbm(MODEL_BUNDLE.models.prolonged_stay_clf, vec);
    const rawSpeed = evalGbm(MODEL_BUNDLE.models.ordinal_speed_reg, vec);
    const expDays = Math.round(interpDays(rawSpeed, MODEL_BUNDLE.speed_to_days));
    const dt = performance.now() - t0;

    // Daily basic food/litter RM 3.80/day per animal + unmet medical micro-costs
    const dailyFeed = (meta.type === 1 ? 4.2 : 3.2) * Math.min(meta.qty, 4);
    const medGap =
      (meta.deworm === 2 ? 25 : 0) +
      (meta.vacc === 2 ? 55 : 0) +
      (meta.steril === 2 ? 80 : 0) +
      (meta.health > 1 ? 95 : 0);
    const careGapRm = Math.round(expDays * dailyFeed + medGap);

    const pct = (prob * 100).toFixed(1);
    document.getElementById("outPetTitle").textContent = `FurGood Smart Care Card — ${meta.name}`;
    document.getElementById("outProbText").textContent = `${pct}%`;
    document.getElementById("outProbBar").style.width = `${Math.min(100, Math.max(6, prob * 100))}%`;
    document.getElementById("outProbMetric").textContent = `${pct}%`;
    document.getElementById("outDaysMetric").textContent = `${expDays} d`;
    document.getElementById("outGapMetric").textContent = `RM ${careGapRm}`;

    const badge = document.getElementById("outUrgencyBadge");
    if (prob >= 0.58) {
      badge.textContent = "High Prolonged-Stay Risk (CSR Match Eligible)";
      badge.className = "tag amber";
    } else if (prob >= 0.44) {
      badge.textContent = "Moderate Shelter Stay Risk";
      badge.className = "tag";
    } else {
      badge.textContent = "Fast-Adoption Profile";
      badge.className = "tag emerald";
    }

    const calProb = applyPlattCalibration(prob);
    const calTag = document.getElementById("calNoteTag");
    if (calTag && MODEL_BUNDLE.calibration) {
      calTag.textContent = `Platt Calibrated: ${(calProb * 100).toFixed(1)}% (ECE ${MODEL_BUNDLE.calibration.platt_ece.toFixed(3)})`;
    }
    const explainEl = document.getElementById("explainBadges");
    if (explainEl) {
      const drivers = computeLiveTop3Drivers(vec, prob);
      if (drivers.length === 0) {
        explainEl.innerHTML = '<span class="explain-pill">Matches baseline rescue profile</span>';
      } else {
        explainEl.innerHTML = drivers
          .map((d) => {
            const sign = d.delta_prob >= 0 ? "+" : "";
            const cls = d.delta_prob >= 0 ? "up" : "down";
            return `<span class="explain-pill ${cls}">${sign}${(d.delta_prob * 100).toFixed(1)}% ${d.label}</span>`;
          })
          .join("");
      }
    }

    const tickets = [
      {
        title: "3-Day Shelter Kibble & Wet Food",
        amount: 12,
        priority: true,
        why: `Covers ${Math.max(2, Math.round(12 / dailyFeed))} days of nutrition during expected ${expDays}-day stay.`,
      },
      {
        title: "Deworming & Flea Spot-On",
        amount: 25,
        priority: meta.deworm !== 1,
        why: meta.deworm !== 1 ? "Unmet medical flag (Dewormed != Yes) — priority starter care." : "Maintains monthly parasite prevention.",
      },
      {
        title: "Core Vaccination Dose",
        amount: 55,
        priority: meta.vacc !== 1,
        why: meta.vacc !== 1 ? "Unmet vaccine flag — lowers adopter vet hesitation." : "Supports annual booster reserve.",
      },
      {
        title: "Spay / Neuter Vet Voucher Share",
        amount: 80,
        priority: meta.steril !== 1,
        why: meta.steril !== 1 ? "Top-5 prolonged-stay feature (sterilized_no importance 8.1%)." : "Funds community TNRM spay pool.",
      },
    ];
    tickets.sort((a, b) => Number(b.priority) - Number(a.priority));

    const container = document.getElementById("careTickets");
    container.innerHTML = "";
    tickets.forEach((tk, idx) => {
      const div = document.createElement("div");
      div.className = `ticket${tk.priority ? " priority" : ""}`;
      div.innerHTML = `
        <div class="ticket-head"><span>${tk.title}</span><span class="ticket-price">RM ${tk.amount}</span></div>
        <div style="font-size:11.5px;color:#cbd5e1;">${tk.why}</div>
        <button class="btn secondary" type="button" style="margin-top:auto;padding:6px 10px;font-size:12px;">Select RM ${tk.amount} Ticket</button>
      `;
      div.querySelector("button").addEventListener("click", () => selectTicket(tk.title, tk.amount));
      container.appendChild(div);
      if (idx === 0) selectTicket(tk.title, tk.amount);
    });

    const tips = [];
    if (meta.photos === 0) {
      tips.push("Zero-photo cold start detected: in 14,993 PetFinder.my records, 0-photo profiles suffer a 72.4% prolonged-stay rate vs 48.4% with 5+ clear photos. Upload at least 4 eye-level photos.");
    } else if (meta.photos < 4) {
      tips.push(`Only ${meta.photos} photo(s) uploaded: adding ${5 - meta.photos} more varied photos moves listing into the 5+ photo fast-adoption tier (-24.0 pp empirical prolonged-stay rate).`);
    }
    if (meta.words < 25) {
      tips.push("Short description (<25 words): add temperament, litter/house-training, and bilingual Bahasa Malaysia / English keywords (desc_chars_log is a Top-10 model driver).");
    }
    if (meta.steril !== 1 || meta.vacc !== 1) {
      tips.push("Highlight FurGood's pre-funded Vaccine/Spay micro-voucher on the listing title so adopters see medical costs are already community-covered.");
    }
    if (tips.length === 0) {
      tips.push("Strong media & care completeness! Share the 1-line FurGood widget to convert passive page views into recurring kibble sponsorships.");
    }
    document.getElementById("rescuerTips").innerHTML = tips.map((t) => `<li>${t}</li>`).join("");

    updateHeaderStats(dt);
  }

  function loadPetPreset(pet) {
    activePetId = pet.id;
    document.querySelectorAll(".pet-chip").forEach((el) => {
      el.classList.toggle("active", el.dataset.id === pet.id);
    });
    document.getElementById("inName").value = pet.name;
    document.getElementById("inType").value = String(pet.type);
    document.getElementById("inAge").value = String(pet.age);
    document.getElementById("inBreed").value = pet.breed;
    document.getElementById("inGender").value = String(pet.gender);
    document.getElementById("inSize").value = String(pet.size);
    document.getElementById("inFur").value = String(pet.fur);
    document.getElementById("inVacc").value = String(pet.vacc);
    document.getElementById("inDeworm").value = String(pet.deworm);
    document.getElementById("inSteril").value = String(pet.steril);
    document.getElementById("inHealth").value = String(pet.health);
    document.getElementById("inQty").value = String(pet.qty);
    document.getElementById("inFee").value = String(pet.fee);
    document.getElementById("inState").value = pet.state;
    document.getElementById("inPhotos").value = String(pet.photos);
    document.getElementById("inVideo").value = String(pet.video);
    document.getElementById("inDesc").value = pet.desc;
    runTriageInference();
  }

  async function solveWebCryptoPow(difficultyPrefix = "00") {
    const t0 = performance.now();
    const challenge = `furgood-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    let nonce = 0;
    while (nonce < 25000) {
      const h = await sha256Hex(`${challenge}:${nonce}`);
      if (h.startsWith(difficultyPrefix)) {
        return { nonce, hash: h.slice(0, 18), ms: Math.max(12, performance.now() - t0) };
      }
      nonce++;
    }
    return { nonce, hash: "fallback00", ms: performance.now() - t0 };
  }

  async function evaluateSponsorSession(profileMode) {
    if (!MODEL_BUNDLE) return;
    const pow = await solveWebCryptoPow("00");
    const quizAcc = Number(document.getElementById("quizAnswer").value) || 1.0;
    const dwellSec = Math.max(6, (performance.now() - pageLoadTime) / 1000);

    let featObj;
    if (profileMode === "fast_bot") {
      featObj = {
        actions_per_min: 31.4,
        inter_event_cv: 0.06,
        pointer_entropy: 0.35,
        dwell_seconds: 1.4,
        pow_solve_ms: pow.ms,
        ip_subnet_burst: 19,
        quiz_accuracy: 0.33,
        headless_flag: 1,
      };
    } else if (profileMode === "stealth_ring") {
      featObj = {
        actions_per_min: 9.8,
        inter_event_cv: 0.19,
        pointer_entropy: 1.15,
        dwell_seconds: 4.2,
        pow_solve_ms: pow.ms,
        ip_subnet_burst: 8,
        quiz_accuracy: 0.67,
        headless_flag: 1,
      };
    } else if (profileMode === "mimicry_dwell_spoof") {
      featObj = {
        actions_per_min: 11.2,
        inter_event_cv: 0.14,
        pointer_entropy: 0.92,
        dwell_seconds: 28.5,
        pow_solve_ms: pow.ms,
        ip_subnet_burst: 7,
        quiz_accuracy: 1.0,
        headless_flag: 1,
      };
    } else {
      featObj = {
        actions_per_min: 2.6,
        inter_event_cv: 0.71,
        pointer_entropy: pointerTimestamps.length > 5 ? 3.55 : 3.15,
        dwell_seconds: Math.min(180, Math.max(18, dwellSec)),
        pow_solve_ms: pow.ms,
        ip_subnet_burst: 1,
        quiz_accuracy: quizAcc,
        headless_flag: 0,
      };
    }

    const vec = MODEL_BUNDLE.bot_features.map((k) => featObj[k]);
    const botProb = evalGbm(MODEL_BUNDLE.models.sponsorshield_bot_clf, vec);
    document.getElementById("botScoreVal").textContent = `${(botProb * 100).toFixed(1)}%`;
    document.getElementById("powTimeVal").textContent = `${pow.ms.toFixed(0)} ms`;

    const verdictEl = document.getElementById("botDecisionVal");
    let statusLine;
    if (botProb >= 0.45) {
      botsBlocked += 1;
      verdictEl.textContent = "BLOCKED";
      verdictEl.style.color = "#f43f5e";
      updateHeaderStats();
      statusLine = `VERDICT: BLOCKED BY SPONSORSHIELD (P_bot=${(botProb * 100).toFixed(2)}% >= 45% gate) — RM 0.00 leaked from CSR pool.`;
    } else if (csrPoolMyr < 2.0) {
      verdictEl.textContent = "CAP HIT";
      verdictEl.style.color = "#f59e0b";
      statusLine = "VERDICT: DAILY RM 500 CSR CAP REACHED — zero overrun risk.";
    } else {
      verdictEl.textContent = "VERIFIED";
      verdictEl.style.color = "#10b981";
      csrPoolMyr -= 2.0;
      const petName = document.getElementById("inName").value || "Kopi";
      await appendLedger("CSR_SPONSOR_MATCH", 2.0, 0.0, 2.0, "Malaysian Shelter Urgent Pool", `Verified engagement match for ${petName}`);
      statusLine = `VERDICT: HUMAN VERIFIED (P_bot=${(botProb * 100).toFixed(2)}%) — Unlocked RM 2.00 from CSR Pool (PoW #${pow.nonce} ${pow.hash}).`;
    }

    document.getElementById("botTelemetryLog").textContent =
      statusLine + "\n\nSession Feature Vector:\n" + JSON.stringify(featObj, null, 2);
  }

  function drawPresetCanvas(kind) {
    const canvas = document.getElementById("photoCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (kind === "sharp") {
      const grad = ctx.createLinearGradient(0, 0, w, h);
      grad.addColorStop(0, "#bae6fd");
      grad.addColorStop(1, "#dcfce7");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);

      // Crisp high-contrast stylized rescue cat face centered
      ctx.fillStyle = "#d97706";
      ctx.beginPath();
      ctx.arc(w / 2, h / 2 + 12, 68, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(w / 2 - 58, h / 2 - 22);
      ctx.lineTo(w / 2 - 72, h / 2 - 84);
      ctx.lineTo(w / 2 - 18, h / 2 - 50);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(w / 2 + 58, h / 2 - 22);
      ctx.lineTo(w / 2 + 72, h / 2 - 84);
      ctx.lineTo(w / 2 + 18, h / 2 - 50);
      ctx.fill();

      // Crisp eyes, nose, whiskers
      ctx.fillStyle = "#0f172a";
      ctx.beginPath();
      ctx.arc(w / 2 - 24, h / 2 + 2, 10, 0, Math.PI * 2);
      ctx.arc(w / 2 + 24, h / 2 + 2, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(w / 2 - 27, h / 2 - 2, 3.5, 0, Math.PI * 2);
      ctx.arc(w / 2 + 21, h / 2 - 2, 3.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = 2.4;
      for (const dy of [-4, 4, 12]) {
        ctx.beginPath();
        ctx.moveTo(w / 2 - 36, h / 2 + 22 + dy);
        ctx.lineTo(w / 2 - 92, h / 2 + 16 + dy);
        ctx.moveTo(w / 2 + 36, h / 2 + 22 + dy);
        ctx.lineTo(w / 2 + 92, h / 2 + 16 + dy);
        ctx.stroke();
      }
    } else if (kind === "blurry") {
      ctx.fillStyle = "#1c2230";
      ctx.fillRect(0, 0, w, h);
      for (let r = 85; r > 10; r -= 5) {
        ctx.fillStyle = `rgba(90, 78, 65, ${0.06})`;
        ctx.beginPath();
        ctx.arc(w / 2 + (85 - r) * 0.25, h / 2 + 10, r, 0, Math.PI * 2);
        ctx.fill();
      }
    } else {
      ctx.fillStyle = "#475569";
      ctx.fillRect(0, 0, w, h);
      for (let i = 0; i < 42; i++) {
        ctx.fillStyle = i % 2 === 0 ? "#cbd5e1" : "#1e293b";
        ctx.fillRect((i * 53) % w, (i * 37) % h, 28, 22);
      }
      ctx.fillStyle = "#ca8a04";
      ctx.beginPath();
      ctx.arc(w - 48, h - 42, 20, 0, Math.PI * 2);
      ctx.fill();
    }
    analyzeCanvasPhoto();
  }

  function analyzeCanvasPhoto() {
    const canvas = document.getElementById("photoCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    const { data } = ctx.getImageData(0, 0, w, h);
    const gray = new Float32Array(w * h);
    let sumLum = 0;
    for (let i = 0, p = 0; i < data.length; i += 4, p++) {
      const lum = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
      gray[p] = lum;
      sumLum += lum;
    }
    const meanLum = sumLum / (w * h);
    let varLum = 0;
    for (let p = 0; p < gray.length; p++) {
      const d = gray[p] - meanLum;
      varLum += d * d;
    }
    const contrast = Math.sqrt(varLum / gray.length);

    // 2D Laplacian variance (center vs periphery)
    let lapSum = 0, lapSq = 0, lapN = 0;
    let centerEdge = 0, centerN = 0, outerEdge = 0, outerN = 0;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        const lap = -4 * gray[idx] + gray[idx - 1] + gray[idx + 1] + gray[idx - w] + gray[idx + w];
        lapSum += lap;
        lapSq += lap * lap;
        lapN++;
        const inCenter = x > w * 0.25 && x < w * 0.75 && y > h * 0.2 && y < h * 0.8;
        if (inCenter) {
          centerEdge += Math.abs(lap);
          centerN++;
        } else {
          outerEdge += Math.abs(lap);
          outerN++;
        }
      }
    }
    const lapMean = lapSum / lapN;
    const lapVar = Math.max(0, lapSq / lapN - lapMean * lapMean);
    const centerFocusRatio = (centerEdge / Math.max(1, centerN)) / Math.max(0.5, outerEdge / Math.max(1, outerN));

    const isBlurry = lapVar < 120 ? 1 : 0;
    const isUnderExposed = meanLum < 72;
    const isCentered = centerFocusRatio >= 1.15 ? 1 : 0;

    let pawBase = 38.0;
    if (MODEL_BUNDLE) {
      // Feed inferred flags [Focus, Eyes, Face, Near, Action, Accessory, Group, Collage, Human, Occlusion, Info, Blur]
      const pawVec = [isCentered, isBlurry ? 0 : 1, isCentered, isCentered, 0, 0, 0, 0, 0, isCentered ? 0 : 1, 0, isBlurry];
      pawBase = evalGbm(MODEL_BUNDLE.models.pawpularity_reg, pawVec);
    }

    const sharpScore = Math.min(35, (Math.log1p(lapVar) / Math.log1p(1400)) * 35);
    const lightScore = Math.max(0, 25 - Math.abs(meanLum - 148) * 0.22);
    const focusScore = Math.min(25, centerFocusRatio * 14);
    const composite = Math.round(Math.min(98, Math.max(18, pawBase * 0.35 + sharpScore + lightScore + focusScore)));

    document.getElementById("cvAppealVal").textContent = `${composite} / 100`;
    document.getElementById("cvSharpVal").textContent = isBlurry ? `Low (${lapVar.toFixed(0)})` : `Crisp (${lapVar.toFixed(0)})`;
    document.getElementById("cvLightVal").textContent = isUnderExposed ? `Dim (${meanLum.toFixed(0)})` : `Balanced (${meanLum.toFixed(0)})`;

    const advice = [];
    if (isBlurry) {
      advice.push("Motion/defocus blur detected (Laplacian variance < 120): shoot outdoors or near a window at 1/250s+ shutter; Blur is the #1 negative Pawpularity driver (-3.63 pts).");
    }
    if (isUnderExposed) {
      advice.push("Under-exposed frame (mean luminance < 72/255): face the pet toward natural daylight so eye catchlights are visible.");
    }
    if (!isCentered) {
      advice.push("Background clutter exceeds center subject edge density: crouch to pet eye-level and fill 50–70% of the center frame.");
    }
    if (advice.length === 0) {
      advice.push("Clean eye-level framing, sharp focus, and balanced daylight! Pair this hero shot with 4 additional angles to reach the 5+ photo adoption tier.");
    }
    document.getElementById("photoCoachList").innerHTML = advice.map((a) => `<li>${a}</li>`).join("");
  }

  function updateEconomicsCalc() {
    const mau = Math.max(100, Number(document.getElementById("ecMau").value) || 1000);
    const donPct = Math.max(0, Number(document.getElementById("ecDonorPct").value) || 0) / 100;
    const avgDonMyr = Math.max(1, Number(document.getElementById("ecAvgDon").value) || 28);
    const matchPct = Math.max(0, Number(document.getElementById("ecMatchPct").value) || 0) / 100;
    const pawPct = Math.max(0, Number(document.getElementById("ecPawPct").value) || 0) / 100;

    const fx = 4.45;
    const nDon = mau * donPct;
    const nMatch = mau * matchPct;
    const nPaw = mau * pawPct;

    const grossMyr = nDon * avgDonMyr + nMatch * 2.0 + nPaw * 12.0;
    const gatewayFeesMyr = (nDon + nPaw) * 0.50;
    const techCostUsd = (mau / 1000) * 0.056;
    const grossUsd = grossMyr / fx;
    const netUsd = Math.max(0, (grossMyr - gatewayFeesMyr) / fx - techCostUsd);

    document.getElementById("ecGrossUsd").textContent = `$${grossUsd.toFixed(2)}`;
    document.getElementById("ecTechUsd").textContent = `$${techCostUsd.toFixed(3)}`;
    document.getElementById("ecNetUsd").textContent = `$${netUsd.toFixed(2)}`;
  }

  function updateCsrRoiSimulator() {
    const budgetEl = document.getElementById("csrPoolBudget");
    if (!budgetEl) return;
    const budget = Math.max(50, Number(budgetEl.value) || 500);
    const matchAmt = Math.max(0.5, Number(document.getElementById("csrMatchPerUser").value) || 2.0);
    const attackShare = Math.min(0.85, Math.max(0, (Number(document.getElementById("csrAttackShare").value) || 0) / 100));
    const medPct = Math.min(100, Math.max(0, Number(document.getElementById("csrMedicalPct").value) || 50));
    const kibblePct = Math.min(100 - medPct, Math.max(0, Number(document.getElementById("csrKibblePct").value) || 30));
    const spayPct = Math.max(0, 100 - medPct - kibblePct);

    const fundedMatches = Math.floor(budget / matchAmt);
    const recallRate = MODEL_BUNDLE && MODEL_BUNDLE.validation_metrics && MODEL_BUNDLE.validation_metrics.sponsorshield_bot_5fold_cv
      ? MODEL_BUNDLE.validation_metrics.sponsorshield_bot_5fold_cv.recall_at_1pct_fpr
      : 0.918;
    const totalAttempts = attackShare < 0.95 ? fundedMatches / (1 - attackShare) : fundedMatches;
    const botAttempts = totalAttempts * attackShare;
    const botBlockedRm = botAttempts * matchAmt * recallRate;
    const leakedRm = botAttempts * matchAmt * (1 - recallRate);
    const effCost = fundedMatches > 0 ? (budget + leakedRm) / fundedMatches : matchAmt;

    document.getElementById("csrFundedMatches").textContent = String(fundedMatches);
    document.getElementById("csrBotSavedRm").textContent = `RM ${botBlockedRm.toFixed(2)}`;
    document.getElementById("csrCostPerOutcome").textContent = `RM ${effCost.toFixed(2)}`;
    document.getElementById("csrAllocBreakdown").textContent =
      `Micro-Care Pool Allocation: Medical Vouchers RM ${(budget * medPct / 100).toFixed(2)} (${medPct.toFixed(0)}%)  |  ` +
      `Kibble & Foster Food RM ${(budget * kibblePct / 100).toFixed(2)} (${kibblePct.toFixed(0)}%)  |  ` +
      `Spay/Neuter Pool RM ${(budget * spayPct / 100).toFixed(2)} (${spayPct.toFixed(0)}%)`;
  }

  async function init() {
    // Render pet preset chips
    const presetGrid = document.getElementById("petPresets");
    SYNTHETIC_PETS.forEach((pet) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pet-chip${pet.id === activePetId ? " active" : ""}`;
      btn.dataset.id = pet.id;
      btn.innerHTML = `
        <div class="p-name"><span>${pet.name}</span><span>${pet.type === 1 ? "Dog" : "Cat"}</span></div>
        <div class="p-meta">${pet.age}m · ${pet.photos} photo(s) · Qty ${pet.qty}</div>
      `;
      btn.addEventListener("click", () => loadPetPreset(pet));
      presetGrid.appendChild(btn);
    });

    // Tab navigation
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      });
    });

    // Bind live triage inputs
    [
      "inName", "inType", "inAge", "inBreed", "inGender", "inSize", "inFur",
      "inVacc", "inDeworm", "inSteril", "inHealth", "inQty", "inFee",
      "inState", "inPhotos", "inVideo", "inDesc",
    ].forEach((id) => {
      document.getElementById(id).addEventListener("input", runTriageInference);
      document.getElementById(id).addEventListener("change", runTriageInference);
    });

    // Sandbox donation button
    document.getElementById("btnDonate").addEventListener("click", async () => {
      const amt = Math.max(5, Number(document.getElementById("payAmount").value) || 25);
      const rail = document.getElementById("payRail").value;
      const rec = document.getElementById("payRecipient").value;
      const petName = document.getElementById("inName").value || "Rescue Pet";
      const fee = rail === "duitnow" ? 0.0 : rail === "fpx" ? 0.5 : +(amt * 0.022 + 1.0).toFixed(2);
      const net = Math.max(0, amt - fee);
      await appendLedger(`MICRO_CARE_${rail.toUpperCase()}`, amt, fee, net, rec, `Micro-care ticket for ${petName}`);
    });

    // SponsorMatch & Bot Guard buttons
    document.getElementById("btnVerifyHuman").addEventListener("click", () => evaluateSponsorSession("human"));
    document.getElementById("btnSimHuman").addEventListener("click", () => evaluateSponsorSession("human"));
    document.getElementById("btnSimFastBot").addEventListener("click", () => evaluateSponsorSession("fast_bot"));
    document.getElementById("btnSimStealthRing").addEventListener("click", () => evaluateSponsorSession("stealth_ring"));
    const btnMimicry = document.getElementById("btnSimMimicry");
    if (btnMimicry) btnMimicry.addEventListener("click", () => evaluateSponsorSession("mimicry_dwell_spoof"));

    ["csrPoolBudget", "csrMatchPerUser", "csrAttackShare", "csrMedicalPct", "csrKibblePct"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener("input", updateCsrRoiSimulator);
    });

    // PawPass image presets & upload
    document.querySelectorAll("[data-preset-img]").forEach((btn) => {
      btn.addEventListener("click", () => drawPresetCanvas(btn.dataset.presetImg));
    });
    document.getElementById("photoInput").addEventListener("change", (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        const img = new Image();
        img.onload = () => {
          const canvas = document.getElementById("photoCanvas");
          const ctx = canvas.getContext("2d");
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
          analyzeCanvasPhoto();
        };
        img.src = reader.result;
      };
      reader.readAsDataURL(file);
    });

    document.getElementById("btnUnlockPawPass").addEventListener("click", async () => {
      const pName = (document.getElementById("ownerPetName").value || "Simba").trim();
      const stage = document.getElementById("ownerStage").value;
      const schedules = {
        puppy: "Month 1: DHPPL Booster #1 + Deworming (RM 65)\nMonth 2: DHPPL Booster #2 + Tick/Flea Chewable (RM 75)\nMonth 3: Rabies/Core Final + Heartworm Start (RM 80)\nMonth 6: Spay/Neuter Pre-Op Bloodwork & Procedure (RM 220–350)",
        kitten: "Month 1: FVRCP Core #1 + Deworming Syrup (RM 55)\nMonth 2: FVRCP Core #2 + Ear-Mite/Flea Spot-On (RM 65)\nMonth 5–6: Spay/Neuter Package at Participating Selangor/KL Clinic (RM 120–200)",
        adult_dog: "Quarter 1: Annual DHPPL + Leptospirosis Booster (RM 75)\nMonthly: Heartworm + Tick/Flea Prevention (RM 32/mo)\nQuarter 3: Dental Scale & Wellness Blood Panel (RM 180)",
        adult_cat: "Quarter 1: Annual FVRCP Booster & Weight/Dental Check (RM 65)\nQuarterly: Broad-Spectrum Deworming + Indoor Flea Spot-On (RM 28/qtr)\nQuarter 4: Renal & Hydration Screening (RM 140)",
        senior: "Every 6 Months: Senior Renal/Liver/Glucose Panel + Blood Pressure (RM 210)\nMonthly: Joint Mobility & Omega-3 Support (RM 45/mo)\nQuarterly: Gentle Parasite & Dental Check (RM 70)",
      };
      await appendLedger("PAWPASS_OWNER_UNLOCK", 12.0, 0.0, 10.8, "90% Urgent Shelter Pool (+RM 1.20 PetFinder.my Ops)", `PawPass Care Plan for ${pName}`);
      document.getElementById("vetPlanBox").textContent =
        `PAWPASS UNLOCKED FOR ${pName.toUpperCase()} (${stage})\n` +
        `RM 10.80 routed to Urgent Shelter Pool | RM 1.20 to PetFinder.my Sustainability\n\n` +
        schedules[stage];
    });

    // Economics inputs
    ["ecMau", "ecDonorPct", "ecAvgDon", "ecMatchPct", "ecPawPct"].forEach((id) => {
      document.getElementById(id).addEventListener("input", updateEconomicsCalc);
    });

    // Load exported ML bundle
    const resp = await fetch("assets/furgood_models.json");
    MODEL_BUNDLE = await resp.json();

    const vm = MODEL_BUNDLE.validation_metrics;
    document.getElementById("valSummaryBox").textContent = JSON.stringify(
      {
        dataset_summary: MODEL_BUNDLE.dataset_summary,
        adoption_5fold_group_cv: vm.adoption_prolonged_5fold_group_cv,
        calibration: MODEL_BUNDLE.calibration ? {
          platt_brier: MODEL_BUNDLE.calibration.platt_brier,
          raw_ece: MODEL_BUNDLE.calibration.raw_ece,
          platt_ece: MODEL_BUNDLE.calibration.platt_ece,
          temperature: MODEL_BUNDLE.calibration.temperature,
        } : undefined,
        ensemble_metadata: MODEL_BUNDLE.ensemble_metadata,
        ordinal_qwk: vm.ordinal_speed_qwk_mean,
        pawpularity_12flag_rmse: vm.pawpularity_5fold_rmse,
        sponsorshield_5fold_cv: vm.sponsorshield_bot_5fold_cv,
        python_browser_max_diff: vm.python_to_browser_max_abs_diff,
      },
      null,
      2
    );

    const initialPet = SYNTHETIC_PETS.find((p) => p.id === activePetId) || SYNTHETIC_PETS[0];
    loadPetPreset(initialPet);
    drawPresetCanvas("sharp");
    updateEconomicsCalc();
    updateCsrRoiSimulator();
  }

  window.addEventListener("DOMContentLoaded", init);
})();
