/* ── BigMart Sales Prediction — Frontend JS ── */

const API = "";   // Flask runs on same origin

// ── Chart defaults ────────────────────────────
Chart.defaults.color = "#64748b";
Chart.defaults.font.family = "'DM Mono', monospace";
Chart.defaults.font.size = 11;

const COLORS = [
  "#00d4ff","#10b981","#f59e0b","#ff6b35",
  "#7c3aed","#ef4444","#06b6d4","#84cc16",
  "#f472b6","#a78bfa","#34d399","#fb923c",
  "#22d3ee","#4ade80","#fbbf24","#f87171"
];

function gridLines() {
  return { color:"rgba(31,45,71,0.6)", drawBorder:false };
}

// ── Navigation ────────────────────────────────
document.querySelectorAll(".nav-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("page-" + btn.dataset.page).classList.add("active");
    if (btn.dataset.page === "data") loadSampleData();
    if (btn.dataset.page === "models") loadModels();
  });
});

// ── Dashboard ─────────────────────────────────
async function loadDashboard() {
  const res  = await fetch(API + "/api/dashboard");
  const data = await res.json();

  // KPIs
  document.getElementById("k-items").textContent   = data.kpis.total_items.toLocaleString("en-IN");
  document.getElementById("k-sales").textContent   = "₹" + Math.round(data.kpis.avg_sales).toLocaleString("en-IN");
  document.getElementById("k-outlets").textContent = data.kpis.num_outlets;
  document.getElementById("k-r2").textContent      = (data.kpis.best_r2 * 100).toFixed(1) + "%";
  document.getElementById("model-status").textContent = "Model Live · R² " + data.kpis.best_r2;

  // Sales by Item Type (horizontal bar)
  const typeEntries = Object.entries(data.sales_by_type).sort((a,b) => b[1]-a[1]).slice(0,10);
  new Chart(document.getElementById("chart-type"), {
    type:"bar",
    data:{
      labels: typeEntries.map(e => e[0]),
      datasets:[{ data:typeEntries.map(e=>e[1]), backgroundColor:COLORS, borderRadius:4 }]
    },
    options:{
      indexAxis:"y",
      plugins:{ legend:{display:false}, tooltip:{callbacks:{label:c=>"₹"+Math.round(c.raw).toLocaleString()}} },
      scales:{
        x:{ grid:gridLines(), ticks:{callback:v=>"₹"+Math.round(v/1000)+"K"} },
        y:{ grid:{display:false} }
      }
    }
  });

  // Outlet type donut
  const outEntries = Object.entries(data.outlet_counts);
  new Chart(document.getElementById("chart-outlet"), {
    type:"doughnut",
    data:{
      labels:outEntries.map(e=>e[0]),
      datasets:[{ data:outEntries.map(e=>e[1]), backgroundColor:COLORS, borderWidth:0, hoverOffset:6 }]
    },
    options:{
      cutout:"65%",
      plugins:{ legend:{position:"right", labels:{boxWidth:10, padding:16}} }
    }
  });

  // Fat content pie
  const fatEntries = Object.entries(data.fat_counts);
  new Chart(document.getElementById("chart-fat"), {
    type:"pie",
    data:{
      labels:fatEntries.map(e=>e[0]),
      datasets:[{ data:fatEntries.map(e=>e[1]), backgroundColor:["#10b981","#ff6b35"], borderWidth:0 }]
    },
    options:{ plugins:{ legend:{position:"bottom", labels:{boxWidth:10, padding:14}} } }
  });

  // MRP bins bar
  const mrpEntries = Object.entries(data.mrp_bins);
  new Chart(document.getElementById("chart-mrp"), {
    type:"bar",
    data:{
      labels:mrpEntries.map(e=>e[0]),
      datasets:[{ data:mrpEntries.map(e=>e[1]), backgroundColor:["#00d4ff","#10b981","#f59e0b","#ff6b35"], borderRadius:4 }]
    },
    options:{
      plugins:{ legend:{display:false} },
      scales:{ x:{grid:{display:false}}, y:{grid:gridLines()} }
    }
  });

  // Avg sales by outlet type
  const outSalesEntries = Object.entries(data.sales_by_outlet);
  new Chart(document.getElementById("chart-outlet-sales"), {
    type:"bar",
    data:{
      labels:outSalesEntries.map(e=>e[0].replace("Supermarket ","SM ")),
      datasets:[{ data:outSalesEntries.map(e=>e[1]), backgroundColor:COLORS, borderRadius:4 }]
    },
    options:{
      plugins:{ legend:{display:false}, tooltip:{callbacks:{label:c=>"₹"+Math.round(c.raw).toLocaleString()}} },
      scales:{
        x:{grid:{display:false}},
        y:{grid:gridLines(), ticks:{callback:v=>"₹"+Math.round(v/1000)+"K"}}
      }
    }
  });

  // Feature importance horizontal bar
  const fi = Object.entries(data.feature_importance).sort((a,b)=>b[1]-a[1]);
  new Chart(document.getElementById("chart-feat"), {
    type:"bar",
    data:{
      labels:fi.map(e=>e[0]),
      datasets:[{ data:fi.map(e=>e[1]), backgroundColor:COLORS, borderRadius:4 }]
    },
    options:{
      indexAxis:"y",
      plugins:{ legend:{display:false}, tooltip:{callbacks:{label:c=>c.raw.toFixed(2)+"%"}} },
      scales:{
        x:{ grid:gridLines(), ticks:{callback:v=>v+"%"} },
        y:{ grid:{display:false} }
      }
    }
  });
}

// ── Predict ───────────────────────────────────
document.getElementById("btn-predict").addEventListener("click", async () => {
  const btn = document.getElementById("btn-predict");
  btn.classList.add("loading");
  btn.textContent = "⏳  Computing…";

  const body = {
    item_mrp:        document.getElementById("f-mrp").value,
    item_weight:     document.getElementById("f-weight").value,
    item_visibility: document.getElementById("f-vis").value,
    fat_content:     document.getElementById("f-fat").value,
    item_type:       document.getElementById("f-type").value,
    outlet_type:     document.getElementById("f-outtype").value,
    outlet_size:     document.getElementById("f-size").value,
    location_type:   document.getElementById("f-loc").value,
    outlet_year:     document.getElementById("f-year").value,
  };

  try {
    const res  = await fetch(API + "/api/predict", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body:JSON.stringify(body)
    });
    const data = await res.json();

    if (data.error) { alert("Error: " + data.error); return; }

    document.getElementById("result-val").textContent =
      Math.round(data.prediction).toLocaleString("en-IN");
    document.getElementById("result-range").textContent =
      "Range: ₹" + Math.round(data.lower).toLocaleString() +
      " – ₹" + Math.round(data.upper).toLocaleString();

    document.getElementById("result-extra").style.display = "block";
    document.getElementById("conf-pct").textContent = data.confidence + "%";
    document.getElementById("model-used").textContent = data.model_used;

    setTimeout(() => {
      document.getElementById("conf-bar").style.width = data.confidence + "%";
    }, 100);

    // All model predictions
    const wrap = document.getElementById("all-preds-wrap");
    wrap.innerHTML = "";
    const maxPred = Math.max(...Object.values(data.all_predictions));
    Object.entries(data.all_predictions)
      .sort((a,b) => b[1]-a[1])
      .forEach(([name, val], i) => {
        const pct = Math.round(val / maxPred * 100);
        wrap.innerHTML += `
          <div class="pred-row">
            <div class="pred-row-name">${name}</div>
            <div class="pred-row-bar">
              <div class="pred-row-fill" style="width:${pct}%;background:${COLORS[i]}"></div>
            </div>
            <div class="pred-row-val">₹${Math.round(val).toLocaleString()}</div>
          </div>`;
      });
    setTimeout(() => {
      wrap.querySelectorAll(".pred-row-fill").forEach(el => el.style.width = el.style.width);
    }, 50);

  } catch(e) {
    alert("Failed to reach server. Make sure Flask is running.");
  } finally {
    btn.classList.remove("loading");
    btn.textContent = "▶  RUN PREDICTION";
  }
});

// ── Models ────────────────────────────────────
let modelsLoaded = false;
async function loadModels() {
  if (modelsLoaded) return;
  modelsLoaded = true;

  const res  = await fetch(API + "/api/models");
  const data = await res.json();
  const results = data.results;
  const best   = data.best;

  const modelColors = {
    "Linear Regression":  "#64748b",
    "Ridge Regression":   "#ff6b35",
    "Lasso Regression":   "#7c3aed",
    "Decision Tree":      "#f59e0b",
    "Random Forest":      "#10b981",
    "Gradient Boosting":  "#00d4ff",
  };
  const descs = {
    "Linear Regression":  "Baseline model. Assumes linear relationship between features and target sales.",
    "Ridge Regression":   "L2-regularized linear model. Controls multicollinearity in feature space.",
    "Lasso Regression":   "L1-regularized model. Performs automatic feature selection.",
    "Decision Tree":      "Splits data on features recursively. Captures non-linear patterns.",
    "Random Forest":      "Ensemble of trees with bagging. Reduces variance significantly.",
    "Gradient Boosting":  "Gradient-boosted trees with regularization. Top performer on BigMart.",
  };

  const grid = document.getElementById("algo-grid");
  grid.innerHTML = "";
  const maxR2 = Math.max(...Object.values(results).map(r => r.r2));

  Object.entries(results).sort((a,b) => b[1].r2 - a[1].r2).forEach(([name, m]) => {
    const isBest = name === best;
    const quality = m.r2 >= maxR2 * 0.99 ? "good" : m.r2 >= maxR2 * 0.95 ? "ok" : "bad";
    const col = modelColors[name] || "#00d4ff";
    grid.innerHTML += `
      <div class="algo-card ${isBest?"best":""}" style="--c:${col}">
        <div class="algo-name">${name}${isBest?" ⭐":""}</div>
        <div class="algo-desc">${descs[name] || ""}</div>
        <div class="metric-row">
          <div class="metric-box"><div class="metric-name">R²</div><div class="metric-val ${quality}">${m.r2}</div></div>
          <div class="metric-box"><div class="metric-name">RMSE</div><div class="metric-val ${quality}">${m.rmse}</div></div>
          <div class="metric-box"><div class="metric-name">MAE</div><div class="metric-val ${quality}">${m.mae}</div></div>
        </div>
        <div style="width:100%;height:6px;background:var(--border);border-radius:3px;overflow:hidden;margin-top:4px">
          <div style="width:${(m.r2*100).toFixed(0)}%;height:100%;background:${col};border-radius:3px"></div>
        </div>
      </div>`;
  });

  // Comparison chart
  const names = Object.keys(results).sort((a,b) => results[b].r2 - results[a].r2);
  new Chart(document.getElementById("chart-models"), {
    type:"bar",
    data:{
      labels:names,
      datasets:[
        { label:"R² Score",backgroundColor:names.map(n=>modelColors[n]||"#00d4ff"),
          data:names.map(n=>results[n].r2), borderRadius:4 }
      ]
    },
    options:{
      plugins:{ legend:{display:false}, tooltip:{callbacks:{label:c=>"R²: "+c.raw}} },
      scales:{
        x:{ grid:{display:false} },
        y:{ grid:gridLines(), min:0.4, max:Math.min(1, maxR2 + 0.05),
            ticks:{callback:v=>v.toFixed(2)} }
      }
    }
  });
}

// ── Sample Data ───────────────────────────────
let dataLoaded = false;
async function loadSampleData() {
  if (dataLoaded) return;
  dataLoaded = true;

  const res  = await fetch(API + "/api/sample_data");
  const data = await res.json();

  const tbody = document.getElementById("sample-body");
  tbody.innerHTML = "";
  data.records.forEach(r => {
    tbody.innerHTML += `<tr>
      <td>${r.Item_Weight ?? "—"}</td>
      <td>${r.Item_Fat_Content}</td>
      <td>${r.Item_Visibility}</td>
      <td>${r.Item_Type}</td>
      <td>₹${r.Item_MRP}</td>
      <td>${r.Outlet_Type}</td>
      <td>${r.Outlet_Size}</td>
      <td>${r.Outlet_Location_Type}</td>
      <td>${r.Outlet_Establishment_Year}</td>
      <td style="color:var(--accent);font-weight:600">₹${Math.round(r.Item_Outlet_Sales).toLocaleString()}</td>
    </tr>`;
  });
}

// ── Init ──────────────────────────────────────
loadDashboard();
