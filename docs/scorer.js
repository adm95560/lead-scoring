/* Score XGBoost et explications TreeSHAP, calculés dans le navigateur.
   Reproduit src/features.py et src/scoring.py : les résultats sont identiques à la version Python. */
(function (root) {
  const MISSING = "(non renseigné)", OTHER = "(autre)";
  const num = v => (v === undefined || v === null || String(v).trim() === "") ? NaN : Number(String(v).trim().replace(",", "."));

  function Scorer(model) {
    this.m = model;
    this.features = model.categorical.concat(model.numeric);
    this.contextCols = model.context || [];
    this.owner = [];
    for (const c of model.categorical) for (let i = 0; i < model.categories[c].length; i++) this.owner.push(c);
    for (const c of model.numeric) this.owner.push(c);
    for (const t of model.trees) {
      t.t = t.t.map(Math.fround);
      if (!t.m) t.m = t.n;
    }
    const p = model.base_score;
    this.base = Math.log(p / (1 - p));
  }

  // Même préparation que leadscoring/schema.py:prepare() puis le OneHotEncoder :
  // catégorie vide → « (non renseigné) », inconnue → « (autre) » ; code sentinelle (ex. 999) → valeur manquante.
  Scorer.prototype.encode = function (row) {
    const x = [];
    for (const c of this.m.categorical) {
      let v = row[c] === undefined || row[c] === null ? "" : String(row[c]).trim();
      if (v === "" || v === "nan") v = MISSING;
      const cats = this.m.categories[c];
      if (!cats.includes(v)) v = cats.includes(OTHER) ? OTHER : MISSING;
      for (const k of cats) x.push(k === v ? 1 : 0);
    }
    for (const c of this.m.numeric) {
      let v = num(row[c]);
      const s = (this.m.sentinels || {})[c];
      if (s && v === Number(s.value)) v = NaN;
      x.push(v);
    }
    // XGBoost compare en float32 : on arrondit pareil pour tomber dans les mêmes branches.
    return x.map(Math.fround);
  };

  // Branche suivie par un prospect à un nœud (valeur manquante → branche apprise par XGBoost).
  const next = (t, node, x) => { const v = x[t.f[node]]; return Number.isNaN(v) ? t.m[node] : v < t.t[node] ? t.y[node] : t.n[node]; };

  // TreeSHAP exact (Lundberg et al., 2018), comme shap.TreeExplainer.
  function treeShap(t, x, phi) {
    const extend = (P, d, zf, of, fi) => {
      P[d] = { fi, zf, of, w: d === 0 ? 1 : 0 };
      for (let i = d - 1; i >= 0; i--) {
        P[i + 1].w += of * P[i].w * (i + 1) / (d + 1);
        P[i].w = zf * P[i].w * (d - i) / (d + 1);
      }
    };
    const unwind = (P, d, k) => {
      const of = P[k].of, zf = P[k].zf;
      let next = P[d].w;
      for (let i = d - 1; i >= 0; i--) {
        if (of !== 0) {
          const tmp = P[i].w;
          P[i].w = next * (d + 1) / ((i + 1) * of);
          next = tmp - P[i].w * zf * (d - i) / (d + 1);
        } else P[i].w = P[i].w * (d + 1) / (zf * (d - i));
      }
      for (let i = k; i < d; i++) { P[i].fi = P[i + 1].fi; P[i].zf = P[i + 1].zf; P[i].of = P[i + 1].of; }
    };
    const unwoundSum = (P, d, k) => {
      const of = P[k].of, zf = P[k].zf;
      let next = P[d].w, total = 0;
      for (let i = d - 1; i >= 0; i--) {
        if (of !== 0) {
          const tmp = next * (d + 1) / ((i + 1) * of);
          total += tmp;
          next = P[i].w - tmp * zf * (d - i) / (d + 1);
        } else if (zf !== 0) total += (P[i].w / zf) / ((d - i) / (d + 1));
      }
      return total;
    };
    const rec = (node, parent, d, zf, of, fi) => {
      const P = parent.slice(0, d).map(e => ({ ...e }));
      extend(P, d, zf, of, fi);
      if (t.f[node] < 0) {
        for (let i = 1; i <= d; i++) phi[P[i].fi] += unwoundSum(P, d, i) * (P[i].of - P[i].zf) * t.v[node];
        return;
      }
      const f = t.f[node];
      const hot = next(t, node, x);
      const cold = hot === t.y[node] ? t.n[node] : t.y[node];
      let izf = 1, iof = 1, k = 1;
      for (; k <= d; k++) if (P[k].fi === f) break;
      if (k <= d) { izf = P[k].zf; iof = P[k].of; unwind(P, d, k); d -= 1; }
      rec(hot, P, d + 1, t.c[hot] / t.c[node] * izf, iof, f);
      rec(cold, P, d + 1, t.c[cold] / t.c[node] * izf, 0, f);
    };
    rec(0, [], 0, 1, 1, -1);
  }

  Scorer.prototype.margin = function (x) {
    let s = this.base;
    for (const t of this.m.trees) {
      let n = 0;
      while (t.f[n] >= 0) n = next(t, n, x);
      s += t.v[n];
    }
    return s;
  };

  // Probabilité + contribution SHAP par variable d'origine (en log-odds).
  Scorer.prototype.run = function (row) {
    const x = this.encode(row);
    const phi = new Array(x.length).fill(0);
    for (const t of this.m.trees) treeShap(t, x, phi);
    const contrib = {};
    for (const f of this.features) contrib[f] = 0;
    phi.forEach((v, i) => { contrib[this.owner[i]] += v; });
    return { score: 1 / (1 + Math.exp(-this.margin(x))), contrib };
  };

  Scorer.prototype.describe = function (f, row) {
    const label = this.m.labels[f] || f;
    const raw = row[f];
    if (raw === undefined || raw === null || String(raw).trim() === "") return `${label} : non renseigné`;
    const s = (this.m.sentinels || {})[f];
    if (s && num(raw) === Number(s.value)) return s.meaning || `${label} : non renseigné`;
    const v = ((this.m.value_labels || {})[f] || {})[String(raw).trim()] ?? String(raw).trim();
    return `${label} : ${v}`;
  };

  // Contributions propres au prospect (sans les variables de contexte), triées par importance.
  Scorer.prototype.personal = function (row, contrib) {
    return Object.entries(contrib).filter(([f]) => !this.contextCols.includes(f))
      .map(([f, v]) => ({ f, v, text: this.describe(f, row) }))
      .sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  };

  Scorer.prototype.context = function (contrib) { return this.contextCols.reduce((s, f) => s + contrib[f], 0); };

  // Part (0-100) des prospects de la période de test moins bien notés que ce score.
  Scorer.prototype.percentile = function (score) {
    const q = this.m.reference || [];
    if (!q.length) return NaN;
    let lo = 0, hi = q.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (q[mid] <= score) lo = mid + 1; else hi = mid; }
    return 100 * Math.max(0, lo - 1) / (q.length - 1);
  };

  if (typeof module !== "undefined") module.exports = Scorer; else root.Scorer = Scorer;
})(this);
