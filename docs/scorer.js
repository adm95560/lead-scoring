/* Score XGBoost et explications TreeSHAP, calculés dans le navigateur.
   Reproduit src/features.py et src/scoring.py : les résultats sont identiques à la version Python. */
(function (root) {
  const MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"];
  const VALUE_LABELS = {
    poutcome: { success: "succès", failure: "échec", nonexistent: "aucune" },
    contact: { cellular: "portable", telephone: "fixe" },
    month: { jan: "janvier", feb: "février", mar: "mars", apr: "avril", may: "mai", jun: "juin", jul: "juillet",
      aug: "août", sep: "septembre", oct: "octobre", nov: "novembre", dec: "décembre" },
    day_of_week: { mon: "lundi", tue: "mardi", wed: "mercredi", thu: "jeudi", fri: "vendredi" },
    default: { no: "non", yes: "oui", unknown: "inconnu" },
    housing: { no: "non", yes: "oui", unknown: "inconnu" },
    loan: { no: "non", yes: "oui", unknown: "inconnu" },
    job: { student: "étudiant", retired: "retraité", "blue-collar": "ouvrier", "admin.": "employé administratif",
      technician: "technicien", services: "services", management: "cadre", entrepreneur: "entrepreneur",
      "self-employed": "indépendant", housemaid: "employé de maison", unemployed: "sans emploi", unknown: "inconnu" },
    marital: { married: "marié(e)", single: "célibataire", divorced: "divorcé(e)", unknown: "inconnu" },
  };

  function Scorer(model) {
    this.m = model;
    this.features = model.categorical.concat(model.numeric);
    this.owner = [];
    for (const c of model.categorical) for (let i = 0; i < model.categories[c].length; i++) this.owner.push(c);
    for (const c of model.numeric) this.owner.push(c);
    for (const t of model.trees) t.t = t.t.map(Math.fround);
    const p = model.base_score;
    this.base = Math.log(p / (1 - p));
  }

  // Même préparation que features.prepare() puis le OneHotEncoder (catégorie inconnue = que des zéros).
  Scorer.prototype.encode = function (row) {
    const x = [];
    for (const c of this.m.categorical) {
      const v = String(row[c]);
      for (const k of this.m.categories[c]) x.push(k === v ? 1 : 0);
    }
    const pdays = Number(row.pdays);
    const derived = { deja_contacte: pdays !== 999 ? 1 : 0, jours_depuis_contact: pdays !== 999 ? pdays : -1 };
    for (const c of this.m.numeric) x.push(c in derived ? derived[c] : Number(row[c]));
    // XGBoost compare en float32 : on arrondit pareil pour tomber dans les mêmes branches.
    return x.map(Math.fround);
  };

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
      const hot = x[f] < t.t[node] ? t.y[node] : t.n[node];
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
      while (t.f[n] >= 0) n = x[t.f[n]] < t.t[n] ? t.y[n] : t.n[n];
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
    if (f === "deja_contacte") {
      return Number(row.pdays) === 999 ? "Jamais contacté lors d'une campagne précédente"
        : Number(row.pdays) === 0 ? "Dernier contact le jour même" : `Dernier contact il y a ${Number(row.pdays)} jour${Number(row.pdays) > 1 ? "s" : ""}`;
    }
    const v = (VALUE_LABELS[f] || {})[String(row[f])] ?? row[f];
    return `${this.m.labels[f] || f} : ${v}`;
  };

  // Contributions propres au prospect (sans le contexte économique), triées par importance.
  Scorer.prototype.personal = function (row, contrib) {
    const c = { ...contrib };
    c.deja_contacte += c.jours_depuis_contact;
    delete c.jours_depuis_contact;
    for (const f of MACRO) delete c[f];
    return Object.entries(c).map(([f, v]) => ({ f, v, text: this.describe(f, row) }))
      .sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  };

  Scorer.prototype.context = contrib => MACRO.reduce((s, f) => s + contrib[f], 0);
  Scorer.MACRO = MACRO;

  if (typeof module !== "undefined") module.exports = Scorer; else root.Scorer = Scorer;
})(this);
