"""
Interactive map viewer for the OOH datasets.

Start with ``python map_app.py`` and open http://127.0.0.1:5000 in the browser.
Pick a city and a file (master or snapshot) to show all billboards on a map;
click a marker to see the details and the booking status per decade.

If the results of ``compare_areas.py`` exist (models/all_areas_rating.csv,
models/area_comparison.csv, models/price_response_by_area.csv), the map also
shows the rating (score, class A-E, fair price, booking probability) and the
price recommendation of every billboard, plus key figures of the city.
"""
import os
from functools import lru_cache
import re

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, render_template_string, request

DATA_DIR = "datasets"
MODEL_DIR = "models"
RATING_FILE = os.path.join(MODEL_DIR, "all_areas_rating.csv")
AREA_FILE = os.path.join(MODEL_DIR, "area_comparison.csv")
RESPONSE_FILE = os.path.join(MODEL_DIR, "price_response_by_area.csv")
FILE_PATTERN = re.compile(r"^(?P<city>[A-Za-z]+)_(?P<tag>master|\d{4}-\d{2}-\d{2})\.parquet\.gzip$")

# status codes of the column ``booked`` (see get_data.py)
STATUS = {0: "frei", 1: "gebucht", 2: "unverkauft", 3: "zurückgezogen"}

app = Flask(__name__)


def list_files():
    """Map lower-case city name -> list of files (master first, then newest snapshot first)."""
    files = {}
    for fname in os.listdir(DATA_DIR):
        m = FILE_PATTERN.match(fname)
        if m:
            files.setdefault(m["city"].lower(), []).append((m["tag"], fname))
    # "master" sorts after any date, so a reverse sort puts it first
    return {city: [fname for _, fname in sorted(entries, reverse=True)]
            for city, entries in sorted(files.items())}


def clean(value):
    """Convert numpy / NaN values into JSON-serialisable python objects."""
    if isinstance(value, np.ndarray):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else round(float(value), 2)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or (isinstance(value, str) and value in ("", "None", "nan")):
        return None
    return value


def _mtime(path):
    return os.path.getmtime(path) if os.path.isfile(path) else 0


def _read_csv(path):
    """CSV files of compare_areas.py: ';' as separator, ',' as decimal sign."""
    return pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")


def _area_key(label):
    """'Köln' -> 'koeln' (fallback if the CSV has no 'area' column)."""
    s = str(label).lower()
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        s = s.replace(a, b)
    return s


RATING_FIELDS = ["rating_score", "rating_class", "rating_within_area", "fair_price_national",
                 "fair_price_within", "p_sold", "n_within_500m", "dist_centre_km",
                 "recommended_price", "recommended_change_pct", "p_sold_recommended",
                 "revenue_change_pct", "recommendation"]


@lru_cache(maxsize=2)
def load_ratings(mtime):
    """Ratings of compare_areas.py as {(area, id): {...}}."""
    if not mtime:
        return {}
    df = _read_csv(RATING_FILE)
    if "area" not in df.columns:
        df["area"] = df["area_label"].map(_area_key)
    cols = [c for c in RATING_FIELDS if c in df.columns]
    return {(area, str(i)): {k: clean(v) for k, v in zip(cols, vals)}
            for area, i, *vals in df[["area", "id"] + cols].itertuples(index=False)}


@lru_cache(maxsize=2)
def load_summary(mtime_area, mtime_resp):
    """Key figures per area and the price response (pooled and per area)."""
    out = {"areas": {}, "pooled": None}
    if mtime_area:
        df = _read_csv(AREA_FILE)
        if "area_key" not in df.columns:
            df["area_key"] = df["area"].map(_area_key)
        for rec in df.to_dict("records"):
            out["areas"][rec["area_key"]] = {k: clean(v) for k, v in rec.items()}
    if mtime_resp:
        resp = _read_csv(RESPONSE_FILE).rename(columns={"Unnamed: 0": "area"})
        for rec in resp.to_dict("records"):
            rec = {k: clean(v) for k, v in rec.items()}
            if rec["area"] == "pooled":
                out["pooled"] = rec
            else:
                out["areas"].setdefault(_area_key(rec["area"]), {})["price_response"] = rec
    return out


@lru_cache(maxsize=8)
def load_areas(fname, mtime):
    """Aggregate the per-decade rows of a dataset into one entry per billboard
    (``mtime`` only invalidates the cache when the file changes)."""
    df = pd.read_parquet(os.path.join(DATA_DIR, fname))
    df = df.sort_values(["id", "decade"]).reset_index(drop=True)
    slot_cols = [c for c in ("decade", "termin", "booked", "booked_at", "price",
                             "first_seen", "closed_at", "n_releases") if c in df.columns]
    slot_records = [{k: clean(v) for k, v in rec.items()}
                    for rec in df[slot_cols].to_dict("records")]

    # per-billboard aggregates, computed vectorised
    g = df.groupby("id", sort=False)
    stats = pd.DataFrame({
        "price_mean": g["price"].mean(),
        "price_min": g["price"].min(),
        "price_max": g["price"].max(),
        "last_checked": g["last_checked"].max(),
        "n_slots": g.size(),
        "n_booked": g["booked"].agg(lambda s: (s == 1).sum()),
        "n_decided": g["booked"].agg(lambda s: s.isin([0, 1, 2]).sum()),
    })
    slot_idx = g.indices
    firsts = df.drop_duplicates("id").set_index("id")

    areas = []
    for area_id, first in firsts.iterrows():
        loc = first["location"] if isinstance(first["location"], dict) else {}
        if loc.get("latitude") is None or loc.get("longitude") is None:
            continue
        st = stats.loc[area_id]
        areas.append({
            "id": area_id,
            "lat": loc["latitude"],
            "lng": loc["longitude"],
            "name": clean(first["name"]),
            "town": clean(first.get("town")) or clean(loc.get("town")),
            "district": clean(loc.get("district")),
            "postalCode": clean(loc.get("postalCode")),
            "type": clean(first["type"]),
            "lighting": clean(first["lighting"]),
            "contacts": clean(first["contacts"]),
            "price_mean": clean(st["price_mean"]),
            "price_min": clean(st["price_min"]),
            "price_max": clean(st["price_max"]),
            "notAllowed": clean(first["notAllowed"]) or [],
            "active": clean(first["id_active"]) if "id_active" in firsts else None,
            "last_checked": clean(st["last_checked"]),
            "n_booked": int(st["n_booked"]),
            "n_slots": int(st["n_slots"]),
            "booked_share": float(st["n_booked"] / st["n_decided"]) if st["n_decided"] else None,
            "slots": [slot_records[i] for i in slot_idx[area_id]],
        })
    return areas


def with_ratings(areas, city):
    """Attach the rating of every billboard (if available) to the map entries."""
    ratings = load_ratings(_mtime(RATING_FILE))
    return [dict(a, rating=ratings.get((city, str(a["id"])))) for a in areas]


@app.route("/")
def index():
    return render_template_string(PAGE, status=STATUS)


@app.route("/api/files")
def api_files():
    return jsonify(list_files())


@app.route("/api/areas")
def api_areas():
    fname = request.args.get("file", "")
    if not FILE_PATTERN.match(fname) or not os.path.isfile(os.path.join(DATA_DIR, fname)):
        abort(404)
    path = os.path.join(DATA_DIR, fname)
    city = FILE_PATTERN.match(fname)["city"].lower()
    return jsonify(with_ratings(load_areas(fname, os.path.getmtime(path)), city))


@app.route("/api/summary")
def api_summary():
    city = request.args.get("city", "").lower()
    summary = load_summary(_mtime(AREA_FILE), _mtime(RESPONSE_FILE))
    return jsonify({"area": summary["areas"].get(city), "pooled": summary["pooled"],
                    "has_ratings": bool(_mtime(RATING_FILE))})


PAGE = r"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OOH Map</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body { margin: 0; height: 100%; font-family: system-ui, sans-serif; font-size: 14px; }
  #app { display: flex; height: 100%; }
  #side { width: 320px; padding: 14px; box-sizing: border-box; overflow-y: auto;
          border-right: 1px solid #ddd; background: #fafafa; }
  #map { flex: 1; }
  h1 { font-size: 18px; margin: 0 0 12px; }
  h2 { font-size: 14px; margin: 18px 0 6px; padding-top: 10px; border-top: 1px solid #ddd; }
  label { display: block; margin: 10px 0 4px; font-weight: 600; }
  select, input { width: 100%; padding: 5px; box-sizing: border-box; }
  .checks label { font-weight: normal; display: inline-block; margin-right: 10px; }
  .checks input { width: auto; }
  label.inline { font-weight: normal; }
  label.inline input { width: auto; }
  #info { margin-top: 14px; color: #555; }
  .legend span { display: inline-block; width: 12px; height: 12px; border-radius: 50%;
                 margin-right: 6px; vertical-align: middle; }
  .legend div { margin: 3px 0; }
  .kv { width: 100%; border-collapse: collapse; }
  .kv td { padding: 2px 4px 2px 0; vertical-align: top; }
  .kv td:last-child { text-align: right; white-space: nowrap; }
  .kv td:first-child { color: #555; }
  .note { color: #777; font-size: 12px; margin-top: 6px; }
  .bars { display: flex; height: 14px; border-radius: 3px; overflow: hidden; margin: 6px 0 2px; }
  .bars div { height: 100%; }
  #top div { padding: 3px 0; cursor: pointer; border-bottom: 1px dotted #ddd; }
  #top div:hover { background: #eef; }
  .popup h3 { margin: 0 0 6px; font-size: 15px; }
  .popup h4 { margin: 10px 0 4px; font-size: 13px; }
  .popup table { border-collapse: collapse; width: 100%; }
  .popup td { padding: 2px 6px 2px 0; vertical-align: top; }
  .popup td:first-child { color: #666; white-space: nowrap; }
  .badge { display: inline-block; min-width: 18px; padding: 1px 6px; border-radius: 4px; color: #fff;
           font-weight: 700; text-align: center; margin-right: 6px; }
  .rec { margin-top: 6px; padding: 6px 8px; border-radius: 4px; background: #f3f6fb; }
  .rec.up { background: #e8f5e9; }
  .slots { max-height: 180px; overflow-y: auto; margin-top: 8px; }
  .slots th { text-align: left; border-bottom: 1px solid #ccc; padding: 2px 6px 2px 0; position: sticky; top: 0; background: #fff; }
  .s0 { color: #2e7d32; } .s1 { color: #c62828; font-weight: 600; } .s2 { color: #777; } .s3 { color: #ef6c00; }
</style>
</head>
<body>
<div id="app">
  <div id="side">
    <h1>OOH-Flächen</h1>
    <label for="city">Ort</label>
    <select id="city"></select>
    <label for="file">Datei</label>
    <select id="file"></select>

    <label for="colorMode">Farbe</label>
    <select id="colorMode">
      <option value="booked">Anteil gebuchter Dekaden</option>
      <option value="class">Rating-Klasse (A–E)</option>
      <option value="ratio">Preis vs. fairer Preis (Stadt)</option>
      <option value="psold">Buchungswahrscheinlichkeit</option>
      <option value="rec">Preisempfehlung</option>
    </select>
    <div class="legend" id="legend"></div>

    <label>Typ</label>
    <div class="checks" id="typeFilter"></div>
    <label>Beleuchtung</label>
    <div class="checks" id="lightFilter"></div>
    <div id="classBox">
      <label>Rating-Klasse</label>
      <div class="checks" id="classFilter"></div>
      <label class="inline"><input type="checkbox" id="onlyRec"> nur Flächen mit Preisempfehlung</label>
    </div>
    <label for="search">Suche (Name / PLZ)</label>
    <input id="search" placeholder="z.B. Kieler Str.">

    <div id="info"></div>

    <div id="summary"></div>
    <div id="topBox">
      <h2>Beste Bewertung (Auswahl)</h2>
      <div id="top"></div>
    </div>
  </div>
  <div id="map"></div>
</div>

<script>
const STATUS = {{ status | tojson }};
const LIGHTING = { U: "unbeleuchtet", B: "beleuchtet" };
const CLASS_COLORS = { A: "#1a9850", B: "#91cf60", C: "#fee08b", D: "#fc8d59", E: "#d73027" };
const CLASSES = ["A", "B", "C", "D", "E"];
const map = L.map("map", { preferCanvas: true }).setView([51.2, 10.4], 6);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19, attribution: "&copy; OpenStreetMap"
}).addTo(map);
const layer = L.layerGroup().addTo(map);
let areas = [], markers = new Map(), hasRatings = false;

const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v, d = 2) => v == null ? "–" : Number(v).toLocaleString("de-DE", { maximumFractionDigits: d });
// a booking covers the whole decade: odd decades 11 days, even decades 10 days (get_data.decade_days)
const decadeDays = d => d % 2 === 1 ? 11 : 10;
const pct = (v, d = 0) => v == null ? "–" : fmt(v * 100, d) + " %";
const UMLAUT = { guenstig: "günstig", ueberteuert: "überteuert", verkaeuflich: "verkäuflich" };
const umlaut = s => String(s ?? "").replace(/guenstig|ueberteuert|verkaeuflich/g, w => UMLAUT[w]);
const signed = (v, d = 1) => v == null ? "–" : (v > 0 ? "+" : "") + fmt(v, d) + " %";

function ramp(t) {
  // green -> yellow -> red for t in [0, 1]
  if (t == null || isNaN(t)) return "#9e9e9e";
  t = Math.max(0, Math.min(1, t));
  const lerp = (a, b, u) => Math.round(a + (b - a) * u);
  const [c0, c1, u] = t < 0.5 ? [[46,125,50],[249,168,37], t * 2] : [[249,168,37],[198,40,40], (t - 0.5) * 2];
  return `rgb(${lerp(c0[0], c1[0], u)},${lerp(c0[1], c1[1], u)},${lerp(c0[2], c1[2], u)})`;
}

const priceRatio = a => a.rating && a.rating.fair_price_within ? a.price_mean / a.rating.fair_price_within : null;

const COLOR_MODES = {
  booked: { color: a => ramp(a.booked_share),
            legend: [["#2e7d32", "0 %"], ["#f9a825", "50 %"], ["#c62828", "100 %"], ["#9e9e9e", "keine Angabe"]] },
  class:  { color: a => a.rating ? CLASS_COLORS[a.rating.rating_class] ?? "#9e9e9e" : "#9e9e9e",
            legend: CLASSES.map(c => [CLASS_COLORS[c], `${c}${c === "A" ? " (bestes Preis-Leistungs-Verhältnis)" : c === "E" ? " (schlechtestes)" : ""}`])
                    .concat([["#9e9e9e", "kein Rating"]]) },
  ratio:  { color: a => { const r = priceRatio(a); return r == null ? "#9e9e9e" : ramp((Math.log(r) + 0.3) / 0.6); },
            legend: [["#2e7d32", "≤ −25 % (günstig)"], ["#f9a825", "fair"], ["#c62828", "≥ +35 % (teuer)"], ["#9e9e9e", "kein Rating"]] },
  psold:  { color: a => a.rating && a.rating.p_sold != null ? ramp(1 - a.rating.p_sold / 0.6) : "#9e9e9e",
            legend: [["#2e7d32", "≥ 60 %"], ["#f9a825", "30 %"], ["#c62828", "0 %"], ["#9e9e9e", "kein Rating"]] },
  rec:    { color: a => !a.rating ? "#9e9e9e" : a.rating.recommended_change_pct > 0 ? "#1565c0"
                       : (a.rating.recommendation || "").startsWith("teuer") ? "#ef6c00" : "#cfd8dc",
            legend: [["#1565c0", "Preis anheben"], ["#ef6c00", "teuer & selten gebucht"], ["#cfd8dc", "beibehalten"], ["#9e9e9e", "kein Rating"]] },
};

function legend() {
  const mode = COLOR_MODES[$("colorMode").value];
  $("legend").innerHTML = mode.legend.map(([c, t]) => `<div><span style="background:${c}"></span>${esc(t)}</div>`).join("");
}

function ratingHtml(a) {
  const r = a.rating;
  if (!r) return hasRatings ? `<h4>Bewertung</h4><div class="note">Für diese Fläche liegt kein Rating vor.</div>` : "";
  const ratio = priceRatio(a);
  const up = r.recommended_change_pct > 0;
  return `<h4>Bewertung</h4>
    <table>
      <tr><td>Rating</td><td><span class="badge" style="background:${CLASS_COLORS[r.rating_class] ?? "#999"}">${esc(r.rating_class)}</span>
          Score ${fmt(r.rating_score, 0)} / 100</td></tr>
      <tr><td>In der Stadt</td><td>${esc(umlaut(r.rating_within_area))}</td></tr>
      <tr><td>Fairer Preis (Stadt)</td><td>${fmt(r.fair_price_within)} € / Tag
          ${ratio != null ? `(aktueller Preis ${signed((ratio - 1) * 100, 0)})` : ""}</td></tr>
      <tr><td>Fairer Preis (bundesweit)</td><td>${fmt(r.fair_price_national)} € / Tag</td></tr>
      <tr><td>Buchungswahrsch.</td><td>${pct(r.p_sold)} je Dekade</td></tr>
      <tr><td>Flächen ≤ 500 m</td><td>${fmt(r.n_within_500m, 0)}</td></tr>
      <tr><td>Zum Zentrum</td><td>${fmt(r.dist_centre_km, 1)} km</td></tr>
    </table>
    <div class="rec ${up ? "up" : ""}"><b>Preisempfehlung:</b> ${esc(r.recommendation)}
      ${up ? `<br>${fmt(a.price_mean)} € → <b>${fmt(r.recommended_price)} €</b> (${signed(r.recommended_change_pct)}),
              Buchungswahrsch. ${pct(r.p_sold)} → ${pct(r.p_sold_recommended)},
              erwarteter Umsatz ${signed(r.revenue_change_pct)}` : ""}
    </div>`;
}

function popupHtml(a) {
  const rows = a.slots.map(s => `<tr>
      <td>${s.decade}</td><td>${esc(s.termin)}</td>
      <td class="s${s.booked}">${STATUS[s.booked] ?? s.booked}</td>
      <td>${esc(s.booked_at ?? "")}</td><td>${fmt(s.price * decadeDays(s.decade))} €</td></tr>`).join("");
  const place = [a.postalCode, a.town, a.district].filter(Boolean).join(" ");
  return `<div class="popup">
    <h3>${esc(a.name)}</h3>
    <table>
      <tr><td>Ort</td><td>${esc(place)}</td></tr>
      <tr><td>Typ</td><td>${esc(a.type)}</td></tr>
      <tr><td>Beleuchtung</td><td>${LIGHTING[a.lighting] ?? esc(a.lighting)}</td></tr>
      <tr><td>Kontakte</td><td>${fmt(a.contacts, 0)}</td></tr>
      <tr><td>Preis / Tag</td><td>Ø ${fmt(a.price_mean)} € (${fmt(a.price_min)} – ${fmt(a.price_max)})</td></tr>
      <tr><td>Preis / Dekade</td><td>${fmt(a.price_mean * 10)} € (10 Tage) · ${fmt(a.price_mean * 11)} € (11 Tage)</td></tr>
      <tr><td>TKP / Dekade</td><td>${a.contacts ? `${fmt(a.price_mean * 10 / a.contacts * 1000)} € (10 Tage) · ${fmt(a.price_mean * 11 / a.contacts * 1000)} € (11 Tage)` : "–"}</td></tr>
      <tr><td>Gebucht</td><td>${a.n_booked} / ${a.n_slots} Dekaden${a.booked_share != null ? ` (${fmt(a.booked_share * 100, 0)} %)` : ""}</td></tr>
      <tr><td>Nicht erlaubt</td><td>${a.notAllowed.length ? a.notAllowed.map(esc).join(", ") : "–"}</td></tr>
      ${a.active != null ? `<tr><td>Aktiv</td><td>${a.active ? "ja" : "nein"}</td></tr>` : ""}
      <tr><td>Zuletzt geprüft</td><td>${esc(a.last_checked)}</td></tr>
      <tr><td>ID</td><td style="font-size:11px">${esc(a.id)}</td></tr>
    </table>
    ${ratingHtml(a)}
    <div class="slots"><table>
      <tr><th>Dek.</th><th>Termin</th><th>Status</th><th>gebucht am</th><th>Preis / Dek.</th></tr>${rows}
    </table></div></div>`;
}

function checkboxes(container, values, labels = {}) {
  container.innerHTML = values.map(v =>
    `<label><input type="checkbox" value="${esc(v)}" checked> ${esc(labels[v] ?? v)}</label>`).join("");
  container.querySelectorAll("input").forEach(i => i.addEventListener("change", render));
}
const checked = container => new Set([...container.querySelectorAll("input:checked")].map(i => i.value));

function filtered() {
  const types = checked($("typeFilter")), lights = checked($("lightFilter"));
  const classes = checked($("classFilter")), onlyRec = $("onlyRec").checked;
  const q = $("search").value.trim().toLowerCase();
  return areas.filter(a => types.has(a.type) && lights.has(a.lighting) &&
    (!hasRatings || !a.rating || classes.has(a.rating.rating_class)) &&
    (!onlyRec || (a.rating && a.rating.recommended_change_pct > 0)) &&
    (!q || (a.name ?? "").toLowerCase().includes(q) || (a.postalCode ?? "").includes(q)));
}

function render() {
  layer.clearLayers();
  markers.clear();
  const colorOf = COLOR_MODES[$("colorMode").value].color;
  const shown = filtered();
  for (const a of shown) {
    const m = L.circleMarker([a.lat, a.lng], {
      radius: 6, weight: 1, color: "#333", fillColor: colorOf(a), fillOpacity: 0.85
    }).bindPopup(() => popupHtml(a), { maxWidth: 440, minWidth: 360 }).addTo(layer);
    markers.set(a.id, m);
  }
  $("info").textContent = `${shown.length} von ${areas.length} Flächen angezeigt`;
  renderTop(shown);
}

function renderTop(shown) {
  const rated = shown.filter(a => a.rating && a.rating.rating_score != null)
                     .sort((x, y) => y.rating.rating_score - x.rating.rating_score).slice(0, 8);
  $("topBox").style.display = rated.length ? "" : "none";
  $("top").innerHTML = rated.map(a => `<div data-id="${esc(a.id)}">
      <span class="badge" style="background:${CLASS_COLORS[a.rating.rating_class]}">${esc(a.rating.rating_class)}</span>
      ${esc(a.name)} <span style="color:#777">(${fmt(a.rating.rating_score, 0)})</span></div>`).join("");
  $("top").querySelectorAll("div").forEach(d => d.addEventListener("click", () => {
    const m = markers.get(d.dataset.id);
    if (m) { map.setView(m.getLatLng(), Math.max(map.getZoom(), 15)); m.openPopup(); }
  }));
}

function summaryHtml(s, city) {
  const area = s.area, pooled = s.pooled;
  if (!area) return s.has_ratings ? `<h2>Analyse</h2><div class="note">Keine Kennzahlen für „${esc(city)}“.</div>`
                                   : `<h2>Analyse</h2><div class="note">Noch keine Analyse vorhanden – <code>python compare_areas.py</code> ausführen.</div>`;
  const resp = area.price_response;
  const rated = areas.filter(a => a.rating);
  const counts = CLASSES.map(c => rated.filter(a => a.rating.rating_class === c).length);
  const nUp = rated.filter(a => a.rating.recommended_change_pct > 0).length;
  const bars = rated.length ? `<div class="bars">${CLASSES.map((c, i) =>
      `<div title="${c}: ${counts[i]}" style="width:${counts[i] / rated.length * 100}%;background:${CLASS_COLORS[c]}"></div>`).join("")}</div>
      <div class="note">${CLASSES.map((c, i) => `${c} ${fmt(counts[i] / rated.length * 100, 0)} %`).join(" · ")}</div>` : "";
  return `<h2>Analyse ${esc(area.area ?? city)}</h2>
    <table class="kv">
      <tr><td>Flächen</td><td>${fmt(area.billboards, 0)}</td></tr>
      <tr><td>Flächen pro 10.000 Einw.</td><td>${fmt(area.per_10k_inhabitants, 1)}</td></tr>
      <tr><td>Median Preis / Tag</td><td>${fmt(area.median_price_day)} €</td></tr>
      <tr><td>Median TKP / Dekade (10 Tage)</td><td>${fmt(area.median_tkp_decade ?? (area.median_tkp != null ? area.median_tkp * 10 : null))} €</td></tr>
      <tr><td>Abverkauf (abgeschl. Dekaden)</td><td>${pct(area.sell_through_common_decades)}</td></tr>
      <tr><td>Regionaler Preisaufschlag</td><td>${signed(area.price_premium_pct)}</td></tr>
      <tr><td>Median Flächen ≤ 500 m</td><td>${fmt(area.median_n_within_500m, 0)}</td></tr>
      ${resp ? `<tr><td>Preisreaktion β (Stadt)</td><td>${fmt(resp.beta)} [${fmt(resp.ci_low)}; ${fmt(resp.ci_high)}]</td></tr>` : ""}
      ${pooled ? `<tr><td>Preisreaktion β (alle)</td><td>${fmt(pooled.beta)} [${fmt(pooled.ci_low)}; ${fmt(pooled.ci_high)}]</td></tr>` : ""}
      <tr><td>Empfehlung „anheben“</td><td>${fmt(nUp, 0)} Flächen</td></tr>
    </table>
    ${bars}
    <div class="note">Rating: 60 % Preis-Leistung (bundesweit fairer Preis / Preis), 40 % Nachfrage relativ zur Stadt.
      Preisempfehlungen beruhen auf der gemeinsamen Preisreaktion aller Städte (β, beobachtete Daten, kein Experiment)
      und heben nur Flächen unter ihrem fairen Preis an (max. +20 %).</div>`;
}

async function loadSummary(city) {
  const s = await (await fetch(`/api/summary?city=${encodeURIComponent(city)}`)).json();
  hasRatings = s.has_ratings;
  $("classBox").style.display = hasRatings ? "" : "none";
  [...$("colorMode").options].forEach(o => o.disabled = !hasRatings && o.value !== "booked");
  if (!hasRatings) $("colorMode").value = "booked";
  legend();
  return s;
}

async function loadFile() {
  const file = $("file").value, city = $("city").value;
  if (!file) return;
  $("info").textContent = "Lade …";
  const [s, res] = await Promise.all([loadSummary(city), fetch(`/api/areas?file=${encodeURIComponent(file)}`)]);
  if (!res.ok) { $("info").textContent = "Fehler beim Laden"; return; }
  areas = await res.json();
  const uniq = key => [...new Set(areas.map(a => a[key]).filter(v => v != null))].sort();
  checkboxes($("typeFilter"), uniq("type"));
  checkboxes($("lightFilter"), uniq("lighting"), LIGHTING);
  checkboxes($("classFilter"), CLASSES);
  $("summary").innerHTML = summaryHtml(s, city);
  render();
  if (areas.length) map.fitBounds(L.latLngBounds(areas.map(a => [a.lat, a.lng])), { padding: [20, 20] });
}

async function init() {
  const files = await (await fetch("/api/files")).json();
  $("city").innerHTML = Object.keys(files).map(c => `<option>${esc(c)}</option>`).join("");
  const fillFiles = () => {
    $("file").innerHTML = files[$("city").value].map(f => `<option>${esc(f)}</option>`).join("");
    loadFile();
  };
  $("city").addEventListener("change", fillFiles);
  $("file").addEventListener("change", loadFile);
  $("search").addEventListener("input", render);
  $("onlyRec").addEventListener("change", render);
  $("colorMode").addEventListener("change", () => { legend(); render(); });
  legend();
  fillFiles();
}
init();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(debug=True)
