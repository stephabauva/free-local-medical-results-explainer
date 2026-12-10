"""Local medical results explainer.

Everything stays on this Mac: the web page is served on 127.0.0.1 only, uploads are
kept in memory (never written to disk), and the only network calls go to LM Studio
on 127.0.0.1.
"""
import base64
import json
import re
import subprocess
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
LMS = CFG["lmstudio_url"].rstrip("/")
LMS_CLI = str(Path.home() / ".lmstudio/bin/lms")
JOBS = {}
MODEL_LOCK = threading.Lock()  # one analysis drives the models at a time

# ---------------------------------------------------------------- LM Studio


def http_json(method, path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(LMS + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def list_models():
    return http_json("GET", "/api/v1/models")["models"]


def find_model(key_hint):
    """Return the installed model whose key matches the configured hint."""
    models = [m for m in list_models() if m.get("type") == "llm"]
    for m in models:
        if m["key"] == key_hint:
            return m
    for m in models:
        if key_hint.lower() in m["key"].lower():
            return m
    raise RuntimeError(f"Model '{key_hint}' is not downloaded in LM Studio.")


def ensure_only_loaded(key_hint, context):
    """Unload every other LLM, then load the wanted one (16 GB: one at a time)."""
    target = find_model(key_hint)
    for m in list_models():
        for inst in m.get("loaded_instances", []):
            if m["key"] == target["key"]:
                continue
            subprocess.run([LMS_CLI, "unload", inst["id"]], capture_output=True, timeout=120)
    target = find_model(key_hint)
    if not target.get("loaded_instances"):
        subprocess.run([LMS_CLI, "load", target["key"], "--context-length", str(context),
                        "--gpu", "max", "-y"], capture_output=True, timeout=600, check=True)
    return target["key"]


def chat(model, messages, schema=None, max_tokens=4096, temperature=0.1):
    body = {"model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "stream": False}
    if schema:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "out", "strict": True, "schema": schema}}
    out = http_json("POST", "/v1/chat/completions", body)
    text = out["choices"][0]["message"]["content"] or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_json(text):
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)

# ---------------------------------------------------------------- documents
#
# Every page becomes (image, rows). A "row" is one printed line rebuilt from word positions,
# cells separated by " | ". Rows are what keeps a value tied to its own label: the AI reads
# them, and every value it returns must be found back on one row next to its label.


def to_pages(name, data):
    """Turn an upload into a list of {"png": bytes, "rows": [str]} (one per page)."""
    lower = name.lower()
    if lower.endswith((".heic", ".heif")):
        data = heic_to_png(data)
        lower = "x.png"
    ftype = "pdf" if lower.endswith(".pdf") else lower.rsplit(".", 1)[-1]
    doc = pymupdf.open(stream=data, filetype=ftype)
    pages = []
    for page in doc:
        side = max(page.rect.width, page.rect.height)
        if ftype == "pdf":
            zoom = min(CFG["max_image_side"] / side, 2.0)
        else:  # images: keep their real pixel size (DPI metadata would otherwise shrink them)
            px = pymupdf.Pixmap(data)
            zoom = px.width / page.rect.width * min(CFG["max_image_side"] / max(px.width, px.height), 1.0)
        png = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")
        words = page.get_text("words") if ftype == "pdf" else []
        if len(words) >= 20:
            boxes = [(w[0], w[1], w[2], w[3], w[4]) for w in words]
            rows = group_rows(boxes, tol=3.0, gap=12.0)
        else:  # scanned page or screenshot: Apple's on-device OCR, with positions
            rows = group_rows(ocr_boxes(png), tol=0.006, gap=0.02)
        pages.append({"png": png, "rows": rows})
    # drop letterhead/footer lines repeated on every page
    if len(pages) > 1:
        from collections import Counter
        count = Counter(r for p in pages for r in set(p["rows"]))
        for p in pages:
            p["rows"] = [r for r in p["rows"] if count[r] < 2]
    return pages


def group_rows(boxes, tol, gap):
    """boxes: (x0, y0, x1, y1, text). Same vertical centre -> same row, left to right."""
    boxes = sorted(boxes, key=lambda b: ((b[1] + b[3]) / 2, b[0]))
    rows = []
    for b in boxes:
        yc = (b[1] + b[3]) / 2
        if rows and abs(rows[-1][0] - yc) <= tol:
            rows[-1][1].append(b)
        else:
            rows.append([yc, [b]])
    out = []
    for _, bs in rows:
        bs.sort(key=lambda b: b[0])
        line, prev = "", None
        for b in bs:
            if prev is not None:
                line += "  |  " if b[0] - prev > gap else " "
            line += b[4]
            prev = b[2]
        out.append(line.strip())
    return [r for r in out if r]


OCR_BIN = ROOT / "tools" / "ocr"


def ocr_boxes(png):
    """Apple Vision text recognition, on this Mac only."""
    if not OCR_BIN.exists():
        return []
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png") as f:  # deleted on close
        f.write(png)
        f.flush()
        out = subprocess.run([str(OCR_BIN), f.name], capture_output=True, text=True, timeout=120).stdout
    boxes = []
    for line in out.splitlines():
        parts = line.split("\t", 4)
        if len(parts) == 5:
            boxes.append((*map(float, parts[:4]), parts[4]))
    return boxes


def heic_to_png(data):
    import tempfile
    with tempfile.TemporaryDirectory() as d:  # sips needs files; removed right after
        src, dst = Path(d) / "in.heic", Path(d) / "out.png"
        src.write_bytes(data)
        subprocess.run(["sips", "-s", "format", "png", str(src), "--out", str(dst)],
                       capture_output=True, check=True)
        return dst.read_bytes()


def img_part(png):
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}

# ---------------------------------------------------------------- prompts

RESULT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["document_type", "date", "results", "reference_table", "advice_rules",
                 "report_comments", "lab_notes"],
    "properties": {
        "document_type": {"type": "string"},
        "date": {"type": "string"},
        "report_comments": {"type": "string"},
        "lab_notes": {"type": "string"},
        "results": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["section", "name", "value", "unit", "reference_range", "flag_in_report", "bands"],
            "properties": {
                "bands": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["range", "meaning"],
                    "properties": {"range": {"type": "string"}, "meaning": {"type": "string"}}}},
                "section": {"type": "string"},
                "name": {"type": "string"},
                "value": {"type": "string"},
                "unit": {"type": "string"},
                "reference_range": {"type": "string"},
                "flag_in_report": {"type": "string"},
            }}},
        "reference_table": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["name", "reference_range"],
            "properties": {"name": {"type": "string"}, "reference_range": {"type": "string"}}}},
        "advice_rules": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["condition", "interpretation", "advice"],
            "properties": {"condition": {"type": "string"}, "interpretation": {"type": "string"},
                           "advice": {"type": "string"}}}},
    },
}

READER_PROMPT = """You read ONE page of a French medical report (lab results, sperm analysis, imaging...).
You get the page image and its ROWS: each line is one printed row, cells separated by " | ".
Copy EXACTLY what is printed; never guess, compute or invent anything.
A value belongs ONLY to the label on its own row. Never take a number from another row.

results = rows where the PATIENT's own value is printed (a number like "63 | %", or a short finding like
"Absence de leucocytes", "Présence", "Négative"). For each:
  section = the heading this row sits under (e.g. "Spermogramme", "Test de Migration", "Spermoculture"),
  name = the label printed at the START of that same row, exactly (e.g. "Sérologie VIH°", never a generic
  word like "Résultat" when the row's label is more specific; no section in it), value, unit,
  reference_range = only if printed on that same row (e.g. "(entre 2 et 7 jours)"), else "",
  flag_in_report = H/L/*/arrow next to it, else "".
  bands = the lab's interpretation lines printed just under THIS result, one per line, copied exactly:
  range part and meaning part (e.g. "< 0,90 : Echantillon négatif" -> range "< 0,90", meaning
  "Echantillon négatif"; "> 1,20 et < 4,80 indique un échantillon négatif" -> range "> 1,20 et < 4,80",
  meaning "échantillon négatif"; "Une concentration supérieure à 12 mUI/mL peut-être considérée comme
  protectrice" -> range "supérieure à 12", meaning "protectrice"). Never reorder or assume that higher means
  positive: some tests are reversed. Empty list if there are none.
  A "Conclusion ..." row is a result only if it is a short value; a lab conclusion sentence about the patient
  goes in report_comments, verbatim, together with any "Prestation de conseil" text about this patient. A value that is a sentence about how the test is done
  (e.g. "La vitalité est réalisée lorsque...") is NOT a result: put it in lab_notes.
reference_table = rows giving reference/normal values with NO patient value (e.g. a "Paramètres |
  Valeurs de référence" table), and thresholds written in interpretation text that say what is normal or
  good for a parameter (e.g. "Taux de fragmentation inf. ou eg. à 25% : bon pronostic" ->
  name "Taux de fragmentation", reference_range "≤ 25 %"). Never put these in results.
advice_rules = a table of "if this result -> interpretation -> what to do" (e.g. "pH < 7.2 | pH acide |
  Consultation d'Andrologie"). One item per condition, cells joined even when wrapped over several lines.
  These are general rules, NOT findings about this patient.
document_type: the kind of exam, in a few French words. date: as printed or "".
report_comments: the lab's own conclusion about THIS patient, verbatim (or "").
lab_notes: at most 3 short sentences summarising general explanatory text, or ""."""

CHECK_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["items"],
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["index", "name", "typical_adult_range", "assessment", "confidence"],
        "properties": {
            "index": {"type": "integer"},
            "name": {"type": "string"},
            "typical_adult_range": {"type": "string"},
            "assessment": {"type": "string", "enum": ["normal", "high", "low", "unclear"]},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        }}}},
}

RULES_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["advice_rules"],
    "properties": {"advice_rules": RESULT_SCHEMA["properties"]["advice_rules"]},
}

RULES_PROMPT = """This page is a table of general rules from the lab: each row says IF a result is like this
(column 1, e.g. "pH < 7.2", "Présence d'agglutinats"), THEN this interpretation (column 2) and this advice
(column 3). Cells often wrap over several lines: join them. Return one item per condition, copying the text
exactly. These are general rules, not this patient's results."""

LANG = {"fr": "French", "en": "English"}


EXPLAIN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["in_short", "outside_paragraphs", "findings", "questions", "conclusion", "doctor_points",
                 "lifestyle"],
    "properties": {
        "in_short": {"type": "string"},
        "conclusion": {"type": "string"},
        "doctor_points": {"type": "array", "items": {"type": "string"}},
        "lifestyle": {"type": "array", "items": {"type": "string"}},
        "outside_paragraphs": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["name", "text"],
            "properties": {"name": {"type": "string"}, "text": {"type": "string"}}}},
        "findings": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["name", "plain"],
            "properties": {"name": {"type": "string"}, "plain": {"type": "string"}}}},
        "questions": {"type": "array", "items": {"type": "string"}},
    },
}


def explain_prompt(lang):
    return f"""You explain medical results to a person with no medical training, in {LANG[lang]}.
Simplest words, short sentences, explain any medical term in a few words. Do not diagnose, do not judge
how serious anything is, never invent numbers, thresholds or advice.
Write:
- in_short: 2-3 sentences on the overall picture. Base it ONLY on OUTSIDE_LAB_RANGE, within_range,
  written_findings and lab_advice_that_applies. Values in no_range_available have no norm: never call them
  high, low, normal or worrying.
- outside_paragraphs: one per item of OUTSIDE_LAB_RANGE (none skipped, none added): what the test measures
  and what a high/low value commonly means, without alarming. Empty list if OUTSIDE_LAB_RANGE is empty.
- findings: one per item of written_findings: the same name, and one short plain sentence saying what the
  written result means (e.g. "Absence de leucocytes" -> no white blood cells were seen).
- questions: at most 4 questions for the doctor, only about results or advice present in the data.
- conclusion: 3-5 sentences connecting ALL documents together (e.g. semen analysis + blood tests): what
  looks reassuring, what needs the doctor. Only from the data. No diagnosis, no percentages of risk.
  Mention every lab comment and every item of test_results_to_discuss. Never say that there is no
  infection or no disease beyond the tests that are listed as negative.
- doctor_points: empty list (built elsewhere).
- lifestyle: 3-5 general, well-established healthy-living tips that fit these documents, e.g. not smoking,
  limiting alcohol, regular sleep and physical activity, avoiding prolonged heat on the testicles (hot baths,
  sauna, laptop on the lap) for a sperm analysis, protected sex until results are discussed when infection
  tests are involved, asking the doctor about vaccination when a test says "not protected".
  NEVER recommend supplements, vitamins, minerals, antioxidants, medicines, products or doses."""


HEAD = {
    "fr": {"short": "En bref", "out": "Valeurs en dehors de la norme du laboratoire",
           "none_out": "Toutes les valeurs qui ont une norme du laboratoire sont dans cette norme.",
           "advice": "Ce que le laboratoire conseille pour vos résultats", "you": "vous",
           "todo": "Conseil", "in": "Valeurs dans la norme du laboratoire", "norm": "norme",
           "find": "Résultats écrits", "norange": "Valeurs sans norme fournie par le laboratoire",
           "ai": "MedGemma suggère {r}, à confirmer avec votre médecin", "q": "Questions à poser à votre médecin",
           "neg": "Tests négatifs (selon les seuils imprimés par le laboratoire)",
           "disc": "Résultats de tests à voir avec votre médecin", "lab": "Commentaires du laboratoire",
           "concl": "Conclusion (tous les documents)", "doc": "Points à aborder avec votre médecin",
           "life": "Conseils généraux d'hygiène de vie",
           "cls": {"positive": "positif", "borderline": "zone douteuse", "not_protected": "non protégé",
                   "protected": "protégé", "other": "voir le laboratoire"}},
    "en": {"short": "In short", "out": "Values outside the lab's range",
           "none_out": "All values that have a lab range are within that range.",
           "advice": "What the lab advises for your results", "you": "you",
           "todo": "Advice", "in": "Values within the lab's range", "norm": "range",
           "find": "Written results", "norange": "Values without a range from the lab",
           "ai": "MedGemma suggests {r}, to confirm with your doctor", "q": "Questions for your doctor",
           "neg": "Negative tests (by the lab's printed cutoffs)",
           "disc": "Test results to discuss with your doctor", "lab": "Lab comments",
           "concl": "Conclusion (all documents)", "doc": "Points to raise with your doctor",
           "life": "General healthy-living tips",
           "cls": {"positive": "positive", "borderline": "borderline zone", "not_protected": "not protected",
                   "protected": "protected", "other": "see the lab"}},
}


NO_SUPPLEMENTS = re.compile(r"suppl[ée]ment|compl[ée]ment|vitamin|zinc|s[ée]l[ée]nium|antioxyd|coenzyme|"
                            r"om[ée]ga|fer\b|iron\b|folate|acide folique|\d+\s*mg|m[ée]dicament|medicine|pill",
                            re.I)


def build_explanation(lang, results, advice, prose, comments=()):
    """The lists come straight from the checked data; the AI only writes the plain-language parts."""
    h = HEAD[lang]
    val = lambda r: f"{r['value']} {r['unit']}".strip()
    out = [h["short"], prose.get("in_short", "").strip(), ""]
    outside = [r for r in results if r["status"] in ("high", "low") and not r.get("ai_range")]
    out.append(h["out"])
    if outside:
        paras = {p["name"]: p["text"] for p in prose.get("outside_paragraphs", [])}
        for r in outside:
            out.append(f"• {r['name']} : {val(r)} ({h['norm']} {r['reference_range']})")
            if paras.get(r["name"]):
                out.append("  " + paras[r["name"]])
    else:
        out.append(h["none_out"])
    out.append("")
    if advice:
        out.append(h["advice"])
        for a in advice:
            line = f"• {a['condition']} ({h['you']} : {a['your_result']})"
            if a.get("interpretation"):
                line += f" : {a['interpretation']}"
            out.append(line)
            if a.get("advice"):
                out.append(f"  {h['todo']} : {a['advice']}")
        out.append("")
    inside = [r for r in results if r["status"] == "normal" and not r.get("ai_range")]
    if inside:
        out.append(h["in"])
        out += [f"• {r['name']} : {val(r)} ({h['norm']} {r['reference_range']})" for r in inside]
        out.append("")
    negs = [r for r in results if r["status"] == "negative"]
    if negs:
        out.append(h["neg"])
        out += [f"• {r['name']} : {val(r)} ({r['band_meaning']})" for r in negs]
        out.append("")
    disc = [r for r in results if r["status"] in ("positive", "borderline", "not_protected", "protected", "other")]
    if disc:
        out.append(h["disc"])
        out += [f"• {r['name']} : {val(r)} → {h['cls'][r['status']]} ({r['band_meaning']})" for r in disc]
        out.append("")
    if comments:
        out.append(h["lab"])
        out += [f"• {c}" for c in comments]
        out.append("")
    finds = [r for r in results if r["status"] == "finding"]
    if finds:
        plain = {f["name"]: f["plain"] for f in prose.get("findings", [])}
        out.append(h["find"])
        out += [f"• {r['name']} : {r['value']}" + (f" → {plain[r['name']]}" if plain.get(r["name"]) else "")
                for r in finds]
        out.append("")
    norange = [r for r in results if r["status"] == "unclear" or r.get("ai_range")]
    if norange:
        out.append(h["norange"])
        out += [f"• {r['name']} : {val(r)}" + (f" ({h['ai'].format(r=r['reference_range'])})" if r.get("ai_range") else "")
                for r in norange]
        out.append("")
    if prose.get("conclusion", "").strip():
        out += [h["concl"], prose["conclusion"].strip(), ""]
    pts = []
    for r in results:
        if r["status"] in ("high", "low") and not r.get("ai_range"):
            pts.append(f"{r['name']} : {val(r)} ({h['norm']} {r['reference_range']})")
        elif r["status"] in ("positive", "borderline", "not_protected", "other"):
            pts.append(f"{r['name']} : {h['cls'][r['status']]} ({r['band_meaning']})")
    pts += [a["advice"] or a["condition"] for a in advice]
    pts += [h["lab"] + " : " + c.splitlines()[0] + (" …" if "\n" in c else "") for c in comments]
    if pts:
        out.append(h["doc"])
        out += [f"• {x}" for x in pts]
        out.append("")
    life = list(dict.fromkeys(x.strip() for x in prose.get("lifestyle", [])
                              if x.strip() and not NO_SUPPLEMENTS.search(x)))[:5]
    if life:
        out.append(h["life"])
        out += [f"• {x}" for x in life]
        out.append("")
    qs = [q for q in prose.get("questions", []) if q.strip()][:4]
    if qs:
        out.append(h["q"])
        out += [f"{i}. {q}" for i, q in enumerate(qs, 1)]
    return "\n".join(out).strip()


# ---------------------------------------------------------------- checks (plain code, no AI)

NUM = r"(\d+(?:[.,]\d+)?)"
IS_NUMBER = re.compile(r"\s*[<>≤≥]?\s*\d")


def to_float(x):
    return float(x.replace(",", "."))


def numbers_in(text):
    return {str(to_float(n)) for n in re.findall(r"\d+(?:[.,]\d+)?", text or "")}


def first_number(text):
    m = re.search(r"([<>≤≥]?)\s*" + NUM, text or "")
    return (m.group(1), to_float(m.group(2))) if m else (None, None)


LOWER = r"(?:<|≤|inf\S*(?:\s*ou\s*[ée]g\S*)?\s*(?:à|a)?)"
UPPER = r"(?:>|≥|sup\S*(?:\s*ou\s*[ée]g\S*)?\s*(?:à|a)?)"


def compare_with_range(value, rng):
    """Plain arithmetic, never an AI guess. Returns normal/high/low, or None if not comparable.
    A limit written '>' or '<' in a reference table is read as '≥'/'≤' (labs print ≥ that way)."""
    v = (value or "").strip()
    if not IS_NUMBER.match(v):
        return None  # text finding, e.g. "Absence de leucocytes"
    vsign, val = first_number(v)
    r = (rng or "").strip().lstrip("(").strip()
    m = re.match(r"(?:entre\s*)?" + NUM + r"\s*[^\d\s\-–]{0,12}\s*(?:-|–|à|et)\s*" + NUM, r, re.I)
    if m:
        lo, hi = to_float(m.group(1)), to_float(m.group(2))
        if vsign in ("<", "≤"):
            return "normal" if lo <= 0 and val <= hi else None
        return "low" if val < lo else "high" if val > hi else "normal"
    m = re.match(LOWER + r"\s*" + NUM, r, re.I)
    if m:
        lim = to_float(m.group(1))
        if vsign in ("<", "≤"):
            return "normal" if val <= lim else None
        return "high" if val > lim else "normal"
    m = re.match(UPPER + r"\s*" + NUM, r, re.I)
    if m:
        lim = to_float(m.group(1))
        if vsign in (">", "≥"):
            return "normal" if val >= lim else None
        return "low" if val < lim else "normal"
    return None


STOP = {"de", "en", "la", "le", "les", "du", "des", "d", "l", "et", "ou", "par", "au", "aux", "dan", "un", "une"}
SYNONYMS = {"spermatozoide": "sperm", "spermatique": "sperm", "spz": "sperm", "sperme": "sperm",
            "forme": "morphologie", "leucocyte": "leucocyte", "gb": "leucocyte", "vivante": "vitalite",
            "progressif": "progressive", "immobile": "immobile"}
QUALIFIERS = {"non", "progressive", "total", "totale", "apre", "apres", "migration", "natif", "traite",
              "final", "a", "b", "c", "d", "avant", "jeun"}


def norm_name(n):
    import unicodedata
    n = unicodedata.normalize("NFKD", (n or "").lower().replace("globules blancs", "leucocytes"))
    n = "".join(c for c in n if not unicodedata.combining(c))
    n = re.sub(r"\(.*?\)", " ", n)
    out = []
    for w in re.findall(r"[a-z0-9]+", n):
        w = w[:-1] if w.endswith("s") and len(w) > 3 else w
        w = SYNONYMS.get(w, w)
        if w not in STOP and not w.isdigit():
            out.append(w)
    return out


def same_parameter(a, b):
    """Two labels name the same parameter: same words, or one adds only non-qualifying words."""
    A, B = set(norm_name(a)), set(norm_name(b))
    if not A or not B:
        return False
    if A == B:
        return True
    if A <= B or B <= A:
        return not ((A ^ B) & QUALIFIERS)
    return False


def label_windows(rows, i):
    """The row itself, plus a neighbour line only when it is a lone wrapped label (one cell, no number)."""
    lone = lambda t: not numbers_in(t) and "|" not in t
    yield rows[i]
    if i > 0 and lone(rows[i - 1]):
        yield rows[i - 1] + " " + rows[i]
    if i + 1 < len(rows) and lone(rows[i + 1]):
        yield rows[i] + " " + rows[i + 1]
    if 0 < i < len(rows) - 1 and lone(rows[i - 1]) and lone(rows[i + 1]):
        yield rows[i - 1] + " " + rows[i] + " " + rows[i + 1]  # value centred on a two-line label


def ground_result(r, rows):
    """Find the row where this label and this value are printed together. Returns row index or None."""
    name_words = set(norm_name(r["name"]))
    vnums = numbers_in(r["value"])
    vwords = set(norm_name(r["value"]))
    if not name_words:
        return None
    for i, row in enumerate(rows):
        if "non" in norm_name(row) and "non" not in name_words:
            continue  # "Mobilité non progressive" is not "Mobilité progressive"
        for w in label_windows(rows, i):
            ww = set(norm_name(w))
            if not name_words <= ww:
                continue
            if vnums and vnums <= numbers_in(row):
                return i
            if not vnums and vwords and vwords <= set(norm_name(row)):
                return i
    return None


def row_window(rows, i):
    return " ".join(rows[max(0, i - 1): i + 2])


def numbers_on_rows(text, rows):
    return numbers_in(text) <= numbers_in(" ".join(rows))


def apply_rules(rules, results):
    """Which of the lab's 'if result -> advice' rules match this patient's results. Plain code."""
    applied = []
    firsts = {}
    for r in results:  # rules apply to the main measurement, not to later repeats (e.g. after migration)
        firsts.setdefault(" ".join(sorted(set(norm_name(r["name"])))), r)
    main = list(firsts.values())
    for rule in rules:
        cond = rule.get("condition", "")
        m = re.match(r"(.*?)\s*(" + LOWER + "|" + UPPER + r")\s*" + NUM, cond, re.I)
        hit = None
        if m:
            param, op, lim = m.group(1).strip(" :"), m.group(2), m.group(3)
            for r in main:
                if same_parameter(param, r["name"]) and IS_NUMBER.match(r["value"]):
                    # the condition is met when the value falls on the condition's side
                    inside = compare_with_range(r["value"], op + " " + lim)
                    vsign, _ = first_number(r["value"])
                    if inside == "normal" and not vsign:
                        hit = r
                    break
        else:
            cw = set(norm_name(cond))
            for r in main:
                if cw and cw <= set(norm_name(r["name"] + " " + r["value"])):
                    hit = r
                    break
        if hit:
            applied.append({"condition": cond, "your_result": f"{hit['name']}: {hit['value']} {hit['unit']}".strip(),
                            "interpretation": rule.get("interpretation", ""), "advice": rule.get("advice", "")})
    return applied

def band_contains(value, rng):
    """Does the value fall in a band printed by the lab ('< 0,90', '> 1,20 et < 4,80', '0.9 à 1.0',
    '> ou = 1.00', 'supérieure à 12')? True / False / None when the band cannot be read."""
    if not IS_NUMBER.match(value or ""):
        return None
    vsign, v = first_number(value)
    t = (rng or "").lower().replace(",", ".")
    t = re.sub(r">\s*ou\s*=\s*(?:à|a)?", "≥", t)
    t = re.sub(r"<\s*ou\s*=\s*(?:à|a)?", "≤", t)
    t = re.sub(r"sup[ée]rieure?s?\s*ou\s*[ée]gale?s?\s*(?:à|a)", "≥", t)
    t = re.sub(r"inf[ée]rieure?s?\s*ou\s*[ée]gale?s?\s*(?:à|a)", "≤", t)
    t = re.sub(r"sup[ée]rieure?s?\s*(?:à|a)", ">", t)
    t = re.sub(r"inf[ée]rieure?s?\s*(?:à|a)", "<", t)
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(?:à|a|-|–)\s*([<≤]?)\s*(\d+(?:\.\d+)?)", t)
    conds = []
    if m:
        conds = [("≥", float(m.group(1))), (m.group(2) or "≤", float(m.group(3)))]
    else:
        conds = [(op, float(n)) for op, n in re.findall(r"([<>≤≥])\s*(\d+(?:\.\d+)?)", t)]
    if not conds:
        return None
    if vsign in ("<", "≤", ">", "≥"):
        return None  # a value like "< 1" cannot be placed safely
    ok = {"<": lambda a, b: a < b, "≤": lambda a, b: a <= b, ">": lambda a, b: a > b, "≥": lambda a, b: a >= b}
    return all(ok[op](v, n) for op, n in conds)


def band_class(meaning):
    m = (meaning or "").lower()
    if re.search(r"douteu|limite|zone grise|[ée]quivoque|ind[ée]termin", m):
        return "borderline"
    if re.search(r"n[ée]gati|absence|non d[ée]tect", m):
        return "negative"
    if re.search(r"protect", m):
        return "protected"
    if re.search(r"positi|pr[ée]sence", m):
        return "positive"
    return "other"


def evaluate_bands(r):
    """Status from the lab's own printed bands, exactly as printed (works for reversed tests too)."""
    bands = r.get("bands") or []
    hits = [b for b in bands if band_contains(r["value"], b["range"])]
    if hits:
        b = hits[0]
        txt = b["meaning"] if b["meaning"] == b["range"] else f"{b['range']} : {b['meaning']}"
        r["status"], r["band_meaning"] = band_class(b["meaning"]), re.sub(r"\s*\|\s*", " : ", txt)
        return True
    if len(bands) == 1 and band_contains(r["value"], bands[0]["range"]) is False:
        c = band_class(bands[0]["meaning"])
        if c == "protected":
            txt = bands[0]["meaning"] if bands[0]["meaning"] == bands[0]["range"] else f"{bands[0]['range']} : {bands[0]['meaning']}"
            r["status"], r["band_meaning"] = "not_protected", "seuil non atteint : " + txt
            return True
    return False


BAND_ROW = re.compile(r"^\s*(?:[<>≤≥]|\d)|sup[ée]rieure?\s*(?:ou\s*[ée]gale?\s*)?(?:à|a)\s*\d|"
                      r"inf[ée]rieure?\s*(?:ou\s*[ée]gale?\s*)?(?:à|a)\s*\d", re.I)


def bands_from_rows(rows, i):
    """The lab's interpretation lines printed under the result on row i, read by code (verbatim)."""
    bands = []
    for row in rows[i + 1: i + 9]:
        if re.match(r"^[A-Za-zÀ-ÿ°'’ ]+\s*\|\s*[<>≤≥]?\s*\d", row) and not BAND_ROW.match(row):
            break  # next result row ("Label | 0.9 | ...")
        text = re.sub(r"^[.\s|]+", "", row).strip()
        if numbers_in(text) and BAND_ROW.search(text) and band_class(text) != "other" \
                and band_contains("1", text) is not None:
            bands.append({"range": text, "meaning": text})
    return bands


THRESHOLD_ROW = re.compile(r"^(?P<name>[A-Za-zÀ-ÿ'’ ]{4,}?)\s+(?P<rng>(?:inf\S*|sup\S*|<|>|≤|≥)[^:|]*?\d+(?:[.,]\d+)?\s*%?)"
                           r"\s*[:|]\s*(?:bon|normal|favorable)", re.I)


def thresholds_from_rows(rows):
    """'Taux de fragmentation inf. ou eg. à 25% : bon pronostic' -> a reference row, read by code."""
    out = []
    for row in rows:
        m = THRESHOLD_ROW.match(row)
        if m:
            out.append({"name": m.group("name").strip(), "reference_range": m.group("rng").strip()})
    return out


ASSAY_UNIT = re.compile(r"s/co|index|ratio|\bdo\b|ui/ml|u/ml", re.I)

# ---------------------------------------------------------------- pipeline


def run_job(job, files, lang):
    log = job["log"]

    def step(msg):
        log.append({"t": time.strftime("%H:%M:%S"), "msg": msg})

    try:
        with MODEL_LOCK:
            docs = []
            for name, data in files:
                pages = to_pages(name, data)
                docs.append((name, pages))
                step(f"Opened {name}: {len(pages)} page(s)")

            step("Loading the reader model (Qwen3-VL)…")
            reader = ensure_only_loaded(CFG["reader_model"], CFG["reader_context"])

            results, meta, table, rules, dropped = [], [], [], [], []
            for name, pages in docs:
                for pno, page in enumerate(pages, 1):
                    rows = page["rows"]
                    step(f"Reading {name}, page {pno}/{len(pages)}…")
                    content = [{"type": "text", "text":
                                "ROWS of this page (one printed row per line, cells separated by |):\n"
                                + "\n".join(rows)[:9000]},
                               img_part(page["png"])]
                    out = parse_json(chat(reader, [{"role": "system", "content": READER_PROMPT},
                                                   {"role": "user", "content": content}],
                                          schema=RESULT_SCHEMA, max_tokens=6000))
                    where = f"{name} p.{pno}"
                    # a page where several "values" start with < or > is a reference table, not results
                    limits = [r for r in out.get("results", []) if re.match(r"\s*[<>≤≥]", r.get("value", ""))]
                    if len(limits) >= 3:
                        for r in limits:
                            out.setdefault("reference_table", []).append(
                                {"name": r["name"], "reference_range": f"{r['value']} {r['unit']}".strip()})
                        out["results"] = [r for r in out["results"] if r not in limits]
                    conditions = [r for r in out.get("results", []) if not r["value"].strip()
                                  and re.search(r"[<>≤≥]|présence|absence|non respect", r["name"], re.I)]
                    if len(conditions) >= 3 and not out.get("advice_rules"):
                        step(f"Page {pno} looks like the lab's advice table, reading it as rules…")
                        ro = parse_json(chat(reader, [{"role": "system", "content": RULES_PROMPT},
                                                      {"role": "user", "content": content}],
                                             schema=RULES_SCHEMA, max_tokens=6000))
                        out["advice_rules"] = ro.get("advice_rules", [])
                        out["results"] = [r for r in out["results"] if r not in conditions]
                    for r in out.get("results", []):
                        r["value"], r["unit"] = r["value"].strip(), r["unit"].strip()
                        if r["unit"] and r["value"].endswith(r["unit"]):
                            r["value"] = r["value"][: -len(r["unit"])].strip()
                        if not r["value"]:
                            if r.get("reference_range"):  # a reference row, not a result
                                out.setdefault("reference_table", []).append(
                                    {"name": r["name"], "reference_range": r["reference_range"]})
                            continue
                        th = re.match(r"(.*?)\s*((?:" + LOWER + "|" + UPPER + r"|entre)\s*" + NUM + r".*)$", r["name"], re.I)
                        if th and not IS_NUMBER.match(r["value"]):
                            # a threshold sentence, not a result: keep only the "good" side as a range
                            if re.search(r"bon|normal|favorable", r["value"], re.I):
                                out.setdefault("reference_table", []).append(
                                    {"name": th.group(1).strip(" :"), "reference_range": th.group(2).strip()})
                            continue
                        if not IS_NUMBER.match(r["value"]) and len(r["value"].split()) > 6:
                            out["lab_notes"] = (out.get("lab_notes", "") + " " + r["name"] + " : " + r["value"]).strip()
                            continue  # a sentence about the method, not a result
                        i = ground_result(r, rows) if rows else 0
                        if i is None:
                            dropped.append(f"{r['name']} = {r['value']} ({where})")
                            continue  # label and value are not printed together: never show it
                        code_bands = bands_from_rows(rows, i) if rows else []
                        r["bands"] = code_bands or [b for b in r.get("bands", []) if re.search(r"\d", b.get("range", ""))
                                                    and (not rows or numbers_on_rows(b["range"], rows))]
                        rng = r.get("reference_range", "")
                        if not re.search(r"\d", rng) or (rows and not numbers_in(rng) <= numbers_in(row_window(rows, i))):
                            r["reference_range"] = ""
                        r["source"] = where
                        r["range_source"] = "lab" if r["reference_range"] else ""
                        results.append(r)
                    out["reference_table"] = out.get("reference_table", []) + thresholds_from_rows(rows)
                    for t in out.get("reference_table", []):
                        rng = t.get("reference_range", "")
                        if re.search(r"\d", rng) and (not rows or numbers_on_rows(rng, rows)):
                            table.append({**t, "where": where})
                    for rule in out.get("advice_rules", []):
                        if rule.get("condition") and (not rows or numbers_on_rows(rule["condition"], rows)):
                            rules.append(rule)
                    meta.append({k: out.get(k, "") for k in ("document_type", "date", "report_comments", "lab_notes")}
                                | {"file": where})
            # same row read twice (e.g. once per pass) -> keep one
            seen_keys, unique = set(), []
            for r in results:
                key = (tuple(norm_name(r["name"])), tuple(norm_name(r.get("section", ""))), r["value"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    unique.append(r)
            results = unique
            # the exact same label printed again in another section (e.g. after migration): say which
            firsts = set()
            for r in results:
                k = r["name"].strip().lower()
                if k in firsts and r.get("section"):
                    r["name"] = f"{r['name']} ({r['section']})"
                firsts.add(k)
            step(f"Found {len(results)} result(s), {len(table)} reference value(s), {len(rules)} lab advice rule(s)."
                 + (f" Ignored {len(dropped)} reading(s) not found on the page." if dropped else ""))

            # ranges printed elsewhere (a reference table on another page or file), plain matching
            used = set()
            for r in results:
                if r["reference_range"] or not IS_NUMBER.match(r["value"]):
                    continue
                base = r["name"]
                key = " ".join(sorted(set(norm_name(base))))
                if key in used:
                    continue  # only the first, main measurement takes the table's range
                for t in table:
                    if same_parameter(base, t["name"]):
                        r["reference_range"] = t["reference_range"]
                        r["range_source"] = f"lab (reference table, {t['where']}: {t['name']})"
                        used.add(key)
                        break

            for r in results:
                if evaluate_bands(r):
                    if lang == "en":
                        r["band_meaning"] = r["band_meaning"].replace("seuil non atteint : ", "threshold not reached: ")
                    continue
                if r["reference_range"]:
                    r["status"] = compare_with_range(r["value"], r["reference_range"]) or "unclear"

            # MedGemma only for plain numbers: never for test-specific cutoffs (S/CO, index, UI/mL...)
            missing = [r for r in results if "status" not in r and not r["reference_range"]
                       and IS_NUMBER.match(r["value"]) and not r.get("bands")
                       and not ASSAY_UNIT.search(r.get("unit", ""))]
            if missing:
                step(f"{len(missing)} number(s) have no range from the lab. Switching to MedGemma to cross-check…")
                checker = ensure_only_loaded(CFG["checker_model"], CFG["checker_context"])
                listing = "\n".join(f"{i}. {r['name']}: {r['value']} {r['unit']}" for i, r in enumerate(missing, 1))
                ctx = ", ".join(sorted({m["document_type"] for m in meta if m.get("document_type")}))
                chk = parse_json(chat(checker, [{"role": "user", "content":
                                      f"Exam type: {ctx}. These French lab results have no reference range printed. "
                                      "For each, give the usual reference range for an adult in the SAME unit, "
                                      "written like '>= 30' or '10-150' or '< 1'. Only give a range that official "
                                      "guidelines (WHO, French HAS, standard lab practice) actually define for this "
                                      "exact parameter. If they define none, or you are unsure, write 'none' with "
                                      "low confidence. Keep each item's number as 'index'.\n" + listing}],
                                      schema=CHECK_SCHEMA))
                by_idx = {i["index"]: i for i in chk.get("items", [])}
                for n, r in enumerate(missing, 1):
                    c = by_idx.get(n)
                    rng = (c or {}).get("typical_adult_range", "")
                    usable = (c and c["confidence"] != "low" and re.search(r"\d", rng)
                              and compare_with_range(r["value"], rng) is not None
                              and numbers_in(rng) != numbers_in(r["value"]))  # not just the value echoed
                    if usable:
                        r["reference_range"] = rng
                        r["range_source"] = f"MedGemma (general typical range, confidence {c['confidence']})"
                        r["status"] = compare_with_range(r["value"], rng)
                        r["ai_range"] = True
                    else:
                        r["status"] = "unclear"
                step("Switching back to Qwen3-VL for the explanation…")
                ensure_only_loaded(CFG["reader_model"], CFG["reader_context"])
            for r in results:
                r.setdefault("status", "finding" if not IS_NUMBER.match(r["value"]) else "unclear")

            advice = apply_rules(rules, results)
            if rules:
                step(f"{len(advice)} of the lab's {len(rules)} advice rule(s) match your results.")
            explainer = reader  # MedGemma 1.5 prints its reasoning, so Qwen writes the prose

            step("Writing the simple explanation…")

            def brief(r):
                return {k: r.get(k, "") for k in ("name", "value", "unit", "reference_range", "status")}
            comments = []
            for m in meta:
                c = (m.get("report_comments") or "").strip()
                if c and c not in comments:
                    comments.append(c)
            data = {"documents": sorted({m.get("document_type", "") for m in meta} - {""}),
                    "OUTSIDE_LAB_RANGE": [brief(r) for r in results
                                          if r["status"] in ("high", "low") and not r.get("ai_range")],
                    "lab_advice_that_applies": advice,
                    "within_range": [r["name"] for r in results if r["status"] == "normal" and not r.get("ai_range")],
                    "negative_tests": [r["name"] for r in results if r["status"] == "negative"],
                    "test_results_to_discuss": [{"name": r["name"], "value": f"{r['value']} {r['unit']}",
                                                 "lab_meaning": r.get("band_meaning", ""), "status": r["status"]}
                                                for r in results if r["status"] in
                                                ("positive", "borderline", "not_protected", "protected", "other")],
                    "lab_comments": comments,
                    "written_findings": [{"name": r["name"], "value": r["value"]} for r in results
                                         if r["status"] == "finding"],
                    "no_range_available": [r["name"] for r in results
                                           if r["status"] == "unclear" or r.get("ai_range")]}
            prose = parse_json(chat(explainer, [{"role": "system", "content": explain_prompt(lang)},
                                                {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
                                    schema=EXPLAIN_SCHEMA, max_tokens=4000, temperature=0.1))
            explanation = build_explanation(lang, results, advice, prose, comments)
            job.update(status="done", results=results, documents=meta, explanation=explanation,
                       advice=advice, explained_by=explainer, ignored=dropped)
            step("Done.")
    except Exception as e:  # report to the page instead of crashing
        job.update(status="error", error=f"{type(e).__name__}: {e}")
        step("Error: " + job["error"])


def answer_question(body):
    """Follow-up chat about one analysed document set."""
    job = JOBS.get(body.get("job", ""))
    if not job or job.get("status") != "done":
        return {"error": "Analysez d'abord un document." if body.get("lang", "fr") == "fr"
                else "Analyse a document first."}
    lang = body.get("lang", "fr")
    system = (f"You answer questions about the person's own medical results, in {LANG[lang]}, "
              "in the simplest words, in 3 to 6 short sentences: what the test measures, what the value means here, "
              "common reasons for such a value. Never say whether it is serious or not. Use only the data below; if the answer is not in it, "
              "say so. Do not diagnose; suggest asking the doctor when it matters.\n\nDATA:\n"
              + json.dumps({"documents": job["documents"], "results": job["results"],
                            "lab_advice_that_applies": job.get("advice", []),
                            "explanation_already_given": job["explanation"]}, ensure_ascii=False))
    history = [m for m in body.get("messages", []) if m.get("role") in ("user", "assistant")][-12:]
    try:
        with MODEL_LOCK:
            model = ensure_only_loaded(CFG["reader_model"], CFG["reader_context"])
            return {"answer": chat(model, [{"role": "system", "content": system}] + history,
                                   max_tokens=1200, temperature=0.3), "model": model}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

# ---------------------------------------------------------------- HTTP


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep medical file names out of the terminal
        pass

    def send(self, code, body, ctype="application/json"):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/status":
            try:
                ms = [m for m in list_models() if m.get("type") == "llm"]
                return self.send(200, {"lmstudio": True, "models": [
                    {"key": m["key"], "loaded": bool(m.get("loaded_instances"))} for m in ms],
                    "reader": CFG["reader_model"], "checker": CFG["checker_model"]})
            except Exception as e:
                return self.send(200, {"lmstudio": False, "error": str(e)})
        if self.path.startswith("/api/jobs/"):
            job = JOBS.get(self.path.rsplit("/", 1)[-1])
            return self.send(200, job) if job else self.send(404, {"error": "unknown job"})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/chat":
            return self.send(200, answer_question(body))
        if self.path != "/api/analyze":
            return self.send(404, {"error": "not found"})
        files = [(f["name"], base64.b64decode(f["data"])) for f in body["files"]]
        job_id = uuid.uuid4().hex
        JOBS[job_id] = {"status": "running", "log": []}
        threading.Thread(target=run_job, args=(JOBS[job_id], files, body.get("lang", "fr")),
                         daemon=True).start()
        self.send(200, {"job": job_id})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", CFG["port"]), Handler)
    print(f"Open http://127.0.0.1:{CFG['port']}  (local only, Ctrl+C to stop)")
    srv.serve_forever()
