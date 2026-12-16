"""
Web interface for the Breast Cancer Prediction System (diagnosis + staging).
No extra installs: uses only Python's standard library + bc_system.py.

Run:   python webapp.py          then open  http://localhost:8000
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from sklearn.datasets import load_breast_cancer

import bc_system as bc

# make sure models exist
if not (bc.MODEL_DIR / "diagnosis.joblib").exists():
    bc.train_diagnosis()
if not (bc.MODEL_DIR / "staging.joblib").exists():
    bc.train_staging()

_d = load_breast_cancer(as_frame=True)
META = {
    "features": list(_d.data.columns),
    "samples": {
        "Malignant example": _d.data[_d.target == 0].iloc[0].round(4).to_dict(),
        "Benign example": _d.data[_d.target == 1].iloc[0].round(4).to_dict(),
    },
}

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Breast Cancer Prediction & Staging</title>
<style>
:root{--bg:#f6f7fb;--card:#fff;--ink:#1d2433;--mute:#667085;--pink:#c2185b;--line:#e4e7ee;--ok:#1b8a5a;--bad:#c62828}
@media(prefers-color-scheme:dark){:root{--bg:#12151c;--card:#1b2030;--ink:#e8ebf3;--mute:#9aa4b8;--line:#2b3247;--pink:#ff6fa5;--ok:#4cc38a;--bad:#ff7b7b}}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:22px 20px;background:linear-gradient(135deg,#c2185b,#7b1fa2);color:#fff}
header h1{margin:0;font-size:1.4rem}header p{margin:4px 0 0;opacity:.9;font-size:.9rem}
main{max-width:1000px;margin:18px auto;padding:0 14px;display:grid;gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
h2{margin:0 0 10px;font-size:1.05rem}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
label{font-size:.75rem;color:var(--mute);display:block;margin-bottom:3px}
input,select{width:100%;padding:7px 8px;border:1px solid var(--line);border-radius:8px;background:transparent;color:var(--ink);font-size:.9rem}
button{padding:9px 14px;border:0;border-radius:8px;background:var(--pink);color:#fff;font-weight:600;cursor:pointer;margin:6px 6px 0 0}
button.alt{background:transparent;color:var(--pink);border:1px solid var(--pink)}
.bar{height:14px;border-radius:7px;background:var(--line);overflow:hidden;margin:6px 0}
.bar>div{height:100%;background:var(--bad)}
.pill{display:inline-block;padding:4px 12px;border-radius:99px;font-weight:700;color:#fff}
.stages{display:flex;gap:4px;flex-wrap:wrap;margin:8px 0}
.stages span{padding:5px 9px;border-radius:6px;background:var(--line);font-size:.8rem}
.stages span.on{background:var(--pink);color:#fff;font-weight:700}
.warn{font-size:.78rem;color:var(--mute)}
details summary{cursor:pointer;color:var(--pink);font-weight:600;margin-bottom:8px}
</style></head><body>
<header><h1>Breast Cancer Prediction &amp; Staging</h1>
<p>Step 1: benign vs malignant &nbsp;|&nbsp; Step 2: AJCC anatomic stage (0, I to IV)</p></header>
<main>
<div class="card"><h2>1. Clinical details (for staging)</h2><div class="grid" id="clin"></div></div>
<div class="card"><h2>2. Cell-nucleus measurements (for diagnosis)</h2>
<button class="alt" onclick="load('Malignant example')">Load malignant sample</button>
<button class="alt" onclick="load('Benign example')">Load benign sample</button>
<details open style="margin-top:10px"><summary>30 WDBC features</summary><div class="grid" id="wdbc"></div></details></div>
<div class="card"><button onclick="run('predict')">Run full pipeline</button>
<button class="alt" onclick="run('stage')">Stage only</button>
<div id="out" style="margin-top:12px"></div></div>
<p class="warn">Research prototype for education. Not a medical device and not a diagnosis. Confirm with biopsy and an oncologist.</p>
</main>
<script>
const CLIN=[["tumor_size_mm","Tumour size (mm)",34,"number"],["positive_nodes","Positive lymph nodes",2,"number"],
["age","Age",52,"number"],["ki67_pct","Ki-67 (%)",22,"number"],
["grade","Grade",2,"sel",[1,2,3]],["chest_wall_or_skin","Chest wall / skin involved",0,"sel",[0,1]],
["distant_mets","Distant metastasis",0,"sel",[0,1]],["er_positive","ER positive",1,"sel",[0,1]],
["pr_positive","PR positive",1,"sel",[0,1]],["her2_positive","HER2 positive",0,"sel",[0,1]]];
const ORDER=["0","IA","IB","IIA","IIB","IIIA","IIIB","IIIC","IV"];
let META;
const $=id=>document.getElementById(id);
function field(id,label,val,type,opts){
 const i=type==="sel"?`<select id="${id}">${opts.map(o=>`<option ${o==val?"selected":""}>${o}</option>`).join("")}</select>`
  :`<input id="${id}" type="number" step="any" value="${val}">`;
 return `<div><label for="${id}">${label}</label>${i}</div>`}
async function init(){
 META=await (await fetch("/api/meta")).json();
 $("clin").innerHTML=CLIN.map(c=>field(c[0],c[1],c[2],c[3],c[4])).join("");
 $("wdbc").innerHTML=META.features.map(f=>field("w_"+f,f,0,"number")).join("");
 load("Malignant example")}
function load(k){const s=META.samples[k];META.features.forEach(f=>$("w_"+f).value=s[f])}
const num=v=>Number(v);
function body(){
 const clinical={};CLIN.forEach(c=>clinical[c[0]]=num($(c[0]).value));
 const wdbc={};META.features.forEach(f=>wdbc[f]=num($("w_"+f).value));
 return {clinical,wdbc}}
function stageHTML(s){
 const cur=String(s.rule_based_stage);
 let h=`<h3>Stage: <span class="pill" style="background:var(--pink)">${cur}</span> &nbsp;<small>TNM ${s.TNM}</small></h3>`;
 h+=`<div class="stages">${ORDER.map(o=>`<span class="${o===cur?"on":""}">${o}</span>`).join("")}</div>`;
 if(s.ml_stage){h+=`<p>ML model predicts <b>${s.ml_stage}</b>. Top 3: `+
  Object.entries(s.ml_top3).map(([k,v])=>`${k} (${(v*100).toFixed(1)}%)`).join(", ")+`</p>`}
 return h}
async function run(kind){
 $("out").innerHTML="Working...";
 try{
  const r=await fetch("/api/"+kind,{method:"POST",body:JSON.stringify(body())});
  const d=await r.json();let h="";
  if(d.error){$("out").innerHTML=`<b style="color:var(--bad)">${d.error}</b>`;return}
  if(d.diagnosis){const m=d.diagnosis.p_malignant,mal=d.diagnosis.label==="Malignant";
   h+=`<h3>Diagnosis: <span class="pill" style="background:${mal?"var(--bad)":"var(--ok)"}">${d.diagnosis.label}</span></h3>
   <div>Probability of malignancy: <b>${(m*100).toFixed(1)}%</b></div>
   <div class="bar"><div style="width:${m*100}%"></div></div>`}
  h+= typeof d.staging==="string" ? `<p>${d.staging}</p>` : stageHTML(d.staging);
  $("out").innerHTML=h
 }catch(e){$("out").innerHTML="Error: "+e}}
init();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload, ctype="application/json"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/api/meta":
            self._send(200, META)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/predict":
                self._send(200, bc.full_pipeline(req["wdbc"], req["clinical"]))
            elif self.path == "/api/stage":
                self._send(200, {"staging": bc.predict_stage(req["clinical"])})
            else:
                self._send(404, {"error": "not found"})
        except Exception as e:  # show friendly error in UI
            self._send(400, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("Open http://localhost:8000  (Ctrl+C to stop)")
    HTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
