"""Local page for reviewing doubtful training labels.

  python3 code/label_review.py            # then open http://localhost:8765
  SKYCLASS_DATA=skyclass-dataset python3 src/label_review.py   # if the dataset is in another folder
Shows the images from runs/review_items.json where the models doubt the label (label probability
< 0.5, or the models confidently predict another class), each with its near-identical twins.
Every click is saved at once to runs/label_review_decisions.json; runs/label_fixes.csv holds only
the changes (label -1 = drop the image from training) and is what finetune.py --label_fixes reads.
"""
import csv, json, os
from http.server import HTTPServer, SimpleHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.abspath(os.environ.get("SKYCLASS_DATA", ROOT))  # folder with manifest.csv and images/
ITEMS = f"{ROOT}/runs/review_items.json"
DECISIONS = f"{ROOT}/runs/label_review_decisions.json"
FIXES = f"{ROOT}/runs/label_fixes.csv"

data = json.load(open(ITEMS))
classes = data["classes"]
items = [i for i in data["items"] if "model" in i["reasons"] or i["label_prob"] < 0.5]
labels = {r["image_id"]: r["label"] for r in csv.DictReader(open(f"{DATA}/manifest.csv"))}
for it in items:
    it["twins"] = [dict(image_id=t, path=f"images/{t}.png", label=int(labels[t])) for t in it["twins"][:6]]


def load_decisions():
    return json.load(open(DECISIONS)) if os.path.exists(DECISIONS) else {}


def save(decisions):
    json.dump(decisions, open(DECISIONS, "w"), indent=1)
    orig = {it["image_id"]: it["label"] for it in items}
    with open(FIXES, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "label"])
        for iid, lab in sorted(decisions.items()):
            if lab != orig[iid]:
                w.writerow([iid, lab])


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>SkyClass label review</title><style>
body{font:15px system-ui,sans-serif;margin:0;background:#f4f5f7;color:#1d1f23}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 20px;display:flex;gap:20px;align-items:center;z-index:2}
header b{font-size:17px} #bar{flex:1;height:8px;background:#e5e7eb;border-radius:4px;overflow:hidden} #fill{height:100%;background:#2563eb}
main{max-width:1100px;margin:20px auto;padding:0 20px}
.card{background:#fff;border-radius:10px;padding:18px;display:grid;grid-template-columns:420px 1fr;gap:20px}
.big{width:420px;height:420px;border-radius:50%;background:#000}
.info p{margin:4px 0} .tag{display:inline-block;padding:2px 8px;border-radius:5px;background:#eef2ff}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:14px 0}
button{font:inherit;padding:8px 10px;border:1px solid #ccc;border-radius:7px;background:#fff;cursor:pointer;text-align:left}
button:hover{background:#f0f4ff} button.cur{border:2px solid #2563eb} button.sugg{background:#fef9c3}
button.drop{grid-column:span 2;color:#9a3412}
.twins{display:flex;gap:10px;flex-wrap:wrap} .twins figure{margin:0;font-size:12px;text-align:center}
.twins img{width:120px;height:120px;border-radius:50%;background:#000;cursor:zoom-in}
nav{display:flex;justify-content:space-between;margin:14px 0} .chosen{font-weight:600;color:#15803d}
kbd{background:#eee;border-radius:3px;padding:0 4px;font-size:12px}
</style></head><body>
<header><b>SkyClass label review</b><span id="count"></span><div id="bar"><div id="fill"></div></div>
<span>Keys: <kbd>0</kbd>-<kbd>6</kbd> class, <kbd>k</kbd> keep, <kbd>m</kbd> model, <kbd>d</kbd> drop, <kbd>&larr;</kbd><kbd>&rarr;</kbd></span></header>
<main><nav><button onclick="go(-1)">&larr; previous</button><span id="pos"></span><button onclick="go(1)">next &rarr;</button></nav>
<div id="card"></div>
<p style="color:#555">Your clicks are saved immediately. "Drop" removes the image from training (for photos where even a person can't decide).
Twins are near-identical photos from the same camera; compare their labels.</p></main>
<script>
let items=[],classes=[],dec={},i=0;
async function init(){const r=await (await fetch('/api/items')).json();items=r.items;classes=r.classes;dec=r.decisions;
 const first=items.findIndex(x=>!(x.image_id in dec));i=first<0?0:first;show();}
function name(c){return c<0?'drop (unsure)':c+' '+classes[c]}
function show(){const it=items[i],d=dec[it.image_id];
 const n=Object.keys(dec).length;document.getElementById('count').textContent=n+' / '+items.length+' decided';
 document.getElementById('fill').style.width=(100*n/items.length)+'%';document.getElementById('pos').textContent='image '+(i+1)+' of '+items.length;
 let b='';for(let c=0;c<classes.length;c++){b+=`<button class="${c===d?'cur':''} ${c===it.model_pred&&c!==it.label?'sugg':''}" onclick="pick(${c})">${c===it.label?'&#10003; keep: ':''}${name(c)}${c===it.model_pred&&c!==it.label?' (model)':''}</button>`;}
 b+=`<button class="drop ${d===-1?'cur':''}" onclick="pick(-1)">Drop: unsure, leave out of training</button>`;
 let t=it.twins.map(x=>`<figure><img src="/${x.path}" onclick="open('/${x.path}')"><figcaption>${x.image_id}<br>label ${name(x.label)}</figcaption></figure>`).join('')||'<i>no near-identical twin</i>';
 document.getElementById('card').innerHTML=`<div class="card"><img class="big" src="/${it.path}">
 <div class="info"><p><b>${it.image_id}</b></p><p>Current label: <span class="tag">${name(it.label)}</span> (models give it ${Math.round(100*it.label_prob)}%)</p>
 <p>Models suggest: <span class="tag" style="background:#fef9c3">${name(it.model_pred)}</span> (${Math.round(100*it.model_conf)}%)</p>
 <p>Why listed: ${it.reasons.map(r=>r==='twin'?'near-identical twin has a different label':'models confidently disagree').join('; ')}</p>
 ${d!==undefined?`<p class="chosen">Your decision: ${name(d)}</p>`:''}<div class="btns">${b}</div>
 <p><b>Twins</b></p><div class="twins">${t}</div></div></div>`;}
async function pick(c){const it=items[i];dec[it.image_id]=c;
 await fetch('/api/decide',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image_id:it.image_id,label:c})});
 if(i<items.length-1)i++;show();}
function go(s){i=Math.max(0,Math.min(items.length-1,i+s));show();}
document.addEventListener('keydown',e=>{const it=items[i];if(e.key>='0'&&e.key<='6')pick(+e.key);else if(e.key==='k')pick(it.label);
 else if(e.key==='m')pick(it.model_pred);else if(e.key==='d')pick(-1);else if(e.key==='ArrowRight')go(1);else if(e.key==='ArrowLeft')go(-1);});
init();
</script></body></html>"""


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=DATA, **kw)

    def log_message(self, *a):
        pass

    def send_json(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            b = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/api/items":
            self.send_json(dict(items=items, classes=classes, decisions=load_decisions()))
        elif self.path.startswith("/images/") and ".." not in self.path:
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/decide":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        valid = {it["image_id"] for it in items}
        if body["image_id"] not in valid or not -1 <= int(body["label"]) <= 6:
            return self.send_error(400)
        d = load_decisions()
        d[body["image_id"]] = int(body["label"])
        save(d)
        self.send_json(dict(ok=True, decided=len(d)))


if __name__ == "__main__":
    print(f"{len(items)} images to review -> http://localhost:8765", flush=True)
    HTTPServer(("127.0.0.1", 8765), H).serve_forever()
