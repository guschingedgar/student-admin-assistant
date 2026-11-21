import sys, os, csv, json, re
import xml.etree.ElementTree as ET
DC="{http://purl.org/dc/elements/1.1/}"
src, shortlist, outdir = sys.argv[1:4]
CONTENT={"Introduction","Texte","ListeSituations"}
SKIP={"PivotLocal","Infographie","Credits","Source","Abreviation","OuSAdresser"}
BUMP={"Situation","Chapitre","SousChapitre","Cas","BlocCas"}
NOTE={"Attention":"Attention :","ASavoir":"À savoir :","ANoter":"À noter :"}
def inline(e): return re.sub(r"\s+"," ","".join(e.itertext())).strip()
def render(e,depth,out):
    t=e.tag
    if t in SKIP: return
    if t=="Paragraphe": s=inline(e); s and out.append(s)
    elif t in("Titre","TitreFlottant","TitreRiche"): s=inline(e); s and out.append("#"*min(depth,5)+" "+s)
    elif t=="Item": out.append("- "+inline(e))
    elif t=="Rangée": out.append(" | ".join(inline(c) for c in e))
    elif t in NOTE:
        sub=[]; [render(c,depth,sub) for c in e if c.tag!="Titre"]
        out.append(NOTE[t]+" "+" ".join(x.lstrip("#").strip() for x in sub))
    else:
        for c in e: render(c,depth+(1 if t in BUMP else 0),out)
os.makedirs(outdir,exist_ok=True)
rows=list(csv.DictReader(open(shortlist)))
docs=[];man=[]
for row in rows:
    r=ET.parse(os.path.join(src,row["id"]+".xml")).getroot()
    out=[]
    for sec in r:
        if sec.tag in CONTENT: render(sec,2,out)
    defs=[(d.findtext("Titre") or "").strip()+" : "+inline(d.find("Texte")) if d.find("Texte") is not None else inline(d) for d in r.findall("Definition")]
    out=[x for i,x in enumerate(out) if i==0 or x!=out[i-1]]
    text="\n".join(out)+("\n\n## Définitions\n"+"\n".join("- "+d for d in defs) if defs else "")
    th=r.find("Theme")
    d=dict(id=row["id"],title=r.findtext(DC+"title"),category=row["category"],
           theme=th.findtext("Titre") if th is not None else "",url=r.get("spUrl"),
           last_modified=(r.get("dateDerniereModificationImportante") or "")[:10],
           description=r.findtext(DC+"description") or "",text=text)
    docs.append(d)
    man.append({k:d[k] for k in("id","category","title","url","last_modified")}|{"chars":len(text)})
with open(os.path.join(outdir,"corpus.jsonl"),"w") as f:
    for d in docs: f.write(json.dumps(d,ensure_ascii=False)+"\n")
with open(os.path.join(outdir,"manifest.csv"),"w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=man[0].keys()); w.writeheader(); w.writerows(man)
print(len(docs),"docs,",sum(m["chars"] for m in man),"chars")
