import sys, glob, os, csv
import xml.etree.ElementTree as ET
DC="{http://purl.org/dc/elements/1.1/}"
src, out = sys.argv[1], sys.argv[2]
rows=[]
for p in sorted(glob.glob(os.path.join(src,"F*.xml"))):
    r=ET.parse(p).getroot()
    g=lambda t:(r.findtext(DC+t) or "").strip()
    th=r.find("Theme"); dp=r.find("DossierPere")
    text=" ".join(t.strip() for t in r.itertext() if t.strip())
    rows.append(dict(id=r.get("ID"),type=r.get("type"),title=g("title"),
      theme=th.findtext("Titre") if th is not None else "",
      dossier=dp.findtext("Titre") if dp is not None else "",
      date=r.get("dateDerniereModificationImportante") or "",
      url=r.get("spUrl") or "",description=g("description"),chars=len(text)))
with open(out,"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(len(rows))
