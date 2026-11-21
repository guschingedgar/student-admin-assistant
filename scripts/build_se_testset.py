import sys, json, csv, html, glob, importlib.util, collections
spec=importlib.util.spec_from_file_location("l",sys.argv[2]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
items={}
for f in glob.glob(sys.argv[1]+"/*"):
    for it in json.load(open(f))["items"]: items[it["question_id"]]=it
rows=[]
for qid,label in m.L.items():
    it=items[qid]
    rows.append(dict(question=html.unescape(it["title"]),label=label,source="Expatriates Stack Exchange",
        question_id=qid,url=it["link"],license=it.get("content_license","CC BY-SA (version by date)"),
        year=__import__("datetime").datetime.fromtimestamp(it["creation_date"],__import__("datetime").timezone.utc).year,checked=""))
rows.sort(key=lambda r:(r["label"],-r["year"]))
with open(sys.argv[3],"w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(len(items),"downloaded,",len(rows),"kept"); print(collections.Counter(r["label"] for r in rows))
