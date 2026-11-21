import sys, csv, random, importlib.util, collections
spec=importlib.util.spec_from_file_location("q",sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cat={r["id"]:r["category"] for r in csv.DictReader(open(sys.argv[2]))}
assert set(m.Q)==set(cat), (set(cat)-set(m.Q), set(m.Q)-set(cat))
rng=random.Random(42); split={}
bycat=collections.defaultdict(list)
for g in sorted(cat): bycat[cat[g]].append(g)
for c,gs in bycat.items():
    rng.shuffle(gs); n=len(gs); nt=max(1,round(n*.15)); nv=max(1,round(n*.15))
    for i,g in enumerate(gs): split[g]="test" if i<nt else "val" if i<nt+nv else "train"
rows=[];seen=set()
for g,qs in m.Q.items():
    for q in qs:
        k=q.lower().strip(" ?")
        assert k not in seen, q; seen.add(k)
        rows.append(dict(question=q,label=cat[g],source_id=g,split=split[g],checked=""))
with open(sys.argv[3],"w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
c=collections.Counter((r["label"],r["split"]) for r in rows)
print(len(rows),"questions")
for l in sorted(bycat): print(f"{l:22s}", {s:c[(l,s)] for s in ("train","val","test")})
