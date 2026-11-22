"""Heading-aware chunking of the Service-Public guides.

Each chunk keeps the full heading path ("breadcrumb") of the text it comes from,
so a passage like "2 mois maximum" still says *when* it applies
(e.g. "Logement vide > Etat des lieux de sortie non conforme > Quel est le delai ...").

Note on the corpus: build_corpus.py caps headings at level 5, so in deep guides the
"situation" labels (e.g. "Medecin traitant", "Generaliste") appear as empty level-5
headings next to the content headings instead of above them. We rebuild that context:
a run of empty level-5 headings is kept as a label for the level-5 sections that follow.
"""
import json
import re
import unicodedata

HEADING = re.compile(r"^(#{1,6}) +(.*\S)\s*$")
DEEPEST = 5  # build_corpus.py writes "#" * min(depth, 5)


def load_corpus(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_sections(text):
    """Split Markdown into [(level, heading, body_lines)]. Text before the first heading has level 0."""
    sections = [(0, None, [])]
    for line in text.split("\n"):
        m = HEADING.match(line)
        if m:
            sections.append((len(m.group(1)), m.group(2).strip(), []))
        elif line.strip():
            sections[-1][2].append(line.rstrip())
    return sections


NOTE_HEADINGS = {"rappel", "attention", "à savoir", "à noter", "exemple", "précision", "définition"}


def _is_label(heading, body):
    """Level-5 heading that names a situation (e.g. "Spécialiste", "Hors parcours") rather than a topic."""
    if not body:
        return True
    words = heading.split()
    return (heading.lower() not in NOTE_HEADINGS and "?" not in heading and len(words) <= 5
            and sum(len(l) for l in body) < 200)


STOP = {"le", "la", "les", "l", "un", "une", "des", "de", "du", "d", "vous", "si", "en", "a", "pour", "au", "aux"}


def _first_word(h):
    h = unicodedata.normalize("NFKD", h.lower()).encode("ascii", "ignore").decode()
    words = [w for w in re.split(r"[^a-z0-9]+", h) if w and w not in STOP]
    return words[0] if words else ""


def _merge_labels(labels, run):
    """Place a run of situation labels in the current label path.
    A label replaces the earlier label it is a sibling of ("Etat des lieux ... conforme" / "... non conforme",
    "Charges payees au forfait" / "... par provisions"). Labels in the run before the first sibling are
    dropped (they are flattened sub-headings). Without any sibling, the run replaces the last labels."""
    for j, h in enumerate(run):
        fw = _first_word(h)
        for pos, old in enumerate(labels):
            if fw and _first_word(old) == fw:
                return labels[:pos] + run[j:]
    keep = max(0, len(labels) - len(run))
    return labels[:keep] + run


def sections_with_paths(text):
    """Yield (path, body_lines) for every non-empty section; path is the list of parent headings + its own."""
    stack = {}        # level -> heading, for levels < DEEPEST
    labels = []       # context labels rebuilt from runs of situation-like level-5 headings
    run = []          # current run of such headings
    after_content = True
    for level, heading, body in parse_sections(text):
        if level == 0:
            if body:
                yield [], body
            continue
        if level < DEEPEST:
            stack = {l: h for l, h in stack.items() if l < level}
            stack[level] = heading
            labels, run, after_content = [], [], True
            if body:
                yield [stack[l] for l in sorted(stack)], body
            continue
        base = [stack[l] for l in sorted(stack)]
        if _is_label(heading, body):
            if after_content:
                run = []
            run.append(heading)
            after_content = False
            current = _merge_labels(labels, run)
            if body:  # a situation label with a short intro line
                yield base + current, body
            continue
        if run:  # the run of labels just ended: they apply to what follows
            labels = _merge_labels(labels, run)
            run = []
        after_content = True
        yield base + labels + [heading], body


def _split_line(line, max_chars):
    """Cut a single over-long paragraph at sentence ends."""
    if len(line) <= max_chars:
        return [line]
    sentences = re.split(r"(?<=[.;:!?])\s+", line)
    parts, cur = [], ""
    for sent in sentences:
        if cur and len(cur) + len(sent) + 1 > max_chars:
            parts.append(cur)
            cur = sent
        else:
            cur = (cur + " " + sent).strip()
    if cur:
        parts.append(cur)
    return parts


def _split_long(lines, max_chars):
    """Split a section body into pieces of at most ~max_chars, cutting between lines.
    One line of overlap is kept, and the header row of a table is repeated in later pieces."""
    pieces, cur, size = [], [], 0
    table_header = None
    lines = [part for line in lines for part in _split_line(line, max_chars)]
    for i, line in enumerate(lines):
        is_row = " | " in line
        if is_row and (i == 0 or " | " not in lines[i - 1]):
            table_header = line
        elif not is_row:
            table_header = None
        if cur and size + len(line) + 1 > max_chars:
            pieces.append(cur)
            overlap = [cur[-1]] if len(cur[-1]) < max_chars // 3 else []
            if table_header and is_row and table_header not in overlap:
                overlap = [table_header] + [l for l in overlap if l != table_header]
            cur, size = list(overlap), sum(len(l) + 1 for l in overlap)
        cur.append(line)
        size += len(line) + 1
    if cur:
        pieces.append(cur)
    return pieces


def chunk_guide(guide, max_chars=1000, min_chars=250):
    """Chunks for one guide. Small sibling sections (same parent path) are merged up to max_chars."""
    title = guide["title"]
    groups = []  # [parent_path, [(own_heading, lines)]]
    for path, body in sections_with_paths(guide["text"]):
        parent, own = path[:-1], (path[-1] if path else None)
        size = sum(len(l) + 1 for l in body)
        if groups and groups[-1][0] == parent:
            last = groups[-1]
            last_size = sum(len(h or "") + sum(len(l) + 1 for l in b) for h, b in last[1])
            if last_size < min_chars or last_size + size <= max_chars and size < min_chars:
                last[1].append((own, body))
                continue
        groups.append([parent, [(own, body)]])

    chunks = []
    for parent, parts in groups:
        if len(parts) == 1:
            own, body = parts[0]
            path = parent + ([own] if own else [])
            for piece in _split_long(body, max_chars):
                chunks.append((path, piece))
        else:
            lines = []
            for own, body in parts:
                if own:
                    lines.append(f"[{own}]")
                lines.extend(body)
            for piece in _split_long(lines, max_chars):
                chunks.append((parent, piece))

    out = []
    for i, (path, lines) in enumerate(chunks):
        crumb = " > ".join([title] + path)
        body = "\n".join(lines)
        out.append({
            "chunk_id": f"{guide['id']}#{i:03d}",
            "fiche_id": guide["id"],
            "title": title,
            "url": guide["url"],
            "last_modified": guide["last_modified"],
            "category": guide["category"],
            "path": crumb,
            "body": body,
            "text": crumb + "\n" + body,   # what gets embedded and shown to the LLM
        })
    return out


def chunk_corpus(guides, max_chars=1000, min_chars=250):
    return [c for g in guides for c in chunk_guide(g, max_chars, min_chars)]
