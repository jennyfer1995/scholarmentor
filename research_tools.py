"""Evidence tools that ground ScholarMentor in real scholarly databases (free, no keys needed).

- verify_references: checks each reference against Crossref (catches fabricated / wrong references)
- search_papers:     finds recent real papers on OpenAlex (for literature maps and grounded gap finding)
- check_journal:     looks up a journal on OpenAlex (publisher, open access, DOAJ, APC, h-index) + red flags
"""
import re
from difflib import SequenceMatcher
from urllib.parse import quote

import requests

TIMEOUT = 15
CONTACT = "scholarmentor@example.com"  # replaced by CONTACT_EMAIL from settings via configure()
OPENALEX_KEY = None


def configure(contact_email=None, openalex_key=None):
    global CONTACT, OPENALEX_KEY
    if contact_email:
        CONTACT = contact_email
    OPENALEX_KEY = openalex_key or None


def _get(url, params=None):
    params = dict(params or {})
    if "openalex.org" in url:
        params["mailto"] = CONTACT
        if OPENALEX_KEY:
            params["api_key"] = OPENALEX_KEY
    r = requests.get(url, params=params, timeout=TIMEOUT,
                     headers={"User-Agent": f"ScholarMentor/1.0 (mailto:{CONTACT})"})
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- references
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.I)
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
STOP = {"the", "and", "for", "with", "using", "from", "into", "based", "via", "its", "are", "of", "on", "in", "a", "an", "to"}


def _words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP]


def _containment(title, reference):
    """Share of the candidate title's words that appear in the pasted reference (0–1)."""
    tw = _words(title)
    if not tw:
        return 0.0
    rw = set(_words(reference))
    return sum(1 for w in tw if w in rw) / len(tw)


def _item_summary(item):
    issued = (item.get("issued") or {}).get("date-parts") or [[None]]
    authors = item.get("author") or []
    first = authors[0].get("family", "") if authors else ""
    return {
        "title": (item.get("title") or [""])[0],
        "venue": (item.get("container-title") or [""])[0],
        "year": issued[0][0] if issued and issued[0] else None,
        "first_author": first,
        "doi": item.get("DOI", ""),
    }


def verify_reference(ref, getter=_get):
    ref = ref.strip()
    out = {"reference": ref, "status": "", "matched_title": "", "venue": "", "year": "", "doi": "", "note": ""}
    if len(ref) < 15:
        out.update(status="Skipped", note="Too short to check")
        return out
    doi_m = DOI_RE.search(ref)
    try:
        if doi_m:
            doi = doi_m.group(0).rstrip(".,;)")
            try:
                item = getter(f"https://api.crossref.org/works/{quote(doi)}")["message"]
                s = _item_summary(item)
                score = max(_containment(s["title"], ref), SequenceMatcher(None, s["title"].lower(), ref.lower()).ratio())
                out.update(matched_title=s["title"], venue=s["venue"], year=s["year"] or "", doi=s["doi"])
                if score >= 0.6:
                    out.update(status="Verified", note="DOI exists and matches the title")
                else:
                    out.update(status="Check details", note="DOI exists but points to a different title")
                return out
            except requests.HTTPError:
                out["note"] = "DOI not found in Crossref; searched by text instead. "
        data = getter("https://api.crossref.org/works", {"query.bibliographic": ref[:400], "rows": 3})
        items = data.get("message", {}).get("items", [])
        best, best_score = None, 0.0
        for it in items:
            s = _item_summary(it)
            sc = _containment(s["title"], ref)
            if sc > best_score:
                best, best_score = s, sc
        if best is None or best_score < 0.6:
            out.update(status="Not found", note=out["note"] + "No matching paper in Crossref. It may be fabricated, "
                       "or a thesis/web page. Ask the scholar to show the original.")
            return out
        out.update(matched_title=best["title"], venue=best["venue"], year=best["year"] or "", doi=best["doi"])
        years = YEAR_RE.findall(ref)
        year_ok = (not years) or (best["year"] is not None and str(best["year"]) in years)
        if best_score >= 0.85 and year_ok:
            out.update(status="Verified", note=out["note"] + "Title and year match a real record")
        else:
            why = []
            if best_score < 0.85:
                why.append("title only partly matches")
            if not year_ok:
                why.append(f"year differs (record says {best['year']})")
            out.update(status="Check details", note=out["note"] + "; ".join(why).capitalize())
        return out
    except Exception as e:  # network or API error
        out.update(status="Error", note=f"Could not check now ({type(e).__name__})")
        return out


def split_references(text):
    lines = [l.strip(" \t-•*") for l in text.splitlines()]
    refs = [re.sub(r"^\[?\d{1,3}[\].)]\s*", "", l) for l in lines if len(l.strip()) > 0]
    return [r for r in refs if r][:25]


# ---------------------------------------------------------------- citation shield (checks the mentor's own replies)
CUE_RE = re.compile(r"\b(paper|study|studies|article|titled|work|published|et al|journal|conference|review|proposed)\b", re.I)
QUOTE_RE = re.compile(r"[\"“”*_]{1,2}([A-Z][^\"“”*_\n]{20,200}?)[\"“”*_]{1,2}")
AUTHOR_YEAR_RE = re.compile(
    r"\b([A-Z][a-zA-Z\-']+)\s+(?:et\s+al\.?|(?:and|&)\s+[A-Z][a-zA-Z\-']+),?\s*\(?((?:19|20)\d{2})\)?"
)


def extract_citations(text):
    """Find paper mentions in an AI reply: DOIs, quoted/italic titles near citation words, author–year cites."""
    found, seen = [], set()
    for m in DOI_RE.finditer(text):
        doi = m.group(0).rstrip(".,;)]")
        if doi.lower() not in seen:
            seen.add(doi.lower())
            found.append({"kind": "doi", "text": doi})
    for sent in re.split(r"(?<=[.!?])\s+|\n", text):
        if not CUE_RE.search(sent):
            continue
        for m in QUOTE_RE.finditer(sent):
            title = m.group(1).strip()
            if len(title.split()) >= 5 and title.lower() not in seen:
                seen.add(title.lower())
                found.append({"kind": "title", "text": title, "context": sent.strip()[:300]})
    for m in AUTHOR_YEAR_RE.finditer(text):
        key = f"{m.group(1)} {m.group(2)}".lower()
        if key not in seen:
            seen.add(key)
            found.append({"kind": "author_year", "text": m.group(0).strip()})
    return found[:8]


def check_citations(text, getter=_get):
    """Verify every paper the mentor mentioned. Returns a list of results (may be empty)."""
    results = []
    for c in extract_citations(text):
        if c["kind"] == "author_year":
            results.append({"citation": c["text"], "status": "Unverifiable",
                            "note": "Author and year only. Ask the mentor for the full title, then check it."})
            continue
        if c["kind"] == "title":
            # the title plus any year in the same sentence, so the year can be checked too
            query = c["text"] + " " + " ".join(YEAR_RE.findall(c.get("context", "")))
        else:
            query = f"https://doi.org/{c['text']} referenced paper"
        r = verify_reference(query, getter)
        if c["kind"] == "doi" and r["status"] == "Check details":
            r["status"] = "Verified"  # the DOI exists; the reply only quoted the DOI, not the title
            r["note"] = "DOI exists"
        results.append({"citation": c["text"], "status": r["status"], "note": r["note"],
                        "matched_title": r.get("matched_title", ""), "doi": r.get("doi", "")})
    return results


# ---------------------------------------------------------------- papers
def _abstract(inv):
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def search_papers(query, from_year=2021, n=10, getter=_get):
    data = getter("https://api.openalex.org/works", {
        "search": query,
        "filter": f"from_publication_date:{from_year}-01-01,type:article|review",
        "per_page": n,
    })
    out = []
    for w in data.get("results", []):
        src = ((w.get("primary_location") or {}).get("source") or {})
        auths = w.get("authorships") or []
        out.append({
            "title": w.get("display_name") or "",
            "year": w.get("publication_year"),
            "venue": src.get("display_name") or "",
            "first_author": (auths[0].get("author") or {}).get("display_name", "") if auths else "",
            "citations": w.get("cited_by_count", 0),
            "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
            "abstract": _abstract(w.get("abstract_inverted_index"))[:1200],
        })
    return out


def gap_prompt(topic, papers):
    lines = []
    for i, p in enumerate(papers, 1):
        lines.append(f"[P{i}] {p['title']} ({p['year']}, {p['venue']}). Abstract: {p['abstract'] or 'not available'}")
    return (
        f"A scholar is exploring the topic: '{topic}'. Below are {len(papers)} REAL recent papers retrieved from OpenAlex.\n\n"
        + "\n".join(lines)
        + "\n\nUsing ONLY these papers, suggest 3 possible research gaps. For each gap: one line describing it, "
        "the paper numbers it is based on (e.g. [P2][P5]), and one question the scholar must answer to confirm it "
        "(user, data, or real-world context in India). Do not cite or invent any paper not in this list. "
        "If the abstracts are not enough to see a gap, say so. End by asking which gap fits the scholar's interest. "
        "Keep it under 220 words."
    )


# ---------------------------------------------------------------- journals
ISSN_RE = re.compile(r"\b\d{4}-\d{3}[\dXx]\b")


def check_journal(name_or_issn, getter=_get):
    q = name_or_issn.strip()
    m = ISSN_RE.search(q)
    if m:
        data = getter("https://api.openalex.org/sources", {"filter": f"issn:{m.group(0).upper()}", "per_page": 3})
    else:
        data = getter("https://api.openalex.org/sources", {"search": q, "per_page": 3})
    results = []
    for s in data.get("results", []):
        stats = s.get("summary_stats") or {}
        apc = s.get("apc_usd")
        is_oa = bool(s.get("is_oa"))
        if not is_oa:
            fee = "No fee via the standard (subscription) route"
            fee_ok = True
            if apc:
                fee += f"; open-access option costs about USD {apc} (don't choose it)"
        elif not apc:
            fee = "Open access with no APC listed (diamond OA). Confirm on the journal website"
            fee_ok = True
        else:
            fee = f"Charges an APC of about USD {apc}. Not allowed under the no-fee rule"
            fee_ok = False
        flags = []
        if (s.get("type") or "journal") != "journal":
            flags.append(f"Listed as a {s.get('type')}, not a journal")
        if (s.get("works_count") or 0) < 150:
            flags.append("Very few papers indexed")
        if (stats.get("h_index") or 0) < 10:
            flags.append("Low citation impact (h-index under 10)")
        if is_oa and not s.get("is_in_doaj") and apc:
            flags.append("Fee-charging OA journal not in DOAJ: check carefully for predatory practices")
        issn = s.get("issn_l") or ((s.get("issn") or [""])[0])
        results.append({
            "name": s.get("display_name", ""),
            "publisher": s.get("host_organization_name") or "Unknown",
            "issn": issn or "",
            "open_access": is_oa,
            "in_doaj": bool(s.get("is_in_doaj")),
            "apc_usd": apc,
            "fee_verdict": fee,
            "fee_ok": fee_ok,
            "h_index": stats.get("h_index"),
            "two_yr_citedness": stats.get("2yr_mean_citedness"),
            "works_count": s.get("works_count"),
            "homepage": s.get("homepage_url") or "",
            "red_flags": flags,
            "scimago_url": f"https://www.scimagojr.com/journalsearch.php?q={quote(issn or s.get('display_name', ''))}",
            "scopus_url": "https://www.scopus.com/sources",
        })
    return results
