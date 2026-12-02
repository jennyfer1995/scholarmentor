"""ScholarMentor — AI research mentor for PG scholars, with supervisor-in-the-loop review.
Run: streamlit run app.py"""
import os

import pandas as pd
import streamlit as st

import db
import research_tools as rt
from llm import Mentor, build_system_prompt
from safety import find_personal_data

st.set_page_config(page_title="ScholarMentor", page_icon="🎓", layout="wide")


# ---------- config ----------
def cfg(key, default=None):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


SUPERVISOR = cfg("SUPERVISOR_NAME", "your research supervisor")
INSTITUTION = cfg("INSTITUTION", "your college")
SUP_PASSWORD = cfg("SUPERVISOR_PASSWORD", "")
DAILY_LIMIT = int(cfg("DAILY_MESSAGE_LIMIT", 40))
MODEL = cfg("GEMINI_MODEL", "gemini-2.5-flash")
API_KEY = cfg("GEMINI_API_KEY")


def load_students():
    try:
        if "students" in st.secrets:
            return {k.upper(): str(v) for k, v in st.secrets["students"].items()}
    except Exception:
        pass
    raw = os.environ.get("STUDENTS", "")  # format: S01:1234,S02:5678
    return {p.split(":")[0].strip().upper(): p.split(":")[1].strip() for p in raw.split(",") if ":" in p}


STUDENTS = load_students()


@st.cache_resource
def setup_database(url):
    db.configure(url)
    db.init()
    return db.backend()


DB_BACKEND = setup_database(cfg("DATABASE_URL"))
BASE_PROMPT = build_system_prompt(SUPERVISOR, INSTITUTION)
rt.configure(cfg("CONTACT_EMAIL"), cfg("OPENALEX_API_KEY"))


def mentor_for(milestone):
    label = f"{milestone} – {db.MILESTONES[milestone]}"
    prompt = BASE_PROMPT + f"\n\n## Current session\nThe scholar is working on milestone {label}."
    return Mentor(API_KEY, MODEL, prompt), label


def messages_today(student):
    return db.messages_today(student)


# ---------- login ----------
def login_page():
    st.title("🎓 ScholarMentor")
    st.caption(f"Evidence-grounded AI research mentor for PG scholars · {INSTITUTION}")
    st.markdown(
        "ScholarMentor **guides you with questions instead of writing for you**, checks references and "
        "journals against real scholarly databases (Crossref, OpenAlex), and grounds research gaps in real papers. "
        f"Every milestone is reviewed by {SUPERVISOR}."
    )
    who = st.radio("I am a", ["Scholar", "Supervisor"], horizontal=True)
    with st.form("login"):
        if who == "Scholar":
            code = st.text_input("Scholar code (e.g. S01)").strip().upper()
            pin = st.text_input("PIN", type="password")
        else:
            pin = st.text_input("Supervisor password", type="password")
        ok = st.form_submit_button("Log in")
    if ok:
        if who == "Scholar":
            if code in STUDENTS and STUDENTS[code] == pin:
                st.session_state.user = code
                st.session_state.role = "scholar"
                db.log_session(code)
                st.rerun()
            st.error("Scholar code or PIN is wrong. Ask your supervisor.")
        else:
            if SUP_PASSWORD and pin == SUP_PASSWORD:
                st.session_state.user = "SUPERVISOR"
                st.session_state.role = "supervisor"
                st.rerun()
            st.error("Wrong password.")
    if not API_KEY:
        st.info("Demo mode: no Gemini API key is set, so the mentor gives sample replies.")


def logout_button():
    if st.sidebar.button("Log out"):
        st.session_state.clear()
        st.rerun()


# ---------- scholar ----------
def scholar_page(student):
    approved = db.approved_milestones(student)
    st.sidebar.header(f"Scholar {student}")
    milestone = st.sidebar.radio(
        "Your current milestone",
        list(db.MILESTONES),
        format_func=lambda m: f"{'✅ ' if m in approved else ''}{m} · {db.MILESTONES[m]}",
        key="milestone",
    )
    st.sidebar.caption(
        "🔒 Never type phone numbers, Aadhaar, emails or patient details. "
        f"{SUPERVISOR} can read these chats to guide you."
    )
    if st.sidebar.button("Start this milestone's chat again"):
        db.clear_messages(student, milestone)
        st.rerun()
    logout_button()

    chat_tab, ref_tab, paper_tab, jr_tab, ms_tab, fb_tab = st.tabs(
        ["💬 Mentor chat", "📚 Reference checker", "🔎 Find papers & gaps", "🏛️ Journal checker",
         "📋 My milestones", "📝 Feedback"])
    with ref_tab:
        reference_checker(student)
    with paper_tab:
        paper_finder(student, milestone)
    with jr_tab:
        journal_checker(student)

    with chat_tab:
        mentor, label = mentor_for(milestone)
        st.subheader(label)
        history = db.get_messages(student, milestone)
        if not history:
            with st.chat_message("assistant"):
                st.write(
                    f"Welcome! We're on **{label}**. Tell me your project idea in one line "
                    "and what you need help with today."
                )
        checks = db.get_citation_checks([m["id"] for m in history if m["role"] == "assistant"])
        for m in history:
            with st.chat_message("user" if m["role"] == "user" else "assistant"):
                st.write(m["content"])
                if m["id"] in checks:
                    show_citation_check(checks[m["id"]])

        left = DAILY_LIMIT - messages_today(student)
        prompt = st.chat_input(
            "Ask your mentor…" if left > 0 else "Daily limit reached. Come back tomorrow.",
            disabled=left <= 0,
        )
        if prompt:
            found = find_personal_data(prompt)
            if found:
                db.log_blocked(student, found)
                st.warning(
                    f"Your message looks like it contains a {', '.join(found)}. "
                    "Please remove personal data and send it again. Nothing was sent to the AI."
                )
            else:
                with st.chat_message("user"):
                    st.write(prompt)
                convo = [{"role": m["role"], "content": m["content"]} for m in history]
                convo.append({"role": "user", "content": prompt})
                with st.chat_message("assistant"):
                    try:
                        reply = st.write_stream(mentor.stream_reply(convo))
                        if isinstance(reply, list):
                            reply = "".join(str(x) for x in reply)
                    except Exception as e:  # network / quota errors
                        st.error(f"The mentor could not reply right now ({type(e).__name__}). Try again in a minute.")
                        reply = None
                if reply:
                    db.add_message(student, milestone, "user", prompt)
                    msg_id = db.add_message(student, milestone, "assistant", reply)
                    if rt.extract_citations(reply):
                        with st.spinner("🛡️ Checking the papers the mentor mentioned…"):
                            results = rt.check_citations(reply)
                        db.add_citation_check(msg_id, student, results)
                        show_citation_check(results)
        st.caption(f"Messages left today: {max(left, 0)}")

        st.divider()
        if st.button("📄 Create milestone summary for my supervisor", disabled=not history):
            with st.spinner("Writing your summary…"):
                try:
                    summary = mentor.summarise(label, [{"role": m["role"], "content": m["content"]} for m in history])
                    db.add_summary(student, milestone, summary)
                    st.success("Summary sent to your supervisor for review.")
                    st.markdown(summary)
                except Exception as e:
                    st.error(f"Could not create the summary ({type(e).__name__}). Try again.")

    with ms_tab:
        rows = db.get_summaries(student)
        if not rows:
            st.info("No milestone summaries yet. Chat with your mentor, then press 'Create milestone summary'.")
        for r in rows:
            icon = {"Approved": "✅", "Returned": "↩️"}.get(r["status"], "⏳")
            with st.expander(f"{icon} {r['milestone']} · {db.MILESTONES[r['milestone']]} · {r['status']} · {r['ts']}"):
                st.markdown(r["summary"])
                if r["supervisor_comment"]:
                    st.markdown(f"**Supervisor's comment:** {r['supervisor_comment']}")

    with fb_tab:
        st.write("Your feedback helps improve ScholarMentor. It takes one minute.")
        with st.form("feedback"):
            uses = st.number_input("How many times have you used ScholarMentor?", 0, 200, 1)
            best = st.selectbox("Which milestone did it help with most?", list(db.MILESTONES))
            clarity = st.slider("It helped me think more clearly about my project", 1, 5, 4)
            saved = st.slider("It saved me time compared to waiting for a meeting", 1, 5, 4)
            comment = st.text_area("One sentence about your experience")
            consent = st.checkbox("My supervisor may quote this sentence anonymously (e.g. in a video or paper)")
            if st.form_submit_button("Submit feedback"):
                db.add_feedback(student, uses, best, clarity, saved, comment, consent)
                st.success("Thank you!")


# ---------- evidence tools ----------
def show_citation_check(results):
    """Badge under a mentor reply showing whether the papers it mentioned are real."""
    if not results:
        return
    ok = sum(r["status"] == "Verified" for r in results)
    bad = sum(r["status"] == "Not found" for r in results)
    unclear = len(results) - ok - bad
    parts = [f"✅ {ok} verified"] if ok else []
    if bad:
        parts.append(f"❌ {bad} not found")
    if unclear:
        parts.append(f"⚠️ {unclear} to check")
    with st.expander("🛡️ Citation shield: " + " · ".join(parts), expanded=bool(bad)):
        for r in results:
            icon = {"Verified": "✅", "Not found": "❌"}.get(r["status"], "⚠️")
            line = f"{icon} **{r['status']}**: {r['citation'][:160]}"
            if r.get("doi"):
                line += f" · [doi:{r['doi']}](https://doi.org/{r['doi']})"
            st.markdown(line)
            if r.get("note"):
                st.caption(r["note"])
        if bad:
            st.caption("The mentor mentioned a paper that could not be found in Crossref. Do not cite it.")


@st.cache_data(ttl=86400, show_spinner=False)
def cached_verify(ref):
    return rt.verify_reference(ref)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_papers(query, from_year):
    return rt.search_papers(query, from_year)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_journal(q):
    return rt.check_journal(q)


STATUS_ICON = {"Verified": "✅", "Check details": "⚠️", "Not found": "❌", "Error": "🔌", "Skipped": "➖"}


def reference_checker(student):
    st.subheader("Reference checker")
    st.write("Paste your reference list, one reference per line (up to 25). Each one is checked against "
             "**Crossref**, the official DOI registry. AI tools often invent references, so check every list "
             "before it goes into your paper.")
    text = st.text_area("References", height=200, key="refs_in",
                        placeholder="Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical "
                                    "image segmentation. MICCAI 2015.")
    if st.button("Check references", type="primary", disabled=not text.strip()):
        refs = rt.split_references(text)
        rows = []
        bar = st.progress(0.0, text="Checking…")
        for i, r in enumerate(refs, 1):
            rows.append(cached_verify(r))
            bar.progress(i / len(refs), text=f"Checked {i} of {len(refs)}")
        bar.empty()
        ok = sum(r["status"] == "Verified" for r in rows)
        bad = sum(r["status"] in ("Not found", "Check details") for r in rows)
        db.log_tool(student, "references", text, len(rows), ok, bad)
        c = st.columns(3)
        c[0].metric("Verified", ok)
        c[1].metric("Need checking", sum(r["status"] == "Check details" for r in rows))
        c[2].metric("Not found", sum(r["status"] == "Not found" for r in rows))
        for r in rows:
            with st.container(border=True):
                st.markdown(f"{STATUS_ICON.get(r['status'], '')} **{r['status']}** · {r['reference'][:180]}")
                if r["matched_title"]:
                    doi = f" · [doi:{r['doi']}](https://doi.org/{r['doi']})" if r["doi"] else ""
                    st.caption(f"Closest real record: {r['matched_title']} — {r['venue']} ({r['year']}){doi}")
                if r["note"]:
                    st.caption(r["note"])
        if bad:
            st.warning("Open each ⚠️/❌ reference yourself. Never cite a paper you have not opened.")


def paper_finder(student, milestone):
    st.subheader("Find real papers & research gaps")
    st.write("Search **OpenAlex** (250M+ scholarly works) for recent real papers. Then ask the mentor for "
             "research gaps based **only** on these papers, so nothing is invented.")
    c1, c2 = st.columns([3, 1])
    q = c1.text_input("Topic keywords", key="paper_q", placeholder="skin lesion segmentation mobile app")
    year = c2.selectbox("From year", [2023, 2022, 2021, 2020, 2018], index=2)
    if st.button("Search papers", type="primary", disabled=not q.strip()):
        try:
            with st.spinner("Searching OpenAlex…"):
                st.session_state.papers = cached_papers(q.strip(), year)
                st.session_state.papers_q = q.strip()
                st.session_state.pop("gaps", None)
            db.log_tool(student, "papers", q, len(st.session_state.papers), len(st.session_state.papers), 0)
        except Exception as e:
            st.error(f"Search failed ({type(e).__name__}). Try again in a minute.")
    papers = st.session_state.get("papers")
    if papers is not None:
        if not papers:
            st.info("No papers found. Try fewer or different keywords.")
            return
        df = pd.DataFrame([{
            "#": f"P{i}", "Title": p["title"], "Year": p["year"], "Venue": p["venue"],
            "First author": p["first_author"], "Citations": p["citations"],
            "Link": f"https://doi.org/{p['doi']}" if p["doi"] else "",
        } for i, p in enumerate(papers, 1)])
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Link": st.column_config.LinkColumn("Link", display_text="open")})
        st.download_button("Download as literature-matrix starter (CSV)",
                           df.assign(Dataset="", Method="", Result="", Limitation="").to_csv(index=False),
                           "literature_matrix.csv", "text/csv")
        if st.button("🧭 Ask the mentor for gaps in these papers"):
            mentor, _ = mentor_for(milestone)
            with st.spinner("Reading the abstracts…"):
                try:
                    st.session_state.gaps = mentor.ask(rt.gap_prompt(st.session_state.papers_q, papers))
                except Exception as e:
                    st.error(f"The mentor could not reply right now ({type(e).__name__}).")
        if st.session_state.get("gaps"):
            with st.container(border=True):
                st.markdown(st.session_state.gaps)
                st.caption("Grounded in the papers listed above. Open each paper before using it.")
            if st.button("Save these gaps to my mentor chat"):
                db.add_message(student, milestone, "user",
                               f"I searched OpenAlex for '{st.session_state.papers_q}'. Suggested gaps:")
                db.add_message(student, milestone, "assistant", st.session_state.gaps)
                st.success("Saved. Continue the discussion in the Mentor chat tab.")


def journal_checker(student):
    st.subheader("Journal checker")
    st.write("Type a journal name or ISSN. ScholarMentor looks it up on **OpenAlex** and applies the no-fee "
             "and red-flag rules. Always confirm Scopus indexing and quartile using the links given.")
    q = st.text_input("Journal name or ISSN", key="jr_q", placeholder="Computers in Biology and Medicine  or  0010-4825")
    if st.button("Check journal", type="primary", disabled=not q.strip()):
        try:
            with st.spinner("Looking up the journal…"):
                res = cached_journal(q.strip())
        except Exception as e:
            st.error(f"Lookup failed ({type(e).__name__}). Try again in a minute.")
            return
        flagged = sum(1 for r in res if r["red_flags"] or not r["fee_ok"])
        db.log_tool(student, "journal", q, len(res), len(res) - flagged, flagged)
        if not res:
            st.warning("Not found in OpenAlex. A genuine journal is almost always listed, so treat this as a red flag "
                       "and ask your supervisor.")
        for r in res:
            with st.container(border=True):
                st.markdown(f"### {r['name']}")
                st.caption(f"{r['publisher']} · ISSN {r['issn'] or '—'}")
                c = st.columns(4)
                c[0].metric("Open access", "Yes" if r["open_access"] else "No")
                c[1].metric("In DOAJ", "Yes" if r["in_doaj"] else "No")
                c[2].metric("h-index", r["h_index"] if r["h_index"] is not None else "—")
                c[3].metric("Papers indexed", f"{r['works_count']:,}" if r["works_count"] else "—")
                (st.success if r["fee_ok"] else st.error)(f"Fee: {r['fee_verdict']}")
                for f in r["red_flags"]:
                    st.warning(f"Red flag: {f}")
                st.markdown(
                    f"Confirm quartile on **[SCImago]({r['scimago_url']})** and indexing on "
                    f"**[Scopus Sources]({r['scopus_url']})**"
                    + (f" · [Journal homepage]({r['homepage']})" if r["homepage"] else "")
                )
                st.caption("Reach the journal only through these links or the publisher's site, never from an email invitation.")


# ---------- supervisor ----------
def supervisor_page():
    st.sidebar.header(SUPERVISOR)
    logout_button()
    st.title("Supervisor dashboard")
    over, review, convos, export = st.tabs(["📊 Overview", "✅ Review summaries", "💬 Conversations", "⬇️ Evidence export"])

    stats = pd.DataFrame(db.student_stats(sorted(STUDENTS)))
    feedback = pd.DataFrame(db.table("feedback"))
    blocked = db.table("blocked")

    with over:
        active = int((stats["Sessions"] > 0).sum()) if not stats.empty else 0
        c = st.columns(5)
        c[0].metric("Active scholars", f"{active} / {len(STUDENTS)}")
        c[1].metric("Sessions", int(stats["Sessions"].sum()) if not stats.empty else 0)
        c[2].metric("Questions asked", int(stats["Questions asked"].sum()) if not stats.empty else 0)
        c[3].metric("Milestones approved", int(stats["Milestones approved"].sum()) if not stats.empty else 0)
        c[4].metric(
            "Avg 'thought more clearly'",
            f"{feedback['clarity'].mean():.1f} / 5" if not feedback.empty else "–",
        )
        storage = "permanent database (PostgreSQL)" if DB_BACKEND == "postgresql" else (
            "local file (SQLite) – data may be lost on Streamlit Cloud; set DATABASE_URL")
        st.caption(f"Messages blocked for personal data: {len(blocked)} · Storage: {storage}")
        tt = db.tool_totals()
        st.markdown("**Evidence tools**")
        ct = db.citation_totals()
        st.markdown("**Citation shield (mentor's own replies)**")
        cs = st.columns(4)
        cs[0].metric("Papers mentioned by AI", ct["total"])
        cs[1].metric("Verified real", ct["verified"])
        cs[2].metric("Not found (hallucinated)", ct["not_found"])
        cs[3].metric("AI hallucination rate",
                     f"{100 * ct['not_found'] / ct['total']:.0f}%" if ct["total"] else "–")
        t = st.columns(4)
        t[0].metric("References checked", tt["references"]["total"])
        t[1].metric("References flagged (fake/wrong)", tt["references"]["flagged"])
        t[2].metric("Real-paper searches", tt["papers"]["uses"])
        t[3].metric("Journals checked", tt["journal"]["uses"],
                    delta=f"{tt['journal']['flagged']} flagged" if tt["journal"]["flagged"] else None,
                    delta_color="inverse")
        st.dataframe(stats, width="stretch", hide_index=True)

    with review:
        pending = [r for r in db.get_summaries() if r["status"] == "Submitted"]
        if not pending:
            st.info("Nothing waiting for review.")
        for r in pending:
            with st.container(border=True):
                st.markdown(f"**{r['student']} · {r['milestone']} – {db.MILESTONES[r['milestone']]}** · {r['ts']}")
                st.markdown(r["summary"])
                with st.form(f"rev{r['id']}"):
                    rating = st.slider(
                        "Quality of the scholar's work at this milestone (your rubric, 1–5)", 1, 5, 3, key=f"rt{r['id']}"
                    )
                    comment = st.text_area("Comment to the scholar", key=f"cm{r['id']}")
                    a, b = st.columns(2)
                    if a.form_submit_button("Approve"):
                        db.review_summary(r["id"], "Approved", comment, rating)
                        st.rerun()
                    if b.form_submit_button("Return for revision"):
                        db.review_summary(r["id"], "Returned", comment, rating)
                        st.rerun()

    with convos:
        s = st.selectbox("Scholar", sorted(STUDENTS))
        m = st.selectbox("Milestone", list(db.MILESTONES), format_func=lambda x: f"{x} · {db.MILESTONES[x]}")
        msgs = db.get_messages(s, m)
        if not msgs:
            st.info("No conversation yet.")
        for msg in msgs:
            with st.chat_message("user" if msg["role"] == "user" else "assistant"):
                st.caption(msg["ts"])
                st.write(msg["content"])

    with export:
        st.write("Download the evidence for your video, report or paper. Scholars appear only by code.")
        st.download_button("Per-scholar usage (CSV)", stats.to_csv(index=False), "scholar_usage.csv", "text/csv")
        st.download_button(
            "Milestone summaries and reviews (CSV)",
            pd.DataFrame(db.get_summaries()).to_csv(index=False),
            "milestone_reviews.csv",
            "text/csv",
        )
        st.download_button("Scholar feedback (CSV)", feedback.to_csv(index=False), "feedback.csv", "text/csv")
        st.download_button("Citation-shield log (CSV)", pd.DataFrame(db.table("citation_checks")).to_csv(index=False),
                           "citation_shield.csv", "text/csv")
        st.download_button("Evidence-tool log (CSV)", pd.DataFrame(db.table("tool_log")).to_csv(index=False),
                           "tool_log.csv", "text/csv")
        st.download_button(
            "All messages (CSV)", pd.DataFrame(db.table("messages")).to_csv(index=False), "messages.csv", "text/csv"
        )


# ---------- router ----------
role = st.session_state.get("role")
if role == "scholar":
    scholar_page(st.session_state.user)
elif role == "supervisor":
    supervisor_page()
else:
    login_page()
