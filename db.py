"""Storage for ScholarMentor: messages, sessions, milestone summaries, reviews, feedback.

Works with a free Supabase/PostgreSQL database (set DATABASE_URL) for permanent storage,
or falls back to a local SQLite file (fine for testing on a laptop)."""
import os
from datetime import datetime, timezone, timedelta

from sqlalchemy import (
    Column, Integer, MetaData, String, Table, Text, create_engine, delete, func, insert, select, update,
)

IST = timezone(timedelta(hours=5, minutes=30))

MILESTONES = {
    "M1": "Problem and research gap",
    "M2": "Literature map",
    "M3": "Dataset and method plan",
    "M4": "Build and experiments",
    "M5": "Results and paper structure",
    "M6": "Journal selection and submission check",
}

md = MetaData()
messages = Table(
    "sm_messages", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("student", String(20), nullable=False), Column("milestone", String(4), nullable=False),
    Column("role", String(12), nullable=False), Column("content", Text, nullable=False),
    Column("ts", String(19), nullable=False),
)
sessions = Table(
    "sm_sessions", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("student", String(20), nullable=False), Column("ts", String(19), nullable=False),
)
summaries = Table(
    "sm_summaries", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("student", String(20), nullable=False), Column("milestone", String(4), nullable=False),
    Column("summary", Text, nullable=False), Column("status", String(12), nullable=False, default="Submitted"),
    Column("supervisor_comment", Text, default=""), Column("rating", Integer),
    Column("ts", String(19), nullable=False), Column("reviewed_ts", String(19)),
)
feedback = Table(
    "sm_feedback", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("student", String(20), nullable=False), Column("uses", Integer), Column("best_milestone", String(4)),
    Column("clarity", Integer), Column("time_saved", Integer), Column("comment", Text),
    Column("quote_consent", Integer), Column("ts", String(19), nullable=False),
)
blocked = Table(
    "sm_blocked", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("student", String(20), nullable=False), Column("kinds", String(100), nullable=False),
    Column("ts", String(19), nullable=False),
)
tool_log = Table(
    "sm_tool_log", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("student", String(20), nullable=False), Column("tool", String(20), nullable=False),
    Column("query", Text, nullable=False), Column("n_total", Integer), Column("n_ok", Integer),
    Column("n_flagged", Integer), Column("ts", String(19), nullable=False),
)
citation_checks = Table(
    "sm_citation_checks", md,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("message_id", Integer, nullable=False), Column("student", String(20), nullable=False),
    Column("n_total", Integer), Column("n_verified", Integer), Column("n_not_found", Integer),
    Column("n_unverifiable", Integer), Column("details", Text), Column("ts", String(19), nullable=False),
)
TABLES = {"citation_checks": citation_checks, "messages": messages, "sessions": sessions, "summaries": summaries, "feedback": feedback,
          "blocked": blocked, "tool_log": tool_log}

_engine = None


def configure(url: str | None = None):
    """Create the database engine. url = PostgreSQL URL (e.g. Supabase) or None for local SQLite."""
    global _engine
    url = url or os.environ.get("DATABASE_URL")
    if url:
        # Supabase gives "postgresql://..." — pin the psycopg2 driver that requirements.txt installs
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                url = "postgresql+psycopg2://" + url[len(prefix):]
                break
        _engine = create_engine(url, pool_pre_ping=True, pool_size=3, max_overflow=2, pool_recycle=300)
    else:
        path = os.environ.get("SCHOLARMENTOR_DB", os.path.join(os.path.dirname(__file__), "data", "scholarmentor.db"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    return _engine


def engine():
    return _engine or configure()


def backend():
    return engine().dialect.name


def now():
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")


def _rows(stmt):
    with engine().connect() as c:
        return [dict(r._mapping) for r in c.execute(stmt)]


def _exec(stmt):
    with engine().begin() as c:
        c.execute(stmt)


def init():
    md.create_all(engine())


def log_session(student):
    _exec(insert(sessions).values(student=student, ts=now()))


def add_message(student, milestone, role, content):
    """Save a chat message and return its id."""
    with engine().begin() as c:
        res = c.execute(insert(messages).values(student=student, milestone=milestone, role=role,
                                                content=content, ts=now()))
        return res.inserted_primary_key[0]


def add_citation_check(message_id, student, results):
    import json
    _exec(insert(citation_checks).values(
        message_id=message_id, student=student, n_total=len(results),
        n_verified=sum(r["status"] == "Verified" for r in results),
        n_not_found=sum(r["status"] == "Not found" for r in results),
        n_unverifiable=sum(r["status"] in ("Unverifiable", "Check details") for r in results),
        details=json.dumps(results), ts=now()))


def get_citation_checks(message_ids):
    import json
    if not message_ids:
        return {}
    rows = _rows(select(citation_checks.c.message_id, citation_checks.c.details)
                 .where(citation_checks.c.message_id.in_(list(message_ids))))
    return {r["message_id"]: json.loads(r["details"]) for r in rows}


def citation_totals():
    with engine().connect() as c:
        row = c.execute(select(func.coalesce(func.sum(citation_checks.c.n_total), 0),
                               func.coalesce(func.sum(citation_checks.c.n_verified), 0),
                               func.coalesce(func.sum(citation_checks.c.n_not_found), 0),
                               func.coalesce(func.sum(citation_checks.c.n_unverifiable), 0))).one()
    return {"total": int(row[0]), "verified": int(row[1]), "not_found": int(row[2]), "unverifiable": int(row[3])}


def get_messages(student, milestone):
    return _rows(
        select(messages.c.id, messages.c.role, messages.c.content, messages.c.ts)
        .where(messages.c.student == student, messages.c.milestone == milestone)
        .order_by(messages.c.id)
    )


def clear_messages(student, milestone):
    _exec(delete(messages).where(messages.c.student == student, messages.c.milestone == milestone))


def messages_today(student):
    today = datetime.now(IST).strftime("%Y-%m-%d")
    with engine().connect() as c:
        return c.execute(
            select(func.count()).select_from(messages).where(
                messages.c.student == student, messages.c.role == "user", messages.c.ts.like(f"{today}%")
            )
        ).scalar_one()


def add_summary(student, milestone, summary):
    _exec(insert(summaries).values(student=student, milestone=milestone, summary=summary,
                                   status="Submitted", supervisor_comment="", ts=now()))


def get_summaries(student=None):
    stmt = select(summaries).order_by(summaries.c.id.desc())
    if student:
        stmt = stmt.where(summaries.c.student == student)
    return _rows(stmt)


def review_summary(summary_id, status, comment, rating):
    _exec(update(summaries).where(summaries.c.id == summary_id)
          .values(status=status, supervisor_comment=comment, rating=rating, reviewed_ts=now()))


def approved_milestones(student):
    rows = _rows(select(summaries.c.milestone).where(summaries.c.student == student, summaries.c.status == "Approved"))
    return {r["milestone"] for r in rows}


def add_feedback(student, uses, best_milestone, clarity, time_saved, comment, quote_consent):
    _exec(insert(feedback).values(student=student, uses=int(uses), best_milestone=best_milestone,
                                  clarity=int(clarity), time_saved=int(time_saved), comment=comment,
                                  quote_consent=int(quote_consent), ts=now()))


def log_blocked(student, kinds):
    _exec(insert(blocked).values(student=student, kinds=",".join(kinds), ts=now()))


def log_tool(student, tool, query, n_total, n_ok, n_flagged):
    _exec(insert(tool_log).values(student=student, tool=tool, query=query[:2000], n_total=n_total,
                                  n_ok=n_ok, n_flagged=n_flagged, ts=now()))


def tool_totals():
    """Totals per tool for the supervisor dashboard."""
    out = {}
    with engine().connect() as c:
        for tool in ("references", "papers", "journal"):
            row = c.execute(select(func.count(), func.coalesce(func.sum(tool_log.c.n_total), 0),
                                   func.coalesce(func.sum(tool_log.c.n_ok), 0),
                                   func.coalesce(func.sum(tool_log.c.n_flagged), 0))
                            .where(tool_log.c.tool == tool)).one()
            out[tool] = {"uses": row[0], "total": int(row[1]), "ok": int(row[2]), "flagged": int(row[3])}
    return out


def table(name):
    t = TABLES[name]
    return _rows(select(t).order_by(t.c.id))


def student_stats(students):
    """One row per student code for the supervisor dashboard and the video evidence log."""
    out = []
    with engine().connect() as c:
        for s in students:
            n_sessions = c.execute(select(func.count()).select_from(sessions).where(sessions.c.student == s)).scalar_one()
            n_msgs = c.execute(select(func.count()).select_from(messages)
                               .where(messages.c.student == s, messages.c.role == "user")).scalar_one()
            last = c.execute(select(func.max(sessions.c.ts)).where(sessions.c.student == s)).scalar_one()
            approved = c.execute(select(func.count(func.distinct(summaries.c.milestone)))
                                 .where(summaries.c.student == s, summaries.c.status == "Approved")).scalar_one()
            pending = c.execute(select(func.count()).select_from(summaries)
                                .where(summaries.c.student == s, summaries.c.status == "Submitted")).scalar_one()
            ratings = [r[0] for r in c.execute(select(summaries.c.rating)
                                               .where(summaries.c.student == s, summaries.c.rating.is_not(None))
                                               .order_by(summaries.c.id))]
            out.append({
                "Student": s, "Sessions": n_sessions, "Questions asked": n_msgs,
                "Milestones approved": approved, "Awaiting review": pending,
                "First rating": ratings[0] if ratings else None, "Latest rating": ratings[-1] if ratings else None,
                "Last active": last or "",
            })
    return out
