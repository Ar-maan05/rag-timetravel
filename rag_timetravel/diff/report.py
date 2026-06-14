"""
rag_timetravel.diff.report
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Render a DiffReport as a single self-contained HTML page.

The output has no external assets (all CSS is inlined) so it can be written to
a file, emailed, or served directly from the API without a static-file mount.

Usage
-----
    from rag_timetravel.diff.report import render_html

    html = render_html(report)
    Path("diff.html").write_text(html)
"""

from __future__ import annotations

from html import escape

from rag_timetravel.diff.comparator import DiffReport


def render_html(report: DiffReport) -> str:
    """Render a DiffReport as a standalone HTML document."""
    retrieval_badge = (
        '<span class="badge changed">retrieval changed</span>'
        if report.retrieval_changed
        else '<span class="badge same">retrieval identical</span>'
    )

    added = "".join(f"<li class='added'>+ {escape(c)}</li>" for c in report.chunks_added)
    removed = "".join(f"<li class='removed'>- {escape(c)}</li>" for c in report.chunks_removed)
    if not added and not removed:
        chunk_changes = "<li class='muted'>No chunks added or removed.</li>"
    else:
        chunk_changes = added + removed

    deltas = (
        "".join(
            f"<tr><td class='mono'>{escape(d.chunk_id)}</td>"
            f"<td>{d.left_score:.4f}</td><td>{d.right_score:.4f}</td>"
            f"<td class='{_delta_class(d.delta)}'>{d.delta:+.4f}</td></tr>"
            for d in sorted(report.chunk_deltas, key=lambda d: abs(d.delta), reverse=True)
        )
        or "<tr><td colspan='4' class='muted'>No shared chunks.</td></tr>"
    )

    lat_class = _delta_class(report.latency_delta_ms, invert=True)

    return _TEMPLATE.format(
        query=escape(report.query_text or "(unknown)"),
        left_id=escape(report.left_query_id),
        right_id=escape(report.right_query_id),
        retrieval_badge=retrieval_badge,
        similarity=f"{report.answer_similarity:.3f}",
        overlap=f"{report.token_overlap:.3f}",
        left_latency=f"{report.left_latency_ms:.1f}",
        right_latency=f"{report.right_latency_ms:.1f}",
        latency_delta=f"{report.latency_delta_ms:+.1f}",
        lat_class=lat_class,
        chunk_changes=chunk_changes,
        deltas=deltas,
        left_answer=escape(report.left_answer) or "<em>(empty)</em>",
        right_answer=escape(report.right_answer) or "<em>(empty)</em>",
    )


def _delta_class(value: float, invert: bool = False) -> str:
    if value == 0:
        return "neutral"
    positive = value > 0
    if invert:
        positive = not positive
    return "up" if positive else "down"


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rag-timetravel diff</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 0;
         background: #0f1115; color: #e6e6e6; }}
  .wrap {{ max-width: 980px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .query {{ color: #8ab4f8; font-size: 15px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .card {{ background: #1a1d24; border: 1px solid #2a2f3a; border-radius: 8px;
          padding: 16px; }}
  .metrics {{ display: flex; gap: 24px; flex-wrap: wrap; margin: 12px 0 20px; }}
  .metric .v {{ font-size: 22px; font-weight: 600; }}
  .metric .l {{ font-size: 12px; color: #9aa0aa; text-transform: uppercase;
               letter-spacing: .04em; }}
  .badge {{ font-size: 12px; padding: 2px 8px; border-radius: 999px; }}
  .badge.changed {{ background: #4a2a0d; color: #ffb86b; }}
  .badge.same {{ background: #103a1d; color: #6bdd9a; }}
  ul {{ list-style: none; padding: 0; margin: 0; }}
  li {{ font-family: ui-monospace, monospace; font-size: 12px; padding: 2px 0; }}
  li.added {{ color: #6bdd9a; }}
  li.removed {{ color: #ff7b72; }}
  .muted {{ color: #767c87; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #2a2f3a; }}
  td.mono {{ font-family: ui-monospace, monospace; font-size: 11px; color: #9aa0aa; }}
  .up {{ color: #6bdd9a; }} .down {{ color: #ff7b72; }} .neutral {{ color: #9aa0aa; }}
  pre {{ white-space: pre-wrap; word-break: break-word; margin: 0; font-size: 13px;
        line-height: 1.5; }}
  h2 {{ font-size: 14px; margin: 0 0 8px; color: #9aa0aa; }}
  .sub {{ font-family: ui-monospace, monospace; font-size: 11px; color: #767c87; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>rag-timetravel diff</h1>
  <div class="query">{query}</div>

  <div class="metrics">
    <div class="metric"><div class="v">{retrieval_badge}</div>
      <div class="l">retrieval</div></div>
    <div class="metric"><div class="v">{similarity}</div>
      <div class="l">answer similarity</div></div>
    <div class="metric"><div class="v">{overlap}</div>
      <div class="l">token overlap</div></div>
    <div class="metric"><div class="v {lat_class}">{latency_delta} ms</div>
      <div class="l">latency delta</div></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Chunk changes</h2>
      <ul>{chunk_changes}</ul>
    </div>
    <div class="card">
      <h2>Score deltas (shared chunks)</h2>
      <table>
        <tr><th>chunk_id</th><th>left</th><th>right</th><th>&Delta;</th></tr>
        {deltas}
      </table>
    </div>
  </div>

  <div class="grid" style="margin-top:16px">
    <div class="card">
      <h2>Left answer</h2>
      <div class="sub">{left_id} &middot; {left_latency} ms</div>
      <pre>{left_answer}</pre>
    </div>
    <div class="card">
      <h2>Right answer</h2>
      <div class="sub">{right_id} &middot; {right_latency} ms</div>
      <pre>{right_answer}</pre>
    </div>
  </div>
</div>
</body>
</html>
"""
