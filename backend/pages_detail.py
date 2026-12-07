"""Per-page detail for the report's limitations bullet: how much of each real
policy page is analysed, how many clauses are classified and how many are
flagged, with the default and the best classifier. Run from backend/."""
import json, pathlib, sys, time
sys.path.insert(0, ".")
import app

PAGES = sorted(pathlib.Path("data/pages").glob("*.txt"))
client = app.app.test_client()
client.post("/process", json={"text": PAGES[0].read_text()})  # warm-up

rows = []
for page in PAGES:
    text = page.read_text()
    for label, cfg in (("default (similarity)", {}),
                       ("best (legalbert-knn)", {"classifier": "legalbert-knn"})):
        start = time.perf_counter()
        r = client.post("/process", json=dict(text=text, **cfg)).get_json()
        rows.append({
            "page": page.stem,
            "config": label,
            "raw_page_chars": len(text),
            "chars_after_cleaning": r["total_text_analyzed_chars"],
            "clauses_classified": r["clauses_analyzed"],
            "flagged_unfair": len(r["non_ethical_points"]),
            "called_fair": len(r["ethical_points"]),
            "seconds": round(time.perf_counter() - start, 2),
            "risk_level": r["risk_level"],
        })
        print(rows[-1], flush=True)

out = {"note": "every sentence of the cleaned page is classified; no input or sentence cap",
       "pages": rows}
pathlib.Path("eval_results/pages_detail.json").write_text(json.dumps(out, indent=2))
print("\nwrote eval_results/pages_detail.json")
