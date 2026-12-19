"""Is a point-in-time Indian universe reconstructable from this price source?

The manuscript asserts that what blocks a point-in-time reconstruction is the
absence of delisted names from the source, not the ranking rule. This turns that
assertion into evidence: take Indian companies that were listed and substantial
during 2015-2019 and that subsequently failed, were delisted, were resolved
through insolvency, or were merged away, and ask the source for their history.

A name that returns no data cannot enter a universe formed at any historical
date, however the formation rule is written.
"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import yfinance as yf

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "delisting_availability.json"

# Indian listed companies substantial in the 2015-2019 cross-section that later
# failed, were delisted, went through insolvency resolution, or were merged away.
CASES = {
    "DHFL.NS": "Dewan Housing Finance - collapsed 2019, insolvency, delisted",
    "RELCAPITAL.NS": "Reliance Capital - insolvency 2021",
    "RELINFRA.NS": "Reliance Infrastructure - distressed",
    "JETAIRWAYS.NS": "Jet Airways - ceased operations 2019, insolvency",
    "VIDEOIND.NS": "Videocon Industries - insolvency, delisted",
    "ALOKTEXT.NS": "Alok Industries - insolvency resolution",
    "BHUSANSTL.NS": "Bhushan Steel - insolvency, acquired by Tata 2018",
    "ESSAROIL.NS": "Essar Oil - delisted 2016",
    "LANCO.NS": "Lanco Infratech - insolvency, delisted",
    "AMTEKAUTO.NS": "Amtek Auto - insolvency",
    "UNITECH.NS": "Unitech - government takeover 2020",
    "EDUCOMP.NS": "Educomp Solutions - insolvency",
    "IL&FSTRANS.NS": "IL&FS Transportation - IL&FS collapse 2018",
    "JPASSOCIAT.NS": "Jaiprakash Associates - insolvency 2024",
    "SINTEX.NS": "Sintex Industries - insolvency, delisted",
    "RUCHISOYA.NS": "Ruchi Soya - insolvency, relisted as Patanjali Foods",
    "IDEA.NS": "Idea Cellular - merged into Vodafone Idea 2018",
    "HDFC.NS": "HDFC Ltd - merged into HDFC Bank 2023",
    "SHRIRAMCIT.NS": "Shriram City Union - merged 2022",
    "CADILAHC.NS": "Cadila Healthcare - renamed Zydus Lifesciences 2022",
    "MINDTREE.NS": "Mindtree - merged into LTIMindtree 2022",
    "GRUH.NS": "Gruh Finance - merged into Bandhan Bank 2019",
    "VEDL.NS": "Vedanta - delisting attempt 2020, still listed (control case)",
    "RELIANCE.NS": "Reliance Industries - continuously listed (control case)",
}


def main():
    rows = {}
    for t, note in CASES.items():
        try:
            df = yf.download(t, start="2015-01-01", end="2026-08-01",
                             progress=False, auto_adjust=True)
            n = int(len(df))
            last = str(df.index[-1].date()) if n else None
        except Exception as e:
            n, last = 0, f"error:{type(e).__name__}"
        rows[t] = {"rows": n, "last": last, "note": note}
        print(f"  {t:<16} rows {n:>5}  last {str(last):<12} {note[:52]}", flush=True)

    merged = [t for t, v in rows.items() if "merged" in v["note"] or "renamed" in v["note"]]
    failed = [t for t in rows if t not in merged and "control case" not in rows[t]["note"]]
    missing_failed = [t for t in failed if rows[t]["rows"] == 0]
    missing_merged = [t for t in merged if rows[t]["rows"] == 0]

    summary = {
        "n_cases": len(rows),
        "n_failed_or_delisted": len(failed),
        "n_failed_unavailable": len(missing_failed),
        "failed_unavailable": missing_failed,
        "n_merged_or_renamed": len(merged),
        "n_merged_unavailable": len(missing_merged),
        "merged_unavailable": missing_merged,
        "detail": rows,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nfailed / delisted / insolvent names tested : {len(failed)}")
    print(f"  of which the source returns no history   : {len(missing_failed)}")
    print(f"merged or renamed names tested             : {len(merged)}")
    print(f"  of which the source returns no history   : {len(missing_merged)}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
