"""
score_event.py -- Score the most recent prediction against actual UFC results.

Scrapes fight results from UFCStats, optionally odds from BFO, then updates
the prediction markdown with actual results and P/L analysis.

Usage:
  python scripts/score_event.py                       # auto-detect most recent unscored prediction
  python scripts/score_event.py --json path/to/f.json
  python scripts/score_event.py --json path/to/f.json --rescore   # re-score an already-scored event
  python scripts/score_event.py --summary-only                    # only rebuild predictions/SUMMARY.md
  python scripts/score_event.py --rewrite-summaries               # rebuild every scored event's Post-Event Summary (offline)
"""

import argparse
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scrapers.ufcstats import _browser_session, _col_ps_text, _normalize_method
from scrapers.bestfightodds import _sim, odds_for_pairs
from utils.logger import get_logger

log = get_logger("score_event")

PREDICTIONS_DIR   = ROOT / "predictions"
SCORED_MARKER     = "Actual Result"
LOOKBACK_DAYS     = 10
MIN_CONFIDENCE    = 0.55  # high-confidence breakout + which picks the model bets (it passes on the rest)


# -- UFCStats result scraping -------------------------------------------------

def scrape_results(event_url: str) -> list[dict]:
    """
    Scrape fight results from a completed UFCStats event page.
    The event listing puts the winner first, so fighter_links[0] is always
    the winner.
    """
    results = []
    try:
        with _browser_session() as get:
            soup = get(event_url)
            for row in soup.select("tr.b-fight-details__table-row__hover"):
                fighter_links = row.select("a[href*='fighter-details']")
                if len(fighter_links) < 2:
                    continue
                winner_name = fighter_links[0].get_text(strip=True)
                loser_name  = fighter_links[1].get_text(strip=True)
                tds = row.find_all("td", class_="b-fight-details__table-col")
                method_text = _col_ps_text(tds, 7, 0) if len(tds) > 7 else ""
                round_text  = _col_ps_text(tds, 8, 0) if len(tds) > 8 else ""
                if not method_text.strip() or not round_text.strip():
                    # Upcoming events list fighters but have no method/round yet --
                    # fighter_links[0] is NOT a winner in that case, just listing order.
                    continue
                method = _normalize_method(method_text)
                # W/L column: "win" for a decided fight, "draw" / "nc" otherwise.
                # The method column can't tell a majority draw from a majority
                # decision ("M-DEC" either way), and fighter_links[0] is then
                # just listing order -- a draw used to be scored as a win for
                # whoever was listed first.
                outcome = _col_ps_text(tds, 0, 0).lower()
                if outcome == "draw":
                    method = "Draw"
                elif outcome == "nc":
                    method = "No Contest"
                try:
                    round_num = int(round_text)
                except ValueError:
                    round_num = 0
                results.append({
                    "winner": winner_name,
                    "loser":  loser_name,
                    "method": method,
                    "round":  round_num,
                })
    except Exception as exc:
        log.error("Failed to scrape results from %s: %s", event_url, exc)
    return results


# -- BFO odds -----------------------------------------------------------------

def _american_to_decimal(odds: int | None) -> float | None:
    if odds is None:
        return None
    return round(odds / 100 + 1, 3) if odds > 0 else round(100 / abs(odds) + 1, 3)


def scrape_bfo_odds(
    event_name: str,
    event_date: date,
    fighter_pairs: list[tuple[str, str]],
) -> dict[str, tuple[int | None, int | None]]:
    """
    Look up closing odds on BFO for each (red, blue) fighter pair.
    Returns {fight_key: (odds_red, odds_blue)}.  fight_key = 'Red vs Blue'.

    score_event.py always runs after the event has happened, so the event has
    usually already dropped off BFO's homepage (upcoming events only); the
    matching itself (date + card contents, archive, fighter-page fallback) is
    scrapers.bestfightodds.odds_for_pairs(), shared with refresh_data.py.
    """
    odds = odds_for_pairs(event_date, fighter_pairs, label=event_name)
    return {f"{red} vs {blue}": v for (red, blue), v in odds.items()}


# -- Name matching ------------------------------------------------------------

_SIM_FLOOR = 0.6  # minimum per-fighter similarity; prevents false positives when one fighter matches exactly


def _match_result(red: str, blue: str, results: list[dict]) -> dict | None:
    """Fuzzy-match a predicted fight to an actual result entry."""
    best_score, best = 0.0, None
    for r in results:
        s1 = _sim(red, r["winner"]); s2 = _sim(blue, r["loser"])
        s3 = _sim(blue, r["winner"]); s4 = _sim(red, r["loser"])
        if s1 >= _SIM_FLOOR and s2 >= _SIM_FLOOR:
            score = s1 + s2
        elif s3 >= _SIM_FLOOR and s4 >= _SIM_FLOOR:
            score = s3 + s4
        else:
            continue
        if score > best_score:
            best_score, best = score, r
    return best if best_score > 1.0 else None


# -- Result string formatting -------------------------------------------------

_METHOD_SHORT = {
    "KO/TKO":               "KO",
    "Submission":           "Sub",
    "Technical Submission": "Tech Sub",
    "Decision":             "Dec",
    "Decision - Unanimous": "Dec",
    "Decision - Split":     "Dec (Split)",
    "Decision - Majority":  "Dec (Majority)",
    "No Contest":           "NC",
    "Draw":                 "Draw",
}


_VOID_METHODS = ("Draw", "No Contest")


def _is_void(r: dict) -> bool:
    """Draw or no contest: no winner, so neither right nor wrong, and bets push."""
    return r["method"] in _VOID_METHODS


def _result_str(r: dict) -> str:
    if _is_void(r):
        return r["method"]
    method = _METHOD_SHORT.get(r["method"], r["method"])
    if "Dec" in method or "NC" in method or "Draw" in method:
        return f"{r['winner']} ({method})"
    return f"{r['winner']} ({method} R{r['round']})"


# -- Markdown update ----------------------------------------------------------

def _strip_scoring(md: str) -> str:
    """
    Undo a previous scoring pass (header date, result lines, Post-Event
    Summary) so the event can be scored again. The predictions table needs no
    undoing -- score_markdown() rebuilds it from the JSON either way.
    """
    md = re.sub(r" \| Scored: \S+", "", md, count=1)
    md = re.sub(
        r"(Fighters making their UFC debut were excluded.*?\n)"
        r"(?:\n?(?:\*\*Result:|\*High-confidence|\*Bookmaker favorite).*\n)+",
        r"\1",
        md,
        count=1,
    )
    md = re.sub(
        r"## Post-Event Summary\n.*?(?=## Raw Model Output)",
        "",
        md,
        count=1,
        flags=re.DOTALL,
    )
    return md


def _is_red(name: str, red: str, blue: str) -> bool:
    """
    Whether *name* is the red-corner fighter: the corner whose name it is
    closer to. Not a fixed similarity floor -- fighters sharing a surname
    (Yana Santos vs Luana Santos, 0.87) both clear any floor, which put the
    model's EUR 1 on Luana at Yana's +275 price until 2026-12.
    """
    return _sim(name, red) > _sim(name, blue)


def _same_fighter(a: str, b: str, red: str, blue: str) -> bool:
    """Whether names *a* and *b* (pick, favorite, winner...) are the same corner of red vs blue."""
    return _is_red(a, red, blue) == _is_red(b, red, blue)


def _favorite_baseline(fight_rows: list[dict]) -> dict:
    """
    How the bookmaker favorite did on the fights the model is scored on.
    Returns n, fav_ok, model_ok, against (model picked the underdog), against_ok.
    """
    out = {"n": 0, "fav_ok": 0, "model_ok": 0, "against": 0, "against_ok": 0}
    for s in fight_rows:
        r, b = s["odds_red"], s["odds_blue"]
        if s["correct"] not in ("YES", "NO") or r is None or b is None or r == b:
            continue
        favorite = s["red_name"] if r < b else s["blue_name"]
        model_ok = s["correct"] == "YES"
        out["n"] += 1
        out["fav_ok"] += _same_fighter(favorite, s["actual"]["winner"], s["red_name"], s["blue_name"])
        out["model_ok"] += model_ok
        if not _same_fighter(s["pred_winner"], favorite, s["red_name"], s["blue_name"]):
            out["against"] += 1
            out["against_ok"] += model_ok
    return out


def _favorite_is_red(s: dict) -> bool | None:
    """True/False for the red/blue corner as bookmaker favorite; None without odds or a pick'em."""
    r, b = s["odds_red"], s["odds_blue"]
    if r is None or b is None or r == b:
        return None
    return r < b


def _flat_bet(s: dict, on_red: bool) -> tuple[float, float, str] | None:
    """
    EUR 1 on one corner: (decimal odds, P/L, "Win"/"Loss"/"Push"), or None when
    there's no price or no result. A draw / no contest voids the bet (stake
    returned), as on a 2-way moneyline.
    """
    dec = _american_to_decimal(s["odds_red"] if on_red else s["odds_blue"])
    if dec is None or s["actual"] is None:
        return None
    if _is_void(s["actual"]):
        return dec, 0.0, "Push"
    won = _is_red(s["actual"]["winner"], s["red_name"], s["blue_name"]) == on_red
    return (dec, round(dec - 1, 2), "Win") if won else (dec, -1.0, "Loss")


def _bet_comparison(fight_rows: list[dict], min_confidence: float) -> dict:
    """
    EUR 1 flat, model vs bookmaker favorite over every eligible fight: a result
    and a price for both corners. The model bets its picks at or above
    *min_confidence* and passes on the rest (P/L 0) -- passing is one of its
    decisions too, so the favorite is staked on every eligible fight, not only
    on the ones the model bet. Pushes (draw/NC) return the stake and aren't
    counted as staked; a pick'em has no favorite to back.

    Returns n (eligible fights), bets, pl, staked, fav_pl, fav_staked and rows
    (one dict per eligible fight: the fight row, model_bet, fav_red, fav_bet).
    """
    out = {"n": 0, "bets": 0, "pl": 0.0, "staked": 0.0, "fav_pl": 0.0, "fav_staked": 0.0, "rows": []}
    for s in fight_rows:
        if s["actual"] is None or s["odds_red"] is None or s["odds_blue"] is None:
            continue
        out["n"] += 1
        model_bet = None
        if not s["is_fifty"] and s["conf_val"] >= min_confidence:
            model_bet = _flat_bet(s, _is_red(s["pred_winner"], s["red_name"], s["blue_name"]))
            out["bets"] += 1
            out["pl"] += model_bet[1]
            out["staked"] += model_bet[2] != "Push"
        fav_red = _favorite_is_red(s)
        fav_bet = _flat_bet(s, fav_red) if fav_red is not None else None
        if fav_bet is not None:
            out["fav_pl"] += fav_bet[1]
            out["fav_staked"] += fav_bet[2] != "Push"
        out["rows"].append({"s": s, "model_bet": model_bet, "fav_red": fav_red, "fav_bet": fav_bet})
    out["pl"], out["fav_pl"] = round(out["pl"], 2), round(out["fav_pl"], 2)
    return out


def _eur(x: float) -> str:
    return f"+EUR {x:.2f}" if x >= 0 else f"-EUR {abs(x):.2f}"


def _pl_str(pl: float, staked: float) -> str:
    roi = pl / staked * 100 if staked else 0.0
    return f"{_eur(pl)} on EUR {staked:.0f} staked ({roi:+.1f}% ROI)"


def score_markdown(
    md_path: Path,
    predictions: list[dict],
    results: list[dict],
    odds_map: dict[str, tuple[int | None, int | None]],
    min_confidence: float = MIN_CONFIDENCE,
    rescore: bool = False,
) -> str:
    """
    Update *md_path* with actual results and P/L.
    With *rescore*, an already-scored file is stripped and scored again.
    Returns a short summary string for logging.
    """
    md = md_path.read_text(encoding="utf-8")

    if SCORED_MARKER in md:
        if not rescore:
            log.info("Already scored: %s", md_path)
            return "already scored"
        md = _strip_scoring(md)

    today = date.today().isoformat()

    # Add "Scored: <date>" to the header line
    md = re.sub(
        r"(Model:.*?Generated: \S+)",
        rf"\1 | Scored: {today}",
        md,
        count=1,
    )

    # -- Match each prediction to an actual result ----------------------------
    fight_rows: list[dict] = []
    for p in predictions:
        red  = p["red_name"]
        blue = p["blue_name"]
        # Confidence is max(red_prob, blue_prob); JSON stores percents as floats (e.g. 63.5)
        red_prob  = float(p.get("red_prob", 50.0))
        blue_prob = float(p.get("blue_prob", 50.0))
        conf      = max(red_prob, blue_prob) / 100.0
        is_fifty  = abs(conf - 0.50) < 0.001

        pred_winner = p.get("winner") or (red if red_prob >= blue_prob else blue)
        actual      = _match_result(red, blue, results)
        fight_key   = f"{red} vs {blue}"

        if actual is None:
            result_str = "?"
            correct    = "?"
        elif _is_void(actual):
            result_str = _result_str(actual)
            correct    = "PUSH"
        elif is_fifty:
            result_str = _result_str(actual)
            correct    = "--"
        else:
            result_str = _result_str(actual)
            correct    = "YES" if _same_fighter(pred_winner, actual["winner"], red, blue) else "NO"

        odds_red, odds_blue = odds_map.get(fight_key, (None, None))
        fight_rows.append({
            "fight_key":   fight_key,
            "pred_winner": pred_winner,
            "conf":        f"{conf:.1%}",
            "conf_val":    conf,
            "is_fifty":    is_fifty,
            "is_high_conf": conf >= min_confidence,
            "result_str":  result_str,
            "correct":     correct,
            "actual":      actual,
            "odds_red":    odds_red,
            "odds_blue":   odds_blue,
            "red_name":    red,
            "blue_name":   blue,
        })

    # -- Build updated table --------------------------------------------------
    # fight_rows is parallel to predictions; finish_str is stored in the JSON
    # at generation time (predict_event.py) so no markdown re-parse is needed.
    has_odds = any(r["odds_red"] is not None for r in fight_rows)

    if has_odds:
        header = "| Fight | Predicted Winner | Confidence | Likely Method | Odds (Red / Blue) | Actual Result | Correct? |"
        sep    = "|---|---|---|---|---|---|---|"
    else:
        header = "| Fight | Predicted Winner | Confidence | Likely Method | Actual Result | Correct? |"
        sep    = "|---|---|---|---|---|---|"

    new_rows: list[str] = []
    for i, s in enumerate(fight_rows):
        meth_col = predictions[i].get("finish_str", "?")

        if has_odds:
            r_str = f"{s['odds_red']:+d}"  if s["odds_red"]  is not None else "N/A"
            b_str = f"{s['odds_blue']:+d}" if s["odds_blue"] is not None else "N/A"
            row = (f"| {s['fight_key']} | {s['pred_winner']} | {s['conf']} "
                   f"| {meth_col} | {r_str} / {b_str} | {s['result_str']} | {s['correct']} |")
        else:
            row = (f"| {s['fight_key']} | {s['pred_winner']} | {s['conf']} "
                   f"| {meth_col} | {s['result_str']} | {s['correct']} |")
        new_rows.append(row)

    new_table = header + "\n" + sep + "\n" + "\n".join(new_rows)

    md = re.sub(
        r"\| Fight \|.*?\n\|[-|]+\|\n.*?(?=\n\n|\n---)",
        new_table,
        md,
        count=1,
        flags=re.DOTALL,
    )

    if SCORED_MARKER not in md:
        log.error(
            "Table replacement regex did not match in %s -- markdown format may have changed. "
            "File left unchanged to prevent data loss.",
            md_path,
        )
        return "error: table not found"

    # -- Accuracy summary line ------------------------------------------------
    n_correct  = sum(1 for s in fight_rows if s["correct"] == "YES")
    n_scored   = sum(1 for s in fight_rows if s["correct"] in ("YES", "NO"))
    n_excluded = sum(1 for s in fight_rows if s["correct"] == "--")
    n_push     = sum(1 for s in fight_rows if s["correct"] == "PUSH")
    acc_str    = f"{n_correct}/{n_scored} ({n_correct/n_scored:.1%})" if n_scored else "N/A"

    result_line = f"**Result: {acc_str}**"
    if n_excluded:
        s = "s" if n_excluded > 1 else ""
        result_line += f" *({n_excluded} fight{s} excluded: 50/50 pick{s})*"
    if n_push:
        result_line += f" *({n_push} excluded: draw/NC)*"

    # High-confidence breakout (supplementary -- does not affect the overall accuracy line above)
    n_correct_hc = sum(1 for s in fight_rows if s["correct"] == "YES" and s["is_high_conf"])
    n_scored_hc  = sum(1 for s in fight_rows if s["correct"] in ("YES", "NO") and s["is_high_conf"])
    hc_line = ""
    if n_scored_hc:
        hc_acc_str = f"{n_correct_hc}/{n_scored_hc} ({n_correct_hc/n_scored_hc:.1%})"
        hc_line = f"*High-confidence (>={min_confidence:.0%}) picks: {hc_acc_str}*\n"

    # Bookmaker-favorite baseline on the same fights (result known, not a 50/50
    # pick, both odds present and different). The model only adds value if it
    # beats this; Jun-Oct 2026 it trailed by ~15pp and nothing showed it.
    fav = _favorite_baseline(fight_rows)
    fav_line = ""
    if fav["n"]:
        fav_line = (f"*Bookmaker favorite: {fav['fav_ok']}/{fav['n']} ({fav['fav_ok']/fav['n']:.1%}) "
                    f"vs model {fav['model_ok']}/{fav['n']} ({fav['model_ok']/fav['n']:.1%}) on the same fights*\n")

    md = re.sub(
        r"(Fighters making their UFC debut were excluded.*?\n)",
        rf"\1\n{result_line}\n{hc_line}{fav_line}",
        md,
        count=1,
    )

    # Insert the Post-Event Summary before "## Raw Model Output"
    md = re.sub(
        r"---\n\n## Raw Model Output",
        lambda _: _post_event_summary(fight_rows, min_confidence) + "## Raw Model Output",
        md,
        count=1,
    )

    md_path.write_text(md, encoding="utf-8")
    return acc_str


def _post_event_summary(fight_rows: list[dict], min_confidence: float) -> str:
    """
    The "## Post-Event Summary" block (accuracy, favorite baseline, P/L) of a
    scored event, from its fight rows -- score_markdown()'s or, for
    rewrite_summary(), the ones parsed back from the predictions table.
    """
    n_correct  = sum(1 for s in fight_rows if s["correct"] == "YES")
    n_scored   = sum(1 for s in fight_rows if s["correct"] in ("YES", "NO"))
    n_excluded = sum(1 for s in fight_rows if s["correct"] == "--")
    n_push     = sum(1 for s in fight_rows if s["correct"] == "PUSH")
    acc_str    = f"{n_correct}/{n_scored} ({n_correct/n_scored:.1%})" if n_scored else "N/A"
    hc = [s for s in fight_rows if s["correct"] in ("YES", "NO") and s["conf_val"] >= min_confidence]
    n_scored_hc, n_correct_hc = len(hc), sum(s["correct"] == "YES" for s in hc)
    fav = _favorite_baseline(fight_rows)

    # -- P/L ------------------------------------------------------------------
    # Model vs favorite over every fight with odds and a result: the model
    # bets its high-confidence picks and passes on the rest, the favorite is
    # backed in every fight (see _bet_comparison).
    cmp = _bet_comparison(fight_rows, min_confidence)
    pl_rows: list[str] = []
    for r in cmp["rows"]:
        s = r["s"]
        if r["model_bet"] is None:
            model_cells = f"No bet ({s['conf']}) | -- | -- | --"
        else:
            dec_odds, pl, result_label = r["model_bet"]
            model_cells = f"{s['pred_winner']} | {dec_odds:.2f} | {result_label} | {_eur(pl)}"
        if r["fav_bet"] is None:
            fav_cells = "-- (pick'em) | --"
        else:
            fav_dec, f_pl, _ = r["fav_bet"]
            fav_name = s["red_name"] if r["fav_red"] else s["blue_name"]
            fav_cells = f"{fav_name} ({fav_dec:.2f}) | {_eur(f_pl)}"
        pl_rows.append(f"| {s['fight_key']} | {model_cells} | {fav_cells} |")

    summary: list[str] = [
        "---",
        "",
        "## Post-Event Summary",
        "",
        f"- Fights predicted: {len(fight_rows)}"
        + (f" ({n_excluded} excluded: 50/50 pick{'s' if n_excluded > 1 else ''})" if n_excluded else "")
        + (f" ({n_push} excluded: draw/NC)" if n_push else ""),
        f"- Correct: {acc_str}",
    ]
    if n_scored_hc:
        summary.append(f"- High-confidence (>={min_confidence:.0%}) picks: {n_correct_hc}/{n_scored_hc} ({n_correct_hc/n_scored_hc:.1%})")
    if fav["n"]:
        summary.append(f"- Bookmaker favorite on the same {fav['n']} fights: {fav['fav_ok']}/{fav['n']} "
                       f"({fav['fav_ok']/fav['n']:.1%}) -- model {fav['model_ok']}/{fav['n']} ({fav['model_ok']/fav['n']:.1%})")
        summary.append(f"- Model picked against the favorite in {fav['against']} fight(s), right in {fav['against_ok']}")

    if pl_rows:
        summary += [
            "",
            f"### P/L (EUR 1 flat, all {cmp['n']} fights with odds)",
            "",
            f"The model bets its picks >={min_confidence:.0%} confidence and passes on the rest "
            "(not betting is one of its decisions, P/L 0); the favorite is backed in every fight.",
            "",
            "| Fight | Model Bet | Odds (dec) | Result | Model P/L | Favorite (dec) | Favorite P/L |",
            "|---|---|---|---|---|---|---|",
        ] + pl_rows + [
            "",
            f"**Model: {_pl_str(cmp['pl'], cmp['staked'])} -- {cmp['bets']} bet(s) in {cmp['n']} fights**",
            "",
            f"**Favorite on all {cmp['n']} fights: {_pl_str(cmp['fav_pl'], cmp['fav_staked'])}**",
            "",
            f"**Model vs favorite: {_eur(round(cmp['pl'] - cmp['fav_pl'], 2))}**",
        ]

    return "\n".join(summary) + "\n\n"


def rewrite_summary(md_path: Path, min_confidence: float = MIN_CONFIDENCE) -> bool:
    """
    Rebuild an already-scored event's Post-Event Summary from its predictions
    table, offline (no results / odds re-fetch; the table and the "Scored:"
    date are left as they are). For a change to how events are summarised.
    Returns False if *md_path* isn't scored.
    """
    md = md_path.read_text(encoding="utf-8")
    if SCORED_MARKER not in md:
        return False
    rows = _table_fight_rows(md)
    if not rows:
        return False
    md = re.sub(r"## Post-Event Summary\n.*?(?=## Raw Model Output)", "", md, count=1, flags=re.DOTALL)
    md = re.sub(r"---\n\n## Raw Model Output",
                lambda _: _post_event_summary(rows, min_confidence) + "## Raw Model Output", md, count=1)
    md_path.write_text(md, encoding="utf-8")
    return True


# -- Prediction finder --------------------------------------------------------

def find_unscored_prediction() -> Path | None:
    """Return the JSON path for the most recent unscored prediction, or None."""
    cutoff = date.today() - timedelta(days=LOOKBACK_DAYS)
    candidates: list[tuple[str, Path]] = []

    for json_path in sorted(PREDICTIONS_DIR.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta       = json.loads(json_path.read_text(encoding="utf-8"))
            event_date = date.fromisoformat(meta.get("date", "1970-01-01"))
        except Exception:
            continue
        if event_date < cutoff or event_date > date.today():
            continue
        md_path = json_path.with_suffix(".md")
        if not md_path.exists():
            continue
        if SCORED_MARKER not in md_path.read_text(encoding="utf-8"):
            candidates.append((meta.get("date", ""), json_path))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


# -- Main ---------------------------------------------------------------------

SUMMARY_PATH = PREDICTIONS_DIR / "SUMMARY.md"


def event_fights(md: str) -> list[dict]:
    """Every scored fight row of an event markdown (YES / NO / PUSH), in card order."""
    out = []
    for line in md.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) < 6 or " vs " not in c[0] or c[-1] not in ("YES", "NO", "PUSH"):
            continue
        red, blue = c[0].split(" vs ", 1)
        odds = re.match(r"([+-]\d+) / ([+-]\d+)", c[4]) if len(c) >= 7 else None
        out.append({"red_name": red, "blue_name": blue, "pick": c[1],
                    "confidence": round(float(c[2].rstrip("%")) / 100, 4),
                    "odds": [int(odds.group(1)), int(odds.group(2))] if odds else None,
                    "result": c[-2], "correct": {"YES": True, "NO": False}.get(c[-1])})
    return out


def _table_fight_row(c: list[str]) -> dict:
    """A scored predictions-table row as the fight-row dict _bet_comparison() takes."""
    red, blue = c[0].split(" vs ", 1)
    odds = re.match(r"([+-]\d+) / ([+-]\d+)", c[4]) if len(c) >= 7 else None
    result = c[-2]
    if c[-1] == "?":
        actual = None
    elif result in _VOID_METHODS:
        actual = {"winner": "", "method": result}
    else:
        actual = {"winner": re.sub(r"\s*\(.*$", "", result), "method": ""}
    conf = float(c[2].rstrip("%")) / 100
    return {"fight_key": c[0], "red_name": red, "blue_name": blue, "pred_winner": c[1],
            "conf": c[2], "conf_val": conf, "is_fifty": c[-1] == "--", "correct": c[-1], "actual": actual,
            "odds_red": int(odds.group(1)) if odds else None,
            "odds_blue": int(odds.group(2)) if odds else None}


def _table_fight_rows(md: str) -> list[dict]:
    """Every row of a scored event's predictions table, as _table_fight_row() dicts, in card order."""
    out = []
    for line in md.splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        # the predictions table (not the P/L table: its 3rd column is odds, not a confidence)
        if (len(c) >= 6 and " vs " in c[0] and re.fullmatch(r"\d+(\.\d+)?%", c[2])
                and c[-1] in ("YES", "NO", "PUSH", "--", "?")):
            out.append(_table_fight_row(c))
    return out


def _event_record(md: str, min_confidence: float) -> dict | None:
    """
    Re-count one scored event from its predictions table: model, high-conf and
    favorite accuracy, and the model-vs-favorite P/L over every fight with odds
    (_bet_comparison) -- recomputed from the table, not read from the summary
    text, so every event is counted the same way whenever it was scored.
    """
    table_rows = _table_fight_rows(md)
    graded = [s for s in table_rows if s["correct"] in ("YES", "NO")]
    if not graded:
        return None
    hc = [s for s in graded if s["conf_val"] >= min_confidence]
    fav = _favorite_baseline(table_rows)
    rec = {"model_ok": sum(s["correct"] == "YES" for s in graded), "n": len(graded),
           "hc_ok": sum(s["correct"] == "YES" for s in hc), "hc_n": len(hc),
           "fav_ok": fav["fav_ok"], "fav_model_ok": fav["model_ok"], "fav_n": fav["n"],
           "against": fav["against"], "against_ok": fav["against_ok"]}
    cmp = _bet_comparison(table_rows, min_confidence)
    rec.update({"pl_n": cmp["n"], "bets": cmp["bets"], "pl": cmp["pl"], "staked": cmp["staked"],
                "fav_pl": cmp["fav_pl"], "fav_staked": cmp["fav_staked"]})
    return rec


def _scored_events(min_confidence: float) -> list[tuple[Path, str, dict]]:
    """(markdown path, event title, _event_record) for every scored event, oldest first."""
    out = []
    for md_path in sorted(PREDICTIONS_DIR.glob("*/*.md")):
        md = md_path.read_text(encoding="utf-8")
        if SCORED_MARKER not in md:
            continue
        rec = _event_record(md, min_confidence)
        if rec is None:
            continue
        out.append((md_path, md.splitlines()[0].lstrip("# ").split(" -- ")[0], rec))
    return out


def summary_totals(min_confidence: float = MIN_CONFIDENCE, events=None) -> dict:
    """The _event_record counts summed over every scored event, plus `events` (their number)."""
    tot = {"events": 0}
    for _, _, rec in _scored_events(min_confidence) if events is None else events:
        tot["events"] += 1
        for k, v in rec.items():
            tot[k] = tot.get(k, 0) + v
    return tot


def write_summary(min_confidence: float = MIN_CONFIDENCE) -> Path:
    """
    Regenerate predictions/SUMMARY.md: one row per scored event plus totals --
    model vs bookmaker favorite on the same fights, high-confidence accuracy,
    and flat-stake P/L. Rebuilt from the scored markdown, so it never drifts.
    """
    pct = lambda a, b: f"{a}/{b} ({a / b:.1%})" if b else "--"
    rows = []
    events = _scored_events(min_confidence)
    tot = summary_totals(min_confidence, events)
    roi = lambda pl, staked: f"{pl / staked:+.1%}" if staked else "--"
    for md_path, title, rec in events:
        rows.append(f"| {md_path.parent.name[:10]} | {title} | {pct(rec['model_ok'], rec['n'])} "
                    f"| {pct(rec['hc_ok'], rec['hc_n'])} | {pct(rec['fav_model_ok'], rec['fav_n'])} "
                    f"| {pct(rec['fav_ok'], rec['fav_n'])} | {rec['against_ok']}/{rec['against']} "
                    f"| {rec['bets']}/{rec['pl_n']} | {rec['pl']:+.2f} | {roi(rec['pl'], rec['staked'])} "
                    f"| {rec['fav_pl']:+.2f} | {roi(rec['fav_pl'], rec['fav_staked'])} "
                    f"| {rec['pl'] - rec['fav_pl']:+.2f} |")
    if not rows:
        return SUMMARY_PATH
    t = tot
    gap = (t["fav_model_ok"] - t["fav_ok"]) / t["fav_n"] if t["fav_n"] else 0.0
    text = "\n".join([
        "# Prediction track record",
        "",
        f"Regenerated by `scripts/score_event.py` after every scored event ({date.today().isoformat()}). "
        "Favorite = the sportsbook favorite on BestFightOdds; the model only adds value where it beats it. "
        f"P/L is EUR 1 flat over every fight with odds: the model bets its >={min_confidence:.0%} picks and "
        "passes on the rest (not betting is one of its decisions, P/L 0), the favorite is backed in every fight. "
        "Draws / no contests are pushes (stake returned).",
        "",
        f"**{len(rows)} events: model {pct(t['model_ok'], t['n'])} | high-confidence (>={min_confidence:.0%}) "
        f"{pct(t['hc_ok'], t['hc_n'])} | on fights with odds, model {pct(t['fav_model_ok'], t['fav_n'])} vs "
        f"favorite {pct(t['fav_ok'], t['fav_n'])} ({gap:+.1%}) | against the favorite: right "
        f"{t['against_ok']}/{t['against']}**",
        "",
        f"**P/L over {t['pl_n']} fights with odds: model {t['pl']:+.2f} EUR ({t['bets']} bets, "
        f"{t['staked']:.0f} staked, ROI {roi(t['pl'], t['staked'])}) | favorite {t['fav_pl']:+.2f} EUR "
        f"({t['fav_staked']:.0f} staked, ROI {roi(t['fav_pl'], t['fav_staked'])}) | model vs favorite "
        f"{t['pl'] - t['fav_pl']:+.2f} EUR**",
        "",
        f"| Date | Event | Model | High-conf (>={min_confidence:.0%}) | Model (fights with odds) | Favorite "
        "| Against favorite (right/picks) | Model bets / fights with odds | Model P/L (EUR) | Model ROI "
        "| Favorite P/L (EUR) | Favorite ROI | Model - favorite (EUR) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        *rows,
        f"| **Total** | | **{pct(t['model_ok'], t['n'])}** | **{pct(t['hc_ok'], t['hc_n'])}** "
        f"| **{pct(t['fav_model_ok'], t['fav_n'])}** | **{pct(t['fav_ok'], t['fav_n'])}** "
        f"| **{t['against_ok']}/{t['against']}** | **{t['bets']}/{t['pl_n']}** | **{t['pl']:+.2f}** "
        f"| **{roi(t['pl'], t['staked'])}** | **{t['fav_pl']:+.2f}** | **{roi(t['fav_pl'], t['fav_staked'])}** "
        f"| **{t['pl'] - t['fav_pl']:+.2f}** |",
        "",
    ])
    SUMMARY_PATH.write_text(text, encoding="utf-8")
    return SUMMARY_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the most recent event prediction.")
    parser.add_argument("--json", default=None, help="Prediction JSON path (default: auto-detect)")
    parser.add_argument(
        "--min-confidence", type=float, default=MIN_CONFIDENCE,
        help=f"Confidence threshold (0-1) for the high-confidence breakout and the picks the model bets; it passes on the rest, and the favorite is backed in every fight with odds (default: {MIN_CONFIDENCE})",
    )
    parser.add_argument(
        "--rescore", action="store_true",
        help="Re-score an already-scored prediction (requires --json): re-fetches results + odds",
    )
    parser.add_argument(
        "--summary-only", action="store_true",
        help="Only regenerate predictions/SUMMARY.md from the already-scored events",
    )
    parser.add_argument(
        "--rewrite-summaries", action="store_true",
        help="Rebuild every scored event's Post-Event Summary from its predictions table (offline), "
             "then predictions/SUMMARY.md",
    )
    args = parser.parse_args()
    if args.rescore and not args.json:
        parser.error("--rescore requires --json")
    if args.rewrite_summaries:
        n = sum(rewrite_summary(p, args.min_confidence) for p in sorted(PREDICTIONS_DIR.glob("*/*.md")))
        print(f"Rewrote {n} event summaries")
    if args.summary_only or args.rewrite_summaries:
        print(f"Wrote {write_summary(args.min_confidence)}")
        _write_feed(args.min_confidence)
        return

    json_path = Path(args.json) if args.json else find_unscored_prediction()
    if json_path is None:
        print("No recent unscored predictions found. Nothing to do.")
        sys.exit(0)

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    log.info("Scoring: %s  (%s)", meta["event"], meta["date"])
    print(f"\nEvent:     {meta['event']}  ({meta['date']})")

    event_date = date.fromisoformat(meta.get("date", "1970-01-01"))
    if event_date > date.today():
        print(f"[ERROR] Event date {event_date} is in the future -- nothing to score yet.")
        sys.exit(1)

    event_url = meta.get("event_url")
    if not event_url:
        print(f"[ERROR] No event_url in {json_path}. Re-generate predictions with an updated predict_event.py.")
        sys.exit(1)

    print("Scraping results from UFCStats...")
    results = scrape_results(event_url)
    if not results:
        print("[WARN] No results found -- event may not have happened yet or UFCStats is not updated.")
        sys.exit(0)
    print(f"Found {len(results)} fight result(s).")

    predictions  = meta["fights"]
    fighter_pairs = [(p["red_name"], p["blue_name"]) for p in predictions]

    print("Fetching odds from BFO...")
    odds_map = scrape_bfo_odds(meta["event"], event_date, fighter_pairs)

    md_path = json_path.with_suffix(".md")
    acc_str = score_markdown(md_path, predictions, results, odds_map,
                             min_confidence=args.min_confidence, rescore=args.rescore)

    print(f"\nScored:    {md_path}")
    print(f"Accuracy:  {acc_str}")
    print(f"Summary:   {write_summary(args.min_confidence)}")
    _write_feed(args.min_confidence)


def _write_feed(min_confidence: float) -> None:
    """Refresh predictions/feed.json's track record (read by match-analyzer); never fails the run."""
    try:
        from scripts.build_feed import write_feed
        print(f"Feed:      {write_feed(min_confidence)}")
    except Exception as e:  # noqa: BLE001 -- the scoring itself is already written
        log.warning("feed.json not updated: %s", e)


if __name__ == "__main__":
    main()
