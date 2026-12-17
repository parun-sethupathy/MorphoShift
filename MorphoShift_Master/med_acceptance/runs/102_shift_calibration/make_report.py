"""Writes REPORT.md of run 102 from metrics.json (all numbers come from that file)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = json.loads((HERE / "metrics.json").read_text())
SITE = {"syke": "SYKE Utö 2021 (run 099)", "whoi": "WHOI 2014 (run 100)"}
COND = {"raw": "raw", "calibrated": "calibrated", "cal_em_site": "cal + EM per site (primary)",
        "cal_em_bin": "cal + EM per bin", "ORACLE_cal_em_present": "ORACLE: cal + EM, present classes only"}
MODELS = ("LIB_R4", "LIB_R0", "REF044", "IMG090", "IMG092")


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def cell(res, key, digits):
    v = f"{res[key]:.{digits}f}"
    if key + "_diff" in res:
        d = res[key + "_diff"]
        v += f" ({d['diff']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}])"
    return v


k = M["kill_rule"]
p = []
p.append("""# Run 102: source-fitted calibration and EM prior re-estimation at two outside sites

Exploratory diagnostic on frozen models. Rules were fixed in `AMENDMENT.md` before any score. Calibration maps were fitted on
Med development data with Med labels only. Outside-site labels were used only for scoring, except in the ORACLE rows, which
use the list of classes present at the site. The amendment calls them an upper bound; read them as a label-informed
sensitivity, not a method and not a bound, since at SYKE LIB-R4 is worse than raw on ECE and macro-F1 with them. The spent
reserved test, the sealed reserve and SYKE 2022 were not read. Gate: recomputed argmax and predictions equal the saved run 099 and run 100 predictions for
100% of rows, all 5 models, both sites.""")

verdict = "PASSES" if k["W3_calibration_passes"] else "FAILS (kill rule triggered)"
p.append(f"## Verdict: W3 calibration {verdict}\n\n" + table(
    ["site", "LIB-R4 ECE change, cal + EM per site vs raw [95% bin-clustered]", "calibration only (secondary)"],
    [[SITE[s], f"{k['per_site'][s]['diff']:+.4f} [{k['per_site'][s]['lo']:+.4f}, {k['per_site'][s]['hi']:+.4f}]",
      f"{k['secondary_calibration_only'][s]['diff']:+.4f} [{k['secondary_calibration_only'][s]['lo']:+.4f}, {k['secondary_calibration_only'][s]['hi']:+.4f}]"]
     for s in SITE]))
p.append("Positive means worse. For LIB-R4 the pipeline raises ECE at both sites, and calibration alone also raises it.")

p.append("## Calibration fitted on Med development (day-grouped 5-fold NLL)\n\n" + table(
    ["model", "raw NLL", "TS", "BCTS", "VS", "chosen", "dev ECE raw → cal (in sample)", "dev decisions changed"],
    [[m, c["raw_nll"], c["oof_nll"]["TS"], c["oof_nll"]["BCTS"], c["oof_nll"]["VS"], c["chosen"],
      f"{c['dev_in_sample']['ece_raw']} → {c['dev_in_sample']['ece_cal']}", f"{c['dev_in_sample']['argmax_changed_pct']}%"]
     for m, c in M["calibration"].items()]))
p.append("On the source data the maps work as intended: NLL and ECE fall. The three morphometric-head models choose BCTS, "
         "whose per-class bias also changes some decisions; the two image models choose temperature scaling.")

for s, name in SITE.items():
    so = M["sites"][s]
    p.append(f"## {name}: {so['n']:,} crops, {so['bins']} bins\n\nTrue class shares (scoring only): " +
             ", ".join(f"{c} {100 * v:.1f}%" for c, v in so["true_prior_for_scoring_only"].items()) + ".")
    p.append("### Primary metric and calibration scores\n\nValue (change from raw [95% bin-clustered, 2,000 draws]).\n\n" + table(
        ["model", "condition", "ECE-15", "NLL", "Brier"],
        [[m, COND[c], cell(so["models"][m][c], "ece_15", 4), cell(so["models"][m][c], "nll", 3), cell(so["models"][m][c], "brier", 4)]
         for m in MODELS for c in COND]))
    p.append("### Classification and abundance (percentage points)\n\n" + table(
        ["model", "condition", "macro-F1", "accuracy", "balanced accuracy", "Bray-Curtis (posterior)", "Bray-Curtis (count)",
         "decisions changed"],
        [[m, COND[c], cell(so["models"][m][c], "macro_f1", 2), cell(so["models"][m][c], "accuracy", 2),
          cell(so["models"][m][c], "balanced_accuracy", 2), cell(so["models"][m][c], "bray_curtis_prob", 2),
          cell(so["models"][m][c], "bray_curtis_cc", 2),
          "–" if c == "raw" else f"{so['models'][m]['argmax_changed_pct_vs_raw'][c]}%"]
         for m in MODELS for c in COND]))
    rows = []
    for m in MODELS:
        d = so["models"][m]["label_shift_diagnostic"]
        top = list(d["em_prior"].items())[0]
        rows.append([m, d["tv_bbse_vs_em"], d["nnls_residual_l1"], "plausible" if d["label_shift_plausible"] else "implausible",
                     f"{top[0]} {100 * top[1]:.0f}%", d["tv_dev_prior_vs_true_prior_scoring_only"],
                     d["tv_em_prior_vs_true_prior_scoring_only"], f"{d['em_iterations_site']} / {d['em_iterations_bin_max']}"])
    p.append("### Label-shift diagnostic before EM\n\n" + table(
        ["model", "TV(BBSE, EM)", "NNLS residual", "flag", "largest EM class", "TV(dev prior, true)*", "TV(EM prior, true)*",
         "EM iterations site / bin max"], rows) + "\n\n\\* uses target labels, for scoring only.")
    prior_rows = []
    for m in MODELS:
        d = so["models"][m]["label_shift_diagnostic"]
        q, b, e = d["predicted_prior_q"], d["bbse_prior"], d["em_prior"]
        for c in M["classes"]:
            if max(q[c], b[c], e[c]) >= .01:
                prior_rows.append([m, c, q[c], b[c], e[c], so["true_prior_for_scoring_only"].get(c, 0)])
    p.append("### Predicted (q), BBSE and EM class priors\n\nClasses reaching 1% in q, BBSE or EM; all 15 are in `metrics.json`.\n\n"
             + table(["model", "class", "q", "BBSE", "EM", "true (scoring only)"], prior_rows))

w = M["sites"]["whoi"]["models"]["LIB_R4"]
sy = M["sites"]["syke"]["models"]["LIB_R4"]
dw, ds = w["label_shift_diagnostic"], sy["label_shift_diagnostic"]
absent = [c for c in dw["em_prior"] if c not in M["sites"]["whoi"]["true_prior_for_scoring_only"]]
p.append(f"""## Reading

- **EM per site does not rescue calibration.** For LIB-R4 it worsens ECE at both sites, macro-F1 falls at WHOI
  ({w['raw']['macro_f1']:.1f} → {w['cal_em_site']['macro_f1']:.1f}) and abundance error rises at both sites
  (SYKE {sy['raw']['bray_curtis_prob']:.1f} → {sy['cal_em_site']['bray_curtis_prob']:.1f}, WHOI
  {w['raw']['bray_curtis_prob']:.1f} → {w['cal_em_site']['bray_curtis_prob']:.1f}).
- **At WHOI the label-shift assumption does not hold.** The class mix does differ from development, but that is not the
  only change. LIB-R4 puts {100 * dw['em_prior'][absent[0]]:.0f}% of the estimated prior on
  {absent[0]}, which has no scored crops there. EM reinforces that confusion. The estimated prior ends further from the
  truth (TV {dw['tv_em_prior_vs_true_prior_scoring_only']}) than the development prior
  ({dw['tv_dev_prior_vs_true_prior_scoring_only']}).
- **The BBSE guard did not catch it.** It flags label shift as plausible for LIB-R4 at both sites. BBSE and EM start from the
  same shifted probabilities, so their agreement does not show that the label-shift assumption holds. The flag should not be
  used as a safety check here.
- **SYKE:** the EM prior is closer to the truth than the development prior (TV {ds['tv_em_prior_vs_true_prior_scoring_only']}
  against {ds['tv_dev_prior_vs_true_prior_scoring_only']}), yet ECE and abundance error are still worse than raw.
- **Per-bin EM** is better than per-site EM on macro-F1 for all five models at both sites, but for LIB-R4 it does not lower ECE at either
  site. It is secondary, and some WHOI bins stop at the 1,000-iteration cap for some models.
- **Image models:** temperature scaling alone lowers their ECE at both sites without changing decisions. Their ECE stays
  high. This is descriptive and does not change the LIB-R4 verdict.
- **ORACLE (label-informed sensitivity):** restricting to the classes present improves WHOI strongly (LIB-R4 ECE {w['raw']['ece_15']:.3f} →
  {w['ORACLE_cal_em_present']['ece_15']:.3f}, accuracy {w['raw']['accuracy']:.1f} → {w['ORACLE_cal_em_present']['accuracy']:.1f}),
  so much of the WHOI error goes to classes that are not there. At SYKE it is worse than raw for LIB-R4 on ECE
  ({sy['raw']['ece_15']:.3f} → {sy['ORACLE_cal_em_present']['ece_15']:.3f}) and macro-F1 ({sy['raw']['macro_f1']:.1f} → {sy['ORACLE_cal_em_present']['macro_f1']:.1f}). It needs knowledge a new site would have
  to supply from a local class list, and this run does not test that.

## Limits

- Two sites, one source development set of 13 days, selected maps with one grouped CV. Exploratory.
- Intervals cover bin sampling only, not the choice of site or the fitted maps.

## Deviations

- Library values were recomputed on 5 December after the 4 December out-of-memory stop. The partly finished WHOI work had not
  been written to disk, so both sites were computed from the start, with 3 workers instead of 6, one BLAS thread each, and
  each chunk saved. The run's own `libworker.py` was used unchanged, with 0 failures, and the 100% prediction gate passed.

- `run.py` was rerun on 5 December with one output change: q, BBSE and EM priors are saved for all 15 classes instead of
  the largest 8. The scores are unchanged.

## Files

`AMENDMENT.md`, `run.py`, `libcache.py`, `make_report.py`, `metrics.json`, `run_log.txt`, `work/`.""")

(HERE / "REPORT.md").write_text("\n\n".join(p) + "\n", encoding="utf-8")
print("REPORT.md written")
