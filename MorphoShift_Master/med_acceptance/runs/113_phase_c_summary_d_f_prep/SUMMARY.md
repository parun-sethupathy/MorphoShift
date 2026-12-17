# Run 113 summary: Phase C closed, Phase D and F prepared (6 December 2026)

Nothing here scored, fitted or opened SYKE 2022, the DAPlankton folders or the Med reserve. Files: `PHASE_C_SUMMARY.md`, `PROTOCOL_D_SYKE2022.md`, `PROTOCOL_D_DAPLANKTON.md`, `PHASE_F_PLAN.md`.

**Where Phase C ended.** LIB-R4 v2 missed every target and scored below the image-only head on all four evaluation sets (WHOI22 -0.045, ZooLake -0.093, ZooLake2.0 -0.170, ZooLake2 OOD -0.121, WHOI 2014 daily F1 -0.135; all intervals exclude zero). The W5 kill rule holds. LIB-R4 v2 is better calibrated on three of five tests and the estimates always beat LIB-D, but v2 and LIB-R4 are practically the same model.

**Decisions for you**
1. **Claim.** Accept the narrowed wording ("first glass-box IFCB classifier with cross-site evidence", with the loss against image-only stated), or ask for a different positioning of the paper.
2. **Order of D and F** (`PHASE_F_PLAN.md` section 5). Recommended: fix the F protocol now, develop F in a fixed window (about 3 weeks), then score v2 and the F model together on SYKE 2022 in one pass. Alternatives: run D now on frozen v2, or drop D on v2.
3. **Phase F scope.** Which options to include (F2 augmentation first; F1 last-stage fine-tuning optional; F3 synthetic images not recommended), and whether to accept the Phase C sets as secondary non-selection confirmations (needs a roadmap amendment).
4. **Member-list checks.** Approve listing (names and counts only, no decoding) of SYKE 2022 and of the DAPlankton FlowCam reserve, so the two amendments can be written. Both drafts list the open items.
5. **DAPlankton design.** Design 2 (refit heads on the DA source, score FlowCam once) is recommended; Design 1 (zero-shot mapping) only if at least five labels map. The roadmap has no target for DAPlankton, so confirm that it is reported without pass or fail.
6. **SYKE 2022 "match" rule.** A non-inferiority margin against image-only (for example 1.0 point) or an interval that includes zero.
7. **WHOI22 label.** If you can open the Wiley supplement page in your browser, check which file is described as training (sup-0003 is assumed; the swap gives the same result, so this is a wording point only).
8. **Fresh Med days.** Whether an audit of unused Med station-days is wanted as an alternative held-out set.
