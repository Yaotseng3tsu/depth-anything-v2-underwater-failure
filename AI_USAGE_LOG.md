# Generative-AI Usage Log

**Tool used:** Claude Code (Anthropic, Opus 4.8), run locally as a coding/analysis assistant.

## Main purposes
1. **Planning** — turning the assignment requirements into a step-by-step plan and mapping
   them to the required report items.
2. **Paper selection support** — confirming Depth Anything V2 (NeurIPS 2024) eligibility
   (venue, 5-year window, public code/license) via web lookup.
3. **Coding** — drafting the experiment scripts (`da2`, `degrade`, `metrics`, `preprocess`,
   `temporal_improve`, `run_failures`, `plot`, `extract_frames`) and the PIL-based plotting
   used because matplotlib's compiled DLL was blocked by the machine's application-control
   policy.
4. **Debugging** — diagnosing an unstable AbsRel metric (disparity→depth inversion blow-up)
   and a non-identity `s=0` degradation; both were fixed.
5. **Report drafting** — drafting LaTeX prose for the RSJ template, later edited by the author.

6. **Methodology hardening** — after a reviewer-style objection that the degradation's
   depth map `D` was taken from the network's own prediction `f(B)` (circular), the
   degradation was redesigned to use a network-independent depth, with a control
   (`compare_depthsource.py`) confirming the failure holds for any `D`. The improvement was
   then moved from photometric enhancement (which was shown not to help) to a blind
   physics-informed fusion (`physics_fusion.py`).

## Parts the author revised / judged personally
- **Experimental design decisions**: choice of target paper and its link to my own ROV
  research; deciding to use my own BlueROV2 footage (no copyright issue); accepting the
  no-ground-truth consistency protocol.
- **Interpreting results**: confirming the failure mechanisms (backscatter veil misread as
  depth; low-light cliff) against the actual footage; deciding that the honest negative
  result (WB+CLAHE harms depth) should be kept and reported.
- **Improvement scope**: choosing dehazing (targets the observed failure) and temporal
  smoothing over the initially-planned WB+CLAHE after seeing it did not help.
- **All numbers and figures** were regenerated from my own data and checked before use.
- Final wording, claims, and limitations in the report are my own responsibility; AI-drafted
  text was reviewed and edited rather than copied verbatim.
