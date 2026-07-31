# Generative-AI Usage Log

Generative AI is permitted for this assignment. As required, this log records the
**tools used**, the **main purposes**, and the **parts I revised or decided myself**.
No AI-generated text was copied verbatim, and every number and figure was reproduced
from my own data.

## 1. Tools used
- **Claude Code** (Anthropic, Claude Opus 4.8), an in-terminal coding/analysis assistant.

## 2. Main purposes
- **Planning**: turning the assignment into a step-by-step plan mapped to the required
  report items.
- **Literature check**: confirming the target paper's eligibility (venue, 5-year window,
  public code/licence) and verifying every reference (venue, year, authors) by web lookup.
- **Coding**: drafting the analysis scripts, i.e. model inference (`da2`), degradations
  (`degrade`), metrics (`metrics`), preprocessing/dehazing (`preprocess`), physics fusion
  (`physics_fusion`), temporal analysis (`temporal_tradeoff`), the driver (`run_failures`),
  and matplotlib-free plotting (`plot`, used because the machine's application-control policy
  blocked matplotlib's DLL).
- **Debugging**: diagnosing an unstable metric (a disparity-to-depth inversion) and a
  non-identity `s=0` degradation; both were fixed.
- **Writing**: drafting LaTeX prose for the RSJ template, which I then rewrote and edited.

## 3. Parts I decided or did myself
- **Paper and framing**: chose Depth Anything V2 and tied it to my own ROV research.
- **Data**: used my own BlueROV2 footage, so there is no copyright issue.
- **Protocol**: designed the ground-truth-free evaluation. When I realised the synthetic
  corruption was built from the network's own output (circular), I required the
  non-circular redesign and the depth-source control that checks it.
- **Interpretation**: worked out the failure mechanisms myself (haze read as depth, the
  low-light cliff, the phantom-reflection effect) against the actual footage.
- **Improvement choice**: kept the honest negative result that image enhancement does not
  help, and moved to physics-informed fusion; designed the temporal flicker/lag trade-off
  against box and median baselines.
- **Verification**: regenerated and checked all numbers and figures from my own data.
- **Writing**: reviewed and substantially edited all AI-drafted text (including cutting an
  over-templated writing style); the final claims and limitations are my responsibility.

## 4. Compliance note
This work is not "only running code": it adds the required failure analysis, an
improvement, a before/after comparison, and my own interpretation. I understand the method
and the code I ran, and no text was copied verbatim.
