"""Re-plot the turbidity/low-light curves from the saved results JSON with shorter
in-figure titles (no model re-run needed)."""
import json, plot
r = json.load(open("outputs/results_failure.json"))
STR = r["strengths"]
COLOR = {"baseline": 1, "+dehaze": 2, "+wb+clahe": 3}

uw = r["underwater"]
plot.line_chart([{"x": STR, "y": uw[v]["delta1"]["mean"], "label": v, "color": COLOR[v]} for v in uw],
                "turbidity strength s", "delta<1.25 (higher=better)", "turbidity robustness",
                "outputs/curve_underwater_delta1.png")

ll = r["lowlight"]
plot.line_chart([{"x": STR, "y": ll[v]["delta1"]["mean"], "label": v, "color": COLOR[v]} for v in ll],
                "low-light strength s", "delta<1.25 (higher=better)", "low-light robustness",
                "outputs/curve_lowlight_delta1.png")
print("re-plotted underwater + lowlight with short titles")
