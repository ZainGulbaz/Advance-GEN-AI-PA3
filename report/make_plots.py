"""Scaling plots for REPORT.pdf, built from outputs/*.json and per_problem.jsonl."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e1"

curve = json.load(open("outputs/sc_scaling_curve.json"))
summary = {r["Method"]: r for r in json.load(open("outputs/results_summary.json"))}
recs = [json.loads(l) for l in open("outputs/per_problem.jsonl")]
n_prob = len(recs)

sc_n = [r["N"] for r in curve]
sc_acc = [r["Accuracy (%)"] for r in curve]
sc_tok = [r["Avg Gen Tokens / Problem"] for r in curve]

greedy = summary["Greedy (N=1)"]
prm_rows = [("min", "PRM Best-of-5 (min)", "o"),
            ("product", "PRM Best-of-5 (product)", "s"),
            ("step_penalty λ=2", "PRM Best-of-5 (step_penalty, lambda=2.0)", "D")]
prm_calls = summary["PRM Best-of-5 (min)"]["Total LLM Calls"] / n_prob
prm_tok = summary["PRM Best-of-5 (min)"]["Avg Gen Tokens / Problem"] + summary["PRM Best-of-5 (min)"]["Avg Judge Tokens / Problem"]


def style(ax, xlabel):
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel("Accuracy (%)", color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_ylim(50, 86)


def draw(ax, xs_sc, x_greedy, x_prm, xlabel, prm_label_dx, offsets):
    ax.plot(xs_sc, sc_acc, color=BLUE, linewidth=2, marker="o", markersize=4,
            markeredgecolor="white", markeredgewidth=1, label="Self-Consistency (N=1..15)", zorder=3)
    ax.scatter([x_greedy], [greedy["Accuracy (%)"]], color=GRAY, s=45, marker="^",
               edgecolors="white", linewidths=1.5, label="Greedy", zorder=4)
    # min and product both land on 64%, so nudge them apart horizontally
    for (name, key, mk), off in zip(prm_rows, offsets):
        acc = summary[key]["Accuracy (%)"]
        ax.scatter([off(x_prm)], [acc], color=ORANGE, s=50, marker=mk, edgecolors="white",
                   linewidths=1.5, label=f"PRM BoN-5 ({name})", zorder=4)
    ax.annotate("SC@5 66%", (xs_sc[4], sc_acc[4]), xytext=(6, -12), textcoords="offset points", fontsize=7.5, color=INK)
    ax.annotate("SC@15 82%", (xs_sc[-1], sc_acc[-1]), xytext=(-52, 6), textcoords="offset points", fontsize=7.5, color=INK)
    ax.annotate("PRM 64–66%", (x_prm, 66), xytext=(prm_label_dx, 8), textcoords="offset points", fontsize=7.5, color=INK)
    style(ax, xlabel)
    ax.legend(fontsize=7, frameon=False, loc="upper left")


fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=200)
draw(ax, sc_n, 1, prm_calls, "Total LLM calls per problem (generation + judge)", -20,
     [lambda x: x * 0.95, lambda x: x * 1.05, lambda x: x])
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 15, 30])
ax.set_xticklabels(["1", "2", "5", "10", "15", "30"])
fig.tight_layout()
fig.savefig("report/fig_acc_vs_calls.png")

fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=200)
draw(ax, sc_tok, greedy["Avg Gen Tokens / Problem"], prm_tok,
     "Total output tokens per problem (generated + judge)", -20,
     [lambda x: x - 30, lambda x: x + 30, lambda x: x])
ax.axvline(10 * greedy["Avg Gen Tokens / Problem"], color=GRAY, linewidth=1, linestyle="--", zorder=1)
ax.annotate("10× greedy budget", (10 * greedy["Avg Gen Tokens / Problem"], 52), xytext=(4, 0),
            textcoords="offset points", fontsize=7.5, color=MUTED)
fig.tight_layout()
fig.savefig("report/fig_acc_vs_tokens.png")
print("calls/problem PRM", prm_calls, "tokens/problem PRM", prm_tok)
