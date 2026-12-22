"""Draw every figure of the report from the raw results in ../results.

    python report/make_figures.py        ->  report/latex/figures/*.pdf

Needs matplotlib and numpy. PyMuPDF is used only by fig_predictor, which reads the
held-out points back from the vector figure the notebook exported (they were not
saved as a CSV).
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "latex", "figures")
os.makedirs(OUT, exist_ok=True)

BLUE, LBLUE, MBLUE = "#4F7FD0", "#B4CBF0", "#8FB0DF"
ORANGE, LORANGE = "#E57F50", "#F4A582"
GREEN, LGREEN = "#3FA98A", "#A9DDCB"
PURPLE, GOLD, GREY, INK = "#A594DB", "#E0AE34", "#98A0AC", "#2A2F3A"
COL, FULL = 3.45, 7.1          # IEEE column and text widths (inches)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.titlesize": 7.8, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#B8BEC8",
    "axes.linewidth": .7, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "grid.color": "#E6E9EE", "grid.linewidth": .6, "axes.axisbelow": True, "pdf.fonttype": 42,
    "mathtext.fontset": "dejavusans"})
SETTINGS = [("Philly, 32-GPU", "Philly, 32"), ("Venus, 32-GPU", "Venus, 32"),
            ("Philly, 128-GPU sim", "Philly, 128"), ("Venus, 128-GPU sim", "Venus, 128")]


def rows(name):
    with open(os.path.join(RES, "tables", name + ".csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pm(s):
    """'-9.8 % ± 9.5' -> (-9.8, 9.5)"""
    a, b = s.replace("%", "").split("±")
    return float(a), float(b)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


def fig_example():
    fig, ax = plt.subplots(figsize=(COL, 1.45))
    for y, t0, w, c, s in [(3.1, 0, 60, LBLUE, "A ends 60 s"), (2.4, 60, 20, LGREEN, "B ends 80 s"),
                           (1.1, 0, 70, LBLUE, "A ends 70 s"), (.4, 0, 30, LGREEN, "B ends 30 s")]:
        ax.barh(y, w, left=t0, height=.58, color=c)
        ax.text(t0 + w / 2, y, s, ha="center", va="center", fontsize=6.8, fontweight="bold")
    for x, a, b in [(70, 2.72, 3.75), (50, 1.42, 1.75)]:
        ax.plot([x, x], [a, b], color=ORANGE, lw=1.1, ls=(0, (2, 1.5)))
        ax.text(x + 1, b - .02, f"mean {x} s", color=ORANGE, fontsize=6.8, fontweight="bold", va="center")
    ax.axhline(2.0, color="#E6E9EE", lw=.8)
    ax.set_yticks([2.75, .75], ["Wait", "Share"], fontweight="bold"); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 88); ax.set_ylim(0, 4); ax.set_xlabel("Seconds from the decision"); ax.spines["left"].set_visible(False)
    save(fig, "example")


def fig_workflow():
    fig, ax = plt.subplots(figsize=(FULL, 2.15)); ax.set_xlim(0, 100); ax.set_ylim(0, 31); ax.axis("off")

    def box(x, y, w, h, title, lines, c, fc, head=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.8", fc=fc, ec=c, lw=.9))
        yy = y + h - 1.9
        if head: ax.text(x + 1.5, yy, head, fontsize=6.2, color=c, fontweight="bold", va="center"); yy -= 2.5
        ax.text(x + 1.5, yy, title, fontsize=7.6, fontweight="bold", va="center"); yy -= 2.6
        for l in lines: ax.text(x + 1.5, yy, l, fontsize=6.7, color="#4A5160", va="center"); yy -= 2.25

    def arrow(a, b, c=GREY):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=c, lw=.9, shrinkA=0, shrinkB=0, mutation_scale=7))
    for x, t in [(0, "INPUTS"), (26, "SIMULATION"), (55, "THREE STUDIES"), (84, "OUTPUT")]:
        ax.text(x, 30, t, fontsize=6.6, color=GREY, fontweight="bold")
    box(0, 15.5, 21, 12.5, "GPU profiles", ["Tesla T4, 14 models", "224 pair runs", "Time slicing and MPS"], ORANGE, "#FDEFE8")
    box(0, 1, 21, 12.5, "Job traces", ["Microsoft Philly", "Helios Venus", "Arrivals and durations"], GREEN, "#E7F6F1")
    box(26, 15.5, 24, 12.5, "Event-driven simulator", ["32 or 128 GPUs", "Same jobs and seeds", "under every policy"], BLUE, "#EAF1FC")
    box(26, 1, 24, 12.5, "Reference policies", ["FIFO, SJF, SSF, Tiresias,", "Pollux, Lucid, first-fit", "sharing and Castor"], GREY, "#F6F7FA")
    for y, h, t, l, c, f in [(19.5, "STUDY 1", "Prediction", "Perturb slowdown estimates", BLUE, "#EAF1FC"),
                             (10.25, "STUDY 2", "Aging", "Priority and reservation", PURPLE, "#F1EDFB"),
                             (1, "STUDY 3", "Selective sharing", "Margin and queue penalty", GREEN, "#E7F6F1")]:
        box(55, y, 24, 8.5, t, [l], c, f, h); arrow((79, y + 4.2), (84, 14.5 + (y - 10.25) * .25))
        arrow((50, 21.7), (55, y + 4.2))
    box(84, 6, 16, 17, "Paired runs", ["Mean JCT", "Queue delay", "Shared starts", "95% intervals"], GREY, "#F6F7FA")
    arrow((21, 21.7), (26, 21.7)); arrow((21, 9), (26, 18.5)); arrow((38, 13.5), (38, 15.5))
    save(fig, "workflow")


def fig_fit():
    solo, fit = rows("table_profile_solo_runs"), {r["model"]: r for r in rows("table_profile_fit_vs_assumed")}
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.45))
    for ax, m, t in zip(axs, ["BERT", "ImageNet_ResNet50"], ["BERT", "ResNet50 (ImageNet)"]):
        x = np.array([float(r["batch"]) for r in solo if r["model"] == m]); y = np.array([float(r["iter_s"]) * 1e3 for r in solo if r["model"] == m])
        k = np.polyfit(x, y, 1); g = np.linspace(0, x.max() * 1.05, 20)
        ax.plot(g, np.polyval(k, g), color=BLUE, lw=1.2); ax.scatter(x, y, s=13, color=ORANGE, zorder=3)
        ax.text(.05, .93, f"$R^2$ = {float(fit[m]['R2 of linear fit']):.4f}", transform=ax.transAxes, va="top", fontsize=6.8)
        ax.set_title(t); ax.set_xlabel("Batch size"); ax.grid(axis="y"); ax.set_xlim(0); ax.set_ylim(0)
    axs[0].set_ylabel("Iteration time (ms)"); fig.tight_layout(w_pad=1); save(fig, "fit")


def fig_predictor():
    import pymupdf
    p = pymupdf.open(os.path.join(RES, "figures", "figP2_ir_prediction_scatter.pdf"))[0]
    pts, tx, ty = [], [], []
    for d in p.get_drawings():
        r, f = d["rect"], d.get("fill")
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if cx > 300 or f is None: continue
        if abs(r.width - 3.7) < .2 and abs(r.height - 3.7) < .2: pts.append((cx, cy))
        elif sum(f) == 0 and r.width < .1 and 3 < r.height < 4: tx.append(cx)
        elif sum(f) == 0 and r.height < .1 and 3 < r.width < 4: ty.append(cy)
    tx, ty = sorted(tx), sorted(ty, reverse=True)
    kx, ky = np.polyfit(tx, np.arange(1, len(tx) + 1), 1), np.polyfit(ty, np.arange(1, len(ty) + 1), 1)
    X = np.polyval(kx, [a for a, _ in pts]); Y = np.polyval(ky, [b for _, b in pts])
    print(f"predictor: {len(pts)} held-out points, RMSE {np.sqrt(np.mean((X - Y) ** 2)):.3f} (table: 0.531 / 0.442 for the two jobs)")
    fig, ax = plt.subplots(figsize=(COL * .72, 2.05)); L = (.8, 6)
    ax.fill_between(L, L, 6, color="#EEF4FD"); ax.fill_between(L, .8, L, color="#FDF3EC"); ax.plot(L, L, color=INK, lw=.9, ls="--")
    up = Y >= X
    ax.scatter(X[up], Y[up], s=13, color=BLUE, edgecolor="w", lw=.3, zorder=3); ax.scatter(X[~up], Y[~up], s=13, color=ORANGE, edgecolor="w", lw=.3, zorder=3)
    ax.text(1, 5.6, "Overestimated", color=BLUE, fontweight="bold", fontsize=7); ax.text(5.85, 1.05, "Underestimated", color=ORANGE, fontweight="bold", fontsize=7, ha="right")
    ax.set_xlim(L); ax.set_ylim(L); ax.set_xlabel(r"Measured slowdown $\xi$"); ax.set_ylabel(r"Predicted slowdown $\hat{\xi}$"); save(fig, "predictor")


def fig_mps():
    r = rows("table_mps_vs_time_slicing_sanity"); t = np.array([float(q["xi_time_slicing"]) for q in r]); m = np.array([float(q["xi_mps"]) for q in r])
    print(f"mps: {len(r)} rows, MPS worse in {100 * np.mean(m > t):.0f}%, median ratio {np.median(m / t):.2f}")
    fig, ax = plt.subplots(figsize=(COL, 1.95)); w = m > t
    ax.plot([1, 3], [1, 3], color=INK, lw=.9, ls="--"); ax.text(2.72, 2.42, "equal", fontsize=6.8, rotation=9)
    ax.scatter(t[w], m[w], s=12, color=ORANGE, edgecolor="w", lw=.3, label=f"MPS slower ({w.sum()})"); ax.scatter(t[~w], m[~w], s=12, color=BLUE, edgecolor="w", lw=.3, label=f"MPS faster ({(~w).sum()})")
    ax.axhline(1.5, color=GREEN, lw=.9); ax.text(3.0, 1.42, "break-even 1.5", color=GREEN, fontsize=6.8, ha="right", va="top", fontweight="bold")
    ax.set_xlim(1, 3.02); ax.set_ylim(.8, 7.5); ax.set_xlabel(r"Mean pair slowdown, time slicing"); ax.set_ylabel(r"Mean pair slowdown, MPS"); ax.grid(axis="y")
    ax.legend(loc="upper left", handletextpad=.1, borderaxespad=.1); save(fig, "mps")


def fig_jct128():
    fig, ax = plt.subplots(figsize=(COL, 1.75)); y = 5
    for t, f in [("Philly", "table05_sim_philly_large_small"), ("Venus", "table06_sim_venus_large_small")]:
        d = {r["Policy"]: r for r in rows(f)}
        ax.text(-1.55, y - .5, t, fontweight="bold", va="center", ha="right", fontsize=7.8)
        for p, c in [("SJF", MBLUE), ("Castor", LORANGE)]:
            j, q = float(d[p]["JCT all (h)"]), float(d[p]["Queue all (h)"])
            ax.barh(y, q, color=LBLUE, height=.72); ax.barh(y, j - q, left=q, color=c, height=.72)
            for x, v in [(q / 2, q), (q + (j - q) / 2, j - q)]: ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=6.8)
            ax.text(j + .1, y, f"{j:.2f}", va="center", fontweight="bold", fontsize=7); ax.text(-.12, y, p, ha="right", va="center"); y -= 1
        y -= .7
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(0, 7.4); ax.set_xlabel("Mean JCT (hours)"); ax.grid(axis="x")
    h = [Rectangle((0, 0), 1, 1, color=c) for c in (LBLUE, MBLUE, LORANGE)]
    ax.legend(h, ["Queue", "Execution (SJF)", "Execution (Castor)"], ncols=3, loc="lower center", bbox_to_anchor=(.42, .98), handlelength=1, columnspacing=1); save(fig, "jct128")


def fig_paper():
    d32 = rows("table04_physical_makespan_jct"); S = []
    for w in ("Philly", "Venus"):
        S.append((f"{w}, 32 GPUs", {r["Policy"]: (float(r["Average JCT (s)"]), float(r["Paper avg JCT (s)"])) for r in d32 if r["Workload"] == w}))
    for w, f in [("Philly", "table05_sim_philly_large_small"), ("Venus", "table06_sim_venus_large_small")]:
        S.append((f"{w}, 128 GPUs", {r["Policy"]: (float(r["JCT all (h)"]), float(r["Paper JCT all"])) for r in rows(f)}))
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 1.75), sharey=True)
    for ax, (t, d) in zip(axs, S):
        P = [p for p in ("Tiresias", "Pollux", "Lucid", "Castor") if p in d]; x = np.arange(len(P)); s = d["SJF"]
        for k, (off, c, l) in enumerate([(.2, BLUE, "Our simulator"), (-.2, "#C3C9D3", "Castor paper")]):
            v = [d[p][k] / s[k] for p in P]; ax.bar(x + off, v, .38, color=c, label=l)
            for a, b in zip(x + off, v): ax.text(a, b + .02, f"{b:.2f}", ha="center", fontsize=6, zorder=4, bbox=dict(fc="w", ec="none", pad=.3))
        ax.axhline(1, color=INK, lw=.8, ls="--"); ax.set_xticks(x, P); ax.set_title(t); ax.set_ylim(0, 1.55); ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("Mean JCT relative to SJF")
    h, l = axs[0].get_legend_handles_labels(); fig.tight_layout(w_pad=.6)
    fig.legend(h[::-1], l[::-1], ncols=2, loc="lower center", bbox_to_anchor=(.5, .97)); save(fig, "paper")


def forest(ax, series, off, lab):
    for k in (0, 2): ax.axhspan(3 - k - .5, 3 - k + .5, color="#F5F7FB")
    ax.axvline(0, color=INK, lw=.9)
    for (n, c, mk, v), o in zip(series, off):
        for i, (m, ci) in enumerate(v): ax.errorbar(m, 3 - i + o, xerr=ci, color=c, marker=mk, ms=3.6, lw=1.1, capsize=2, label=n if i == 0 else None)
    ax.set_yticks([3, 2, 1, 0], [s[1] for s in SETTINGS], fontweight="bold"); ax.tick_params(axis="y", length=0); ax.set_ylim(-.5, 3.5); ax.set_xlabel(lab); ax.grid(axis="x")
    ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(.45, .98), handletextpad=.3, columnspacing=1)


def fig_error():
    r = {(q["setting"], q["error type"], float(q["eps (%)"])): q for q in rows("table_novelty1_robustness_curve")}
    g = lambda e: [(float(r[s, e, 40.]["JCT change vs oracle (%)"]), float(r[s, e, 40.]["95% CI (±)"])) for s, _ in SETTINGS]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    forest(ax, [("Underestimate", ORANGE, "o", g("optimistic")), ("Symmetric", BLUE, "s", g("symmetric")), ("Overestimate", GREEN, "D", g("pessimistic"))], (.27, 0, -.27), "Mean JCT change from oracle (%)")
    save(fig, "error40")


def fig_flips():
    r = rows("table_novelty1_robustness_curve"); fig, ax = plt.subplots(figsize=(COL, 1.6))
    for (s, l), c, ls, dy in zip(SETTINGS, (BLUE, ORANGE, BLUE, ORANGE), ("-", "-", "--", "--"), (-.6, .6, 0, 0)):
        q = [x for x in r if x["setting"] == s and x["error type"] == "symmetric"]; X = [float(x["eps (%)"]) for x in q]; Y = [float(x["decision flips (%)"]) for x in q]
        ax.plot(X, Y, color=c, ls=ls, marker="o", ms=2.8, lw=1.2); ax.text(61.5, Y[-1] + dy, l, color=c, fontweight="bold", va="center", fontsize=7)
    ax.set_xticks([0, 5, 10, 20, 40, 60]); ax.set_xlim(-1, 74); ax.set_ylim(0, 21.5); ax.grid(axis="y")
    ax.set_xlabel(r"Symmetric prediction error bound $\epsilon$ (%)"); ax.set_ylabel("Decisions changed (%)"); save(fig, "flips")


def fig_backfill():
    fig, ax = plt.subplots(figsize=(COL, 1.45))
    for i in range(4):
        y = 3 - i; w, c, t = (4, LBLUE, "Running") if i < 2 else (3, LGREEN, "Backfill")
        ax.barh(y, w, color=c, height=.74); ax.text(w / 2, y, t, ha="center", va="center", fontweight="bold", fontsize=7)
        if i > 1: ax.text(3.5, y, "idle", ha="center", va="center", color=GREY, fontsize=6.8)
    ax.add_patch(Rectangle((4.05, -.37), 4.95, 3.74, fc="#FCE9DF", ec=ORANGE, lw=1.1)); ax.text(6.5, 1.75, "Reserved job", ha="center", color=ORANGE, fontweight="bold"); ax.text(6.5, 1.15, "all four GPUs, minutes 4 to 9", ha="center", fontsize=6.8)
    ax.plot([4, 4], [-.5, 3.75], color=ORANGE, lw=1.1); ax.text(4, 3.85, "Reservation starts", color=ORANGE, ha="center", fontsize=6.8, fontweight="bold")
    ax.set_yticks([3, 2, 1, 0], ["GPU 1", "GPU 2", "GPU 3", "GPU 4"]); ax.tick_params(axis="y", length=0); ax.set_xticks([0, 3, 4, 9]); ax.set_xlim(0, 9.1); ax.set_ylim(-.5, 4.2); ax.set_xlabel("Time (minutes)"); ax.spines["left"].set_visible(False); save(fig, "backfill")


def fig_aging():
    r = rows("table_novelty2_aging_starvation"); fig, axs = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True)
    for ax, t in zip(axs, ("Philly", "Venus")):
        q = [x for x in r if x["setting"] == f"{t}, 128-GPU sim" and x["policy"] == "SJF" and x["W"] != "off"]
        for k, c, o, l in [("max queue vs no aging", PURPLE, -.2, "Maximum wait"), ("avg JCT vs no aging", GOLD, .2, "Mean JCT")]:
            for i, x in enumerate(q):
                v = pm(x[k])[0]; ax.bar(i + o, v, .38, color=c, label=l if i == 0 else None); ax.text(i + o, v + (1.5 if v > 0 else -1.5), f"{v:+.0f}", ha="center", va="bottom" if v > 0 else "top", fontsize=6.6)
        ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(3), ["p90", "p95", "p99"]); ax.set_title(t); ax.set_ylim(-43, 43); ax.grid(axis="y")
    axs[0].set_ylabel("Change vs. SJF, no aging (%)"); h, l = axs[0].get_legend_handles_labels(); fig.tight_layout(w_pad=.6); fig.legend(h, l, ncols=2, loc="lower center", bbox_to_anchor=(.55, .96)); save(fig, "aging")


def fig_heat():
    r = [x for x in rows("table_novelty3_tuning_grid") if x["setting"].startswith("Philly, 128")]
    G = sorted({float(x["gamma"]) for x in r}); L = sorted({float(x["lambda"]) for x in r}); M = np.zeros((len(G), len(L)))
    for x in r: M[G.index(float(x["gamma"])), L.index(float(x["lambda"]))] = 100 * (float(x["mean JCT / plain Castor (tuning seeds)"]) - 1)
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(COL, 1.75)); ax.imshow(M, cmap=LinearSegmentedColormap.from_list("g", ["#55B89C", "#FFFFFF", "#F0986F"]), vmin=-11, vmax=11, aspect="auto")
    for i in range(len(G)):
        for j in range(len(L)): ax.text(j, i, f"{M[i, j]:+.1f}" if abs(M[i, j]) > .01 else "0", ha="center", va="center", fontsize=6.6)
    i, j = np.unravel_index(M.argmin(), M.shape); ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=INK, lw=1.4)); print("heat: best", G[i], L[j], round(M[i, j], 1))
    ax.set_xticks(range(len(L)), [f"{v:g}" for v in L]); ax.set_yticks(range(len(G)), [f"{v:g}" for v in G]); ax.tick_params(length=0); ax.set_xlabel(r"Queue weight $\lambda$"); ax.set_ylabel(r"Margin $\gamma$")
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, "heatmap")


def fig_tuned():
    r = {(x["setting"], x["variant"]): x for x in rows("table_novelty3_sharing_margin_and_queue_cost")}; fig, ax = plt.subplots(figsize=(COL, 1.8))
    forest(ax, [("Castor", ORANGE, "o", [pm(r[s, "Castor"]["vs SJF"]) for s, _ in SETTINGS]), ("Tuned rule", GREEN, "s", [pm(r[s, "both"]["vs SJF"]) for s, _ in SETTINGS])], (.18, -.18), "Mean JCT change from SJF (%), left of zero is better")
    ax.text(3, -.2, "exactly SJF", color=GREEN, fontsize=6.8, va="center"); save(fig, "tuned")


def fig_load():
    r = rows("table_novelty3c_scale_check_128gpu"); fig, axs = plt.subplots(1, 2, figsize=(COL, 1.6), sharey=True)
    for ax, t in zip(axs, ("Philly", "Venus")):
        q = [x for x in r if x["workload"] == t]; X = range(len(q)); ax.axhline(0, color=INK, lw=.8)
        for k, c, m, l in [("Castor vs SJF", ORANGE, "o", "Castor"), ("Castor+tuned vs SJF", GREEN, "s", "Tuned rule")]: ax.plot(X, [pm(x[k])[0] for x in q], color=c, marker=m, ms=3.2, lw=1.2, label=l)
        ax.set_xticks(X, [f"{float(x['offered load rho']):g}" for x in q]); ax.set_title(t); ax.set_xlabel(r"Offered load $\rho$"); ax.grid(axis="y")
    axs[0].set_ylabel("JCT change from SJF (%)"); h, l = axs[0].get_legend_handles_labels(); fig.tight_layout(w_pad=.6); fig.legend(h, l, ncols=2, loc="lower center", bbox_to_anchor=(.55, .96)); save(fig, "load")


if __name__ == "__main__":
    for f in [v for k, v in list(globals().items()) if k.startswith("fig_")]: f()
    print("written:", ", ".join(sorted(os.listdir(OUT))))
