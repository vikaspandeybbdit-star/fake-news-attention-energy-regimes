"""Paper E figures from results_paperE/tables (run analysis_paperE.py first).

Style follows the academic-plotting skill: serif (Times) text, top/right spines off, faint grid,
figures drawn at true print width (sn-jnl \\textwidth = 372 pt = 5.15 in) so LaTeX includes them
at width=\\textwidth with no rescaling, TrueType fonts embedded, PDF + 300 dpi PNG.
Okabe-Ito hues; every series also has its own marker. Chunked BERT, the long-document reference,
is black throughout. Output: results_paperE/figures/ and Parallel plan/PaperE/figures/.
"""
import os
import shutil
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.patches import FancyBboxPatch, Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "results_paperE")
TAB, FIG = os.path.join(ROOT, "tables"), os.path.join(ROOT, "figures")
PAPER_FIG = os.path.join(HERE, "..", "..", "Parallel plan", "PaperE", "figures")
FULL = 5.15  # in, \textwidth

ARM = {  # fixed colour + marker per model, same in every figure
    "bert_sdpa": ("BERT, truncated to 512", "#7F7F7F", "o"), "chunkbert": ("Chunked BERT", "#000000", "s"),
    "longformer": ("Longformer", "#E69F00", "D"), "linformer": ("Linformer", "#009E73", "^"),
    "performer": ("Performer", "#D55E00", "v"), "mamba": ("Mamba", "#CC79A7", "P"),
    "ebt": ("EBT", "#56B4E9", "X"), "snn": ("Spiking transformer", "#999999", "*")}
DS = {"liar": "LIAR", "isot": "ISOT", "fakenewsnet": "FakeNewsNet", "welfake": "WELFake", "isotclean": "ISOT-clean"}
DS_COL = {"liar": ("#009E73", "^"), "fakenewsnet": ("#D55E00", "v"), "isot": ("#0072B2", "s")}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.grid": True, "grid.alpha": 0.15, "grid.color": "#000000", "grid.linewidth": 0.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.5, "lines.markersize": 4.5, "legend.frameon": False, "legend.handlelength": 1.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def t(name):
    p = os.path.join(TAB, f"{name}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300)
    if os.path.isdir(PAPER_FIG):
        shutil.copy(os.path.join(FIG, f"{name}.pdf"), PAPER_FIG)
    plt.close(fig)
    print("wrote", name)


def log2_len_axis(ax, ticks=(512, 1024, 2048)):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks); ax.set_xticklabels([f"{x:,}" for x in ticks])
    ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.set_xlabel("Maximum input length (tokens)")


# ---------------------------------------------------------------- Fig. 1 regime map
def regime_cells():
    """Verdict and value of every cell, computed from the tables. Returns {(row, col): (kind, head, value)}."""
    e, ee, s, e1 = t("e4_energy"), t("e2_earlyexit"), t("e3_snn"), t("e1_summary")
    b16 = e[e.batch == 16]

    def mj(arch, ds, cap=None):
        d = b16[(b16.arch == arch) & (b16.dataset == ds)]
        if cap is not None:
            d = d[d.seq_cap == cap]
        return d.mj_per_item.mean() if len(d) else np.nan

    def rng(lo, hi, fmt="{:.1f}"):
        return f"{fmt.format(lo)} to {fmt.format(hi)}×" if fmt.format(lo) != fmt.format(hi) else f"{fmt.format(lo)}×"

    C = {}
    for c, ds in ((0, "liar"), (1, "isot")):
        ref = mj("bert_sdpa", ds, 256)
        C[0, c] = ("ref", "Reference", f"{ref:.0f} mJ")
        C[1, c] = ("save", "Saves", f"{mj('distil_prune75', ds) / ref:.2f}×")
        C[2, c] = ("same", "Same as BERT", "one chunk")
        C[4, c] = ("cost", "Costs more", rng(mj("linformer", ds) / ref, mj("performer", ds) / ref))
        ex = ee[ee.dataset == ds].groupby("config").vs_plain.mean().drop("plain_bert")
        C[6, c] = ("save", "Saves", f"{ex.mean():.2f}×") if ex.max() < 0.9 else ("same", "No saving", f"{ex.mean():.1f}×")
        C[7, c] = ("cost", "Costs more", f"≥{mj('ebt_T1', ds) / ref:.1f}×")
        C[8, c] = ("cost", "Costs more", f"{mj('snn', ds) / ref:.0f}×")
    # long articles, WELFake 512 to 2,048, relative to chunked BERT at the same length
    caps = (512, 1024, 2048)
    ch = {k: mj("chunkbert", "welfake", k) for k in caps}
    C[0, 2] = ("same", "Truncates", "first 512 tokens")
    C[2, 2] = ("ref", "Reference", f"{ch[512] / 1000:.2f} to {ch[2048] / 1000:.2f} J")
    lf = [mj("longformer", "welfake", k) / ch[k] for k in caps]
    C[3, 2] = ("trade", "More accurate", rng(min(lf), max(lf)))  # +0.01 to 0.02 MCC over chunked BERT
    w = e1[e1.dataset == "welfake"].set_index(["arm", "max_len"]).mcc_mean
    C[4, 2] = ("cost", "Loses accuracy", f"{w['linformer', 512] - w['chunkbert', 512]:+.2f} MCC".replace("-", "−"))
    mam = [mj("mamba", "welfake", k) for k in caps]
    C[5, 2] = (("pend", "Accurate", "energy pending") if np.isnan(mam).all()
               else ("trade" if np.nanmin(np.array(mam) / [ch[k] for k in caps]) > 1 else "save", "More accurate",
                     rng(*[f(np.array(mam) / [ch[k] for k in caps]) for f in (np.nanmin, np.nanmax)])))
    # event-driven 45 nm estimate, 64 tokens
    C[0, 3] = ("ref", "Reference", f"{s.est_uJ_bert64.mean() / 1000:.0f} mJ")
    C[8, 3] = ("save", "Saves", f"{s.est_uJ_snn.mean() / 1000:.1f} mJ, {s.est_uJ_snn.mean() / s.est_uJ_bert64.mean():.1f}×")
    return C


def fig_regime():
    C = regime_cells()
    rows = ["Dense BERT", "Distilled pruned BERT", "Chunked BERT", "Longformer", "Linear attention", "Mamba",
            "BERT early exit", "Adaptive EBT", "Spiking transformer"]
    cols = [("Statements", "LIAR\n256 tokens"), ("Articles", "ISOT\n256 tokens"),
            ("Long articles", "WELFake\n512 to 2,048 tokens"), ("Event-driven", "45 nm estimate\n64 tokens")]
    STY = {"save": ("#DCEFE6", "#009E73", "-"), "cost": ("#F9E0D3", "#D55E00", "-"),
           "same": ("#EFEFEF", "#9A9A9A", "-"), "ref": ("#E4E4E4", "#6E6E6E", "-"),
           "pend": ("#FFFFFF", "#E69F00", "--"), "trade": ("#FCEFD2", "#E69F00", "-")}
    cw, rh, gap = 1.0, 0.56, 0.06
    fig, ax = plt.subplots(figsize=(FULL, 4.35))
    ax.set_xlim(-1.32, 4 * cw); ax.set_ylim(len(rows) * rh + 0.12, -0.82); ax.axis("off")
    for j, (h1, h2) in enumerate(cols):
        ax.text(j * cw + cw / 2, -0.50, h1, ha="center", va="bottom", fontweight="bold", fontsize=8)
        ax.text(j * cw + cw / 2, -0.47, h2, ha="center", va="top", fontsize=7, linespacing=1.15, color="#444444")
    for i, name in enumerate(rows):
        y = i * rh
        ax.text(-0.06, y + rh / 2, name, ha="right", va="center", fontsize=7.8)
        for j in range(4):
            x0, y0, w, h = j * cw + gap / 2, y + gap / 2, cw - gap, rh - gap
            if (i, j) not in C:
                ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                            fc="#FFFFFF", ec="#E4E4E4", lw=0.4, hatch="////"))
                continue
            kind, head, val = C[i, j]
            fc, ec, ls = STY[kind]
            ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                        fc=fc, ec=ec, lw=0.9, ls=ls))
            ax.text(x0 + w / 2, y0 + h * 0.36, head, ha="center", va="center", fontsize=7.1, fontweight="bold")
            ax.text(x0 + w / 2, y0 + h * 0.72, val, ha="center", va="center", fontsize=7.0)
    hatch = Patch(fc="#FFFFFF", ec="#CFCFCF", hatch="////", lw=0.5)
    kinds = [k for k in ("save", "trade", "cost", "same", "pend") if any(v[0] == k for v in C.values())]
    names = {"save": "Saves energy, no measured accuracy loss", "trade": "More accurate, costs more",
             "cost": "Costs more or loses accuracy", "same": "No difference", "pend": "Pending"}
    handles = [Patch(fc=STY[k][0], ec=STY[k][1], ls=STY[k][2], lw=0.9) for k in kinds] + [hatch]
    ax.legend(handles, [names[k] for k in kinds] + ["Not measured"], loc="upper center", bbox_to_anchor=(0.42, 0.01), ncol=3,
              fontsize=7.2, handlelength=1.4, handleheight=1.0, columnspacing=1.2)
    save(fig, "fig1_regime_map")


# ---------------------------------------------------------------- data figures
def fig_e1():
    r = t("e1_runs")  # collapsed runs (test MCC < 0.5) are left out of the mean and noted on the plot
    ok = r[r.mcc >= 0.5]
    s = ok.groupby(["dataset", "arm", "max_len"], as_index=False).agg(mcc_mean=("mcc", "mean"), mcc_sd=("mcc", "std"))
    bad = r[r.mcc < 0.5].groupby(["dataset", "arm", "max_len"]).size()
    tot = r.groupby(["dataset", "arm", "max_len"]).size()
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.25), gridspec_kw={"wspace": 0.32})
    for ax, ds in zip(axs, ("welfake", "isotclean")):
        for arm in ("chunkbert", "longformer", "mamba", "linformer", "performer"):
            grp = s[(s.dataset == ds) & (s.arm == arm)].sort_values("max_len")
            if not len(grp):
                continue
            lab, c, m = ARM[arm]
            for (d_, a_, L), k in bad.items():
                if d_ == ds and a_ == arm:
                    y = grp.set_index("max_len").mcc_mean[L]
                    ax.annotate(f"{k} of {tot[d_, a_, L]} seeds\ncollapsed", (L, y), xytext=(0, -16), textcoords="offset points",
                                ha="center", va="top", fontsize=6.5, color=c)
            ax.errorbar(grp.max_len, grp.mcc_mean, yerr=grp.mcc_sd.fillna(0), color=c, marker=m, label=lab,
                        capsize=1.8, elinewidth=0.8, lw=1.8 if arm == "chunkbert" else 1.3, zorder=3 if arm == "chunkbert" else 2)
        log2_len_axis(ax)  # ISOT-clean: only Longformer reaches 2,048
        ax.set_title(DS[ds])
    axs[0].set_ylabel("Test MCC")
    h = {l: x for ax in axs for x, l in zip(*ax.get_legend_handles_labels())}
    fig.legend(h.values(), h.keys(), loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.10))
    save(fig, "fig2_e1_accuracy_vs_length")


def fig_e4():
    e = t("e4_energy")
    if e is None:
        return
    e = e[e.dataset == "welfake"]
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, b in zip(axs, (1, 16)):
        for arm in ("chunkbert", "longformer", "performer", "linformer", "mamba", "bert_sdpa"):
            grp = e[(e.batch == b) & (e.arch == arm)].sort_values("seq_cap")
            if not len(grp):
                continue
            lab, c, m = ARM[arm]
            ax.plot(grp.seq_cap, grp.mj_per_item / 1000, color=c, marker=m, label=lab,
                    lw=1.8 if arm == "chunkbert" else 1.3, zorder=3 if arm == "chunkbert" else 2)
        log2_len_axis(ax); ax.set_yscale("log")
        ax.set_yticks([0.5, 1, 2, 4, 8]); ax.yaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(mt.NullFormatter())
        ax.set_title(f"Batch size {b}")
    axs[0].set_ylabel("Energy per article (J)")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16))
    save(fig, "fig3_e4_energy_vs_length")


def fig_e2_ebt():
    # x = measured joules relative to fixed T=3 in the same session; MCC from the same run (first 1,024 texts)
    en = t("e2_ebt_energy")
    rules = {"fixed": ("Fixed steps (1, 2, 3, 8)", "#000000", "o"), "gradnorm": ("Stop on gradient norm", "#0072B2", "s"),
             "confidence": ("Stop on confidence", "#E69F00", "D")}
    panels = [("liar", "test"), ("fakenewsnet", "test"), ("isot", "test"), ("liar", "covid"), ("fakenewsnet", "covid")]
    fig, axs = plt.subplots(2, 3, figsize=(FULL, 3.5), gridspec_kw={"hspace": 0.55, "wspace": 0.42})
    for ax, (ds, tg) in zip(axs.flat, panels):
        d = en[(en.dataset == ds) & (en.target == tg)]
        a = d.groupby(["rule", "config"])[["vs_T3", "mcc", "mean_steps"]].mean().reset_index()
        for rule, (lab, c, m) in rules.items():
            r = a[a.rule == rule].sort_values("vs_T3")
            if rule == "fixed":
                ax.plot(r.vs_T3, r.mcc, color=c, marker=m, ms=3.5, lw=1.2, label=lab)
            else:
                ax.scatter(r.vs_T3, r.mcc, color=c, marker=m, s=14, label=lab, zorder=3, lw=0)
        enc = a[a.config == "encoder_only"].vs_T3
        if len(enc):
            ax.axvline(enc.iloc[0], color="#888888", ls=":", lw=0.9, label="Encoder alone")
        ax.set_title(f"{DS[ds]}, {'COVID-19' if tg == 'covid' else 'test'}")
        ax.set_xlim(0.3, 2.15); ax.set_xticks([0.5, 1, 1.5, 2])
        ax.yaxis.set_major_locator(mt.MaxNLocator(4))
    for ax in list(axs[1, :2]) + [axs[0, 2]]:
        ax.set_xlabel("Relative energy")
    for ax in axs[:, 0]:
        ax.set_ylabel("MCC")
    h, l = axs[0, 0].get_legend_handles_labels()
    axs[1, 2].axis("off")
    axs[1, 2].legend(h, l, loc="center", handlelength=1.6)
    save(fig, "fig4_e2_ebt_adaptive")


def fig_e2_earlyexit():
    ee = t("e2_earlyexit")
    a = ee.groupby(["dataset", "config"], as_index=False)[["test_layers", "vs_plain", "test_mcc", "covid_mcc"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw={"wspace": 0.36})
    for ds, (c, m) in DS_COL.items():
        d = a[a.dataset == ds].sort_values("test_layers")
        base = d[d.config == "plain_bert"].covid_mcc.iloc[0]
        axs[0].plot(d.test_layers, d.vs_plain, color=c, marker=m, label=DS[ds])
        axs[1].plot(d.test_layers, d.covid_mcc - base, color=c, marker=m, label=DS[ds])
    axs[0].axhline(1, color="#666666", lw=0.7, ls="--")
    axs[1].axhline(0, color="#666666", lw=0.7, ls="--")
    axs[0].set_ylabel("Energy relative to full BERT"); axs[1].set_ylabel("Change in COVID-19 MCC")
    for ax in axs:
        ax.set_xlabel("Mean layers used on the test split"); ax.set_xlim(2.3, 12.7); ax.set_xticks([3, 6, 9, 12])
    # direct labels (3 series), placed beside each curve's leftmost point in the energy panel
    for ds, xy in {"liar": (7.0, 1.07), "fakenewsnet": (4.0, 0.57), "isot": (6.4, 0.36)}.items():
        axs[0].text(*xy, DS[ds], color=DS_COL[ds][0], fontsize=7.5, va="center")
    save(fig, "fig5_e2_earlyexit")


def fig_e3():
    s, e = t("e3_snn"), t("e4_energy")
    if e is None:
        return
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    bars = [("BERT-base, 45 nm estimate", "#7F7F7F", None), ("Spiking, 45 nm estimate", "#999999", "////"),
            ("BERT-base, measured on T4", "#0072B2", None), ("Spiking, measured on T4", "#D55E00", None)]
    w = 0.19
    for k, ds in enumerate(("liar", "isot")):
        vals = [s.est_uJ_bert64.mean() / 1000, s[s.dataset == ds].est_uJ_snn.mean() / 1000,
                e[(e.arch == "bert_sdpa") & (e.dataset == ds) & (e.batch == 16) & (e.seq_cap == 256)].mj_per_item.mean(),
                e[(e.arch == "snn") & (e.dataset == ds) & (e.batch == 16)].mj_per_item.mean()]
        for i, ((lab, c, hat), v) in enumerate(zip(bars, vals)):
            x = k + (i - 1.5) * w
            ax.bar(x, v, w * 0.92, color=c if hat is None else "#FFFFFF", edgecolor=c, hatch=hat, lw=0.8,
                   label=lab if k == 0 else None)
            ax.text(x, v * 1.12, f"{v:,.0f}" if v >= 20 else f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_yscale("log"); ax.set_ylim(5, 12000)
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["LIAR", "ISOT"]); ax.set_xlim(-0.55, 1.55)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Energy per example (mJ)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    save(fig, "fig6_e3_snn_estimate_vs_measured")


def main():
    os.makedirs(FIG, exist_ok=True)
    for f in (fig_regime, fig_e1, fig_e4, fig_e2_ebt, fig_e2_earlyexit, fig_e3):
        f()


if __name__ == "__main__":
    main()
