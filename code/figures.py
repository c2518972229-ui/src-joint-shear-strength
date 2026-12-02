"""English, vector-native scientific figures for the revised model and numerical comparisons."""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "output"
DATA = ROOT / "data"
ROUTES = ("CN", "US", "DIRECT")
import plot_helpers as orig

FIG=PAPER/"figures"
SOURCE=PAPER/"figure-source"
COLORS={"SRC":"#156963","RC":"#976021","STEEL":"#535F98"}
BEAM_MARKERS={"SRC":"o","RC":"s","STEEL":"^"}
GRAY="#59636a"
INK="#202c32"


def save(fig,number):
    name=f"Fig{number:02d}_"+orig.NAMES[number]
    fig.savefig(FIG/(name+".pdf"),metadata={"Creator":"Matplotlib","CreationDate":None,"ModDate":None})
    fig.savefig(SOURCE/(name+".svg"),metadata={"Date":None})
    plt.close(fig)


def flow(stats):
    target = PAPER / "flow_build"
    target.mkdir(exist_ok=True)
    subprocess.run(["xelatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error",
                    "-output-directory=" + str(target), "pipeline.tex"], cwd=ROOT / "assets/flow",
                   check=True, stdout=subprocess.DEVNULL)
    shutil.copyfile(target / "pipeline.pdf", FIG / "Fig01_research_pipeline.pdf")


def covered(stats):
    limits=pd.read_csv(DATA/"parameter_coverage.csv")
    categories=[("Tests","#367b80","o"),("FE val.","#716f8b","s"),("Scale","#a65c23","^")]
    columns=[("bc",r"$b_c$ (mm)"),("hc",r"$h_c$ (mm)"),("hb",r"$h_b$ (mm)"),("tw",r"$t_w$ (mm)"),("fa",r"$f_a$ (MPa)"),("n",r"$n$")]
    fig=plt.figure(figsize=(6.4,3.85));p=fig.add_axes([.018,.565,.966,.37],xlim=(0,1),ylim=(-.7,3.0));p.axis("off")
    fig.text(.023,.965,"(a) Recorded model inputs",size=9,weight="bold")
    p.text(.153,2.65,"Cases",ha="right",weight="bold")
    for i,(name,color,mark) in enumerate(categories):
        total=int(limits.loc[limits.cohort==name,"cohort_n"].iloc[0])
        p.text(.005,2-i,name,va="center");p.text(.153,2-i,str(total),ha="right",va="center")
    for j,(field,label) in enumerate(columns):
        field_rows=limits[limits.field==field].set_index("cohort")
        lo=field_rows.low.min();hi=field_rows.high.max();start=.19+j*.136
        pos=lambda v:start+.105*(v-lo)/(hi-lo or 1.)
        p.text(start+.0525,2.65,label,ha="center",weight="bold")
        p.text(start+.0525,-.48,orig.fmt(lo)+"–"+orig.fmt(hi),ha="center",fontsize=7.2,color=GRAY)
        if field in ("hb","hc"):p.plot([pos(stats["train_size_limits"][field])]*2,[-.15,2.17],":",lw=.85,color=INK)
        for i,(name,color,mark) in enumerate(categories):
            z=field_rows.loc[name]
            p.plot([pos(z.low),pos(z.high)],[2-i]*2,color=color,lw=1.4)
            p.plot(pos(z["median"]),2-i,marker=mark,ms=3.8,color=color)
    test_inputs=limits[limits.cohort=="Tests"].set_index("field")
    fig.text(.023,.527,
             f"The test row includes {int(test_inputs.at['tw','n'])} web thicknesses and "
             f"{int(test_inputs.at['n','n'])} axial load ratios for {int(test_inputs.at['n','cohort_n'])} specimens.",
             size=7.4,color=GRAY)
    ax=fig.add_axes([.115,.145,.85,.31]);orig.style(ax)
    fig.text(.023,.486,"(b) SRC-11-W prototype (500 mm column)",weight="bold",fontsize=9)
    raw=pd.read_csv(DATA/"D500_native_curves.csv")
    for name,color,ls in [("Test",INK,"-"),("Standard",orig.PALETTE["US"],"-."),("Explicit",orig.PALETTE["CN"],"--")]:
        d=raw[raw.series==name];ax.plot(d.drift_pct,d.column_Q_kN,label=name,color=color,ls=ls,lw=1.2,
                         marker="o" if name=="Test" else None,markevery=2,ms=2.8,mfc="white")
        k=d.column_Q_kN.idxmax();ax.plot(d.loc[k,"drift_pct"],d.loc[k,"column_Q_kN"],"o",ms=4,mfc="white",mec=color)
    ax.set(xlabel="Column-end drift (%)",ylabel="Column shear (kN)")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.48),ncol=3,frameon=False)
    return fig


def empiric(pairs):
    panels=[("Measured OOF","Study-held-out tests"),("FE validation","OpenSees validation")]
    fig,axes=plt.subplots(1,2,figsize=(6.4,2.65),sharey=True)
    fig.subplots_adjust(left=.10,right=.974,bottom=.23,top=.72,wspace=.22)
    pool=pairs[pairs.cohort.isin([z[0] for z in panels])];cap=max(20.,20*math.ceil((100*abs(pool.full_kN/pool.observed_kN-1)).max()/20))
    for i,(ax,(cohort,lab)) in enumerate(zip(axes,panels)):
        orig.style(ax);g=pool[pool.cohort==cohort]
        for rt in ROUTES:
            sub=g[g.route==rt];x=np.sort(100*abs(sub.full_kN/sub.observed_kN-1));y=np.arange(1,len(x)+1)/len(x)
            ax.step(np.r_[0,x,cap],np.r_[0,y,1.],where="post",color=orig.PALETTE[rt],ls="-" if rt=="CN" else orig.DASHES[rt],lw=1.3,label=rt)
        ax.set(xlim=(0,cap),ylim=(0,1.03),yticks=[0,.25,.5,.75,1.]);ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_title(f"({'ab'[i]}) {lab}  (n = {g.id.nunique()})",loc="left",size=8.5,weight="bold")
    axes[0].set_ylabel("Cumulative fraction");fig.supxlabel("Absolute percentage difference (%)",y=.04,fontsize=8.4)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    return fig


def experimental_parity(pairs, chu_records):
    tests = pairs.loc[pairs["cohort"] == "Measured OOF"].rename(
        columns={"full_kN": "ordinary_real_oof_kN"}
    )
    reference_max = tests[["observed_kN", "ordinary_real_oof_kN"]].to_numpy().max()
    limit = 250 * math.ceil(reference_max * 1.02 / 250)
    chu_ids = set(chu_records)
    specimen_ids = set(tests["id"])
    if not chu_ids.issubset(specimen_ids):
        raise ValueError("The Chu comparison contains a specimen outside the held-out tests.")

    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.98, bottom=.18, top=.75, wspace=.18)
    for letter, route, ax in zip("abc", ROUTES, axes):
        cases = tests.loc[tests["route"] == route]
        if cases["id"].duplicated().any() or set(cases["id"]) != specimen_ids:
            raise ValueError(f"{route} must have one held-out prediction per specimen.")
        chu = cases["id"].isin(chu_ids)
        groups = [
            (cases.loc[~chu], "o", "white", 13, .72, 2),
            (cases.loc[chu], "s", "#E4AD6B", 22, .92, 3),
        ]
        orig.parity_panel(ax, cases, groups, f"({letter}) {route}", limit, route)

    handles = [
        orig.marker("o", GRAY, f"Other tests ({len(specimen_ids) - len(chu_ids)})", "white"),
        orig.marker("s", GRAY, f"Chu et al. ({len(chu_ids)})", "#E4AD6B"),
        orig.line(GRAY, "-", "1:1"),
        orig.line("#7B888D", "--", "±20%"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .997),
               ncol=4, handlelength=1.3, handletextpad=.4, columnspacing=1.1)
    fig.text(.016, .465, "Predicted horizontal joint shear (kN)",
             rotation=90, ha="center", va="center", fontsize=8.4)
    fig.supxlabel("Study-reported horizontal joint shear (kN)", x=.54, y=.026, fontsize=8.5)
    return fig


def parity(pairs,kind):
    scale=kind=="scale"; nrow=2 if scale else 1
    stages=["Engineering scale, final","Engineering scale, parent-held"] if scale else ["FE validation"]
    data=pairs[pairs.cohort.isin(stages)].copy()
    unit=1000 if scale else 1; unitname="MN" if scale else "kN"
    maxv=data[["full_kN","observed_kN"]].to_numpy().max()/unit
    step=5 if scale else 500
    lim=step*np.ceil(maxv/step)
    membership=set(pd.read_csv(DATA/"validation_geometry.csv").query("beyond_training_size").id)
    fig,axes=plt.subplots(nrow,3,figsize=(6.42,4.63 if scale else 2.72),squeeze=False)
    fig.subplots_adjust(left=.109,right=.977,bottom=.117 if scale else .178,top=.817 if scale else .75,hspace=.52,wspace=.17)
    if scale:
        handles=[Line2D([],[],marker=BEAM_MARKERS[name],color=color,ls="",
                        label={"SRC":"SRC beam","RC":"RC beam","STEEL":"Steel beam"}[name],ms=4.5)
                 for name,color in COLORS.items()]
        handles.extend([Line2D([],[],marker="o",mfc="white",mec=GRAY,ls="",label="Interior",ms=4.6),
                        Line2D([],[],marker="o",mfc=GRAY,mec=GRAY,ls="",label="Exterior",ms=4.6)])
    else:handles=[Line2D([],[],marker="o",ls="",mfc="white",mec=GRAY,label="Within training size"),Line2D([],[],marker="^",ls="",color=GRAY,label="Beyond training size")]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.53,.997),ncol=len(handles),handletextpad=.25,columnspacing=.8)
    for i,cohort in enumerate(stages):
        for j,rt in enumerate(ROUTES):
            ax=axes[i,j];orig.style(ax,None);sub=data[(data.cohort==cohort)&(data.route==rt)]
            xx=np.array([0.,lim]);ax.plot(xx,xx,color=GRAY,lw=.8,zorder=1)
            for s in (.8,1.2):ax.plot(xx,s*xx,color="#abadb0",lw=.62,ls="--",zorder=1)
            for key,g in sub.groupby("cell" if scale else sub.id.isin(membership)):
                if scale:
                    beam,position=key.split("-")
                    color=COLORS[beam];m=BEAM_MARKERS[beam];fill="white" if position=="I" else color
                else:
                    color=orig.PALETTE[rt];m="^" if key else "o";fill=color if key else "white"
                ax.scatter(g.observed_kN/unit,g.full_kN/unit,marker=m,s=21 if m=="^" else 17,
                           facecolor=fill,edgecolor=color,lw=.85,zorder=3,alpha=.87)
            ref=sub.observed_kN.to_numpy();y=sub.full_kN.to_numpy()
            rs=1-((ref-y)**2).sum()/((ref-ref.mean())**2).sum();mp=100*np.mean(abs(y/ref-1))
            suffix=(", final fit" if i==0 else ", parent held out") if scale else ""
            ax.text(0,1.18,f"({'abcdef'[i*3+j]}) {rt}{suffix}",transform=ax.transAxes,fontsize=8.25,weight="bold")
            ax.text(0,1.035,rf"$R^2$ {rs:.3f}   MAPD {mp:.1f}%",transform=ax.transAxes,fontsize=7.5)
            ax.set(xlim=(0,lim),ylim=(0,lim),aspect="equal");ax.xaxis.set_major_locator(MaxNLocator(nbins=3));ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(labelsize=7.8,labelleft=j==0)
    fig.supylabel(f"Predicted shear ({unitname})",fontsize=8.5,x=.011)
    fig.supxlabel(("Maximum attained interface shear" if scale else "OpenSees reference shear")+f" ({unitname})",fontsize=8.5,y=.028)
    return fig


def adapted_original(num,table):
    read0=orig.read
    def read(name):
        return table[name].copy() if name in table else pd.read_csv(DATA/name)
    orig.read=read
    try:fig={2:orig.fig02,3:orig.fig03,6:orig.fig06,8:orig.fig08}[num]()
    finally:orig.read=read0
    return fig


def save_supplement():
    history=pd.read_csv(DATA/"macro_history.csv")
    peak=history.loc[history.base_reaction.idxmax()]
    fig,ax=plt.subplots(figsize=(3.5,2.40))
    fig.subplots_adjust(left=.20,right=.965,bottom=.22,top=.94)
    orig.style(ax)
    ax.plot(history.displacement,history.base_reaction,color=orig.PALETTE["CN"],lw=1.3)
    ax.scatter([peak.displacement],[peak.base_reaction],facecolors="white",edgecolors=orig.INK,s=19,zorder=3)
    ax.annotate(f"{peak.base_reaction:,.1f} kN at {peak.displacement:.1f} mm",
                xy=(peak.displacement,peak.base_reaction),xytext=(13,2370),fontsize=8.1,
                arrowprops=dict(arrowstyle="-",lw=.65,color=orig.GRAY))
    ax.set(xlim=(0,41),ylim=(0,2650),xticks=[0,10,20,30,40],yticks=[0,1000,2000],
           xlabel="Control displacement (mm)",ylabel="Base reaction (kN)")
    dest=PAPER/"supplement"
    dest.mkdir(exist_ok=True)
    name="FigS1_macro_response"
    fig.savefig(dest/(name+".pdf"),metadata={"Title":"Global base reaction of the SRC-11-W macro model",
                                             "CreationDate":None,"ModDate":None})
    fig.savefig(SOURCE/(name+".svg"),metadata={"Date":None})
    plt.close(fig)


def main():
    if not (DATA/"plot_parameters.json").is_file():raise RuntimeError("Verified numerical results are required")
    orig.configure();FIG.mkdir(parents=True,exist_ok=True);SOURCE.mkdir(parents=True,exist_ok=True)
    stats=json.loads((DATA/"plot_parameters.json").read_text(encoding="utf-8-sig"))
    p=pd.read_csv(DATA/"evaluation_pairs.csv")
    flow(stats)
    variables={"study_variables.csv":pd.read_csv(DATA/"study_variables.csv")}
    inputs=adapted_original(2,variables)
    for label in inputs.axes[0].texts:
        if label.get_text()=="Observed range":
            label.set_text("Value range")
    save(inputs,2)
    save(adapted_original(3,variables),3)
    save(covered(stats),5)
    peaks=adapted_original(8,{"component_peaks.csv":pd.read_csv(DATA/"component_peaks.csv")})
    for label in peaks.legends[0].get_texts():
        if label.get_text()=="Peak displacement":
            label.set_text("Displacement at peak load")
    save(peaks,8)
    chu_records = pd.read_csv(DATA / "chu_jgj_cn_pairs.csv")["record"]
    save(experimental_parity(p, chu_records), 10)
    # Model lines in the two section-equilibrium examples must use current fit weights.
    ab=pd.read_csv(DATA/"section_examples.csv")
    fig=adapted_original(6,{"section_examples.csv":ab})
    max_line=max(ab[ab.id.isin(["A1000","B1000"])][["final_"+r+"_kN" for r in ROUTES]].to_numpy().max()/1000,18.)
    for ax in fig.axes:
        if np.isclose(ax.get_ylim()[1],18.) and max_line>18:ax.set_ylim(-.15,np.ceil(max_line/4)*4)
    save(fig,6);save(empiric(p),9);save(parity(p,"validation"),11);save(parity(p,"scale"),12)
    for number in [4,7]:
        filename=f"Fig{number:02d}_"+orig.NAMES[number]+".pdf";shutil.copyfile(ROOT/"assets"/filename,FIG/filename)
    save_supplement()


if __name__=="__main__":
    main()

