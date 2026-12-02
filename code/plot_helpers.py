"""Regenerate the manuscript figures from the experimental and numerical analysis inputs."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT/"data", ROOT/"figures"
ROUTES = ("CN","US","DIRECT")
PALETTE = {"CN":"#146B67","US":"#A65C23","DIRECT":"#4D6098"}
SHAPES = {"CN":"s","US":"^","DIRECT":"D"}
DASHES = {"CN":(0,(6,2)), "US":(0,(1.2,1.6)), "DIRECT":(0,(5,2,1,2))}
INK, GRAY, GRID = "#1A2A30","#516570","#DCE3E5"
W=6.30
NAMES={1:"research_pipeline",2:"experimental_statistics",3:"pearson_correlation",
       4:"six_templates",5:"parameter_coverage",6:"local_shear_reference",
       7:"fe_global_comparison",8:"fe_peak_comparison",9:"error_distribution",
       10:"source_oof_parity",11:"fe_validation_parity",12:"extrapolation_parity"}

FIELDS=[("fcu",r"$f_{cu}$","MPa"),("fc",r"$f_c$","MPa"),("ft",r"$f_t$","MPa"),
        ("fyv",r"$f_{yv}$","MPa"),("Asv1",r"$A_{sv,1}$","mm²"),("s",r"$s$","mm"),
        ("fa",r"$f_a$","MPa"),("bf",r"$b_f$","mm"),("tf",r"$t_f$","mm"),("hw",r"$h_w$","mm"),
        ("tw",r"$t_w$","mm"),("bc",r"$b_c$","mm"),("hc",r"$h_c$","mm"),("bb",r"$b_b$","mm"),
        ("hb",r"$h_b$","mm"),("n",r"$n$","—"),("V",r"$V$","kN")]
HKEYS=["bc","hc","bb","hb","bf","tf","hw","tw","fcu","fc","ft","V"]

def read(n):
    return pd.read_csv(DATA/n,encoding="utf-8-sig")

def configure():
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                         "font.size":8,"axes.labelsize":8.4,"axes.titlesize":9,"xtick.labelsize":8,"ytick.labelsize":8,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.75,
                         "pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"src-joint-shear",
                         "axes.edgecolor":GRAY,"axes.labelcolor":INK,"xtick.color":GRAY,"ytick.color":GRAY,
                         "text.color":INK,"legend.frameon":False,"legend.fontsize":8,
                         "mathtext.fontset":"stix","figure.facecolor":"white","path.simplify":False})

def style(ax,grid="y"):
    ax.tick_params(length=2.5,width=.68,pad=2.4)
    ax.set_axisbelow(True)
    if grid:ax.grid(axis=grid,color=GRID,lw=.47)

def title(ax,s):
    ax.set_title(s,loc="left",fontweight="bold",fontsize=8.8,pad=5)

def marker(shape,color,label,fill=None,ms=4):
    return Line2D([],[],ls="",marker=shape,ms=ms,mec=color,mfc=fill or color,mew=.9,label=label)

def line(color,ls,label,lw=1.3):
    return Line2D([],[],c=color,ls=ls,label=label,lw=lw)

def metrics(d,pred="ordinary_real_oof_kN",ref="observed_kN"):
    y=d[ref].to_numpy();p=d[pred].to_numpy();e=p-y
    return 1-(e@e)/sum((y-y.mean())**2),100*np.mean(abs(e/y))

def fmt(v):
    if v>=100:return f"{v:,.1f}".rstrip('0').rstrip('.')
    if v<1:return f"{v:.3f}".rstrip('0').rstrip('.') or "0"
    return f"{v:.2f}".rstrip('0').rstrip('.')

def fig02():
    reg=read("study_variables.csv")
    fig=plt.figure(figsize=(W,4.13));ax=fig.add_axes([.009,.080,.982,.865],xlim=(0,1),ylim=(-.72,17.05))
    ax.axis("off");coords=[.010,.135,.252,.435,.604]
    for x,s in zip(coords,["Variable","Unit","n","Observed range","Median"]):
        ax.text(x,16.75,s,ha="center" if x>.1 else "left",va="bottom",fontsize=8.1,weight="bold")
    ax.text(.825,16.75,"Within-variable position",ha="center",va="bottom",fontsize=8.1,weight="bold")
    for i,(field,label,unit) in enumerate(FIELDS):
        a=reg[field].dropna().to_numpy();lo,hi=min(a),max(a);q1,med,q3=np.quantile(a,[.25,.5,.75]);y=16-i
        if i in (3,6,11,15,16):ax.axhline(y+.49,color=GRID,lw=.6,xmin=.01,xmax=.99)
        color=PALETTE["CN"] if field=="V" else "#526F83"
        for x,st,alignment in zip(coords,[label,unit,str(len(a)),fmt(lo)+"–"+fmt(hi),fmt(med)],["left","center","center","center","center"]):
            ax.text(x,y,st,va="center",ha=alignment,fontsize=8.1,color=INK)
        norm=lambda v:.680+.308*(v-lo)/(hi-lo)
        ax.plot([norm(lo),norm(hi)],[y,y],lw=.65,color="#9DABAE")
        seq=np.arange(len(a));noise=((seq*37)%23/22-.5)*.41
        ax.scatter([norm(v) for v in a],y+noise,s=1.4,c="#9DAFB6",alpha=.55,edgecolors="none",zorder=2)
        ax.plot([norm(q1),norm(q3)],[y,y],color=color,lw=2.2,zorder=3,solid_capstyle="butt")
        ax.plot(norm(med),y,"o",ms=3.5,mfc="white",mec=INK,mew=.78,zorder=4)
    fig.text(.5,.025,"Points: individual values     Thick line: interquartile range     Open circle: median",
             ha="center",fontsize=8,color=GRAY)
    return fig

def heat_values():
    reg=read("study_variables.csv")
    a=reg[HKEYS].copy()
    for key in HKEYS:
        ignored=reg.proxy_fields.fillna("").map(lambda items:key in items.split(","))
        a.loc[ignored,key]=np.nan
    return a.corr(min_periods=3).to_numpy(),a.notna().astype(int).T.dot(a.notna().astype(int)).to_numpy()

def fig03():
    C,N=heat_values(); k=len(HKEYS)
    fig,ax=plt.subplots(figsize=(5.18,4.15));fig.subplots_adjust(left=.10,right=.862,top=.955,bottom=.10)
    cm=plt.get_cmap("RdBu_r").copy();cm.set_bad("#F0F2F3")
    im=ax.pcolormesh(np.arange(k+1)-.5,np.arange(k+1)-.5,np.ma.masked_invalid(C),cmap=cm,vmin=-1,vmax=1,
                     edgecolors="white",lw=.36)
    labels=[dict((f,s) for f,s,u in FIELDS)[f] for f in HKEYS]
    ax.set(xticks=range(k),xticklabels=labels,yticks=range(k),yticklabels=labels,ylim=(k-.5,-.5),aspect="equal")
    ax.tick_params(length=0,pad=2,labelsize=9)
    for spine in ax.spines.values():spine.set_visible(False)
    for i in range(k):
        for j in range(k):
            v=C[i,j]; label=str(N[i,j]) if i>=j else ("—" if not np.isfinite(v) else f"{v:.2f}".replace("-","−"))
            ax.text(j,i,label,ha="center",va="center",fontsize=7.9,color="white" if np.isfinite(v) and abs(v)>.61 else INK)
    cb=fig.colorbar(im,cax=fig.add_axes([.88,.218,.021,.59]),ticks=[-1,-.5,0,.5,1])
    cb.solids.set_rasterized(False)
    cb.ax.tick_params(labelsize=8);cb.set_label("Pearson r",labelpad=3)
    return fig

def interior_schematic(ax, geometry):
    """Section locations in a two-sided joint; both dimensions use the column depth."""
    if geometry.joint_location != "interior" or geometry.beam_type != "SRC":
        raise ValueError(f"Interior SRC joint expected for {geometry.name}")
    half_column = .5
    half_beam = .5 * geometry.beam_depth_mm / geometry.column_depth_mm
    ax.set(xlim=(-3.35, 3.35), ylim=(-1.12, 1.18), aspect="equal")
    ax.axis("off")
    member = dict(facecolor="#DCE6EB", edgecolor="#788B95", linewidth=.6)
    ax.add_patch(Rectangle((-half_column, -1.08), 1, 2.15, **member))
    ax.add_patch(Rectangle((-2.83, -half_beam), 5.66, 2*half_beam, **member))
    ax.add_patch(Rectangle((-half_column, -half_beam), 1, 2*half_beam,
                           facecolor="#F2F6F7", edgecolor=INK, linewidth=.75))
    for side in (-1, 1):
        x, y = side*half_column, side*half_beam
        ax.plot([x, x], [-half_beam-.10, half_beam+.10], color=PALETTE["US"], lw=1.2, ls="--")
        ax.plot([-.56, .56], [y, y], color=PALETTE["US"], lw=.90, ls="--")
    ax.plot([-.49, .49], [0, 0], c=PALETTE["CN"], lw=1.55)
    leader = dict(arrowstyle="-", color=GRAY, lw=.60, shrinkA=0, shrinkB=0)
    ax.annotate("Beam face", xy=(.5, half_beam), xytext=(1.57, .84),
                arrowprops=leader, ha="center", va="center", fontsize=8.0)
    ax.annotate("Midplane", xy=(.12, 0), xytext=(1.33, -.94),
                arrowprops=leader, ha="center", va="center", fontsize=8.0)
    ax.annotate("", xy=(0, half_beam+.03), xytext=(0, 1.14),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=.9, mutation_scale=7))
    ax.text(-.13, .90, "$N$", ha="right", va="center", fontsize=8.1)
    ax.text(-2.12, .83, f"$h_b$ = {geometry.beam_depth_mm:.0f} mm", ha="center",
            va="center", fontsize=7.8)
    for x, label in [(-1.58, r"$M_L,\,F_L$"), (1.64, r"$M_R,\,F_R$")]:
        ax.text(x, 0, label, ha="center", va="center", fontsize=8.4)

def fig06():
    h=read("AB_histories.csv"); d=read("section_examples.csv").set_index("id"); parts=read("AB_material_components.csv")
    fig=plt.figure(figsize=(W,4.85));gs=fig.add_gridspec(3,2,left=.099,right=.985,bottom=.133,top=.939,
                                                         height_ratios=[.80,1.12,.91],wspace=.23,hspace=.88)
    geometry = read("section_geometry.csv").set_index("case")
    for k, case in enumerate(["A1000", "B1000"]):
        specimen = geometry.loc[case]
        sch = fig.add_subplot(gs[0,k])
        bounds = sch.get_position(original=True)
        sch.set_position([bounds.x0, bounds.y0-.044, bounds.width, bounds.height+.044])
        interior_schematic(sch, specimen)
        title(sch, f"({'ab'[k]}) {case} · {specimen.parent_specimen} (interior)")
        ax=fig.add_subplot(gs[1,k]);style(ax)
        for rt in ROUTES:
            ax.axhline(d.loc[case,"final_"+rt+"_kN"]/1000,c=PALETTE[rt],ls=DASHES[rt],lw=.85)
        for kind,color,ds in [('interface',INK,'-'),('midplane','#687D85',(0,(4,1.4,1,1.4)))]:
            v=h[(h.case==case)&(h.series==kind)]
            ax.plot(v.drift_pct,v.shear_kN/1000,c=color,ls=ds,lw=1.3)
        v=h[(h.case==case)&(h.series=="interface")];p=v.loc[v.shear_kN.idxmax()]
        ax.plot(p.drift_pct,p.shear_kN/1000,"o",mec=INK,mfc="white",ms=4,zorder=5)
        ax.plot(3,d.loc[case,"original_3pct_face_kN"]/1000,marker="|",c=INK,ms=8,mew=1.05,zorder=4)
        ax.set(xlim=(0,6.1),ylim=(-.15,18),xticks=[0,1,2,3,4,5,6],yticks=[0,4,8,12,16])
        title(ax,f"({'cd'[k]}) {case}: section resultants")
        ax.tick_params(axis="x",labelbottom=False)
        if k==0:ax.set_ylabel("Shear (MN)",labelpad=3)
        ax.text(.49,.07,f"{p.shear_kN/1000:.3f} MN at {p.drift_pct:.2f}%",transform=ax.transAxes,ha='left',va='bottom',fontsize=8)
        low=fig.add_subplot(gs[2,k]);style(low)
        z=parts[parts.case==case]
        for col,cc,ds in [('concrete_kN','#245B79','-'),('structural_steel_kN','#AC642A','--'),('rebar_kN','#595E64',':')]:
            low.plot(z.drift_pct,z[col]/1000,c=cc,ls=ds,lw=1.27)
        low.set(xlim=(0,6.1),ylim=(-.4,9.25),xticks=range(7),yticks=[0,3,6,9],xlabel="Column-end drift (%)")
        if k==0:low.set_ylabel("Shear (MN)",labelpad=3)
        title(low,f"({'ef'[k]}) {case}: midplane components")
    upper=[line(INK,"-","Face"),line('#687D85',(0,(4,1.4,1,1.4)),"Midplane")]
    upper.extend(line(PALETTE[r],DASHES[r],r) for r in ROUTES)
    fig.legend(handles=upper,loc="center",bbox_to_anchor=(.55,.374),ncol=5,columnspacing=1.0,handlelength=1.65,handletextpad=.38)
    fig.legend(handles=[line('#245B79','-','Concrete'),line('#AC642A','--','Structural steel'),line('#595E64',':','Reinforcing bars')],
               loc="lower center",bbox_to_anchor=(.54,-.004),ncol=3,handlelength=1.8,handletextpad=.4,columnspacing=1.22)
    return fig

def fig08():
    d=read("component_peaks.csv")
    fig,ax=plt.subplots(figsize=(3.50,2.55));fig.subplots_adjust(left=.19,right=.965,top=.785,bottom=.20)
    style(ax,"x");y=np.arange(len(d))
    ax.axvline(0,lw=.9,c="#6B7A80")
    ax.scatter(d.force_error_pct,y-.13,s=23,marker="s",c=PALETTE["CN"],edgecolor=PALETTE["CN"],zorder=3)
    ax.scatter(d.u_error_pct,y+.13,s=26,marker="o",facecolor="white",edgecolor=PALETTE["US"],lw=1.1,zorder=3)
    ax.set(yticks=y,yticklabels=d.id,ylim=(len(d)-.5,-.5),xlim=(-6.4,20),xticks=[-5,0,5,10,15,20],
           xlabel="Signed difference from test (%)")
    ax.tick_params(axis='y',length=0)
    fig.legend(handles=[marker("s",PALETTE["CN"],"Peak load"),marker("o",PALETTE["US"],"Peak displacement","white")],
               loc="upper center",bbox_to_anchor=(.51,.975),ncol=2,handlelength=.9,columnspacing=1.0)
    return fig

def parity_panel(ax, d, groups, cap, limit, rt, r2_digits=3):
    style(ax, None)
    xx = np.array([0., limit])
    ax.plot(xx, xx, ls="-", lw=.80, color=GRAY, zorder=1)
    for ratio in [.8, 1.2]:
        ax.plot(xx, ratio*xx, ls=(0, (3, 2)), lw=.58, color="#AEB9BD", zorder=1)
    for rows, symbol, fill, area, edge_width, zorder in groups:
        if not rows.empty:
            ax.scatter(rows.observed_kN, rows.ordinary_real_oof_kN, s=area, marker=symbol,
                       edgecolor=PALETTE[rt], facecolor=fill, lw=edge_width, zorder=zorder)
    r2,m=metrics(d);ax.set(xlim=(0,limit),ylim=(0,limit),aspect='equal')
    ax.text(0,1.03,f"$R^2$ {r2:.{r2_digits}f}   MAPE {m:.2f}%",transform=ax.transAxes,ha="left",va="bottom",fontsize=7.9)
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=3,steps=[1,2,2.5,5,10]))
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=3,steps=[1,2,2.5,5,10]))
    ax.tick_params(labelsize=7.9)
    ax.text(0,1.19,cap,transform=ax.transAxes,ha="left",va="bottom",weight="bold",fontsize=8.7)
