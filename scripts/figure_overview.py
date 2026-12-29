"""Figure 1 of the paper, from overview.npz and equilibrium.csv (run experiments_equilibrium.py first)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"dejavusans","font.size":9,"axes.labelsize":9,"axes.titlesize":9,"legend.fontsize":8,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"savefig.bbox":"tight","pdf.fonttype":42})
B,O,K,G_="#0072B2","#C04A00","#222222","#555555"
D=np.load("overview.npz"); E=pd.read_csv("equilibrium.csv"); E=E[E.problem=="T1"]; x,H,C,ts,a_=D["x"],D["H"],float(D["C"]),float(D["ts"]),float(D["a"]); lg=lambda q:np.log(q/(1-q))
fig,(a,b,c)=plt.subplots(1,3,figsize=(6.3,2.3),layout="constrained",width_ratios=[1.15,1,1])
a.axvspan(.5,2,color="#EDEDED",lw=0); a.plot(x,D["free"],color=G_,ls="--",lw=1.2)
for q in (x<.5,(x>.5)&(x<2),x>2): a.plot(x[q],D["r"][q],color=B,lw=1.5)
a.set(xlim=(-2.4,3.4),ylim=(0,.86),xlabel="$x$",ylabel="density at $t=1$"); a.set_xticks([-2,0,2]); a.set_yticks([0,.2,.4,.6,.8]); a.text(1.25,.79,"$A$",ha="center",va="center")
a.text(-2.3,.60,"without\nconstraint",color=G_,fontsize=8,va="center"); a.annotate("",(-.62,.265),(-1.25,.53),arrowprops=dict(arrowstyle="-",color=G_,lw=.7)); a.text(2.1,.44,"with\nconstraint",color=B,fontsize=8,va="center"); a.annotate("",(1.62,.245),(2.15,.37),arrowprops=dict(arrowstyle="-",color=B,lw=.7))
b.axhline(lg(.6)-lg(a_),color=K,ls=":",lw=1.2); s=np.linspace(0,.42,200); b.plot(ts+s,C*np.sqrt(s),color=O,ls="--",lw=1.4); b.plot(H[:,0],H[:,1],color=B,lw=1.5)
b.set(xlim=(0,6),ylim=(0,1.62),xlabel="time $t$",ylabel="multiplier $\\lambda(t)$"); b.set_xticks([0,2,4,6]); b.set_yticks([0,.5,1,1.5]); b.text(1.02,.62,"formula (i)",color=O,fontsize=8,va="center"); b.text(5.95,1.36,"equilibrium value",color=K,fontsize=8,ha="right",va="bottom"); b.text(3.4,1.13,"computed",color=B,fontsize=8,va="center")
r=np.geomspace(6e-3,.65,200); c.loglog(r,(r/(1-r))*(a_/(1-a_)),color=K,ls=":",lw=1.3); c.loglog(1-E.m,E.theta_T,"o",color=B,ms=4.2)
c.set(xlabel="admissible risk $1-m$",ylabel="jump ratio $\\theta$",xlim=(6e-3,.9),ylim=(2e-3,1)); c.text(.0075,.42,"computed",color=B,fontsize=8,va="center"); c.text(.035,.0075,"formula (iii)",color=K,fontsize=8,va="center")
fig.savefig("fig_overview.pdf")
