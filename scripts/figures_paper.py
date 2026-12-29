"""Figure 2 of the paper (fig_siting.pdf) and Figure S1 of the supplement (fig_laws.pdf); run experiments_1d.py and experiments_siting.py first (data files in this folder).  Figure 1: figure_overview.py."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"dejavusans","font.size":9,"axes.labelsize":9,"axes.titlesize":9,"legend.fontsize":8,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"savefig.bbox":"tight","pdf.fonttype":42})
if "check_figure" not in globals(): check_figure=lambda *a,**k:None

B,O,G_,K="#0072B2","#C04A00","#00785A","#222222"
# Shows: fig_laws.pdf: Left, computed multiplier over the predicted square-root formula against time since activation, six runs; ratios approach 1. Right, L1 and W2 distance and outer trace against the admissible risk, two safe sets.
# Methods: fig_laws.pdf
# 1. All solutions computed with the shadow price search, with time steps graded from the activation time in the left panel.
# 2. Left: the predicted constant comes in closed form from the Gaussian unconstrained solution on the whole space; the steps start from the Gaussian density at the activation time.
# 3. Right: distances to the reflected solution, largest value over the time steps; the trace is integrated in time and summed over both ends of the set.
Z=np.load("onset_sps.npz"); cols=[B,O,G_,"#8A3C8F",K,"#8C6D00"]; mk=["o","s","^","D","v","P"]
fig,(a,b)=plt.subplots(1,2,figsize=(6.0,2.75),layout="constrained")
for i in range(6):
    T,L,C=Z[f"{i}_T"],Z[f"{i}_L"],float(Z[f"{i}_C"]); q=T>=(3e-5 if i==3 else 2e-4); T,L=T[q],L[q]; y=L/(C*np.sqrt(T)); tt=np.geomspace(T[0],T[-1],8); a.plot(T,y,color=cols[i],lw=1); a.plot(tt,np.interp(tt,T,y),mk[i],color=cols[i],ms=3.4)
a.axhline(1,color="#777777",ls="--",lw=1); a.set(xscale="log",xlabel="$t-t_*$",ylabel="$\\lambda(t)\\,/\\,(C_{\\mathrm{on}}\\sqrt{t-t_*})$",xlim=(1.5e-5,1.6e-2),ylim=(.955,1.004))
a.legend(handles=[Line2D([],[],color=cols[i],marker=mk[i],ms=3.4,lw=1,label=f"run {i+1}") for i in range(6)],loc="lower left",bbox_to_anchor=(-.01,-.02),ncols=1,handlelength=1.6,labelspacing=.25)
F=pd.read_csv("closing_sps.csv")
for st,g in F.groupby("set"):
    f=dict(mfc=None) if st==-1 else dict(mfc="white")
    for col,cc,mm in (("W2",O,"s"),("trace",G_,"^"),("L1",B,"o")): b.loglog(g.risk,g[col],mm+("-" if st==-1 else "--"),color=cc,ms=4.2 if col!="trace" else 5,lw=1.1,mfc=cc if st==-1 else "white")
b.set(xlabel="$1-m$",xlim=(6e-6,2e-1),ylim=(8e-6,2)); b.set_xticks([1e-5,1e-4,1e-3,1e-2,1e-1]); b.set_yticks([1e-5,1e-4,1e-3,1e-2,1e-1,1])
b.legend(handles=[Line2D([],[],color=O,marker="s",ms=4.2,lw=1.1,label="$W_2$ distance"),Line2D([],[],color=G_,marker="^",ms=5,lw=1.1,label="outer trace"),Line2D([],[],color=B,marker="o",ms=4.2,lw=1.1,label="$L^1$ distance")],loc="lower right")
fig.savefig("fig_laws.pdf"); check_figure(fig,"fig_laws.pdf",6.0,7); plt.close(fig)

# Shows: fig_siting.pdf: Left, map of the final density with region boundaries and demand centre. Middle, reliability against time for the model with decision-dependent uncertainty, the model without it, and simulated vehicles. Right, expected cost against required reliability.
# Methods: fig_siting.pdf
# 1. Solutions on a 120 by 120 mesh computed with the shadow price search up to time 3.
# 2. The model without decision-dependent uncertainty never sees its constraint as active, so it is the unconstrained solution; its true reliability is shown.
# 3. Simulated vehicles move at random and accept moves by a rule that uses only the multiplier; circles are averages over 10 runs of 50000 vehicles.
# 4. Right: one solution for each required reliability; two single points show the other models.
Q=np.load("siting.npz"); n=int(Q["n"]); h=float(Q["h"]); HD,HE,rec,fro=Q["HD"],Q["HE"],Q["rec"],Q["fro"]; w=h*h; cst=lambda r:np.sum(w*Q["V"]*r); rel=lambda r:np.sum(w*Q["p"]*r)
fig,(a,b,c)=plt.subplots(1,3,figsize=(6.4,2.35),layout="constrained",width_ratios=[1.05,1,1])
im=a.imshow(Q["rD"].reshape(n,n).T,origin="lower",extent=(-3,3,-3,3),cmap="Blues",vmin=0); th=np.linspace(0,2*np.pi,200)
for R_ in (1,2): a.plot(R_*np.cos(th),R_*np.sin(th),color="#333333",lw=.8)
a.plot(2,1,"x",color="#C04A00",ms=6,mew=1.6); a.set(xlabel="$x_1$",ylabel="$x_2$"); a.set_xticks([-2,0,2]); a.set_yticks([-2,0,2]); cb=fig.colorbar(im,ax=a,location="top",shrink=.9,pad=.02); cb.set_label("density")
b.plot(HD[:,0],HD[:,2],color=B,lw=1.4,label="DDU"); b.plot(HE[:,0],HE[:,2],color="#555555",lw=1.2,ls="--",label="EXO"); b.plot(rec[1:,0],rec[1:,1],"o",color=O,ms=3,mfc="white",mew=.9,label="simulated vehicles"); b.set(xlabel="time $t$",ylabel="reliability",xlim=(0,3.05),ylim=(.6,.97)); b.set_xticks([0,1,2,3]); b.set_yticks([.6,.7,.8,.9]); b.annotate("DDU",(1.6,.857),ha="center",va="bottom",color=B,fontsize=8); b.annotate("EXO",(1.75,.70),ha="left",va="bottom",color="#444444",fontsize=8); b.annotate("simulated vehicles",(1.75,.835),ha="center",va="top",color=O,fontsize=8)
c.plot(fro[:,2],fro[:,1],"o-",color=B,ms=3.6,lw=1.3,label="DDU"); c.plot(rel(Q["rE"]),cst(Q["rE"]),"s",color="#555555",ms=5,mfc="white",mew=1.2,label="EXO"); c.plot(rel(Q["full"]),cst(Q["full"]),"D",color=G_,ms=5,label="HARD"); c.set(xlabel="reliability",ylabel="expected cost",xlim=(.59,.98),ylim=(.35,1.5)); c.set_xticks([.6,.7,.8,.9]); c.legend(loc="upper left")
fig.savefig("fig_siting.pdf"); check_figure(fig,"fig_siting.pdf",6.4,7); plt.close(fig)
