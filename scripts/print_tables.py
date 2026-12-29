"""Print the numbers of Tables 2 and 3 of the paper, Tables S1 to S4 of the supplement and the domain-size test from the raw outputs in this folder.  No solver run is needed."""
import pandas as pd, numpy as np
pd.set_option("display.width",200); pd.set_option("display.max_columns",30); pd.set_option("display.max_colwidth",70); rd=lambda f:pd.read_csv(f+".csv")
def show(title,d,fmt="{:.3e}".format): print("\n"+title); print(d.to_string(index=False,float_format=fmt))
j=rd("joint_refinement"); d=rd("joint_refinement_2d")
show("Table 2, T1 and T2 (errors; then largest eta, optimality-gap bound and balance residual; jump error)",j[["prob","h","tau","L1","lam","tstar","eta","gap","balance","jump"]])
show("Table 2, D",d[["h","tau","L1","lam","tstar","gap","balance"]])
for n,g in j.groupby("prob"): print("observed order of the L1 error, first to last mesh,",n,round(np.log2(g.L1.iloc[0]/g.L1.iloc[-1])/(len(g)-1),3))
show("Table S1 (largest error of lambda, number of steps after the activation)",rd("graded_steps"),"{:.4f}".format)
e=rd("efficiency"); show("Table S2 (seconds; subproblems (trials); inner Newton iterations)",e[["dim","N","sps","trials","newton","bis","bis_trials","da","da_trials","con"]],"{:.4f}".format)
show("Table S2, recorded residuals and difference to the conic solver",e[["dim","N","eta","gap","balance","con_L1","con_dlam"]])
show("Table S3",rd("alternatives"),"{:.4f}".format)
o=rd("onset_sps"); o["ratio_start"]=o.ratio_s1/o.C_exact; o["ratio_end"]=o.ratio_s2/o.C_exact
show("Table 3 (C_exact, tstar_exact: whole-space reference values)",o[["run","tstar_exact","C_exact","C_err","ratio_start","ratio_end","a0","a0_err"]],"{:.5f}".format)
show("Probability level close to one",rd("closing_sps")[["set","risk","L1ratio","W2","traceratio","order","maxtrials"]],"{:.6f}".format)
show("Table S4",rd("siting"),"{:.3f}".format); show("Domain-size test",rd("domain_size"))
x=rd("proximal"); show("Table S5 (gap to the equilibrium, multiplier, relative entropy to rho_lambda; exact optimal transport)",x[x.k<=8][["n","tau","k","t","gap","lam","bound"]],"{:.6f}".format)
show("Table S5, bottom part (t=1)",x[(abs(x.t-1)<1e-9)&(x.n==120)][["tau","gap"]],"{:.4f}".format)
show("Equilibrium (closed form or scalar equation against the multiplier of SPS at T=12)",rd("equilibrium"),"{:.7f}".format)
