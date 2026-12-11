import numpy as np, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = r"C:\Users\otuya\OneDrive\Documents\001_manuscrip writing\010_ARIA_Threshold_Geometry"
z = np.load(os.path.join(ROOT,"002_model","results","master.npz"), allow_pickle=True)
phi, cstar = z["grid"], z["cstar_abs"]
lo, clo = float(phi[0]), float(cstar[0])
T, delta, Th_phi = 2.0, 1.5, 40.0
mu = np.log(2)/Th_phi
C0 = 404.0                      # threshold at phi = 0.15, non-carrier 10% level

def Cstar(p): return clo*(lo/p) if p < lo else float(np.interp(p, phi, cstar))

def run(lamT, r0, n=30, ramp=None, first=2):
    lam = lamT/T; ts = np.linspace(0,T,801); dt = np.diff(ts)
    x=0.0; peaks=[]; t=0.0
    for k in range(n):
        Cs = Cstar(0.15*np.exp(-mu*t))
        Cmax = (ramp if (ramp is not None and k < first) else r0)*C0
        C = Cmax*np.exp(-delta*ts/T)
        for d,Ct in zip(dt,C[:-1]): x += lam*(Ct/Cs - x)*d
        peaks.append(x); t += T
    return np.array(peaks)

f0 = {k: run(k,1.0)[0] for k in (0.5,1,2,4,8)}
print("first-cycle load at r0=1:", {k: round(v,3) for k,v in f0.items()})

fig, ax = plt.subplots(1,2, figsize=(9.6,3.9), dpi=300)
res = {}
for lamT,col in [(0.5,"#1f4e79"),(1.0,"#2e75b6"),(2.0,"#9dc3e6")]:
    p = run(lamT,1.3)/f0[lamT]
    ax[0].plot(np.arange(1,len(p)+1),p, marker="o", ms=3, lw=1.6, color=col, label=fr"$\lambda T$={lamT}")
    res[str(lamT)] = dict(peak=[float(v) for v in p], onset=next((i+1 for i,v in enumerate(p) if v>1),None),
                          at_risk=int((p>1).sum()),
                          exit=next((i+1 for i in range(1,len(p)) if p[i]<=1 and p[:i].max()>1),None))
ax[0].axhline(1,color="crimson",ls="--",lw=1.2); ax[0].set_xlabel("infusion number")
ax[0].set_ylabel(r"peak $L/L_c$"); ax[0].set_title("A  the at-risk window is early and closes", fontsize=9.5, loc="left")
ax[0].legend(fontsize=8, frameon=False)

fx = run(1.0,1.3)/f0[1.0]; tt = run(1.0,1.3,ramp=0.34)/f0[1.0]
ax[1].plot(np.arange(1,len(fx)+1),fx,color="#c00000",lw=1.8,label="fixed full dose")
ax[1].plot(np.arange(1,len(tt)+1),tt,color="#2e75b6",lw=1.8,ls="--",label="two 1/3 doses first")
ax[1].axhline(1,color="k",ls=":",lw=1.0); ax[1].set_xlabel("infusion number")
ax[1].set_ylabel(r"peak $L/L_c$"); ax[1].set_title("B  titration removes the first-cycle crossing", fontsize=9.5, loc="left")
ax[1].legend(fontsize=8, frameon=False)
plt.tight_layout()
fig.savefig(os.path.join(ROOT,"002_model","figures","Fig5_timing.png"),dpi=300)
fig.savefig(os.path.join(ROOT,"002_model","figures","Fig5_timing.pdf"))
for k,v in res.items():
    print(f"lamT={k}: first {v['peak'][0]:.2f} peak {max(v['peak']):.2f} onset {v['onset']} at_risk {v['at_risk']} exit {v['exit']}")
print("fixed first %.2f at risk %d | titrated first %.2f at risk %d ratio %.2f" % (fx[0],(fx>1).sum(),tt[0],(tt>1).sum(),tt[0]/fx[0]))
# window vs r0 at lamT=1
for r0 in (1.03,1.1,1.2,1.3,1.4,1.6):
    p=run(1.0,r0)/f0[1.0]
    print(f"  r0={r0}: onset {next((i+1 for i,v in enumerate(p) if v>1),None)} at_risk {int((p>1).sum())} exit {next((i+1 for i in range(1,len(p)) if p[i]<=1 and p[:i].max()>1),None)}")
json.dump(dict(T=T,delta=delta,Th_phi=Th_phi,C0=C0,f0={str(k):float(v) for k,v in f0.items()},
 window={k:dict(onset=v["onset"],at_risk=v["at_risk"],exit=v["exit"],first=v["peak"][0],last=v["peak"][-1]) for k,v in res.items()},
 fixed=dict(first=float(fx[0]),at_risk=int((fx>1).sum())),titrated=dict(first=float(tt[0]),at_risk=int((tt>1).sum()),ratio=float(tt[0]/fx[0]))),
 open(os.path.join(ROOT,"002_model","results","timing.json"),"w"),indent=1)
