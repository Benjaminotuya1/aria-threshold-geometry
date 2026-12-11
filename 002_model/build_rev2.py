import docx, os
from docx.shared import Cm, Pt
from copy import deepcopy
from docx.text.paragraph import Paragraph

ROOT = r"C:\Users\otuya\OneDrive\Documents\001_manuscrip writing\010_ARIA_Threshold_Geometry"
SRC  = os.path.join(ROOT, "003_manuscript", "01_Manuscript.docx")
DST  = os.path.join(ROOT, "003_manuscript", "01_Manuscript_Rev2.docx")
d = docx.Document(SRC)

def set_text(par, text):
    for r in list(par.runs):
        r._element.getparent().remove(r._element)
    par.add_run(text)

def find(t):
    for p in d.paragraphs:
        if p.text.strip().startswith(t): return p
    raise KeyError(t)

set_text(d.paragraphs[0], "Percolation of the amyloid-replaced arteriolar wall sets the antibody "
        "concentration that causes ARIA-E: a minimal transport model calibrated on three published thresholds")

abs_new = ("Amyloid-related imaging abnormalities with edema (ARIA-E) are the dose-limiting toxicity of "
"anti-amyloid immunotherapy, and the peak concentration at which the 10% risk level is reached differs "
"threefold between APOE genotypes: 404, 308 and 118 ug/mL. We ask whether that threshold is a property of the "
"vessel wall rather than an unexplained covariate. Each arteriole is treated as a polar annulus in which "
"amyloid replaces a fraction phi of the wall, and the conductance of the surviving matrix is solved by finite "
"volumes on 210 wall states spanning five thicknesses and three deposit sizes. A steady balance between "
"antibody-driven production of immune complexes and their drainage makes the threshold proportional to "
"G(phi)/phi. The kernel collapses onto a single curve over a 2.7-fold range of thickness and is unchanged by "
"log-normal deposit sizes. The contour halves every 0.10 of replacement, and the three genotype thresholds "
"fall on it in the right order at approximately the right spacing under a burden ladder of 0.15, 0.21 and "
"0.34, with one calibrated constant and no genotype term. The same geometry predicts loss of a closed matrix "
"ring at 0.28 to 0.51 replacement, which separates ARIA-H from ARIA-E. A first-order time axis reproduces the "
"observed structure of ARIA-E: risk is confined to an early window that closes as the wall unloads, and two "
"sub-therapeutic doses lower the first-cycle load to a quarter of the fixed-dose value. A gradient-boosted "
"emulator of the solve ranks burden first and thickness nearly irrelevant. The measurement that would settle "
"the remaining ambiguity is stated.")
ap = d.paragraphs[6]; set_text(ap, abs_new)

h36   = find("3.6 An emulator")
disc  = find("4. Discussion")
i36 = next(i for i,q in enumerate(d.paragraphs) if q.text.strip().startswith('3.6 An emulator'))
bpar  = d.paragraphs[i36+1]
assert not bpar.text.startswith("3.6")

def place(text, tpl, italic=False, size=None):
    np_ = deepcopy(tpl._p)
    disc._p.addprevious(np_)
    par = Paragraph(np_, tpl._parent)
    set_text(par, text)
    for r in par.runs:
        if italic: r.italic = True
        if size: r.font.size = Pt(size)
    return par

place("3.7 The geometry also fixes when, and the timing measures drainage", h36)
place("The contour is a steady-state statement: it gives the concentration a wall tolerates, not the time "
"taken to reach that load. One first-order equation closes the gap without new data. Write x = L/L_c and "
"D(t) = phi(t) C(t) / G(phi(t)), each divided by its value at the calibration point, so that "
"dx/dt = lambda [D(t) - x], with lambda the drainage rate of the surviving matrix. Three consequences follow "
"from the same geometry, and none of them requires a new measurement.", bpar)
place("First, dosing intermittently changes the peak, not the contour. Because the antibody decays between "
"infusions, the peak complex load is a fraction of the steady-state value: 0.19 to 0.35 of it across "
"lambda T from 0.5 to 8, where T is the dosing interval. A patient therefore tolerates a higher peak than a "
"continuous infusion of the same time-averaged dose would allow, and the size of that allowance is set by "
"drainage rather than by potency.", bpar)
place("Second, the at-risk window closes by itself, because treatment unloads the wall it is leaking "
"through. As vascular amyloid is removed, phi falls, the tolerated concentration rises, and D falls even at a "
"fixed dose. At a dose 30% above the calibrated threshold the window runs about 22 infusions, or 44 weeks, "
"when lambda T = 1, and about 12 infusions when lambda T = 2 (Fig. 5A). This reproduces the shape reported in "
"the phase 3 programmes, in which events concentrate in the first months and incidence falls with continued "
"dosing. The statement is falsifiable: if a programme reports no fall in incidence after six months at a "
"constant dose, then either the wall is not being unloaded or drainage is slower than the dosing interval.",
 bpar)
place("Third, titration is explained rather than assumed. Two doses at one third of the maintenance dose "
"lower the first-cycle load to 0.26 of the fixed-dose value and delay the crossing by two cycles, but they do "
"not remove it (Fig. 5B). That is the arithmetic behind the clinical observation that step-up schedules "
"reduce ARIA-E without abolishing it, and it is the same statement as section 4.2, now with a number "
"attached.", bpar)
place("The limit belongs to this section rather than to the model. The time axis is first order, the "
"drainage rate lambda and the clearance half-life of vascular amyloid are swept rather than measured, and no "
"between-patient heterogeneity is carried. What the dynamics does contribute is a way to read one of those "
"quantities off a published onset distribution: the length of the at-risk window is set by the product of "
"them, so a Kaplan-Meier curve of ARIA-E onset is also a measurement of how fast the wall is being unloaded.",
 bpar)

fp = place("", bpar); fp.alignment = 1
fp.add_run().add_picture(os.path.join(ROOT, "002_model", "figures", "Fig5_timing.png"), width=Cm(16))
cp = place("Figure 5. The timing axis. (A) Peak complex load per cycle at a fixed dose 30% above the "
"calibrated threshold, for three values of the dimensionless drainage rate lambda T. The at-risk window "
"shortens as drainage accelerates and closes as vascular amyloid is removed. (B) Two doses at one third of "
"the maintenance dose lower the first-cycle load to 0.26 of the fixed-dose value and delay, but do not "
"remove, the crossing.", bpar, italic=True, size=9)
cp.alignment = 1

f4 = find("Figure 4.")
np2 = deepcopy(f4._p); f4._p.addnext(np2)
par = Paragraph(np2, f4._parent)
set_text(par, "Figure 5. The timing axis: a fixed dose 30% above threshold produces an at-risk window of about "
"22 infusions when lambda T = 1 and about 12 when lambda T = 2; two one-third doses lower the first-cycle "
"load to 0.26 of the fixed-dose value.")

d.save(DST)
print("saved", os.path.getsize(DST))

