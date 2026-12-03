import sys, pathlib as _pl
_r = next(p for p in _pl.Path(__file__).resolve().parents if (p / 'groundseg').is_dir()); sys.path.insert(0, str(_r / 'groundseg'))
from paths import SEMKITTI_ROOT, NUSCENES_ROOT, FIG_DIR, velo, label
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(17.5,6.4)); ax.set_xlim(0,17.5); ax.set_ylim(0,6.4); ax.axis('off')
boxes=[("1. Scan → grid","0.4 m cells; each\noccupied cell has\nweight Δ²; occupied\nfraction ρ"),
("2. Data term","points below cost β,\nabove cost α (β = 9α:\nlow quantile); log tail,\nor L-MCP + log floor"),
("3. Jump term","TV on neighbor\nheight differences;\nλ = ρ λ₀ × multiplier\n(chosen on training)"),
("4. Solve","heights in 4 cm steps;\nα-expansion via\nmax-flow; bounded\napproximation factor"),
("5. Label","ground if within\n−10/+12 cm of own\nor neighbor cell\nsurface")]
x=0.3; W=[3.0,3.4,3.1,3.1,2.8]
for (t,b),w in zip(boxes,W):
    ax.add_patch(FancyBboxPatch((x,2.5),w,3.5,boxstyle="round,pad=0.02,rounding_size=0.15",fc='#e8f0fb',ec='#2a7be4',lw=2.5))
    ax.text(x+0.22,5.55,t,fontsize=17,fontweight='bold',va='center'); ax.text(x+0.22,5.05,b,fontsize=13,va='top',linespacing=1.6)
    if x+w<16: ax.annotate('',xy=(x+w+0.38,4.25),xytext=(x+w+0.02,4.25),arrowprops=dict(arrowstyle='->',lw=2,color='#555'))
    x+=w+0.4
ax.add_patch(FancyBboxPatch((0.3,0.2),16.9,2.0,boxstyle="round,pad=0.02,rounding_size=0.15",fc='#fdeee6',ec='#f07a35',lw=2.5,ls='--'))
ax.text(0.52,1.85,"Theory (Sections 4 and 6.5)",fontsize=17,fontweight='bold',va='center')
ax.text(0.52,1.35,"two heights → exact minimum cut  ·  exact recovery conditions with one length scale ℓ(h)  ·  design rule: data penalty at least as concave as jump penalty",fontsize=12,va="center")
ax.text(0.52,0.9,"nested max-flow lower bound certifies global optimality  ·  under noise, flat regions sit at quantiles shifted by their neighbors' pull",fontsize=12,va="center")
ax.text(0.52,0.45,"every surface with jumps loses to a flat sheet above λ_c; a bounded data tail caps λ_c, so it needs a log floor",fontsize=12,va="center")
plt.savefig(FIG_DIR+'/fig_pipeline.png',dpi=110,bbox_inches='tight')
