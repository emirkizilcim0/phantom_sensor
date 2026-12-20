"""Examples chosen in manifest order. Simulator truth shown for evaluation only."""
from audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge,Patch
from matplotlib.lines import Line2D

p=np.load(OUT/'test_predictions.npz')
rows=read(OUT/'test.json')
y=p['target']
def mask(key):return check_geometry(p[key],y)[0]
main,other,old=map(mask,['primary','secondary','base'])
scenes=[];used=set()
for v in (main&old,other&~old,old&~(main|other)):
    ids=np.flatnonzero(v)
    if not len(ids):continue
    i=next((j for j in ids if j//8 not in used),ids[0])
    scenes.append(i);used.add(i//8)
fig,axes=plt.subplots(1,len(scenes),figsize=(5.2*len(scenes),6.1))
colors=['#2258a0','#06846d','#a05c22']
for ax,i,title in zip(np.atleast_1d(axes),scenes,['Both methods find the walker','Second sector recovers a miss','A miss after splitting']):
    name=rows[i//8]['name']
    bound=8
    with np.load(BASE/(name+'.npz')) as b:
        lo=b['origin']-b['s'];im=b['clear']<=0
        hi=lo+np.array(im.shape[::-1])*b['res']
        ax.imshow(im,cmap='Greys',alpha=.52,extent=[lo[0],hi[0],lo[1],hi[1]],origin='lower',interpolation='nearest')
    for key,c in zip(('primary','secondary','base'),colors):
        a,w,l,h=p[key][i];a=np.rad2deg(a)
        bound=max(bound,h+.5)
        ref=key=='base'
        ax.add_patch(Wedge((0,0),h,a-w/2,a+w/2,width=h-l,edgecolor=c,linestyle='--' if ref else '-',
                     facecolor='none' if ref else c+'30',lw=1.7))
    with np.load(BASE/(name+'_trip.npz')) as b:
        path=b['poses']-b['poses'][-1]
        ax.plot(*path.T,'o-',color='#263448',ms=4)
        ax.scatter(0,0,marker='s',s=42,c='#263448')
    for j,v in enumerate(p['ids'][i]):
        x,z=(v%24-11.5)*.6,(v//24-11.5)*.6
        ax.text(x,z,str(j+1),ha='center',va='center',size=8,bbox=dict(boxstyle='circle',fc='white',ec='#263448',lw=1))
    ax.scatter(*y[i],marker='*',s=270,edgecolors='white',color='#db371d',zorder=7)
    ax.set(xlim=(-bound,bound),ylim=(-bound,bound),xticks=[-6,-3,0,3,6],yticks=[-6,-3,0,3,6])
    ax.set_title(title,weight='bold',size=12)
    ax.set_xlabel(f'{name}    /    walk {i%8+1}    /    metres')
    ax.spines[:].set_visible(False)
    ax.grid(lw=.3,alpha=.35)
fig.suptitle('Transfer 26    |    Two search sectors with the same total area',fontsize=16,weight='bold')
fig.legend(handles=[Patch(fc=c+'30',ec=c,label=n) for c,n in zip(colors,['First sector','Second sector'])]+
    [Line2D([],[],c=colors[-1],ls='--',label='Original funnel')]+
    [Line2D([],[],c=c,marker=m,ls='',label=n,ms=10) for c,m,n in [
    ('#db371d','*','True walker'),('#263448','s','Robot at final stop'),('#263448','$1$','Ranked centers 1–3')]],
    loc='lower center',ncol=6,frameon=False)
fig.subplots_adjust(left=.04,right=.985,bottom=.21,top=.84,wspace=.14)
fig.savefig(Path(__file__).with_name('examples.png'),dpi=115)
