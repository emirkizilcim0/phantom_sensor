"""Post-test visual audit. True walls and walker positions are for the reader only."""
from audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from matplotlib.lines import Line2D

p=np.load(OUT/'test_predictions.npz')
rows=load(OUT/'test.json')
y=p['target']
def inside(name):
    a,w,l,h=p['intact_'+name].T
    r=np.linalg.norm(y,axis=1)
    return ((y[:,0]*np.cos(a)+y[:,1]*np.sin(a))>=r*np.cos(np.deg2rad(w/2)))&(r>=l)&(r<=h)
tight=inside('tight');wide=inside('wide')
chosen=[np.flatnonzero(mask)[0] for mask in (tight&wide,~tight&wide,~tight&~wide)]
fig,axes=plt.subplots(1,3,figsize=(13,6.1))
for ax,i,title in zip(axes,chosen,['Both include the walker','Only the wider one does','Both miss the walker']):
    name=rows[i//8]['name']
    with np.load(BASE/(name+'.npz')) as b:
        lo=b['origin']-b['s']
        im=b['clear']<=0
        hi=lo+np.array(im.shape[::-1])*b['res']
        ax.imshow(im,cmap='Greys',alpha=.55,extent=[lo[0],hi[0],lo[1],hi[1]],origin='lower',interpolation='nearest')
    for key,color in [('wide','#7856a8'),('tight','#00836e')]:
        a,w,l,h=p['intact_'+key][i]
        a=np.rad2deg(a)
        ax.add_patch(Wedge((0,0),h,a-w/2,a+w/2,width=h-l,fc=color+'25',ec=color,lw=1.8))
    with np.load(BASE/(name+'_trip.npz')) as t:
        robot=t['poses']-t['poses'][-1]
        ax.plot(*robot.T,'o-',color='#243447',ms=4)
        ax.scatter(0,0,marker='s',c='#243447',s=60)
    for j,v in enumerate(p['intact_T25'][i]):
        x,z=(v%24-11.5)*.6,(v//24-11.5)*.6
        ax.text(x,z,str(j+1),ha='center',va='center',size=8,bbox=dict(boxstyle='circle',fc='white',ec='#234',lw=1))
    ax.scatter(*y[i],marker='*',s=250,edgecolors='white',color='#ce420c',zorder=6)
    ax.set(xlim=(-8,8),ylim=(-10,6),xticks=[-6,-3,0,3,6],yticks=[-9,-6,-3,0,3])
    ax.set_title(title,weight='bold',size=12)
    ax.set_xlabel(f'{name}   /   walk {i%8+1}   /   metres')
    ax.spines[:].set_visible(False)
    ax.grid(lw=.35,alpha=.35)
fig.suptitle('Transfer 25     |     Where the hidden walker ended up',fontsize=16,weight='bold')
fig.legend(handles=[Line2D([],[],c=c,marker=m,ls=l,label=s,ms=10) for c,m,l,s in [
    ('#00836e','','-','Area-matched funnel'),('#7856a8','','-','High-coverage funnel'),
    ('#ce420c','*','','True walker'),('#243447','s','','Robot at final stop'),('#243447','$1$','','Ranked centers 1–3')]],
    loc='lower center',ncol=5,frameon=False)
fig.subplots_adjust(left=.04,right=.985,bottom=.21,top=.84,wspace=.14)
fig.savefig(Path(__file__).with_name('examples.png'),dpi=130)
