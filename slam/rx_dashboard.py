"""Pygame operator console. Rendering and scenario controls only."""
import time
import numpy as np
import phantom_theme as th

# Phantom Sensor dark neon theme (phantom_theme.py). INK is the main text colour, CARD the card fill.
INK=th.hexc(th.TEXT)
MUTED=th.hexc(th.SUB)
DIMC=th.hexc(th.DIM)
LINE=th.hexc(th.EDGE)
BLUE=th.hexc(th.CYAN)
TEAL=th.hexc(th.MINT)
PURPLE=th.hexc(th.MAGENTA)
WHITE='#FFFFFF'
CARD=th.hexc(th.CARD)
CARD_HI=th.hexc(th.CARD_HI)
BG=th.hexc(th.NIGHT)
HEAD=th.hexc(th.VOID)
RED=th.hexc(th.ALERT)
MODES=('default','t10','temporal','mobile','t26')
LABELS=tuple(th.MODEL_NAMES[k] for k in MODES)

class Dashboard:
    def __init__(self,window,size):
        self.w=window
        self.pg=window.pg
        self.s=window.sim
        self.screen=window.screen
        self.size=size
        self.fonts={}
        self.shapes={}
        self.glyphs={}
        self.markers={}
        self.faces=[self.pg.font.match_font('segoeuisemibold,segoeui,arial'),
                    self.pg.font.match_font('segoeui,arial',bold=True)]
        self.actions=[]
        self.page='Decisions'
        self.placement=None
        self.motion='Walk'
        self.presentation=False
        self.heat=True
        self.focus=False
        self.history=True
        self.note=''
        self.until=0
        self.pointer=(0,0)
        self.edit_layer=None
        self.annotations=[]
        self.logo=None
        self.t0=time.monotonic()

    @property
    def compare(self):
        return getattr(self.s.walk_assist,'compare',None)

    def font(self,n,bold=False):
        k=(n,bold)
        if k not in self.fonts:self.fonts[k]=self.pg.font.Font(self.faces[int(bold)],n)
        return self.fonts[k]

    def text(self,x,y,label,n=15,color=INK,bold=False,align='left',limit=None):
        f=self.font(n,bold)
        if limit and f.size(label)[0]>limit:
            while label and f.size(label+'…')[0]>limit:label=label[:-1]
            label+='…'
        key=(label,n,bold,color)
        if key not in self.glyphs:
            if len(self.glyphs)>=512:self.glyphs.clear()
            self.glyphs[key]=f.render(label,True,self.pg.Color(color))
        img=self.glyphs[key]
        rect=img.get_rect()
        setattr(rect,'centerx' if align=='center' else align,int(x))
        rect.centery=y
        self.screen.blit(img,rect)

    def box(self,rect,fill=CARD,r=10,border=None):
        pg=self.pg
        rect=pg.Rect(rect)
        if min(rect.size)<=0:return
        if not r:
            pg.draw.rect(self.screen,fill,rect)
            return
        # Smooth rounded corners once per shape. Cache common card and button sizes.
        key=(rect.size,fill,r,border)
        if key not in self.shapes:
            if len(self.shapes)>256:self.shapes.clear()
            image=pg.Surface((rect.width*3,rect.height*3),pg.SRCALPHA)
            image.fill((*pg.Color(fill)[:3],0))
            pg.draw.rect(image,fill,image.get_rect(),border_radius=r*3)
            if border:pg.draw.rect(image,border,image.get_rect(),3,border_radius=r*3)
            self.shapes[key]=pg.transform.smoothscale(image,rect.size)
        self.screen.blit(self.shapes[key],rect)

    def button(self,x,y,width,label,action,on=False,h=34,disabled=False,accent=BLUE):
        rect=self.pg.Rect(x,y,width,h)
        hover=rect.collidepoint(self.pointer) and not disabled
        fill=accent if on and not disabled else CARD_HI if hover else CARD
        tab=action.startswith('page:') and width==146
        if tab:
            self.box(rect,CARD_HI if on or hover else BG,0)
            self.box((x,y+h-2,width,2),accent if on else LINE,0)
        elif action.startswith('mode:'):
            self.box(rect,accent if on else CARD_HI if hover else CARD,3)
            if on:self.box((x,y+h-3,width,3),PURPLE,0)
        elif y==19 and action!='add':
            self.box(rect,CARD_HI if hover else HEAD,2)
        else:
            self.box(rect,fill,4,None if on else (accent if hover else LINE))
        self.text(rect.centerx,rect.centery,label,14,DIMC if disabled else BLUE if on and tab else HEAD if on else INK,True,'center',width-6)
        if not disabled:self.actions.append((rect,action))

    def notify(self,msg):
        self.note=msg
        self.until=time.monotonic()+3

    def truth(self):
        return self.w.show_truth and not self.presentation

    def world(self,pos):
        pose=self.w.view_pose
        if pose is None:pose=np.r_[self.s.out['robot'],self.s.out['heading']]
        a=np.pi/2-pose[2] if self.w.heading_up else 0.
        u=(np.asarray(pos)-self.size/2)*[1,-1]*(2*self.w.args.view/self.size)
        return pose[:2]+u@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])

    def select(self,mode):
        if self.compare is None:
            self.notify('Model switching needs the multi tracker and search weights')
            return
        self.w.cached_scene=None
        self.s.walk_assist.select(mode)
        self.s.walk_assist.display(self.s.t,self.s.out['robot'],self.s.fusion,self.s.out)
        self.w.detail=False
        self.w.args.search_model=mode
        self.page='Decisions'
        key,version,method=th.MODEL_INFO[mode]
        self.notify(f'{th.MODEL_NAMES[mode]}   ·   {method}    /    {version}    /    {key}')

    def edit(self,i,xy=None,behavior=None):
        self.w.cached_scene=None
        try:self.s.edit_person(i,xy,behavior or self.motion)
        except ValueError as exc:
            self.notify(str(exc))
            return
        self.placement=None
        self.w.paused=False
        self.notify(f'Person {i+1} '+('removed' if xy is None else 'updated')+'   /   New listen')

    def action(self,act):
        s=self.s
        key,_,arg=act.partition(':')
        if key=='mode':self.select(arg)
        elif key=='page':
            self.page=arg
            if arg=='People':self.w.show_truth=True
            self.placement=None
            self.w.detail=arg=='Signals'
        elif key=='show':
            self.presentation=not self.presentation
            self.placement=None
            self.w.detail=False
            self.page='Decisions'
        elif key=='truth':
            self.w.show_truth=not self.w.show_truth
            if not self.w.show_truth and self.page=='People':self.page='Decisions'
            self.placement=None
        elif key=='brightness':
            self.w.chart.day=not self.w.chart.day
        elif key=='heat':self.heat=not self.heat
        elif key=='focus':
            self.focus=not self.focus
            if self.focus:self.notify('Orbit priority cells appear during an active search. The funnel stays visible.')
        elif key=='stops':self.history=not self.history
        elif key=='reset':
            if self.compare:
                self.w.cached_scene=None
                s.scene_changed()
                self.w.paused=False
                self.notify('Listening history cleared')
        elif key=='motion':self.motion=arg
        elif key in ('move','add'):
            self.w.detail=False
            self.page='People'
            self.w.show_truth=True
            if key=='add':
                self.placement=next((i for i,on in enumerate(s.mask()) if not on),None)
                if self.placement is None:self.notify('All slots occupied. Remove someone first.')
            else:
                self.placement=int(arg)
                self.motion=s.behaviors[self.placement]
        elif key=='remove':self.edit(int(arg))
        elif key=='cycle':
            i=int(arg)
            behavior={'Walk':'Still','Still':'Breathe','Breathe':'Walk'}[s.behaviors[i]]
            self.edit(i,s.walks[i][int(s.t*100)%len(s.person)],behavior)
        elif key=='cancel':self.placement=None

    def click(self,pos,button=1):
        if button==1:
            for r,action in reversed(self.actions):
                if r.collidepoint(pos):
                    self.action(action)
                    return
        if pos[0]>=self.size or self.presentation or self.w.detail or self.w.args.demo:return
        if self.placement is not None:
            if button==1:self.edit(self.placement,self.world(pos))
            elif button==3:self.placement=None
        elif self.truth() and button in (1,3):
            p=self.world(pos)
            for q in self.s.out.get('people_truth',[]):
                if np.linalg.norm(q['xy']-p)<max(.24,32*self.w.args.view/self.size):
                    self.action(('move:' if button==1 else 'remove:')+str(q['slot']))
                    break

    def draw_contours(self,heat,funnel,edge,center):
        """Search area cut from the Lunar (T26) heatmap: the most likely cells with the funnel's own area, and a
        brighter core holding half the probability. On saved T26 test walks the area held the walker 82% of the
        time vs 66% for the funnel (docs/reports/heatmap_display_2026-12-20). Drawing only."""
        from models.heat_contours import regions,funnel_area
        pg,k=self.pg,10
        area,core=regions(heat,funnel_area(funnel))
        self.contour=(area.sum()*.36,core.sum()*.36)
        rgba=np.zeros((24*k,24*k,4),np.uint8)
        for mask,fill,line in ((area,(168,92,255,46),(206,168,255,230)),(core,(255,92,180,92),(255,150,205,255))):
            m=np.kron(mask.reshape(24,24)[::-1],np.ones((k,k),bool))
            inner=m.copy()
            inner[1:-1,1:-1]=m[1:-1,1:-1]&m[:-2,1:-1]&m[2:,1:-1]&m[1:-1,:-2]&m[1:-1,2:]
            rgba[m]=fill
            rgba[m&~inner]=line
        surf=pg.Surface((24*k,24*k),pg.SRCALPHA)
        pg.surfarray.pixels3d(surf)[:]=rgba[...,:3].transpose(1,0,2)
        pg.surfarray.pixels_alpha(surf)[:]=rgba[...,3].T
        surf=pg.transform.smoothscale(surf,(edge,edge))
        if self.w.heading_up:
            surf=pg.transform.rotate(surf,90-np.degrees(self.w.view_pose[2]))
        self.screen.blit(surf,surf.get_rect(center=center))

    def layers(self,rel,world,search):
        self.contour=None
        if self.placement is not None and self.truth():
            # Operator-only placement preview, never fed to SLAM.
            n=int(np.sqrt(len(world)))
            mask=self.s.plan.known_free(world)&(self.s.plan.clearance(world)>.4)
            overlay=self.pg.Surface((n,n),self.pg.SRCALPHA)
            overlay.fill((15,200,161,0))
            self.pg.surfarray.pixels_alpha(overlay)[:]=mask.reshape(n,n).T*88
            self.screen.blit(self.pg.transform.smoothscale(overlay,(self.size,self.size)),(0,0))
        self.focus_area=None
        if search.get('active') and self.focus and search['policy']=='mobile':
            from models import walk_sensing as ws
            import torch
            # Use the same standalone budget as the offline study, even with a tracker override.
            f=ws.sector(search['heat'],search['standalone_regions'][0]-search['origin'])
            area=np.deg2rad(f['width_deg'])*(f['far']**2-f['near']**2)/2
            count=int(.7*area/.36)
            ids=torch.as_tensor(search['heat']).flatten().argsort(descending=True)[:count].numpy()
            corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.3
            cells=ws.XY[ids,None]+search['origin']+corners
            overlay=self.pg.Surface((self.size,self.size),self.pg.SRCALPHA)
            for points in self.w.px(rel(cells.reshape(-1,2))).reshape(-1,4,2):
                self.pg.draw.polygon(overlay,(0,112,210,150),points)
            self.screen.blit(overlay,(0,0))
            self.focus_area=len(ids)*.36
        elif search.get('active') and self.heat:
            p=np.asarray(search['heat'])
            heat=self.pg.Surface((24,24),self.pg.SRCALPHA)
            heat.fill((107,58,222,0))
            self.pg.surfarray.pixels_alpha(heat)[:]=(151*np.sqrt(p/p.max().clip(1e-12))).reshape(24,24)[::-1].T.astype('uint8')
            edge=max(1,round(self.size*7.2/self.w.args.view))
            heat=self.pg.transform.smoothscale(heat,(edge,edge))
            if self.w.heading_up:
                heat=self.pg.transform.rotate(heat,90-np.degrees(self.w.view_pose[2]))
            center=self.w.px(rel(search['origin']))[0]
            self.screen.blit(heat,heat.get_rect(center=center))
            if search.get('sectors'):self.draw_contours(p,search['sectors'][0],edge,center)
        if self.history and self.compare and self.compare.stops:
            points=self.w.px(rel(list(self.compare.stops)))
            for i,point in enumerate(points):
                at=tuple(np.rint(point).astype(int))
                if i:self.pg.draw.aaline(self.screen,TEAL,points[i-1],point)
                self.marker(at,TEAL,'stop')
                self.text(at[0]-21,at[1]-20,str(i+1),15,TEAL,True,'center')

    def marker(self,xy,color,kind):
        pg=self.pg
        key=(kind,color)
        if key not in self.markers:
            surf=pg.Surface((160,160),pg.SRCALPHA)
            if kind=='person':
                pg.draw.circle(surf,HEAD,(80,80),74)
                pg.draw.circle(surf,WHITE,(80,80),68)
                pg.draw.circle(surf,color,(80,80),60)
                pg.draw.circle(surf,HEAD,(80,58),17)
                pg.draw.rect(surf,HEAD,(50,82,60,34),border_radius=16)
            else:
                pg.draw.circle(surf,HEAD,(80,80),64,18)
                pg.draw.circle(surf,color,(80,80),60,9)
            self.markers[key]=pg.transform.smoothscale(surf,(40,40))
        self.screen.blit(self.markers[key],(round(xy[0])-20,round(xy[1])-20))

    def robot_icon(self,angle):
        # A compact heading pointer with a dark keyline stays readable on newly scanned floor.
        pg=self.pg
        surf=pg.Surface((272,272),pg.SRCALPHA)
        center=np.array([136,136])
        forward=np.array([np.cos(angle),-np.sin(angle)])
        normal=np.array([-forward[1],forward[0]])
        for radius,fill in ((87,(69,226,255,58)),(67,HEAD),(57,BLUE),(43,HEAD)):
            pg.draw.circle(surf,fill,center,radius)
        pg.draw.circle(surf,WHITE,center,17)
        pg.draw.polygon(surf,HEAD,[center+forward*126,center+forward*70+normal*37,center+forward*70-normal*37])
        pg.draw.polygon(surf,BLUE,[center+forward*115,center+forward*76+normal*25,center+forward*76-normal*25])
        self.screen.blit(pg.transform.smoothscale(surf,(68,68)),(self.size//2-34,)*2)

    def callouts(self,rel):
        """Separate ground truth, track and signal labels even if the markers coincide."""
        pg=self.pg
        walk=self.s.out.get('walk',{})
        items=[]
        if self.truth():
            for q in self.s.out['people_truth']:
                xy=self.w.px(rel(q['xy']))[0]
                if not (0<xy[0]<self.size and 60<xy[1]<self.size):continue
                label='visible' if q['status']=='LoS' else 'hidden'
                color=TEAL if q['status']=='LoS' else RED
                self.marker(xy,color,'person')
                items.append((xy,f"Actual P{q['slot']+1}   ·   {label}   ·   {q['dist']:.1f} m",color))
        items.extend(self.annotations)
        occupied=[pg.Rect(387,387,66,66)]
        centers=[pt for pt,_,_ in items]+[self.w.px(rel(self.s.tx[:2]))[0]]
        if walk.get('active'):centers.extend(self.w.px(rel(walk['regions'])))
        occupied.extend(pg.Rect(x-20,y-20,40,40) for x,y in centers)
        if self.placement is not None or self.focus_area is not None:occupied.append(pg.Rect(14,66,630,40))
        for (x,y),text,color in items:
            if not (0<=x<self.size and 0<=y<self.size):continue
            width=self.font(14,True).size(text)[0]+26
            candidates=[]
            for shift in (0,-35,35,-70,70,-105,105):
                for left in (x+25,x-width-25):
                    rect=pg.Rect(round(left),round(y+shift-14),width,28)
                    rect.clamp_ip(pg.Rect(8,66,824,716))
                    overlap=sum(rect.clip(box).width*rect.clip(box).height for box in occupied)
                    candidates.append((overlap,rect))
            rect=min(candidates,key=lambda pair:pair[0])[1]
            occupied.append(rect.inflate(6,6))
            endpoint=rect.midleft if x<rect.centerx else rect.midright
            delta=np.asarray(endpoint)-[x,y]
            start=np.array([x,y])+delta*min(1.,18./max(1.,np.linalg.norm(delta)))
            pg.draw.aaline(self.screen,color,start,endpoint)
            self.box(rect,HEAD,4)
            self.box((rect.x,rect.y,3,rect.height),color,0)
            self.text(rect.centerx,rect.centery,text,14,INK,True,'center')

    def map_controls(self,rel):
        if self.w.caption:return
        if self.presentation:
            self.button(16,14,112,'Exit show   V','show')
        else:
            self.box((14,12,812,48),HEAD,5)
            self.box((14,12,3,48),PURPLE,0)
            self.button(21,19,116,'+  Add person','add',True,disabled=self.w.args.demo)
            for x,width,label,key,on in ((144,91,'Truth   T','truth',self.truth()),
                                          (241,88,'Heatmap','heat',self.heat),
                                          (335,71,'Stops','stops',self.history),
                                          (412,96,'Clear stops','reset',False),
                                          (514,100,'Orbit focus','focus',self.focus),
                                          (620,92,'Bright   B','brightness',self.w.chart.day),
                                          (718,101,'Present   V','show',False)):
                disabled=(key=='focus' and getattr(self.s.walk_assist,'mode','')!='mobile') or (key=='reset' and not self.compare)
                self.button(x,19,width,label,key,False,disabled=disabled)
                if on and not disabled:self.box((x+12,49,width-24,2),BLUE,0)
            if self.placement is not None and self.truth():
                self.box((16,67,624,34),CARD,8,BLUE)
                self.text(30,84,f'Place P{self.placement+1}   /   {self.motion}     Click green floor to place   ·   Right-click to cancel',15,INK,True)
                if self.pointer[0]<self.size:self.pg.draw.circle(self.screen,TEAL,self.pointer,14,3)
        if self.focus_area is not None and self.placement is None:
            self.box((16,67,428,30),CARD,8,BLUE)
            self.text(27,82,f'Blue   Orbit priority   {self.focus_area:.1f} m²      /      Outline   Search sector',14,INK,True)
        self.callouts(rel)
        if not self.s.out.get('walk',{}).get('active') and not (self.w.show_t5 and self.s.out.get('t5')):
            length=1 if self.w.args.view<6 else 2
            width=round(self.size*length/(2*self.w.args.view))
            self.box((16,790,78+width,36),HEAD,3)
            self.pg.draw.lines(self.screen,BLUE,False,[(30,804),(30,811),(30+width,811),(30+width,804)],2)
            self.text(42+width,808,f'{length} m',14,INK,True)
            self.box((488,790,336,36),HEAD,3)
            funnels=self.w.funnels
            for x,col,label in ((504,BLUE,'Robot'),(591,PURPLE,'Wi-Fi TX')):
                self.box((x,804,9,9),col,5)
                self.text(x+16,808,label,14,INK,True)
            swatches=[f['color'] for f in funnels] or ['#FFA040']
            for i,col in enumerate(swatches):
                self.box((697,808-3*len(swatches)+6*i,10,5),col,2)
            self.text(713,808,'Search funnel',14,INK,True)
        if time.monotonic()<self.until:
            self.box((16,758,635,36),CARD,8,PURPLE)
            self.text(30,776,self.note,15,INK,True)

    def header_eye(self,cx,cy,listening,score):
        if self.logo is None:self.logo=th.Iris(self.pg,58)
        level=.4 if score is None else float(np.clip(score,0,1))
        self.logo.draw(self.screen,(cx,cy),time.monotonic()-self.t0,level,listening)

    def panel(self):
        w,s=self.w,self.s
        o=s.out
        c=s.csi_view()
        x=self.size
        left=x+22
        a=s.walk_assist
        if w.detail:
            w.panel()
            self.button(x+393,5,99,'Back   M','page:Decisions',True,29)
            return
        self.box((x,0,500,840),BG,0)
        self.box((x,0,500,68),HEAD,0)
        self.pg.draw.line(self.screen,LINE,(x,67),(x+500,67),1)
        self.pg.draw.line(self.screen,LINE,(x,0),(x,840),1)
        state='Driving' if o['driving'] else {'streaming':'Listening','idle':'Stopped','starting':'Starting','error':'Radio error'}.get(c['state'],'Offline')
        self.header_eye(x+38,34,state=='Listening',c.get('score'))
        self.text(left+56,23,'P H A N T O M',20,INK,True)
        self.text(left+212,24,'S E N S O R',15,PURPLE,True)
        self.box((x+1,0,3,68),PURPLE,0)
        self.text(left+56,48,f"{w.args.area}   ·   {s.t:05.1f} s   ·   {s.cond_name}",14,MUTED)
        self.text(x+478,22,state,16,TEAL if state=='Listening' else INK,True,'right')
        pkt=c['packets'] if state=='Listening' else 0
        count=len(self.compare.stops) if self.compare else 0
        self.text(x+478,46,'Paused' if w.paused else f'{pkt/100:.1f} s   /   {count} stop'+('' if count==1 else 's'),14,MUTED,False,'right')
        for i,key in enumerate(MODES):
            pos=left+93*i
            self.button(pos,78,86,LABELS[i],f'mode:{key}',getattr(a,'mode','default')==key,disabled=self.compare is None,h=40)
            if self.pg.Rect(pos,78,86,40).collidepoint(self.pointer):
                shortcut,version,method=th.MODEL_INFO[key]
                self.box((x-303,80,286,36),HEAD,9,BLUE)
                self.text(x-160,98,f'{shortcut}   ·   {method}   ·   {version}',15,INK,True,'center')
        walk=o.get('walk',{})
        active=walk.get('active')
        self.box((x+16,130,468,119),CARD,3)
        self.box((x+16,130,3,119),PURPLE if active else BLUE,0)
        for k in range(5):
            xx=x+436+k*9
            self.pg.draw.polygon(self.screen,PURPLE if active else BLUE,[(xx,130),(xx+5,130),(xx,137),(xx-5,137)])
        people=o.get('people',[])
        status='Combined search' if active and people else 'Search area' if active else f'{len(people)} tracked' if people else 'No detection'
        if active and walk.get('sectors'):status='Search funnel'
        self.text(left+10,158,status,25,PURPLE if active else INK,True)
        if active:
            ranges=np.linalg.norm(walk['regions']-o['robot'],axis=1)
            subtitle='Track first' if people and not walk.get('sectors') else 'Search order'
            summary='     '.join(f'{i+1}   {d:.1f} m' for i,d in enumerate(ranges))
        else:
            subtitle='Robot range' if people else 'Waiting for evidence'
            summary='    '.join(f"{p['status']} {p['dist']:.1f} m" for p in people)
        self.text(left+10,195,subtitle,14,MUTED,True)
        self.text(x+470,195,summary,15,INK,True,'right',329)
        funnels=self.w.funnels
        fn=funnels[0] if funnels else None
        line=(f"Funnel   {fn['width_deg']:.0f}°     {fn['near']:.1f}–{fn['far']:.1f} m" if fn else 'No active funnel')
        if fn and getattr(self,'contour',None):
            line=f"Search area   {self.contour[0]:.0f} m²     Core   {self.contour[1]:.0f} m²"
        if len(funnels)>1:
            line=f'{len(funnels)} funnels   ·   One per track'
        if self.truth() and o['true_dist'] is not None:
            line+=f"    /    Nearest actual   {o['true_dist']:.1f} m"
        self.text(left+10,225,line,14,MUTED)
        if self.truth() and len(o['people_truth'])==1 and (active or len(people)==1):
            pt=walk['regions'][0] if active else people[0]['xy']
            err=np.linalg.norm(pt-o['people_truth'][0]['xy'])
            self.text(x+470,158,f'Error   {err:.2f} m',17,RED,True,'right')
        for i,p in enumerate(('Decisions','People','Signals')):
            self.button(left+155*i,261,146,p,'page:'+p,self.page==p,disabled=self.presentation)
        if self.page=='People':self.people()
        else:self.decisions()
        self.box((x+16,761,468,64),HEAD,3)
        self.box((x+16,761,3,64),BLUE,0)
        self.text(left+10,780,'WASD   Drive      H   Rotate      + / −   Zoom      Space   Pause',14,INK,True)
        hint='F1–F5   Switch model      M   Signals      V   Present      B   Brightness'
        if c.get('error'):hint=str(c['error'])
        elif s.device is not None:hint=f"Interference   {s.device['kind']}   ·   F to change"
        elif self.w.paused:hint='Paused   ·   Press Space to resume'
        self.text(left+10,804,hint,14,MUTED,limit=430)

    def people(self):
        s=self.s
        self.text(863,325,'SCENE EDITOR',14,MUTED,True)
        self.text(1316,325,f'{s.on_field()} / {s.K} on field',15,INK,True,'right')
        for i,name in enumerate(('Walk','Still','Breathe')):
            self.button(862+155*i,350,146,name,'motion:'+name,self.motion==name)
        self.button(862,398,456,'Cancel placement' if self.placement is not None else '+   Place on map',
                    'cancel' if self.placement is not None else 'add',True,40,disabled=self.w.args.demo)
        for i in range(s.K):
            y=455+i*56
            self.box((856,y,468,49),CARD,9,LINE)
            on=s.mask()[i]
            self.text(870,y+24,f'P{i+1}    '+('On field' if on else 'Off field'),15,INK if on else MUTED,True)
            if on:
                for j,(label,act) in enumerate(((s.behaviors[i],'cycle'),('Move','move'),('Remove','remove'))):
                    self.button(1024+99*j,y+8,92,label,f'{act}:{i}',accent=RED,disabled=self.w.args.demo)
        self.text(863,697,'Click a behavior in a person’s row to cycle it.',14,MUTED)
        self.text(863,719,'Click a map marker to move it. Right-click to remove.',14,MUTED)
        self.text(863,741,'Edits resume play, restart listening and stop auto arrivals.',14,MUTED)

    def decisions(self):
        s=self.s;o=s.out;a=s.walk_assist
        c=s.csi_view()
        self.text(865,319,'SEARCH MODELS',14,MUTED,True)
        for x,label in [(1093,'Alert'),(1194,'Range'),(1297,'Error')]:
            self.text(x,319,label,14,MUTED,True,'right')
        for i,mode in enumerate(MODES[1:]):
            y=334+37*i
            r=self.compare.outputs.get(mode) if self.compare else None
            on=getattr(a,'mode','')==mode
            if on or (self.compare and self.pg.Rect(856,y,468,34).collidepoint(self.pointer)):
                self.box((856,y,468,34),CARD_HI,2)
            if on:self.box((856,y,3,34),BLUE,0)
            self.box((856,y+34,468,1),LINE,0)
            shortcut,_,method=th.MODEL_INFO[mode]
            self.text(870,y+17,th.MODEL_NAMES[mode],15,BLUE if on else INK,True)
            self.text(928,y+17,method,13,MUTED)
            alert=dist=err='—'
            if mode=='t26' and self.compare and not on and r is None:
                alert='Select'
            if r:
                alert=('Yes ' if r['alert'] else 'No ')+f"{r['value']:.0%}"
                pt=r['regions'][0]
                dist=f"{np.linalg.norm(pt-o['robot']):.1f} m"
                if self.truth() and len(o['people_truth'])==1:
                    err=f"{np.linalg.norm(pt-o['people_truth'][0]['xy']):.2f} m"
            self.text(1093,y+17,alert,15,TEAL if alert.startswith('Yes') else MUTED,True,'right')
            self.text(1194,y+17,dist,15,INK,True,'right')
            self.text(1297,y+17,err,15,INK,True,'right')
            if self.compare:self.actions.append((self.pg.Rect(856,y,468,34),'mode:'+mode))
        hint='First proposal if occupied   ·   Pulse and Orbit share an alert'
        if not self.compare:hint='Comparison unavailable in this mode'
        elif a.interference is not None and a.interference>=a.guard_threshold:hint='Interference suspected   ·   Search paused'
        elif len(self.w.funnels)>1:hint='Track IDs label detections. Dashed sectors use older or map evidence.'
        elif a.mode=='t26':
            hint=(self.compare.dual_error or
                  (('Pink core: look first (about 4 in 10).  Purple area: about 8 in 10.' if getattr(self,'contour',None)
                    else '1 is the main estimate. 2 and 3 are alternate search areas.') if o.get('walk',{}).get('active')
                  else 'Lunar ready. Waiting for an eligible hidden walker.' if 't26' in self.compare.outputs
                  else f'Lunar   {len(self.compare.stops)}/3 stops    ·    Move, then listen for 4 s at each stop'))
        elif not self.compare.outputs:hint='Stop for 4 s   ·   Echo uses up to 8 s   ·   Orbit uses 3 stops'
        self.text(865,496,hint.replace('T26','Lunar'),14,MUTED,limit=450)
        self.box((856,521,468,225),CARD,4)
        self.box((856,521,58,2),PURPLE,0)
        self.text(873,544,'SENSOR & NETWORK SCORES',14,MUTED,True)
        data=[('LiDAR candidate',o.get('lidar_score'),s.fusion.lidar_model.threshold if s.multi else None),
              ('Wi-Fi presence',c['score'],c['threshold']),('Presence net',o['p_presence_net'],None),
              ('Localization peak',o['p_localization_net'],None),('Tracker fusion',o['p_person'],s.fusion.threshold)]
        for i,(name,v,threshold) in enumerate(data):
            y=575+i*31
            self.text(873,y,name,15,INK)
            self.box((1036,y-4,200,8),LINE,0)
            if v is not None:
                self.box((1036,y-4,int(200*np.clip(v,0,1)),8),BLUE if i<4 else PURPLE,0)
            for dx in range(10,200,10):self.box((1036+dx,y-4,2,8),CARD,0)
            if threshold is not None:self.pg.draw.line(self.screen,INK,(1036+200*threshold,y-7),(1036+200*threshold,y+7),2)
            self.text(1304,y,'—' if v is None else f'{v:.0%}',15,INK,True,'right')
        self.text(873,728,'Ticks mark thresholds. Search alerts do not create tracks.',13,MUTED)
