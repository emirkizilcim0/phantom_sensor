"""Pygame operator console. Rendering and scenario controls only."""
import time
import numpy as np

INK='#14283D'
MUTED='#526880'
LINE='#DBE4EF'
BLUE='#2259DC'
TEAL='#067768'
PURPLE='#703CB7'
WHITE='#FFFFFF'
BG='#F2F6FB'
RED='#B73A47'
MODES=('default','t10','temporal','mobile','t26')
LABELS=('Original','T10','T11','T12','T26')

class Dashboard:
    def __init__(self,window,size):
        self.w=window
        self.pg=window.pg
        self.s=window.sim
        self.screen=window.screen
        self.size=size
        self.fonts={}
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

    @property
    def compare(self):
        return getattr(self.s.walk_assist,'compare',None)

    def font(self,n,bold=False):
        k=(n,bold)
        if k not in self.fonts:self.fonts[k]=self.pg.font.SysFont('segoeui',n,bold=bold)
        return self.fonts[k]

    def text(self,x,y,label,n=15,color=INK,bold=False,align='left',limit=None):
        f=self.font(n,bold)
        if limit and f.size(label)[0]>limit:
            while label and f.size(label+'…')[0]>limit:label=label[:-1]
            label+='…'
        img=f.render(label,True,self.pg.Color(color))
        rect=img.get_rect()
        setattr(rect,'centerx' if align=='center' else align,int(x))
        rect.centery=y
        self.screen.blit(img,rect)

    def box(self,rect,fill=WHITE,r=10,border=None):
        self.pg.draw.rect(self.screen,fill,rect,border_radius=r)
        if border:self.pg.draw.rect(self.screen,border,rect,1,border_radius=r)

    def button(self,x,y,width,label,action,on=False,h=34,disabled=False,accent=BLUE):
        rect=self.pg.Rect(x,y,width,h)
        hover=rect.collidepoint(self.pointer) and not disabled
        fill=accent if on else '#DFEAFE' if hover else WHITE
        self.box(rect,fill,8,None if on else LINE)
        self.text(rect.centerx,rect.centery,label,14,WHITE if on else '#8999AC' if disabled else INK,True,'center',width-6)
        if not disabled:self.actions.append((rect,action))

    def notify(self,msg):
        self.note=msg
        self.until=time.monotonic()+3

    def truth(self):
        return self.w.show_truth and not self.presentation

    def world(self,pos):
        o=self.s.out
        a=np.pi/2-o['heading'] if self.w.heading_up else 0.
        u=(np.asarray(pos)-self.size/2)*[1,-1]*(2*self.w.args.view/self.size)
        return o['robot']+u@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])

    def select(self,mode):
        if self.compare is None:
            self.notify('Model switching needs the multi tracker and search weights')
            return
        self.s.walk_assist.select(mode)
        self.s.walk_assist.display(self.s.t,self.s.out['robot'],self.s.fusion,self.s.out)
        self.w.detail=False
        self.w.args.search_model=mode
        self.page='Decisions'
        self.notify('Search model switched to '+LABELS[MODES.index(mode)])

    def edit(self,i,xy=None,behavior=None):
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
        elif key=='heat':self.heat=not self.heat
        elif key=='focus':
            self.focus=not self.focus
            if self.focus:self.notify('T12 priority cells appear during an active search. Orange stays visible.')
        elif key=='stops':self.history=not self.history
        elif key=='reset':
            if self.compare:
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

    def layers(self,rel,world,search):
        self.pointer=self.pg.mouse.get_pos()
        self.actions=[]
        if self.placement is not None and self.truth():
            # Operator-only placement preview, never fed to SLAM.
            n=int(np.sqrt(len(world)))
            mask=self.s.plan.known_free(world)&(self.s.plan.clearance(world)>.4)
            overlay=self.pg.Surface((n,n),self.pg.SRCALPHA)
            overlay.fill((15,200,161,0))
            self.pg.surfarray.pixels_alpha(overlay)[:]=mask.reshape(n,n).T*88
            self.screen.blit(self.pg.transform.scale(overlay,(self.size,self.size)),(0,0))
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
                heat=self.pg.transform.rotate(heat,90-np.degrees(self.s.out['heading']))
            center=self.w.px(rel(search['origin']))[0]
            self.screen.blit(heat,heat.get_rect(center=center))
        if self.history and self.compare and self.compare.stops:
            points=self.w.px(rel(list(self.compare.stops)))
            for i,point in enumerate(points):
                at=tuple(np.rint(point).astype(int))
                if i:self.pg.draw.line(self.screen,TEAL,points[i-1],point,2)
                self.pg.draw.circle(self.screen,TEAL,at,15,2)
                self.text(at[0]-21,at[1]-20,str(i+1),15,TEAL,True,'center')

    def map_controls(self,rel):
        if self.w.caption:return
        if self.presentation:
            self.button(16,14,112,'Exit show   V','show')
        else:
            self.button(16,14,115,'+  Add person','add',True,disabled=self.w.args.demo)
            self.button(138,14,90,'Truth   T','truth',self.truth())
            self.button(235,14,92,'Heatmap','heat',self.heat)
            self.button(334,14,76,'Stops','stops',self.history)
            self.button(417,14,106,'Clear stops','reset',disabled=not self.compare)
            self.button(530,14,132,'T12 focus','focus',self.focus,disabled=getattr(self.s.walk_assist,'mode','')!='mobile')
            self.button(705,14,119,'Present   V','show')
            if self.placement is not None and self.truth():
                self.box((16,56,624,34),INK)
                self.text(30,73,f'Place P{self.placement+1}   /   {self.motion}     Click green floor to place   ·   Right-click to cancel',15,WHITE,True)
                if self.pointer[0]<self.size:self.pg.draw.circle(self.screen,TEAL,self.pointer,14,3)
        if self.focus_area is not None and self.placement is None:
            self.box((16,56,428,30),INK)
            self.text(27,71,f'Blue   T12 priority   {self.focus_area:.1f} m²      /      Orange   Search sector',14,WHITE,True)
        if self.truth():
            for q in self.s.out['people_truth']:
                x,y=self.w.px(rel(q['xy']))[0].astype(int)
                if not (0<x<self.size and 50<y<self.size):continue
                color=TEAL if q['status']=='LoS' else RED
                self.pg.draw.circle(self.screen,WHITE,(x,y),17)
                self.pg.draw.circle(self.screen,color,(x,y),15)
                self.pg.draw.circle(self.screen,WHITE,(x,y-6),4)
                self.box((x-7,y,14,9),WHITE,4)
                xx=x+20 if x<self.size-240 else x-238
                walk=self.s.out.get('walk',{})
                if walk.get('active') and walk.get('sectors'):
                    markers=self.w.px(rel(walk['regions']))
                    other=x-238 if xx>x else x+20
                    if 0<=other<=self.size-218 and any(xx-14<mx<xx+232 and abs(my-y)<29 for mx,my in markers):
                        xx=other
                self.box((xx,y-14,218,28),INK,6)
                label='visible' if q['status']=='LoS' else 'hidden'
                self.text(xx+109,y,f"Actual P{q['slot']+1}   ·   {label}   ·   {q['dist']:.1f} m",14,WHITE,True,'center')
        if time.monotonic()<self.until:
            self.box((16,758,635,36),INK)
            self.text(30,776,self.note,15,WHITE,True)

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
        self.box((x,0,500,68),INK,0)
        self.text(left,24,'K I R O S H I    /    R X',18,WHITE,True)
        self.text(left,48,f"{w.args.area}   ·   {s.t:05.1f} s   ·   {s.cond_name}",14,'#B5CADE')
        state='Driving' if o['driving'] else {'streaming':'Listening','idle':'Stopped','starting':'Starting','error':'Radio error'}.get(c['state'],'Offline')
        self.text(x+478,22,state,16,'#67E6CE' if state=='Listening' else WHITE,True,'right')
        pkt=c['packets'] if state=='Listening' else 0
        count=len(self.compare.stops) if self.compare else 0
        self.text(x+478,46,'Paused' if w.paused else f'{pkt/100:.1f} s   /   {count} stop'+('' if count==1 else 's'),14,'#B5CADE',False,'right')
        for i,key in enumerate(MODES):
            self.button(left+93*i,82,86,LABELS[i],f'mode:{key}',getattr(a,'mode','default')==key,disabled=self.compare is None)
        self.box((x+16,130,468,119),WHITE,13,LINE)
        walk=o.get('walk',{})
        active=walk.get('active')
        people=o.get('people',[])
        status='Combined search' if active and people else 'Search area' if active else f'{len(people)} tracked' if people else 'No detection'
        if active and walk.get('sectors'):status='T26 single funnel'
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
        self.box((x+16,761,468,64),WHITE,10,LINE)
        self.text(left+10,780,'WASD   Drive      H   Rotate      + / −   Zoom      Space   Pause',14,INK,True)
        hint='F1–F3   Models    F4   Original    F5   T26    M   Signals    V   Present'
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
            self.box((856,y,468,49),WHITE,9,LINE)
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
        self.text(865,319,'MODEL ONLY',14,MUTED,True)
        for x,label in [(1070,'Alert'),(1172,'Range'),(1297,'Error')]:
            self.text(x,319,label,14,MUTED,True,'right')
        for i,mode in enumerate(MODES[1:]):
            y=334+37*i
            r=self.compare.outputs.get(mode) if self.compare else None
            on=getattr(a,'mode','')==mode
            self.box((856,y,468,34),'#E5EDFF' if on else WHITE,8,BLUE if on else LINE)
            label=('T10   Gated','T11   Time','T12   Mobile','T26   Single')[i]
            self.text(872,y+17,label,15,BLUE if on else INK,True)
            alert=dist=err='—'
            if mode=='t26' and self.compare and not on and r is None:
                alert='Select'
            if r:
                alert=('Yes ' if r['alert'] else 'No ')+f"{r['value']:.0%}"
                pt=r['regions'][0]
                dist=f"{np.linalg.norm(pt-o['robot']):.1f} m"
                if self.truth() and len(o['people_truth'])==1:
                    err=f"{np.linalg.norm(pt-o['people_truth'][0]['xy']):.2f} m"
            self.text(1070,y+17,alert,15,TEAL if alert.startswith('Yes') else MUTED,True,'right')
            self.text(1172,y+17,dist,15,INK,True,'right')
            self.text(1297,y+17,err,15,INK,True,'right')
            if self.compare:self.actions.append((self.pg.Rect(856,y,468,34),'mode:'+mode))
        hint='First proposal if occupied   ·   T10 and T12 share an alert'
        if not self.compare:hint='Comparison unavailable in this mode'
        elif a.interference is not None and a.interference>=a.guard_threshold:hint='Interference suspected   ·   Search paused'
        elif len(self.w.funnels)>1:hint='Track IDs label detections. Dashed sectors use older or map evidence.'
        elif a.mode=='t26':
            hint=(self.compare.dual_error or
                  ('1 is the main estimate. 2 and 3 are alternate search areas.' if o.get('walk',{}).get('active')
                  else 'T26 ready. Waiting for an eligible hidden walker.' if 't26' in self.compare.outputs
                  else f'T26   {len(self.compare.stops)}/3 stops    ·    Move, then listen for 4 s at each stop'))
        elif not self.compare.outputs:hint='Stop for 4 s   ·   T11 uses up to 8 s   ·   T12 uses 3 stops'
        self.text(865,496,hint,14,MUTED)
        self.box((856,521,468,225),WHITE,12,LINE)
        self.text(873,544,'SENSOR & NETWORK SCORES',14,MUTED,True)
        data=[('LiDAR candidate',o.get('lidar_score'),s.fusion.lidar_model.threshold if s.multi else None),
              ('Wi-Fi presence',c['score'],c['threshold']),('Presence net',o['p_presence_net'],None),
              ('Localization peak',o['p_localization_net'],None),('Tracker fusion',o['p_person'],s.fusion.threshold)]
        for i,(name,v,th) in enumerate(data):
            y=575+i*31
            self.text(873,y,name,15,INK)
            self.box((1036,y-4,200,8),'#E4EBF3',4)
            if v is not None:
                self.box((1036,y-4,int(200*np.clip(v,0,1)),8),BLUE if i<4 else TEAL,4)
            if th is not None:self.pg.draw.line(self.screen,INK,(1036+200*th,y-7),(1036+200*th,y+7),2)
            self.text(1304,y,'—' if v is None else f'{v:.0%}',15,INK,True,'right')
        self.text(873,728,'Ticks mark thresholds. Search alerts do not create tracks.',13,MUTED)
