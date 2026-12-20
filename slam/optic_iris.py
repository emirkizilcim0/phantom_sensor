"""Procedural optical instrument. Rasterize the glass and engraved ring once per size."""
import math
import cv2
import numpy as np

ICE = (103,205,255)
PINK = (255,83,166)


class Iris:
    def __init__(self,pg,diameter):
        self.pg=pg
        self.n=diameter
        n=diameter*4 if diameter<128 else diameter*2
        y,x=np.mgrid[:n,:n].astype(np.float32)
        x=(x+.5)*2/n-1
        y=(y+.5)*2/n-1
        radius=np.hypot(x,y)
        angle=np.arctan2(y,x)
        base=np.zeros((n,n,3),np.float32)
        base[:]=(10,14,31)
        base+=((.5+.5*np.cos(angle*2+1))*np.exp(-((radius-.86)/.055)**2))[...,None]*[18,20,27]
        lit=np.zeros_like(base)

        def ring(r,width,color,parts=1,gap=0,phase=0):
            arc=(angle+phase+np.pi/parts)%(2*np.pi/parts)-np.pi/parts
            mask=(abs(radius-r)<width*.5)&(abs(arc)<np.pi/parts-gap)
            lit[mask]=color
        ring(.945,.009,(68,94,136))
        ring(.897,.018,(88,154,252),4,.028)
        ring(.80,.030,ICE,4,.023)
        ring(.664,.099,(121,31,82),4,.045)
        band=(abs(radius-.664)<.049)&(abs(np.cos(angle))>.74)
        lit[band]=PINK
        ring(.527,.037,(79,147,250),6,.048)
        ring(.412,.055,(255,119,185),4,.045,.18)
        ring(.283,.022,ICE,3,.048,.16)
        if diameter>120:
            ring(.848,.021,(93,119,166),144,.011)
            ring(.602,.016,(237,139,223),92,.018)
            ring(.344,.017,(63,121,202),64,.022)
            lit[band]*=(.96+.04*np.cos(angle[band]*220))[:,None]
        for sigma,amount in ((.009,.32),(.030,.23)):
            base+=cv2.GaussianBlur(lit,(0,0),n*sigma)*amount
        glass=np.clip(base+lit,0,255).astype(np.uint8)
        alpha=np.clip((.99-radius)*60,0,1)
        image=np.dstack((glass,(255*alpha).astype(np.uint8)))
        image=cv2.resize(image,(diameter,diameter),interpolation=cv2.INTER_AREA)
        self.face=pg.image.frombuffer(image.tobytes(),(diameter,diameter),'RGBA').copy()
        self.dot=pg.Surface((diameter,diameter),pg.SRCALPHA)
        self.glyph=pg.Surface((96,96),pg.SRCALPHA)
        self.aperture=pg.Surface((diameter,diameter),pg.SRCALPHA)
        # Isolate the inner etched glass, so it can turn independently of the housing.
        self.aperture.blit(self.face,(0,0))
        mask=pg.Surface((diameter,diameter),pg.SRCALPHA)
        pg.draw.circle(mask,'white',(diameter//2,)*2,round(diameter*.235))
        self.aperture.blit(mask,(0,0),special_flags=pg.BLEND_RGBA_MULT)

    def draw(self,screen,center,t,strength=1.,live=True):
        pg=self.pg
        n=self.n
        rect=self.face.get_rect(center=center)
        screen.blit(self.face,rect)
        self.dot.fill((0,0,0,0))
        # A small orbital glint and a breathing aperture keep the outer registration marks still.
        speed=math.pi/2 if live else math.pi/4
        if n>=96:
            angle=(t*45)%360
            inner=pg.transform.rotozoom(self.aperture,angle,1.)
            self.dot.blit(inner,inner.get_rect(center=(n//2,n//2)))
            scan=int((t*.5%1-.5)*n*.9)
            length=int(math.sqrt(max(0,(n*.45)**2-scan**2)))
            pg.draw.line(self.dot,(*ICE,78),(n//2-length,n//2+scan),(n//2+length,n//2+scan),2)
        for radius,sign,color in ((.40,1,ICE),(.263,-1,PINK)):
            a=t*speed*sign
            xy=(n*(.5+radius*math.cos(a)),n*(.5+radius*math.sin(a)))
            pg.draw.circle(self.dot,color,xy,max(1,round(n*.009)))
        self.glyph.fill((0,0,0,0))
        pg.draw.circle(self.glyph,(*ICE,255),(48,73),7)
        for i in range(3):
            phase=(t*1.5-i/3)%1
            opacity=(.55+.45*math.sin(phase*math.tau)) if live else .25
            amp=(.33+.67*strength)*(.45+.55*opacity)
            rgb=tuple(round(c*amp) for c in ICE)
            r=23+19*i
            pg.draw.arc(self.glyph,rgb,(48-r,73-r,2*r,2*r),.80,math.pi-.80,8)
        size=round(n*.205)
        pupil=pg.transform.smoothscale(self.glyph,(size,size))
        self.dot.blit(pupil,pupil.get_rect(center=(n//2,n//2)))
        screen.blit(self.dot,rect)
