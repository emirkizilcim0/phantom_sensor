"""Display-only native resolution map renderer. All geometry is in Pygame pixels."""
import cv2
import numpy as np

AA = cv2.LINE_AA
SHIFT = 4


def fixed(pts):
    return np.rint(np.asarray(pts) * (1 << SHIFT)).astype(np.int32)


def stroke(img, pts, color, width=1, loop=False):
    cv2.polylines(img, [fixed(pts)], loop, color, width, AA, SHIFT)


def circle(img, pt, radius, color, width=-1):
    cv2.circle(img, tuple(fixed(pt)), int(fixed(radius)), color, width, AA, SHIFT)


def glaze(img, opacity, bounds, draw):
    # Blend only the affected rectangle. Preserve subpixel coordinates at edges.
    box = np.asarray(bounds)
    x,y = np.maximum(0,np.floor(box.min(0)).astype(int)-3)
    right,bottom = np.ceil(box.max(0)).astype(int)+4
    if right<=x or bottom<=y:return
    region = img[y:bottom,x:right]
    if not region.size:return
    layer = region.copy()
    draw(layer, np.array([x,y]))
    cv2.addWeighted(layer,opacity,region,1-opacity,0,dst=region)


class Chart:
    def __init__(self, size):
        self.size = size
        self.cache_key = None
        self.day = False
        self.palettes = []
        for colors in (
            [(160,218,244),(77,144,180),(24,36,57),(49,76,100),(83,117,142)],
            [(219,252,255),(132,222,248),(52,78,109),(97,147,176),(143,187,201)],
        ):
            self.palettes.append(np.column_stack([
                np.interp(np.arange(256),[0,87,127,156,255],channel)
                for channel in zip(*colors)]).astype(np.uint8))

    def background(self, w, robot, rotation):
        # Sample cell centres directly, including when the camera turns or zooms.
        # Convert only three basis points instead of building an entire world grid.
        s = w.sim
        key = (s.t, *robot, w.args.view, *rotation[0], self.day)
        if key != self.cache_key:
            n = self.size
            m = n / 2
            scale = m / w.args.view
            dst = np.float32([[0,0],[n,0],[0,n]])
            world = ((dst-m)*[1,-1]/scale) @ rotation + robot
            r,c = s.slam.to_cell(s.map_to_slam(world))
            transform = cv2.getAffineTransform(dst, np.float32(np.column_stack((c,r))-.5))
            if getattr(self, 'scan', None) != s.slam.scans:
                self.gray = s.slam.raw_map()
                self.scan = s.slam.scans
            raw = self.gray
            gray = cv2.warpAffine(raw, transform, (n,n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT,borderValue=127)
            palette = self.palettes[int(self.day)]
            img = cv2.merge([cv2.LUT(gray,channel.copy()) for channel in palette.T])
            grid = img.copy()
            spacing = 1 if w.args.view <= 5 else 2
            for i in range(-int(w.args.view)//spacing, int(w.args.view)//spacing+1):
                at = m + spacing*i*scale
                col = (190,228,246) if i else (222,247,255)
                stroke(grid,[(at,0),(at,n)],col)
                stroke(grid,[(0,at),(n,at)],col)
            cv2.addWeighted(grid,.15,img,.85,0,dst=img)
            self.base = w.pg.image.frombuffer(cv2.cvtColor(img,cv2.COLOR_RGB2BGRA),(n,n),'BGRA')
            self.base.set_alpha(None)
            self.cache_key = key
        w.screen.blit(self.base,(0,0))

    def belief(self, w, rel, values):
        grid = w.sim.fusion.grid
        src = np.float32([[0,0],[1,0],[0,1]])
        px = w.px(rel(grid.origin + (src+.5)*w.sim.fusion.cell))
        transform = cv2.getAffineTransform(src, np.float32(px))
        opacity = np.where(values>.12, 8+92*values, 0).astype('uint8').reshape(grid.shape)
        alpha = cv2.warpAffine(opacity,transform,(self.size,self.size),flags=cv2.INTER_LINEAR)
        shade = w.pg.Surface((self.size,self.size),w.pg.SRCALPHA)
        shade.fill((255,110,70,0))
        w.pg.surfarray.pixels_alpha(shade)[:]=alpha.T
        w.screen.blit(shade,(0,0))

    def overlay(self, w, rel, search, link):
        pg = w.pg
        n = self.size
        # SDL's 32-bit surface is row-major BGRX on Windows. Keep a writable
        # strided view, avoiding the Python RGB surfarray transpose and copy.
        surface = w.screen.subsurface((0,0,n,n))
        if surface.get_bytesize()==4 and surface.get_shifts()[:3]==(16,8,0):
            pixels = pg.surfarray.pixels2d(surface)
            buf = pixels.T.view(np.uint8).reshape(n,n,4)
            img = cv2.cvtColor(buf,cv2.COLOR_BGRA2RGB)
            del pixels,buf
        else:
            img = pg.surfarray.array3d(surface).transpose(1,0,2).copy()
        origin = np.array([n/2,n/2])
        bands = []
        if link:
            for excess, rate in sorted(zip(w.RING_EDGES, w.ring_rates()),reverse=True):
                pts = w.px(rel(w.ellipse_pts(*link,excess)))
                glaze(img,.105*rate,pts,lambda layer,offset: cv2.fillPoly(layer,[fixed(pts-offset)],(236,141,251),AA,SHIFT))
                glaze(img,.46,pts,lambda layer,offset: stroke(layer,pts-offset,(252,176,254),1,True))
                bands.append((pts[pts[:,1].argmin()],rate))
        outlines=[]
        for f in w.funnels:
            half = np.deg2rad(f['width_deg']/2)
            ang = np.linspace(-half,half,161)+f['direction']
            ray = np.column_stack((np.cos(ang),np.sin(ang)))
            pts = w.px(rel(f['origin']+np.vstack([ray*f['near'],ray[::-1]*f['far']])))
            col = f['color']
            fresh = f.get('state','fresh')=='fresh'
            # With heatmap contours on (rx_dashboard.draw_contours) the funnel stays as a light outline only.
            fill = .05 if getattr(w.ui,'contour',None) else .21 if fresh else .10
            glaze(img,fill,pts,lambda layer,offset: cv2.fillPoly(layer,[fixed(pts-offset)],col,AA,SHIFT))
            outlines.append((pts,col,fresh))
        if search.get('active'):
            radius = n/w.args.view
            centers = w.px(rel(search['regions']))
            for i in (2,1,0):
                xy = centers[i]
                color = (255,107,187) if not i else (202,192,255)
                glaze(img,.20 if not i else .065,[xy-radius,xy+radius],lambda layer,offset: circle(layer,xy-offset,radius,color))
                circle(img,xy,radius,color,2 if not i else 1)
        # Draw last so translucent search circles cannot recolor a track's edge.
        for pts,col,fresh in outlines:
            if fresh:
                stroke(img,pts,col,2,True)
            else:
                for path in (pts[:161],pts[161:],pts[[160,161]],pts[[-1,0]]):
                    self.dashes(img,path,col,8,2)
        tx = w.px(rel(w.sim.tx[:2]))[0]
        self.dashes(img,[origin,tx],(255,161,222),6,1)
        cv2.fillPoly(img,[fixed(tx+[[-10,8],[0,-11],[10,8]])],(235,61,153),AA,SHIFT)
        stroke(img,tx+[[-10,8],[0,-11],[10,8]],(255,226,244),1,True)
        if search.get('active'):
            for i in (2,1,0):
                xy = centers[i]
                circle(img,xy,14,(250,249,255))
                circle(img,xy,12,(188,26,114) if i==0 else (91,67,172))
        if surface.get_bytesize()==4 and surface.get_shifts()[:3]==(16,8,0):
            pixels = pg.surfarray.pixels2d(surface)
            buf = pixels.T.view(np.uint8).reshape(n,n,4)
            cv2.cvtColor(img,cv2.COLOR_RGB2BGRA,dst=buf)
            del buf,pixels
        else:
            w.screen.blit(pg.image.frombuffer(img,(n,n),'RGB'),(0,0))
        markers=[w.px(rel(p['xy']))[0] for p in w.sim.out.get('people',())]
        if search.get('active'):markers.extend(centers)
        for (x,y),rate in bands:
            if any(abs(px-x)<45 and abs(py-y+10)<32 for px,py in markers):continue
            if 22<x<n-22 and 78<y<n-25:
                w.ui.box((int(x)-20,int(y)-19,40,19),'#312D51',7)
                w.ui.text(x,int(y)-10,f'{rate:.0%}',13,'#F4CAFF',True,'center')
        if search.get('active'):
            for i,(x,y) in enumerate(centers):
                w.ui.text(x,round(y),str(i+1),16,'#FFFFFF',True,'center')

    @staticmethod
    def dashes(img, pts, color, step, width):
        pts = np.asarray(pts)
        length = np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        if length[-1]<.5:return
        ends = np.arange(0,length[-1],step)
        if len(ends)%2:ends=np.r_[ends,length[-1]]
        segs = np.column_stack([np.interp(ends,length,v) for v in pts.T])
        for pair in segs.reshape(-1,2,2):stroke(img,pair,color,width)
