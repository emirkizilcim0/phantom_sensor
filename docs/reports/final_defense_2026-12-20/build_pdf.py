import fitz as f, markdown, re, io, os, sys
from pathlib import Path as P
D=P(__file__).resolve().parent
os.chdir(D)
def rgb(hex):return tuple(x/255 for x in bytes.fromhex(hex))
ink=rgb("10283e"); teal=rgb("067771"); pink=rgb("ce345e"); grey=rgb("51687c")
def rect(p,r,c):p.draw_rect(f.Rect(*r),color=None,fill=c)
def txt(p,x,y,v,sz=9,col=ink,font="hebo"):
 p.insert_text((x,y),v,fontsize=sz,color=col,fontname=font)
def area(p,r,html,base=12,head=23):
 x,y,w,h=r
 for i in range(35):
  size=base-0.1*i
  css=f"""*{{font-family:sans-serif;color:#21374c}}body{{margin:0;font-size:{size}pt;line-height:1.32}}
  b,strong{{color:#12344b}}p{{margin:0 0 .74em 0}} h1{{font-size:{head}pt;letter-spacing:-0.3pt;line-height:1.12;margin:0 0 .62em 0;color:#10283e}}
  h2{{font-size:1.21em;line-height:1.15;color:#006d69;margin: .8em 0 .36em 0}}
  table{{border-collapse:collapse;width:100%;margin:0 0 .95em 0;font-size:0.925em;line-height:1.22}}
  th,td{{padding:.45em .49em;text-align:left;border-bottom:.55pt solid #bad3db;vertical-align:top}}
  th{{background-color:#16344e;color:#ffffff;font-weight:bold}} td{{background-color:#edf5f6}}
  a{{color:#05736f;text-decoration:underline}} ol{{padding-left:1.6em;margin:0 0 .8em 0}} li{{margin-bottom:.5em}}
  code{{font-family:monospace;color:#21516b;font-size:.9em}} .note{{font-size:.86em;color:#47596b}}
  """
  s=f.Story(html,user_css=css)
  more,filled=s.place(f.Rect(0,0,w,h))
  if not more:break
 else:raise Exception(html[:90])
 stream=io.BytesIO();wr=f.DocumentWriter(stream);dev=wr.begin_page(f.Rect(0,0,w,h));s.draw(dev);wr.end_page();wr.close()
 tmp=f.open(stream=stream.getvalue(),filetype='pdf')
 p.show_pdf_page(f.Rect(x,y,x+w,y+h),tmp,0)
 print(p.number+1, round(size,2),round(filled[3]),end=' | ')
def makemd(s):
 v=markdown.markdown(s, extensions=['tables'])
 return v.replace('<p><strong>Evidence','<p class="note"><strong>Evidence')
def generate(name,dst,guide):
 chunks=(D/(name+'.md')).read_text(encoding='utf8').strip().split('\n---\n')
 doc=f.open(); toc=[]
 for i,chunk in enumerate(chunks,1):
  p=doc.new_page(width=595,height=842)
  title=chunk.strip().splitlines()[0][2:];toc.append([1,title,i])
  sec='PRESENTATION GUIDE' if guide else 'OVERVIEW' if i<4 else 'SYSTEM' if i<9 else 'RADIO RESEARCH' if i<15 else 'TRANSFER STUDIES' if i<24 else 'ANALYSIS' if i<27 else 'FIELD PLAN & RECORDS'
  rect(p,(0,0,595,6),ink);rect(p,(0,0,130,6),teal);rect(p,(130,0,162,6),pink)
  txt(p,39,34,"PHANTOM   /   SENSOR",10,ink);txt(p,203,34,sec,9,teal);txt(p,482,34,"21 DEC 2026",9,grey)
  rect(p,(39,46,556,47),rgb('d8e2e7'));rect(p,(39,791,556,792),rgb('d8e2e7'))
  txt(p,39,812,"ROBOT PERCEPTION     /     SEMESTER 1                                     SIMULATION STUDY",8,grey)
  txt(p,511,812,f"{i:02} / {len(chunks):02}",10,teal)
  if '![' in chunk:
   path=re.search(r'!\[.*?\]\((.*?)\)',chunk).group(1)
   top,bottom=re.split(r'!\[.*?\]\(.*?\)',chunk)
   yy=226 if i==1 else 118
   area(p,(39,65,517,yy-69),makemd(top),12,35 if i==1 else 21)
   p.insert_image(f.Rect(39,yy,556,yy+324),filename=path)
   if path=='../ui_smooth/live.png':
    # Retain the recorded scene and measurements under the current F5 name.
    k=517/1340
    for x,y,w,h,bg,fg,size in [(1246,87,62,25,'6dccfb','09101f',14),
                              (866,451,55,24,'223551','6dccfb',14),
                              (862,487,42,22,'141b2b','bccce0',13)]:
     r=f.Rect(39+x*k,yy+y*k,39+(x+w)*k,yy+(y+h)*k)
     p.draw_rect(r,color=None,fill=rgb(bg))
     remaining=p.insert_textbox(r,'Lunar',fontname='hebo',fontsize=size*k,color=rgb(fg),align=1)
     assert remaining>=0
   area(p,(39,yy+338,517,777-yy-338),makemd(bottom),12.6)
  else:
   area(p,(39,64,517,717),makemd(chunk),12.8,23)
  if 'https://' in chunk:
   links=re.findall(r'\[([^\]]+)\]\((https://[^)]+)\)',chunk)
   for key,url in links:
    hit=p.search_for(key.split(',')[0].split(' ')[0],clip=f.Rect(38,165,218,725))
    if hit:
     r=hit[0];p.insert_link({'kind':f.LINK_URI,'from':f.Rect(39,r.y0-3,200,r.y1+10),'uri':url})
 doc.set_toc(toc);doc.set_metadata({'title':'Phantom Sensor | '+('Tuesday presentation guide' if guide else 'Semester 1 research report'),'author':'Phantom Sensor'})
 doc.save(dst,garbage=4,deflate=True)
 print()
generate('REPORT','Phantom_Sensor.pdf',False)
generate('TUESDAY','Tuesday.pdf',True)
