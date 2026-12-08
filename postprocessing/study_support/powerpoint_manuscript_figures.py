"""New manuscript figures rebuilt from the supplied, unmodified PowerPoint.

The original presentation must be supplied with --powerpoint. Source assets and
outputs are regenerated locally. Original discrete stress bands are preserved when
assigning the shared publication palette; no stress values are inferred from RGB.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
from copy import deepcopy
import argparse,csv,hashlib,json,math
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,patheffects
from matplotlib.colors import rgb_to_hsv,ListedColormap,BoundaryNorm
from matplotlib.colorbar import ColorbarBase
from matplotlib.patches import Rectangle,FancyArrowPatch,Patch
from matplotlib.lines import Line2D
from .figure_style import stress_cmap

ROOT=Path(__file__).resolve().parents[1]
REVIEW=ROOT/'figure_sources/source_review'
STAGE=ROOT/'figure_sources'
OUT=ROOT/'final_manuscript_figures'
DPI=300
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
INK='#22272c';GREY='#424a51';MUTED='#59646d';RED='#cc262f';BLUE='#1578a4';GREEN='#169c44'
MODELS=['Transverse\nPlate','Dovetail\nPlate','Transverse\nNail','Dovetail\nNail']
STYLE={'font.family':'Arial','font.size':10.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':GREY,'xtick.color':GREY,'ytick.color':GREY,'savefig.facecolor':'white'}
INVENTORY=None
RECORDS=[]

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def shape_xml(shape):return ET.fromstring(shape['xml'])
def bbox(shape):
 t=shape_xml(shape).find('.//a:xfrm',NS)
 if t is None:return None
 a=t.find('a:off',NS);b=t.find('a:ext',NS)
 if a is None or b is None:return None
 return np.array([float(a.get('x')),float(a.get('y')),float(b.get('cx')),float(b.get('cy'))])/914400

def pictures(slide):return [s for s in INVENTORY['slides'][str(slide)]['shapes'] if 'media' in s]
def load_picture(s):
 im=Image.open(ROOT/s['extracted']).convert('RGB')
 crop=shape_xml(s).find('.//a:srcRect',NS)
 if crop is not None:
  c={k:float(v)/100000 for k,v in crop.attrib.items()};w,h=im.size
  im=im.crop((round(c.get('l',0)*w),round(c.get('t',0)*h),round((1-c.get('r',0))*w),round((1-c.get('b',0))*h)))
 return np.asarray(im)

def pic_by_file(slide,name):return next(s for s in pictures(slide) if Path(s['media']).name==name)
def figure(w,h):return plt.figure(figsize=(w/25.4,h/25.4),facecolor='white')
def title(fig,text,subtitle=None):
 fig.suptitle(text,x=.5,y=.982,ha='center',fontsize=15.5,fontweight='bold')
 if subtitle:fig.text(.5,.941,subtitle,ha='center',fontsize=10.5,color=MUTED)

def coordinates(fig,rect,view='anterior',label=None):
 ax=fig.add_axes(rect);ax.set_aspect('equal');ax.set_xlim(-.4,1.28);ax.set_ylim(-.47,1.30);ax.axis('off')
 horizontal='X' if view=='anterior' else 'Y';depth='Y' if view=='anterior' else 'X'
 for end,text in [((.92,0),horizontal),((0,.92),'Z')]:
  ax.annotate('',end,(0,0),arrowprops={'arrowstyle':'-|>','color':GREY,'lw':1.1,'mutation_scale':9})
  ax.text(end[0]+(.18 if text==horizontal else 0),end[1]+(.18 if text=='Z' else 0),text,ha='center',va='center',fontsize=10)
 ax.plot(0,0,'o',mfc='white',mec=GREY,ms=5.5)
 ax.plot(0,0,marker='x' if view=='anterior' else '.',color=GREY,ms=3 if view=='anterior' else 2.4,mew=.8)
 ax.text(-.25,-.25,depth,ha='center',va='center',fontsize=10)
 if label:fig.text(rect[0]+rect[2]/2,rect[1]-.007,label,ha='center',va='top',fontsize=9.5,color=MUTED)
 return ax

def validate_text(fig):
 fig.canvas.draw();renderer=fig.canvas.get_renderer();texts=[]
 for ax in fig.axes:
  texts.extend(t for t in ax.texts if t.get_visible() and t.get_text().strip())
  texts.extend(t for t in (ax.title,ax.xaxis.label,ax.yaxis.label) if t.get_visible() and t.get_text().strip())
  if ax.axison:texts.extend(t for t in ax.get_xticklabels()+ax.get_yticklabels() if t.get_visible() and t.get_text().strip())
 for ax in fig.axes:
  assert fig.bbox.contains(ax.bbox.x0,ax.bbox.y0) and fig.bbox.contains(ax.bbox.x1,ax.bbox.y1),'Image or axes clipped by figure edge'
 texts.extend(t for t in fig.texts if t.get_visible() and t.get_text().strip())
 for legend in fig.legends:texts.extend(legend.get_texts())
 warnings=[]
 for i,t in enumerate(texts):
  assert t.get_fontfamily()==['Arial'],('Font',t.get_text(),t.get_fontfamily())
  assert '?' not in t.get_text(),('Encoding error',t.get_text())
  b=t.get_window_extent(renderer)
  assert fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1),('Clipped',t.get_text(),b.bounds)
  for other in texts[i+1:]:
   if b.overlaps(other.get_window_extent(renderer)):warnings.append((t.get_text(),other.get_text()))
 assert not warnings,('Text overlap',warnings)
 return len(texts)

def save(fig,name,slide,caption,extra=None):
 n=validate_text(fig)
 path=OUT/name
 fig.savefig(path.with_suffix('.png'),dpi=DPI)
 fig.savefig(path.with_suffix('.pdf'),dpi=DPI)
 with Image.open(path.with_suffix('.png')) as im:
  assert all(abs(x-DPI)<.02 for x in im.info['dpi']);size=im.size;dpi=im.info['dpi']
 record={'figure':name,'source_slide':slide,'source_powerpoint':INVENTORY['source'],'source_powerpoint_sha256':INVENTORY['sha256'],'caption':caption,'font':'Arial','dpi':list(dpi),'size_px':list(size),'size_mm':[fig.get_figwidth()*25.4,fig.get_figheight()*25.4],'text_items_checked':n,'text_overlap_or_clipping':False,'outputs':[str(path.with_suffix(s).relative_to(ROOT)) for s in ('.png','.pdf')]}
 if extra:record.update(extra)
 path.with_suffix('.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 RECORDS.append(record);plt.close(fig)
 print('Saved',name,flush=True)


def overview():
 fig=figure(180,110);title(fig,'Finite element model overview')
 entries=[('Intact',['image18.png']),*[(n,files) for n,files in zip(MODELS,[['image17.png','image16.png'],['image4.png','image15.png'],['image19.png','image20.png'],['image5.png','image21.png']])]]
 centers=[.075,.270,.475,.680,.885]
 sources=[]
 for i,((name,files),center) in enumerate(zip(entries,centers)):
  fig.text(center,.855,name,ha='center',va='center',fontsize=11.5,fontweight='bold')
  offsets=[0] if len(files)==1 else [-.05,.05]
  for k,(file,dx) in enumerate(zip(files,offsets)):
   s=pic_by_file(2,file);sources.append(s['extracted'])
   picture=load_picture(s)
   occupied=np.any(picture[:,:,:3]<246,axis=-1)
   yy,xx=np.where(occupied)
   picture=picture[max(0,yy.min()-2):min(len(picture),yy.max()+3),max(0,xx.min()-2):min(picture.shape[1],xx.max()+3)]
   hmm=57.;wmm=hmm*picture.shape[1]/picture.shape[0]
   ax=fig.add_axes([center+dx-wmm/360,.24,wmm/180,hmm/110]);ax.imshow(picture,aspect='equal');ax.axis('off')
   fig.text(center+dx,.197,'Full' if k==0 else 'Section',ha='center',fontsize=9,color=MUTED)
 coordinates(fig,[.018,.025,.095,.125])
 fig.legend([Patch(facecolor='#59c6c6',edgecolor='#459d9d'),Patch(facecolor='#ed8a3d',edgecolor='#ce672d'),Patch(facecolor='#afb3b5',edgecolor='#7a8185')],['Host / intact bone','Allograft','Implants and screws'],ncol=3,loc='center',bbox_to_anchor=(.59,.069),frameon=False,fontsize=9.5,columnspacing=1.2,handlelength=1.4)
 save(fig,'fe_model_overview_refined',2,'Overview of the five finite element models used in the study. From left to right: intact femur, transverse osteotomy reconstruction with lateral plate fixation, dovetail osteotomy reconstruction with lateral plate fixation, transverse osteotomy reconstruction with intramedullary nail fixation, and dovetail osteotomy reconstruction with intramedullary nail fixation. Reconstructed models are shown in full and sectional views; the intact femur is shown in full view.',{'source_images':sources,'geometry_source':'Original embedded PowerPoint views, unchanged; no synthetic sectional view of the intact femur is introduced.'})


def contact_definitions():
 fig=figure(180,175);title(fig,'Contact definitions')
 allshapes=INVENTORY['slides']['4']['shapes']
 groups=[([2.60,.25,4.32,6.08],['image4.png','image15.png'],'(a) Dovetail Plate'),([6.80,.25,4.30,6.08],['image5.png','image21.png'],'(b) Dovetail Nail')]
 lines=[]
 for i,(box,names,name) in enumerate(groups):
  ax=fig.add_axes([.025+i*.49,.16,.455,.715]);ax.set_aspect('equal')
  x,y,w,h=box;ax.set_xlim(x,x+w);ax.set_ylim(y+h,y);ax.axis('off')
  for file in names:
   s=pic_by_file(4,file);px,py,pw,ph=bbox(s);ax.imshow(load_picture(s),extent=[px,px+pw,py+ph,py],origin='upper')
  for s in allshapes:
   if s['type']!='cxnSp':continue
   b=bbox(s)
   if b is None:continue
   px,py,pw,ph=b
   if not x<px+pw/2<x+w:continue
   e=shape_xml(s);transform=e.find('.//a:xfrm',NS)
   color=e.find('.//a:srgbClr',NS)
   if color is None:continue
   code=color.get('val');c=GREEN if code=='43FF43' else RED if code=='FF0000' else None
   if c is None:continue
   start=[px+pw if transform.get('flipH')=='1' else px,py+ph if transform.get('flipV')=='1' else py]
   end=[px if transform.get('flipH')=='1' else px+pw,py if transform.get('flipV')=='1' else py+ph]
   line,=ax.plot([start[0],end[0]],[start[1],end[1]],color=c,lw=1.35,solid_capstyle='round',zorder=4)
   line.set_path_effects([patheffects.Stroke(linewidth=2.2,foreground='white'),patheffects.Normal()])
   lines.append({'shape_id':s['id'],'contact':'frictional' if c==GREEN else 'bonded','start_original_inches':start,'end_original_inches':end})
  fig.text(.252+i*.49,.91,name,ha='center',fontsize=12,fontweight='bold')
  fig.text(.15+i*.49,.143,'Full',ha='center',fontsize=9.5,color=MUTED)
  fig.text(.35+i*.49,.143,'Section',ha='center',fontsize=9.5,color=MUTED)
 coordinates(fig,[.02,.022,.10,.10])
 fig.legend([Line2D([0],[0],color=GREEN,lw=2),Line2D([0],[0],color=RED,lw=2)],['Frictional contact','Bonded contact'],ncol=2,loc='center',bbox_to_anchor=(.60,.065),frameon=False,fontsize=10.5,columnspacing=1.6,handlelength=1.7)
 assert len(lines)==96,len(lines)
 save(fig,'dovetail_contact_definitions_refined',4,'Contact definitions used in the dovetail osteotomy reconstruction models. (a) Plate-stabilized dovetail reconstruction. (b) Intramedullary nail-stabilized dovetail reconstruction. Green regions indicate frictional contact definitions, and red regions indicate bonded contact definitions.',{'contact_annotations':lines,'source_geometry_images':['image4.png','image15.png','image5.png','image21.png'],'contact_assignments_unchanged':True})


def loading_conditions():
 fig=figure(180,178);title(fig,'Loading and boundary conditions')
 image=load_picture(pic_by_file(2,'image4.png'));height,width=image.shape[:2]
 labels=['1  Screw\npretension','2  Lock\npretension','3a  Torsional\nloading','3b  Compressive\nloading']
 bolt_y=[229,252,275,302,416,443,466,489]
 for i,label in enumerate(labels):
  ax=fig.add_axes([.025+i*.245,.215,.215,.64]);ax.imshow(image,extent=[0,width,height,0],origin='upper');ax.set_xlim(-15,width+15);ax.set_ylim(height+22,-35);ax.axis('off');ax.set_aspect('equal')
  fig.text(.1325+i*.245,.895,label,ha='center',va='center',fontsize=11.5,fontweight='bold')
  if i==0:
   for y in bolt_y:
    x=190-(y-229)*.17
    for a,b in [((x-43,y-6),(x-7,y)),((x+43,y+6),(x+7,y))]:
     arrow=FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,lw=1.5,color=RED,zorder=4);ax.add_patch(arrow)
   fig.text(.1325,.19,'1000 N per screw',ha='center',fontsize=9.5,color=RED)
  elif i==1:
   for y in bolt_y:
    x=205-(y-229)*.17
    ax.add_patch(Rectangle((x-4,y-3),8,7,fc=GREY,ec='white',lw=.4,zorder=4))
    ax.plot([x-3,x-3,x+3,x+3],[y-3,y-8,y-8,y-3],color=GREY,lw=.85,zorder=4)
   fig.text(.3775,.19,'Pretension locked',ha='center',fontsize=9.5,color=MUTED)
  elif i==2:
   # Axial moment vector: the double arrowhead identifies a moment about +Z.
   ax.annotate('',(143,-25),(143,108),arrowprops={'arrowstyle':'-|>','color':RED,'lw':1.7,'mutation_scale':13},zorder=4)
   ax.annotate('',(143,-2),(143,20),arrowprops={'arrowstyle':'-|>','color':RED,'lw':1.7,'mutation_scale':13},zorder=4)
   fig.text(.6225,.19,'10 N·m about Z',ha='center',fontsize=9.5,color=RED)
  else:
   ax.annotate('',(143,120),(143,-25),arrowprops={'arrowstyle':'-|>','color':RED,'lw':1.7,'mutation_scale':13},zorder=4)
   fig.text(.8675,.19,'2000 N along −Z',ha='center',fontsize=9.5,color=RED)
  ax.plot([35,137],[height-9,height-9],color=GREY,lw=1.6,zorder=4)
  for x in np.linspace(38,135,8):ax.plot([x,x-10],[height-9,height+4],color=GREY,lw=.8,zorder=4)
 coordinates(fig,[.019,.025,.105,.115])
 fig.text(.57,.129,'Plate constructs: 1 → 2 → 3a or 3b',ha='center',fontsize=10.5)
 fig.text(.57,.095,'Intact and nail constructs: external loading only',ha='center',fontsize=10)
 fig.text(.57,.058,'Distal femur fully fixed in all models',ha='center',fontsize=10,color=MUTED)
 save(fig,'loading_boundary_conditions_refined',5,'Loading and boundary conditions used in the analyses. For plate-stabilized reconstructions, step 1 represents screw pretension, step 2 represents locking of the pretension, and step 3 represents application of either torsional loading (3a) or axial compressive loading (3b). The intact and intramedullary nail-stabilized models were subjected only to the external loading step. The distal femur was fully constrained in all models.',{'geometry_source':'Original clean dovetail-plate full view from slide 2; loading symbols redrawn from slide 5.','screw_pretension_N':1000,'pretension_screws':8,'torque_Nm':10,'compression_force_N':2000,'arrows_are_schematic':True})


def stiffness():
 fig=figure(180,140)
 torsion=[16.,86.,9.,68.];compression=[94.4,100.,103.,106.]
 bar_labels=[];bar_patches=[]
 for i,(values,letter) in enumerate([(torsion,'a'),(compression,'b')]):
  ax=fig.add_axes([.10+i*.48,.195,.39,.775]);x=np.arange(4)
  bars=ax.bar(x,values,width=.58,color='#626970',zorder=3)
  bar_patches.extend(bars)
  ax.set_ylim(0,120);ax.set_yticks(np.arange(0,121,20));ax.grid(axis='y',color='#e0e3e6',lw=.7,zorder=0)
  ax.axhline(100,color='#818a91',lw=1,ls=(0,(4,3)),zorder=2)
  ax.set_xticks(x,MODELS,fontsize=9.5);ax.tick_params(axis='x',length=0,pad=6);ax.tick_params(axis='y',labelsize=9.5)

  for pos,value in zip(x,values):
   bar_labels.append(ax.text(pos,value/2,f'{value:.0f}%',ha='center',va='center',fontsize=9.5,fontweight='normal',color='white'))
  if i==0:ax.set_ylabel('Stiffness relative to intact femur (%)',fontsize=10.5,labelpad=6)
  from matplotlib.patches import FancyBboxPatch
  cx,cy=.055+i*.48,.157
  box_width,box_height=6/180,7/140
  box=FancyBboxPatch((cx-box_width/2,cy-box_height/2),box_width,box_height,
                    boxstyle='round,pad=0,rounding_size=0.005',transform=fig.transFigure,
                    facecolor='white',edgecolor='#666666',linewidth=1.0)
  fig.add_artist(box)
  fig.text(cx,cy,letter,ha='center',va='center',fontsize=11.5,fontweight='bold',color='black')
 fig.text(.51,.052,'Dashed line: intact femur = 100%',ha='center',fontsize=10,color=MUTED)
 from matplotlib.text import Text
 for text in fig.findobj(match=Text):text.set_color('white' if text in bar_labels else 'black')
 fig.canvas.draw();renderer=fig.canvas.get_renderer()
 for label,bar in zip(bar_labels,bar_patches):
  text_box=label.get_window_extent(renderer);bar_box=bar.get_window_extent(renderer)
  assert bar_box.contains(text_box.x0,text_box.y0) and bar_box.contains(text_box.x1,text_box.y1),'Percentage must fit inside its column'
 rows=[{'model':name.replace('\n',' '),'torsional_stiffness_percent':a,'compressive_stiffness_percent':b} for name,a,b in zip(MODELS,torsion,compression)]
 path=OUT/'relative_construct_stiffness_refined.csv'
 with path.open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 save(fig,'relative_construct_stiffness_refined',12,'Relative torsional and relative compressive stiffness of the reconstructed femur models. Stiffness values are normalized to the corresponding intact femur stiffness, with the intact femur defined as 100%. (a) Torsional loading. (b) Compressive loading.',{'data':rows,'torsion_source':'Manuscript torsional stiffness annotations: 16%, 86%, 9%, 68%; not recalculated by this illustration script.','compression_source':'Original slide 12 chart cached values: 0.944, 1.0, 1.03, 1.06; unchanged.','data_csv':str(path.relative_to(ROOT)),'y_axis_shared_percent':[0,120],'percentage_labels':{'placement':'centered inside columns','color':'white','font_size_pt':9.5,'font_weight':'normal','all_eight_fit_inside_their_columns':True},'other_text_color':'black','overall_headline':False,'panel_annotations':{'letters':['a','b'],'style':'rounded white boxes with grey border and black Arial letters','placement':'below and to the left of each plot, aligned with the model labels','box_size_mm':[6,7],'font_size_pt':11.5,'font_weight':'bold','load_case_titles_removed':True},'layout_revision':'Canvas retained at 180 x 140 mm; panel axes extended upward from 88.5% to 97% of the figure height, with all text sizes unchanged.','panel_axes_positions':[[.10+i*.48,.195,.39,.775] for i in range(2)]})


# The original signed legend has 28 bands and 27 finite boundaries. End bands
# extend beyond ±70 MPa; the upper 82.5 MPa torsional peak is therefore retained.
BOUNDS=np.array([-70,-60,-50,-40,-30,-25,-20,-15,-10,-5,-2.5,-1.25,-.625,0,.625,1.25,2.5,5,10,15,20,25,30,40,50,60,70],float)

def source_palette():
 im=np.asarray(Image.open(REVIEW/'image37.png').convert('RGB'),float)/255
 # Read the un-antialiased centre of the original, common ANSYS colour bar.
 edges=np.linspace(10,657,29)
 colors=[]
 for a,b in zip(edges[:-1],edges[1:]):
  y=round((a+b)/2)
  colors.append(np.median(im[y-2:y+3,49:63,:],axis=(0,1)))
 colors=np.asarray(colors)
 hues=rgb_to_hsv(colors)[:,0]
 assert np.all(np.diff(hues)>0),('Original band colours not monotonic',hues)
 assert len(colors)==28
 # Legend is top-to-bottom high-to-low; output ordering is low-to-high.
 return colors[::-1]

def recolor_bands(image,old,new):
 rgb=np.asarray(image,dtype=float)/255
 hsv=rgb_to_hsv(rgb);oldh=rgb_to_hsv(old)[:,0]
 delta=np.abs(hsv[:,:,0,None]-oldh);delta=np.minimum(delta,1-delta)
 classes=np.argmin(delta,axis=-1)
 # Low-chroma white edges and grey shadows retain their neutral contribution.
 high=rgb.max(axis=-1);low=rgb.min(axis=-1);chroma=high-low
 mask=chroma>.035
 colored=rgb.copy();colored[mask]=chroma[mask,None]*new[classes[mask],:3]+low[mask,None]
 assert np.isfinite(colored).all() and colored.min()>=0 and colored.max()<=1+1e-9
 # The palette change must be one-to-one for every non-neutral source pixel.
 newh=rgb_to_hsv(new[:,:3])[:,0]
 hue=rgb_to_hsv(colored)[:,:,0]
 d=np.abs(hue[:,:,None]-newh);d=np.minimum(d,1-d)
 roundtrip=np.argmin(d,axis=-1)
 assert np.array_equal(roundtrip[mask],classes[mask]),'Stress-band identity changed during palette replacement'
 return np.uint8(np.clip(colored*255+.5,0,255)),{'colored_pixels':int(mask.sum()),'stress_band_identity_roundtrip_exact':True,'spatial_pixels_resampled':False}

def stress_panels(slide):
 ps=pictures(slide)
 full=sorted([s for s in ps if abs(bbox(s)[3]-2.3622)<.005],key=lambda s:(round(bbox(s)[1],1),bbox(s)[0]))
 assert len(full)==16,(slide,len(full))
 insets=sorted([s for s in ps if abs(bbox(s)[3]-.7874)<.005 and bbox(s)[1]<1],key=lambda s:bbox(s)[0])
 lower=sorted([s for s in ps if abs(bbox(s)[3]-.7874)<.005 and bbox(s)[1]>6],key=lambda s:bbox(s)[0])
 assert len(insets)==len(lower)==4,(slide,len(insets),len(lower))
 rectangles=[]
 for s in INVENTORY['slides'][str(slide)]['shapes']:
  if s['name'].startswith('Rectangle'):
   b=bbox(s)
   if b is not None and abs(b[2]-.3937)<.01:rectangles.append(s)
 rectangles=sorted(rectangles,key=lambda s:(round(bbox(s)[1]),bbox(s)[0]))
 assert len(rectangles)==8
 return full[:8],full[8:],insets,lower,rectangles[:4],rectangles[4:]

def stress_figure(slide):
 load='torsion' if slide==7 else 'compression'
 peaks=[31.5,52.3,7.9,82.5] if slide==7 else [33.8,29.8,6.9,6.5]
 valleys=[-27.2,-40.1,-11.8,-42.] if slide==7 else [-35.5,-44.2,-8.4,-19.5]
 old=source_palette();new=stress_cmap()(np.linspace(0,1,28))
 palette=ListedColormap(new[1:-1]);palette.set_under(new[0]);palette.set_over(new[-1])
 norm=BoundaryNorm(BOUNDS,palette.N)
 fullmax,fullmin,inmax,inmin,boxmax,boxmin=stress_panels(slide)
 fig=figure(180,250);title(fig,load.capitalize()+': bone principal stresses','Maximum principal stress (top) · Minimum principal stress (bottom)')
 centers=[.135,.38,.625,.87];records=[]
 for j,center in enumerate(centers):
  fig.text(center,.906,MODELS[j],ha='center',va='center',fontsize=11.5,fontweight='bold')
  for top,full,ins,boxes,values,color in [(True,fullmax,inmax,boxmax,peaks,RED),(False,fullmin,inmin,boxmin,valleys,BLUE)]:
   y=.515 if top else .227
   for view in (0,1):
    s=full[2*j+view];original=load_picture(s);recolored,audit=recolor_bands(original,old,new)
    path=STAGE/f'{load}_model_{j+1}_{"maximum" if top else "minimum"}_{"anterior" if view==0 else "medial"}.png'
    Image.fromarray(recolored).save(path,dpi=(DPI,DPI))
    hmm=.245*250;wmm=hmm*recolored.shape[1]/recolored.shape[0]
    view_center=center-.053+view*.109
    ax=fig.add_axes([view_center-wmm/360,y,wmm/180,.245]);ax.imshow(recolored,aspect='equal');ax.axis('off')
    fig.text(center-.053+view*.109,y-.008,'a' if view==0 else 'b',ha='center',fontsize=9.5,color=MUTED)
    if view==0:
     px,py,pw,ph=bbox(s);bx,by,bw,bh=bbox(boxes[j]);height,width=recolored.shape[:2]
     xx=(bx-px)/pw*width;yy=(by-py)/ph*height;ww=bw/pw*width;hh=bh/ph*height
     assert 0<=xx<width and 0<=yy<height
     ax.add_patch(Rectangle((xx,yy),ww,hh,fill=False,ec='white',lw=2.7,zorder=4))
     ax.add_patch(Rectangle((xx,yy),ww,hh,fill=False,ec=color,lw=1.4,zorder=5))
    records.append({'source_image':s['extracted'],'source_sha256':s['sha256'],'view':'anterior' if view==0 else 'medial','component':'maximum principal' if top else 'minimum principal',**audit})
   # Surface close-up carries the original extreme value, not a value derived from pixel colours.
   s=ins[j];recolored,audit=recolor_bands(load_picture(s),old,new)
   ax=fig.add_axes([center-.074,.781 if top else .108,.148,.106]);ax.imshow(recolored,aspect='equal');ax.set_xticks([]);ax.set_yticks([])
   for spine in ax.spines.values():spine.set_visible(True);spine.set_color(color);spine.set_linewidth(1.4)
   value=values[j];label=f'{value:+g} MPa' if value>0 else f'{value:g} MPa'
   fig.text(center,.765 if top else .091,label,ha='center',fontsize=10.5,fontweight='bold',color=color)
   records.append({'source_image':s['extracted'],'source_sha256':s['sha256'],'component':'maximum principal close-up' if top else 'minimum principal close-up','original_extreme_MPa':value,**audit})
 fig.add_artist(Line2D([.02,.98],[.485,.485],transform=fig.transFigure,color='#dce1e4',lw=.7))
 coordinates(fig,[.018,.026,.095,.052],'anterior','(a) Anterior')
 coordinates(fig,[.18,.026,.095,.052],'medial','(b) Medial')
 cax=fig.add_axes([.392,.044,.57,.014])
 bar=ColorbarBase(cax,cmap=palette,norm=norm,boundaries=BOUNDS,spacing='uniform',extend='both',extendfrac=.035,orientation='horizontal',ticks=[-70,-30,-10,-2.5,0,2.5,10,30,70])
 bar.ax.set_xticklabels([str(v).replace('-',chr(0x2212)) for v in [-70,-30,-10,-2.5,0,2.5,10,30,70]])
 bar.ax.tick_params(labelsize=9,pad=3,length=3);bar.set_label('Principal stress (MPa)',fontsize=10,labelpad=4)
 caption=('Principal stress distributions in the bone segments under torsional loading.' if slide==7 else 'Principal stress distributions in the bone segments of the reconstructions under axial compressive loading.')+' Anterior (a) and medial (b) views are shown. Red boxes indicate the osteotomy surface regions containing the maximum tensile principal stress, and blue boxes indicate the osteotomy surface regions containing the maximum compressive principal stress. Coordinate systems are included for orientation.'
 save(fig,load+'_bone_principal_stress_refined',slide,caption,{'panels':records,'maximum_principal_extrema_MPa':peaks,'minimum_principal_extrema_MPa':valleys,'stress_scale':{'finite_boundaries_MPa':BOUNDS.tolist(),'spacing':'uniform widths for original non-uniform physical intervals','end_bands':'below -70 and above +70 MPa; shown by colour-bar extensions','cmap':'Shared stress_turbo_low_range palette, assigned one-to-one to original stress bands','common_across_models_and_both_loads':True},'scientific_preservation':'Original rendered contour geometry, original stress-band membership and stated extrema retained. Original pixels are not converted into new numerical stress measurements. Palette substitution preserves the neutral lighting component. No solver or native stress extraction rerun.'})


def main():
 global INVENTORY
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--powerpoint',type=Path,help='Original manuscript presentation; embedded sources are extracted locally.')
 parser.add_argument('--only',choices=['overview','contacts','loading','stiffness','torsion','compression'],nargs='*')
 args=parser.parse_args()
 if args.powerpoint:
  from .powerpoint_sources import prepare_sources
  INVENTORY=prepare_sources(args.powerpoint,REVIEW,ROOT)
 elif (REVIEW/'inventory.json').is_file():
  INVENTORY=json.loads((REVIEW/'inventory.json').read_text(encoding='utf-8'))
 else:
  parser.error('Supply --powerpoint PATH to the original manuscript presentation.')
 STAGE.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 font=font_manager.findfont('Arial',fallback_to_default=False)
 assert digest(INVENTORY['source'])==INVENTORY['sha256']
 targets={'overview':overview,'contacts':contact_definitions,'loading':loading_conditions,'stiffness':stiffness,'torsion':lambda:stress_figure(7),'compression':lambda:stress_figure(9)}
 with plt.rc_context(STYLE):
  for key in args.only or targets:
   print('Building',key,flush=True);targets[key]()
 assert digest(INVENTORY['source'])==INVENTORY['sha256'],'Original PowerPoint changed'
 previous=json.loads((STAGE/'manifest.json').read_text(encoding='utf-8'))['figures'] if (STAGE/'manifest.json').is_file() else []
 merged={r['figure']:r for r in previous}
 merged.update({r['figure']:r for r in RECORDS})
 manifest={'source_powerpoint_unchanged':True,'source_powerpoint_sha256':INVENTORY['sha256'],'font_file':font,'figures':list(merged.values())}
 (STAGE/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

if __name__=='__main__':main()
