import cv2, numpy as np, json
from PIL import Image, ImageDraw, ImageFont
DPI=300; mm=lambda v: int(round(v*DPI/25.4))
W,H=210,297; S=32.0
centers=[(x,z) for x in (-81,81) for z in (-124.5,-41.5,41.5,124.5)]+[(0,-124.5),(0,124.5)]
d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
page=Image.new('L',(mm(W),mm(H)),255); dr=ImageDraw.Draw(page)
for i,(x,z) in enumerate(centers):
    m=cv2.aruco.generateImageMarker(d,i,mm(S),borderBits=1)
    page.paste(Image.fromarray(m),(mm(W/2+x-S/2),mm(H/2+z-S/2)))
try: f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',mm(4))
except Exception: f=ImageFont.load_default()
# 10 cm ruler
y=mm(H/2+60); x0=mm(W/2-50); dr.line([(x0,y),(x0+mm(100),y)],fill=0,width=mm(0.5))
for k in range(11): dr.line([(x0+mm(10*k),y-mm(2)),(x0+mm(10*k),y+mm(2))],fill=0,width=mm(0.4))
dr.text((mm(W/2),y+mm(6)),"Ce trait doit mesurer 10 cm",fill=0,font=f,anchor="mm")
dr.text((mm(W/2),mm(H/2-70)),"Pict2Obj",fill=0,font=f,anchor="mm")
dr.text((mm(W/2),mm(H/2-63)),"Pose l'objet au centre",fill=0,font=f,anchor="mm")
dr.text((mm(W/2),mm(H/2-56)),"Imprimer à 100 % (taille réelle)",fill=0,font=f,anchor="mm")
dr.rectangle([mm(W/2-40),mm(H/2-40),mm(W/2+40),mm(H/2+40)],outline=180,width=mm(0.4))
page.save('/tmp/sheet/pict2obj_feuille_A4.pdf',resolution=DPI)
page.save('/tmp/sheet/preview.png')
json.dump({'marker_size_m':S/1000,'centers_m':[[x/1000,z/1000] for x,z in centers]},open('/tmp/sheet/layout.json','w'))
print(len(centers), page.size)
