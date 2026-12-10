# Synthetic test of the v2 sheet detection (mirrors MarkerSheet.kt). Usage: cd OUT && python3 tools/sim_charuco_sheet.py (needs preview.png/layout.json from make_charuco_sheet.py)
import cv2,numpy as np,json,sys
L=json.load(open('layout.json')); page=cv2.imread('preview.png',0)
DPI=300; px_per_m=DPI/0.0254
d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ids=np.arange(10,45,dtype=np.int32)
board=cv2.aruco.CharucoBoard((7,10),0.026,0.0195,d,ids)
OX,OY=L['board_origin_in_sheet_m']; usable=set(L['usable_corner_ids'])
det=cv2.aruco.ArucoDetector(d); cdet=cv2.aruco.CharucoDetector(board)
W,H,f=4000,2252,2713.0; K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]])
def render(rvec,tvec):
    # page pixel (u,v) -> sheet (x,0,z) with x=u/px-0.105, z=v/px-0.1485 ; OpenCV object (x, z, 0)? use plane coords (x,z)
    src=np.float32([[0,0],[page.shape[1],0],[page.shape[1],page.shape[0]],[0,page.shape[0]]])
    obj=np.array([[u/px_per_m-0.105, v/px_per_m-0.1485,0] for u,v in src])
    dst,_=cv2.projectPoints(obj,rvec,tvec,K,None)
    Hm=cv2.getPerspectiveTransform(src,np.float32(dst.reshape(-1,2)))
    im=cv2.warpPerspective(page,Hm,(W,H),borderValue=90)
    im=cv2.GaussianBlur(im,(3,3),0.8); im=np.clip(im+np.random.normal(0,3,im.shape),0,255).astype(np.uint8)
    return im
def locate(gray):
    s=2000/gray.shape[1]; small=cv2.resize(gray,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    corners,mids,_=det.detectMarkers(small)
    if mids is None: return None
    objp=[];imgp=[];n=0
    objs=board.getObjPoints(); bids=list(board.getIds().ravel())
    for c,i in zip(corners,mids.ravel()):
        if i not in bids: continue
        n+=1
        for j in range(4):
            o=objs[bids.index(i)][j]; objp.append([o[0]+OX,o[1]+OY,0]); imgp.append(c[0][j]/s)
    if n<4: return None
    # charuco corners on small image, then upscale
    cc,cid,_,_=cdet.detectBoard(small,markerCorners=corners,markerIds=mids)
    nc=0
    if cid is not None:
        ch=board.getChessboardCorners()
        for p,i in zip(cc,cid.ravel()):
            if i in usable: objp.append([ch[i][0]+OX,ch[i][1]+OY,0]); imgp.append(np.asarray(p).reshape(-1)[:2]/s); nc+=1
    imgp=np.float32(imgp).reshape(-1,1,2)
    cv2.cornerSubPix(gray,imgp,(7,7),(-1,-1),(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_COUNT,30,0.01))
    objp=np.float64(objp)
    ok,rv,tv=cv2.solvePnP(objp,imgp,K,None,flags=cv2.SOLVEPNP_SQPNP)
    ok,rv,tv=cv2.solvePnP(objp,imgp,K,None,rv,tv,True,cv2.SOLVEPNP_ITERATIVE)
    pr,_=cv2.projectPoints(objp,rv,tv,K,None); rms=np.sqrt(np.mean(np.sum((pr-imgp)**2,axis=2)))
    return rv,tv,n,nc,rms
np.random.seed(1)
res=[]
for case in range(12):
    # camera looking at a point near sheet centre from distance D, elevation e
    D=[0.30,0.35,0.22,0.18,0.15][case%5]; e=np.radians(25+5*(case%7)); a=np.radians(case*30)
    target=np.array([np.random.uniform(-0.03,0.03),np.random.uniform(-0.03,0.03),0])  # plane coords (x,z,0) ; plane normal -Z (towards cam)
    cam=target+D*np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),-np.sin(e)])
    fwd=(target-cam)/np.linalg.norm(target-cam); up=np.array([0,0,-1.0])
    x=np.cross(fwd,up); x/=np.linalg.norm(x); y=np.cross(fwd,x)
    R=np.stack([x,y,fwd]); tv=-R@cam; rv,_=cv2.Rodrigues(R)
    im=render(rv,tv); r=locate(im)
    if r is None: res.append((case,D,'none')); continue
    rv2,tv2,n,nc,rms=r; R2,_=cv2.Rodrigues(rv2); cam2=-R2.T@tv2.ravel()
    res.append((case,D,n,nc,round(rms,2),round(np.linalg.norm(cam2-cam)*1000,2)))
for r in res: print(r)
