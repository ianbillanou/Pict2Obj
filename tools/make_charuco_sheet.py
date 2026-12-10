"""Pict2Obj marker sheet v2: full-page ChArUco board with a plain grey centre for the object.

Usage: python3 tools/make_charuco_sheet.py OUTPUT_DIR
Writes pict2obj_feuille_A4.pdf, preview.png and layout.json. The layout must match
app/src/main/java/com/pict2obj/capture/MarkerSheet.kt (CharucoLayout) and the sheet filter.
"""
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = (sys.argv[1] if len(sys.argv) > 1 else '.').rstrip('/') + '/'
DPI = 300
mm = lambda v: int(round(v * DPI / 25.4))
PAGE_W, PAGE_H = 210.0, 297.0
SQUARES_X, SQUARES_Y = 7, 10
SQUARE, MARKER = 26.0, 19.5  # mm
FIRST_ID = 10  # ids 0..9 belong to the v1 sheet
BLANK_COLS, BLANK_ROWS = range(1, 6), range(2, 8)  # grey centre, in squares

d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
n_markers = SQUARES_X * SQUARES_Y // 2
ids = np.arange(FIRST_ID, FIRST_ID + n_markers, dtype=np.int32)
board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE / 1000, MARKER / 1000, d, ids)
bw, bh = SQUARES_X * SQUARE, SQUARES_Y * SQUARE
img = board.generateImage((mm(bw), mm(bh)), marginSize=0, borderBits=1)

page = Image.new('L', (mm(PAGE_W), mm(PAGE_H)), 255)
ox, oy = (PAGE_W - bw) / 2, (PAGE_H - bh) / 2
page.paste(Image.fromarray(img), (mm(ox), mm(oy)))
dr = ImageDraw.Draw(page)
# Neutral mid-grey matte centre: plain background under the object.
x0, y0 = ox + BLANK_COLS.start * SQUARE, oy + BLANK_ROWS.start * SQUARE
x1, y1 = ox + BLANK_COLS.stop * SQUARE, oy + BLANK_ROWS.stop * SQUARE
dr.rectangle([mm(x0), mm(y0), mm(x1) - 1, mm(y1) - 1], fill=128)
try:
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', mm(3.2))
except Exception:
    f = ImageFont.load_default()
cx = PAGE_W / 2
dr.text((mm(cx), mm(y0 + 8)), "Pict2Obj v2 - objet au centre", fill=255, font=f, anchor="mm")
dr.text((mm(cx), mm(y0 + 14)), "Imprimer à 100 % (taille réelle)", fill=255, font=f, anchor="mm")
# 4 cm ruler at the bottom of the grey zone.
ry = mm(y1 - 8)
rx = mm(cx - 20)
dr.line([(rx, ry), (rx + mm(40), ry)], fill=255, width=mm(0.5))
for k in range(5):
    dr.line([(rx + mm(10 * k), ry - mm(2)), (rx + mm(10 * k), ry + mm(2))], fill=255, width=mm(0.4))
dr.text((mm(cx), mm(y1 - 3.5)), "Ce trait doit mesurer 4 cm", fill=255, font=f, anchor="mm")
page.save(OUT + 'pict2obj_feuille_A4.pdf', resolution=DPI)
page.save(OUT + 'preview.png')

# Chessboard corners usable for the pose: the 4 squares around them are all printed.
def printed(c, r):
    return not (c in BLANK_COLS and r in BLANK_ROWS)

usable = []
for cid in range((SQUARES_X - 1) * (SQUARES_Y - 1)):
    c, r = cid % (SQUARES_X - 1) + 1, cid // (SQUARES_X - 1) + 1
    if all(printed(cc, rr) for cc in (c - 1, c) for rr in (r - 1, r)):
        usable.append(cid)
layout = {
    'version': 2, 'dictionary': 'DICT_4X4_50', 'squares': [SQUARES_X, SQUARES_Y],
    'square_m': SQUARE / 1000, 'marker_m': MARKER / 1000, 'first_id': FIRST_ID,
    'board_origin_in_sheet_m': [-bw / 2000, -bh / 2000],
    'grey_centre_m': [[(x0 - PAGE_W / 2) / 1000, (y0 - PAGE_H / 2) / 1000], [(x1 - PAGE_W / 2) / 1000, (y1 - PAGE_H / 2) / 1000]],
    'usable_corner_ids': usable,
}
json.dump(layout, open(OUT + 'layout.json', 'w'), indent=1)
print(n_markers, 'markers,', len(usable), 'usable corners, grey', layout['grey_centre_m'])
