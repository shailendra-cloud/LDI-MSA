"""Build fig_pipeline.drawio, Fig. 1 of the LDI-MSA paper (five numbered stages and the
evaluation protocol). Coordinates are in cm with y pointing up; 2 px per pt.
Run from this folder: python make_fig_pipeline.py"""
import base64, json, math
from xml.sax.saxutils import escape
from PIL import ImageFont

S = 2 * 28.3465                      # px per cm
H, Y0 = 4.58, 0.58                   # top and bottom of the canvas (cm)
W_CM = 18.2
def X(x): return round(x * S, 2)
def Y(y): return round((H - y) * S, 2)

# ------------------------------------------------------------------ colours
BASE = dict(diffblue='2A78D6', inkgray='52514E', midgray='898781', sl='D98E1F', sa='3A9A5B',
            sv='8A63C2', hone='3F4C9A', htwo='0F8B8D', hfive='B5413B', flameor='E8742A',
            yellow='FFFF00', white='FFFFFF', black='000000')
def rgb(h): return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
def mix(a, p, b='white'):
    ca, cb = rgb(BASE[a]), rgb(BASE[b])
    return '#%02X%02X%02X' % tuple(round(p / 100 * x + (1 - p / 100) * y) for x, y in zip(ca, cb))
def C(name): return '#' + BASE[name]
RED = '#C62828'

FONT = 'fontFamily=Times New Roman;'
_F = {'r': 'LiberationSerif-Regular', 'b': 'LiberationSerif-Bold', 'i': 'LiberationSerif-Italic'}
def tw(s, size, st='r'):
    return ImageFont.truetype('/usr/share/fonts/truetype/liberation/%s.ttf' % _F[st], size).getlength(s) / S

cells = []
_id = [1]
def nid():
    _id[0] += 1
    return 'c%d' % _id[0]

def vertex(x0, y0, x1, y1, style, value=''):
    x, y = X(min(x0, x1)), Y(max(y0, y1))
    w, h = round(abs(x1 - x0) * S, 2), round(abs(y1 - y0) * S, 2)
    cells.append('<mxCell id="%s" value="%s" style="%s" vertex="1" parent="1">'
                 '<mxGeometry x="%s" y="%s" width="%s" height="%s" as="geometry"/></mxCell>'
                 % (nid(), escape(value, {'"': '&quot;'}), style, x, y, w, h))

def text(cx, cy, label, size=14, color='#000000', w=None, h=None, align='center', extra=''):
    """text centred at (cx, cy); for align=left cx is the left edge, for align=right the right edge"""
    lines = label.count('<br>') + 1
    h = h or (size * 1.25 * lines + 4) / S
    w = w or 3.0
    x0 = cx if align == 'left' else (cx - w if align == 'right' else cx - w / 2)
    style = ('text;html=1;whiteSpace=nowrap;spacing=0;' + FONT + 'fontSize=%d;fontColor=%s;align=%s;'
             'verticalAlign=middle;strokeColor=none;fillColor=none;%s') % (size, color, align, extra)
    vertex(x0, cy - h / 2, x0 + w, cy + h / 2, style, label)

def rect(x0, y0, x1, y1, fill='none', stroke='none', sw=1, radius=0, extra='', value='', size=14, color='#000000'):
    style = ('rounded=%d;absoluteArcSize=1;arcSize=%s;whiteSpace=wrap;html=1;fillColor=%s;strokeColor=%s;'
             'strokeWidth=%s;' + FONT + 'fontSize=%d;fontColor=%s;spacing=2;%s') % (
        1 if radius else 0, round(4 * radius, 2), fill, stroke, sw, size, color, extra)
    vertex(x0, y0, x1, y1, style, value)

def image(cx, cy, w, h, svg):
    data = base64.b64encode(svg.encode()).decode()
    style = 'shape=image;html=1;imageAspect=0;aspect=fixed;image=data:image/svg+xml,%s;' % data
    vertex(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, style)

def edge(points, style, value=''):
    pts = [(X(x), Y(y)) for x, y in points]
    mid = ''.join('<mxPoint x="%s" y="%s"/>' % p for p in pts[1:-1])
    arr = '<Array as="points">%s</Array>' % mid if mid else ''
    cells.append('<mxCell id="%s" value="%s" style="%s" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                 '<mxPoint x="%s" y="%s" as="sourcePoint"/><mxPoint x="%s" y="%s" as="targetPoint"/>%s'
                 '</mxGeometry></mxCell>' % (nid(), escape(value, {'"': '&quot;'}), style,
                                             pts[0][0], pts[0][1], pts[-1][0], pts[-1][1], arr))

ARR = ('html=1;rounded=0;endArrow=classicThin;endFill=1;endSize=5;startArrow=none;strokeColor=%s;strokeWidth=1;'
       % C('inkgray'))
WB = ('html=1;rounded=1;arcSize=12;endArrow=classicThin;endFill=1;endSize=5;strokeColor=%s;strokeWidth=1.1;'
      'dashed=1;fixDash=1;dashPattern=4 2.4;') % C('diffblue')
ONE = ('html=1;curved=1;endArrow=classicThin;endFill=1;endSize=5;strokeColor=%s;strokeWidth=1;'
       'dashed=1;fixDash=1;dashPattern=3.2 2;') % mix('diffblue', 85, 'black')
LEAK = ('html=1;rounded=0;endArrow=classicThin;endFill=1;endSize=5;strokeColor=%s;strokeWidth=1;'
        'dashed=1;fixDash=1;dashPattern=3.2 2.4;') % C('midgray')
LEAD = ('html=1;rounded=0;endArrow=none;startArrow=none;strokeColor=%s;strokeWidth=0.9;'
        'dashed=1;fixDash=1;dashPattern=1.2 1.8;') % C('htwo')

# ------------------------------------------------------------------ small SVG icons
def snow_svg():
    segs = []
    for a in (0, 60, 120):
        r = math.radians(a)
        def rot(x, y): return (x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r))
        segs.append((rot(-0.105, 0), rot(0.105, 0)))
        for sx, ang in ((0.065, 40), (0.065, -40), (-0.065, 140), (-0.065, -140)):
            p0 = (sx, 0); p1 = (sx + 0.04 * math.cos(math.radians(ang)), 0.04 * math.sin(math.radians(ang)))
            segs.append((rot(*p0), rot(*p1)))
    d = ''.join('<line x1="%.4f" y1="%.4f" x2="%.4f" y2="%.4f"/>' % (a[0], -a[1], b[0], -b[1]) for a, b in segs)
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-0.13 -0.13 0.26 0.26">'
            '<g stroke="%s" stroke-width="0.0155" stroke-linecap="round" fill="none">%s</g></svg>' % (mix('hone', 85, 'black'), d))

def flame_svg():
    outer = ('M0 0.11 C-0.1 0.11 -0.11 0 -0.055 -0.065 C-0.045 -0.025 -0.025 -0.02 -0.02 -0.045 '
             'C0 -0.085 0 -0.12 0.025 -0.14 C0.045 -0.07 0.11 -0.03 0.09 0.045 C0.075 0.1 0.035 0.11 0 0.11 Z')
    inner = ('M0 0.09 C-0.045 0.09 -0.055 0.035 -0.022 -0.01 C-0.01 -0.03 0.01 -0.04 0.012 -0.065 '
             'C0.035 -0.025 0.055 0 0.045 0.045 C0.035 0.08 0.02 0.09 0 0.09 Z')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-0.12 -0.15 0.24 0.27">'
            '<path d="%s" fill="%s"/><path d="%s" fill="%s"/></svg>' % (outer, C('flameor'), inner, mix('yellow', 75, 'flameor')))

def hatch_svg(w=12, h=26):
    lines = ''.join('<line x1="%d" y1="%d" x2="%d" y2="0"/>' % (c, h, c + h) for c in range(-h, w + 1, 5))
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" preserveAspectRatio="none">'
            '<rect width="%d" height="%d" fill="#FFFFFF"/><g stroke="%s" stroke-width="1.15">%s</g></svg>'
            % (w, h, w, h, mix('inkgray', 85), lines))

def bubble_svg():
    s8 = mix('sl', 80, 'black')
    lines = ''.join('<line x1="-0.14" y1="%.3f" x2="%.3f" y2="%.3f"/>' % (-yy, -0.14 + ww, -yy)
                    for yy, ww in ((0.06, 0.28), (0.015, 0.22), (-0.03, 0.25)))
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-0.22 -0.14 0.44 0.32">'
            '<rect x="-0.20" y="-0.12" width="0.40" height="0.21" rx="0.012" fill="%s" stroke="%s" stroke-width="0.0141"/>'
            '<polygon points="-0.12,0.09 -0.05,0.09 -0.14,0.16" fill="%s"/>'
            '<g stroke="%s" stroke-width="0.0123">%s</g></svg>' % (mix('sl', 12), s8, s8, s8, lines))

def wave_svg():
    pts = []
    for i in range(111):
        x = 0.16 + (0.70 - 0.16) * i / 110
        y = 0.14 * math.sin(math.radians(x * 5600)) * (0.35 + 0.65 * abs(math.sin(math.radians(x * 480)))) * math.exp(-((x - 0.43) ** 2) / 0.06)
        pts.append('%.4f,%.4f' % (x, -y))
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0.15 -0.16 0.56 0.32">'
            '<polyline points="%s" fill="none" stroke="%s" stroke-width="0.0159" stroke-linejoin="round"/></svg>'
            % (' '.join(pts), mix('sa', 80, 'black')))

def frames_svg():
    s7, s8 = mix('sv', 70, 'black'), mix('sv', 80, 'black')
    def r(x0, y0, x1, y1, stroke, fill, sw):
        return '<rect x="%.3f" y="%.3f" width="%.3f" height="%.3f" fill="%s" stroke="%s" stroke-width="%.4f"/>' % (
            x0, -y1, x1 - x0, y1 - y0, fill, stroke, sw)
    body = (r(-0.20, -0.12, 0.12, 0.14, s7, '#FFFFFF', 0.0106) + r(-0.13, -0.17, 0.19, 0.09, s8, mix('sv', 12), 0.0123)
            + '<circle cx="0.03" cy="0.04" r="0.075" fill="#FFFFFF" stroke="%s" stroke-width="0.0123"/>' % s8
            + '<circle cx="0.004" cy="0.025" r="0.01" fill="%s"/><circle cx="0.056" cy="0.025" r="0.01" fill="%s"/>' % (s8, s8))
    cx, cy = 0.032 * math.cos(math.radians(20)), -0.066 + 0.032 * math.sin(math.radians(20))
    ex, ey = cx + 0.032 * math.cos(math.radians(340)), cy + 0.032 * math.sin(math.radians(340))
    body += '<path d="M0 0.066 A0.032 0.032 0 0 0 %.4f %.4f" fill="none" stroke="%s" stroke-width="0.0106"/>' % (ex, -ey, s8)
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-0.215 -0.155 0.42 0.34">%s</svg>' % body

def loop_svg():
    """clockwise circular arrow with the gap at the top (sampled polyline, no SVG arc flags)"""
    r, cx, cy = 0.30, 0.5, 0.52
    p = lambda a: (cx + r * math.cos(math.radians(a)), cy - r * math.sin(math.radians(a)))
    a_start, a_end, a_tip = 62, -228, -250          # degrees, decreasing = clockwise on screen
    pts = ' '.join('%.4f,%.4f' % p(a_start + (a_end - a_start) * i / 60) for i in range(61))
    tip = p(a_tip)
    d = (math.sin(math.radians(a_tip)), math.cos(math.radians(a_tip)))   # screen direction of motion
    n = (-d[1], d[0])
    L, Wd = 0.20, 0.12
    b = (tip[0] - d[0] * L, tip[1] - d[1] * L)
    b1 = (b[0] + n[0] * Wd, b[1] + n[1] * Wd)
    b2 = (b[0] - n[0] * Wd, b[1] - n[1] * Wd)
    col = mix('diffblue', 85, 'black')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1">'
            '<polyline points="%s" fill="none" stroke="%s" stroke-width="0.08" stroke-linecap="round" stroke-linejoin="round"/>'
            '<polygon points="%.4f,%.4f %.4f,%.4f %.4f,%.4f" fill="%s"/></svg>'
            % (pts, col, tip[0], tip[1], b1[0], b1[1], b2[0], b2[1], col))

SNOW, FLAME = snow_svg(), flame_svg()
def snow(cx, cy, sc=1.0): image(cx, cy, 0.26 * sc, 0.26 * sc, SNOW)
def flame(cx, cy, sc=1.0): image(cx, cy - 0.015 * sc, 0.24 * sc, 0.27 * sc, FLAME)

def cross(cx, cy, d=0.10, sw=1.6):
    st = 'html=1;endArrow=none;startArrow=none;strokeColor=%s;strokeWidth=%s;' % (RED, sw)
    edge([(cx - d, cy - d), (cx + d, cy + d)], st)
    edge([(cx - d, cy + d), (cx + d, cy - d)], st)

# ------------------------------------------------------------------ geometry
ROWS = [3.40, 2.70, 2.00]                    # text, audio, vision
STREAMS = ['sl', 'sa', 'sv']
BH, CW = 0.13, 0.12                          # bar half height, cell width (8 cells)
BLO, BHI = 1.80, 3.60                        # tall blocks
TY, PT, PB = 4.30, 4.54, 0.62                # title row, panel top and bottom
LABY = 3.74                                  # column labels
TAGY = 0.86                                  # protocol tags

noise = json.load(open('fig_pipeline_colors.json'))
LOST = {(c, r) for c, r in noise['lost']}
NOISE = {(c, r): h for c, r, h in noise['grids']['T']}
HATCH = hatch_svg()

def bar(x, m, kind):
    """one stream bar of 8 frames. kind: clean, masked, noisy, imputed"""
    y = ROWS[m]
    for r_ in range(8):
        x0 = x + r_ * CW
        if kind == 'masked' and (m, r_) in LOST:
            image(x0 + CW / 2, y, CW, 2 * BH, HATCH)
            rect(x0, y - BH, x0 + CW, y + BH, stroke='#FFFFFF', sw=0.7)
            continue
        if kind == 'noisy':
            fill = '#' + NOISE[(m, r_)]
        elif kind == 'imputed' and (m, r_) in LOST:
            fill = mix('diffblue', 45)
        else:
            fill = mix(STREAMS[m], 22)
        rect(x0, y - BH, x0 + CW, y + BH, fill=fill, stroke='#FFFFFF', sw=0.7)
    rect(x, y - BH, x + 8 * CW, y + BH, stroke=C('inkgray'), sw=0.8)

def trapezoid(x0, x1, m, direction, label):
    y = ROWS[m]
    vertex(x0, y - 0.26, x1, y + 0.26,
           ('shape=trapezoid;perimeter=trapezoidPerimeter;direction=%s;fixedSize=1;size=%s;html=1;whiteSpace=wrap;'
            'fillColor=%s;strokeColor=%s;strokeWidth=1;%sfontSize=15;') % (
               direction, round(0.12 * S, 2), mix(STREAMS[m], 18), mix(STREAMS[m], 75, 'black'), FONT), label)

def panel(x0, x1, hue, num, title, icon=None, note=None, sw=1.0):
    rect(x0, PB, x1, PT, fill=mix(hue, 5), stroke=mix(hue, 55), sw=sw, radius=3.5,
         extra='dashed=1;fixDash=1;dashPattern=5 3;')
    bx = x0 + 0.27
    vertex(bx - 0.155, TY - 0.155, bx + 0.155, TY + 0.155,
           'ellipse;html=1;fillColor=%s;strokeColor=none;fontSize=12;fontStyle=1;fontColor=#FFFFFF;spacing=0;%s' % (C(hue), FONT),
           str(num))
    tx = bx + 0.24
    w = tw(title, 15, 'b')
    text(tx, TY, title, size=15, color=mix(hue, 92, 'black'), w=w + 0.1, align='left', extra='fontStyle=1;')
    ex = tx + w + 0.17
    if icon == 'snow':
        snow(ex, TY + 0.005, 0.85); ex += 0.17
    elif icon == 'flame':
        flame(ex, TY + 0.02, 0.85); ex += 0.17
    if note:
        text(ex + 0.06, TY - 0.005, note, size=14, color=C('midgray'), w=tw(note, 14, 'i') + 0.1, align='left',
             extra='fontStyle=2;')

def tag(cx, label, plain):
    w = tw(plain, 14) + 0.26
    rect(cx - w / 2, TAGY - 0.14, cx + w / 2, TAGY + 0.14, fill='#FFFFFF', stroke=C('htwo'), sw=0.9, radius=2.5,
         value=label, size=14, color=mix('htwo', 70, 'black'), extra='align=center;verticalAlign=middle;whiteSpace=nowrap;')
    return w

# ================================================================== panels (drawn first, behind everything)
P1 = (0.98, 3.20); P2 = (3.28, 4.98); P3 = (5.06, 10.34); P4 = (10.42, 12.66); P5 = (12.74, 15.72)
panel(*P1, 'hone', 1, 'Encoding', 'snow')
panel(*P2, 'hfive', 2, 'Masking')
panel(*P3, 'diffblue', 3, 'Diffusion imputer', 'flame', note='or a baseline fill', sw=1.3)
panel(*P4, 'hone', 4, 'Decoding', 'snow')
panel(*P5, 'hone', 5, 'Classification', 'snow')

# ================================================================== inputs
text(0.45, TY, 'Input', size=15, color=C('inkgray'), w=0.9, extra='fontStyle=1;')
icons = [(bubble_svg(), 0.42, 0.30, -0.015), (wave_svg(), 0.54, 0.30, 0.0), (frames_svg(), 0.40, 0.32, -0.012)]
names = [('Text', 'l'), ('Audio', 'a'), ('Vision', 'v')]
for m, y in enumerate(ROWS):
    col = STREAMS[m]
    rect(0.10, y - 0.17, 0.80, y + 0.17, fill='#FFFFFF', stroke=mix(col, 75, 'black'), sw=0.8, radius=2)
    svg, iw, ih, dy = icons[m]
    image(0.45, y + dy, iw, ih, svg)
    text(0.45, y + 0.33, '%s \\(x_{%s}\\)' % names[m], size=14, color=mix(col, 85, 'black'), w=1.0)
    edge([(0.80, y), (1.20, y)], ARR)

# ================================================================== 1 encoding
ZX = 2.02
for m, y in enumerate(ROWS):
    trapezoid(1.20, 1.76, m, 'south', '\\(E\\)')
    edge([(1.76, y), (ZX, y)], ARR)
    bar(ZX, m, 'clean')
text(ZX + 0.48, LABY, '\\(z\\)', size=16, w=0.4)

# ================================================================== 2 masking
MX = 3.50
for m, y in enumerate(ROWS):
    edge([(ZX + 0.96, y), (MX, y)], ARR)
    bar(MX, m, 'masked')
text(MX + 0.48, LABY, '\\(\\tilde z\\)', size=16, w=0.4)
# stream flags tau, one cell per stream
TX0, TW_ = 3.67, 0.22
for m in range(3):
    on = (m == 0)
    rect(TX0 + m * TW_, 1.40, TX0 + (m + 1) * TW_, 1.62, fill=mix('inkgray', 85) if on else '#FFFFFF',
         stroke=mix(STREAMS[m], 75, 'black'), sw=0.9, value='1' if on else '0', size=12,
         color='#FFFFFF' if on else C('inkgray'), extra='align=center;verticalAlign=middle;spacing=0;fontStyle=1;')
text(TX0 - 0.17, 1.51, '\\(\\tau\\)', size=16, w=0.3)

# ================================================================== leakage test (no path from the true latent)
edge([(ZX + 0.48, ROWS[2] - BH), (ZX + 0.48, 1.20), (P3[0], 1.20)], LEAK)
LKX = 4.18
cross(LKX, 1.20)
tag(LKX, 'leakage test', 'leakage test')
edge([(LKX, TAGY + 0.14), (LKX, 1.09)], LEAD)

# ================================================================== 3 diffusion imputer
NX = 5.28                                    # noisy latent z^(t)
EPS = (6.50, 7.36)                           # denoiser
DD = (7.68, 8.42)                            # DDIM step
HX = 8.68                                    # completed latent z-hat
for m, y in enumerate(ROWS):
    edge([(MX + 0.96, y), (NX, y)], ARR)
    bar(NX, m, 'noisy')
    edge([(NX + 0.96, y), (EPS[0], y)], ARR)
text(NX + 0.48, LABY + 0.02, '\\(z^{(t)}\\)', size=16, w=0.6)
rect(EPS[0], BLO, EPS[1], BHI, fill=mix('diffblue', 16), stroke=C('diffblue'), sw=1.2, radius=3,
     value='\\(\\epsilon_\\theta\\)', size=19, extra='align=center;verticalAlign=middle;')
rect(DD[0], BLO, DD[1], BHI, fill='#FFFFFF', stroke=mix('diffblue', 80), sw=1.1, radius=3)
text((DD[0] + DD[1]) / 2, 2.86, 'DDIM', size=13, color=mix('diffblue', 85, 'black'), w=0.7)
image((DD[0] + DD[1]) / 2, 2.46, 0.36, 0.36, loop_svg())
edge([(EPS[1], 3.12), (DD[0], 3.12)], ARR)
edge([(DD[0], 2.12), (EPS[1], 2.12)], ARR)
# K completed latents
for m, y in enumerate(ROWS):
    for off in (0.09, 0.045):
        rect(HX + off, y - BH + off, HX + 0.96 + off, y + BH + off, fill='#FFFFFF', stroke=mix('inkgray', 55), sw=0.7)
    bar(HX, m, 'imputed')
    edge([(DD[1], y), (HX, y)], ARR)
text(HX + 0.48, LABY + 0.06, '\\(\\hat z\\)', size=16, w=0.4)
text(HX + 1.32, ROWS[0] + 0.24, '\\(\\times K\\)', size=15, w=0.5)
# write-back of the observed streams of the masked latent
WBX = (DD[0] + DD[1]) / 2
edge([(MX + 0.80, ROWS[0] + BH), (MX + 0.80, 3.99), (WBX, 3.99), (WBX, BHI)], WB)
text(6.93, 3.99, 'write-back', size=13, color=mix('diffblue', 85, 'black'), w=tw('write-back', 13) + 0.12, h=0.26,
     extra='labelBackgroundColor=%s;' % mix('diffblue', 6))
# conditioning
edge([(6.78, 1.62), (6.78, BLO)], ARR)
text(6.78, 1.50, '\\(t,\\tau\\)', size=15, w=0.5)
# one-step read-out of the denoiser
edge([(7.20, BLO), (8.02, 1.36), (HX + 0.22, ROWS[2] - BH)], ONE)
text(8.02, 1.30, 'one-step read-out', size=13, color=mix('diffblue', 85, 'black'), w=tw('one-step read-out', 13) + 0.1)
tag(HX + 0.48, 'latent \\(R^2\\)', 'latent R2')
edge([(HX + 0.72, TAGY + 0.14), (HX + 0.72, ROWS[2] - BH)], LEAD)

# ================================================================== 4 decoding
DX = (10.64, 11.20)
XH = 11.46
for m, y in enumerate(ROWS):
    edge([(HX + 1.05, y), (DX[0], y)], ARR)
    trapezoid(DX[0], DX[1], m, 'north', '\\(D\\)')
    edge([(DX[1], y), (XH, y)], ARR)
    bar(XH, m, 'imputed')
text(XH + 0.48, LABY + 0.04, '\\(\\hat x\\)', size=16, w=0.4)

# ================================================================== 5 classification
CB = (12.96, 13.92)
for m, y in enumerate(ROWS):
    edge([(XH + 0.96, y), (CB[0], y)], ARR)
rect(CB[0], BLO, CB[1], BHI, fill=mix('inkgray', 10), stroke=C('inkgray'), sw=1.0, radius=3, value='C1 / C2', size=14,
     extra='align=center;verticalAlign=middle;')
YB = ROWS[1]
B0, B1 = 14.24, 15.44
edge([(CB[1], YB), (B0 - 0.02, YB)], ARR)
BM = (B0 + B1) / 2
rect(B0, YB - 0.065, BM, YB + 0.065, fill=mix('hfive', 80), extra='gradientColor=%s;gradientDirection=east;' % mix('inkgray', 15))
rect(BM, YB - 0.065, B1, YB + 0.065, fill=mix('inkgray', 15), extra='gradientColor=%s;gradientDirection=east;' % mix('sa', 85))
rect(B0, YB - 0.065, B1, YB + 0.065, stroke=C('inkgray'), sw=0.6)
MK = 15.06
vertex(MK - 0.06, YB + 0.09, MK + 0.06, YB + 0.19, 'triangle;direction=south;html=1;fillColor=%s;strokeColor=none;' % C('inkgray'))
text(MK, YB + 0.38, '\\(\\hat y\\)', size=16, w=0.4)
text(B0, YB - 0.22, '\\(-3\\)', size=13, color=C('inkgray'), w=0.4)
text(B1, YB - 0.22, '\\(+3\\)', size=13, color=C('inkgray'), w=0.4)
tag(14.20, 'Acc-2, BAcc, pos. rate', 'Acc-2, BAcc, pos. rate')
edge([(BM, TAGY + 0.14), (BM, YB - 0.065)], LEAD)

# ================================================================== legend
LX, LT = 15.88, 16.20
ly = [3.62, 3.21, 2.80, 2.39, 1.98, 1.57]
snow(LX + 0.12, ly[0], 0.85);  text(LT, ly[0], 'frozen', size=14, w=1.2, align='left')
flame(LX + 0.12, ly[1], 0.85); text(LT, ly[1], 'trained', size=14, w=1.2, align='left')
image(LX + 0.12, ly[2], 0.12, 0.22, HATCH); rect(LX + 0.06, ly[2] - 0.11, LX + 0.18, ly[2] + 0.11, stroke=C('inkgray'), sw=0.6)
text(LT, ly[2], 'lost entry', size=14, w=1.4, align='left')
rect(LX + 0.06, ly[3] - 0.11, LX + 0.18, ly[3] + 0.11, fill=mix('diffblue', 45), stroke=C('inkgray'), sw=0.6)
text(LT, ly[3], 'imputed entry', size=14, w=1.6, align='left')
rect(LX + 0.0, ly[4] - 0.08, LX + 0.24, ly[4] + 0.08, fill='#FFFFFF', stroke=C('htwo'), sw=0.9, radius=1.5)
text(LT, ly[4], 'evaluation protocol', size=14, w=2.0, align='left')
edge([(LX - 0.02, ly[5]), (LX + 0.26, ly[5])], 'html=1;endArrow=none;strokeColor=%s;strokeWidth=1;dashed=1;fixDash=1;dashPattern=3.2 2.4;' % C('midgray'))
cross(LX + 0.12, ly[5], d=0.07, sw=1.4)
text(LT, ly[5], 'no path from \\(z\\)', size=14, w=1.6, align='left')

# ================================================================== write
W, Hp = round(W_CM * S), round((H - Y0) * S)
xml = ('<mxfile host="app.diagrams.net" type="device"><diagram id="fig1" name="Fig. 1 LDI-MSA">'
       '<mxGraphModel dx="1100" dy="300" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" '
       'page="1" pageScale="1" pageWidth="%d" pageHeight="%d" math="1" shadow="0" background="#FFFFFF">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>%s</root></mxGraphModel></diagram></mxfile>'
       % (W, Hp, ''.join(cells)))
open('fig_pipeline.drawio', 'w').write(xml)
print('cells', len(cells))
