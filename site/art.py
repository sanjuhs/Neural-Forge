"""Vector plates for the experiment guide. Everything is static at runtime."""
from math import cos, sin, exp
from pathlib import Path

# Paper, hatch, ink, top, left, right
PALETTE = {
    'P1':  ('fff0df','e7b583','722e0e','ffb576','ff8944','f45a15'),
    'P2':  ('e8f1ff','a2c2eb','133568','a8d0ff','659ef5','3874dd'),
    'P3':  ('e4f4e9','98ccb1','104b3e','9bdfbb','50c293','229363'),
    'P4':  ('f3ecff','c7a8ec','422075','d4b7ff','ad89ff','8056dc'),
    'P5':  ('fff3d4','e1bd72','653f06','ffdc79','ffbb28','ee9517'),
    'P6':  ('fae9ee','eeb0bf','762142','ffaaca','fa7ca3','de4a81'),
    'P7':  ('e2f5f6','98cdce','104751','91e1e1','44bdc1','21878e'),
    'P8':  ('ffeae3','efb7a6','742818','ffad91','ff8463','eb5838'),
    'P9':  ('eaeafe','afaee2','28265f','b6baff','878ff2','5558ca'),
    'P10': ('eaf4d9','b7cf82','324b12','cced81','96cf43','659827'),
    'A1':  ('fceadc','dcb598','6d390f','ffc38b','fb945a','e1662e'),
    'A2':  ('e4f2fb','a3bfdc','103e5c','90d2f7','62b0e3','2984c2'),
}


def fmt(num):
    return f'{num:.2f}'.rstrip('0').rstrip('.') or '0'


def xy(point):
    return ','.join(map(fmt, point))


def path(points):
    return 'M' + ' '.join(map(xy, points))


class Plate:
    def __init__(self, family):
        self.bg, self.dot, self.ink, self.light, self.mid, self.dark = [
            '#'+c for c in PALETTE[family]]
        self.parts = []
        self.add = self.parts.append

    def svg(self):
        return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 380 190">'
                '<defs><pattern id="h" width="3.5" height="3.5" patternUnits="userSpaceOnUse">'
                f'<path d="M0 3.5 3.5 0" stroke="{self.ink}" stroke-opacity=".42" stroke-width=".75"/>'
                '</pattern></defs>'
                f'<g stroke="{self.ink}" fill="none" stroke-width="1.15" stroke-linejoin="round" stroke-linecap="round">'
                + ''.join(self.parts) + '</g></svg>')

    def line(self, points, opt=''):
        self.add(f'<path d="{path(points)}" {opt}/>')

    def poly(self, points, color, opt=''):
        self.add(f'<path d="{path(points)}Z" fill="{color}" {opt}/>')

    def circle(self, x, y, r, fill, opt=''):
        self.add(f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="{fmt(r)}" fill="{fill}" {opt}/>')

    def box(self, x, y, w, d, h, top=None, left=None, right=None):
        # The anchor is the centre of the top face.
        a, b = (x-w-d,y+(d-w)/2), (x-w+d,y-(d+w)/2)
        c, f = (x+w+d,y+(w-d)/2), (x+w-d,y+(w+d)/2)
        self.poly([a,f,(f[0],f[1]+h),(a[0],a[1]+h)],left or self.mid)
        side = [f,c,(c[0],c[1]+h),(f[0],f[1]+h)]
        self.poly(side,right or self.dark)
        self.poly(side,'url(#h)','stroke="none"')
        self.poly([a,b,c,f],top or self.light)

    def ball(self, x, y, r):
        self.circle(x,y,r,self.mid)
        self.add(f'<path d="M{x-r} {y}a{r} {r} 0 0 0 {2*r} 0q{-r*.6} {r*1.1} {-2*r} 0" fill="{self.dark}" stroke="none"/>')
        self.circle(x-r*.3,y-r*.35,r*.26,'white','stroke="none" opacity=".75"')

    def slab(self, x, y, size, h, top=None):
        self.box(x,y,size,size,h,top)
        for k in range(4, int(2*size)-4, 5):
            self.line([(x-k,y+size-k/2+2),(x-k,y+size-k/2+h-2)],'stroke-width=".9"')

    def chip(self):
        for sign in (-1,1):
            for i in range(6):
                u,v = 14+9*i, 132+8*(3-i)
                a,b = 190+sign*u,v
                j = 55 if i<3 else 58
                self.line([(a,b),(a+sign*j,b-j/2),(a+sign*(j+20),b-j/2),
                           (a+sign*(j+35),b-j/2-7.5)],'opacity=".66" stroke-width=".9"')
                self.circle(a+sign*(j+35),b-j/2-7.5,2,self.light)
        for y in [116,88,60]:
            self.slab(190,y,44,11,self.light if y==60 else self.bg)
            if y>60:
                self.line([(102,y),(102,y-16)],'stroke-dasharray="2 3"')
                self.line([(278,y),(278,y-16)],'stroke-dasharray="2 3"')
        for i in range(-2,3):
            for j in range(-2,3):
                self.box(190+13*(i-j),57+6.5*(i+j),5.2,5.2,3,
                         self.dark if (i+j)%3 == 0 or i==j else self.bg)

    def mixer(self):
        # Seven individual input traces turn to meet the mixing element.
        for i in range(7):
            x,y=93,34+20*i
            offset=96+12*abs(i-3)
            self.line([(x+14,y),(x+offset-50,y),(x+offset,94+8*(i-3)),(244,94+8*(i-3))])
            self.box(x,y-2,9,9,5,self.light if i%2 else self.bg)
            self.circle(x+offset-50,y,2.5,self.dark)
        for i in [2,1,0]:
            x=218+18*i
            self.poly([(x-7,36),(x+32,56),(x+32,152),(x-7,132)],self.light)
            self.poly([(x-7,36),(x,32),(x+39,52),(x+32,56)],self.bg)
            self.poly([(x+32,56),(x+39,52),(x+39,148),(x+32,152)],self.dark)
            for j in range(7):
                self.line([(x+1,53+11*j),(x+24,64.5+11*j)],'stroke-width="1.6"')
                self.circle(x+1+3*((j*5+2)%8),53+11*j+1.5*((j*5+2)%8),2.4,self.dark)
        self.line([(293,93),(315,93)])
        self.ball(316,93,8)

    def tree(self):
        for i in range(3):
            for j in range(2**i):
                x=190+248/(2**i)*(j+.5-2**i/2)
                y=29+i*42
                for s in (-1,1):
                    dx=s*62/(2**i)
                    self.line([(x,y),(x,y+13),(x+dx,y+29),(x+dx,y+42)],
                              'stroke-width="2"' if j==0 and s==-1 else '')
        for i in range(4):
            for j in range(2**i):
                x=190+248/(2**i)*(j+.5-2**i/2)
                y=25+i*42
                w=9 if i<3 else 6.5
                self.box(x,y,w,w,w*1.65,*(() if j==0 else (self.bg,self.light,self.mid)))
        self.circle(81.5,160,20,'none','stroke-dasharray="2 3"')

    def counts(self):
        for i,h in enumerate([22,48,36,101,66,40,14]):
            x,y=190+(i-3)*29,144-abs(3-i)*6
            for level in range(0,h,13):
                self.box(x,y-level,7.4,7.4,10,self.bg if i%2 else self.light)
            self.line([(x,y-h-25),(x,y-h-11)],'stroke-dasharray="2 3"')
            self.circle(x,y-h-27,3.5,self.dark)

    def states(self):
        self.add('<path d="M83 108Q113 21 177 46M207 50Q289 44 287 96M275 120Q247 164 168 139M134 132Q94 147 86 120M148 119Q137 62 183 51M159 125Q209 72 275 101" stroke-width="1.5"/>')
        for x,y,r in [(123,52,-30),(253,56,18),(231,144,172),(110,138,-160),(151,83,-70),(214,99,-12)]:
            self.poly([(-6,-4),(4,0),(-6,4)],self.ink,f'transform="translate({x} {y}) rotate({r})"')
        for i,(x,y) in enumerate([(83,106),(193,45),(285,108),(149,134)]):
            self.ball(x,y,20)
            self.circle(x,y,26,'none','stroke-dasharray="2 3"' if i!=3 else '')
            if i==3:
                self.circle(x,y,14,'none')

    def delta(self):
        for i in range(-4,5):
            for j in range(-4,5):
                x,y=190+13*(i-j),108+6.5*(i+j)
                h=6+max(0,5-abs(i-1)-abs(j+1))**2*2.4
                self.box(x,y-h+4,6.5,6.5,h,self.light if h>13 else self.bg)

    def roles(self):
        for a,b in [((105,64),(188,130)),((270,64),(188,130)),((105,64),(270,64))]:
            self.line([a,b],'stroke-dasharray="4 3"')
        for x in [105,270]:
            self.box(x,87,22,22,9)
            self.add(f'<path d="M{x-24} 82v-8a24 24 0 0 1 48 0v8q-24 19 -48 0Z" fill="{self.light}"/>')
            self.ball(x,45,17)
        self.ball(188,130,23)
        self.add('<path d="M174 112q31 19 19 40M165 130q30 11 45-8"/>')
        self.circle(188,130,32,'none','stroke-dasharray="3 4"')

    def phrases(self):
        for i in range(4):
            for j in range(5):
                x=78+j*42+i*17
                y=35+34*i+3*j
                if j==2:
                    self.poly([(x-18,y-10),(x+18,y-10),(x+18,y+10),(x-18,y+10)],'white','stroke-dasharray="3 3"')
                else:
                    self.box(x,y,13,6,6,self.light if (j+i)%2 else self.bg)
            self.line([(190,31+34*i),(190,59+34*i)],'stroke-dasharray="2 3" opacity=".6"')
        self.add(f'<path d="M162 41 213 143" stroke="{self.dark}" stroke-width="4" stroke-dasharray="1 6"/>')

    def fingerprints(self):
        for h in (0,77):
            for i in range(4):
                for j in range(16):
                    x,y=78+15*j,34+h+12*i
                    bit=(i*7+j*3+i*j**2+(h and (i+j)%13==0))%5<2
                    self.poly([(x,y),(x+11,y),(x+11,y+9),(x,y+9)],self.mid if bit else self.bg)
        for i in range(16):
            x=83.5+15*i
            self.line([(x,81),(x,108)],'stroke-dasharray="2 3"')
            self.circle(x,94,3,self.dark if i in [0,10,11,12,13] else self.bg)

    def gate(self):
        for j in range(5):
            y=53+20*j
            self.line([(82,y),(132,y),(172,93)])
            self.ball(82,y,6)
        for i in range(3):
            x=164+25*i
            self.add(f'<path d="M{x} 149V63a21 33 0 0 1 42 0v86l-8 5-10-5v-81a9 19 0 0 0-18 0v86Z" fill="{self.mid}"/>')
            self.add(f'<path d="M{x-8} 154V68a21 33 0 0 1 42 0v86h-10V68a11 22 0 0 0-22 0v86Z" fill="{self.light}"/>')
        self.line([(227,93),(299,93)],'stroke-width="2"')
        for i in range(3):
            self.box(274+16*i,91,3,3,5)

    def pilot(self):
        for x in [98,190,282]:
            for i in range(4):
                for j in range(4):
                    if x<282:
                        self.line([(x,38+i*38),(x+92,38+j*38)],'opacity=".65"')
        for x in [98,190,282]:
            for i in range(4):
                self.ball(x,38+i*38,12)

    def search(self):
        for i in range(3):
            for j in range(3):
                x,y=190+(i-j)*48,97+(i+j-2)*24
                self.slab(x,y,21,12,self.bg)
                for k in range((i*2+j+2)%4):
                    self.slab(x,y-(k+1)*13,16,10)

    def draw(self, family):
        method = {'P1':self.chip,'P2':self.mixer,'P3':self.tree,'P4':self.counts,
                  'P5':self.states,'P6':self.delta,'P7':self.roles,'P8':self.phrases,
                  'P9':self.fingerprints,'P10':self.gate,'A1':self.pilot,'A2':self.search}
        method[family]()
        return self.svg()


def landscape():
    """A projected wireframe landscape. Decorative, with no score axes."""
    def project(i,j):
        x = 257 + (i-j)*2.44
        y = 111 + (i+j)*.91
        z = (100*exp(-((i-8)**2/620+(j+27)**2/400))
             + 60*exp(-((i+29)**2/340+(j-8)**2/570))
             + 72*exp(-((i-32)**2/460+(j-15)**2/220))
             + 8*sin((i-j)*.13)*cos(j*.07))
        return (x,y-z*.82+30)
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 514 250" fill="none">']
    for j in range(-53,54,2):
        pts=[project(i,j) for i in range(-53,54)]
        parts.append(f'<path d="{path(pts)}" stroke="#f69b64" stroke-width=".63"/>')
    for i in range(-53,54,2):
        pts=[project(i,j) for j in range(-53,54)]
        parts.append(f'<path d="{path(pts)}" stroke="#ef783e" stroke-opacity=".65" stroke-width=".7"/>')
    for i,j in [(8,-27),(-29,8),(32,15)]:
        x,y=project(i,j)
        parts.append(f'<path d="M{x} {y+35}v-59" stroke="#f36321" stroke-dasharray="2 3"/>')
        for r,fill in [(7,'#fff6eb'),(3.5,'#f36321')]:
            parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" stroke="#f36321" fill="{fill}"/>')
    return ''.join(parts)+'</svg>'


def generate(directory: Path):
    for family in PALETTE:
        (directory/f'{family}.svg').write_text(Plate(family).draw(family))
    (directory/'terrain.svg').write_text(landscape())
