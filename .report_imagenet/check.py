from zipfile import ZipFile
from pathlib import Path
import docx
from lxml import etree as et
from docx.oxml.ns import qn
from PIL import Image
import io
src=Path(r'C:\Users\31293\Desktop\开题报告 - 降低AI率.docx')
with ZipFile(src) as z:
 for n in z.namelist():
  if n.startswith('word/media/') and not n.endswith('/'):
   im=Image.open(io.BytesIO(z.read(n))); print(n,im.size); im.thumbnail((850,700)); im.save(Path(n).name)
 d=docx.Document(src)
 pp=d.element.body.xpath('.//w:p'); txt=[]
 for i,p in enumerate(pp):
  s=''.join(p.xpath('.//w:t/text()')); txt.append(str(i)+' '+s)
  if p.xpath('.//w:drawing | .//w:pict'):print('drawing at',i)
 Path('text.txt').write_text('\n'.join(txt),encoding='utf-8')
 print(len(pp),len(d.tables),len(d.sections),len(d.element.xpath('.//w:ins')),len(d.element.xpath('.//w:del')))
 print('\n'.join(txt[:50]))

