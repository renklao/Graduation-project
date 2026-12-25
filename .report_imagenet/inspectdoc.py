exec(open('check.py',encoding='utf-8-sig').read().split('with ZipFile')[0]); d=docx.Document(src); pp=d.element.body.xpath('.//w:p')
import re
for i in [33,39,40,41,42,47,48,64,75,93,107,108,109]:
 print(i,re.sub(' xmlns.*?="[^\"]*"','',pp[i].xml)[:2300]);
for j,t in enumerate(d.tables):
 for row in t._tbl.tr_lst:
  a=row.xpath('.//w:p');print(j,pp.index(a[0]),pp.index(a[-1]),[k.get(qn('w:val')) for k in row.xpath('.//w:trHeight')])
print(d.sections[0]._sectPr.xml[:1500]);
