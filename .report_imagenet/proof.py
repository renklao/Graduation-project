import pypdfium2 as pdf
from PIL import Image
p=pdf.PdfDocument('proof.pdf');
for i,page in enumerate(p):
 text=page.get_textpage().get_text_range().replace('\r','');open('proof%d.txt'%(i+1),'w',encoding='utf8').write(text);print(i+1,len(text),text[:65].replace('\n',' '),' ... ',text[-65:].replace('\n',' ')); im=page.render(scale=1.35).to_pil();im.save('page%d.png'%(i+1));
