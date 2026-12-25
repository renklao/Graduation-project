import urllib.request,concurrent.futures,re
links=['https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html','https://www.image-net.org/challenges/LSVRC/2012/index.php','https://arxiv.org/pdf/1409.0575','https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/resnet.py','https://api.crossref.org/works/10.1007/s11263-015-0816-y']
def run(it):
 i,u=it
 try:
  b=urllib.request.urlopen(u,timeout=18).read();open('source'+str(i),'wb').write(b);print(i,len(b));
  if i==2:
   from pypdf import PdfReader
   s='\n'.join(p.extract_text() for p in PdfReader('source2').pages);open('ilsvrc.txt','w',encoding='utf8').write(s)
  else: s=re.sub('<.*?>','',b.decode('utf8','ignore'))
  print(i,[l[:180] for l in s.splitlines() if re.search('50,000|50 images|50 validation|IMAGENET1K_V1|crop_size|self.layer2|self.conv1 = nn.Conv2d|resize_size|211-252',l)][:12])
 except Exception as e:print(i,str(e))
with concurrent.futures.ThreadPoolExecutor(5) as p: list(p.map(run,enumerate(links)))
