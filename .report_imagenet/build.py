from pathlib import Path
from docx import Document
from docx.shared import Pt,Cm
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from copy import deepcopy
from zipfile import ZipFile
from PIL import Image,ImageDraw,ImageFont
import re
src=Path(r'C:\Users\31293\Desktop\开题报告 - 降低AI率.docx')
out=Path(r'D:\bishe\开题报告（ImageNet-1K预训练模型版）.docx')
d=Document(src); pp=d.element.body.xpath('.//w:p'); parent=d.tables[0].cell(5,0)
def para(i):return Paragraph(pp[i],parent)
def replace(i,parts):
 r=para(i).runs
 if isinstance(parts,str):parts=[parts]
 for j,run in enumerate(r):run.text=parts[j] if j<len(parts) else ''
 assert len(r)>=len(parts)
def clone(i):
 e=deepcopy(pp[i]);e.attrib.pop(qn('w14:paraId'),None);pp[i].addnext(e);return Paragraph(e,parent)
text={
33:'移动终端和智能摄像设备受算力和能耗限制，有时难以在本地完成图像分类。边云协同推理将分类网络分成两部分：边缘端提取中间特征并发送给云端，云端完成后续计算，返回预测类别[16][21][22]。这样做不必上传原图，但中间特征仍可能保留轮廓、纹理和空间布局。接收方拿到这些特征后，在一定条件下仍能恢复部分图像内容[3][18]。',
34:'以一张包含动物和背景的照片为例，分类任务只要求模型判断动物的类别，不要求云端还原它在画面中的位置和周围环境。本课题关注的正是这部分图像结构信息。即使重构图与原图的像素不完全一致，只要仍能辨认物体轮廓或背景布局，就值得考察其泄露风险。',
35:'本课题考察接收方已能看到中间特征的情形。传输加密主要防止未经授权的链路观察者读取数据，无法直接解决接收方如何使用特征的问题。特征加噪也不能替代身份鉴别、访问控制和安全传输[23]。实验仅在本地模拟单次特征发送。',
36:'在发送前加入随机噪声，既不需要改变分类网络的结构，也不必重新训练分类器。困难在于，可用于还原图像的信息也可能有助于分类。噪声过弱，重构图与原图的相似度可能变化很小；噪声过强，分类准确率又可能明显下降。因此，两项指标需要在同一批图片上同时测量。',
37:'本课题选用在 ImageNet-1K 上训练好的 ResNet-18[1][9]。同一张图片在各组实验中使用相同的预处理和分类权重，仅改变切分处的噪声。这样可以直接比较不同扰动对分类和重构的影响，避免把重复训练分类器造成的差异算到噪声上。',
38:'实验主要回答三个问题：相同强度下，噪声的分布和施加方式是否影响分类与重构？当分类准确率最多下降 2 个百分点时，哪些配置仍能降低重构相似度？如果重构方了解噪声类型和强度，这种变化是否仍然存在？',
43:'已有研究表明，边云协同推理中的重构风险与特征本身和重构方法都有关系。He 等研究了中间表示的反演风险[3]。Lei 等在 DRAG 中引入扩散先验[7]，Qiu 等利用渐进式特征优化开展基于生成对抗网络（GAN）的图像重构[19]。Xia 等从条件熵的角度讨论协同推理模型的抗反演能力[10]。Yang 等比较了多种防护方法的隐私与效用权衡[12]；Li 等采用结构相似性指数（SSIM）评价重构质量，发现学习式重构方法对噪声具有一定的适应能力[13]。',
44:'上述研究给本课题带来一个具体问题：如果一个只见过无噪特征的重构器在加噪后表现变差，能否说明特征中可恢复的信息减少了？输入分布发生变化，也会造成相似度下降。为区分这两种影响，本课题设置噪声条件匹配和不匹配两组对照，考察重构器适应噪声后，原先观察到的差异还剩多少。',
45:'防护方法的差异主要体现在干预对象和训练方式上。Shredder 学习用于特征扰动的噪声分布[4]；Titcombe 等比较了不同尺度的拉普拉斯噪声[11]；Jeong 等在固定噪声分布下训练编码器，并报告客户端计算和内存开销[15]。DISCO 将通道作为干预单位[5]，为比较逐元素扰动和通道内共享扰动提供了思路。Duan 等从互信息角度研究数据泄露防护[6]，Deng 等尝试分离任务相关信息与可能泄露隐私的信息[8]，Vepakomma 等则通过距离相关正则化减少共享特征中的信息泄露[17]。',
46:'不同研究采用的数据集、切分位置和训练条件不尽相同，直接比较论文中的准确率或 SSIM，很难判断差异来自哪里。本课题固定分类器和切分点，在同一批 ImageNet-1K 图像上分别比较噪声分布、通道内相关性和扰动强度，并记录每种配置的额外计算开销。',
48:['（一）建立分类基线并固定切分。采用 PyTorch 和 TorchVision 提供的 ResNet-18[1]，加载官方预训练权重 ResNet18_Weights.IMAGENET1K_V1[24]。','保留原有的 1000 类分类头，冻结全部分类参数，不重新训练或微调分类器。','实验记录软件版本和权重标识，分类器始终在推理模式下运行。'],
49:'实验拟使用 ImageNet-1K（ILSVRC 2012）官方验证集的 50 000 张带标签图像，覆盖 1000 个类别，每类 50 张[9]。按固定随机种子在每类中分别抽取 35 张、5 张和 10 张，组成互不重叠的辅助拟合集（35 000 张）、调参集（5 000 张）和最终评价集（10 000 张）。辅助拟合集用于拟合重构器和统计特征尺度，调参集用于选择噪声强度。最终评价集仅在方案确定后使用，不作为官方测试集报告。',
50:'按权重配套的预处理流程，将 RGB 图像等比例缩放至短边 256 像素，中心裁剪为 224×224，再按通道标准化[24]。保留标准化前的裁剪图供重构评价使用。核对数据标签与模型输出的类别索引，避免将文件排列顺序误作类别编号。',
51:'在第二残差阶段（layer2）输出处切分网络。边缘端从输入计算到 layer2，单张图像对应的特征尺寸为 128×28×28；云端从 layer3 开始，经过剩余残差层、全局平均池化和全连接层，输出 1000 个类别的分数。先让同一批图像分别通过完整网络和无噪切分网络，核对特征尺寸、预测类别及分数误差。通过一致性检查后，以本地实测的无噪准确率为比较基线。',
52:['（二）设计等强度的加噪对照。将切分处的特征记为 z，发送的特征记为 z′＝z＋','η','。对照组分别采用逐元素高斯噪声、逐元素拉普拉斯噪声和通道级高斯噪声。前两组用于比较噪声分布，第一组和第三组用于比较通道内不同空间位置共享扰动的影响。三组均保留全部通道。'],
53:'从辅助拟合集统计无噪特征的全局标准差 s。三组噪声均取零均值，逐元素标准差统一设为 σ＝αs，拉普拉斯噪声的尺度参数为 σ/√2。参考相关研究对准确率与隐私权衡的分析[14]，本课题拟取 α 为 0、0.05、0.10、0.20、0.40、0.80，其中 0 为共同基线。如需在准确率损失接近上限处增加档位，仅依据调参集结果确定。',
54:'加噪前先用模拟张量检查边界条件。α＝0 时输出应与输入一致；α＞0 时，张量形状、数据类型和设备位置应保持不变。通道级噪声在同一样本、同一通道的 28×28 个位置上共享一个随机值，不同样本和通道独立取值。各组记录实际扰动均方值，与理论方差 σ² 对照。',
55:'同一强度下，三种噪声造成的分类损失未必相同。因此，除比较各档位的实测结果外，还要在相同准确率损失上限内比较各组的重构相似度。若不同方法的准确率无法完全对齐，则同时列出实际损失，不用曲线外推代替观测结果。',
56:'（三）并行评价分类与重构。每张图片只生成一份受扰特征，同时用于云端分类和本地重构评价。分类时，在 1000 个类别中选取得分最高的一类，与真实标签比较，计算 Top-1 准确率。用同一评价子集的无噪准确率减去有噪准确率，以百分点报告分类损失。',
57:'重构评价分三种条件。首先用无噪特征拟合重构器，并在无噪条件下测量基线。随后保持该重构器不变，输入各档位的加噪特征，得到条件不匹配的结果。最后，在 α 为 0.20、0.40、0.80 的核心档位，分别使用对应噪声条件的辅助样本拟合重构器，得到条件匹配的结果。其余档位只报告不匹配结果，不用它们代替匹配结果。',
58:'匹配与不匹配指重构器拟合时所见的噪声分布和强度是否与评价时一致。即使条件匹配，重构器也不知道某次发送实际加入的随机值。每次评价只使用单次发送的特征，不合并同一输入的多次观测。',
59:'逐张计算重构图与参考图的 SSIM[2]。参考图为分类器实际看到的 224×224 中心裁剪区域，不与包含画面外内容的整张源图比较。两者均使用取值范围为 [0,1] 的 RGB 图像，统一窗口设置，按通道计算后取平均。报告样本均值和第 90 百分位数，并按预先固定的样本编号并排展示参考图、无噪重构图和有噪重构图。',
60:'若只有不匹配条件下的 SSIM 明显下降，而匹配条件下接近无噪基线，说明观察到的变化可能主要来自重构器对噪声的不适应。此时不能将全部降幅解释为图像结构信息的损失。若 SSIM 和分类准确率同时大幅下降，则需说明这种变化付出的分类代价。',
61:'（四）分析隐私与效用的权衡及额外开销。固定分类和重构模型权重后，每个有噪配置至少使用三个独立的加噪随机种子，分别绘制强度与准确率、强度与 SSIM 的关系曲线。权衡图以准确率下降的百分点为横轴、SSIM 为纵轴，区分匹配与不匹配条件。',
62:'在同一设备和批量大小下，预热后对多个批次计时，分别记录加噪操作和本地推理的耗时。单张图像的切分特征用 float32 保存时，占 128×28×28×4＝401 408 字节，即 392 KiB。三种方案均不改变张量尺寸和编码方式，因此加噪前后的特征负载相同。该数值不含网络协议开销，也不代表实际通信流量。',
63:'在调参集上，以 Top-1 准确率相对无噪基线下降不超过 2 个百分点为筛选条件。在满足约束的配置中，分别比较两种重构条件下的 SSIM、随机波动和耗时。锁定候选配置后，在最终评价集上复核；若实际损失超过上限，则如实报告，不再据此更换参数。',
65:'一是预训练模型对输入处理和类别映射有明确要求。若无噪分类准确率异常，先检查裁剪、标准化和标签索引。若完整模型和切分模型的预测不一致，再检查各层权重、切分接口和推理模式，排除重复预处理或遗漏网络层等问题。',
66:'二是无噪重构质量过低时，SSIM 的下降空间有限。预实验先检查特征与参考图是否配对、图像取值范围是否一致、重构训练是否收敛。正式对照前统一确定重构器的样本数、网络容量和训练轮数。若无噪基线仍不稳定，则说明重构评价的局限，不据此断言加噪有效。',
67:'三是随机扰动会引起分类和重构指标波动。实验保存数据划分、模型权重标识和运行配置，报告各加噪种子的均值与标准差。若组间差异与重复实验的波动相近，则不作明确排序。SSIM 下降只表示给定条件下重构图的结构相似度降低，不能作为差分隐私证明[20]，也不能排除其他信息泄露。',
68:'四是高分辨率输入增加了特征缓存和重构训练开销。拟先从辅助拟合集中抽取 1000 张图像，实测显存占用、单批耗时和磁盘读写速度，再确定批量大小。若将 50 000 张图像的无噪特征按 float32 缓存，约需 18.69 GiB，不含文件和索引开销。核对缓存与实时提取结果后，按子集分批读取无噪特征，运行时再加噪，无需为每种配置另存完整副本。',
69:'预期形成可复现的 PyTorch 实验代码、配置文件、样本划分清单和运行说明，提交无噪分类与重构基线、三种噪声的对照结果、权衡曲线及固定样本的重构图。图表应能追溯到相应的模型版本、噪声强度、随机种子和运行记录。',
70:'最终说明哪些配置在准确率损失约束下仍能降低重构相似度，以及这种变化在匹配条件下能否保持。若没有配置同时满足两项要求，也将报告实际观测范围和限制。结论仅适用于本次 ImageNet-1K 样本划分、ResNet-18 切分位置和单次特征观测条件。',
74:'2027.01.01–01.15　确定研究方案，核对数据使用条件，完成开题报告。',
75:'2027.01.16–01.31　划分图像子集，加载预训练权重，核验切分结果。',
76:'2027.02.01–02.15　开展小规模预实验，完成特征缓存和三种加噪方法。',
77:'2027.02.16–02.28　拟合无噪重构器，测定分类和重构基线。',
78:'2027.03.01–03.15　在调参集上比较各档位，开展匹配条件对照。',
79:'2027.03.16–03.31　分析准确率与 SSIM，确定候选配置，完成中期检查。',
80:'2027.04.01–04.15　在最终评价集上复核结果，测量加噪开销。',
83:'2027.05.21–06.15　准备答辩材料及演示，答辩并完成最终修改。',
93:'[9] RUSSAKOVSKY O, DENG J, SU H, et al. ImageNet large scale visual recognition challenge[J]. International Journal of Computer Vision, 2015, 115(3): 211-252.'}
for i,t in text.items():replace(i,t)
for i in [39,40,41]:pp[i].getparent().remove(pp[i])
ref=clone(107);ref.runs[0].text='[24] PyTorch. ResNet-18: TorchVision models and pre-trained weights[EB/OL]. [2026-12-25]. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html.'
for i in range(85,108):para(i).paragraph_format.keep_together=True
ref.paragraph_format.keep_together=True
for i in [32,42,47,64,71,84]:para(i).paragraph_format.keep_with_next=True
for i in list(range(33,39))+list(range(43,47))+list(range(48,64))+list(range(65,71)):para(i).paragraph_format.widow_control=True


img=Image.new('RGB',(2100,730),'white');draw=ImageDraw.Draw(img)
navy='#20354C';blue='#1B5486';teal='#146459';ink='#263C54';gray='#425466'
def label(x,y,t,size=43,bold=False,color=ink):
 f=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size);draw.text((x,y),t,font=f,anchor='mm',fill=color)
def box(l,t,r,b,title,sub,edge=blue,fill='#F2F7FC'):
 draw.rounded_rectangle((l,t,r,b),radius=20,fill=fill,outline=edge,width=4)
 label((l+r)/2,(t+b)/2-39,title,48,True,edge);label((l+r)/2,(t+b)/2+42,sub,42,False,ink)
def arrow(x,y,r):
 draw.line((x,y,r-9,y),fill=gray,width=6);draw.polygon([(r,y),(r-30,y-16),(r-30,y+16)],gray)
box(12,253,402,457,'ImageNet-1K','224×224 裁剪图',navy,'#F7F8FA');arrow(406,355,478)
box(485,253,930,457,'边缘端特征提取','计算至 layer2');arrow(935,355,1005)
box(1012,253,1395,457,'特征加噪','z′ = z + η',teal,'#EDF8F4');draw.line((1397,355,1470,355),fill=gray,width=6);draw.line((1470,160,1470,550),fill=gray,width=6)
arrow(1470,160,1540);arrow(1470,550,1540)
box(1548,55,2087,265,'云端分类','1000 类 Top-1 准确率');box(1548,445,2087,655,'图像重构评价','与裁剪参考图计算 SSIM',teal,'#EDF8F4')
label(710,183,'128×28×28',44,True,blue);label(1203,183,'无噪或三种扰动',42,False,teal)
label(707,570,'同一份特征分别用于分类和重构，单次观测',44,False,gray)
img.save('flow.png');
d.part.related_parts['rId9']._blob=Path('flow.png').read_bytes()
anchor=pp[47].xpath('.//wp:anchor')[0];picrun=anchor.getparent();picrun.remove(anchor)
inline=OxmlElement('wp:inline');
for name in ['extent','docPr','cNvGraphicFramePr']:
 el=anchor.find(qn('wp:'+name));inline.append(el)
inline.append(anchor.find(qn('a:graphic')))
for el in [inline.find(qn('wp:extent')),inline.find('.//'+qn('a:ext'))]:el.set('cx',str(Cm(15.35)));el.set('cy',str(Cm(15.35*730/2100)))
inline.find(qn('wp:docPr')).set('descr','ImageNet-1K 图像经 ResNet-18 的 layer2 输出特征；同一份受扰特征用于分类和重构。');picrun.append(inline)
p=clone(47);p._p.remove(p.runs[0]._r);p._p.remove(p.runs[0]._r);p._p.append(picrun);p.alignment=1;p.paragraph_format.line_spacing=1.0;p.paragraph_format.space_before=Pt(4);p.paragraph_format.keep_with_next=True
cap=clone(39) if False else p.insert_paragraph_before('图 1  基于预训练 ResNet-18 的边云协同分类与重构评价流程');p._p.addnext(cap._p); cap.alignment=1;cap.runs[0].font.size=Pt(10.5);cap.paragraph_format.line_spacing=Pt(20);cap.paragraph_format.space_after=Pt(3)
from docx.opc.constants import RELATIONSHIP_TYPE as RT
tr=pp[31].getparent().getparent()
for h in tr.xpath('./w:trPr/w:trHeight'):h.getparent().remove(h)
ref.runs[0].text='[24] PyTorch. ResNet-18: TorchVision documentation[EB/OL]. [2026-12-25].'
ref.runs[0].add_break();url='https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html'
h=OxmlElement('w:hyperlink');h.set(qn('r:id'),d.part.relate_to(url,RT.HYPERLINK,is_external=True));r=ref.add_run(url);r.font.name='Times New Roman';r.font.size=Pt(10.5);h.append(r._r);ref._p.append(h)
replace(63,'在调参集上先筛选准确率下降不超过 2 个百分点的配置，再分别比较匹配和不匹配条件下的 SSIM、随机波动及耗时。选定配置后，在最终评价集上复核。若损失超过上限，则如实报告，不再调整参数。')
replace(48,['（一）建立分类基线并固定切分。选用 ResNet-18[1]，通过 TorchVision 加载官方预训练权重 ResNet18_Weights.IMAGENET1K_V1[24]。','保留原有的 1000 类分类头，冻结全部分类参数，不重新训练或微调分类器。','记录 PyTorch 和 TorchVision 版本，分类器始终在推理模式下运行。'])

cs=OxmlElement('w:cantSplit');cs.set(qn('w:val'),'0');tr.find(qn('w:trPr')).insert(0,cs)
tr.xpath('./w:tc/w:tcPr/w:vAlign')[0].set(qn('w:val'),'top')
para(31).paragraph_format.keep_with_next=False
para(32).paragraph_format.keep_with_next=False
replace(46,'不同研究采用的数据集、切分位置和训练条件不尽相同，直接比较论文中的准确率或 SSIM，很难判断差异来自哪里。例如，通道筛选会减少传输的特征数量，而给通道内各位置加上同一个随机值则保留了全部特征。为避免混淆两种操作的影响，本课题固定分类器和切分点，在同一批 ImageNet-1K 图像上比较噪声分布、通道内相关性和扰动强度。')
replace(60,'若只有不匹配条件下的 SSIM 明显下降，匹配条件下却接近无噪基线，则重构器不适应噪声可能是相似度下降的主要原因。若 SSIM 和准确率同时大幅下降，还需说明这种变化的分类代价。')
replace(37,'本课题选用在 ImageNet-1K 上训练好的 ResNet-18[1][9]。分类器实际接收的是经过缩放和裁剪的图片。若重构图缺少原始照片边缘的内容，原因可能是这部分信息在输入模型前就已被裁去。因此，实验以模型实际接收的图像区域为参照，并固定分类权重和预处理流程，只改变切分处的扰动。')
replace(46,para(46).text+'在分类损失相近的条件下，再比较各组实际能达到的重构相似度。')
replace(44,para(44).text+'例如，同一份含噪特征交给两个重构器时，若只在未接触过这类噪声的重构器上出现明显下降，便不能据此认为接收方已无法恢复原图。')
replace(52,['（二）设计等强度加噪对照。将中间特征 z 加噪后得到 z′＝z＋','η','。逐元素高斯与逐元素拉普拉斯噪声用于比较分布差异；逐元素高斯与通道级高斯噪声用于比较通道内共享扰动的影响。三组都保留全部通道。'])
replace(69,'预期提交 PyTorch 实验代码、配置和运行说明，附样本划分清单、无噪基线、三类噪声对照表、权衡曲线和重构样例。图表可追溯到对应的实验记录。')
replace(68,para(68).text+'若显存不足，优先减小批量，不单独减少某一种噪声的样本数。')
replace(69,'预期形成可复现的 PyTorch 实验代码、配置文件、样本划分清单和运行说明，提交无噪分类与重构基线、三种噪声的对照结果、权衡曲线及固定样本的重构图。图表应能追溯到相应的模型版本、噪声强度、随机种子和运行记录。')
replace(70,para(70).text+'同一图片经多次独立发送后的风险不在本次评价范围内。')
d.save(out)
with ZipFile(out) as z:
 assert not z.testzip(); s=z.read('word/document.xml').decode(); assert not any(w in s for w in ['CIFAR','16×16','32×32','131072','60000','7.5 GiB','tiny images']);print(out, out.stat().st_size)








