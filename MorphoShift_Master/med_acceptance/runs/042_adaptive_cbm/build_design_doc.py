"""Fill the retained System Design template while preserving its package and layout."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from lxml import etree as E
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
REF=Path(r'C:\Users\prune\.codex\plugins\cache\openai-curated-remote\openai-templates\0.1.1\skills\artifact-template-system-design\assets\reference.docx')
W={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
QA=ROOT/'template_qa'


def put(paragraph, text):
    nodes=paragraph.xpath('.//w:t',namespaces=W)
    if not nodes:
        raise ValueError('Template slot has no text runs')
    nodes[0].text=text
    for node in nodes[1:]:
        node.text=''


def diagram(original):
    w,h=Image.open(io.BytesIO(original)).size
    image=Image.new('RGB',(w,h),'#F4F8FA')
    d=ImageDraw.Draw(image)
    navy,blue,pale='#0B2B4A','#326D99','#E3EFF6'
    def font(size,bold=False):
        return ImageFont.truetype(r'C:\Windows\Fonts\arialbd.ttf' if bold else r'C:\Windows\Fonts\arial.ttf',max(12,int(size*w/1600)))
    d.rectangle((0,0,w,int(.15*h)),fill=navy)
    d.text((int(.04*w),int(.047*h)),'MorphoShift concept interface',fill='white',font=font(31,True))
    def box(x,y,bw,bh,title,body,fill='white'):
        x,y,bw,bh=map(int,(x*w,y*h,bw*w,bh*h))
        d.rounded_rectangle((x,y,x+bw,y+bh),radius=max(5,w//150),fill=fill,outline=blue,width=max(2,w//600))
        d.text((x+w//90,y+h//37),title,fill=navy,font=font(26,True))
        d.multiline_text((x+w//90,y+h//12),body,fill=navy,font=font(21),spacing=4)
    def arrow(a,b):
        x,y=int(a[0]*w),int(a[1]*h); xx,yy=int(b[0]*w),int(b[1]*h)
        d.line((x,y,xx,yy),fill=blue,width=max(3,w//350))
        s=max(7,w//110)
        tri=[(xx,yy),(xx-s,yy-s//2),(xx-s,yy+s//2)] if y==yy else [(xx,yy),(xx-s//2,yy-s),(xx+s//2,yy-s)]
        d.polygon(tri,fill=blue)
    box(.035,.25,.18,.22,'Plankton ROI','Frozen image split\nNative image size')
    box(.262,.25,.19,.22,'Visual estimates','Swin and ensemble\n16 IFCB values')
    box(.50,.25,.22,.22,'Named bottleneck','16 estimates plus\n7 direct measurements')
    box(.766,.25,.198,.22,'Class prediction','EBM main effects\nplus 3 pair terms')
    for a,b in ((.215,.262),(.452,.50),(.72,.766)):
        arrow((a,.36),(b,.36))
    box(.262,.65,.19,.2,'Pixel calculator','Grid and symmetry\nmeasurements',pale)
    box(.50,.65,.22,.2,'Frozen controls','19 additive and\n23 additive heads',pale)
    box(.766,.65,.198,.2,'Audit output','Logit terms and\nreplacement counts',pale)
    arrow((.61,.47),(.61,.65))
    arrow((.865,.47),(.865,.65))
    d.line(((int(.125*w),int(.47*h)),(int(.125*w),int(.75*h))),fill=blue,width=max(3,w//350))
    arrow((.125,.75),(.262,.75))
    d.line(((int(.452*w),int(.70*h)),(int(.474*w),int(.70*h)),(int(.474*w),int(.43*h))),fill=blue,width=max(3,w//350))
    arrow((.474,.43),(.50,.43))
    d.rectangle((0,int(.946*h),w,h),fill='#D8E8F3')
    d.text((int(.035*w),int(.958*h)),'Development candidate. Original inference baseline remains available.',fill=navy,font=font(20))
    data=io.BytesIO(); image.save(data,format='PNG'); return data.getvalue()


def main():
    m=json.loads((ROOT/'development_metrics.json').read_text())
    s=json.loads((ROOT/'frozen_selection.json').read_text())['source_results']
    b,v=m['baseline'],m['selected']
    F=lambda n:f'{n:.4f}'
    mapping={
      8:'MorphoShift',9:'Adaptive CBM Pilot',21:'Provisional candidate',24:'MorphoShift project',
      27:'November 8, 2026',30:'MorphoShift project',32:'Builder and code review agents',
      34:'Design and research notes in run 042',36:'Local MedPlanktonSet architecture screen and development comparison',
      38:f'The 23-value interaction model reached {F(v["macro_f1"])} macro-F1 and {v["accuracy"]:.2%} accuracy on 9,598 development images. The frozen 19-value baseline scored {F(b["macro_f1"])} and {b["accuracy"]:.2%}. The interaction head is the provisional candidate.',
      39:'The experiment used cached representations and station-day grouping on the local RTX 4050. The reserved Med test and DA FlowCam remain sealed. Source screening preceded a single development comparison.',
      44:'Exceed the exact frozen F1 and accuracy scores.',45:'Full CONDA reproduction on target batches.',
      46:'Keep the class decision within named numeric concepts.',47:'Cross-microscope or field deployment claim.',
      48:'Track repair and breakage after measured replacement.',49:'Latent image or embedding bypass to taxonomy.',
      50:'Preserve the original model and keep results replayable.',51:'A publication lock from development alone.',
      54:'The earlier lead uses 16 visual estimates and three pixel measurements. Its additive EBM scored 0.8814 macro-F1. Earlier crop routing did not justify its latency and correction experiments exposed breakage.',
      55:'The blend, gate and cascade kept the 19-value head. The additive and interaction arms shared 23 inputs. Only the source-selected candidate advanced to development.',
      59:'Figure 1. Provisional interaction CBM and audit boundary.',
      67:'Frozen visual ensemble',68:'Estimate the 16 IFCB measurements, including the eccentricity specialist.',69:'Existing Swin and projection weights',70:'Stop on invalid features or input hashes.',
      71:'Pixel measurements',72:'Calculate three grid and four contrast symmetry values.',73:'Existing local calculators',74:'Stop on nonfinite values or mismatched ROI order.',
      75:'Concept experiments',76:'Test static blend, learned gate and measurement correction.',77:'Grouped source forecasts',78:'Keep unsuccessful variants as controls.',
      79:'Interaction EBM',80:'Use 23 named values and three learned pairs.',81:'Selected model checkpoint',82:'Keep the frozen additive baseline available.',
      83:'Replay and audit',84:'Record scores, exact term contributions, repairs and breakage.',85:'Predictions and term exports',86:'Recover scores from saved outputs if reporting fails.',
      90:'Load cached image descriptors, calculated measurements and the frozen split.',91:'Check hashes, ROI order, coverage, groups and finite values.',
      92:'Fit predictors and heads on 19,595 inner source images.',93:'Cross-fit the measurement layers across 7,790 source validation images.',
      94:'Write the selected candidate before any new development prediction.',95:'Refit the winning head using all 27,385 source images.',96:'Export paired scores and verified logit terms for development.',
      105:'ROI',106:'String',107:'Yes',108:'Unique image key for replay and joins.',109:'Station-day',110:'String',111:'Yes',112:'Grouping unit for source splits and uncertainty.',
      113:'Visual estimates',114:'16 scalars',115:'Yes',116:'Named estimates in fixed IFCB order.',117:'Grid values',118:'3 scalars',119:'Yes',120:'Edge density, alignment and repetition.',
      121:'Symmetry values',122:'4 scalars',123:'For 23',124:'Contrast changes under fixed reflections and rotations.',125:'Class scores',126:'15 scalars',127:'Output',128:'One score per frozen Med class.',
      129:'Term trace',130:'Tensor',131:'Audit',132:'Terms and intercept reconstruct class logits.',
      136:'The taxonomy head receives only ordered, finite concept values.',137:'Source and development records match by ROI and station-day.',
      138:'Store split, concept and model provenance with the run.',139:'Published feature replacements are measurement proxies.',
      140:'The concept and result schemas are recorded locally.',141:'See config.json and interaction_terms_example.json.',
      145:'Identical vectors and a fixed checkpoint yield the same class and terms. The baseline predictions are replayed by ROI before evaluating a new candidate.',
      149:'Repeated ROI',150:'Reject the join.',151:'Each image needs one reference row.',152:'Missing input or hash mismatch',153:'Stop before fitting or scoring.',154:'Preserve the prior checkpoint.',
      155:'Reporting write fails',156:'Rebuild from saved predictions and terms.',157:'The frozen model and cases stay fixed.',158:'Configuration changes',159:'Require a separate run.',160:'Hashes identify the exact input artifacts.',
      164:'Read the existing archives and cached features locally.',165:'Use ROI identifiers and measured values for audit.',
      166:'Use existing local weights and environment.',167:'Keep Med reserved and DA FlowCam outside the runner.',168:'Save outputs under the project run folder.',
      176:'Development quality',177:'Both frozen scores exceeded.',178:'Model pilot',179:'Provisional',180:'Local compute',181:'Cache reuse and 10 GiB free disk floor.',182:'Local runner',183:'Required',
      184:'Correction breakage',185:f'{b["broken"]} baseline and {v["broken"]} candidate cases.',186:'Evaluation',187:'Within tolerance',188:'Data separation',189:'Whole station-days remain separate.',190:'Evaluation',191:'Required',
      192:'Score replay',193:'Logit reconstruction verified for all development cases.',194:'Code review',195:'Passed',
      196:'The existing model remains the operational reference while independent validation is prepared.',
      204:'Fixed blend and learned gate',205:f'Source F1 {F(s["static"]["macro_f1"])} and {F(s["gate"]["macro_f1"])}.',206:'The learned gate trailed the matched fixed blend.',
      207:'Correction cascade',208:f'Source F1 {F(s["cascade"]["macro_f1"])} with named residuals.',209:'The interaction candidate ranked higher.',
      210:'23-value additive EBM',211:f'Matched source F1 {F(s["add23"]["macro_f1"])}.',212:'The interaction head reached 0.8659.',
      213:'CONDA target adaptation',214:'Adapts a concept model using unlabeled target batches.',215:'Needs a separate calibration and scoring protocol.',
      218:'Will the gain survive a prospective station-day evaluation?',219:'Which measurements can be checked independently for edits?',
      220:'Can the same concept definitions travel across microscopes?',221:'How much improvement comes from the three pair terms?',
      224:'Advance the 23-concept interaction head as a development candidate. Its paired gain interval spans zero, and measured replacements still break some predictions. Keep the original baseline for rollback and the reserved sets for a future frozen evaluation.',
      229:'Reproduce the frozen baseline',230:'Exact per-ROI replay passed.',232:'Screen and select on source days',233:'Interaction head advanced.',
      235:'Prepare prospective correction test',236:'Independent measurements and frozen criteria.',238:'Evaluate acquisition shift',239:'Compatible concepts and distinct calibration episodes.'}
    before=REF.read_bytes()
    digest=hashlib.sha256(before).hexdigest()
    relation='word/_rels/document.xml.rels'
    allowed={'word/document.xml','word/footer1.xml','word/footnotes.xml','word/media/image1.png',relation}
    with ZipFile(io.BytesIO(before)) as src:
        inventory={n:hashlib.sha256(src.read(n)).hexdigest() for n in src.namelist()}
        QA.joinpath('reference_inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
        QA.joinpath('artifact.md').write_text(f'# Retained System Design contract\n\nReference SHA-256 {digest}\n\nSeven rendered portrait pages, one letter section, margins L/R/T .70 in and B .62 in. Cover uses distinct first page footer. Keep the cover metadata, body headings, section flow, table grids, blue fills, figure geometry, recurring footer and footnote anchors. Inspect reference-1.png through reference-7.png. Editable paragraph slots in document.xml are {sorted(mapping)}. Edit document.xml, footer1.xml, footnotes.xml, the original figure bitmap, and the rId9 placeholder hyperlink target. All other package parts and relationships remain unchanged. Inventory is reference_inventory.json.\n',encoding='utf-8')
        doc=E.fromstring(src.read('word/document.xml'))
        paras=doc.xpath('//w:p',namespaces=W)
        assert len(paras)>239 and ''.join(paras[8].xpath('.//w:t/text()',namespaces=W))=='System Name'
        for i,t in mapping.items(): put(paras[i],t)
        props=paras[223].find('w:pPr',namespaces=W)
        if props is None:
            props=E.Element(f'{{{W["w"]}}}pPr')
            paras[223].insert(0,props)
        E.SubElement(props,f'{{{W["w"]}}}pageBreakBefore')
        footer=E.fromstring(src.read('word/footer1.xml'))
        put(footer.xpath('//w:p',namespaces=W)[0],'MorphoShift | System Design RFC')
        note=E.fromstring(src.read('word/footnotes.xml'))
        for p in note.xpath('//w:p[w:r/w:t]',namespaces=W):
            if 'Use footnotes' in ''.join(p.xpath('.//w:t/text()',namespaces=W)):
                put(p,'Measurement replacements are algorithmic reference values and require independent validation.')
        rel=E.fromstring(src.read(relation))
        href=next(item for item in rel if item.get('Id')=='rId9')
        assert href.get('Target')=='https://example.com/system-design/contracts'
        href.set('Target','config.json')
        replaced={'word/document.xml':E.tostring(doc,encoding='UTF-8',xml_declaration=True),
                  'word/footer1.xml':E.tostring(footer,encoding='UTF-8',xml_declaration=True),
                  'word/footnotes.xml':E.tostring(note,encoding='UTF-8',xml_declaration=True),
                  'word/media/image1.png':diagram(src.read('word/media/image1.png')),
                  relation:E.tostring(rel,encoding='UTF-8',xml_declaration=True)}
        path=ROOT/'MORPHOSHIFT_SYSTEM_DESIGN.docx'
        with ZipFile(path,'w') as dest:
            for info in src.infolist(): dest.writestr(info,replaced.get(info.filename,src.read(info)))
    with ZipFile(path) as final:
        assert set(final.namelist())==set(inventory)
        assert all(hashlib.sha256(final.read(n)).hexdigest()==v for n,v in inventory.items() if n not in allowed)
    assert REF.read_bytes()==before
    print(path)


if __name__=='__main__': main()
