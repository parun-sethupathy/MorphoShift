"""Test the frozen Finnish heads under two paired exposure changes."""

import importlib.util
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score
import torch
from torchvision.models import Swin_T_Weights

OUT=Path(__file__).resolve().parent
BASE=OUT.parent/'074_syke_confirmation'


def load_syke():
    sys.path.insert(0,str(BASE))
    s=importlib.util.spec_from_file_location('syke074',BASE/'run.py')
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def gain(y,ref,new,days,classes,local):
    return {'f1':f1_score(y,new,labels=classes,average='macro',zero_division=0),
            'paired_95':local.red.paired(y,ref,new,days,classes),
            'fixed':int(((ref!=y)&(new==y)).sum()),'broken':int(((ref==y)&(new!=y)).sum())}


def main():
    assert shutil.disk_usage(OUT).free>10*1024**3 and torch.cuda.is_available()
    syke=load_syke()
    local=syke.load('local056','056_whoi_label_budget')
    pilot=local.pilot
    frozen=json.loads((BASE/'frozen.json').read_text())
    assert pilot.digest(BASE/'class_heads.joblib')==frozen['heads_sha256']
    assert pilot.digest(BASE/'manifest.csv')==frozen['manifest_sha256']
    assert all(pilot.digest(local.prior/name)==v for name,v in frozen['source_044_checkpoint_hashes'].items())
    cfg=json.loads((local.prior/'config.json').read_text())
    rows=pd.read_csv(BASE/'predictions.csv')
    pd.testing.assert_frame_equal(rows[['ROI','day','label','path']],pd.read_csv(BASE/'manifest.csv')[['ROI','day','label','path']])
    with np.load(BASE/'features.npz',allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['ROI'],rows.ROI)
        clean=cache['concept']
    a=json.loads((BASE/'audit.json').read_text())
    record=json.loads((BASE/'zenodo.json').read_text(encoding='utf-8'))
    source,proof=syke.archive_source(record['files'][0])
    assert proof==a['acquisition']
    est=[local.red.restore(local.prior/f'noise_seed{s}.pt',386,16) for s in pilot.SEEDS]
    net=pilot.encoder().features[:6].eval()
    transform=Swin_T_Weights.IMAGENET1K_V1.transforms()
    filter_=ImageFilter.GaussianBlur(.6)
    models=joblib.load(BASE/'class_heads.joblib')
    outputs=np.asarray(frozen['output_groups'])
    focus=cfg['schema'].index('texture_average_gray_level')
    truth,days=rows.label.to_numpy(),rows.day.to_numpy()
    scoring=np.unique(truth)
    result={}
    for mode,offset in [('dark',0),('bright',20)]:
        lookup=np.rint(np.arange(256)*.92+offset).astype(np.uint8)
        assert np.all(lookup[:-1]<=lookup[1:]) and float(255*.92+offset)<=255
        concept,image=[],[]
        with ZipFile(source) as z:
            for start in range(0,len(rows),8):
                chunk=[]
                for path in rows.path.iloc[start:start+8]:
                    with z.open(path) as f,Image.open(f) as raw:
                        chunk.append(Image.fromarray(lookup[np.asarray(raw.convert('L'))]))
                feature=pilot.encode(chunk,net,transform)
                direct=[]
                for crop in chunk:
                    filtered=crop.filter(filter_) if pilot.noise_estimate(crop)>cfg['noise_threshold'] else crop
                    direct.append(np.r_[pilot.measure(filtered).image_values,pilot.symmetry(crop)])
                image.append(feature)
                concept.append(pilot.forecast(est,feature,np.asarray(direct)))
        concept,image=np.concatenate(concept),np.concatenate(image)
        restore=concept.copy()
        restore[:,focus]=clean[:,focus]
        np.testing.assert_array_equal(np.delete(restore,focus,axis=1),np.delete(concept,focus,axis=1))
        out=rows[['ROI','day','label','folder']].copy()
        scenarios={}
        for arm in ('med','mixed'):
            for tag,x,k in [('concept',concept,'concept'),('restored',restore,'concept'),('image',image,'image')]:
                stacked=np.stack([models[f'{k}_{arm}_{s}'].predict(x) for s in range(42,47)],axis=1)
                decision=outputs[(stacked[:,:,None]==outputs).sum(1).argmax(1)]
                key=f'{tag}_{arm}'
                out[key]=decision
                ref=out[f'concept_{arm}'].to_numpy() if tag=='restored' else rows[f'{k}_{arm}'].to_numpy()
                scenarios[key]=gain(truth,ref,decision,days,scoring,local)
                single=out.folder.eq('Chaetoceros_spp_single')
                scenarios[key]['single_chaetoceros_recall']=float(np.mean(decision[single]==truth[single]))
        scenarios['concept_mixed_minus_med']=gain(truth,out.concept_med.to_numpy(),out.concept_mixed.to_numpy(),days,scoring,local)
        scenarios['gray_level_mae']=float(np.abs(concept[:,focus]-clean[:,focus]).mean())
        out.to_csv(OUT/f'{mode}_predictions.csv',index=False)
        result[mode]=scenarios
        print(mode,{k:v['f1'] for k,v in scenarios.items() if isinstance(v,dict)},flush=True)
    pilot.write_json(OUT/'metrics.json',result)


if __name__=='__main__':
    main()
