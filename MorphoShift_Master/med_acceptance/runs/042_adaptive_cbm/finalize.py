"""Recover the score report from saved outputs and verify interaction explanations."""

from run import OUT,RUNS,load_inputs,metrics,guard,interval,write_json,joblib,np,pd,json


def main():
    idx,_,y,_,dev,_,inner,_,_,_,classes=load_inputs()
    src=RUNS/'029_concept_ensemble'
    p=pd.read_csv(OUT/'development_predictions.csv')
    expected=idx.loc[dev,['ROI','class','day_group']].reset_index(drop=True)
    if not p[expected.columns].equals(expected):
        raise ValueError('Saved predictions do not match development roles')
    with np.load(src/'development_concepts.npz',allow_pickle=False) as saved:
        assert saved['ROI'].tolist()==p.ROI.tolist()
        original=saved['predicted']
    with np.load(OUT/'selected_concepts.npz',allow_pickle=False) as saved:
        assert saved['ROI'].tolist()==p.ROI.tolist()
        updated=saved['predicted']
        names=saved['concept_names'].tolist()
    model=joblib.load(OUT/'selected_ebm.joblib')
    assert list(model.feature_names_in_)==names
    iqr=np.quantile(y[inner,:16],.75,axis=0)-np.quantile(y[inner,:16],.25,axis=0)
    truth=p['class'].to_numpy()
    def score(which,values):
        pred,edited=p[which].to_numpy(),p[f'{which}_measured'].to_numpy()
        correct,after=pred==truth,edited==truth
        repair,breaks=int((~correct & after).sum()),int((correct & ~after).sum())
        return {**metrics(truth,pred,classes),'measured_macro_f1':metrics(truth,edited,classes)['macro_f1'],
                'corrected':repair,'broken':breaks,'replacement_net':repair-breaks,'break_rate':float(breaks/correct.sum()),
                'global_nmae':float((np.abs(values[:,:16]-y[dev,:16])/iqr).mean())}
    ref,result=score('baseline',original),score('selected',updated)
    selection=json.loads((OUT/'frozen_selection.json').read_text())
    promoted=bool(result['macro_f1']>ref['macro_f1'] and result['accuracy']>ref['accuracy'] and guard(result,ref))
    write_json(OUT/'development_metrics.json',{'winner':selection['winner'],'baseline':ref,'selected':result,
               'promoted':promoted,'paired_f1_gain_interval_95':interval(truth,p.baseline.to_numpy(),p.selected.to_numpy(),p.day_group.to_numpy(),classes),
               'recovered_from_saved_predictions':True,'reserved_test_evaluated':False,'da_flowcam_evaluated':False})
    terms=model.eval_terms(updated)
    intercept=np.asarray(model.intercept_)
    np.testing.assert_allclose(terms.sum(axis=1)+intercept,model.decision_function(updated),atol=1e-8)
    assert np.array_equal(model.classes_[(terms.sum(axis=1)+intercept).argmax(axis=1)],p.selected.to_numpy())
    np.savez_compressed(OUT/'interaction_terms.npz', ROI=p.ROI.to_numpy(dtype='U'), terms=terms, intercept=intercept,
                        term_names=np.array(model.term_names_,dtype='U'),classes=np.array(model.classes_,dtype='U'))
    write_json(OUT/'interaction_terms_example.json',{'pair_terms':[n for n,t in zip(model.term_names_,model.term_features_) if len(t)==2],
               'class_order':model.classes_.tolist(),'intercept':intercept.tolist(),
               'example':{'ROI':p.ROI.iloc[0],'terms':dict(zip(model.term_names_,terms[0].tolist()))}})
    print('Development',ref['macro_f1'],ref['accuracy'],result['macro_f1'],result['accuracy'],'breaks',ref['broken'],result['broken'],
          'measured macro-F1',result['measured_macro_f1'],'promoted',promoted,flush=True)


if __name__=='__main__':
    main()
