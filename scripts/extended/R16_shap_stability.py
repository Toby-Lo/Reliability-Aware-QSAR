#!/usr/bin/env python3
"""Controlled Kernel SHAP sampling stability for the representative SVC."""

import sys as _sys
from pathlib import Path as _Path
_repo = _Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(_repo))
_sys.path.insert(0, str(_repo / "scripts" / "revision"))
import argparse, hashlib, inspect, itertools, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import shap, joblib, scipy, sklearn
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--seeds',default='4,9,26,123,256,999,2026,12345,26535,31415')
p.add_argument('--nsamples',default='auto')
p.add_argument('--l1-reg',default='num_features(10)')
p.add_argument('--background-n',type=int,default=100)
p.add_argument('--background-seed',type=int,default=42)
p.add_argument('--max-explain',type=int,default=0,help='0 = all; otherwise first N, pilot only')
p.add_argument('--output',default='results/revision/additional_tables/shap_stability')
a=p.parse_args(); seeds=[int(x) for x in a.seeds.split(',')]; assert len(seeds)>=2 and len(set(seeds))==len(seeds)
root=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(root/'scripts'))
import step25_interpretations_kernel as original
split=root/'results/qsar/qsar_ml_20260412_162829/split_seed_12345'; data=split/'data/shap'
model_path=split/'models/full_dev/SVC/seed_12345/model.joblib'; model=joblib.load(model_path)
bg=original._load_shap_bundle(data/'background_SVC.npz'); ext=original._load_shap_bundle(data/'explain_external_SVC.npz')
names=[str(x) for x in ext['feature_names']]; X=np.asarray(ext['X'],dtype=float); ids=np.asarray(ext['id']).astype(str)
if a.max_explain: X=X[:a.max_explain]; ids=ids[:a.max_explain]
bgdf=pd.DataFrame(np.asarray(bg['X'],dtype=float),columns=names); bgdf=original._shap_sample_df(bgdf,a.background_n,a.background_seed)
out=Path(a.output); out=out if out.is_absolute() else root/out; out.mkdir(parents=True,exist_ok=True)
ns=a.nsamples if a.nsamples=='auto' else int(a.nsamples)
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
np.savez_compressed(out/'fixed_inputs.npz',background=bgdf.to_numpy(),background_indices=bgdf.index.to_numpy(),X=X,ids=ids,feature_names=np.array(names))
meta={'split_seed':12345,'background_source':'data/shap/background_SVC.npz','background_selection':'original step25 _shap_sample_df','background_seed':a.background_seed,'background_n':len(bgdf),'explain_n':len(X),'nsamples':ns,'l1_reg':a.l1_reg,'link':'identity','coalition_seeds':seeds,'python':sys.version,'platform':platform.platform(),'shap':shap.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'pandas':pd.__version__,'model_type':str(type(model)),'kernel':str(getattr(model,'kernel','unknown')),'probability':str(getattr(model,'probability','unknown')),'model_sha256':digest(model_path),'background_sha256':digest(data/'background_SVC.npz'),'external_sha256':digest(data/'explain_external_SVC.npz'),'step25_sha256':digest(root/'scripts/qsar/step25_interpretations_kernel.py'),'driver_sha256':digest(__file__),'shap_values_signature':str(inspect.signature(shap.KernelExplainer.shap_values)),'explained_output':'predict_proba class 1','note':'l1_reg is explicit; comparisons reflect sampling stability conditional on fixed inputs, model, and background; not background sensitivity.'}
(out/'configuration.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
imp=[]; vals=[]; checks=[]
for seed in seeds:
 np.random.seed(seed)
 expl=shap.KernelExplainer(lambda z: original._predict_proba_class1(model,np.asarray(z,dtype=float)),bgdf,link='identity')
 v=original._coerce_shap_to_2d(original._normalize_shap_values(expl.shap_values(pd.DataFrame(X,columns=names),nsamples=ns,l1_reg=a.l1_reg), 'classification'),n_samples=len(X),n_features=len(names),task='classification')
 v=np.asarray(v,float); assert np.isfinite(v).all()
 base=float(np.asarray(expl.expected_value).reshape(-1)[0]); pred=original._predict_proba_class1(model,X); err=np.abs(base+v.sum(axis=1)-pred)
 np.savez_compressed(out/f'shap_seed_{seed}.npz',values=v,base=base,prediction=pred)
 vals.append(v); imp.append(np.abs(v).mean(axis=0));checks.append({'seed':seed,'base':base,'max_additivity_error':float(err.max())})
 print('completed seed',seed,flush=True)
I=np.asarray(imp); pd.DataFrame(I,index=seeds,columns=names).rename_axis('seed').to_csv(out/'importance_by_seed.csv'); pd.DataFrame(checks).to_csv(out/'additivity.csv',index=False)
rows=[]
for i,j in itertools.combinations(range(len(seeds)),2):
 rho=float(spearmanr(I[i],I[j]).statistic); k=min(10,len(names)); topi=set(np.argsort(-I[i],kind='stable')[:k]); topj=set(np.argsort(-I[j],kind='stable')[:k]); rows.append({'seed_a':seeds[i],'seed_b':seeds[j],'spearman':rho,'top10_overlap_count':len(topi&topj),'top10_overlap_fraction':len(topi&topj)/k})
pairs=pd.DataFrame(rows);pairs.to_csv(out/'pairwise_stability.csv',index=False)
summary={c:{'median':float(pairs[c].median()),'min':float(pairs[c].min()),'max':float(pairs[c].max())} for c in ['spearman','top10_overlap_count','top10_overlap_fraction']}; (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
fig,ax=plt.subplots(1,2,figsize=(9,4)); ax[0].hist(pairs.spearman,bins=10);ax[0].set_xlabel('Pairwise Spearman correlation');ax[1].hist(pairs.top10_overlap_count,bins=np.arange(-.5,11.5,1));ax[1].set_xlabel('Shared top-10 features');ax[0].set_ylabel('Number of seed pairs');fig.tight_layout();fig.savefig(out/'stability.png',dpi=300);fig.savefig(out/'stability.svg');plt.close(fig)
print(json.dumps(summary,indent=2))
