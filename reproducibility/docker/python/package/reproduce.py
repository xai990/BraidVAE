#!/usr/bin/env python3
"""Recompute paper dimension scores and patient IG from frozen latent/model assets.

Usage: python reproduce.py --outdir results/reproduced
No VAE retraining, expression download, original-file mutation, or network access.
Reference outputs are read only after all numerical results have been computed.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone

SEED = 42


def startup_environment(threads: int) -> dict[str, str]:
    """Settings that must be present before Python/numerical-library startup."""
    return {
        'PYTHONHASHSEED': '0',
        'OMP_NUM_THREADS': str(threads),
        'OPENBLAS_NUM_THREADS': str(threads),
        'MKL_NUM_THREADS': str(threads),
        'VECLIB_MAXIMUM_THREADS': str(threads),
        'NUMEXPR_NUM_THREADS': str(threads),
        'OMP_DYNAMIC': 'FALSE',
        'MKL_DYNAMIC': 'FALSE',
        'NUMBA_NUM_THREADS': '1',
        'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
    }


if __name__ == '__main__':
    # Re-execution is necessary: assigning PYTHONHASHSEED inside an already
    # running interpreter cannot change that interpreter's hash initialization.
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--threads', type=int, default=8)
    startup_args, _ = bootstrap.parse_known_args()
    if startup_args.threads < 1:
        bootstrap.error('--threads must be positive')
    required_environment = startup_environment(startup_args.threads)
    if any(os.environ.get(k) != v for k, v in required_environment.items()):
        environment = os.environ.copy()
        environment.update(required_environment)
        os.execve(sys.executable, [sys.executable, *sys.argv], environment)

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT/'.cache/numba'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT/'.cache'))
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
from torch import nn

GROUPS = ['normal_GTEX','normal_TCGA','Stage_I','Stage_II','Stage_III']
PAIRS = [(GROUPS[0],GROUPS[1]),(GROUPS[0],GROUPS[2]),(GROUPS[1],GROUPS[2]),
         (GROUPS[2],GROUPS[3]),(GROUPS[3],GROUPS[4])]
COLS = [f'z{i}' for i in range(1,33)]
NAMES = dict(zip(GROUPS,['GTEx normal','TCGA normal','Stage I','Stage II','Stage III']))


def configure_determinism(threads: int) -> dict:
    expected = startup_environment(threads)
    if any(os.environ.get(k) != v for k, v in expected.items()):
        raise RuntimeError('Run reproduce.py as a separate process to apply startup settings.')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return {
        'device': 'cpu',
        'seed_python_numpy_torch': SEED,
        'startup_environment': {k: os.environ[k] for k in expected},
        'python_hash_probe': hash('BRAID-VAE-determinism-probe'),
        'torch_deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'torch_deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'torch_intraop_threads': torch.get_num_threads(),
        'torch_interop_threads': torch.get_num_interop_threads(),
        'neighbors_random_state': 0,
        'umap_random_state': 42,
        'scope': 'CPU reproduction from fixed latent matrices and trained weights; no upstream refitting',
    }

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def decoder(group: str) -> nn.Sequential:
    layers=[];previous=32
    for width in [64,256,1024]:
        layers.append(nn.Sequential(nn.Linear(previous,width),nn.BatchNorm1d(width),nn.LeakyReLU()))
        previous=width
    layers.append(nn.Sequential(nn.Linear(previous,4098),nn.Tanh()))
    net=nn.Sequential(*layers)
    net.load_state_dict(torch.load(ROOT/f'inputs/decoder_{group}.pth',map_location='cpu',weights_only=True))
    return net.eval()

def dimension_scores(latent: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows=[]
    for source,target in PAIRS:
        name=source+'_to_'+target
        net=torch.jit.load(str(ROOT/f'inputs/informer_{name}.pt'),map_location='cpu').eval()
        scaler=np.load(ROOT/f'inputs/scaler_{name}.npz')
        a=latent.loc[latent.label.eq(source),COLS].to_numpy(np.float32)
        b=latent.loc[latent.label.eq(target),COLS].to_numpy(np.float32)
        magnitude=np.abs(b.mean(0)-a.mean(0));errors=[];pair_rows=[]
        # Preserve historical scoring: first at most 100 sources; single nearest
        # target in raw aligned coordinates; all-zero time marks. Training used
        # different nonzero dummy marks, so this is deliberately not refactored.
        with torch.no_grad():
            for i,v in enumerate(a[:100]):
                k=int(np.argmin(np.linalg.norm(b-v,axis=1)))
                x=v[None,:].copy();x-=scaler['mean'];x/=scaler['scale']
                x=torch.from_numpy(x).unsqueeze(1);marks=torch.zeros(1,1,5)
                pred=net(x,marks,x.clone(),marks.clone()).squeeze().numpy().copy()
                pred*=scaler['scale'];pred+=scaler['mean']
                errors.append((pred-b[k])**2)
                pair_rows.append({'source_id':latent.index[latent.label.eq(source)][i],
                                  'target_id':latent.index[latent.label.eq(target)][k]})
        error=np.stack(errors).mean(0)
        importance=magnitude/(magnitude.max()+1e-8)*(1-0.3*error/(error.max()+1e-8))
        threshold=importance.mean()+importance.std(ddof=0)
        for j,col in enumerate(COLS):
            rows.append(dict(transition=name,dimension=col,magnitude=float(magnitude[j]),
                prediction_error=float(error[j]),importance=float(importance[j]),
                threshold=float(threshold),selected=bool(importance[j]>threshold)))
        pd.DataFrame(pair_rows).to_csv(out/f'scoring_pairs_{name}.csv',index=False)
        print(name, 'selected:', ', '.join(np.array(COLS)[importance>threshold]),flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/'dimension_scores.csv',index=False)
    return frame

def patient_ig(latent: pd.DataFrame, out: Path, method: str) -> tuple[np.ndarray,list]:
    """200-point signed path integration, then patient |IG| and equal group mean."""
    from captum.attr import IntegratedGradients
    from captum.attr._utils.approximation_methods import approximation_parameters
    wf,af=approximation_parameters('gausslegendre')
    weights=torch.tensor(wf(200),dtype=torch.float32)
    alphas=torch.tensor(af(200),dtype=torch.float32)
    group_means=[];checks=[];timings=[]
    for group in GROUPS:
        net=decoder(group);rt=torch.tensor(np.load(ROOT/f'inputs/rotation_{group}.npy').T,dtype=torch.float32)
        us=torch.tensor(latent.loc[latent.label.eq(group),COLS].to_numpy(np.float32))
        jac=torch.func.jacfwd(lambda u:net((u@rt).unsqueeze(0)).squeeze(0))
        def analytic(points):
            value=points@rt
            deriv=rt.T.expand(len(points),-1,-1)
            for block in net:
                for layer in block:
                    if isinstance(layer,nn.Linear):
                        value=layer(value);deriv=layer.weight@deriv
                    elif isinstance(layer,nn.BatchNorm1d):
                        value=layer(value)
                        deriv=deriv*(layer.weight/torch.sqrt(layer.running_var+layer.eps))[None,:,None]
                    elif isinstance(layer,nn.LeakyReLU):
                        deriv=deriv*torch.where(value>0,1.,layer.negative_slope)[:,:,None]
                        value=layer(value)
                    elif isinstance(layer,nn.Tanh):
                        value=layer(value);deriv=deriv*(1-value.square())[:,:,None]
                    else:raise TypeError(type(layer))
            return deriv
        def signed(u):
            with torch.no_grad():
                chunks=(alphas[:,None]*u).split(25)
                grads=torch.cat([torch.vmap(jac)(q) if method=='jacfwd' else analytic(q) for q in chunks])
                return (grads*weights[:,None,None]).sum(0)*u
        # An independent reverse-mode Captum check verifies baseline, inverse
        # rotation, attribution direction and the entire integration calculation.
        first=signed(us[0])
        for g in [0,7,100,1000,4097]:
            ref=IntegratedGradients(lambda x:net(x@rt)[:,g:g+1]).attribute(
                us[:1],baselines=torch.zeros_like(us[:1]),n_steps=200,method='gausslegendre')[0].detach()
            err=float((first[g]-ref).abs().max())
            checks.append(dict(group=group,gene_index=g,max_abs_error=err))
            assert torch.allclose(first[g],ref,atol=2e-6,rtol=3e-4),(group,g,err)
        # These storage/averaging dtypes reproduce the paper's archived patient-IG
        # calculation. Float16 is used only after integration, never for gradients.
        patient=np.empty((len(us),4098,32),dtype=np.float16)
        start=time.monotonic()
        for i,u in enumerate(us):
            value=first if i==0 else signed(u)
            patient[i]=value.abs().numpy().astype(np.float16)
            if (i+1)%50==0 or i+1==len(us):
                print(f'IG {group}: {i+1}/{len(us)} ({time.monotonic()-start:.1f}s)',flush=True)
        assert np.isfinite(patient).all()
        mean=patient.astype(np.float32).mean(0)
        np.save(out/f'mean_abs_ig_{group}.npy',mean);group_means.append(mean)
        timings.append(dict(group=group,samples=len(us),seconds=time.monotonic()-start))
    average=np.mean(group_means,axis=0)
    np.save(out/'mean_abs_ig.npy',average)
    pd.DataFrame(checks).to_csv(out/'captum_checks.csv',index=False)
    pd.DataFrame(timings).to_csv(out/'ig_timings.csv',index=False)
    return average,checks

def select_genes(scores: pd.DataFrame, ig: np.ndarray, genes: np.ndarray, out: Path):
    cutoff=ig.mean(0)+2*ig.std(0,ddof=0);keep=ig>cutoff
    pd.DataFrame({'dimension':COLS,'gene_threshold':cutoff,'selected_genes':keep.sum(0)}).to_csv(out/'gene_thresholds.csv',index=False)
    entries=[];gene_rows=[];summaries=[];sets={}
    for source,target in PAIRS:
        name=source+'_to_'+target;s=scores[scores.transition.eq(name)]
        dims=[COLS.index(d) for d in s.loc[s.selected,'dimension']]
        chosen=np.flatnonzero(keep[:,dims].any(1));sets[name]=set(genes[chosen])
        for d in dims:
            for g in np.flatnonzero(keep[:,d]):
                entries.append(dict(transition=name,dimension=COLS[d],gene=genes[g],IG_score=float(ig[g,d]),threshold=float(cutoff[d])))
        for g in chosen:
            gene_rows.append(dict(transition=name,gene=genes[g],supporting_dimensions=';'.join(COLS[d] for d in dims if keep[g,d])))
        summaries.append(dict(transition=name,selected_dimensions=';'.join(COLS[d] for d in dims),n_dimensions=len(dims),
                              gene_entries=int(keep[:,dims].sum()),unique_genes=len(chosen)))
    entries=pd.DataFrame(entries);entries.to_csv(out/'gene_entries.csv',index=False)
    pd.DataFrame(gene_rows).to_csv(out/'selected_genes.csv',index=False)
    summary=pd.DataFrame(summaries);summary.to_csv(out/'gene_count_summary.csv',index=False)
    membership=[]
    for gene in sorted(set.union(*sets.values())):
        row={'gene':gene};row.update({name:gene in members for name,members in sets.items()});membership.append(row)
    memberships=pd.DataFrame(membership);memberships.to_csv(out/'gene_membership.csv',index=False)
    intersections=memberships.groupby(list(sets)).size().reset_index(name='genes').sort_values('genes',ascending=False)
    intersections.to_csv(out/'exact_intersections.csv',index=False)
    # The heatmap aggregates the five Informer scores first; it does not use
    # one representative dimension per transition.
    aggregate=scores.groupby('dimension',sort=False).importance.sum().reindex(COLS).to_numpy()
    selected=np.flatnonzero(aggregate>aggregate.mean()+aggregate.std(ddof=0))
    selected=selected[np.argsort(aggregate[selected])[::-1]]
    top=np.argsort(-ig[:,selected].sum(1),kind='stable')[:25]
    heatmap=pd.DataFrame(ig[top][:,selected],index=genes[top],columns=np.array(COLS)[selected])
    heatmap.index.name='Gene';heatmap.to_csv(out/'heatmap_source_data.csv')
    return entries,summary,sets,heatmap

def pseudotime(latent: pd.DataFrame, out: Path) -> np.ndarray:
    from scipy.spatial.distance import cdist
    ranges=[(0,.1),(.1,.2),(.2,.5),(.5,.75),(.75,1)]
    x=latent[COLS].to_numpy();pt=np.zeros(len(x));previous=None
    for group,(lo,hi) in zip(GROUPS,ranges):
        ids=np.flatnonzero(latent.label.eq(group));block=x[ids]
        center=block.mean(0) if previous is None else previous
        distances=cdist(block,center[None,:]).ravel()
        ranks=np.argsort(np.argsort(distances));pt[ids]=lo+ranks/(len(ids)-1)*(hi-lo)
        previous=block.mean(0)
    result=latent[['label','split']].copy();result['supervised_pseudotime']=pt
    result.to_csv(out/'pseudotime.tsv',sep='\t')
    return pt

def figures(latent, scores, heatmap, pt, out: Path, qa_tools: Path|None) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    import scanpy as sc
    import numba
    from matplotlib.ticker import ScalarFormatter
    sc.settings.n_jobs = 1
    numba.set_num_threads(1)
    save_json(out/'umap_settings.json', {
        'scanpy_n_jobs': sc.settings.n_jobs, 'numba_threads': numba.get_num_threads(),
        'n_neighbors': 15, 'neighbors_random_state': 0, 'min_dist': 0.5,
        'umap_random_state': 42, 'input': 'saved aligned 32-dimensional matrix',
    })
    plt.rcParams.update({'font.family':'DejaVu Sans','font.sans-serif':['DejaVu Sans'],'font.size':9,'svg.fonttype':'none','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    dest=out/'figures';dest.mkdir()
    def save(fig,name):
        fig.canvas.draw()
        if qa_tools:
            sys.path.insert(0,str(qa_tools))
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(fig,json_out=str(dest/f'{name}.alignment.json'),strict=True)
        fig.savefig(dest/f'{name}.pdf',bbox_inches='tight')
        fig.savefig(dest/f'{name}.png',dpi=300,bbox_inches='tight')
        fig.savefig(dest/f'{name}.svg',bbox_inches='tight')
        plt.close(fig)
    a=sc.AnnData(latent[COLS].to_numpy())
    sc.pp.neighbors(a,n_neighbors=15,use_rep='X',random_state=0)
    sc.tl.umap(a,min_dist=.5,random_state=42)
    xy=a.obsm['X_umap']
    np.save(out/'umap_coordinates.npy',xy)
    pd.DataFrame({'sample_id':latent.index,'UMAP1':xy[:,0],'UMAP2':xy[:,1],'label':latent.label.to_numpy()}).to_csv(out/'umap_coordinates.csv',index=False)
    colors=['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd']
    fig,ax=plt.subplots(figsize=(6.7,4.8))
    for group,color in zip(GROUPS,colors):
        mask=latent.label.eq(group);ax.scatter(xy[mask,0],xy[mask,1],s=15,alpha=.8,color=color,label=NAMES[group],rasterized=True)
    ax.set(xlabel='UMAP 1',ylabel='UMAP 2',title='Aligned stage-specific latent space')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False);fig.tight_layout();save(fig,'aligned_latent')
    fig,ax=plt.subplots(figsize=(6,4.8))
    scatter=ax.scatter(xy[:,0],xy[:,1],c=pt,cmap='magma',s=15,alpha=.8,rasterized=True)
    fig.colorbar(scatter,ax=ax,label='Supervised pseudotime')
    ax.set(xlabel='UMAP 1',ylabel='UMAP 2',title='Predefined cohort/stage ordering')
    fig.tight_layout();save(fig,'pseudotime')
    fig,axes=plt.subplots(5,1,figsize=(8,12),sharex=True,sharey=True)
    for ax,(source,target) in zip(axes,PAIRS):
        frame=scores[scores.transition.eq(source+'_to_'+target)].set_index('dimension').loc[COLS]
        ax.bar(np.arange(1,33),frame.importance,color=np.where(frame.selected,'#d62728','#1f77b4'),alpha=.85)
        ax.axhline(frame.threshold.iloc[0],ls='--',color='#555555',lw=1)
        ax.set_title(f'{NAMES[source]} → {NAMES[target]}',loc='left',fontsize=10,pad=6)
        ax.text(.98,.94,f'T = {frame.threshold.iloc[0]:.4f}; selected {frame.selected.sum()}/32',
                transform=ax.transAxes,ha='right',va='top',fontsize=9)
        ax.set_ylabel('Importance');ax.set_ylim(0,1.15);ax.set_xlim(.3,32.7)
    axes[-1].set_xticks(range(1,33));axes[-1].set_xlabel('Latent dimension')
    fig.tight_layout(h_pad=1.8);save(fig,'dimension_importance')
    fig,ax=plt.subplots(figsize=(6.5,8))
    fmt=ScalarFormatter(useMathText=True);fmt.set_powerlimits((-3,-3))
    sns.heatmap(heatmap,ax=ax,cmap='YlOrRd',vmin=0,xticklabels=True,yticklabels=True,
                cbar_kws={'label':'Mean absolute IG','format':fmt})
    ax.set(title='Top genes across selected latent dimensions',xlabel='Latent dimension',ylabel='Gene')
    ax.tick_params(axis='both',rotation=0);fig.tight_layout();save(fig,'gene_attribution_heatmap')

def verify(latent,scores,ig,entries,summary,sets,pt,out: Path) -> dict:
    # Verification references are not used by dimension scoring, IG or selection.
    ref=pd.read_csv(ROOT/'reference/paper_gene_entries.csv')
    display={NAMES[s]+' to '+NAMES[t]:s+'_to_'+t for s,t in PAIRS}
    ref['transition']=ref.transition.map(display)
    key=['transition','dimension','gene']
    actual=entries.set_index(key);expected=ref.set_index(key)
    same_entries=set(actual.index)==set(expected.index)
    common=actual.index.intersection(expected.index)
    entry_error=float(np.abs(actual.loc[common,'IG_score']-expected.loc[common,'IG_score']).max())
    old_ig=np.load(ROOT/'reference/paper_mean_abs_ig.npy')
    old_scores=pd.read_csv(ROOT/'reference/paper_dimension_scores.csv').set_index(['transition','dimension'])
    new_scores=scores.set_index(['transition','dimension']).loc[old_scores.index]
    original_pt=pd.read_csv(ROOT/'reference/paper_pseudotime.tsv',sep='\t',index_col=0).loc[latent.index,'supervised_pseudotime'].to_numpy()
    counts=[1048,1028,754,506,641];comparisons=[]
    for s,t in PAIRS:
        name=s+'_to_'+t;a=sets[name];b=set(ref.loc[ref.transition.eq(name),'gene'])
        comparisons.append(dict(transition=name,reproduced_genes=len(a),paper_genes=len(b),shared=len(a&b),
                                jaccard=len(a&b)/len(a|b),identical=a==b))
    pd.DataFrame(comparisons).to_csv(out/'paper_comparison.csv',index=False)
    result={'samples':len(latent),'genes':ig.shape[0],
        'all_dimension_selections_identical':bool(np.array_equal(old_scores.selected.to_numpy(),new_scores.selected.to_numpy())),
        'max_dimension_score_difference':float(np.abs(old_scores.importance-new_scores.importance).max()),
        'all_five_gene_lists_identical':all(r['identical'] for r in comparisons),
        'all_4630_gene_dimension_entries_identical':same_entries and len(entries)==4630,
        'candidate_counts':summary.unique_genes.tolist(),'counts_match_paper':summary.unique_genes.tolist()==counts,
        'union_genes':len(set.union(*sets.values())),'shared_all_five':len(set.intersection(*sets.values())),
        'max_ig_difference':float(np.abs(ig-old_ig).max()),'ig_array_bitwise_equal':bool(np.array_equal(ig,old_ig)),
        'max_selected_entry_score_difference':entry_error,
        'max_pseudotime_difference':float(np.abs(pt-original_pt).max())}
    result['core_results_reproduced']=all(result[k] for k in ['all_dimension_selections_identical','all_five_gene_lists_identical',
        'all_4630_gene_dimension_entries_identical','counts_match_paper'])
    save_json(out/'verification.json',result)
    print(json.dumps(result,indent=2),flush=True)
    return result

def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outdir',type=Path,default=ROOT/'results/reproduced')
    ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--ig-backend',choices=['jacfwd','analytic'],default='jacfwd')
    ap.add_argument('--no-plots',action='store_true')
    ap.add_argument('--qa-tools',type=Path,help='Optional directory containing figure QA tools; not needed for numerical reproduction.')
    args=ap.parse_args();out=args.outdir.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Choose an empty output directory; previous runs are never overwritten.')
    out.mkdir(exist_ok=True,parents=True)
    determinism = configure_determinism(args.threads)
    start=time.monotonic()
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for record in manifest:
        assert sha(ROOT/record['file'])==record['sha256'],record['file']+' failed checksum'
    latent=pd.read_csv(ROOT/'inputs/latent_aligned.tsv',sep='\t',index_col=0)
    native=pd.read_csv(ROOT/'inputs/latent_native.tsv',sep='\t',index_col=0).loc[latent.index]
    genes=np.array((ROOT/'inputs/genes.txt').read_text().splitlines())
    assert len(latent)==1138 and latent.index.is_unique and len(genes)==4098 and len(set(genes))==4098
    assert latent[['label','split']].equals(native[['label','split']])
    checks=[]
    for group in GROUPS:
        r=np.load(ROOT/f'inputs/rotation_{group}.npy');mask=latent.label.eq(group)
        err=float(np.max(np.abs(latent.loc[mask,COLS].to_numpy()@r.T-native.loc[mask,COLS].to_numpy())))
        assert np.allclose(r.T@r,np.eye(32),atol=1e-12) and err<1e-10,(group,err)
        checks.append({'group':group,'inverse_coordinate_max_error':err})
    pd.DataFrame(checks).to_csv(out/'coordinate_checks.csv',index=False)
    metadata={'input':'frozen paper latent matrices and trained decoder/Informer weights','vae_retrained':False,
        'input_sha256':{r['file']:r['sha256'] for r in manifest if r['file'].startswith('inputs/')},
        'script_sha256':sha(Path(__file__)),'threads':args.threads,'ig_backend':args.ig_backend,
        'ig_steps':200,'dimension_cutoff':'strict mean + 1 population SD',
        'gene_cutoff':'strict mean + 2 population SD',
        'determinism':determinism,
        'process_id':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat(),
        'python_executable':sys.executable,'python_version':sys.version,
        'platform':platform.platform(),'machine':platform.machine(),
        'torch_build':torch.__config__.show(),
        'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','torch','captum','scipy',
            'matplotlib','seaborn','scanpy','anndata','umap-learn','numba','llvmlite',
            'scikit-learn','pynndescent','threadpoolctl']}}
    save_json(out/'run_metadata.json',metadata)
    scores=dimension_scores(latent,out)
    ig,ig_checks=patient_ig(latent,out,args.ig_backend)
    entries,summary,sets,heatmap=select_genes(scores,ig,genes,out)
    pt=pseudotime(latent,out)
    result=verify(latent,scores,ig,entries,summary,sets,pt,out)
    if not args.no_plots:figures(latent,scores,heatmap,pt,out,args.qa_tools)
    from threadpoolctl import threadpool_info
    metadata['threadpools'] = threadpool_info()
    assert all(sha(ROOT/r['file'])==r['sha256'] for r in manifest),'Input files changed during execution.'
    metadata.update(elapsed_seconds=time.monotonic()-start,core_results_reproduced=result['core_results_reproduced'])
    save_json(out/'run_metadata.json',metadata)
    print(f'Completed in {metadata["elapsed_seconds"]:.1f}s: {out}',flush=True)
    if not result['core_results_reproduced']:raise SystemExit('Computed output differs from paper; inspect verification.json.')

if __name__=='__main__':main()
