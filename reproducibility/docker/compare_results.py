"""Compare container outputs with frozen reference outputs, without editing either."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
W=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('workflow',choices=['python','r','informer'],nargs='?',default='python')
ap.add_argument('--run-name',default='run_01')
a=ap.parse_args()
if not a.run_name.replace('_','').replace('-','').isalnum():
 ap.error('Use letters, digits, underscores or hyphens for --run-name.')
out=W/'runs'/a.workflow/a.run_name/'results'
dest=W/'verification';dest.mkdir(exist_ok=True)
def numeric(x,y):
 x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
 if x.shape!=y.shape:return {'same_shape':False,'reference_shape':list(x.shape),'new_shape':list(y.shape)}
 mask=np.isfinite(x)&np.isfinite(y);diff=np.abs(x[mask]-y[mask])
 return {'same_shape':True,'exact_equal_including_nan':bool(np.array_equal(x,y,equal_nan=True)),
  'same_nan_pattern':bool(np.array_equal(np.isnan(x),np.isnan(y))),
  'max_abs_difference':float(diff.max(initial=0)),
  'rmse':float(np.sqrt(np.mean(diff**2))) if diff.size else 0.,
  'allclose_rtol_1e-6_atol_1e-8':bool(np.allclose(x,y,rtol=1e-6,atol=1e-8,equal_nan=True))}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
if a.workflow=='python':
    ref = W / 'python/ridge/reference'
    verification = json.loads((out / 'verification.json').read_text())
    if verification.get('predictor') != 'one-standard-error Ridge':
        raise ValueError('Expected output from the 1-SE Ridge image')
    keys = ['transition', 'dimension', 'gene']
    def entries(path):
        return pd.read_csv(path, keep_default_na=False).set_index(
            keys, verify_integrity=True).sort_index()
    expected = entries(ref / 'paper_gene_entries.csv')
    actual = entries(out / 'gene_dimension_entries.csv')
    if len(actual) != 4630 or not actual.index.equals(expected.index):
        raise ValueError('Gene-dimension memberships differ from the reference')
    paper = pd.read_csv(ref / 'paper_gene_lists.csv', keep_default_na=False)
    lists = pd.read_csv(out / 'gene_lists.csv', keep_default_na=False)
    if len(lists.columns) != 5 or not lists.columns.equals(paper.columns):
        raise ValueError('Unexpected gene list columns')
    counts = {}
    for column in paper:
        genes = lists.loc[lists[column] != '', column]
        if not genes.is_unique or set(genes) != set(paper[column]) - {''}:
            raise ValueError(f'Candidate gene set differs for {column}')
        counts[column] = len(genes)
    report = {
        'scope': '1-SE Ridge compared with the bundled paper references',
        'gene_counts': counts,
        'gene_dimension_entries': len(actual),
        'all_memberships_match': True,
        'selected_IG': numeric(expected['IG_score'], actual['IG_score']),
        'mean_absolute_IG': numeric(np.load(ref / 'paper_mean_abs_ig.npy'),
                                    np.load(out / 'mean_abs_ig.npy')),
        'ridge_fit': json.loads((out / 'ridge_fit.json').read_text())['models'],
    }
elif a.workflow=='informer':
 ref=W/'python/package/determinism/runs/run_01'
 report={'scope':'Linux ARM64 container versus frozen macOS ARM64 saved-asset reproduction',
  'internal_verification':json.loads((out/'verification.json').read_text()),'arrays':{},'tables':{}}
 for path in sorted(ref.glob('*.npy')):
  report['arrays'][path.name]=numeric(np.load(path),np.load(out/path.name))
 for name,keys in [('dimension_scores.csv',['transition','dimension']),
                   ('gene_entries.csv',['transition','dimension','gene']),
                   ('gene_thresholds.csv',['dimension'])]:
  x=pd.read_csv(ref/name);y=pd.read_csv(out/name)
  if not all(k in x for k in keys):keys=[x.columns[0]]
  x=x.set_index(keys).sort_index();y=y.set_index(keys).sort_index()
  info={'same_row_keys':x.index.equals(y.index),'rows_reference':len(x),'rows_container':len(y)}
  common=x.index.intersection(y.index)
  for c in x.columns.intersection(y.columns):
   if pd.api.types.is_numeric_dtype(x[c]):info[c]=numeric(x.loc[common,c],y.loc[common,c])
   else:info[c]={'equal':bool(x.loc[common,c].equals(y.loc[common,c]))}
  report['tables'][name]=info
 report['gene_counts']=pd.read_csv(out/'gene_count_summary.csv').to_dict('records')
 x=pd.read_csv(ref/'heatmap_source_data.csv',index_col=0);y=pd.read_csv(out/'heatmap_source_data.csv',index_col=0)
 report['heatmap']={'same_ordered_genes':x.index.equals(y.index),'same_ordered_dimensions':x.columns.equals(y.columns),
                    'values':numeric(x.to_numpy(),y.to_numpy())}
 repeat=dest/'umap_fresh_process.npy'
 if repeat.exists():report['container_umap_repeat']=numeric(np.load(repeat),np.load(out/'umap_coordinates.npy'))
 report['plot_files']=[str(p.relative_to(out)) for p in sorted(out.rglob('*')) if p.suffix in ['.pdf','.png','.svg']]
elif a.workflow=='r':
 ref=W/'r/package/reference_results'
 keys=['transition','gene']
 x=pd.read_csv(ref/'DESeq2_all_genes.csv.gz').set_index(keys).sort_index()
 y=pd.read_csv(out/'DESeq2_all_genes.csv.gz').set_index(keys).sort_index()
 report={'scope':'All five curated-1123 contrasts, Linux ARM64 versus macOS ARM64',
  'same_gene_transition_keys':x.index.equals(y.index),'rows_reference':len(x),'rows_container':len(y),
  'numeric_columns':{},'transitions':[],'curation':{}}
 assert x.index.is_unique and y.index.is_unique
 common=x.index.intersection(y.index)
 cols=['baseMean','log2FoldChange','lfcSE','stat','pvalue','padj']
 for c in cols:report['numeric_columns'][c]=numeric(x.loc[common,c],y.loc[common,c])
 for t in x.index.get_level_values(0).unique():
  u=x.loc[t];v=y.loc[t];ud=set(u.index[u.DEG]);vd=set(v.index[v.DEG])
  ub=set(u.index[u.DEG & u.BRAID_original_candidate]);vb=set(v.index[v.DEG & v.BRAID_original_candidate])
  report['transitions'].append({'transition':t,'reference_DEGs':len(ud),'container_DEGs':len(vd),
   'DEG_sets_identical':ud==vd,'DEG_added':sorted(vd-ud),'DEG_removed':sorted(ud-vd),
   'reference_BRAID_DEGs':len(ub),'container_BRAID_DEGs':len(vb),'BRAID_DEG_sets_identical':ub==vb,
   'numeric':{c:numeric(u[c],v[c]) for c in cols}})
 for name in ['DESeq2_summary.csv','sample_manifest_1123.csv','sample_crosswalk_all_1138.csv',
              'excluded_records_15.csv','raw_duplicate_count_columns.csv','cohort_counts.csv','fixed_BRAID_gene_lists.csv']:
  u=pd.read_csv(ref/name);v=pd.read_csv(out/name)
  for c in u.columns:
   if c in ['source_file']:
    u[c]=u[c].map(lambda s:Path(s).name if isinstance(s,str) else s)
    v[c]=v[c].map(lambda s:Path(s).name if isinstance(s,str) else s)
  report['curation'][name]={'same_shape':u.shape==v.shape,'equal_after_source_path_normalization':u.equals(v)}
 # The historical 1,123-sample export is independently checked against the new fit.
 s4=pd.read_csv(ref/'Table_S4_curated_1123.csv.gz')
 labels={'GTEx normal':'normal_GTEX','TCGA normal':'normal_TCGA','Stage I':'Stage_I','Stage II':'Stage_II','Stage III':'Stage_III'}
 s4['transition']=s4.StateA.map(labels)+'_to_'+s4.StateB.map(labels)
 s4=s4.rename(columns={'symbol':'gene'}).set_index(keys).sort_index()
 report['S4']={'same_keys':s4.index.equals(y.index),'numeric':{c:numeric(s4[c],y[c]) for c in cols}}
 report['container_summary']=pd.read_csv(out/'DESeq2_summary.csv').to_dict('records')
 report['completion']=json.loads((out/'completion_checks.json').read_text())
file=dest/(a.workflow+'_'+a.run_name+'_comparison.json')
file.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(file)
print(json.dumps({k:v for k,v in report.items() if k not in ['files','tables','transitions','container_summary']},indent=2))
