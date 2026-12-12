"""Compare container outputs with frozen reference outputs, without editing either."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
W=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('workflow',choices=['python','informer'],nargs='?',default='python')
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
file=dest/(a.workflow+'_'+a.run_name+'_comparison.json')
file.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(file)
print(json.dumps({k:v for k,v in report.items() if k not in ['files','tables']},indent=2))
