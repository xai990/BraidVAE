from pathlib import Path
import gzip,json
import numpy as np
import pandas as pd
W=Path(__file__).resolve().parent
a=W/'runs/r/run_01/results';b=W/'runs/r/run_02/results'
files=['DESeq2_all_genes.csv.gz','DESeq2_summary.csv','BRAID_gene_results.csv',
 'sample_crosswalk_all_1138.csv','sample_manifest_1123.csv','excluded_records_15.csv',
 'raw_duplicate_count_columns.csv','cohort_counts.csv','fixed_BRAID_gene_lists.csv']
results=[]
def file_bytes(p):
 return gzip.open(p,'rb').read() if p.suffix=='.gz' else p.read_bytes()
for f in files:
 x=pd.read_csv(a/f);y=pd.read_csv(b/f)
 results.append({'file':f,'rows':len(x),'equal':x.equals(y),'uncompressed_bytes_equal':file_bytes(a/f)==file_bytes(b/f)})
for p in sorted((a/'contrasts').glob('*.csv')):
 x=pd.read_csv(p);y=pd.read_csv(b/'contrasts'/p.name)
 results.append({'file':'contrasts/'+p.name,'rows':len(x),'equal':x.equals(y),'uncompressed_bytes_equal':file_bytes(p)==file_bytes(b/'contrasts'/p.name)})
report={'scope':'Two independent processes using the identical Linux ARM64 R image and single-thread settings',
        'all_tables_equal':all(r['equal'] for r in results),
        'all_uncompressed_bytes_equal':all(r['uncompressed_bytes_equal'] for r in results),'tables':results}
(W/'verification/r_container_repeat.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
if not report['all_tables_equal']:raise SystemExit('Repeated container outputs differ; inspect report.')
