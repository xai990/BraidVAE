"""Independent fresh-process repeat of the unchanged entry point's UMAP settings."""
import os,sys
os.environ.update(PYTHONHASHSEED='0',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',
 MKL_NUM_THREADS='8',VECLIB_MAXIMUM_THREADS='8',NUMEXPR_NUM_THREADS='8',
 OMP_DYNAMIC='FALSE',MKL_DYNAMIC='FALSE',NUMBA_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
# PYTHONHASHSEED is also supplied when the container is launched.
sys.path.insert(0,'/opt/braid/python')
import reproduce as r
import scanpy as sc
import numba
r.configure_determinism(8)
sc.settings.n_jobs=1;numba.set_num_threads(1)
latent=r.pd.read_csv(r.ROOT/'inputs/latent_aligned.tsv',sep='\t',index_col=0)
a=sc.AnnData(latent[r.COLS].to_numpy())
sc.pp.neighbors(a,n_neighbors=15,use_rep='X',random_state=0)
sc.tl.umap(a,min_dist=.5,random_state=42)
r.np.save('/verification/umap_fresh_process.npy',a.obsm['X_umap'])
print('Independent UMAP computation completed:',a.obsm['X_umap'].shape)
