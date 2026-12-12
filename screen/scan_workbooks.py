"""Quick scan of Source Data workbooks for a few common NumPy seeds (not the full rngdetect index).

Usage: python screen/scan_workbooks.py sources/source_data/*.xlsx sources/source_data/SM/*.xlsx
For every numeric column, every window of 20 consecutive values is compared with every window of
the first 3,020 draws of NumPy PCG64 (default_rng) and legacy RandomState normal and uniform
streams for seeds 0, 1, 42, 123, 1234, 2024, 2025, 12345; a hit is |Pearson r| > 1 - 1e-9 (an
affine map). Prints the hits, then "done <file>" per workbook.
"""
import openpyxl, numpy as np, sys, glob, os
L=20; M=3000
streams={}
for seed in (0,1,42,123,1234,2024,2025,12345):
    streams[f'pcg64 normal {seed}']=np.random.default_rng(seed).standard_normal(M+L)
    streams[f'pcg64 uniform {seed}']=np.random.default_rng(seed).random(M+L)
    streams[f'legacy normal {seed}']=np.random.RandomState(seed).standard_normal(M+L)
    streams[f'legacy uniform {seed}']=np.random.RandomState(seed).random_sample(M+L)
def stdz(X):
    X=X-X.mean(-1,keepdims=True); n=np.linalg.norm(X,axis=-1,keepdims=True); return X/np.where(n==0,1,n)
W={k:stdz(np.lib.stride_tricks.sliding_window_view(s,L)[:M]) for k,s in streams.items()}
for f in sys.argv[1:]:
    wb=openpyxl.load_workbook(f,read_only=True,data_only=True)
    for ws in wb.worksheets:
        rows=list(ws.iter_rows(values_only=True))
        if not rows: continue
        ncol=max(len(r) for r in rows)
        for c in range(ncol):
            col=np.array([r[c] if c<len(r) and isinstance(r[c],(int,float)) and not isinstance(r[c],bool) else np.nan for r in rows],float)
            if np.isfinite(col).sum()<L: continue
            win=np.lib.stride_tricks.sliding_window_view(col,L)
            ok=np.isfinite(win).all(1)
            idx=np.where(ok)[0]
            if len(idx)==0: continue
            Y=win[idx]
            sd=Y.std(1); keep=(sd>0)&(np.array([len(np.unique(y)) for y in Y])>=L-2)
            idx=idx[keep]; Y=stdz(Y[keep])
            if len(idx)==0: continue
            for k,w in W.items():
                for s0 in range(0,len(Y),20000):
                    C=np.abs(Y[s0:s0+20000]@w.T)
                    hit=np.argwhere(C>1-1e-9)
                    for i,j in hit[:3]:
                        print(os.path.basename(f),ws.title,'col',c,'row',idx[s0+i]+1,k,'off',j,'corr',C[i,j])
    print('done',os.path.basename(f),flush=True)
