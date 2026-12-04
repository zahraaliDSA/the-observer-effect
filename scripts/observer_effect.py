"""Real-data PLAsTiCC experiment; reproducible with the two user-supplied CSVs.
No class labels used in detector fitting. The 'perceptual' observer is a mathematical proxy, not a human study.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, skew, kurtosis, mannwhitneyu
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data'; FIG=ROOT/'figures'; OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
META=Path(os.environ.get('PLASTICC_META', str(ROOT/'data'/'raw'/'plasticc_train_metadata.csv')))
LC=Path(os.environ.get('PLASTICC_LC', str(ROOT/'data'/'raw'/'plasticc_train_lightcurves.csv')))
SEED=20261122

def clean_log(x):return float(np.log1p(max(0,float(x)))) if np.isfinite(x) else np.nan

def calculate_features(g):
    a=g.sort_values('mjd')
    t=a.mjd.to_numpy(float); fl=a.flux.to_numpy(float); er=np.maximum(a.flux_err.to_numpy(float),1e-6)
    n=len(a); det=a.detected_bool.to_numpy(int)
    span=max(float(t[-1]-t[0]),1e-5)
    absf=np.abs(fl); abs_snr=absf/er
    q05,q25,q50,q75,q95=np.percentile(fl,[5,25,50,75,95]); err_med=float(np.median(er)); f_iqr=q75-q25
    deltas=[]; slope_z=[]; slope_rel=[]; norm_step=[]; rises=[]; falls=[]; amp_by_band=[]; mid_by_band=[]; peak_by_band=[]
    median_cads=[]
    for pb,h in a.groupby('passband'):
        x=h.flux.to_numpy(float); e=np.maximum(h.flux_err.to_numpy(float),1e-6); mt=h.mjd.to_numpy(float)
        if len(x)>1:
            dt=np.diff(mt); dx=np.diff(x); dz=np.abs(dx)/np.sqrt(e[1:]**2+e[:-1]**2)
            good=dt>1e-3
            if np.any(good):
                dd=np.maximum(dt[good],0.03)
                deltas.extend(dz[good]); slope_z.extend(dz[good]/np.sqrt(dd));
                slope_rel.extend(np.abs(dx[good])/max(float(np.percentile(x,90)-np.percentile(x,10)),1e-5)/np.sqrt(dd))
                norm_step.extend(np.abs(dx[good])/max(float(np.percentile(x,90)-np.percentile(x,10)),1e-5))
                rises.extend((dx[good]/np.sqrt(e[1:][good]**2+e[:-1][good]**2))/np.sqrt(dd));
                falls.extend((-dx[good]/np.sqrt(e[1:][good]**2+e[:-1][good]**2))/np.sqrt(dd));
                median_cads.append(np.median(dt[good]))
        if len(x)>5:
            amp_by_band.append(float(np.percentile(x,90)-np.percentile(x,10)))
            mid_by_band.append(float(np.median(x)))
            peak_by_band.append(float(np.max(np.abs(x))))
    qdelta=float(np.percentile(deltas,95)) if deltas else 0
    fs=skew(fl, bias=False) if n>3 and np.std(fl)>1e-10 else 0
    fk=kurtosis(fl, bias=False) if n>4 and np.std(fl)>1e-10 else 0
    fmad=float(np.median(np.abs(fl-np.median(fl))))
    med_abs=float(np.median(absf))
    return {
        'n_obs':n,'span_days':span,'n_passbands':a.passband.nunique(),
        'median_cadence':float(np.median(median_cads)) if median_cads else span,
        'det_fraction':float(np.mean(det)),'median_error':err_med,
        'median_absflux':med_abs,'p95_absflux':float(np.percentile(absf,95)),
        'flux_range':float(q95-q05),'flux_iqr':float(f_iqr),
        'peak_abs_snr':float(np.max(abs_snr)), 'median_abs_snr':float(np.median(abs_snr)),
        'range_snr':float((q95-q05)/err_med),
        'variability_snr':float(np.std(fl)/err_med),
        'max_jump_snr':float(np.max(deltas)) if deltas else 0.,
        'q95_jump_snr':qdelta,'max_slope_snr':float(np.max(slope_z)) if slope_z else 0.,
        'q95_slope_snr':float(np.percentile(slope_z,95)) if slope_z else 0.,
        'max_slope_rel':float(np.max(slope_rel)) if slope_rel else 0.,
        'q95_slope_rel':float(np.percentile(slope_rel,95)) if slope_rel else 0.,
        'roughness_relative':float(np.median(norm_step)) if norm_step else 0.,
        'peak_prominence_rel':float((np.max(absf)-med_abs)/max(fmad,err_med,1e-5)),
        'rise_fall_asymmetry':float((np.max(rises) if rises else 0)-(np.max(falls) if falls else 0))/max((np.max(rises) if rises else 0)+(np.max(falls) if falls else 0),1e-5),
        'flux_skew':float(np.clip(fs,-20,20)),'flux_kurtosis':float(np.clip(fk,-20,50)),
        'band_amp_cv':float(np.std(amp_by_band)/max(np.mean(np.abs(amp_by_band)),1e-5)) if len(amp_by_band)>1 else 0.,
        'band_flux_dispersion':float(np.std(mid_by_band)/max(float(np.median(amp_by_band)) if amp_by_band else 0,1e-5)) if len(mid_by_band)>1 else 0,
        'fraction_high_snr':float(np.mean(abs_snr>5)),
        'sign_change_fraction':float(np.mean(np.diff(np.sign(fl))!=0)) if n>1 else 0,
    }

def rank01(v):return pd.Series(v).rank(pct=True).to_numpy()

def main():
    st=time.time(); print('Loading real PLAsTiCC CSVs...',flush=True)
    lc=pd.read_csv(LC); meta=pd.read_csv(META)
    print(f'Rows={len(lc):,}, objects={lc.object_id.nunique():,}, metadata={len(meta):,}',flush=True)
    print('Generating features...',flush=True)
    records=[]
    for i,(obj,g) in enumerate(lc.groupby('object_id',sort=True)):
        records.append({'object_id':int(obj),**calculate_features(g)})
        if (i+1)%2000==0:print('features:',i+1,'elapsed',round(time.time()-st,1),flush=True)
    feat=pd.DataFrame(records).merge(meta[['object_id','target']],on='object_id',how='left')
    feat.to_csv(OUT/'plasticc_object_features.csv',index=False)
    # Define raw+observational versus shape+observational, plus shape-only.
    raw_cols=['n_obs','span_days','n_passbands','median_cadence','det_fraction','median_error',
              'median_absflux','p95_absflux','flux_range','peak_abs_snr','median_abs_snr','range_snr',
              'variability_snr','max_jump_snr','q95_jump_snr','max_slope_snr','q95_slope_snr',
              'max_slope_rel','q95_slope_rel','roughness_relative','peak_prominence_rel',
              'rise_fall_asymmetry','flux_skew','flux_kurtosis','band_amp_cv',
              'band_flux_dispersion','fraction_high_snr','sign_change_fraction']
    shape_cols=['n_obs','span_days','n_passbands','median_cadence','det_fraction',
              'max_slope_rel','q95_slope_rel','roughness_relative','peak_prominence_rel',
              'rise_fall_asymmetry','flux_skew','flux_kurtosis','band_amp_cv',
              'band_flux_dispersion','sign_change_fraction']
    # Perceptual attention proxy: percentile ranks of log-scaled large excursions and steep flux changes.
    hcols={'peak_abs_snr':0.20,'max_jump_snr':0.25,'q95_slope_snr':0.20,
           'range_snr':0.20,'peak_prominence_rel':0.15}
    feat['perceptual_score']=sum(w*rank01(np.log1p(feat[col].clip(lower=0))) for col,w in hcols.items())
    def model_matrix(cols):
        arr=feat[cols].copy()
        for c in cols:
            if c not in ['det_fraction','rise_fall_asymmetry','flux_skew','flux_kurtosis','band_amp_cv','band_flux_dispersion','fraction_high_snr','sign_change_fraction']:
                arr[c]=np.log1p(arr[c].clip(lower=0))
        arr=arr.replace([np.inf,-np.inf],np.nan)
        return RobustScaler(quantile_range=(15,85)).fit_transform(SimpleImputer(strategy='median').fit_transform(arr))
    Xraw=model_matrix(raw_cols);Xshape=model_matrix(shape_cols)
    print('Fitting unsupervised observers...',flush=True)
    iso=IsolationForest(n_estimators=240,max_samples=512,random_state=SEED,n_jobs=-1,contamination='auto').fit(Xraw)
    ish=IsolationForest(n_estimators=240,max_samples=512,random_state=SEED,n_jobs=-1,contamination='auto').fit(Xshape)
    lof=LocalOutlierFactor(n_neighbors=35,contamination='auto',n_jobs=-1).fit(Xshape)
    feat['raw_anomaly']=-iso.score_samples(Xraw)
    feat['shape_anomaly']=-ish.score_samples(Xshape)
    feat['local_anomaly']=-lof.negative_outlier_factor_
    for name in ['perceptual_score','raw_anomaly','shape_anomaly','local_anomaly']:
        feat[name+'_percentile']=rank01(feat[name])
    # 'machine' is raw feature isolation forest, selected in advance. Other models are sensitivity checks.
    k=int(round(.1*len(feat)))
    a=set(feat.nlargest(k,'perceptual_score').object_id)
    b=set(feat.nlargest(k,'raw_anomaly').object_id)
    feat['perceptual_top10']=feat.object_id.isin(a)
    feat['statistical_top10']=feat.object_id.isin(b)
    feat['quadrant']=np.select([
        feat.perceptual_top10&feat.statistical_top10,
        ~feat.perceptual_top10&feat.statistical_top10,
        feat.perceptual_top10&~feat.statistical_top10],
        ['shared_anomaly','statistically_hidden','visually_dramatic'],default='shared_background')
    feat['disagreement']=np.abs(feat.perceptual_score_percentile-feat.raw_anomaly_percentile)
    feat['signed_disagreement']=feat.raw_anomaly_percentile-feat.perceptual_score_percentile
    feat.to_csv(OUT/'plasticc_observer_rankings.csv',index=False)
    # Strict brightness ablation: shape+observational features, optionally remove even sampling context.
    shape_top=set(feat.nlargest(k,'shape_anomaly').object_id)
    local_top=set(feat.nlargest(k,'local_anomaly').object_id)
    raw_shape_overlap=len(b&shape_top); raw_local_overlap=len(b&local_top)
    counts=feat.quadrant.value_counts().to_dict()
    rho_raw_shape=float(spearmanr(feat.raw_anomaly,feat.shape_anomaly).statistic)
    rho_per_machine=float(spearmanr(feat.perceptual_score,feat.raw_anomaly).statistic)
    brightness=np.log1p(feat.median_absflux)
    rho_raw_bright=float(spearmanr(feat.raw_anomaly,brightness).statistic)
    rho_shape_bright=float(spearmanr(feat.shape_anomaly,brightness).statistic)
    # top-K attention sets
    budget_data=[]
    for budget in [50,100,200,500,785]:
        p=set(feat.nlargest(budget,'perceptual_score').object_id)
        m=set(feat.nlargest(budget,'raw_anomaly').object_id)
        d=set(feat.nlargest(budget,'disagreement').object_id)
        # Fill overlap gaps so the hybrid uses exactly the same attention budget.
        hybrid=set(feat.nlargest(budget//2,'perceptual_score').object_id) | set(feat.nlargest(budget-budget//2,'raw_anomaly').object_id)
        p_order=feat.sort_values('perceptual_score',ascending=False).object_id.to_numpy()
        m_order=feat.sort_values('raw_anomaly',ascending=False).object_id.to_numpy()
        for obj_a,obj_b in zip(p_order,m_order):
            if len(hybrid)>=budget:break
            hybrid.add(int(obj_a))
            if len(hybrid)>=budget:break
            hybrid.add(int(obj_b))
        for name,selection in [('perceptual',p),('statistical',m),('disagreement',d),('hybrid',hybrid)]:
            sub=feat.loc[feat.object_id.isin(selection)]
            budget_data.append({'budget':budget,'strategy':name,'selected_count':len(sub),'class_count':sub.target.nunique(),'median_disagreement':sub.disagreement.median(),'median_flux':sub.median_absflux.median()})
    pd.DataFrame(budget_data).to_csv(OUT/'plasticc_attention_budget.csv',index=False)
    # 2D manifold embedding: sklearn t-SNE, no 'UMAP' unless genuinely computed.
    # Clip extreme values before nonlinear embedding to avoid domination by a few vast-flux objects.
    Xembed=np.clip(Xraw,-8,8)
    try:
        import umap
        print('Computing UMAP...',flush=True)
        Z=umap.UMAP(n_neighbors=35,min_dist=.16,random_state=SEED).fit_transform(Xembed)
        embedding_type='UMAP'
    except ImportError:
        print('UMAP unavailable: computing real t-SNE instead (not labeling it UMAP).',flush=True)
        Z=TSNE(n_components=2,perplexity=40,init='pca',learning_rate='auto',max_iter=700,random_state=SEED,n_jobs=2).fit_transform(Xembed)
        embedding_type='t-SNE'
    feat['embed_x']=Z[:,0];feat['embed_y']=Z[:,1]
    feat.to_csv(OUT/'plasticc_observer_rankings.csv',index=False)
    # charts
    style={'shared_background':'#BEC5D2','shared_anomaly':'#2B7A78','statistically_hidden':'#5D5FC6','visually_dramatic':'#DF9A32'}
    plt.rcParams.update({'figure.dpi':140,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8,6.5))
    for q in ['shared_background','visually_dramatic','statistically_hidden','shared_anomaly']:
        z=feat[feat.quadrant.eq(q)]
        ax.scatter(z.perceptual_score_percentile,z.raw_anomaly_percentile,s=8,alpha=.42,c=style[q],label=f'{q.replace("_"," ")} (n={len(z):,})',rasterized=True)
    ax.axhline(.9,ls='--',lw=1,color='#555');ax.axvline(.9,ls='--',lw=1,color='#555')
    ax.set(xlabel='Perceptual salience percentile',ylabel='Statistical novelty percentile',title='Same sky, different priorities | PLAsTiCC (N=7,848)');ax.legend(loc='upper left',fontsize=8,frameon=False)
    fig.tight_layout();fig.savefig(FIG/'observer_disagreement_quadrants.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    ax=axes[0]
    for q in ['shared_background','visually_dramatic','statistically_hidden','shared_anomaly']:
        z=feat[feat.quadrant.eq(q)]
        ax.scatter(z.embed_x,z.embed_y,s=6,alpha=.42,c=style[q],rasterized=True,label=q.replace('_',' '))
    ax.set(xlabel=f'{embedding_type} 1',ylabel=f'{embedding_type} 2',title=f'{embedding_type} | anomaly disagreement');ax.legend(fontsize=7,frameon=False,markerscale=2)
    ax=axes[1];sc=ax.scatter(feat.embed_x,feat.embed_y,c=np.log10(1+feat.median_absflux),s=6,alpha=.65,cmap='viridis',rasterized=True)
    fig.colorbar(sc,ax=ax,label='log10(1 + median absolute flux)');ax.set(xlabel=f'{embedding_type} 1',ylabel=f'{embedding_type} 2',title='Brightness scale in feature space')
    fig.tight_layout();fig.savefig(FIG/'observer_embedding.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    axes[0].scatter(feat.raw_anomaly_percentile,feat.shape_anomaly_percentile,c=np.log10(1+feat.median_absflux),s=8,alpha=.5,cmap='viridis',rasterized=True)
    axes[0].plot([0,1],[0,1],'k--',lw=.8);axes[0].set(xlabel='Raw feature novelty percentile',ylabel='Shape-focused novelty percentile',title='Brightness ablation changes rankings')
    axes[1].bar(['Raw-score vs brightness','Shape-score vs brightness'],[rho_raw_bright,rho_shape_bright],color=['#445B83','#2B7A78'])
    axes[1].set_ylim(-1,1);axes[1].axhline(0,color='#444',lw=.8);axes[1].set_ylabel('Spearman correlation');axes[1].set_title('Association with brightness scale')
    for tick in axes[1].get_xticklabels():tick.set_rotation(12)
    fig.tight_layout();fig.savefig(FIG/'observer_brightness_ablation.png',dpi=180);plt.close(fig)
    # Example curves: choose each from disagreement quadrant with n_obs >=80 and percentile > .97 high rank to illustrate, not cherry pick results without showing selection.
    ex=[]
    for cat in ['shared_anomaly','statistically_hidden','visually_dramatic','shared_background']:
        sub=feat[(feat.quadrant==cat)&(feat.n_obs>=80)].copy()
        if cat=='shared_anomaly':sub=sub.sort_values('raw_anomaly',ascending=False)
        elif cat=='statistically_hidden':sub=sub.sort_values('signed_disagreement',ascending=False)
        elif cat=='visually_dramatic':sub=sub.sort_values('signed_disagreement')
        else:sub=sub.sort_values('disagreement')
        if len(sub):ex.append((cat,int(sub.iloc[0].object_id)))
    fig,axes=plt.subplots(2,2,figsize=(13,7.5),sharex=False)
    cm=plt.get_cmap('tab10')
    for ax,(cat,obj) in zip(axes.ravel(),ex):
        g=lc.loc[lc.object_id.eq(obj)]
        for band,h in g.groupby('passband'):
            ax.errorbar(h.mjd,h.flux,yerr=h.flux_err,fmt='.',ms=3,alpha=.65,elinewidth=.6,color=cm(int(band)),label=f'band {band}')
        r=feat.loc[feat.object_id.eq(obj)].iloc[0]
        ax.set(title=f'{cat.replace("_"," ")} | ID {obj} | P {r.perceptual_score_percentile:.2f}, M {r.raw_anomaly_percentile:.2f}',xlabel='MJD',ylabel='Difference flux')
        ax.tick_params(axis='x',rotation=15)
    axes[0,0].legend(ncol=3,fontsize=7,frameon=False)
    fig.suptitle('Representative light curves selected by a pre-defined rank rule',fontsize=13)
    fig.tight_layout();fig.savefig(FIG/'observer_example_lightcurves.png',dpi=180);plt.close(fig)
    results={
        'dataset':'PLAsTiCC training light curves (simulated astrophysical objects)',
        'n_lightcurve_rows':int(len(lc)),'n_objects':int(len(feat)),
        'perceptual_rule':hcols,
        'statistical_primary':'IsolationForest on raw, uncertainty/brightness/morphology/cadence features',
        'secondary_models':['IsolationForest on shape-focused features','LocalOutlierFactor on shape-focused features'],
        'top_fraction':.1,'top_k':k,'quadrants':{k:int(v) for k,v in counts.items()},
        'spearman_perceptual_raw':rho_per_machine,
        'spearman_raw_vs_shape':rho_raw_shape,
        'raw_shape_top10_overlap_count':raw_shape_overlap,
        'raw_shape_top10_overlap_pct_of_k':100*raw_shape_overlap/k,
        'raw_local_top10_overlap_count':raw_local_overlap,
        'raw_brightness_spearman':rho_raw_bright,
        'shape_brightness_spearman':rho_shape_bright,
        'embedding':embedding_type,
        'example_objects':dict(ex),
        'class_counts':{str(k):int(v) for k,v in feat.target.value_counts().items()},
        'elapsed_seconds':round(time.time()-st,1),
        'caveats':['Human-inspired observer is not empirical human behavior','PLAsTiCC is simulated; labels not used in fitting','Brightness ablation also changes representation dimensionality and mix of features','High anomaly score is not evidence of a new astrophysical class']}
    (OUT/'observer_results.json').write_text(json.dumps(results,indent=2))
    print('RESULTS:',json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()