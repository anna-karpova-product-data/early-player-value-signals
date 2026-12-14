"""Evaluate separately fitted landmark models without using future features."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from simulate import simulate


def columns(minute: str) -> list[str]:
    if minute not in ("onboarding", "pvp"): raise ValueError("Supported landmarks: onboarding or pvp")
    return ['actions_onboarding', 'tutorial_success_onboarding'] if minute == 'onboarding' else ['actions_onboarding', 'tutorial_success_onboarding', 'actions_pvp', 'win_pvp']


def at_k(y: np.ndarray, scores: np.ndarray, fraction: float = .2) -> float:
    if len(y) == 0 or len(y) != len(scores) or not 0 < fraction <= 1: raise ValueError('Invalid inputs')
    k=max(1,int(np.ceil(len(y)*fraction)))
    return float(y[np.argsort(-scores,kind='stable')[:k]].mean())


def bootstrap(y: np.ndarray, scores: np.ndarray, seed: int = 5, repeats: int = 500) -> dict:
    """Player bootstrap intervals, conditional on a fixed trained model and test cohort."""
    rng=np.random.default_rng(seed); ap=[]; precision=[]
    for _ in range(repeats):
        ids=rng.integers(0,len(y),size=len(y)); yy=y[ids]; ss=scores[ids]
        if len(np.unique(yy))<2: continue
        ap.append(average_precision_score(yy,ss));precision.append(at_k(yy,ss))
    if not ap: raise ValueError('Bootstrap requires both outcome classes')
    return {'ap_95_ci':[round(float(x),4) for x in np.quantile(ap,[.025,.975])],
            'precision_at_20pct_95_ci':[round(float(x),4) for x in np.quantile(precision,[.025,.975])], 'valid_resamples':len(ap)}


def run(df: pd.DataFrame, landmark: str) -> dict:
    names=columns(landmark)
    required=set(names+['player_id','join_day',f'reached_{landmark}','returned_d1_d7','first_purchase_d1_d7'])
    if not required.issubset(df.columns) or df.player_id.duplicated().any(): raise ValueError('Invalid schema or duplicate player')
    if not df[['returned_d1_d7','first_purchase_d1_d7']].isin([0,1]).all().all(): raise ValueError('Outcomes must be observed binary values')
    cohort=df[df[f'reached_{landmark}']==1].copy()
    train=cohort[cohort.join_day<60]; val=cohort[(cohort.join_day>=60)&(cohort.join_day<90)]; test=cohort[cohort.join_day>=90]
    if min(len(train),len(val),len(test))<50: raise ValueError('Insufficient cohort')
    predictions={}; results={}
    for name,target in [('churn',1-cohort.returned_d1_d7),('first_payer',cohort.first_purchase_d1_d7)]:
        ytr=target.loc[train.index]; yv=target.loc[val.index]; yt=target.loc[test.index].to_numpy()
        if min(ytr.nunique(),yv.nunique(),len(np.unique(yt)))<2: raise ValueError('Both classes required')
        candidates=[]
        for c in (.1,1.,10.):
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000,random_state=31))
            model.fit(train[names],ytr)
            candidates.append((average_precision_score(yv,model.predict_proba(val[names])[:,1]),c,model))
        best,c,model=max(candidates,key=lambda x:x[0]); scores=model.predict_proba(test[names])[:,1]
        predictions[name]=scores
        bins=pd.cut(scores,bins=[0,.05,.1,.2,.4,.6,.8,1.00001],include_lowest=True)
        cal=[]
        for b in bins.categories:
            mask=np.asarray(bins==b)
            if mask.any():cal.append({'bin':str(b),'n':int(mask.sum()),'predicted':round(float(scores[mask].mean()),4),'observed':round(float(yt[mask].mean()),4)})
        results[name]={'train_n':len(train),'validation_n':len(val),'test_n':len(test),'chosen_C':c,'validation_ap':round(float(best),4),
            'test_prevalence':round(float(yt.mean()),4),'baseline_ap':round(float(yt.mean()),4),
            'ap':round(float(average_precision_score(yt,scores)),4),'roc_auc':round(float(roc_auc_score(yt,scores)),4),
            'brier':round(float(brier_score_loss(yt,scores)),4),'precision_at_20pct':round(at_k(yt,scores),4),
            'bootstrap':bootstrap(yt,scores),'calibration':cal}
    # Training medians provide fixed thresholds; calculate independently on training, without test labels.
    thresholds={}
    for name,target in [('churn',1-cohort.returned_d1_d7),('first_payer',cohort.first_purchase_d1_d7)]:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=results[name]['chosen_C'],max_iter=1000,random_state=31))
        model.fit(train[names],target.loc[train.index]);thresholds[name]=float(np.median(model.predict_proba(train[names])[:,1]))
    matrix=[]
    for high_churn in (False,True):
        for high_pay in (False,True):
            mask=(predictions['churn']>=thresholds['churn'])==high_churn
            mask &= (predictions['first_payer']>=thresholds['first_payer'])==high_pay
            matrix.append({'high_churn_score':high_churn,'high_payment_score':high_pay,'players':int(mask.sum()),
                'observed_churn_rate':round(float((1-test.returned_d1_d7.to_numpy()[mask]).mean()),4) if mask.any() else None,
                'observed_first_payer_rate':round(float(test.first_purchase_d1_d7.to_numpy()[mask].mean()),4) if mask.any() else None})
    return {'landmark':landmark,'train_n':len(train),'validation_n':len(val),'test_n':len(test),'outcomes':results,'matrix':matrix}


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=31);parser.add_argument('--players',type=int,default=12000);parser.add_argument('--output',default='results/metrics.json');args=parser.parse_args()
    df=simulate(args.players,args.seed)
    stages=[{'stage': stage, 'players_reached':int(df[f'reached_{stage}'].sum()), 'fraction_reached':round(float(df[f'reached_{stage}'].mean()),4),
             'return_rate_among_reached':round(float(df.loc[df[f'reached_{stage}']==1,'returned_d1_d7'].mean()),4)} for stage in ('onboarding','pvp')]
    result={'seed':args.seed,'players':args.players,'stages':stages,'landmarks':[run(df,'onboarding'),run(df,'pvp')]}
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
