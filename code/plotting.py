"""Generate publication-sized charts from saved results, not hand-entered scores."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from modeling import LABELS

COLORS={'no_pagevalues':'#235b7f','with_pagevalues':'#c97828','conservative':'#477857'}
NAMES={'no_pagevalues':'Without PageValues','with_pagevalues':'With PageValues','conservative':'Conservative'}

def make_figures(root, output, d, plan, scores, probabilities):
    directory=output/'figures';directory.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    def save(fig,name):
        fig.tight_layout();fig.savefig(directory/name,bbox_inches='tight');plt.close(fig)
    monthly=pd.read_csv(output/'monthly_summary.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,3.1))
    ax[0].bar(monthly.Month,monthly.n,color=['#235b7f' if m<11 else '#c97828' if m==11 else '#477857' for m in monthly.month_number]);ax[0].set(title='Sessions by month',ylabel='Number of sessions')
    ax[1].plot(monthly.Month,100*monthly.purchase_rate,'o-',color='#235b7f');ax[1].set(title='Purchase rate changes over time',ylabel='Purchase rate (%)',ylim=(0,30))
    save(fig,'01_monthly_patterns.png')
    dev=d[d.month_number<=10]
    fig,ax=plt.subplots(1,2,figsize=(10,3.2))
    for v,color,label in [(False,'#235b7f','No purchase'),(True,'#c97828','Purchase')]:
        values=np.log1p(dev.loc[dev.Revenue==v,'ProductRelated_Duration'])
        ax[0].hist(values,bins=np.linspace(0,12,31),density=True,histtype='step',linewidth=1.8,color=color,label=label)
    ax[0].set(title='Product-page browsing duration',xlabel='log(1 + total seconds)',ylabel='Density');ax[0].legend(fontsize=8)
    pv=pd.read_csv(output/'pagevalues_summary.csv')
    ax[1].bar(pv.value_group,100*pv.purchase_rate,color=['#c97828','#235b7f']);ax[1].set(title='PageValues and purchase outcome',ylabel='Purchase rate (%)',ylim=(0,60))
    for i,row in pv.iterrows():ax[1].text(i,100*row.purchase_rate+1,f'n={row.n:,}',ha='center',fontsize=8)
    save(fig,'02_behavior_patterns.png')
    cv=pd.read_csv(output/'rolling_validation.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,3.1))
    for axis,fs in zip(ax,['no_pagevalues','with_pagevalues']):
        for family,col in [('logistic','#235b7f'),('forest','#c97828'),('boosting','#477857')]:
            spec=next(s for s in plan['specifications'] if s['feature_set']==fs and s['model']==family)
            subset=cv[(cv.feature_set==fs)&(cv.model==family)&(cv.setting==spec['setting'])]
            axis.plot(range(3),subset.ap,'o-',label=LABELS[family],color=col)
        prevalence=cv.drop_duplicates('fold').validation_prevalence
        axis.plot(range(3),prevalence,'--',color='gray',label='Prevalence baseline')
        axis.set_xticks(range(3),['Jun–Jul','Aug–Sep','Oct']);axis.set(title=NAMES[fs],ylabel='Average precision',ylim=(0,1),xlabel='Validation months')
    ax[1].legend(fontsize=7);save(fig,'03_rolling_validation.png')
    fig,ax=plt.subplots(figsize=(8.5,3.2));x=np.arange(3)
    for j,fs in enumerate(COLORS):
        vals=[float(scores[(scores.feature_set==fs)&(scores.model==family)].ap.iloc[0]) for family in LABELS]
        ax.bar(x+(j-1)*.23,vals,.23,label=NAMES[fs],color=COLORS[fs])
    baseline=float(scores[scores.model=='baseline'].ap.iloc[0]);ax.axhline(baseline,color='gray',ls='--',label='December prevalence')
    ax.set_xticks(x,list(LABELS.values()));ax.set(ylabel='December average precision',ylim=(0,1),title='Final December comparison');ax.legend(fontsize=8,ncol=2)
    save(fig,'04_december_comparison.png')
    test=d[d.month_number==12];y=test.Revenue.to_numpy(dtype=int);family=plan['primary_family'];main=plan['primary_experiment']
    fig,ax=plt.subplots(1,2,figsize=(10,3.4))
    for fs in COLORS:
        key=fs+'__'+family;pr,re,_=precision_recall_curve(y,probabilities[key]);ax[0].plot(re,pr,label=NAMES[fs],color=COLORS[fs])
    ax[0].axhline(y.mean(),ls='--',color='gray');ax[0].set(title=f'December precision–recall ({family})',xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1));ax[0].legend(fontsize=7)
    row=scores[scores.experiment_id==main].iloc[0];cm=np.array([[row.tn,row.fp],[row.fn,row.tp]],dtype=int)
    ax[1].imshow(cm,cmap='Blues');ax[1].set(title='Primary model confusion matrix',xlabel='Predicted outcome',ylabel='Actual outcome',xticks=[0,1],yticks=[0,1],xticklabels=['No purchase','Purchase'],yticklabels=['No purchase','Purchase'])
    for i in range(2):
        for j in range(2):ax[1].text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=13)
    save(fig,'05_errors_and_pr.png')
    imp=pd.read_csv(output/'validation_importance.csv').head(8).iloc[::-1]
    fig,ax=plt.subplots(figsize=(8,3.3));ax.barh(imp.feature,imp.ap_drop_mean,xerr=imp.ap_drop_sd,color='#235b7f',capsize=2);ax.axvline(0,color='gray',lw=1)
    ax.set(title='Primary-model permutation importance on November',xlabel='Decrease in average precision (mean ± SD of 5 shuffles)');save(fig,'06_validation_importance.png')
