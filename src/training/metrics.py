import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, r2_score, mean_absolute_error, mean_squared_error
def regression_metrics(y, p):
    result={}
    for i,name in enumerate(("mass","calories","protein","fat","carb")):
        result[f"{name}_mae"]=mean_absolute_error(y[:,i],p[:,i]); result[f"{name}_rmse"]=mean_squared_error(y[:,i],p[:,i])**.5; result[f"{name}_r2"]=r2_score(y[:,i],p[:,i]) if len(y)>1 else 0.
    valid=y[:,1]>0
    result["calories_mape_pct"]=100*np.mean(np.abs((y[valid,1]-p[valid,1])/y[valid,1])) if valid.any() else np.nan
    return result
def multilabel_metrics(y,p,threshold=.5):
    q=(p>=threshold).astype(int)
    supported=y.sum(axis=0)>0
    return {"micro_f1":f1_score(y,q,average="micro",zero_division=0),"macro_f1":f1_score(y,q,average="macro",zero_division=0),"precision":precision_score(y,q,average="micro",zero_division=0),"recall":recall_score(y,q,average="micro",zero_division=0),"map":average_precision_score(y[:,supported],p[:,supported],average="macro") if supported.any() else np.nan}
