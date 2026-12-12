import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import *

# 1. Synthetic dataset (simulated, not real student records)
rng = np.random.default_rng(42); n = 1000
eng, fin = rng.normal(size=n), rng.normal(size=n)
z = lambda s: rng.normal(0, s, n)
df = pd.DataFrame({
 "attendance": np.clip(78+10*eng+z(6),30,100),
 "cgpa": np.clip(7.2+0.8*eng+z(0.5),4,10),
 "internal_marks": np.clip(68+11*eng+z(7),20,100),
 "study_hours": np.clip(15+4*eng+z(3),0,35),
 "lms_logins": np.clip(20+6*eng+z(4),0,45),
 "backlogs": np.clip(np.round(1.2-1.1*eng+z(0.8)),0,8),
 "fee_delay_days": np.clip(15+12*fin+z(6),0,90),
 "family_income_lakh": np.clip(6-1.8*fin+z(1),1,15),
 "part_time_hours": np.clip(8+4*fin+z(3),0,30),
 "distance_km": np.clip(rng.normal(15,8,n),1,45),
 "age": rng.integers(17,23,n)}).round(2)
p = 1/(1+np.exp(-(-2.3-2.0*eng+1.1*fin+0.02*(df.distance_km-15))))
df["dropout"] = rng.binomial(1,p)
for c in ["attendance","cgpa","study_hours","family_income_lakh"]:
    df.loc[rng.choice(n,30,replace=False),c] = np.nan
df.to_csv("student_dropout.csv",index=False)

# 2. Preprocessing
X, y = df.drop(columns="dropout"), df.dropout
print("shape",df.shape,"rate",y.mean(),"missing",int(X.isna().sum().sum()),"dups",df.duplicated().sum())
q1,q3 = X.quantile(.25), X.quantile(.75); iqr=q3-q1
out=((X<q1-1.5*iqr)|(X>q3+1.5*iqr)).sum(); print("outliers\n",out)
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
prep = make_pipeline(SimpleImputer(strategy="median"),StandardScaler())
Atr, Ate = prep.fit_transform(Xtr), prep.transform(Xte)

# 3. Statistics
rows=[]
for c in X:
    a,b=df[df.dropout==0][c].dropna(),df[df.dropout==1][c].dropna()
    rows.append((c,a.mean(),b.mean(),stats.ttest_ind(a,b,equal_var=False).pvalue))
pd.DataFrame(rows,columns=["f","stay","drop","p"]).to_csv("stats.csv",index=False)
print(X.describe().T.round(2)); print(pd.DataFrame(rows))

# 4. PCA
full=PCA().fit(Atr); cum=np.cumsum(full.explained_variance_ratio_)
k=int(np.argmax(cum>=.80))+1; print("eig",full.explained_variance_.round(2),"\nvar",full.explained_variance_ratio_.round(3),"\ncum",cum.round(3),"k",k)
pca=PCA(n_components=k).fit(Atr); Ptr,Pte=pca.transform(Atr),pca.transform(Ate)
load=pd.DataFrame(pca.components_.T,index=X.columns,columns=[f"PC{i+1}" for i in range(k)])
print(load.round(2))

# 5. Models
res={}
for name,a,b in [("All 11 features",Atr,Ate),(f"{k} principal components",Ptr,Pte)]:
    m=LogisticRegression(class_weight="balanced").fit(a,ytr); pr=m.predict(b); s=m.predict_proba(b)[:,1]
    cv=cross_val_score(make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),*([PCA(k)] if "princ" in name else []),LogisticRegression(class_weight="balanced")),X,y,cv=5,scoring="roc_auc")
    res[name]=(accuracy_score(yte,pr),precision_score(yte,pr),recall_score(yte,pr),f1_score(yte,pr),roc_auc_score(yte,s),cv.mean())
    print(name,np.round(res[name],3),cv.std(),confusion_matrix(yte,pr))
prob=s
risk=pd.cut(prob,[0,.4,.7,1],labels=["Low","Medium","High"],include_lowest=True)
print("tiers",pd.DataFrame({"r":risk,"y":yte.values}).groupby("r",observed=False).y.agg(["count","mean"]))
print("baseline",1-yte.mean())

# 6. Plots and dashboard
fig,ax=plt.subplots(1,3,figsize=(10,3))
for a,c in zip(ax,["attendance","cgpa","backlogs"]):
    a.boxplot([df[df.dropout==i][c].dropna() for i in (0,1)]); a.set_xticklabels(["Stayed","Dropped"]); a.set_title(c)
plt.tight_layout(); plt.savefig("eda.png",dpi=170); plt.close()
plt.figure(figsize=(6,5)); C=X.corr(); plt.imshow(C,cmap="coolwarm",vmin=-1,vmax=1); plt.colorbar()
plt.xticks(range(11),C.columns,rotation=90); plt.yticks(range(11),C.columns); plt.title("Correlation heatmap"); plt.tight_layout(); plt.savefig("corr.png",dpi=170); plt.close()
fig,ax=plt.subplots(2,2,figsize=(10,7.5))
ax[0,0].bar(range(1,12),full.explained_variance_ratio_); ax[0,0].plot(range(1,12),cum,"o-",color="red"); ax[0,0].axhline(.8,ls="--",color="grey"); ax[0,0].set_title("Explained variance (scree)")
ax[0,1].scatter(Pte[:,0],Pte[:,1],c=yte,cmap="coolwarm",s=14); ax[0,1].set_title("Test students: PC1 vs PC2 (red = dropout)")
ax[1,0].bar(["Low","Medium","High"],risk.value_counts().reindex(["Low","Medium","High"]),color=["green","orange","red"]); ax[1,0].set_title("Risk tiers (test set)")
fpr,tpr,_=roc_curve(yte,prob); ax[1,1].plot(fpr,tpr); ax[1,1].plot([0,1],[0,1],"--"); ax[1,1].set_title(f"ROC curve, AUC = {roc_auc_score(yte,prob):.3f}")
plt.tight_layout(); plt.savefig("dash.png",dpi=170)
