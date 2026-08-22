#!/usr/bin/env python3
import argparse,json
from collections import Counter
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--annotations',required=True);p.add_argument('--qa',required=True);p.add_argument('--output',default='assets/figures');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(a.annotations);qa=json.load(open(a.qa,encoding='utf-8'));cats=Counter(c for v in qa.values() for c in v.get('categories',[]))
def bar(data,title,path,h=False):
 fig,ax=plt.subplots(figsize=(9,4.8));labs=list(data);vals=list(data.values());
 if h:ax.barh(labs,vals);ax.invert_yaxis();ax.set_xlabel('Count')
 else:ax.bar(labs,vals);ax.tick_params(axis='x',rotation=35);ax.set_ylabel('Count')
 ax.set_title(title,loc='left',fontweight='bold');ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)
bar({str(k):int(v) for k,v in df.cols.value_counts().sort_index().items()},'Table width distribution',out/'column_distribution.png')
bar(dict(sorted(cats.items(),key=lambda x:x[1],reverse=True)),'TableVQA category distribution',out/'qa_categories.png',True)
bar({'0 spans':int((df.spanning_cells==0).sum()),'1 span':int((df.spanning_cells==1).sum()),'2–3 spans':int(((df.spanning_cells>=2)&(df.spanning_cells<=3)).sum()),'4+ spans':int((df.spanning_cells>=4).sum())},'Merged-cell complexity',out/'spanning_cells.png')
