#!/usr/bin/env python3
"""Create the publication-ready DenTab folder with table_XXXX.png filenames.

This script is intentionally the only place that needs access to the private/original filenames.
It converts images to PNG (it never merely changes the suffix), rewrites annotation filenames,
and rewrites QA JSON keys.
"""
import argparse,json
from pathlib import Path
import pandas as pd
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--annotations',required=True);p.add_argument('--qa',required=True);p.add_argument('--images',required=True);p.add_argument('--output',required=True);p.add_argument('--mapping-output',required=True)
a=p.parse_args();out=Path(a.output);(out/'images').mkdir(parents=True,exist_ok=True)
df=pd.read_csv(a.annotations);df['_o']=df['set_name'].map({'train':0,'test':1}).fillna(9);df=df.sort_values(['_o','filename'],kind='stable').reset_index(drop=True);df['release_filename']=[f'table_{i:04d}.png' for i in range(1,len(df)+1)];mapping=dict(zip(df.filename,df.release_filename))
Path(a.mapping_output).parent.mkdir(parents=True,exist_ok=True);df[['filename','release_filename','set_name']].rename(columns={'filename':'original_filename'}).to_csv(a.mapping_output,index=False)
for old,new in mapping.items():
 src=Path(a.images)/old
 if not src.exists(): raise FileNotFoundError(src)
 with Image.open(src) as im: im.convert('RGB').save(out/'images'/new,format='PNG',optimize=True)
pub=df.drop(columns=['_o','filename']).rename(columns={'release_filename':'filename'});pub=pub[['filename','html','height','width','rows','cols','spanning_cells','set_name']];pub.to_csv(out/'annotations.csv',index=False);pub[pub.set_name=='train'].to_csv(out/'train.csv',index=False);pub[pub.set_name=='test'].to_csv(out/'test.csv',index=False)
qa=json.load(open(a.qa,encoding='utf-8'));public={mapping[k]:v for k,v in qa.items()};json.dump(public,open(out/'qa_labels.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
print(f'Prepared {len(pub)} images and {sum(len(v.get("questions",[])) for v in public.values())} QA pairs in {out}')
