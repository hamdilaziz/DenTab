from __future__ import annotations
import re
from bs4 import BeautifulSoup

ALLOWED_TAGS={'table','thead','tbody','tr','td'}
ALLOWED_ATTRS={'rowspan','colspan'}
TABLE_RE=re.compile(r'(?is)<table(?:\s[^>]*)?>.*?</table>')

def extract_table_html(text):
    m=TABLE_RE.search(str(text or ''))
    return m.group(0).strip() if m else '<table></table>'

def sanitize_table_html(text):
    raw=extract_table_html(text)
    soup=BeautifulSoup(raw,'lxml')
    table=soup.find('table')
    if table is None: return '<table></table>'
    for tag in list(table.find_all(True)):
        if tag.name=='th': tag.name='td'
        elif tag.name not in ALLOWED_TAGS: tag.unwrap()
    for tag in [table,*table.find_all(True)]:
        if tag.name=='td':
            tag.attrs={k:str(v) for k,v in tag.attrs.items() if k in ALLOWED_ATTRS and str(v).isdigit() and int(v)>0 and int(v)!=1}
        else: tag.attrs={}
    return str(table).replace('\n', '').strip()

def _cell_span(cell, key):
    try: return max(1,int(cell.get(key,1)))
    except Exception: return 1

def validate_table_html(table_html, require_sections=True):
    issues=[]; soup=BeautifulSoup(str(table_html or ''),'lxml'); tables=soup.find_all('table')
    if len(tables)!=1: return False,[f'expected exactly one table, found {len(tables)}']
    table=tables[0]
    for tag in [table,*table.find_all(True)]:
        if tag.name not in ALLOWED_TAGS: issues.append(f'forbidden tag <{tag.name}>')
        if tag.name=='td':
            for k,v in tag.attrs.items():
                if k not in ALLOWED_ATTRS: issues.append(f'forbidden attribute {k}')
                try:
                    if int(v)<=0: issues.append(f'invalid {k}={v}')
                except Exception: issues.append(f'invalid {k}={v}')
        elif tag.attrs: issues.append(f'attributes on <{tag.name}> are forbidden')
    thead=table.find('thead',recursive=False); tbody=table.find('tbody',recursive=False)
    if require_sections and (thead is None or tbody is None): issues.append('missing thead/tbody')
    rows=[]
    for sec in [x for x in (thead,tbody) if x is not None]: rows += sec.find_all('tr',recursive=False)
    active={}; widths=[]
    for r,row in enumerate(rows):
        occupied=set(c for c,end in active.items() if end>=r)
        c=0
        for td in row.find_all('td',recursive=False):
            while c in occupied: c+=1
            rs=_cell_span(td,'rowspan'); cs=_cell_span(td,'colspan')
            for j in range(cs):
                if c+j in occupied: issues.append(f'overlap row {r+1}, col {c+j+1}')
                if rs>1: active[c+j]=r+rs-1
            c+=cs
        width=max([c]+[x+1 for x in occupied]) if occupied else c
        widths.append(width)
    if widths and len(set(widths))!=1: issues.append(f'non-rectangular grid widths={widths}')
    return len(issues)==0, list(dict.fromkeys(issues))
