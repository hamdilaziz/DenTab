from dentab.router.core import exec_ops,parse_number

def test_sum_and_diff():
    t={'headers':['x','y'],'rows':[['1,50','0,50'],['2,50','1,00']],'roles':['data','data']}
    ans,_=exec_ops(t,[{'op':'SUM','col':'x'}]); assert ans=='4,00'
    ans,_=exec_ops(t,[{'op':'DIFF','a':{'op':'SUM','col':'x'},'b':{'op':'SUM','col':'y'}}]); assert parse_number(ans)==parse_number('2,50')

def test_lookup_and_kth():
    t={'headers':['id','v'],'rows':[['a','10'],['b','20']],'roles':['data','data']}
    ans,_=exec_ops(t,[{'op':'LOOKUP','key_col':'id','key_value':'b','target_col':'v'}]); assert ans=='20'
    ans,_=exec_ops(t,[{'op':'KTH_ROW','k':2,'target_col':'v'}]); assert ans=='20'
