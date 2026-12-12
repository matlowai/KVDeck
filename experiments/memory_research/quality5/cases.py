"""Hidden oracles. Only the parent knows expected results."""
from fractions import Fraction
from itertools import combinations
from random import Random
from questions import TASKS
import json

def allocate(amount,w):
    q=[Fraction(abs(amount)*x,sum(w)) for x in w]
    given=[int(v) for v in q]
    while sum(given)<abs(amount):
        i=max(range(len(w)),key=lambda i:q[i]-given[i])
        given[i]+=1
    return [(-a if amount<0 else a) for a in given]

def edits(text,ed):
    span={};slots=[[] for _ in range(len(text)+1)]
    for i,(a,b,old,new) in enumerate(ed):
        if not 0<=a<=b<=len(text) or text[a:b]!=old:return None
        if a==b:slots[a].append(new)
        for j in range(a,b):
            if j in span:return None
            span[j]=i
    out=[]
    for i,x in enumerate(slots):
        if x and i in span and span.get(i-1)==span[i]:return None
        out.extend(x)
        if i not in span:out.append(text[i:i+1])
        elif i==ed[span[i]][0]:out.append(ed[span[i]][3])
    return ''.join(out)

def waves(n,edges,failed,cap):
    pending=set(range(n))-set(failed)
    done=set();batches=[]
    while pending:
        eligible=pending-{b for a,b in edges if a not in done}
        if not eligible:break
        b=sorted(eligible)[:cap]
        pending.difference_update(b);done.update(b);batches.append(b)
    return [batches,sorted(pending)]

def journey(n,legs,start,goal,time):
    # Enumerate all simple paths. A revisit only adds hops when waiting is free.
    def paths(u,t,ids,seen):
        if u==goal:
            yield (t,len(ids),ids)
            return
        for i,(a,b,x,y) in enumerate(legs):
            if u==a and b not in seen and x>=t:
                yield from paths(b,y,ids+[i],seen|{b})
    best=min(paths(start,time,[],{start}),default=None)
    return best[2] if best else None

def jobs(tasks,budget):
    best=(0,0,0,[])
    for size in range(1,len(tasks)+1):
        for group in combinations(range(len(tasks)),size):
            seq=sorted(group,key=lambda i:tasks[i][0])
            if any(tasks[i][1]>tasks[j][0] for i,j in zip(seq,seq[1:])):continue
            cost=sum(tasks[i][2] for i in seq)
            if cost<=budget:
                best=min(best,(-sum(tasks[i][3] for i in seq),cost,size,seq))
    return best[-1]

def build():
    r=Random(612121)
    I=r.randint
    d={k:[] for k in TASKS}
    def add(k,args,expected=...):
        y=globals()[k](*args)
        if expected is not ...: assert y==expected,(k,args,y,expected)
        d[k].append([args,y])
    add('allocate',[2,[1,1,1,0]],[1,1,0,0])
    add('allocate',[-1,[10**30-1,10**30]],[0,-1])
    add('allocate',[10**30,[0,1,0]],[0,10**30,0])
    add('allocate',[0,[1]],[0])
    add('edits',['a🚀b',[[0,2,'a🚀','x'],[2,2,'','1'],[2,3,'b','y'],[2,2,'','2']]],'x12y')
    add('edits',['ab',[[0,2,'ab','x'],[1,1,'','+']]],None)
    add('edits',['ab',[[0,1,'a',''],[0,0,'','A'],[0,0,'','B']]],'ABb')
    add('edits',['abc',[[2,3,'c','!'],[0,1,'z','']]],None)
    add('edits',['',[[0,0,'','x']]],'x')
    add('waves',[5,[[1,2],[2,1],[2,0],[4,4]],[],5],[[[3]],[0,1,2,4]])
    add('waves',[5,[[0,1],[0,1],[0,2],[1,2]],[],2],[[[0,3],[1,4],[2]],[]])
    add('waves',[0,[],[],1],[[],[]])
    add('journey',[4,[[0,1,1,2],[1,2,2,4],[0,2,3,6],[2,3,6,8]],0,3,0],[2,3])
    add('journey',[3,[[0,1,1,5],[0,1,1,4],[1,2,6,7]],0,2,0],[0,2])
    add('journey',[2,[],0,0,0],[])
    add('journey',[3,[],0,1,2],None)
    add('jobs',[[[1,3,0,5],[0,1,0,3],[0,3,1,8]],1],[1,0])
    add('jobs',[[[2,4,0,0],[1,2,0,-1]],0],[])
    add('jobs',[[[1,3,1,2],[1,3,1,2]],2],[0])
    for _ in range(120):
        w=[r.choice([0,1,I(1,20),10**30-I(0,25)]) for i in range(I(1,12))]
        if not sum(w):w[0]=1
        add('allocate',[r.choice([I(-99,99),I(-10**30,10**30)]),w])
        s=''.join(r.choice('a0 β水🚀') for i in range(I(0,13)))
        e=[]
        for i in range(I(0,7)):
            a=I(0,len(s)); b=I(a,len(s)) if I(0,1) else a
            e.append([a,b,s[a:b],r.choice(['','!','ab','Δ'])])
        if I(1,6)==1:e.append(r.choice([[-1,0,'',''],[1,0,'',''],[0,len(s)+1,s,'']]))
        add('edits',[s,e])
        n=I(2,15)
        es=[[I(0,n-1),I(0,n-1)] for i in range(I(0,2*n))]
        if I(0,1):es=[[min(a,b),max(a,b)] for a,b in es if a!=b]
        add('waves',[n,es+es[:2],r.sample(range(n),I(0,2)),I(1,4)])
        n=I(2,6)
        legs=[]
        for i in range(I(4,19)):
            a=I(0,10);legs.append([I(0,n-1),I(0,n-1),a,a+I(1,5)])
        add('journey',[n,legs,0,n-1,I(0,3)])
        tasks=[]
        for i in range(I(3,10)):
            x=I(0,9);tasks.append([x,x+I(1,5),I(0,5),I(-2,8)])
        add('jobs',[tasks,I(0,10)])
    # Scale controls with simple independent analytical solutions.
    d['jobs'].append([[[[i,i+1,1,i+1] for i in range(80)],60],list(range(20,80))])
    d['journey'].append([[31,[[i,i+1,i,i+1] for i in range(30) for _ in range(10)],0,30,0],list(range(0,300,10))])
    return d

if __name__=='__main__':
    d=build()
    for k in d:
        assert any(y not in (None,[],0) for x,y in d[k])
        print(k,len(d[k]))
    with open('receipts/fixture.json','x') as f:json.dump(d,f,ensure_ascii=False)
