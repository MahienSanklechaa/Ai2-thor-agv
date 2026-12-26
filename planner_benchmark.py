# Run from the main folder of the Ai2-thor-agv repo: python3 planner_benchmark.py
# Times path repair on random grid maps and checks every path cost against Dijkstra.
import re,time,random,heapq,numpy as np
src=open('subtask-2/sub-2-DstarLite.py').read()
ns={'np':np,'heapq':heapq}; exec(src[src.index('class DStarLite'):src.index('def nearest_node_id')],ns)   # the planner class from the script
P,build=ns['DStarLite'],ns['build_reachable_graph']
def dijkstra(nodes,nb,blocked,s,t):
    D={t:0.};q=[(0.,t)]
    while q:
        d,u=heapq.heappop(q)
        if d>D[u]: continue
        for v in nb[u]:
            if (u,v) in blocked: continue
            n=d+float(np.linalg.norm(nodes[u]-nodes[v]))
            if n<D.get(v,1e18)-1e-12: D[v]=n; heapq.heappush(q,(n,v))
    return D.get(s,1e18)
rep=[];full=[];bad=0;N=[]
for seed in range(100):
    r=random.Random(seed); W=20
    pos=[{'x':.25*i,'z':.25*j} for i in range(W) for j in range(W)]
    boxes=[(r.randrange(W),r.randrange(W),r.randint(2,5),r.randint(2,5)) for _ in range(5)]   # furniture
    pos=[p for p in pos if not any(a<=p['x']/.25<a+w and b<=p['z']/.25<b+h for a,b,w,h in boxes)]
    nodes,nb=build(pos,.25); N.append(len(nodes))
    for _ in range(50):
        s,t=r.sample(range(len(nodes)),2)
        d=dijkstra(nodes,nb,set(),s,t)
        if 3<d<1e17: break
    else: continue
    pl=P(nodes,nb,s,t); pl.compute_shortest_path(); blocked=set(); hits=0
    for step in range(200):
        n=pl.next_step_from_start()
        if n is None or pl.start==t: break
        if r.random()<.25 and hits<5:
            u=pl.start; hits+=1; blocked|={(u,n),(n,u)}
            a=time.perf_counter(); pl.block_edge(u,n); pl.compute_shortest_path(); rep.append(time.perf_counter()-a)
            f=P(nodes,nb,u,t)
            for (x,y) in blocked: f.cost_override[(x,y)]=f.INF
            a=time.perf_counter(); f.compute_shortest_path(); full.append(time.perf_counter()-a)
            true=dijkstra(nodes,nb,blocked,u,t); g=pl.g[u]
            bad+= not (abs(g-true)<1e-6 or (g>1e17 and true>1e17))
        else:
            pl.set_start(n); pl.compute_shortest_path()
rep=np.array(rep)*1e3; full=np.array(full)*1e3
print('nodes median',np.median(N),'min',min(N),'max',max(N),'| repairs',len(rep),'| wrong path costs',bad)
print('repair ms median %.2f mean %.2f p95 %.2f max %.2f'%(np.median(rep),rep.mean(),np.percentile(rep,95),rep.max())); print('from scratch ms median %.2f mean %.2f p95 %.2f'%(np.median(full),full.mean(),np.percentile(full,95)))
