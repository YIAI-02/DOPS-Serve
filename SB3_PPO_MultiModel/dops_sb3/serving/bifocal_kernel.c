/* Qwen3 TP4 分片调度。一个进程只处理一条轨迹，时间单位为微秒。 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t I;
typedef uint64_t U;
enum { LN, Q, K, V, QK, SM, SV, O, ADD, LN2, W3, W1, SWIGLU, W2, HEAD,
       KW, VW, AR_O, AR_F };
enum { PP=4, HOST=8, MAXN=7400, MAXW=7700, NC=27, MAXH=6, BLOCK=16, ROW=512 };
enum { WEIGHT, COPY_K, COPY_V, ACT, SCORE, REDUCE };
typedef struct { int rid, tok, h; } Row;
typedef struct { int idx,n,dec,tok,out,finished; Row rows[16]; } Step;
typedef struct { Step step; int micro; } PipelineStep;
int pipeline_step_bytes(void) { return sizeof(PipelineStep); }
typedef struct { double us[2][NC],read[NC],write[NC],norm[2][2],first_score[2],ws[2][4]; } Cost;
typedef struct { int op,col,layer,shard,weight,np,pred[4],ns,succ[12]; } Node;
typedef struct {
    double total,prefill,decode,first,finish;
    I bytes[6],peak[8],evict,wt_evict,miss,forwards,scores,commits,choices[2][19][2],pipeline;
} Result;
typedef struct {
    double done, available, tx, rx;
} Device;
static Result *R;
static Device dev[9];
static int group,stage;
static double wave_start,stage_free[PP],link_free[PP-1];
/* 在线回放由外部队列给出可提交时间，仍使用原版试排、提交和打分。 */
static double submitted_us, starts[PP], compute_us[PP][2];
static const uint8_t *fixed_sides;
void enqueue_at(double at, const uint8_t *sides) {
    submitted_us=at;
    fixed_sides=sides;
}
void pipeline_times(double *times) {
    for (int j=0;j<PP;j++) {
        times[5*j]=starts[j]+wave_start;
        times[5*j+1]=stage_free[j]+wave_start;
        times[5*j+2]=compute_us[j][0];
        times[5*j+3]=compute_us[j][1];
        times[5*j+4]=j<PP-1 ? link_free[j]+wave_start : 0.;
    }
}
static int L,H,nn,ntp,batch,nslot,npage,qk_norm;
typedef struct { int count, id[4]; } Wave;
static const Wave *layout;
static int planning, prompt_length, placement[MAXN], reader[MAXN];
static Result trial, *actual;
static int boundary[MAXN];
static I capacity[8],used[8],ws[8];
static double BW,launch,pim_read,now,fence,tail;
static const Node *dag;
static const Step *step;
static const Cost *cost;
static inline double mx(double a,double b) { return a>b?a:b; }
static inline int npu(int shard) { return shard%ntp; }
static inline int peer(int shard,int d) { return d<4?4+shard:npu(shard); }
static inline int valid(int d) { return d<ntp||d>=4; }
static inline double dma(I size) { return launch + size/BW; }
static inline double transfer(int a,int b,I size,double ready,int kind,int commit) {
    if (!size || a==b) return ready;
    double t=mx(mx(ready,fence),mx(dev[a].tx,dev[b].rx))+dma(size);
    if (commit) {
        R->bytes[kind]+=size;
        dev[a].tx=dev[b].rx=t;
        tail=mx(tail,t);
    }
    return t;
}
typedef struct { int prev,next; I size; } Weight;
static Weight wt[8][MAXW+1];
static inline void unlink_w(Weight *w,int id) {
    w[w[id].prev].next=w[id].next;
    w[w[id].next].prev=w[id].prev;
    w[id].prev=-1;
}
static inline void tail_w(Weight *w,int id) {
    int last=w[MAXW].prev;
    w[id].prev=last;
    w[id].next=MAXW;
    w[MAXW].prev=id;
    w[last].next=id;
}
/* 16 行一页。按分片记录有效行，NPU1 的四个逻辑分片共享同一个容量和 LRU。
   可回收副本按插入顺序选择。位图避免每次准入遍历数十万页。 */
typedef struct { U *level[5]; int *ids,tail,limit; } Order;
typedef struct { int pos[2],pin; uint16_t mask[2]; } Page;
typedef struct { int full[2],rows[2],epoch,upto,device[2]; } Stream;
static Order order[8];
static Page *pages;
static Stream *streams;
static int epoch,nskip,*skip;
static inline void mark(Order *o,int pos){
 for(int i=0;i<5;i++){
  int j=pos>>6;
  U was=o->level[i][j];o->level[i][j]=was|((U)1<<(pos&63));
  if(was)break;
  pos=j;
 }
}
static inline void clear(Order *o,int pos){
 for(int i=0;i<5;i++){
  int j=pos>>6;
  U was=o->level[i][j];if(!(was&((U)1<<(pos&63))))return;
  o->level[i][j]=was&~((U)1<<(pos&63));
  if(o->level[i][j])break;
  pos=j;
 }
}
static inline int next_victim(Order *o){
 if(!o->level[4][0])return -1;
 int j=0;
 for(int i=4;i>=0;i--)j=j*64+__builtin_ctzll(o->level[i][j]);
 return j;
}

static inline void refresh(int id) {
    Page *p=pages+id;
    Stream *t=streams+id/nslot;
    for (int s=0;s<2;s++) if (p->mask[s]) {
        Order *o=order+t->device[s];
        if (!(p->mask[s]&~p->mask[1-s])) mark(o,p->pos[s]);
        else clear(o,p->pos[s]);
    }
}
static void compact(int d) {
    Order *o=order+d;
    int dst=0;
    for (int pos=0;pos<o->tail;pos++) {
        int id=o->ids[pos];
        if (id<0) continue;
        if (o->level[0][pos>>6]&((U)1<<(pos&63))) {
            clear(o,pos);
            mark(o,dst);
        }
        pages[id].pos[d/4]=dst;
        o->ids[dst++]=id;
    }
    o->tail=dst;
}
static inline void discard(int s,int id) {
    Page *p=pages+id;
    Stream *t=streams+id/nslot;
    int block=id%nslot,d=t->device[s];
    if (t->full[s]>block) t->full[s]=block;
    used[d]-=BLOCK*ROW;
    clear(order+d,p->pos[s]);
    if (p->mask[1-s]) clear(order+t->device[1-s],p->pos[1-s]);
    order[d].ids[p->pos[s]]=-1;
    t->rows[s]-=__builtin_popcount(p->mask[s]);
    p->mask[s]=0;
}
static void relieve(int d,I limit) {
    fence=tail;
    Order *o=order+d;
    int s=d/4;
    while (used[d]>limit) {
        int pos=next_victim(o);
        if (pos<0) break;
        int id=o->ids[pos];
        Page *p=pages+id;
        Stream *t=streams+id/nslot;
        assert(p->mask[s] && !(p->mask[s]&~p->mask[1-s]));
        if (p->pin==epoch || (t->epoch==epoch && id%nslot<t->upto)) {
            clear(o,pos);
            skip[nskip++]=id;
            continue;
        }
        discard(s,id);
        R->evict++;
    }
    Weight *w=wt[d];
    while (used[d]>limit && w[MAXW].next!=MAXW) {
        int k=w[MAXW].next;
        used[d]-=w[k].size;
        unlink_w(w,k);
        R->wt_evict++;
    }
    /* 网格内每个 rank 的全部 KV + 工作区 + 单个权重可放下。超出范围禁止继续计时。 */
    assert(used[d]<=limit);
}
static inline void reserve(int d,I size) {
    if (used[d]+size>capacity[d]) relieve(d,capacity[d]-size);
    used[d]+=size;
    if (used[d]>R->peak[d]) R->peak[d]=used[d];
}
static inline void allocate(int d,int id) {
    reserve(d,BLOCK*ROW);
    Order *o=order+d;
    if (o->tail==o->limit) compact(d);
    pages[id].pos[d/4]=o->tail;
    o->ids[o->tail++]=id;
}
static inline int base_of(const Node *n,int kind) {
    return ((n->layer*4+n->shard)*2+kind)*batch;
}
static void append(const Node *n,int d) {
    int s=d/4,base=base_of(n,n->op==V);
    for (int i=0;i<step->n;i++) {
        Row r=step->rows[i];
        int end=r.h+r.tok,st=base+r.rid;
        for (int b=r.h/BLOCK;b*BLOCK<end;b++) {
            int id=st*nslot+b;
            Page *p=pages+id;
            p->pin=epoch;
            if (!p->mask[s]) allocate(d,id);
            int lo=r.h>b*BLOCK?r.h-b*BLOCK:0,hi=end-b*BLOCK<BLOCK?end-b*BLOCK:BLOCK;
            p->mask[s]|=(1u<<hi)-(1u<<lo);
            if (p->mask[1-s]) refresh(id);
        }
        streams[st].rows[s]+=r.tok;
    }
}
static I ensure(const Node *n,int d,int commit) {
    int s=d/4,base=base_of(n,n->op==SV);
    I missing=0;
    for (int i=0;i<step->n;i++) {
        Row r=step->rows[i];
        int len=r.h+r.tok,st=base+r.rid;
        Stream *t=streams+st;
        int need_rows=len-t->rows[s];
        if (planning) {
            /* 试排只读上批缓存。当前行已由同一分片的 K/V 产生，不计跨端复制。 */
            for (int j=0;j<n->np;j++) {
                int u=n->pred[j];
                if ((dag[u].op==K || dag[u].op==V) && placement[u]==d) need_rows-=r.tok;
            }
        }
        if (!commit) { missing+=need_rows; continue; }
        t->epoch=epoch;
        if (need_rows) {
            t->upto=t->full[s];
            for (int b=t->full[s];b*BLOCK<len;b++) {
                t->upto=b+1;
                int id=st*nslot+b;
                Page *p=pages+id;
                if (!p->mask[s]) allocate(d,id);
                int want=(1u<<(len-b*BLOCK<BLOCK?len-b*BLOCK:BLOCK))-1;
                int need=want&~p->mask[s];
                if (need) {
                    assert(!(need&~p->mask[1-s]));
                    /* 前面的缺页申请可能又挤掉本行后续的副本，按实际补齐的有效行计费。 */
                    missing+=__builtin_popcount(need);
                    t->rows[s]+=__builtin_popcount(need);
                    p->mask[s]|=need;
                    refresh(id);
                }
            }
            assert(t->rows[s]==len);
        }
        t->upto=(len+BLOCK-1)/BLOCK;
        t->full[s]=len/BLOCK;
    }
    return missing*ROW;
}
static inline void unpin(void) {
    epoch++;
    for (int j=0;j<nskip;j++) refresh(skip[j]);
    nskip=0;
}
static inline int weight(int d,int id) {
    Weight *w=wt[d];
    int miss=w[id].prev<0;
    if (!miss) unlink_w(w,id);
    else {
        reserve(d,w[id].size);
        R->miss++;
    }
    tail_w(w,id);
    return miss;
}

/* 按原图的前驱保留每一份可用输出，多个消费者复用已完成的传输。 */
typedef struct {
    int where, mask, best_next,remaining;
    double end,copy[8],rank,edge;
} State;
static State lanes[2][MAXN], *state=lanes[0];
static const Step *mixed_pd;
static int ready[MAXN],nr,submitted;
static uint32_t *trace;
static int ndev[MAXN],allowed[MAXN][8];
static inline int bookkeeping(int op) { return op==KW || op==VW; }
static inline int normid(const Node *n) { return nn+2*n->layer+(n->op==K); }
static inline double service(int id,int d) {
    const Node *n=dag+id;
    double us=cost->us[d/4][n->col];
    if (!n->weight || !us) return us;
    if (wt[d][id].prev<0) us+=dma(wt[d][id].size);
    if (qk_norm && (n->op==Q || n->op==K) && wt[d][normid(n)].prev<0) us+=dma(wt[d][normid(n)].size);
    return us;
}
static inline int inactive(const Node *n) { return n->col>=19 && !step->out; }
static double ring(int id,int commit) {
    const Node *n=dag+id;
    State *v=state+id;
    int mask=0,devs[4],k=0;
    double t=fence;
    for (int j=0;j<n->np;j++) {
        State *u=state+n->pred[j];
        mask|=1<<u->where;
        t=mx(t,u->end);
    }
    for (int d=0;d<8;d++) if (mask&(1<<d)) {
        devs[k++]=d;
        t=mx(t,dev[d].available);
    }
    if (!inactive(n) && k>1) {
        I size=2LL*H*(n->col>=19?step->out:step->tok);
        I chunk=(size+k-1)/k;
        for (int i=0;i<k;i++) t=mx(t,mx(dev[devs[i]].tx,dev[devs[i]].rx));
        t+=2*(k-1)*dma(chunk);
        if (commit) {
            R->bytes[REDUCE]+=chunk*k*2*(k-1);
            for (int j=0;j<k;j++) {
                Device *x=dev+devs[j];
                x->available=x->tx=x->rx=t;
            }
        }
    }
    if (commit) {
        v->mask=mask;
        v->where=devs[0];
        for (int j=0;j<k;j++) v->copy[devs[j]]=t;
        if (n->op==AR_O && !planning && !layout) unpin();
    }
    return t;
}
static inline double input_time(int id,int d,int commit) {
    const Node *n=dag+id;
    double ready=fence,rx=dev[d].rx;
    for (int j=0;j<n->np;j++) {
        int u=n->pred[j];
        State *src=state+u;
        const Node *prev=dag+u;
        double t=src->end;
        if ((n->op==QK && prev->op==K) || (n->op==SV && prev->op==V)) {
            I amount=layout && !planning?0:ensure(n,d,commit && !planning);
            if (amount) {
                t=transfer(peer(n->shard,d),d,amount,mx(t,rx),n->op==QK?COPY_K:COPY_V,commit);
                rx=t;
            }
        } else if (src->mask&(1<<d)) {
            t=src->copy[d];
        } else {
            I size=cost->write[prev->col];
            if (n->op==ADD) size=cost->write[n->col];
            int kind=(prev->op==QK || prev->op==SM)?SCORE:ACT;
            t=transfer(src->where,d,size,mx(t,rx),kind,commit);
            rx=t;
            if (commit) {
                src->mask|=1<<d;
                src->copy[d]=t;
            }
        }
        ready=mx(ready,t);
    }
    return ready;
}
static inline double execute(int id,int d,int commit) {
    const Node *n=dag+id;
    int op=n->op;
    if (op>=AR_O) return ring(id,commit);
    if (inactive(n) || bookkeeping(op)) {
        double t=0;
        for (int j=0;j<n->np;j++) t=mx(t,state[n->pred[j]].end);
        return t;
    }
    int side=d/4;
    I space=(I)cost->ws[side][op==QK?2:op==SV?1:op==HEAD?3:0];
    if (group) space*=PP;
    if (commit && !planning && space>ws[d]) {
        reserve(d,space-ws[d]);
        ws[d]=space;
    }
    double t=input_time(id,d,commit);
    if (n->weight && (commit && !planning?weight(d,id):wt[d][id].prev<0))
        t=transfer(HOST,d,wt[d][id].size,t,WEIGHT,commit);
    t=mx(mx(t,fence),dev[d].available)+cost->us[side][n->col];
    if (commit) {
        dev[d].available=t;
        if (group) compute_us[stage][side]+=cost->us[side][n->col];
        tail=mx(tail,t);
    }
    if (qk_norm && (op==Q || op==K)) {
        int z=normid(n);
        if (commit && !planning?weight(d,z):wt[d][z].prev<0) t=transfer(HOST,d,wt[d][z].size,t,WEIGHT,commit);
    }
    if (commit && !planning && (op==K || op==V)) append(n,d);
    return t;
}
static inline void insert_ready(int id);
static inline double submit(int id,int d) {
    const Node *n=dag+id;
    State *v=state+id;
    assert(v->remaining==0);
    if (bookkeeping(n->op)) d=state[n->pred[0]].where;
    if (planning) placement[id]=d;
    double t=execute(id,d,1);
    if (boundary[id] && (!mixed_pd || !step->dec)) {
        if (mixed_pd) t=mx(t,tail);
        I size=2LL*H*(mixed_pd?mixed_pd:step)->tok;
        /* 残差发送独占本跳链路，计算资源可以接收下一微批。 */
        stage_free[stage]=mx(tail,t);
        link_free[stage]=mx(t,link_free[stage])+dma(size);
        t=link_free[stage];
        ++stage;
        starts[stage]=fence=mx(t,stage_free[stage]);
        memset(dev,0,sizeof(dev));
        R->pipeline+=size;
    }
    if (d!=HOST) {
        v->where=d;
        v->mask=1<<d;
        v->copy[d]=t;
        if (!inactive(n)) R->choices[step->dec][n->op][d/4]++;
    }
    v->end=t;
    tail=mx(tail,t);
    /* Prefill 未产出 token 时最后一层没有 FFN/输出，空节点不记录虚构的设备。 */
    if (trace) trace[submitted]=(id<<4)|(inactive(n)?15:d);
    submitted++;
    R->commits++;
    for (int j=0;j<n->ns;j++) {
        int succ=n->succ[j];
        if (--state[succ].remaining==0 && !mixed_pd) insert_ready(succ);
    }
    return t;
}
static void start_step(const Cost *table,const Step *rows,uint32_t *record) {
    step=rows;
    cost=table+step->idx;
    trace=record;
    nr=submitted=0;
    if (!group || !((const PipelineStep *)rows)->micro) {
        wave_start=now;
        memset(stage_free,0,sizeof(stage_free));
        memset(link_free,0,sizeof(link_free));
    }
    stage=0;
    memset(compute_us,0,sizeof(compute_us));
    starts[0]=fence=tail=mx(stage_free[0],submitted_us-wave_start);
    memset(dev,0,sizeof(dev));
    for (int i=0;i<nn;i++) {
        state[i].remaining=dag[i].np;
        if (!dag[i].np) ready[nr++]=i;
    }
}
static void finish_step(void) {
    assert(submitted==(mixed_pd?2:1)*nn);
    /* 微批耗时有重叠，只累加本次末段相对上一完成时刻的增量。 */
    double elapsed=tail;
    if (group) {
        assert(stage==PP-1);
        stage_free[stage]=tail;
        elapsed=wave_start+tail-now;
    }
    if (step->dec) R->decode+=elapsed;
    else R->prefill+=elapsed;
    now+=elapsed;
    R->forwards++;
    for (int d=0;d<8;d++) {
        used[d]-=ws[d];
        ws[d]=0;
    }
    if (layout) {
        for (int i=0;i<step->n;i++)
            if (step->rows[i].h+step->rows[i].tok==prompt_length) R->first+=now;
    } else if (!step->dec) R->first+=step->out*now;
    if (step->finished) {
        R->finish+=__builtin_popcount(step->finished)*now;
        for (int i=0;i<npage/nslot;i++) if (step->finished&(1<<(i%batch))) {
            for (int j=i*nslot;j<(i+1)*nslot;j++)
                for (int s=0;s<2;s++) if (pages[j].mask[s]) discard(s,j);
        }
    }
    R->total=now;
}

static void warm(int d,int id,I size) {
    wt[d][id].size=size;
    tail_w(wt[d],id);
    used[d]+=size;
}
/* 两侧各一次最小请求并释放 KV 后，六个平台/模型组合都能保留所有分片。 */
void init(const I *meta, double read_us, const Node *nodes, int count, int B, int length, Result *result) {
    L=meta[0]; H=meta[1]; ntp=meta[2]; BW=meta[5]*1000; launch=meta[6]; pim_read=read_us;
    dag=nodes; nn=count; batch=B; qk_norm=meta[7];
    group=meta[8];
    assert(!group || (L-1)/group==PP-1);
    assert(nn<=MAXN && nn+2*L<=MAXW && batch<=16);
    nslot=(length+BLOCK-1)/BLOCK;
    npage=8*L*batch*nslot;
    R=result;
    memset(R,0,sizeof(*R));
    now=wave_start=submitted_us=0; epoch=1; nskip=0;
    fixed_sides=NULL;
    layout=NULL; planning=0;
    pages=calloc(npage,sizeof(Page));
    streams=calloc(npage/nslot,sizeof(Stream));
    skip=malloc(sizeof(int)*4*npage);
    for (int i=0;i<npage/nslot;i++) {
        int r=i/batch/2%4;
        streams[i].device[0]=npu(r);
        streams[i].device[1]=4+r;
    }
    for (int d=0;d<8;d++) {
        used[d]=ws[d]=0;
        if (!valid(d)) continue;
        capacity[d]=meta[3+d/4];
        wt[d][MAXW].prev=wt[d][MAXW].next=MAXW;
        for (int i=0;i<MAXW;i++) wt[d][i].prev=-1;
        Order *o=order+d;
        o->tail=0;
        o->limit=3*npage/(d<4?ntp:4)+64;
        o->ids=malloc(o->limit*sizeof(int));
        int n=o->limit;
        for (int i=0;i<5;i++) {
            n=(n+63)/64;
            o->level[i]=calloc(n,sizeof(U));
        }
        assert(n==1);
    }
    for (int i=0;i<nn;i++) {
        const Node *n=dag+i;
        /* 单批串行过段。只有跨段的残差出口发送一次，下一段从同一局部 rank 接收。
           这里的单批对应一个微批，其他微批可以同时占用其他段。 */
        boundary[i]=0;
        if (group && n->op==ADD && (n->layer+1)%group==0 && n->layer+1<L) {
            for (int k=0;k<n->ns;k++)
                if (dag[n->succ[k]].layer==n->layer+1) boundary[i]=1;
        }
        if (n->op==QK || n->op==SV)
            for (int j=0;j<n->np;j++) {
                int p=n->pred[j];
                if (dag[p].op==K || dag[p].op==V) reader[p]=i;
            }
        ndev[i]=0;
        if (n->op>=AR_O) {
            allowed[i][ndev[i]++]=HOST;
            continue;
        }
        for (int d=0;d<8;d++) {
            if (!valid(d)) continue;
            if (n->shard>=0 && d!=npu(n->shard) && d!=4+n->shard) continue;
            allowed[i][ndev[i]++]=d;
            if (n->weight) {
                int norm=qk_norm && (n->op==Q || n->op==K);
                warm(d,i,n->weight-(norm?512:0));
                if (norm && wt[d][normid(n)].prev<0) warm(d,normid(n),512);
            }
        }
    }
    for (int d=0;d<8;d++) if (valid(d)) {
        if (used[d]>capacity[d]) {
            /* 小容量 NPU 只留下预热后仍驻留的后缀。Serving 预热顺序为 W3、W1、W2。 */
            Weight *w=wt[d];
            for (int i=0;i<nn;i++) if (dag[i].op==W3 && w[i].prev>=0) {
                int a=w[i].prev;
                assert(a<nn && dag[a].op==W1);
                int b=w[a].prev;
                unlink_w(w,i);
                w[b].next=i; w[i].prev=b;
                w[i].next=a; w[a].prev=i;
            }
            while (used[d]>capacity[d]) {
                int k=w[MAXW].next;
                used[d]-=w[k].size;
                unlink_w(w,k);
            }
        }
        assert(used[d]<=capacity[d]);
        R->peak[d]=used[d];
    }
}
/* LRU 来自 ServingEnv.prime，而非 DAG 的拓扑顺序。 */
void serving_layout(const Wave *waves,const I (*warmup)[3],int count,int prompt) {
    prompt_length=prompt;
    layout=waves;
    for (int d=0;d<8;d++) if (valid(d)) {
        used[d]=R->peak[d]=0;
        wt[d][MAXW].prev=wt[d][MAXW].next=MAXW;
        for (int i=0;i<MAXW;i++) wt[d][i].prev=-1;
    }
    for (int j=0;j<count;j++) {
        int d=warmup[j][0],id=warmup[j][1];
        I size=warmup[j][2];
        assert(wt[d][id].size==size);
        warm(d,id,size);
        R->peak[d]=used[d];
    }
}
void release(void) {
    for (int d=0;d<8;d++) if (valid(d)) {
        I total=0;
        for (int k=0;k<MAXW;k++) if (wt[d][k].prev>=0) total+=wt[d][k].size;
        assert(used[d]==total);
        for (int i=0;i<5;i++) free(order[d].level[i]);
        free(order[d].ids);
    }
    free(pages); free(streams); free(skip);
}
/* 1N4P 的选择和执行分开。仍逐节点打分，只对已经选中的分片做 TP 组准入。
   一次算子的全部分片先完成空间回收，再由共享的 Host 端口依次发送。
   各 rank 数据到达即可计算，下一次驱逐仍须等待此前的消费者和 DMA。 */
static void load_group(int count,const int *devices,const int *ids,double *dates) {
    I bytes[8]={0};
    for (int j=0;j<count;j++) {
        int d=devices[j],i=ids[j];
        if (wt[d][i].prev<0) bytes[d]+=wt[d][i].size;
        else {
            unlink_w(wt[d],i);
            tail_w(wt[d],i);
        }
    }
    /* 同一物理 NPU 的多个逻辑分片只发起一次加载。先准入整组，再开始传输。 */
    int admitted=0;
    for (int j=0;j<count;j++) {
        int d=devices[j];
        if (!bytes[d] || (admitted&(1<<d))) continue;
        reserve(d,bytes[d]);
        R->miss++;
        for (int k=j;k<count;k++) if (devices[k]==d && wt[d][ids[k]].prev<0)
            tail_w(wt[d],ids[k]);
        for (int k=j+1;k<count;k++) if (devices[k]==d) dates[j]=mx(dates[j],dates[k]);
        admitted|=1<<d;
    }
    for (int j=0;j<count;j++) {
        int d=devices[j];
        if (!bytes[d]) continue;
        dates[j]=transfer(HOST,d,bytes[d],dates[j],WEIGHT,1);
        for (int k=j+1;k<count;k++) if (devices[k]==d) dates[k]=dates[j];
        bytes[d]=0;
    }
}
static void execute_layout(int fixed) {
    I space[8]={0};
    int uniform=-1;
    for (int i=0;i<nn;i++) {
        const Node *n=dag+i;
        if (fixed>=0) placement[i]=n->op>=AR_O?HOST:fixed?4+(n->shard<0?0:n->shard):0;
        int d=placement[i],side=d/4;
        if (d==HOST || inactive(n) || bookkeeping(n->op)) continue;
        if (uniform<0) uniform=side;
        else if (side!=uniform) uniform=2;
        I bytes=cost->ws[side][n->op==QK?2:n->op==SV?1:n->op==HEAD?3:0];
        if (bytes>space[d]) space[d]=bytes;
    }
    for (int d=0;d<8;d++) if (space[d]>ws[d]) {
        reserve(d,space[d]-ws[d]);
        ws[d]=space[d];
    }
    double values=0;
    int seen=0;
    for (const Wave *w=layout;seen<nn;w++) {
        int first=w->id[0],op=dag[first].op;
        seen+=w->count;
        if (op==O) unpin();
        if (op>=AR_O) {
            state[first].end=ring(first,1);
            tail=mx(tail,state[first].end);
            continue;
        }
        if (inactive(dag+first) || bookkeeping(op)) {
            for (int j=0;j<w->count;j++) {
                int i=w->id[j];
                state[i].end=execute(i,placement[i],1);
                state[i].where=placement[i];
            }
            continue;
        }
        /* 整侧执行时每个 rank 都有一份未切分的残差和 Norm。 */
        int replica=uniform==1 && dag[first].shard<0;
        int count=replica?4:w->count;
        double dates[4],end=0;
        int devs[4],ids[4];
        for (int j=0;j<count;j++) {
            int i=ids[j]=replica?first:w->id[j];
            int d=devs[j]=replica?4+j:placement[i];
            dates[j]=input_time(i,d,1);
            state[i].mask=0;
        }
        if (op==QK && uniform<2) {
            double ready=values-cost->first_score[uniform];
            for (int j=0;j<count;j++) dates[j]=mx(dates[j],ready);
        }
        if (dag[first].weight) load_group(count,devs,ids,dates);
        for (int j=0;j<count;j++) {
            int d=devs[j];
            dates[j]=mx(mx(dates[j],fence),dev[d].available)+cost->us[d/4][dag[first].col];
            if (op==Q || op==K) dates[j]-=cost->norm[d/4][op-Q];
            dev[d].available=dates[j];
            end=mx(end,dates[j]);
        }
        tail=mx(tail,end);
        if (qk_norm && (op==Q || op==K)) {
            int norm[4],unique[4],k=0,mask=0;
            double ready[4];
            for (int j=0;j<count;j++) if (!(mask&(1<<devs[j]))) {
                mask|=1<<devs[j];
                unique[k]=devs[j]; norm[k]=normid(dag+first); ready[k++]=end;
            }
            load_group(k,unique,norm,ready);
            for (int j=0;j<k;j++) end=mx(end,ready[j]);
            /* K 的加载可与 Q 的归一化重叠。加载完成前不得执行相应后处理。 */
            for (int j=0;j<count;j++) {
                int d=devs[j];
                dev[d].available=mx(end,dev[d].available)+cost->norm[d/4][op-Q];
            }
            for (int j=0;j<k;j++) end=mx(end,dev[unique[j]].available);
            tail=mx(tail,end);
        }
        for (int j=0;j<count;j++) {
            int i=ids[j],d=devs[j];
            State *v=state+i;
            v->where=placement[i];
            v->mask|=1<<d;
            v->copy[d]=v->end=(uniform<2 || (qk_norm && (op==Q || op==K)))?end:dates[j];
            if (op==K || op==V) append(dag+i,d);
        }
        if (op==K || op==V) {
            /* 与 Forward._execute 一致，K 在 V 之前完成缺页申请。只复制目标侧缺失的行。 */
            I bytes[4];
            for (int j=0;j<count;j++) {
                int k=reader[ids[j]];
                bytes[j]=ensure(dag+k,placement[k],1);
            }
            double complete=end;
            for (int j=0;j<count;j++) if (bytes[j]) {
                int i=ids[j],d=placement[reader[i]];
                state[i].end=transfer(peer(dag[i].shard,d),d,bytes[j],state[i].end,op==K?COPY_K:COPY_V,1);
                complete=mx(complete,state[i].end);
            }
            if (uniform<2)
                for (int j=0;j<count;j++) state[ids[j]].end=complete;
            if (op==V) values=complete;
        }
    }
    if (fixed>=0) {
        for (int i=0;i<nn;i++) {
            int d=placement[i];
            if (trace) trace[submitted+i]=(i<<4)|(inactive(dag+i)?15:d);
            if (d!=HOST && !inactive(dag+i)) R->choices[step->dec][dag[i].op][d/4]++;
        }
    }
    R->commits+=nn;
    submitted+=nn;
}
static void fixed_range(int side,int lo,int hi) {
    if (layout) { execute_layout(side); return; }
    for (int i=lo;i<hi;i++) {
        int shard=dag[i].shard<0?0:dag[i].shard;
        int placement=fixed_sides?fixed_sides[i]:side;
        submit(i,dag[i].op>=AR_O?HOST:placement?4+shard:npu(shard));
    }
}

/* 同一个调度批只调用一次 start/finish。两份 DAG 在同一段共用设备和端口，
   发出完整残差后才切换到下一段。分支只用于 PD，逐节点 Bifocal 保持原样。 */
void run_mixed_pd(const Step *batch_row,const Step *prefill,const Cost *pc,
                  const Step *decode,const Cost *dc,uint32_t *record) {
    assert((group || layout) && !fixed_sides);
    mixed_pd=batch_row;
    start_step(pc,batch_row,record);
    for (int i=0;i<nn;i++) lanes[1][i].remaining=dag[i].np;
    int lo=0;
    for (int i=0;i<nn;i++) if (boundary[i] || i==nn-1) {
        step=decode; cost=dc; state=lanes[1];
        fixed_range(1,lo,i+1);
        step=prefill; cost=pc; state=lanes[0];
        fixed_range(0,lo,i+1);
        lo=i+1;
    }
    step=batch_row;
    finish_step();
    mixed_pd=NULL;
}

/* 与 scheduler_bifocal.py 的 H 步打分逐节点对照。
   只特化当前实验的 lambda=eta=0、独立 QK/SV、TP4、ND 格式。 */
static const double *rng;
static int draws,depth,rank_first,rank_queue;
static double gamma_,alpha;
static inline int destinations(int i) {
    const Node *n=dag+i;
    if (n->op>=AR_O) return 0;
    if (bookkeeping(n->op)) return 1<<(4+n->shard);
    if (n->shard<0) return 240 | ((1<<ntp)-1);
    return (1<<npu(n->shard))|(1<<(4+n->shard));
}
static void upward(void) {
    for (int i=nn-1;i>=0;i--) {
        const Node *n=dag+i;
        State *v=state+i;
        double compute=0;
        int src=destinations(i);
        /* 按原版顺序在秒域累加，避免相同代价的分片因浮点舍入改变优先级。 */
        if (src && !bookkeeping(n->op)) {
            for (int a=0;a<ndev[i];a++) compute+=service(i,allowed[i][a])*1e-6;
            compute/=ndev[i];
        }
        double heaviest=-1,path=0;
        v->best_next=-1;
        for (int j=0;j<n->ns;j++) {
            int k=n->succ[j],dst=destinations(k);
            double size=mx(16384,mx(cost->write[n->col],cost->read[dag[k].col]));
            double latency=0;
            if (src && dst) {
                int pairs=__builtin_popcount(src)*__builtin_popcount(dst);
                int remote=pairs-__builtin_popcount(src&dst);
                double comm=launch*1e-6+size/(BW*1e6);
                for (int r=0;r<remote;r++) latency+=comm;
                latency/=pairs;
            }
            path=mx(path,state[k].rank+latency);
            /* Python 的 rank 单位是秒，选重边时还要乘 1e-6。 */
            double val=size+1e-6*state[k].rank;
            if (val>heaviest) {
                heaviest=val;
                v->best_next=k;
                v->edge=size;
            }
        }
        v->rank=compute+path;
    }
}
static inline int higher(int a,int b) {
    return state[a].rank>state[b].rank || (state[a].rank==state[b].rank && a<b);
}
static inline void insert_ready(int id) {
    /* ready 中可能积累所有不占设备的 KV 写标记。堆用于 rank-first。 */
    int i=nr++;
    if (rank_queue) {
        while (i && higher(id,ready[(i-1)/2])) {
            ready[i]=ready[(i-1)/2];
            i=(i-1)/2;
        }
    }
    ready[i]=id;
}
static inline void remove_ready(int at) {
    int id=ready[--nr];
    if (at==nr) return;
    if (rank_queue) {
        while (2*at+1<nr) {
            int k=2*at+1;
            if (k+1<nr && higher(ready[k+1],ready[k])) k++;
            if (higher(id,ready[k])) break;
            ready[at]=ready[k];
            at=k;
        }
    }
    ready[at]=id;
}
static inline double hop(int src,int dst,double bytes) {
    return src==dst?0:dma(bytes)+(src>=4?bytes*pim_read:0);
}
static inline double window(int id,int d,double eft) {
    /* 链内权重互异，且无一致性罚项。相同末端设备保留最早完成的路径即可。
       遇到没有可选 NPU/PIM 的通信节点时，原版窗口回退到首节点 EFT。 */
    int prev[2]={d,d};
    double finish[2]={eft,eft};
    for (int h=1;h<depth;h++) {
        int next=state[id].best_next;
        if (next<0) break;
        const Node *n=dag+next;
        if (n->op>=AR_O) return eft;
        int dst[2]={0,4};
        if (n->shard>=0) {
            dst[0]=npu(n->shard);
            dst[1]=4+n->shard;
        } else {
            /* 与 _rep_device_by_type 一致，在同类设备中选最早空闲者。 */
            for (int z=1;z<ntp;z++) if (dev[z].available<dev[dst[0]].available) dst[0]=z;
            for (int z=5;z<8;z++) if (dev[z].available<dev[dst[1]].available) dst[1]=z;
        }
        double size=state[id].edge,earliest[2];
        for (int s=0;s<2;s++) {
            int to=dst[s];
            if (bookkeeping(n->op) && !s) { earliest[s]=INFINITY; continue; }
            double a=finish[0]+hop(prev[0],to,size);
            double b=finish[1]+hop(prev[1],to,size);
            earliest[s]=mx(dev[to].available,a<b?a:b)+service(next,to);
        }
        for (int s=0;s<2;s++) { prev[s]=dst[s]; finish[s]=earliest[s]; }
        id=next;
    }
    return finish[0]<finish[1]?finish[0]:finish[1];
}
static inline double bias(int i,int d) {
    if (!alpha || !dag[i].weight) return 0;
    return alpha*(service(i,d)-cost->us[d/4][dag[i].col]);
}
typedef struct { double score,eft; int device; } Choice;
static inline Choice best_device(int i) {
    const Node *n=dag+i;
    if (bookkeeping(n->op)) {
        int prev=n->pred[0];
        return (Choice){state[prev].end,state[prev].end,state[prev].where};
    }
    Choice best={INFINITY,INFINITY,-1};
    for (int j=0;j<ndev[i];j++) {
        int d=allowed[i][j];
        double eft=execute(i,d,0);
        double look=depth>1 && gamma_>0?window(i,d,eft):eft;
        double score=(1-gamma_)*eft+gamma_*look+bias(i,d);
        R->scores++;
        if (score<best.score || (fabs(score-best.score)<0.001 &&
            (eft<best.eft || (fabs(eft-best.eft)<0.001 && rng[draws++%65536]<0.5))))
            best=(Choice){score,eft,d};
    }
    return best;
}
static inline int better(Choice a,int i,Choice b,int j) {
    if (a.score!=b.score) return a.score<b.score;
    if (a.eft!=b.eft) return a.eft<b.eft;
    return higher(i,j);
}
static void schedule(void) {
    upward();
    rank_queue=(rank_first && step->dec) || depth<=1 || gamma_==0;
    assert(nr==1);
    while (nr) {
        int at=0;
        Choice best=best_device(ready[0]);
        if (!rank_queue) {
            for (int j=1;j<nr;j++) {
                Choice other=best_device(ready[j]);
                if (better(other,ready[j],best,ready[at])) {
                    at=j;
                    best=other;
                }
            }
        }
        int id=ready[at];
        remove_ready(at);
        submit(id,best.device);
    }
}
/* Python 原版 BifocalScheduler.schedule 可直接调用同一试排和提交接口。 */
void begin(const Cost *table,const Step *rows,uint32_t *record) {
    rank_queue=0;
    start_step(table,rows,record);
    if (layout) {
        actual=R; R=&trial;
        memset(R,0,sizeof(*R));
        planning=1;
    }
}
void finish(void) {
    if (planning) {
        planning=0;
        R=actual;
        R->scores+=trial.scores;
        for (int phase=0;phase<2;phase++)
            for (int op=0;op<19;op++)
                for (int side=0;side<2;side++)
                    R->choices[phase][op][side]+=trial.choices[phase][op][side];
        start_step(cost-step->idx,step,NULL);
        execute_layout(-1);
    }
    finish_step();
}
double event(int i,int d,int commit) { return commit?submit(i,d):execute(i,d,0); }
double price(int i,int d) { return service(i,d); }
double clock_us(int d) { return dev[d].available; }
double rank_us(int i) { if (!i) upward(); return state[i].rank*1e6; }
void run(const Cost *table,const Step *steps,int count,const double *cfg,const double *randoms,uint32_t *records) {
    depth=(int)cfg[0]; gamma_=cfg[1]; rank_first=cfg[4];
    assert(depth<=MAXH);
    rng=randoms;
    for (int t=0;t<count;t++) {
        const Step *row=group?&((const PipelineStep *)steps)[t].step:steps+t;
        if (layout && (!depth || (!row->dec && cfg[3]))) {
            start_step(table,row,records?records+t*nn:NULL);
            execute_layout(row->dec);
            finish_step();
            continue;
        }
        begin(table,row,records?records+t*nn:NULL);
        draws=0;
        /* 同时到达、等长请求。使用本步仍在运行的最长剩余 Decode 预算。 */
        int rem=1;
        if (step->dec && cfg[2]) {
            for (int j=0;j<step->n;j++) {
                int r=(int)(cfg[5]+cfg[6]-1)-step->rows[j].h;
                if (r>rem) rem=r;
            }
        }
        alpha=cfg[2]*(1.0/rem-1.0);
        if (!depth || (!step->dec && cfg[3])) fixed_range(step->dec,0,nn);
        else schedule();
        finish();
    }
}
