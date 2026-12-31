#include <stdint.h>
/* PP4 热驻留路径。只推进段内设备时钟，跨段 DMA 和占用提交仍由 Pipeline 处理。 */
enum { ACT, KEY, VALUE, SCORE, RING };
typedef struct { double skip, norm, up, gate, activation, down, reduce, add; } FeedForward;
typedef struct {
    double norm[2], query, query_rope, key, key_rope, value, output, reduce;
    FeedForward token, last;
    double final_norm, head;
} Times;
typedef struct { double qk, softmax, sv, score_bytes; } Attention;

typedef int64_t I;
typedef struct {
    double comp[6], tx[6], rx[6], busy[6], total[2], fence, launch, denom;
    double *interval[2];
    I count[2], bytes[5];
} State;


static inline double mx(double x,double y){return x>y?x:y;}

static inline int rank(int s,int i){return s?2+(i%4):(i%2);}

static inline int lanes(int s){return s?4:2;}

static inline double run(State *t,int s,double ready,double dt) {
    double result=0;
    for(int i=0;i<lanes(s);i++) {
        int r=rank(s,i);
        double end=mx(mx(ready,t->comp[r]),t->fence)+dt;
        t->comp[r]=end;
        t->busy[r]+=dt;
        t->total[s]+=dt;
        if(dt){
            double *p=t->interval[s]+2*t->count[s]++;
            p[0] = end-dt;
            p[1] = end;
        }
        result=mx(result,end);
    }
    return result;
}

static inline double transfer(State *t,int src,int dst,I size,double ready,int kind) {
    double begin=mx(mx(ready,t->fence), mx(t->tx[src],t->rx[dst]));
    double end=begin+t->launch+size/t->denom;
    t->tx[src]=t->rx[dst]=end;
    t->bytes[kind]+=size;
    return end;
}

static inline double move(State *t,int src,int dst,I size,double ready,int kind,int split) {
    if(src==dst || !size)return ready;
    int n=split?4:lanes(dst);
    I per=split?size/n:size;
    double result=0;
    for(int i=0;i<n;i++)result=mx(result,transfer(t,rank(src,i),rank(dst,i),per,ready,kind));
    return result;
}

static inline double reduce(State *t,int s,I size,double ready) {
    int n=lanes(s);
    for(int k=0;k<2*(n-1);k++){
        double end=0;
        for(int r=0;r<n;r++)end=mx(end, transfer(t,rank(s,r),rank(s,r+1),size/n,ready,RING));
        ready=end;
    }
    return ready;
}

static inline void fan(State *t,int src,double *in,int dst,I size,double ready) {
    if(in[dst]<0)in[dst]=move(t,src,dst,size,ready,ACT,0);
}

/* 分片、环形归约和请求顺序与 Forward._execute 保持一致。 */
double pp_stage(State *t,const int *a,const Times *d,const Attention *row,
        int first,int stop,int total,int nr,I n,I outputs,I h,I width,I ff,
        I kb,I vb,double residual) {
    /* 每层最多 16 个固定算子及每请求三个注意力算子，另有最终归一化和 LM Head。 */
    int q=a[0],k=a[1],v=a[2],qk=a[3],sv=a[4],o=a[5],w1=a[6],w3=a[7],w2=a[8];
    int prev=first?w2:q;
    for(int l=first;l<stop;l++) {
        double z=run(t,prev,residual,d->norm[prev]);
        double in[2]={-1,-1};
        fan(t,prev,in,q,2*n*h,z);
        fan(t,prev,in,k,2*n*h,z);
        fan(t,prev,in,v,2*n*h,z);
        double query=run(t,q,run(t,q,in[q],d->query),d->query_rope);
        query=move(t,q,qk,2*n*width,query,ACT,1);
        double keys=run(t,k,run(t,k,in[k],d->key),d->key_rope);
        keys=move(t,1-qk,qk,kb,keys,KEY,1);
        double values=run(t,v,in[v],d->value);
        values=move(t,1-sv,sv,vb,values,VALUE,1);
        double ctx=0;
        for(int i=0;i<nr;i++) {
            const Attention *p=row+i;
            double s=run(t,qk,mx(query,keys),p->qk);
            s=run(t,qk,s,p->softmax);
            if(qk!=sv)s=move(t,qk,sv,(I)p->score_bytes,s,SCORE,1);
            ctx=run(t,sv,mx(s,values),p->sv);
        }
        double proj=run(t,o,move(t,sv,o,2*n*width,ctx,ACT,1),d->output);
        proj=run(t,o,reduce(t,o,2*n*h,proj),d->reduce);
        I m=l+1==total?outputs:n;
        if(!m)return proj;
        const FeedForward *f=l+1==total ? &d->last : &d->token;
        double skip=run(t,o,mx(proj,move(t,prev,o,2*m*h,residual,ACT,0)),f->skip);
        z=run(t,o,skip,f->norm);
        in[0]=in[1]=-1;
        fan(t,o,in,w3,2*m*h,z);
        fan(t,o,in,w1,2*m*h,z);
        double up=run(t,w3,in[w3],f->up);
        double gate=run(t,w1,in[w1],f->gate);
        double act=run(t,w1,mx(gate,move(t,w3,w1,2*m*ff,up,ACT,1)),f->activation);
        double down=run(t,w2,move(t,w1,w2,2*m*ff,act,ACT,1),f->down);
        down=run(t,w2,reduce(t,w2,2*m*h,down),f->reduce);
        residual=run(t,w2,mx(down,move(t,o,w2,2*m*h,skip,ACT,0)),f->add);
        prev=w2;
    }
    if(stop==total)run(t,w2,run(t,w2,residual,d->final_norm),d->head);
    return residual;
}
