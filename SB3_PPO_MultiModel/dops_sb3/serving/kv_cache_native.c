/* 1N4P KV 页表。一个实例只属于一个 forward 尝试，失败时直接丢弃。
   逻辑页由两侧共享，各自记录有效行、插入顺序和可回收副本。 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

enum { BLOCK = 16, LEVELS = 5, MIGRATE = -1, MISSING = -2, BAD_INDEX = -3 };
typedef int64_t I;
typedef uint64_t Bits;
typedef struct { int pos[2], pin; uint16_t mask[2]; } Page;
typedef struct { int full[2], epoch, upto; } Stream;
typedef struct { Bits *level[LEVELS]; int *ids, tail; } Order;
typedef struct {
    int slots, groups, limit, epoch, nskip;
    Order order[2];
    Stream *streams;
    Page *pages;
    int *skip;
} Cache;
typedef struct { I used, peak, capacity, block, evicted, pressure; } Charge;
typedef struct { int request, history, tokens; } Row;
typedef I (*Drop)(void *, int);

/* 按本条轨迹分配连续内存。复制快照后重定位内部指针，无进程全局状态。 */
size_t kv_layout(Cache *c, int groups, int slots) {
    size_t size = sizeof(Cache);
    int count = groups * slots, limit = 2 * count + 64;
    if (c) {
        c->groups = groups;
        c->slots = slots;
        c->limit = limit;
        if (!c->epoch) c->epoch = 1;
    }
#define PLACE(field, type, n) do { \
    if (c) c->field = (type *)((char *)c + size); \
    size += sizeof(type) * (n); \
} while (0)
    for (int s = 0; s < 2; s++) {
        int n = limit;
        for (int i = 0; i < LEVELS; i++) {
            n = (n + 63) / 64;
            PLACE(order[s].level[i], Bits, n);
        }
    }
    PLACE(streams, Stream, groups);
    PLACE(pages, Page, count);
    for (int s = 0; s < 2; s++) PLACE(order[s].ids, int, limit);
    PLACE(skip, int, count);
#undef PLACE
    return size;
}

/* 按插入次序定位最早可以回收的冗余页。每级用一位表示下一级的非空字。 */
static inline void mark(Order *o, int pos, int on) {
    for (int i = 0; i < LEVELS; i++) {
        Bits bit = (Bits)1 << (pos & 63);
        pos >>= 6;
        Bits old = o->level[i][pos], val = on ? old | bit : old & ~bit;
        o->level[i][pos] = val;
        if (!!old == !!val) break;
    }
}

static inline int first(Order *o) {
    if (!o->level[LEVELS-1][0]) return -1;
    int j = 0;
    for (int i = LEVELS - 1; i >= 0; i--)
        j = j * 64 + __builtin_ctzll(o->level[i][j]);
    return j;
}

static inline void refresh(Cache *c, int id) {
    Page *p = c->pages + id;
    if (p->pin == -c->epoch) return;
    for (int s = 0; s < 2; s++)
        if (p->mask[s]) mark(&c->order[s], p->pos[s], !(p->mask[s] & ~p->mask[1-s]));
}

static void compact(Cache *c, int s) {
    Order *o = &c->order[s];
    int dst = 0;
    for (int pos = 0; pos < o->tail; pos++) {
        int id = o->ids[pos];
        if (id < 0) continue;
        if (o->level[0][pos >> 6] & ((Bits)1 << (pos & 63))) {
            mark(o, pos, 0);
            mark(o, dst, 1);
        }
        c->pages[id].pos[s] = dst;
        o->ids[dst++] = id;
    }
    o->tail = dst;
}

static void discard(Cache *c, int s, int id) {
    Page *p = c->pages + id;
    Stream *t = c->streams + id / c->slots;
    int b = id % c->slots;
    if (t->full[s] > b) t->full[s] = b;
    mark(&c->order[s], p->pos[s], 0);
    c->order[s].ids[p->pos[s]] = -1;
    p->mask[s] = 0;
    if (p->mask[1-s]) mark(&c->order[1-s], p->pos[1-s], 0);
}

static int reserve(Cache *c, int s, Charge *q, I size, int count, Drop drop, void *owner) {
    I limit = q->capacity - size * count;
    if (q->used > limit) {
        q->pressure = 1;
        Order *o = &c->order[s];
        while (q->used > limit) {
            int pos = first(o);
            if (pos < 0) break;
            int id = o->ids[pos];
            Page *p = c->pages + id;
            Stream *t = c->streams + id / c->slots;
            if (p->pin == c->epoch || (t->epoch == c->epoch && id % c->slots < t->upto)) {
                /* 两侧都锁定。每个被跳过的页只记录一次，层结束再恢复。 */
                p->pin = -c->epoch;
                c->skip[c->nskip++] = id;
                mark(o, pos, 0);
                mark(&c->order[1-s], p->pos[1-s], 0);
                continue;
            }
            discard(c, s, id);
            q->used -= q->block;
            q->evicted++;
        }
        if (count > 1 && q->used > limit) {
            for (int i = 0; i < count; i++)
                if (reserve(c, s, q, size, 1, drop, owner)) return MIGRATE;
            return 0;
        }
        while (q->used > limit) {
            I freed = drop(owner, s);
            if (!freed) return MIGRATE;
            q->used -= freed;
        }
    }
    q->used += size * count;
    if (q->used > q->peak) q->peak = q->used;
    return 0;
}

static inline void insert(Cache *c, int s, int id) {
    Order *o = &c->order[s];
    if (o->tail == c->limit) compact(c, s);
    c->pages[id].pos[s] = o->tail;
    o->ids[o->tail++] = id;
}

/* append 写入本轮新行。ensure 只传输目标端缺少的行，返回逻辑行数。 */
I kv_access(Cache *c, int op, int s, int base, const Row *rows, int n, Charge *q,
            I size, Drop drop, void *owner) {
    if (op == 2) return reserve(c, s, q, size, 1, drop, owner);
    I missing = 0;
    for (int i = 0; i < n; i++) {
        int g = base + rows[i].request, h = rows[i].history, end = h + rows[i].tokens;
        if (g < 0 || g >= c->groups || h < 0 || end <= h || end > c->slots * BLOCK)
            return BAD_INDEX;
        Stream *t = c->streams + g;
        int start = h / BLOCK, full = end / BLOCK;
        if (op == 1) {
            start = t->full[s] < full ? t->full[s] : full;
            if (t->epoch != c->epoch) { t->epoch = c->epoch; t->upto = 0; }
            if (t->upto < start) t->upto = start;
        }
        for (int b = start; b * BLOCK < end; b++) {
            int id = g * c->slots + b;
            Page *p = c->pages + id;
            if (op == 1 && b < full && !p->mask[s]) {
                /* 只合并连续缺失的整页，严格保持 Python 端准入和峰值的顺序。 */
                int count = 0;
                while (b + count < full && !p[count].mask[s]) {
                    if (p[count].mask[1-s] != UINT16_MAX) return MISSING;
                    count++;
                }
                if (t->upto < b + count) t->upto = b + count;
                if (reserve(c, s, q, q->block, count, drop, owner)) return MIGRATE;
                for (int j = 0; j < count; j++) {
                    insert(c, s, id+j);
                    p[j].mask[s] = UINT16_MAX;
                    refresh(c, id+j);
                }
                missing += count * BLOCK;
                b += count - 1;
                continue;
            }
            if (p->pin != -c->epoch) p->pin = c->epoch;
            if (!p->mask[s]) {
                if (reserve(c, s, q, q->block, 1, drop, owner)) return MIGRATE;
                insert(c, s, id);
            }
            int lo = op == 0 && h > b * BLOCK ? h - b * BLOCK : 0;
            int hi = end - b * BLOCK < BLOCK ? end - b * BLOCK : BLOCK;
            int need = ((1 << hi) - (1 << lo)) & ~p->mask[s];
            if (op == 1) {
                if (need & ~p->mask[1-s]) return MISSING;
                missing += __builtin_popcount(need);
            }
            p->mask[s] |= need;
            if (need && p->mask[1-s]) refresh(c, id);
        }
        if (op == 1 && t->full[s] < full) t->full[s] = full;
    }
    return missing;
}

void kv_unpin(Cache *c) {
    c->epoch++;
    for (int i = 0; i < c->nskip; i++) refresh(c, c->skip[i]);
    c->nskip = 0;
}

int kv_release(Cache *c, int s, int request, int batch) {
    int n = 0;
    for (int g = request; g < c->groups; g += batch)
        for (int id = g * c->slots; id < (g+1) * c->slots; id++)
            if (c->pages[id].mask[s]) { discard(c, s, id); n++; }
    return n;
}

/* 仅用于检查快照，或在需要迁移时从已提交的状态恢复 Python 路径。 */
int kv_dump(Cache *c, int s, int *items, int *prefix) {
    Order *o = &c->order[s];
    int n = 0;
    for (int i = 0; i < o->tail; i++) {
        int id = o->ids[i];
        if (id < 0) continue;
        items[2*n] = id;
        items[2*n+1] = c->pages[id].mask[s];
        n++;
    }
    for (int i = 0; i < c->groups; i++) prefix[i] = c->streams[i].full[s];
    return n;
}
