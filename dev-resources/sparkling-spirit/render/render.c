/* "Vibrant Mood" software renderer (MBSE dev tool).
 * Visibility-buffer rasteriser -> deferred shading (sun cascades, point lights, normal maps, fog,
 * procedural sky/clouds/water) -> DOF, bloom, god rays, filmic grade, FXAA, supersample resolve.
 * usage: render world.bin OUTW OUTH INTW < frames.bin > rgb24
 * Written for 2 cores (OpenMP); no GPU required. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>
#include "params.h"

typedef struct { float p[3], n[3], t[3], uv[2]; uint8_t c[4]; uint8_t ao, hand, pad[2]; } Vtx;
typedef struct { Vtx v; uint16_t bi[4]; float bw[4]; } DVtx;
typedef struct { uint32_t a, b, c, m; } TriIn;
typedef struct { float bmin[3], bmax[3]; uint32_t tri0, ntri, v0, nv; } Chunk;
typedef struct { uint32_t tri0, ntri, v0, nv; } Obj;
typedef struct { int w, h, nl; uint8_t *mip[14]; int mw[14], mh[14]; } Tex;
typedef struct { int a, b, c, m, x0, y0, x1, y1; float lod; } DTri;
typedef struct { float sx[3], sy[3], sz[3]; int a, b, c, m, x0, y0, x1, y1; } STri;
typedef struct { int S; float *d; float c[3], R, r[3], u[3], l[3]; int on; } Cascade;

#define NEAR 0.08f
#define MAXCLIP 300000
static inline float dot3(const float *a, const float *b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
static inline void norm3(float *a) { float l = sqrtf(dot3(a, a)); if (l > 1e-12f) { l = 1.f / l; a[0] *= l; a[1] *= l; a[2] *= l; } }
static inline void cross3(const float *a, const float *b, float *o) { o[0] = a[1]*b[2] - a[2]*b[1]; o[1] = a[2]*b[0] - a[0]*b[2]; o[2] = a[0]*b[1] - a[1]*b[0]; }
static inline float sat(float x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
static inline float mixf(float a, float b, float t) { return a + (b - a) * t; }
static inline float smooth(float a, float b, float x) { float t = sat((x - a) / (b - a)); return t * t * (3 - 2 * t); }

static int OW, OH, W, H;
static float PRM[P_COUNT];
static Vtx *V; static float *SX, *SY, *IW;
static uint32_t NV, NDV, NT, NDT, NOBJ, NCH, NM, NTX, NPAL;
static TriIn *ST, *DTI; static Chunk *CH; static Obj *OB; static DVtx *DV; static float (*MAT)[MT_COUNT]; static Tex *TX;
static float *PAL; static uint8_t *OVIS; static float *LT; static int NL, NSPR; static float *SPR;
static DTri *DT, *AT; static int NDTR, NATR; static int nclip;
static float cam[3], cr[3], cu[3], cf[3], focal;
static float *ZB; static int *IDB; static float *COL, *COL2, *COC;
static Cascade CA[2];
#define NZ 512
static float *NZT;

/* ---------------- noise ---------------- */
static float hash2(int x, int y, int s) { unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u + (unsigned)s * 2147483647u; h = (h ^ (h >> 13)) * 1274126177u; h ^= h >> 16; return (h & 0xffffff) / 16777215.f; }
static float vnoise(float x, float y, int per, int seed) {
  int xi = (int)floorf(x), yi = (int)floorf(y); float fx = x - xi, fy = y - yi; fx = fx*fx*(3 - 2*fx); fy = fy*fy*(3 - 2*fy);
  int x0 = ((xi % per) + per) % per, x1 = (x0 + 1) % per, y0 = ((yi % per) + per) % per, y1 = (y0 + 1) % per;
  return mixf(mixf(hash2(x0, y0, seed), hash2(x1, y0, seed), fx), mixf(hash2(x0, y1, seed), hash2(x1, y1, seed), fx), fy);
}
static void init_noise(void) {
  NZT = malloc(sizeof(float) * NZ * NZ);
  #pragma omp parallel for
  for (int y = 0; y < NZ; y++) for (int x = 0; x < NZ; x++) {
    float u = (float)x / NZ, v = (float)y / NZ, val = 0, amp = 0.5f; int per = 4;
    for (int o = 0; o < 7; o++) { val += amp * vnoise(u * per, v * per, per, o + 11); per *= 2; amp *= 0.5f; }
    NZT[y * NZ + x] = val / 0.992f;
  }
}
static inline float nzs(float u, float v) {
  u -= floorf(u); v -= floorf(v); float fx = u * NZ - 0.5f, fy = v * NZ - 0.5f; int x0 = (int)floorf(fx), y0 = (int)floorf(fy); float ax = fx - x0, ay = fy - y0;
  int x1 = (x0 + 1) & (NZ - 1), y1 = (y0 + 1) & (NZ - 1); x0 &= NZ - 1; y0 &= NZ - 1;
  return mixf(mixf(NZT[y0*NZ + x0], NZT[y0*NZ + x1], ax), mixf(NZT[y1*NZ + x0], NZT[y1*NZ + x1], ax), ay);
}

/* ---------------- textures ---------------- */
static void tex_build(Tex *t, uint8_t *base, int w, int h) {
  t->w = w; t->h = h; t->mip[0] = base; t->mw[0] = w; t->mh[0] = h; int l = 0;
  while (w > 1 || h > 1) {
    int nw = w > 1 ? w / 2 : 1, nh = h > 1 ? h / 2 : 1; uint8_t *src = t->mip[l], *dst = malloc((size_t)nw * nh * 4);
    for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) for (int c = 0; c < 4; c++) {
      int x0 = x * 2, y0 = y * 2, x1 = w > 1 ? x0 + 1 : x0, y1 = h > 1 ? y0 + 1 : y0;
      dst[(y*nw + x)*4 + c] = (src[(y0*w + x0)*4 + c] + src[(y0*w + x1)*4 + c] + src[(y1*w + x0)*4 + c] + src[(y1*w + x1)*4 + c] + 2) >> 2;
    }
    l++; t->mip[l] = dst; t->mw[l] = nw; t->mh[l] = nh; w = nw; h = nh;
  }
  t->nl = l + 1;
}
static inline void bilin(const Tex *t, int l, float u, float v, float *o) {
  int w = t->mw[l], h = t->mh[l]; const uint8_t *d = t->mip[l];
  float fx = u * w - 0.5f, fy = v * h - 0.5f; int x0 = (int)floorf(fx), y0 = (int)floorf(fy); float ax = fx - x0, ay = fy - y0;
  int x1 = (x0 + 1) & (w - 1), y1 = (y0 + 1) & (h - 1); x0 &= (w - 1); y0 &= (h - 1);
  const uint8_t *p00 = d + (y0*w + x0)*4, *p10 = d + (y0*w + x1)*4, *p01 = d + (y1*w + x0)*4, *p11 = d + (y1*w + x1)*4;
  float w00 = (1 - ax)*(1 - ay), w10 = ax*(1 - ay), w01 = (1 - ax)*ay, w11 = ax*ay;
  for (int c = 0; c < 4; c++) o[c] = (p00[c]*w00 + p10[c]*w10 + p01[c]*w01 + p11[c]*w11) * (1.f / 255.f);
}
static inline void tex_sample(const Tex *t, float u, float v, float lod, float *o) {
  if (!(lod > 0)) lod = 0; if (lod > t->nl - 1) lod = t->nl - 1;
  int l0 = (int)lod; float f = lod - l0; bilin(t, l0, u, v, o);
  if (f > 0.02f && l0 + 1 < t->nl) { float o2[4]; bilin(t, l0 + 1, u, v, o2); for (int c = 0; c < 4; c++) o[c] = mixf(o[c], o2[c], f); }
}

/* ---------------- world load ---------------- */
static void rd(void *p, size_t sz, FILE *f) { if (fread(p, 1, sz, f) != sz) { fprintf(stderr, "short read\n"); exit(2); } }
static void load_world(const char *fn) {
  FILE *f = fopen(fn, "rb"); if (!f) { perror(fn); exit(1); }
  int32_t hd[16]; rd(hd, sizeof hd, f);
  if (hd[0] != 0x31574d56) { fprintf(stderr, "bad magic\n"); exit(1); }
  NV = hd[1]; NT = hd[2]; NCH = hd[3]; NM = hd[4]; NTX = hd[5]; NDV = hd[6]; NDT = hd[7]; NOBJ = hd[8]; NPAL = hd[9];
  TX = calloc(NTX, sizeof(Tex));
  for (uint32_t i = 0; i < NTX; i++) { int32_t wh[2]; rd(wh, 8, f); uint8_t *b = malloc((size_t)wh[0] * wh[1] * 4); rd(b, (size_t)wh[0] * wh[1] * 4, f); tex_build(&TX[i], b, wh[0], wh[1]); }
  MAT = malloc(sizeof(float) * MT_COUNT * NM); rd(MAT, sizeof(float) * MT_COUNT * NM, f);
  V = malloc(sizeof(Vtx) * ((size_t)NV + NDV + MAXCLIP));
  rd(V, sizeof(Vtx) * NV, f);
  ST = malloc(sizeof(TriIn) * NT); rd(ST, sizeof(TriIn) * NT, f);
  CH = malloc(sizeof(Chunk) * NCH); rd(CH, sizeof(Chunk) * NCH, f);
  DV = malloc(sizeof(DVtx) * (NDV + 1)); rd(DV, sizeof(DVtx) * NDV, f);
  DTI = malloc(sizeof(TriIn) * (NDT + 1)); rd(DTI, sizeof(TriIn) * NDT, f);
  for (uint32_t i = 0; i < NDT; i++) { DTI[i].a += NV; DTI[i].b += NV; DTI[i].c += NV; }
  OB = malloc(sizeof(Obj) * (NOBJ + 1)); rd(OB, sizeof(Obj) * NOBJ, f);
  fclose(f);
  size_t tot = (size_t)NV + NDV + MAXCLIP;
  SX = malloc(4 * tot); SY = malloc(4 * tot); IW = malloc(4 * tot);
  DT = malloc(sizeof(DTri) * ((size_t)NT + NDT + 2 * MAXCLIP)); AT = malloc(sizeof(DTri) * 200000);
  PAL = malloc(sizeof(float) * 12 * (NPAL + 1)); OVIS = malloc(NOBJ + 8); LT = malloc(sizeof(float) * 8 * 128); SPR = malloc(sizeof(float) * 12 * 20000);
  fprintf(stderr, "world: %u verts %u tris %u chunks %u mats %u tex | dyn %u verts %u tris %u objs\n", NV, NT, NCH, NM, NTX, NDV, NDT, NOBJ);
}

/* ---------------- camera & projection ---------------- */
static inline void project(const float *p, float *sx, float *sy, float *iw) {
  float d[3] = { p[0] - cam[0], p[1] - cam[1], p[2] - cam[2] };
  float zc = dot3(d, cf);
  if (zc <= NEAR) { *iw = -1; *sx = *sy = 0; return; }
  float inv = 1.f / zc; *iw = inv; *sx = W * 0.5f + focal * dot3(d, cr) * inv; *sy = H * 0.5f - focal * dot3(d, cu) * inv;
}
static int chunk_visible(const Chunk *c) {
  int out[4] = { 0, 0, 0, 0 }, behind = 0;
  for (int i = 0; i < 8; i++) {
    float p[3] = { (i & 1) ? c->bmax[0] : c->bmin[0], (i & 2) ? c->bmax[1] : c->bmin[1], (i & 4) ? c->bmax[2] : c->bmin[2] };
    float d[3] = { p[0] - cam[0], p[1] - cam[1], p[2] - cam[2] }; float x = dot3(d, cr), y = dot3(d, cu), z = dot3(d, cf);
    if (z < NEAR) behind++;
    float m = 8.f;
    if (focal * x + (W * 0.5f + m) * z < 0) out[0]++;
    if (-focal * x + (W * 0.5f + m) * z < 0) out[1]++;
    if (focal * y + (H * 0.5f + m) * z < 0) out[2]++;
    if (-focal * y + (H * 0.5f + m) * z < 0) out[3]++;
  }
  if (behind == 8) return 0;
  for (int k = 0; k < 4; k++) if (out[k] == 8) return 0;
  return 1;
}

/* ---------------- triangle assembly (with near clipping) ---------------- */
static inline void emit(int a, int b, int c, int m, int dst_add) {
  float x0 = SX[a], y0 = SY[a], x1 = SX[b], y1 = SY[b], x2 = SX[c], y2 = SY[c];
  float minx = fminf(x0, fminf(x1, x2)), maxx = fmaxf(x0, fmaxf(x1, x2)), miny = fminf(y0, fminf(y1, y2)), maxy = fmaxf(y0, fmaxf(y1, y2));
  if (maxx < 0 || minx >= W || maxy < 0 || miny >= H) return;
  double area = (double)(x1 - x0) * (y2 - y0) - (double)(x2 - x0) * (y1 - y0);
  if (fabs(area) < 1e-4) return;
  DTri t; t.a = a; t.b = b; t.c = c; t.m = m;
  t.x0 = minx < 0 ? 0 : (int)minx; t.x1 = maxx >= W ? W - 1 : (int)maxx; t.y0 = miny < 0 ? 0 : (int)miny; t.y1 = maxy >= H ? H - 1 : (int)maxy;
  t.lod = 0;
  if (((int)MAT[m][MT_FLAGS] & F_ATEST) && MAT[m][MT_TD] >= 0) {
    const Tex *tx = &TX[(int)MAT[m][MT_TD]]; const Vtx *va = &V[a], *vb = &V[b], *vc = &V[c];
    float ua = (vb->uv[0] - va->uv[0]) * (vc->uv[1] - va->uv[1]) - (vc->uv[0] - va->uv[0]) * (vb->uv[1] - va->uv[1]);
    float r = fabsf(ua) * tx->w * tx->h / (float)fabs(area); t.lod = r > 1e-9f ? 0.5f * log2f(r) : 0;
  }
  if (dst_add) { if (NATR < 200000) AT[NATR++] = t; } else DT[NDTR++] = t;
}
static int clip_vert(int a, int b, float zca, float zcb) {
  float t = (NEAR * 1.001f - zca) / (zcb - zca); int id = NV + NDV + nclip++;
  Vtx *o = &V[id]; const Vtx *p = &V[a], *q = &V[b];
  for (int k = 0; k < 3; k++) { o->p[k] = mixf(p->p[k], q->p[k], t); o->n[k] = mixf(p->n[k], q->n[k], t); o->t[k] = mixf(p->t[k], q->t[k], t); }
  o->uv[0] = mixf(p->uv[0], q->uv[0], t); o->uv[1] = mixf(p->uv[1], q->uv[1], t);
  for (int k = 0; k < 4; k++) o->c[k] = (uint8_t)mixf(p->c[k], q->c[k], t);
  o->ao = (uint8_t)mixf(p->ao, q->ao, t); o->hand = p->hand; project(o->p, &SX[id], &SY[id], &IW[id]);
  if (IW[id] <= 0) { IW[id] = 1.f / NEAR; SX[id] = W * 0.5f; SY[id] = H * 0.5f; }
  return id;
}
static void assemble(const TriIn *tr, uint32_t n) {
  for (uint32_t i = 0; i < n; i++) {
    int a = tr[i].a, b = tr[i].b, c = tr[i].c, m = tr[i].m; int add = ((int)MAT[m][MT_FLAGS]) & F_ADD;
    int ba = IW[a] <= 0, bb = IW[b] <= 0, bc = IW[c] <= 0, nb = ba + bb + bc;
    if (nb == 0) { emit(a, b, c, m, add); continue; }
    if (nb == 3 || nclip > MAXCLIP - 8) continue;
    int idx[3] = { a, b, c }, bh[3] = { ba, bb, bc }; float zc[3];
    for (int k = 0; k < 3; k++) { float d[3] = { V[idx[k]].p[0] - cam[0], V[idx[k]].p[1] - cam[1], V[idx[k]].p[2] - cam[2] }; zc[k] = dot3(d, cf); }
    int poly[4], np = 0;
    for (int k = 0; k < 3; k++) {
      int j = (k + 1) % 3;
      if (!bh[k]) poly[np++] = idx[k];
      if (bh[k] != bh[j]) poly[np++] = clip_vert(idx[k], idx[j], zc[k], zc[j]);
    }
    if (np >= 3) emit(poly[0], poly[1], poly[2], m, add);
    if (np == 4) emit(poly[0], poly[2], poly[3], m, add);
  }
}

/* ---------------- opaque rasteriser (band parallel) ---------------- */
static void raster_band(int by0, int by1) {
  for (int i = 0; i < NDTR; i++) {
    const DTri *t = &DT[i]; if (t->y1 < by0 || t->y0 >= by1) continue;
    double x0 = SX[t->a], y0 = SY[t->a], x1 = SX[t->b], y1 = SY[t->b], x2 = SX[t->c], y2 = SY[t->c];
    double area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0); double inv = 1.0 / area;
    double ia = IW[t->a], ib = IW[t->b], ic = IW[t->c];
    int atest = ((int)MAT[t->m][MT_FLAGS]) & F_ATEST; const Tex *tx = atest && MAT[t->m][MT_TD] >= 0 ? &TX[(int)MAT[t->m][MT_TD]] : NULL; float aref = MAT[t->m][MT_AREF];
    const Vtx *va = &V[t->a], *vb = &V[t->b], *vc = &V[t->c];
    int ys = t->y0 > by0 ? t->y0 : by0, ye = t->y1 < by1 - 1 ? t->y1 : by1 - 1, xs = t->x0, xe = t->x1;
    double dw0 = (y1 - y2) * inv, dw1 = (y2 - y0) * inv, dw2 = (y0 - y1) * inv;
    for (int y = ys; y <= ye; y++) {
      double py = y + 0.5, px = xs + 0.5;
      double w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv, w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv, w2 = ((x0 - px) * (y1 - py) - (x1 - px) * (y0 - py)) * inv;
      double v[3] = { w0, w1, w2 }, s[3] = { dw0, dw1, dw2 }; int lo = 0, hi = xe - xs;
      for (int k = 0; k < 3; k++) {
        if (fabs(s[k]) < 1e-14) { if (v[k] < -1e-9) { lo = 1; hi = 0; break; } }
        else { double r = (-1e-9 - v[k]) / s[k]; if (r > 1e7) r = 1e7; if (r < -1e7) r = -1e7; if (s[k] > 0) { int c = (int)ceil(r); if (c > lo) lo = c; } else { int f = (int)floor(r); if (f < hi) hi = f; } }
      }
      float *zb = ZB + (size_t)y * W; int *ib_ = IDB + (size_t)y * W;
      for (int i2 = lo; i2 <= hi; i2++) {
        double a = w0 + dw0 * i2, b = w1 + dw1 * i2, c = w2 + dw2 * i2; float z = (float)(a * ia + b * ib + c * ic); int x = xs + i2;
        if (z <= zb[x]) continue;
        if (tx) {
          double pa = a * ia, pb = b * ib, pc = c * ic, ps = pa + pb + pc; float u = (float)((pa * va->uv[0] + pb * vb->uv[0] + pc * vc->uv[0]) / ps), vv = (float)((pa * va->uv[1] + pb * vb->uv[1] + pc * vc->uv[1]) / ps), o[4];
          tex_sample(tx, u, vv, t->lod, o); if (o[3] < aref) continue;
        }
        zb[x] = z; ib_[x] = i + 1;
      }
    }
  }
}

/* ---------------- shadow maps ---------------- */
static void cascade_setup(Cascade *C, const float *c, float R, const float *ldir) {
  C->R = R; memcpy(C->c, c, 12); memcpy(C->l, ldir, 12);
  float h[3] = { 0, 1, 0 }; if (fabsf(ldir[1]) > 0.95f) { h[0] = 1; h[1] = 0; }
  cross3(h, C->l, C->r); norm3(C->r); cross3(C->l, C->r, C->u); C->on = 1;
}
static inline void lproj(const Cascade *C, const float *p, float *x, float *y, float *z) {
  float q[3] = { p[0] - C->c[0], p[1] - C->c[1], p[2] - C->c[2] }; float S = (float)C->S;
  *x = (dot3(q, C->r) / C->R * 0.5f + 0.5f) * S; *y = (dot3(q, C->u) / C->R * 0.5f + 0.5f) * S; *z = dot3(q, C->l);
}
static STri *SR; static int NSR; static size_t SRCAP;
static void sr_push(const Cascade *C, const TriIn *tr) {
  int S = C->S; if (((int)MAT[tr->m][MT_FLAGS]) & (F_ADD | F_NOSHADOW)) return;
  STri s; s.a = tr->a; s.b = tr->b; s.c = tr->c; s.m = tr->m; const int ids[3] = { s.a, s.b, s.c };
  float mnx = 1e9, mxx = -1e9, mny = 1e9, mxy = -1e9;
  for (int k = 0; k < 3; k++) { lproj(C, V[ids[k]].p, &s.sx[k], &s.sy[k], &s.sz[k]); mnx = fminf(mnx, s.sx[k]); mxx = fmaxf(mxx, s.sx[k]); mny = fminf(mny, s.sy[k]); mxy = fmaxf(mxy, s.sy[k]); }
  if (mxx < 0 || mnx >= S || mxy < 0 || mny >= S) return;
  s.x0 = mnx < 0 ? 0 : (int)mnx; s.x1 = mxx >= S ? S - 1 : (int)mxx; s.y0 = mny < 0 ? 0 : (int)mny; s.y1 = mxy >= S ? S - 1 : (int)mxy;
  if (NSR >= (int)SRCAP) { SRCAP *= 2; SR = realloc(SR, SRCAP * sizeof(STri)); } SR[NSR++] = s;
}
static void shadow_gather(const Cascade *C) {
  int S = C->S;
  for (uint32_t ci = 0; ci < NCH; ci++) {
    const Chunk *ch = &CH[ci]; float mn[2] = { 1e9, 1e9 }, mx[2] = { -1e9, -1e9 };
    for (int i = 0; i < 8; i++) { float p[3] = { (i & 1) ? ch->bmax[0] : ch->bmin[0], (i & 2) ? ch->bmax[1] : ch->bmin[1], (i & 4) ? ch->bmax[2] : ch->bmin[2] }; float x, y, z; lproj(C, p, &x, &y, &z); mn[0] = fminf(mn[0], x); mx[0] = fmaxf(mx[0], x); mn[1] = fminf(mn[1], y); mx[1] = fmaxf(mx[1], y); }
    if (mx[0] < 0 || mn[0] > S || mx[1] < 0 || mn[1] > S) continue;
    for (uint32_t i = 0; i < ch->ntri; i++) sr_push(C, &ST[ch->tri0 + i]);
  }
  for (uint32_t o = 0; o < NOBJ; o++) { if (!OVIS[o]) continue; for (uint32_t i = 0; i < OB[o].ntri; i++) sr_push(C, &DTI[OB[o].tri0 + i]); }
}
static void shadow_raster(Cascade *C) {
  int S = C->S; for (int i = 0; i < S * S; i++) C->d[i] = -1e9f;
  int nb = 32, bh = (S + nb - 1) / nb;
  #pragma omp parallel for schedule(dynamic, 1)
  for (int b = 0; b < nb; b++) {
    int by0 = b * bh, by1 = by0 + bh > S ? S : by0 + bh;
    for (int i = 0; i < NSR; i++) {
      const STri *t = &SR[i]; if (t->y1 < by0 || t->y0 >= by1) continue;
      double x0 = t->sx[0], y0 = t->sy[0], x1 = t->sx[1], y1 = t->sy[1], x2 = t->sx[2], y2 = t->sy[2];
      double area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0); if (fabs(area) < 1e-9) continue; double inv = 1.0 / area;
      int at = ((int)MAT[t->m][MT_FLAGS]) & F_ATEST; const Tex *tx = at && MAT[t->m][MT_TD] >= 0 ? &TX[(int)MAT[t->m][MT_TD]] : NULL; float aref = MAT[t->m][MT_AREF];
      double dw0 = (y1 - y2) * inv, dw1 = (y2 - y0) * inv, dw2 = (y0 - y1) * inv;
      int ys = t->y0 > by0 ? t->y0 : by0, ye = t->y1 < by1 - 1 ? t->y1 : by1 - 1;
      for (int y = ys; y <= ye; y++) {
        double py = y + 0.5, px = t->x0 + 0.5;
        double w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv, w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv, w2 = ((x0 - px) * (y1 - py) - (x1 - px) * (y0 - py)) * inv;
        double v[3] = { w0, w1, w2 }, s[3] = { dw0, dw1, dw2 }; int lo = 0, hi = t->x1 - t->x0;
        for (int k = 0; k < 3; k++) {
          if (fabs(s[k]) < 1e-14) { if (v[k] < -1e-7) { lo = 1; hi = 0; break; } }
          else { double r = (-1e-7 - v[k]) / s[k]; if (r > 1e7) r = 1e7; if (r < -1e7) r = -1e7; if (s[k] > 0) { int c = (int)ceil(r); if (c > lo) lo = c; } else { int f = (int)floor(r); if (f < hi) hi = f; } }
        }
        float *row = C->d + (size_t)y * S;
        for (int i2 = lo; i2 <= hi; i2++) {
          double a = w0 + dw0 * i2, bb = w1 + dw1 * i2, c = w2 + dw2 * i2; float z = (float)(a * t->sz[0] + bb * t->sz[1] + c * t->sz[2]); int x = t->x0 + i2;
          if (z <= row[x]) continue;
          if (tx) { float u = (float)(a * V[t->a].uv[0] + bb * V[t->b].uv[0] + c * V[t->c].uv[0]), vv = (float)(a * V[t->a].uv[1] + bb * V[t->b].uv[1] + c * V[t->c].uv[1]), o[4]; tex_sample(tx, u, vv, 1.2f, o); if (o[3] < aref) continue; }
          row[x] = z;
        }
      }
    }
  }
}
static float sm_tap(const Cascade *C, float fx, float fy, float zr) {
  int S = C->S; float gx = fx - 0.5f, gy = fy - 0.5f; int x0 = (int)floorf(gx), y0 = (int)floorf(gy); float ax = gx - x0, ay = gy - y0;
  if (x0 < 0 || y0 < 0 || x0 + 1 >= S || y0 + 1 >= S) return 1.f;
  const float *d = C->d; float l00 = d[y0*S + x0] <= zr, l10 = d[y0*S + x0 + 1] <= zr, l01 = d[(y0 + 1)*S + x0] <= zr, l11 = d[(y0 + 1)*S + x0 + 1] <= zr;
  return mixf(mixf(l00, l10, ax), mixf(l01, l11, ax), ay);
}
static int shadow_cas(int c, const float *P, const float *Ng, float ndl, float *res, float *edgef) {
  const Cascade *C = &CA[c]; if (!C->on) return 0;
  float texel = 2 * C->R / C->S; if (ndl < 0.05f) ndl = 0.05f; float tn = sqrtf(1 - ndl * ndl) / ndl; if (tn > 5) tn = 5;
  float q[3] = { P[0] + Ng[0] * texel * 1.4f, P[1] + Ng[1] * texel * 1.4f, P[2] + Ng[2] * texel * 1.4f }; float x, y, z; lproj(C, q, &x, &y, &z);
  float mg = 4; if (x < mg || y < mg || x > C->S - mg || y > C->S - mg) return 0;
  float zr = z + texel * (0.8f + 1.2f * tn);
  *res = sm_tap(C, x, y, zr) * 0.3f + 0.175f * (sm_tap(C, x + 1.1f, y + 0.4f, zr) + sm_tap(C, x - 1.1f, y - 0.4f, zr) + sm_tap(C, x + 0.4f, y - 1.1f, zr) + sm_tap(C, x - 0.4f, y + 1.1f, zr));
  float edge = fminf(fminf(x, C->S - x), fminf(y, C->S - y)); *edgef = sat((edge - mg) / (C->S * 0.07f)); return 1;
}
static float shadow_at(const float *P, const float *Ng, float ndl) {
  float s0, e0, s1, e1;
  if (shadow_cas(0, P, Ng, ndl, &s0, &e0)) { if (e0 >= 1.f) return s0; if (shadow_cas(1, P, Ng, ndl, &s1, &e1)) return mixf(s1, s0, e0); return mixf(1.f, s0, e0); }
  if (shadow_cas(1, P, Ng, ndl, &s1, &e1)) return mixf(1.f, s1, 0.35f + 0.65f * e1);
  return 1.f;
}

/* ---------------- sky ---------------- */
static void sky_color(const float *d, int clouds, float *o) {
  const float *zen = PRM + P_SKYZEN, *hor = PRM + P_SKYHOR, *glow = PRM + P_SKYGLOW, *sd = PRM + P_SUNDIR, *sc = PRM + P_SUNCOL;
  float h = d[1], mu = dot3(d, sd); float hh = sat(h);
  float tz = powf(hh, 0.42f);
  for (int k = 0; k < 3; k++) o[k] = mixf(hor[k], zen[k], tz);
  float below = sat(-h * 6.f); for (int k = 0; k < 3; k++) o[k] = mixf(o[k], PRM[P_FOGCOL + k] * 0.9f, below);
  float g1 = powf(fmaxf(mu, 0), 6.f) * 0.55f, g2 = powf(fmaxf(mu, 0), 48.f) * 1.2f, g3 = powf(fmaxf(mu, 0), 700.f) * 4.f;
  float hz = 1.f - tz * 0.5f; for (int k = 0; k < 3; k++) o[k] += glow[k] * (g1 * hz + g2 + g3);
  float stars = PRM[P_STARS];
  if (stars > 0.001f && h > 0.02f) {
    float s = 140.f; int ix = (int)floorf(d[0] / (h + 0.6f) * s), iy = (int)floorf(d[2] / (h + 0.6f) * s); float hv = hash2(ix, iy, 77);
    if (hv > 0.9965f) { float b = (hv - 0.9965f) * 280.f * stars * sat(h * 4); for (int k = 0; k < 3; k++) o[k] += b; }
  }
  if (clouds && h > 0.004f) {
    static const float alt[3] = { 1500.f, 3200.f, 7500.f }, scl[3] = { 7000.f, 9500.f, 15000.f };
    float sxz[2] = { sd[0], sd[2] }; float sl = sqrtf(sxz[0]*sxz[0] + sxz[1]*sxz[1]) + 1e-4f; sxz[0] /= sl; sxz[1] /= sl;
    float cov = PRM[P_CLOUDCOV];
    for (int l = 2; l >= 0; l--) {
      float t = (alt[l] - cam[1]) / h; float u = (cam[0] + d[0] * t) / scl[l] + PRM[P_CLOUDOFF] * (0.6f + l * 0.4f) + l * 0.37f, v = (cam[2] + d[2] * t) / scl[l] + PRM[P_CLOUDOFF + 1] * (0.6f + l * 0.4f);
      float dn = 0.74f * nzs(u, v) + 0.26f * nzs(u * 3.3f + 0.31f, v * 3.3f + 0.17f);
      float thr = 0.80f - cov * (0.40f - l * 0.05f);
      float dens = smooth(thr, thr + 0.26f, dn); if (dens < 0.003f) continue;
      float off = 0.012f * (1.f + (1.f - hh) * 2.f); float u2 = u + sxz[0] * off * (l == 0 ? 1.5f : 1.f), v2 = v + sxz[1] * off * (l == 0 ? 1.5f : 1.f);
      float dn2 = 0.74f * nzs(u2, v2) + 0.26f * nzs(u2 * 3.3f + 0.31f, v2 * 3.3f + 0.17f);
      float lit = sat(0.5f + (dn - dn2) * 9.f); float core = smooth(thr + 0.05f, thr + 0.45f, dn); lit *= 1.f - 0.62f * core; lit = lit * lit * (3.f - 2.f * lit);
      float sun_side = sat(0.35f + 0.65f * (mu * 0.5f + 0.5f)); lit = sat(lit * (0.45f + 0.75f * sun_side) + powf(fmaxf(mu, 0), 10.f) * 0.5f);
      float edge = 1.f - dens; float silver = powf(fmaxf(mu, 0), 5.f) * edge * edge * 1.6f;
      float fade = smooth(0.004f, 0.22f, h); float a = dens * (l == 2 ? 0.5f : 0.95f) * fade;
      for (int k = 0; k < 3; k++) {
        float cc = mixf(PRM[P_CLOUDSHD + k], PRM[P_CLOUDLIT + k], lit) + PRM[P_CLOUDLIT + k] * silver;
        float hazef = 1.f - fade; cc = mixf(cc, hor[k], hazef * 0.7f);
        o[k] = mixf(o[k], cc, a);
      }
    }
  }
  if (mu > 0.99965f && clouds) { float dk = smooth(0.99965f, 0.99985f, mu); for (int k = 0; k < 3; k++) o[k] += sc[k] * 22.f * dk; }
}

/* ---------------- surface shading ---------------- */
typedef struct { float P[3], N[3], T[3], uv[2], col[3], ao, hand; } Surf;
static inline void bary(const DTri *t, double px, double py, double *b) {
  double x0 = SX[t->a], y0 = SY[t->a], x1 = SX[t->b], y1 = SY[t->b], x2 = SX[t->c], y2 = SY[t->c];
  double inv = 1.0 / ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0));
  double w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv, w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv, w2 = 1.0 - w0 - w1;
  double a = w0 * IW[t->a], bb = w1 * IW[t->b], c = w2 * IW[t->c], s = a + bb + c; if (fabs(s) < 1e-20) s = 1e-20;
  b[0] = a / s; b[1] = bb / s; b[2] = c / s;
}
static inline void surf_at(const DTri *t, double px, double py, Surf *s, int full) {
  double b[3]; bary(t, px, py, b); const Vtx *v0 = &V[t->a], *v1 = &V[t->b], *v2 = &V[t->c];
  s->uv[0] = (float)(b[0]*v0->uv[0] + b[1]*v1->uv[0] + b[2]*v2->uv[0]); s->uv[1] = (float)(b[0]*v0->uv[1] + b[1]*v1->uv[1] + b[2]*v2->uv[1]);
  if (!full) return;
  for (int k = 0; k < 3; k++) {
    s->P[k] = (float)(b[0]*v0->p[k] + b[1]*v1->p[k] + b[2]*v2->p[k]); s->N[k] = (float)(b[0]*v0->n[k] + b[1]*v1->n[k] + b[2]*v2->n[k]); s->T[k] = (float)(b[0]*v0->t[k] + b[1]*v1->t[k] + b[2]*v2->t[k]);
    s->col[k] = (float)(b[0]*v0->c[k] + b[1]*v1->c[k] + b[2]*v2->c[k]) * (1.f / 255.f);
  }
  s->ao = (float)(b[0]*v0->ao + b[1]*v1->ao + b[2]*v2->ao) * (1.f / 255.f); s->hand = v0->hand > 127 ? -1.f : 1.f;
}
static void fog_apply(const float *P, float *c, const float *rd, float dist) {
  float dens = PRM[P_FOGDENS], k = PRM[P_FOGFALL], base = PRM[P_FOGBASE];
  float y0 = fmaxf(cam[1] - base, 0.f), y1 = fmaxf(P[1] - base, 0.f); float hf;
  if (k < 1e-5f) hf = 1.f; else if (fabsf((y1 - y0) * k) < 1e-3f) hf = expf(-k * y0); else hf = (expf(-k * y0) - expf(-k * y1)) / (k * (y1 - y0));
  if (hf < 0) hf = 0; float f = 1.f - expf(-dens * dist * hf); if (f > 0.985f) f = 0.985f;
  float mu = fmaxf(dot3(rd, PRM + P_SUNDIR), 0); float sc = powf(mu, 5.f) * PRM[P_FOGSUN];
  for (int i = 0; i < 3; i++) { float fc = PRM[P_FOGCOL + i] + PRM[P_SUNCOL + i] * sc * 0.35f; c[i] = mixf(c[i], fc, f); }
}
static void shade(int x, int y, const DTri *t, float *out) {
  Surf s; double px = x + 0.5, py = y + 0.5; surf_at(t, px, py, &s, 1);
  Surf sx, sy; surf_at(t, px + 1, py, &sx, 0); surf_at(t, px, py + 1, &sy, 0);
  const float *m = MAT[t->m]; int fl = (int)m[MT_FLAGS];
  float V3[3] = { cam[0] - s.P[0], cam[1] - s.P[1], cam[2] - s.P[2] }; float dist = sqrtf(dot3(V3, V3)) + 1e-6f; float rd[3] = { -V3[0] / dist, -V3[1] / dist, -V3[2] / dist }; float Vn[3] = { -rd[0], -rd[1], -rd[2] };
  float N[3] = { s.N[0], s.N[1], s.N[2] }; norm3(N);
  if (dot3(N, Vn) < 0) { N[0] = -N[0]; N[1] = -N[1]; N[2] = -N[2]; }
  float Ng[3] = { N[0], N[1], N[2] };
  float alb[3] = { 1, 1, 1 }, spmap = 1.f, emis[3] = { m[MT_EMIS], m[MT_EMIS + 1], m[MT_EMIS + 2] };
  if (m[MT_TD] >= 0) {
    const Tex *tx = &TX[(int)m[MT_TD]]; float dux = (sx.uv[0] - s.uv[0]) * tx->w, dvx = (sx.uv[1] - s.uv[1]) * tx->h, duy = (sy.uv[0] - s.uv[0]) * tx->w, dvy = (sy.uv[1] - s.uv[1]) * tx->h;
    float rx = dux*dux + dvx*dvx, ry = duy*duy + dvy*dvy; float lod = 0.5f * log2f(fmaxf(fmaxf(rx, ry), 1e-6f)); float o[4]; tex_sample(tx, s.uv[0], s.uv[1], lod, o);
    for (int k = 0; k < 3; k++) alb[k] = o[k] * o[k];
    if (m[MT_TN] >= 0) {
      const Tex *tn = &TX[(int)m[MT_TN]]; float l2 = lod + log2f((float)tn->w / tx->w + 1e-6f); float n4[4]; tex_sample(tn, s.uv[0], s.uv[1], l2, n4);
      float tx_ = (n4[0] * 2 - 1) * m[MT_NSTR], ty_ = (n4[1] * 2 - 1) * m[MT_NSTR]; spmap = n4[3];
      float T[3] = { s.T[0], s.T[1], s.T[2] }; float d = dot3(T, N); T[0] -= N[0]*d; T[1] -= N[1]*d; T[2] -= N[2]*d; norm3(T);
      float B[3]; cross3(N, T, B); B[0] *= s.hand; B[1] *= s.hand; B[2] *= s.hand;
      float nz = sqrtf(fmaxf(1.f - tx_*tx_ - ty_*ty_, 0.05f));
      for (int k = 0; k < 3; k++) N[k] = T[k] * tx_ + B[k] * ty_ + N[k] * nz; norm3(N);
    }
    if (fl & F_EMISDIF) { emis[0] *= alb[0]; emis[1] *= alb[1]; emis[2] *= alb[2]; }
  }
  if (fl & F_WATER) {
    float tt = PRM[P_TIME]; float u = s.P[0] * 0.045f + tt * 0.012f, v = s.P[2] * 0.045f - tt * 0.008f, e = 0.003f; float h0 = nzs(u, v), hx = nzs(u + e, v), hz = nzs(u, v + e);
    float u2 = s.P[0] * 0.21f - tt * 0.035f, v2 = s.P[2] * 0.19f + tt * 0.025f; float g0 = nzs(u2, v2), gx = nzs(u2 + e, v2), gz = nzs(u2, v2 + e);
    float nx = -((hx - h0) / e * 0.045f * 0.6f + (gx - g0) / e * 0.21f * 0.08f), nz2 = -((hz - h0) / e * 0.045f * 0.6f + (gz - g0) / e * 0.19f * 0.08f);
    N[0] = nx; N[1] = 1.f; N[2] = nz2; norm3(N); if (dot3(N, Vn) < 0.05f) { N[0] += Vn[0] * 0.2f; N[1] += Vn[1] * 0.2f; N[2] += Vn[2] * 0.2f; norm3(N); }
  }
  for (int k = 0; k < 3; k++) alb[k] *= m[MT_TINT + k] * s.col[k] * s.col[k];
  float col[3];
  if (fl & F_UNLIT) { for (int k = 0; k < 3; k++) col[k] = alb[k] + emis[k]; fog_apply(s.P, col, rd, dist); out[0] = col[0]; out[1] = col[1]; out[2] = col[2]; return; }
  const float *L = PRM + P_SUNDIR, *sunc = PRM + P_SUNCOL;
  float ndl_g = dot3(Ng, L), ndl = dot3(N, L);
  float sh = 1.f; int need_sh = !(fl & F_NOSHADOW) && ((ndl_g > -0.3f) || (fl & F_FOLIAGE));
  if (need_sh) sh = shadow_at(s.P, Ng, fmaxf(ndl_g, 0.05f));
  float gloss = m[MT_GLOSS], specs = m[MT_SPEC] * spmap, refl = m[MT_REFL];
  float diffk, Hh[3] = { L[0] + Vn[0], L[1] + Vn[1], L[2] + Vn[2] }; norm3(Hh);
  if (fl & F_SKIN) diffk = sat((ndl + 0.45f) / 1.45f); else if (fl & F_FOLIAGE) diffk = fmaxf(ndl, 0.f) * 0.85f + fmaxf(-ndl, 0.f) * 0.35f * m[MT_TRANS]; else diffk = fmaxf(ndl, 0.f);
  float sundiff = diffk * sh; if (!(fl & (F_FOLIAGE | F_SKIN)) && ndl_g < 0) sundiff *= sat(1.f + ndl_g * 3.f);
  float skyv = s.ao, hem = 0.5f + 0.5f * N[1]; float amb[3];
  for (int k = 0; k < 3; k++) { float a = mixf(PRM[P_AMBGND + k], PRM[P_AMBSKY + k], hem); amb[k] = mixf(PRM[P_AMBINT + k], a, skyv); }
  if (fl & F_FOLIAGE) { float cv = 0.65f + 0.35f * N[1]; for (int k = 0; k < 3; k++) amb[k] *= cv; }
  for (int k = 0; k < 3; k++) col[k] = alb[k] * (amb[k] + sunc[k] * sundiff);
  if (fl & F_SKIN) { float tt = (sat((ndl + 0.5f) / 1.5f) - sat(ndl)) * m[MT_SSS] * 0.9f; col[0] += alb[0] * sunc[0] * tt * sh; col[1] += alb[1] * sunc[1] * tt * 0.28f * sh; col[2] += alb[2] * sunc[2] * tt * 0.2f * sh; }
  float ndh = fmaxf(dot3(N, Hh), 0), ndv = fmaxf(dot3(N, Vn), 0); float fres = 0.04f + 0.96f * powf(1.f - ndv, 5.f);
  float norm_sp = (gloss + 8.f) * 0.0398f;
  if (specs > 0.001f && ndl_g > 0) { float sp = powf(ndh, gloss) * norm_sp * specs * sh * fmaxf(ndl, 0.f) * (0.35f + fres * 2.f); for (int k = 0; k < 3; k++) col[k] += sunc[k] * sp * mixf(1.f, alb[k] * 1.6f, refl); }
  for (int i = 0; i < NL; i++) {
    const float *lp = LT + i * 8; float d[3] = { lp[0] - s.P[0], lp[1] - s.P[1], lp[2] - s.P[2] }; float d2 = dot3(d, d), r = lp[6]; if (d2 >= r * r) continue;
    float id = 1.f / sqrtf(d2 + 1e-6f); float Ld[3] = { d[0] * id, d[1] * id, d[2] * id };
    float f = 1.f - d2 / (r * r); float att = f * f / (1.f + 0.05f * d2);
    float nl = dot3(N, Ld); float df = (fl & F_SKIN) ? sat((nl + 0.4f) / 1.4f) : fmaxf(nl, 0.f);
    if (fl & F_FOLIAGE) df = fmaxf(nl, 0.f) * 0.8f + fmaxf(-nl, 0.f) * 0.4f;
    float geo = dot3(Ng, Ld); if (geo < -0.05f && !(fl & F_FOLIAGE)) continue;
    float spl = 0.f; if (specs > 0.001f) { float Hl[3] = { Ld[0] + Vn[0], Ld[1] + Vn[1], Ld[2] + Vn[2] }; norm3(Hl); spl = powf(fmaxf(dot3(N, Hl), 0), gloss) * norm_sp * specs * fmaxf(nl, 0.f) * (0.3f + fres); }
    for (int k = 0; k < 3; k++) col[k] += lp[3 + k] * att * (alb[k] * df + spl * mixf(1.f, alb[k] * 1.5f, refl));
  }
  if (fl & F_FOLIAGE) { float bk = fmaxf(-ndl, 0.f) * m[MT_TRANS] * sh; for (int k = 0; k < 3; k++) col[k] += alb[k] * sunc[k] * bk * 0.9f * (0.5f + 0.5f * alb[1]); }
  if (m[MT_RIM] > 0.001f) {
    float rim = powf(1.f - ndv, 3.f) * m[MT_RIM]; float back = sat(0.35f + 0.65f * dot3(N, L) + 0.25f);
    for (int k = 0; k < 3; k++) col[k] += rim * (PRM[P_AMBSKY + k] * 1.6f * mixf(0.4f, 1.f, skyv) + sunc[k] * 0.55f * sat(dot3(Vn, L) * -0.5f + 0.5f) * back * (0.4f + 0.6f * sh));
  }
  if (refl > 0.001f || (fl & F_WATER)) {
    float Rr[3]; float dn = 2.f * dot3(N, rd); for (int k = 0; k < 3; k++) Rr[k] = rd[k] - dn * N[k]; if (Rr[1] < 0.02f && !(fl & F_WATER)) Rr[1] = 0.02f; if (Rr[1] < 0.004f) Rr[1] = 0.004f; norm3(Rr);
    float env[3]; sky_color(Rr, (fl & F_WATER) ? 1 : 0, env);
    float e = (fl & F_WATER) ? sat(fres * 1.1f + 0.03f) : refl * (0.15f + 0.85f * fres) * (0.4f + 0.6f * skyv);
    for (int k = 0; k < 3; k++) { col[k] += env[k] * e * ((fl & F_WATER) ? 1.f : mixf(1.f, alb[k] * 1.4f, 0.6f)); }
    if (fl & F_WATER) for (int k = 0; k < 3; k++) col[k] += PRM[P_WATER + k] * (1.f - e) * (0.6f + 0.4f * sat(L[1] * 2.f));
  }
  for (int k = 0; k < 3; k++) col[k] += emis[k];
  fog_apply(s.P, col, rd, dist);
  out[0] = col[0]; out[1] = col[1]; out[2] = col[2];
}

/* ---------------- additive 3D (light shafts) and sprites ---------------- */
static void add_band(int by0, int by1) {
  for (int i = 0; i < NATR; i++) {
    const DTri *t = &AT[i]; if (t->y1 < by0 || t->y0 >= by1) continue; const float *m = MAT[t->m];
    double x0 = SX[t->a], y0 = SY[t->a], x1 = SX[t->b], y1 = SY[t->b], x2 = SX[t->c], y2 = SY[t->c]; double inv = 1.0 / ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0));
    int ys = t->y0 > by0 ? t->y0 : by0, ye = t->y1 < by1 - 1 ? t->y1 : by1 - 1;
    for (int y = ys; y <= ye; y++) for (int x = t->x0; x <= t->x1; x++) {
      double px = x + 0.5, py = y + 0.5; double w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv, w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv, w2 = 1.0 - w0 - w1;
      if (w0 < 0 || w1 < 0 || w2 < 0) continue; float z = (float)(w0 * IW[t->a] + w1 * IW[t->b] + w2 * IW[t->c]); if (z < ZB[(size_t)y * W + x]) continue;
      double b[3]; bary(t, px, py, b); const Vtx *v0 = &V[t->a], *v1 = &V[t->b], *v2 = &V[t->c];
      float u = (float)(b[0]*v0->uv[0] + b[1]*v1->uv[0] + b[2]*v2->uv[0]), v = (float)(b[0]*v0->uv[1] + b[1]*v1->uv[1] + b[2]*v2->uv[1]);
      float prof = powf(fmaxf(1.f - fabsf(2 * u - 1), 0.f), 1.6f) * powf(fmaxf(1.f - v, 0.f), 1.3f) * smooth(0.f, 0.08f, v) * m[MT_ALPHA];
      float *c = COL + ((size_t)y * W + x) * 3; for (int k = 0; k < 3; k++) c[k] += m[MT_TINT + k] * prof;
    }
  }
}
typedef struct { float sx, sy, iw, rad, r, g, b, a, rot, stretch, extra; int type; } PSpr;
static PSpr *PS; static int NPS;
static void sprite_band(int by0, int by1) {
  for (int i = 0; i < NPS; i++) {
    const PSpr *s = &PS[i]; float ext = s->rad * (s->type == 1 ? 1.3f : 1.f) * fmaxf(s->stretch, 1.f) * 1.45f + 2;
    int ys = (int)fmaxf(s->sy - ext, by0), ye = (int)fminf(s->sy + ext, by1 - 1), xs = (int)fmaxf(s->sx - ext, 0), xe = (int)fminf(s->sx + ext, W - 1);
    float cs = cosf(s->rot), sn = sinf(s->rot);
    for (int y = ys; y <= ye; y++) for (int x = xs; x <= xe; x++) {
      size_t idx = (size_t)y * W + x; if (s->iw < ZB[idx] * 0.9992f) continue;
      float dx = (x + 0.5f - s->sx) / s->rad, dy = (y + 0.5f - s->sy) / s->rad; float u = dx * cs + dy * sn, v = -dx * sn + dy * cs; u /= fmaxf(s->stretch, 1.f);
      float *c = COL + idx * 3; float I = 0, A = 0;
      switch (s->type) {
        case 0: I = expf(-(u*u + v*v) * 5.f); break;
        case 1: { float r2 = u*u + v*v; I = expf(-r2 * 40.f) * 1.6f + (expf(-fabsf(u) * 14.f) * expf(-v*v * 600.f) + expf(-fabsf(v) * 14.f) * expf(-u*u * 600.f)) * 0.9f * (r2 < 1.f ? 1.f - r2 : 0.f); } break;
        case 2: { float e = u*u + (v / 0.55f) * (v / 0.55f); if (e < 1.f) { A = s->a * smooth(1.f, 0.7f, e); float sh = 0.75f + 0.25f * u; c[0] = mixf(c[0], s->r * sh, A); c[1] = mixf(c[1], s->g * sh, A); c[2] = mixf(c[2], s->b * sh, A); } } break;
        case 3: { float yy = -dy; float h = (yy + 0.35f) / 1.3f; if (h > 0 && h < 1) { float sway = sinf(s->rot * 7.f + h * 3.f) * 0.12f * h; float wd = (1.f - h) * powf(h * 3.2f, 0.7f) * 0.55f; float ux = dx - sway; float q = fabsf(ux) / fmaxf(wd, 0.02f); if (q < 1.f) { float core = (1.f - q); float If = core * core * (1.f - h * 0.5f) * 2.4f; float hot = smooth(0.7f, 0.0f, h) * core; c[0] += (s->r * If + hot * 1.4f) * s->a; c[1] += (s->g * If + hot * 1.2f) * s->a; c[2] += (s->b * If + hot * 0.8f) * s->a; } } } break;
        case 4: { float r2 = u*u + v*v; A = s->a * expf(-r2 * 3.2f); if (A > 0.003f) { c[0] = mixf(c[0], s->r, A); c[1] = mixf(c[1], s->g, A); c[2] = mixf(c[2], s->b, A); } } break;
        case 5: { float r = sqrtf(u*u + v*v); I = expf(-(r - 0.85f) * (r - 0.85f) * 260.f) * 1.3f; } break;
        case 6: { float r = sqrtf(u*u + v*v); float an = atan2f(v, u); I = expf(-(r - 0.92f) * (r - 0.92f) * 700.f) + expf(-(r - 0.78f) * (r - 0.78f) * 900.f) * 0.8f + expf(-(r - 0.35f) * (r - 0.35f) * 500.f) * 0.7f;
          float tick = powf(fmaxf(cosf(an * 12.f), 0.f), 18.f) * smooth(0.5f, 0.55f, r) * smooth(0.78f, 0.74f, r); float star = expf(-fabsf(fabsf(r * cosf(fmodf(an + 6.2832f, 2.0944f) - 1.047f)) - 0.55f) * 60.f) * (r < 0.8f ? 1.f : 0.f) * smooth(0.f, 0.2f, r);
          I += tick * 0.9f + star * 0.6f; } break;
      }
      if (I > 0.001f) { c[0] += s->r * I * s->a; c[1] += s->g * I * s->a; c[2] += s->b * I * s->a; }
    }
  }
}

/* ---------------- post ---------------- */
static void blur_pass(const float *src, float *dst, int w, int h, int rad, int vert) {
  #pragma omp parallel for
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
    float a[3] = { 0, 0, 0 }, ws = 0;
    for (int k = -rad; k <= rad; k++) { int xx = vert ? x : x + k, yy = vert ? y + k : y; if (xx < 0) xx = 0; if (xx >= w) xx = w - 1; if (yy < 0) yy = 0; if (yy >= h) yy = h - 1; float wt = expf(-(float)(k * k) / (0.5f * rad * rad + 0.5f)); const float *p = src + ((size_t)yy * w + xx) * 3; a[0] += p[0] * wt; a[1] += p[1] * wt; a[2] += p[2] * wt; ws += wt; }
    float *d = dst + ((size_t)y * w + x) * 3; d[0] = a[0] / ws; d[1] = a[1] / ws; d[2] = a[2] / ws;
  }
}
static void down2(const float *src, int w, int h, float *dst, int thr, float th) {
  int nw = w / 2, nh = h / 2;
  #pragma omp parallel for
  for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) {
    float a[3] = { 0, 0, 0 };
    for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) { const float *p = src + ((size_t)(y * 2 + j) * w + x * 2 + i) * 3; float c[3] = { p[0], p[1], p[2] };
      if (thr) { float l = fmaxf(c[0], fmaxf(c[1], c[2])); float k = fmaxf(l - th, 0.f) / fmaxf(l, 1e-4f); c[0] *= k; c[1] *= k; c[2] *= k; } a[0] += c[0]; a[1] += c[1]; a[2] += c[2]; }
    float *d = dst + ((size_t)y * nw + x) * 3; d[0] = a[0] * .25f; d[1] = a[1] * .25f; d[2] = a[2] * .25f;
  }
}
static inline void samp_bilin(const float *img, int w, int h, float fx, float fy, float *o) {
  fx -= 0.5f; fy -= 0.5f; int x0 = (int)floorf(fx), y0 = (int)floorf(fy); float ax = fx - x0, ay = fy - y0; int x1 = x0 + 1, y1 = y0 + 1;
  x0 = x0 < 0 ? 0 : (x0 >= w ? w - 1 : x0); x1 = x1 < 0 ? 0 : (x1 >= w ? w - 1 : x1); y0 = y0 < 0 ? 0 : (y0 >= h ? h - 1 : y0); y1 = y1 < 0 ? 0 : (y1 >= h ? h - 1 : y1);
  const float *p00 = img + ((size_t)y0 * w + x0) * 3, *p10 = img + ((size_t)y0 * w + x1) * 3, *p01 = img + ((size_t)y1 * w + x0) * 3, *p11 = img + ((size_t)y1 * w + x1) * 3;
  for (int k = 0; k < 3; k++) o[k] = mixf(mixf(p00[k], p10[k], ax), mixf(p01[k], p11[k], ax), ay);
}
static float *BL[5], *BT[5];
static void post_process(void) {
  float A = PRM[P_APERT], foc = PRM[P_FOCUS];
  if (A > 1e-5f) {
    #pragma omp parallel for
    for (int i = 0; i < W * H; i++) { float zc = ZB[i] > 1e-9f ? 1.f / ZB[i] : 1e5f; float c = A * focal * fabsf(1.f / foc - 1.f / zc); COC[i] = c > 16.f ? 16.f : c; }
    #pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
      size_t i = (size_t)y * W + x; float c = COC[i]; float *o = COL2 + i * 3;
      if (c < 0.6f) { o[0] = COL[i*3]; o[1] = COL[i*3+1]; o[2] = COL[i*3+2]; continue; }
      float a[3] = { COL[i*3], COL[i*3+1], COL[i*3+2] }, ws = 1.f; const int N = 22;
      for (int k = 0; k < N; k++) {
        float r = c * sqrtf((k + 0.5f) / N), th = k * 2.39996f; int xx = x + (int)lrintf(r * cosf(th)), yy = y + (int)lrintf(r * sinf(th)); if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
        size_t j = (size_t)yy * W + xx; float cj = COC[j]; float wt = cj >= r * 0.8f ? 1.f : 0.08f; const float *p = COL + j * 3; a[0] += p[0] * wt; a[1] += p[1] * wt; a[2] += p[2] * wt; ws += wt;
      }
      o[0] = a[0] / ws; o[1] = a[1] / ws; o[2] = a[2] / ws;
    }
    memcpy(COL, COL2, sizeof(float) * W * H * 3);
  }
  float bl = PRM[P_BLOOM]; int bw[5], bh[5]; bw[0] = W; bh[0] = H;
  down2(COL, W, H, BL[1], 1, PRM[P_BLOOMTH]); bw[1] = W / 2; bh[1] = H / 2;
  for (int l = 2; l < 5; l++) { down2(BL[l - 1], bw[l - 1], bh[l - 1], BL[l], 0, 0); bw[l] = bw[l - 1] / 2; bh[l] = bh[l - 1] / 2; }
  for (int l = 1; l < 5; l++) { int r = 3 + l * 2; blur_pass(BL[l], BT[l], bw[l], bh[l], r, 0); blur_pass(BT[l], BL[l], bw[l], bh[l], r, 1); }
  float gr = PRM[P_GODRAY]; float sdv[3] = { PRM[P_SUNDIR], PRM[P_SUNDIR + 1], PRM[P_SUNDIR + 2] }; float szc = dot3(sdv, cf); float ssx = 0, ssy = 0; int dogr = 0;
  if (gr > 0.001f && szc > 0.05f) { ssx = W * 0.5f + focal * dot3(sdv, cr) / szc; ssy = H * 0.5f - focal * dot3(sdv, cu) / szc; dogr = 1; }
  float *GR = NULL; int gw = W / 4, gh = H / 4;
  if (dogr) {
    float *mask = BT[0];
    #pragma omp parallel for
    for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
      float a = 0; for (int j = 0; j < 4; j += 2) for (int i = 0; i < 4; i += 2) { size_t id = (size_t)(y * 4 + j) * W + x * 4 + i; if (IDB[id] == 0) { const float *c = COL + id * 3; float l = fmaxf(c[0], fmaxf(c[1], c[2])); a += fminf(fmaxf(l - 0.35f, 0), 4.f) * 0.25f; } }
      mask[y * gw + x] = a;
    }
    GR = BT[0] + (size_t)gw * gh; float cx = ssx / 4.f, cy = ssy / 4.f;
    #pragma omp parallel for
    for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
      float dx = (cx - x) / 36.f, dy = (cy - y) / 36.f; float px = x + 0.5f, py = y + 0.5f, acc = 0, wgt = 1.f;
      for (int k = 0; k < 36; k++) { px += dx; py += dy; int ix = (int)px, iy = (int)py; if (ix < 0 || iy < 0 || ix >= gw || iy >= gh) { wgt *= 0.9f; continue; } acc += mask[iy * gw + ix] * wgt; wgt *= 0.94f; }
      GR[y * gw + x] = acc / 36.f;
    }
  }
  static const float bwts[5] = { 0, 0.34f, 0.3f, 0.26f, 0.22f };
  float expo = PRM[P_EXPO], vig = PRM[P_VIG], sat_ = PRM[P_SAT], contr = PRM[P_CONTR], fade = PRM[P_FADE];
  uint8_t *LDR = (uint8_t *)COL2;
  #pragma omp parallel for schedule(dynamic, 16)
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
    float c[3]; const float *p = COL + ((size_t)y * W + x) * 3; c[0] = p[0]; c[1] = p[1]; c[2] = p[2];
    for (int l = 1; l < 5; l++) { float o[3]; samp_bilin(BL[l], bw[l], bh[l], (x + 0.5f) * bw[l] / W, (y + 0.5f) * bh[l] / H, o); for (int k = 0; k < 3; k++) c[k] += o[k] * bwts[l] * bl; }
    if (dogr) { float fx = (x + 0.5f) / 4.f - 0.5f, fy = (y + 0.5f) / 4.f - 0.5f; int x0 = (int)fx, y0 = (int)fy; if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0; if (x0 >= gw - 1) x0 = gw - 2; if (y0 >= gh - 1) y0 = gh - 2; float ax = fx - x0, ay = fy - y0; if (ax < 0) ax = 0; if (ax > 1) ax = 1; if (ay < 0) ay = 0; if (ay > 1) ay = 1;
      float o = mixf(mixf(GR[y0*gw + x0], GR[y0*gw + x0 + 1], ax), mixf(GR[(y0+1)*gw + x0], GR[(y0+1)*gw + x0 + 1], ax), ay);
      for (int k = 0; k < 3; k++) c[k] += (PRM[P_SUNCOL + k] * 0.6f + 0.4f) * o * gr; }
    float rx = (x + 0.5f) / W * 2 - 1, ry = (y + 0.5f) / H * 2 - 1; float vg = 1.f - vig * (rx * rx * 0.55f + ry * ry * 0.9f); if (vg < 0) vg = 0;
    for (int k = 0; k < 3; k++) { float v = c[k] * expo * vg; v = (v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f); if (v < 0) v = 0; if (v > 1) v = 1; c[k] = v; }
    float lum = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
    for (int k = 0; k < 3; k++) { float v = lum + (c[k] - lum) * sat_; v = v * PRM[P_GAIN + k] + PRM[P_LIFT + k] * (1.f - v); v = 0.5f + (v - 0.5f) * contr; if (v < 0) v = 0; if (v > 1) v = 1; v = sqrtf(v); v *= fade; c[k] = v; }
    uint8_t *o = LDR + ((size_t)y * W + x) * 3; o[0] = (uint8_t)(c[0] * 255.f + 0.5f); o[1] = (uint8_t)(c[1] * 255.f + 0.5f); o[2] = (uint8_t)(c[2] * 255.f + 0.5f);
  }
}
static inline float luma8(const uint8_t *p) { return (p[0] * 0.299f + p[1] * 0.587f + p[2] * 0.114f) * (1.f / 255.f); }
static void fxaa_and_resolve(uint8_t *out) {
  uint8_t *src = (uint8_t *)COL2; uint8_t *aa = (uint8_t *)COL;
  #pragma omp parallel for schedule(dynamic, 16)
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
    const uint8_t *c = src + ((size_t)y * W + x) * 3; uint8_t *o = aa + ((size_t)y * W + x) * 3;
    int xm = x > 0 ? x - 1 : x, xp = x < W - 1 ? x + 1 : x, ym = y > 0 ? y - 1 : y, yp = y < H - 1 ? y + 1 : y;
    float lC = luma8(c), lN = luma8(src + ((size_t)ym * W + x) * 3), lS = luma8(src + ((size_t)yp * W + x) * 3), lW = luma8(src + ((size_t)y * W + xm) * 3), lE = luma8(src + ((size_t)y * W + xp) * 3);
    float lNW = luma8(src + ((size_t)ym * W + xm) * 3), lNE = luma8(src + ((size_t)ym * W + xp) * 3), lSW = luma8(src + ((size_t)yp * W + xm) * 3), lSE = luma8(src + ((size_t)yp * W + xp) * 3);
    float mn = fminf(lC, fminf(fminf(lN, lS), fminf(lW, lE))), mx = fmaxf(lC, fmaxf(fmaxf(lN, lS), fmaxf(lW, lE)));
    if (mx - mn < fmaxf(0.03f, mx * 0.12f)) { o[0] = c[0]; o[1] = c[1]; o[2] = c[2]; continue; }
    float dx = -((lNW + lNE) - (lSW + lSE)), dy = ((lNW + lSW) - (lNE + lSE));
    float red = fmaxf((lNW + lNE + lSW + lSE) * 0.25f * 0.25f, 1.f / 128.f); float rcp = 1.f / (fminf(fabsf(dx), fabsf(dy)) + red); dx *= rcp; dy *= rcp; dx = fmaxf(fminf(dx, 8.f), -8.f); dy = fmaxf(fminf(dy, 8.f), -8.f);
    float acc[3] = { 0, 0, 0 }, acc2[3] = { 0, 0, 0 };
    const float offs[4] = { -0.5f, -1.f / 6.f, 1.f / 6.f, 0.5f };
    for (int k = 0; k < 4; k++) { float fx = x + 0.5f + dx * offs[k], fy = y + 0.5f + dy * offs[k]; int ix = (int)fminf(fmaxf(fx, 0), W - 1), iy = (int)fminf(fmaxf(fy, 0), H - 1); const uint8_t *p = src + ((size_t)iy * W + ix) * 3; for (int j = 0; j < 3; j++) { if (k == 1 || k == 2) acc[j] += p[j] * 0.5f; else acc2[j] += p[j] * 0.25f; } }
    float rB[3] = { acc[0] * 0.5f + acc2[0], acc[1] * 0.5f + acc2[1], acc[2] * 0.5f + acc2[2] }; float lB = (rB[0] * 0.299f + rB[1] * 0.587f + rB[2] * 0.114f) / 255.f;
    const float *r = (lB < mn || lB > mx) ? acc : rB; for (int j = 0; j < 3; j++) o[j] = (uint8_t)fminf(r[j] + 0.5f, 255.f);
  }
  if (W == OW && H == OH) { memcpy(out, aa, (size_t)W * H * 3); return; }
  #pragma omp parallel for
  for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) {
    float acc[3] = { 0, 0, 0 };
    for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
      float fx = (x + 0.25f + 0.5f * i) * W / OW - 0.5f, fy = (y + 0.25f + 0.5f * j) * H / OH - 0.5f; int x0 = (int)floorf(fx), y0 = (int)floorf(fy); float ax = fx - x0, ay = fy - y0;
      int x1 = x0 + 1 >= W ? W - 1 : x0 + 1, y1 = y0 + 1 >= H ? H - 1 : y0 + 1; if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
      for (int k = 0; k < 3; k++) acc[k] += mixf(mixf(aa[((size_t)y0*W + x0)*3 + k], aa[((size_t)y0*W + x1)*3 + k], ax), mixf(aa[((size_t)y1*W + x0)*3 + k], aa[((size_t)y1*W + x1)*3 + k], ax), ay) * 0.25f;
    }
    uint8_t *o = out + ((size_t)y * OW + x) * 3; o[0] = (uint8_t)(acc[0] + 0.5f); o[1] = (uint8_t)(acc[1] + 0.5f); o[2] = (uint8_t)(acc[2] + 0.5f);
  }
}

/* ---------------- frame ---------------- */
static int read_frame(void) {
  int32_t mg; if (fread(&mg, 4, 1, stdin) != 1) return 0; if (mg != 0x314d5246) { fprintf(stderr, "bad frame magic\n"); return 0; }
  rd(PRM, sizeof(float) * P_COUNT, stdin); int32_t n; rd(&n, 4, stdin); NL = n; if (n > 128) { fprintf(stderr, "too many lights\n"); exit(2); } rd(LT, 32 * n, stdin);
  rd(&n, 4, stdin); if ((uint32_t)n > NPAL) { fprintf(stderr, "palette overflow\n"); exit(2); } rd(PAL, sizeof(float) * 12 * n, stdin);
  rd(&n, 4, stdin); rd(OVIS, ((n + 3) / 4) * 4, stdin); rd(&n, 4, stdin); if (n > 20000) { fprintf(stderr, "too many sprites\n"); exit(2); } NSPR = n; rd(SPR, sizeof(float) * 12 * n, stdin); return 1;
}
int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: render world.bin OUTW OUTH INTW\n"); return 1; }
  OW = atoi(argv[2]); OH = atoi(argv[3]); W = atoi(argv[4]); H = (int)lroundf((float)W * OH / OW); W &= ~7; H &= ~7;
  load_world(argv[1]); init_noise();
  size_t npx = (size_t)W * H; ZB = malloc(4 * npx); IDB = malloc(4 * npx); COL = malloc(12 * npx); COL2 = malloc(12 * npx); COC = malloc(4 * npx); PS = malloc(sizeof(PSpr) * 20000);
  { int w = W, h = H; for (int l = 1; l < 5; l++) { w /= 2; h /= 2; BL[l] = malloc(12 * (size_t)w * h + 64); BT[l] = malloc(12 * (size_t)w * h + 64); } BT[0] = malloc(sizeof(float) * (size_t)(W / 4) * (H / 4) * 3); }
  for (int c = 0; c < 2; c++) { CA[c].S = 2048; CA[c].d = malloc(sizeof(float) * 2048 * 2048); } SRCAP = 1 << 20; SR = malloc(SRCAP * sizeof(STri));
  uint8_t *outbuf = malloc((size_t)OW * OH * 3); int frame = 0;
  while (read_frame()) {
    double t0 = omp_get_wtime();
    memcpy(cam, PRM + P_CAMPOS, 12); memcpy(cf, PRM + P_CAMFWD, 12); norm3(cf); float up[3]; memcpy(up, PRM + P_CAMUP, 12); cross3(cf, up, cr); norm3(cr); cross3(cr, cf, cu);
    focal = (H * 0.5f) / tanf(PRM[P_FOV] * 0.5f * 3.14159265f / 180.f);
    #pragma omp parallel for schedule(dynamic, 1)
    for (uint32_t o = 0; o < NOBJ; o++) {
      if (!OVIS[o]) continue;
      for (uint32_t v = OB[o].v0; v < OB[o].v0 + OB[o].nv; v++) {
        const DVtx *s = &DV[v]; Vtx *d = &V[NV + v]; float M[12] = { 0 };
        for (int k = 0; k < 4; k++) { float w = s->bw[k]; if (w > 0) { const float *pm = PAL + 12 * s->bi[k]; for (int j = 0; j < 12; j++) M[j] += w * pm[j]; } }
        const float *p = s->v.p, *n = s->v.n, *t = s->v.t;
        for (int r = 0; r < 3; r++) { d->p[r] = M[r*4]*p[0] + M[r*4+1]*p[1] + M[r*4+2]*p[2] + M[r*4+3]; d->n[r] = M[r*4]*n[0] + M[r*4+1]*n[1] + M[r*4+2]*n[2]; d->t[r] = M[r*4]*t[0] + M[r*4+1]*t[1] + M[r*4+2]*t[2]; }
        norm3(d->n); norm3(d->t); d->uv[0] = s->v.uv[0]; d->uv[1] = s->v.uv[1]; memcpy(d->c, s->v.c, 4); d->ao = s->v.ao; d->hand = s->v.hand;
      }
    }
    double t1 = omp_get_wtime(); nclip = 0; NDTR = 0; NATR = 0;
    uint8_t *vis = malloc(NCH + 1);
    for (uint32_t c = 0; c < NCH; c++) vis[c] = chunk_visible(&CH[c]);
    #pragma omp parallel for schedule(dynamic, 4)
    for (uint32_t c = 0; c < NCH; c++) if (vis[c]) for (uint32_t v = CH[c].v0; v < CH[c].v0 + CH[c].nv; v++) project(V[v].p, &SX[v], &SY[v], &IW[v]);
    #pragma omp parallel for schedule(dynamic, 1)
    for (uint32_t o = 0; o < NOBJ; o++) if (OVIS[o]) for (uint32_t v = OB[o].v0; v < OB[o].v0 + OB[o].nv; v++) project(V[NV + v].p, &SX[NV + v], &SY[NV + v], &IW[NV + v]);
    for (uint32_t c = 0; c < NCH; c++) if (vis[c]) assemble(ST + CH[c].tri0, CH[c].ntri);
    for (uint32_t o = 0; o < NOBJ; o++) if (OVIS[o]) assemble(DTI + OB[o].tri0, OB[o].ntri);
    free(vis);
    for (size_t i = 0; i < npx; i++) { ZB[i] = 0.f; IDB[i] = 0; }
    int nb = H / 8; double t2 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < nb; b++) raster_band(b * 8, b * 8 + 8);
    double t3 = omp_get_wtime();
    float L[3] = { PRM[P_SUNDIR], PRM[P_SUNDIR + 1], PRM[P_SUNDIR + 2] }; norm3(L); memcpy(PRM + P_SUNDIR, L, 12);
    for (int c = 0; c < 2; c++) { float R = PRM[c ? P_SH1R : P_SH0R]; CA[c].on = 0; if (R > 0.5f && PRM[P_SUNCOL] + PRM[P_SUNCOL + 1] + PRM[P_SUNCOL + 2] > 0.01f) { cascade_setup(&CA[c], PRM + (c ? P_SH1C : P_SH0C), R, L); NSR = 0; shadow_gather(&CA[c]); shadow_raster(&CA[c]); } }
    double t4 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic, 4)
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
      size_t i = (size_t)y * W + x; float *c = COL + i * 3;
      if (IDB[i] == 0) {
        float u = (x + 0.5f - W * 0.5f) / focal, v = -(y + 0.5f - H * 0.5f) / focal; float d[3]; for (int k = 0; k < 3; k++) d[k] = cf[k] + cr[k] * u + cu[k] * v; norm3(d); sky_color(d, 1, c); ZB[i] = 0; continue;
      }
      shade(x, y, &DT[IDB[i] - 1], c);
    }
    double t5 = omp_get_wtime();
    NPS = 0;
    for (int i = 0; i < NSPR; i++) {
      const float *s = SPR + i * 12; float sx, sy, iw; project(s, &sx, &sy, &iw); if (iw <= 0) continue; float rad = s[3] * focal * iw; if (rad < 0.4f) continue; if (rad > 900) rad = 900;
      PSpr *p = &PS[NPS++]; p->sx = sx; p->sy = sy; p->iw = iw; p->rad = rad; p->r = s[4]; p->g = s[5]; p->b = s[6]; p->a = s[7]; p->type = (int)s[8]; p->rot = s[9]; p->stretch = s[10]; p->extra = s[11];
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < nb; b++) { add_band(b * 8, b * 8 + 8); sprite_band(b * 8, b * 8 + 8); }
    post_process();
    fxaa_and_resolve(outbuf);
    fwrite(outbuf, 1, (size_t)OW * OH * 3, stdout); fflush(stdout);
    double t6 = omp_get_wtime();
    fprintf(stderr, "frame %d: %.2fs (skin+proj %.2f setup %.2f raster %.2f shadow %.2f shade %.2f post %.2f) tris %d\n", frame, t6 - t0, t2 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, NDTR);
    frame++;
  }
  return 0;
}
