/* CPU row kernel: momenta -> the kernel's (mass, q, angle) arrays.
 *
 * A NEW standalone kernel (own source, own library, own wrapper): no existing
 * kernel is touched.  It evaluates the same per-event stage the numpy path
 * (`pwa_event_data_tree` + `decay_angles_vectorized`) does, driven by a PLAN of
 * indices only — no particle names, no per-topology code:
 *
 *   ch0/ch1[]        per node: child = local leaf slot (>=0) or node (-1-child)
 *   sub_*[]          per node: the members whose 4-momenta are boosted entering
 *                    it (leaves and nodes, ALWAYS in local slots)
 *   leaf[]           per topology: the chain's leaf order, as final-state columns
 *   var_vertex/kind  per angle column: which vertex, phi or theta
 *   phi_mix          per topology: the ONE phi column that also adds phi_1
 *                    (a spinless sibling topology), or -1
 *   blk_order/cp     per identical/CP block: the column permutation and parity
 *
 * Conventions reproduced EXACTLY from the numpy path: the CM boost, the child
 * triad (`child_xz`) with its degenerate reference axis, the two-body |p| with
 * the `max(M, m1+m2)` threshold clamp, and every fallback (`z1 -> q1 -> zhat`,
 * `z1b -> -z1`).
 *
 * OpenMP over events; each thread uses its own stack scratch.
 */
#include <math.h>
#include <string.h>

#define KIN_MAX_FINALS 24
#define KIN_MAX_NODES 24

typedef struct {
    int n_finals, n_topo, n_decay, n_res, n_comp, n_blocks, cm_boost;
    const int *leaf;            /* (n_topo * n_finals) local slot -> final col   */
    const int *node_first;      /* per topology: first node index                 */
    const int *node_count;      /* per topology: number of nodes                  */
    const int *ch0, *ch1;       /* per node                                       */
    const int *sub_first, *sub_len, *sub_slot;   /* per node, local slots        */
    const int *var_vertex, *var_kind;           /* per column                   */
    const int *phi_mix;                         /* per topology, -1 = no sum    */
    const int *blk_order;       /* (n_blocks * n_finals)                          */
    const int *blk_cp;          /* n_blocks                                       */
} kin_plan;

static inline double mass2(const double *p)
{
    const double m2 = p[0]*p[0] - p[1]*p[1] - p[2]*p[2] - p[3]*p[3];
    return m2 > 0.0 ? sqrt(m2) : 0.0;              /* the numpy _inv() clip     */
}

/* pwa_build._two_body_p: 0 below threshold, 0 for a massless parent */
static inline double two_body_p(double M, double m1, double m2)
{
    double t1, t2, num;
    if (!(M > 0.0)) return 0.0;
    t1 = M*M - (m1 + m2)*(m1 + m2);
    t2 = M*M - (m1 - m2)*(m1 - m2);
    num = sqrt(t1 > 0.0 && t2 > 0.0 ? t1*t2 : 0.0);
    return num / (2.0*M);
}

static inline void unit3(const double *v, double *out)
{
    const double n2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    const double n = sqrt(n2);
    if (n > 1e-12) { out[0] = v[0]/n; out[1] = v[1]/n; out[2] = v[2]/n; }
    else { out[0] = out[1] = out[2] = 0.0; }
}

static inline void cross3(const double *a, const double *b, double *out)
{
    out[0] = a[1]*b[2] - a[2]*b[1];
    out[1] = a[2]*b[0] - a[0]*b[2];
    out[2] = a[0]*b[1] - a[1]*b[0];
}

/* momentum_to_angles._child_xz for one event */
static inline void child_xz(const double *zc, const double *x0,
                            const double *z0, double *xc)
{
    const double dot = z0[0]*zc[0] + z0[1]*zc[1] + z0[2]*zc[2];
    double xv[3] = { zc[0]*dot - z0[0], zc[1]*dot - z0[1], zc[2]*dot - z0[2] };
    const double n = sqrt(xv[0]*xv[0] + xv[1]*xv[1] + xv[2]*xv[2]);
    if (n > 1e-9) {
        const double d = 1.0 / (n > 1e-12 ? n : 1e-12);
        xc[0] = xv[0]*d; xc[1] = xv[1]*d; xc[2] = xv[2]*d;
        return;
    }
    {
        const double ref[3] = { fabs(z0[0]) < 0.9 ? 1.0 : 0.0,
                                fabs(z0[0]) < 0.9 ? 0.0 : 1.0, 0.0 };
        double fc[3];
        cross3(z0, ref, fc);
        {
            const double fn = sqrt(fc[0]*fc[0] + fc[1]*fc[1] + fc[2]*fc[2]);
            if (fn > 1e-12) { xc[0] = fc[0]/fn; xc[1] = fc[1]/fn; xc[2] = fc[2]/fn; }
            else { xc[0] = 0.0; xc[1] = 1.0; xc[2] = 0.0; }
        }
    }
}

/* momentum_to_angles._boost4_vec for one 4-vector */
static inline void boost4(double *p, const double *beta)
{
    const double b2 = beta[0]*beta[0] + beta[1]*beta[1] + beta[2]*beta[2];
    if (!(b2 > 1e-14)) return;
    {
        const double gamma = 1.0 / sqrt(fmax(1.0 - b2, 1e-30));
        const double bp = beta[0]*p[1] + beta[1]*p[2] + beta[2]*p[3];
        const double coef = (gamma - 1.0) / b2;
        const double E = gamma * (p[0] - bp);
        const double px = p[1] + beta[0]*coef*bp - gamma*p[0]*beta[0];
        const double py = p[2] + beta[1]*coef*bp - gamma*p[0]*beta[1];
        const double pz = p[3] + beta[2]*coef*bp - gamma*p[0]*beta[2];
        p[0] = E; p[1] = px; p[2] = py; p[3] = pz;
    }
}

/* pwa_build._boost_vec — the CM boost's convention (E' = gamma*(E + bp),
 * p' = p + coef*beta*bp + gamma*E*beta), with `_boost_to_cm`'s beta = -P/E.
 * This is NOT the angles' boost (`boost4`, the opposite sign). */
static inline void boost_cm(double *p, const double *beta)
{
    const double b2 = beta[0]*beta[0] + beta[1]*beta[1] + beta[2]*beta[2];
    if (!(b2 > 1e-300)) return;
    {
        const double gamma = 1.0 / sqrt(fmax(1.0 - b2, 1e-300));
        const double bp = beta[0]*p[1] + beta[1]*p[2] + beta[2]*p[3];
        const double coef = (gamma - 1.0) / b2;
        const double E = gamma * (p[0] + bp);
        const double px = p[1] + coef*beta[0]*bp + gamma*p[0]*beta[0];
        const double py = p[2] + coef*beta[1]*bp + gamma*p[0]*beta[1];
        const double pz = p[3] + coef*beta[2]*bp + gamma*p[0]*beta[2];
        p[0] = E; p[1] = px; p[2] = py; p[3] = pz;
    }
}

/* the vertex walk: fills phi[]/theta[] for this topology's nodes
 *
 * `node` is the GLOBAL node index and `tid_base` the topology's first node, so
 * the locals are `node - tid_base` (what the angle columns index) and a child's
 * global index is `tid_base + (-1 - c)`.  Subtree slots are LOCAL: a leaf's
 * slot is its position in the chain's order (0..nf-1), a node's is nf + local.
 */
static void walk(const kin_plan *P, int tid_base, int node, int nf,
                 double *p4, double *T, double *phi, double *theta)
{
    const int local = node - tid_base;
    const int c0 = P->ch0[node], c1 = P->ch1[node];
    const int l0 = c0 >= 0 ? -1 : (-1 - c0);
    const int l1 = c1 >= 0 ? -1 : (-1 - c1);
    const int s0 = c0 >= 0 ? c0 : nf + l0;
    const int s1 = c1 >= 0 ? c1 : nf + l1;
    double *x0 = T, *z0 = T + 3, y0[3];
    double z1[3], z1b[3], t0[6], t1[6];
    double c;
    cross3(z0, x0, y0);
    unit3(p4 + 4*s0 + 1, z1);
    if (z1[0]*z1[0] + z1[1]*z1[1] + z1[2]*z1[2] < 1e-24) {
        unit3(p4 + 4*s1 + 1, z1);
        if (z1[0]*z1[0] + z1[1]*z1[1] + z1[2]*z1[2] < 1e-24) {
            z1[0] = 0.0; z1[1] = 0.0; z1[2] = 1.0;
        }
    }
    c = z0[0]*z1[0] + z0[1]*z1[1] + z0[2]*z1[2];
    theta[local] = acos(c < -1.0 ? -1.0 : (c > 1.0 ? 1.0 : c));
    phi[local] = atan2(z1[0]*y0[0] + z1[1]*y0[1] + z1[2]*y0[2],
                       z1[0]*x0[0] + z1[1]*x0[1] + z1[2]*x0[2]);
    unit3(p4 + 4*s1 + 1, z1b);
    if (z1b[0]*z1b[0] + z1b[1]*z1b[1] + z1b[2]*z1b[2] < 1e-24) {
        z1b[0] = -z1[0]; z1b[1] = -z1[1]; z1b[2] = -z1[2];
    }
    child_xz(z1, x0, z0, t0);
    child_xz(z1b, x0, z0, t1);
    t0[3] = z1[0];  t0[4] = z1[1];  t0[5] = z1[2];
    t1[3] = z1b[0]; t1[4] = z1b[1]; t1[5] = z1b[2];
    for (int s = 0; s < 2; ++s) {
        const int local_child = s ? l1 : l0;
        if (local_child < 0) continue;
        {
            const int child = tid_base + local_child;
            double beta[3];
            const double *qc = p4 + 4*(nf + local_child);
            const double E = qc[0];
            if (fabs(E) > 1e-12) {
                beta[0] = qc[1]/E; beta[1] = qc[2]/E; beta[2] = qc[3]/E;
            } else { beta[0] = beta[1] = beta[2] = 0.0; }
            for (int k = 0; k < P->sub_len[child]; ++k)
                boost4(p4 + 4*P->sub_slot[P->sub_first[child] + k], beta);
            walk(P, tid_base, child, nf, p4, s ? t1 : t0, phi, theta);
        }
    }
}

static void one_event(const kin_plan *P, const double *momenta,
                      double *mass, double *q, double *angle)
{
    double ev[KIN_MAX_FINALS * 4];
    double p4[(KIN_MAX_FINALS + KIN_MAX_NODES) * 4];
    const int nf = P->n_finals;

    memcpy(ev, momenta, sizeof(double) * 4 * nf);
    if (P->cm_boost) {
        double tot[4] = { 0.0, 0.0, 0.0, 0.0 }, beta[3];
        for (int f = 0; f < nf; ++f)
            for (int k = 0; k < 4; ++k) tot[k] += ev[4*f + k];
        if (fabs(tot[0]) > 1e-12) {
            beta[0] = -tot[1]/tot[0]; beta[1] = -tot[2]/tot[0]; beta[2] = -tot[3]/tot[0];
        } else { beta[0] = beta[1] = beta[2] = 0.0; }
        for (int f = 0; f < nf; ++f) boost_cm(ev + 4*f, beta);
    }

    for (int b = 0; b < P->n_blocks; ++b) {
        double blk[KIN_MAX_FINALS * 4];
        double *mass_b = mass + (size_t)(b * P->n_topo) * P->n_res;
        double *q_b = q + (size_t)(b * P->n_topo) * P->n_decay;
        double *ang_b = angle + (size_t)(b * P->n_topo) * P->n_comp;
        for (int f = 0; f < nf; ++f) {
            const double *src = ev + 4*P->blk_order[b * nf + f];
            double *dst = blk + 4*f;
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            if (P->blk_cp[b]) { dst[1] = -dst[1]; dst[2] = -dst[2]; dst[3] = -dst[3]; }
        }
        for (int tid = 0; tid < P->n_topo; ++tid) {
            const int nnode = P->node_count[tid];
            const int base = P->node_first[tid];
            double phi[KIN_MAX_NODES], theta[KIN_MAX_NODES];
            double T[6] = { 1.0, 0.0, 0.0, 0.0, 0.0, 1.0 };
            if (nnode <= 0) continue;
            /* leaves in the chain's order, then every node's 4-momentum */
            for (int k = 0; k < nf; ++k) {
                const double *src = blk + 4*P->leaf[tid * nf + k];
                memcpy(p4 + 4*k, src, sizeof(double) * 4);
            }
            for (int i = 0; i < nnode; ++i) {
                const int ni = base + i;
                double *acc = p4 + 4*(nf + i);
                acc[0] = acc[1] = acc[2] = acc[3] = 0.0;
                for (int k = 0; k < P->sub_len[ni]; ++k) {
                    const int slot = P->sub_slot[P->sub_first[ni] + k];
                    if (slot < nf) {
                        const double *m = p4 + 4*slot;
                        acc[0] += m[0]; acc[1] += m[1]; acc[2] += m[2]; acc[3] += m[3];
                    }
                }
            }
            /* mass columns: decay idx>0, from ITS subtree (node idx's p4) */
            for (int i = 1; i < nnode; ++i)
                mass_b[tid * P->n_res + i - 1] = mass2(p4 + 4*(nf + i));
            /* q columns: each decay's two-body |p| from parent/child masses */
            for (int i = 0; i < nnode; ++i) {
                const int ni = base + i;
                const int a = P->ch0[ni], c = P->ch1[ni];
                const double ma = a >= 0 ? mass2(p4 + 4*a) : mass2(p4 + 4*(nf + (-1 - a)));
                const double mc = c >= 0 ? mass2(p4 + 4*c) : mass2(p4 + 4*(nf + (-1 - c)));
                const double Mp0 = mass2(p4 + 4*(nf + i));
                const double Mp = Mp0 > ma + mc ? Mp0 : ma + mc;
                q_b[tid * P->n_decay + i] = two_body_p(Mp, ma, mc);
            }
            walk(P, base, base, nf, p4, T, phi, theta);
            for (int j = 0; j < P->n_comp; ++j) {
                const int kind = P->var_kind[j];
                double v = kind ? theta[P->var_vertex[j]]
                                : phi[P->var_vertex[j]];
                /* the sibling's column reads phi_sibling + phi_1: zeroing
                   phi_1 by a global rotation adds it to its sibling */
                if (!kind && j == P->phi_mix[tid]) {
                    v = v + phi[1];
                    v = v + M_PI;
                    v = v - 2.0*M_PI*floor(v/(2.0*M_PI));
                    v = v - M_PI;
                }
                ang_b[tid * P->n_comp + j] = v;
            }
        }
    }
}

/* batch: the shape a backend calls */
void kin_rows(const kin_plan *P, long n, const double *momenta,
              double *mass, double *q, double *angle)
{
    const size_t stride_in = (size_t)4 * P->n_finals;
    const size_t stride_m = (size_t)P->n_blocks * P->n_topo * P->n_res;
    const size_t stride_q = (size_t)P->n_blocks * P->n_topo * P->n_decay;
    const size_t stride_a = (size_t)P->n_blocks * P->n_topo * P->n_comp;
    #pragma omp parallel for schedule(static)
    for (long e = 0; e < n; ++e)
        one_event(P, momenta + (size_t)e * stride_in,
                  mass + (size_t)e * stride_m,
                  q + (size_t)e * stride_q,
                  angle + (size_t)e * stride_a);
}
