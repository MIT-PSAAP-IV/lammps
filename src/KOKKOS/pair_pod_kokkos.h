/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(pod/kk,PairPODKokkos<LMPDeviceType>);
PairStyle(pod/kk/device,PairPODKokkos<LMPDeviceType>);
PairStyle(pod/kk/host,PairPODKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_PAIR_POD_KOKKOS_H
#define LMP_PAIR_POD_KOKKOS_H

#include "pair_pod.h"
#include "kokkos_type.h"
#include "pair_kokkos.h"

namespace LAMMPS_NS {

// cluster cutoffs in s = pc/r_k, same as cluster_cutoff_hat/smooth in eapod.cpp:
// f and df/ds, with f = 1 at s = 0 and f = 0 at |s| = 1
KOKKOS_INLINE_FUNCTION void pod_cluster_cutoff_hat(const KK_FLOAT s, KK_FLOAT &f, KK_FLOAT &dfds)
{
  const KK_FLOAT y = s * s;
  const KK_FLOAT omy = static_cast<KK_FLOAT>(1.0) - y * y;
  const KK_FLOAT omy2 = omy * omy;
  const KK_FLOAT omy5 = omy2 * omy2 * omy;
  f = omy5 * omy;
  dfds = static_cast<KK_FLOAT>(-24.0) * s * y * omy5;
}

KOKKOS_INLINE_FUNCTION void pod_cluster_cutoff_smooth(const KK_FLOAT s, KK_FLOAT &f, KK_FLOAT &dfds)
{
  const KK_FLOAT one = 1.0;
  const KK_FLOAT as = Kokkos::fabs(s);
  f = (as == static_cast<KK_FLOAT>(0.0)) ? one : static_cast<KK_FLOAT>(0.0);
  dfds = 0.0;
  if ((as == static_cast<KK_FLOAT>(0.0)) || (as >= one)) return;
  const KK_FLOAT r = one / (as * (one - as));
  const KK_FLOAT it = as * r;            // 1/t
  const KK_FLOAT is = (one - as) * r;    // 1/(1-t)
  const KK_FLOAT a = it - is;
  if (a > static_cast<KK_FLOAT>(80.0)) return;
  f = one / (one + Kokkos::exp(a));
  const KK_FLOAT dfdt = f * (one - f) * (it * it + is * is);
  dfds = (s > static_cast<KK_FLOAT>(0.0)) ? -dfdt : dfdt;
}

// gate along the one-dimensional latent axis, shared by pair pod/kk and compute pod/atom/kk
// same as EAPOD::local_gate
// P[k] and dP[k] = dP_k/dpca for the active clusters ks..ks+kn-1 (at most nac)
// ctype 0 = hat, 1 = C-infinity cutoff; ktype 0 = 1/(pc^2 + eps^2), 1 = Gaussian.
// the row of the cluster r of largest weight is dP_r = (w'_r Q_r - P_r S'_r) / S with
// Q_r = sum_{k!=r} P_k and S'_r = sum_{k!=r} w'_k, without the terms of order 1/pc^3 that
// cancel in w'_r - P_r S' next to a centroid (see EAPOD::local_gate)
template <class View>
KOKKOS_INLINE_FUNCTION int pod_local_gate(const KK_ACC_FLOAT pca, const int ncct, const int K, const int nac,
                                          const View &ledges, const View &redges, const View &cent,
                                          const View &invl, const View &invr, const View &kpar,
                                          const int ctype, const int ktype, KK_FLOAT *P, KK_FLOAT *dP,
                                          int &ks)
{
  int lo = 0, hi = K;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (static_cast<KK_ACC_FLOAT>(redges(ncct + mid)) < pca) lo = mid + 1;
    else hi = mid;
  }
  ks = lo;
  hi = (ks + nac < K) ? ks + nac : K;
  lo = ks + 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (static_cast<KK_ACC_FLOAT>(ledges(ncct + mid)) <= pca) lo = mid + 1;
    else hi = mid;
  }
  const int kn = lo - ks;
  if (kn == 1) {
    P[0] = 1.0;
    dP[0] = 0.0;
    return 1;
  }

  KK_ACC_FLOAT S = 0, dS = 0;
  int kr = 0;
  for (int k = 0; k < kn; k++) {
    const int kg = ncct + ks + k;
    const KK_FLOAT pc = static_cast<KK_FLOAT>(pca - static_cast<KK_ACC_FLOAT>(cent(kg)));
    const KK_FLOAT pc2 = pc * pc;
    const KK_FLOAT inv_rc = (pc >= static_cast<KK_FLOAT>(0.0)) ? invr(kg) : invl(kg);
    KK_FLOAT fcut, dfds;
    if (ctype == 1) pod_cluster_cutoff_smooth(pc * inv_rc, fcut, dfds);
    else pod_cluster_cutoff_hat(pc * inv_rc, fcut, dfds);
    KK_FLOAT g, h;    // kernel g and dg/dpc = -2 pc g h
    if (ktype == 1) {
      h = kpar(kg);
      g = Kokkos::exp(-pc2 * h);
    } else {
      g = static_cast<KK_FLOAT>(1.0) / (pc2 + kpar(kg));
      h = g;
    }
    P[k] = fcut * g;
    dP[k] = g * (dfds * inv_rc - static_cast<KK_FLOAT>(2.0) * pc * h * fcut);
    S += static_cast<KK_ACC_FLOAT>(P[k]);
    dS += static_cast<KK_ACC_FLOAT>(dP[k]);
    if (P[k] > P[kr]) kr = k;
  }
  const KK_ACC_FLOAT invS = static_cast<KK_ACC_FLOAT>(1.0) / S;
  KK_ACC_FLOAT Qr = 0, dSr = 0;
  for (int k = 0; k < kn; k++) {
    P[k] = static_cast<KK_FLOAT>(static_cast<KK_ACC_FLOAT>(P[k]) * invS);
    if (k != kr) {
      Qr += static_cast<KK_ACC_FLOAT>(P[k]);
      dSr += static_cast<KK_ACC_FLOAT>(dP[k]);
    }
  }
  for (int k = 0; k < kn; k++) {
    const KK_ACC_FLOAT Pk = static_cast<KK_ACC_FLOAT>(P[k]), dPk = static_cast<KK_ACC_FLOAT>(dP[k]);
    dP[k] = static_cast<KK_FLOAT>(((k == kr) ? (dPk * Qr - Pk * dSr) : (dPk - Pk * dS)) * invS);
  }
  return kn;
}

// cubic B-spline gate, same as EAPOD::bspline_gate; the tables are built by
// EAPOD::build_bspline_gate.  Returns kn <= 4.
template <class View, class IView> struct PodBsplineGate {
  View x, invh, coef, invd;
  IView ncell, tab;
  int K, ncellmax;

  KOKKOS_INLINE_FUNCTION int operator()(const KK_ACC_FLOAT pca, const int typei, KK_FLOAT *P, KK_FLOAT *dP,
                                        int &ks) const
  {
    const int xo = (K + 2) * typei;
    const KK_ACC_FLOAT x0 = static_cast<KK_ACC_FLOAT>(x(xo));
    if ((pca < x0) || (pca >= static_cast<KK_ACC_FLOAT>(x(xo + K + 1)))) {
      ks = (pca < x0) ? 0 : K - 1;
      P[0] = 1.0;
      dP[0] = 0.0;
      return 1;
    }
    const int nc = ncell(typei);
    int c = static_cast<int>((pca - x0) * static_cast<KK_ACC_FLOAT>(invd(typei)));
    c = (c < 0) ? 0 : ((c > nc - 1) ? nc - 1 : c);
    int ii = tab(ncellmax * typei + c);
    while ((ii < K) && (pca >= static_cast<KK_ACC_FLOAT>(x(xo + ii + 1)))) ii++;

    const int i = ii - 1;
    const int io = (K + 1) * typei + ii;
    const KK_FLOAT ih = invh(io);
    const KK_FLOAT u = static_cast<KK_FLOAT>(pca - static_cast<KK_ACC_FLOAT>(x(xo + ii))) * ih;
    ks = (i - 1 > 0) ? i - 1 : 0;
    const int kn = ((i + 2 < K - 1) ? i + 2 : K - 1) - ks + 1;
    for (int k = 0; k < kn; k++) P[k] = dP[k] = 0.0;
    for (int b = 0; b < 4; b++) {
      const int a = 16 * io + 4 * b;
      int k = i - 1 + b;
      k = ((k < 0) ? 0 : ((k > K - 1) ? K - 1 : k)) - ks;
      P[k] += coef(a) + u * (coef(a + 1) + u * (coef(a + 2) + u * coef(a + 3)));
      dP[k] += (coef(a + 1) + u * (static_cast<KK_FLOAT>(2.0) * coef(a + 2) +
                                   static_cast<KK_FLOAT>(3.0) * u * coef(a + 3))) * ih;
    }
    return kn;
  }
};

template<class DeviceType>
class PairPODKokkos : public PairPOD {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  PairPODKokkos(class LAMMPS *);
  ~PairPODKokkos() override;

  void compute(int, int) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;

  int inum, maxneigh;
  int host_flag;

  int eflag, vflag;
  int neighflag;

  typename AT::t_neighbors_2d d_neighbors;
  typename AT::t_int_1d d_ilist;
  typename AT::t_int_1d d_numneigh;

  DAT::ttransform_kkacc_1d k_eatom;
  DAT::ttransform_kkacc_1d_6 k_vatom;
  typename AT::t_kkacc_1d d_eatom;
  typename AT::t_kkacc_1d_6 d_vatom;

  typename AT::t_kkfloat_1d_3_lr_randomread x;
  typename AT::t_kkacc_1d_3 f;
  typename AT::t_int_1d_randomread type;

  typedef Kokkos::DualView<KK_FLOAT**, DeviceType> tdual_fparams;
  tdual_fparams k_cutsq, k_scale;
  typedef Kokkos::View<KK_FLOAT**, DeviceType> t_fparams;
  t_fparams d_cutsq, d_scale;
  typename AT::t_int_1d d_map;
  typename AT::t_int_1d d_ks;    // first active cluster of each atom (native local EA-POD)
  typename AT::t_int_1d d_kn;    // number of active clusters of each atom

  friend void pair_virial_fdotr_compute<PairPODKokkos>(PairPODKokkos*);

  void grow(int, int);
  void copy_from_pod_class(EAPOD *podptr);
  void divideInterval(int *intervals, int N, int M);
  int calculateNumberOfIntervals(int N, int intervalSize);
  void grow_atoms(int Ni);
  void grow_pairs(int Nij);

  void allocate() override;
  double memory_usage() override;

  typedef Kokkos::View<int*, DeviceType> t_pod_1i;
  typedef Kokkos::View<KK_FLOAT*, DeviceType> t_pod_1d;
//  typedef Kokkos::View<int**, DeviceType> t_pod_2i;
  typedef Kokkos::View<KK_FLOAT**, DeviceType> t_pod_2d;
//   typedef Kokkos::View<KK_FLOAT**[3], DeviceType> t_pod_3d3;

  int atomBlockSize;        // size of each atom block
  int nAtomBlocks;          // number of atoms blocks
  int atomBlocks[101];      // atom blocks
  int timing;
  int native_hip;          // 1 to use native HIP kernels where available
  int hip_flags;           // which native HIP kernel variants are used (HIP_* bits)
  int hip_jtile;           // neighbor tile size of the native HIP radial-angular sum
  int hip_palign;          // multiple of the fixed pair stride
  int abf_degree;          // angular degree L of the 3-body monomials, or -1
  bool angular_otf;        // true if the angular basis of the current block was not stored
  bool hip_acc_used;       // true if global energy/virial are accumulated in hip_acc
  bool d2_fused;           // true if the 2-body descriptors of the block are already computed
  bool forces_in_fij;      // true if the pair forces of the block are in fij, not yet tallied
  bool rbf_deferred;       // true if rbf/drbf of the block are not computed (yet)
  bool bs_deferred;        // true if rbf2/drbf2/bs_base of the block are not computed (yet)
  bool pairs_fused;        // true if the pairs of the block come from FusedNeighborList()
  bool fused_abort;        // true if a stage needed the pairs of NeighborCount()/NeighborList()
  bool fuse_neigh_off;     // true once a block had to be computed again without the fused list
  int pair_stride;         // > 0: the pairs of atom i of the block start at i*pair_stride
  int block_gi1;           // ilist index before the first atom of the current block
  bool desc_in_lenv;       // true if the local EA-POD kernel computes the 3/4-body descriptors
  int lenv_nij;            // number of pairs of the block (for the local EA-POD kernel)
  bool desc_atom;          // true if d2 (in bd) and cb are stored per atom, [i*Mdesc + m]
  bool d2_in_neigh;        // true if the 2-body descriptors were computed with the pairs
  bool one_type;           // true if every atom type is element 0
  t_pod_1d hip_cbt;        // scratch of cb_strided()

  // maximum neighbor count of the current neighbor list, reused until the next build
  int mn_value, mn_inum;
  bigint mn_ncalls;
  NeighList *mn_list;
  t_pod_1i hip_iscratch;   // scratch for the native neighbor kernels
  t_pod_1i hip_lookback;   // scratch of the fused native neighbor kernel
  Kokkos::View<KK_ACC_FLOAT *, DeviceType> hip_acc;    // device energy (0) and virial (1-6)
  Kokkos::View<KK_ACC_FLOAT *, DeviceType> hip_vir;    // virial of each atom of a block [6*ni]

  // mega kernel (HIP_MEGA, see mega_block()): settings from LAMMPS_POD_MEGA_*
  int mega_cap, mega_pool, mega_hfoff, mega_stats, mega_ncall;
  bool mega_logged;
  t_pod_1i mega_flag;    // [0] pairs not kept, [16 + 8 p] the per-step counters of parity p
  t_pod_1d mega_gpr, mega_gprh;
  t_pod_1i mega_gpaj, mega_hist;
  t_pod_1i mega_frec_i;
  t_pod_1d mega_frec_d;
  int mega_frec_ok;    // -1 not built, 0 not possible, 1 built
  t_pod_1i mega_extab, mega_mono;    // monomial exponent tables (built once)
  t_pod_1i mega_rowmono;    // monomial of each row of the force stage tile (built once)
  t_pod_1i mega_ntr;    // row-major copy of the neighbor list
  int mega_ntr_ncalls = -1, mega_ntr_nrow = -1, mega_ntr_mn = -1;
  NeighList *mega_ntr_list = nullptr;
  int mega_rowmono_ok = 0;
  t_pod_1i mega_ovf;    // atoms whose pairs did not fit in the pool (overflow kernel)
  Kokkos::View<KK_ACC_FLOAT *, DeviceType> mega_fdum;    // force sink of those atoms in mega_kernel
  int mega_pool_need = 0;    // pairs claimed from the pool in an earlier step, if more than it held
  int mega_cpar = 0, mega_clast = 0;    // parity of the per-step mega counters, and of the last step
  bool mega_cclean[2] = {true, true};    // counters of that parity already zeroed
  bool mega_block(int gi1, int Ni);
  void mega_print_stats(int Ni);

  int ni;            // number of atoms i in the current atom block
  int nij;           // number of pairs (i,j) in the current atom block
  int nimax;         // maximum number of atoms i
  int nijmax;        // maximum number of pairs (i,j)

  int nelements; // number of elements
  int onebody;   // one-body descriptors
  int besseldegree; // degree of Bessel functions
  int inversedegree; // degree of inverse functions
  int nbesselpars;  // number of Bessel parameters
  int nCoeffPerElement; // number of coefficients per element (nl1 + Mdesc*nClusters)
  int ns;               // number of snapshots for Bessel radial basis functions
  int nrbfmax;          // number of orthogonal radial basis functions to keep (<=ns)
  int nl1, nl2, nl3, nl4, nl33, nl34, nl44, nl;   // number of local descriptors
  int nrbf2, nrbf3, nrbf4;            // number of radial basis functions
  int nabf3, nabf4;                   // number of angular basis functions (nabf4: active channels)
  int K3, K4, Q4;                     // number of monomials (Q4: of the active 4-body channels)
  int P3, P4;                         // angular polynomial degrees
  int nabf3_active, nabf4_active;

  // environmental variables
  int nClusters; // number of environment clusters
  int nComponents; // number of principal components
  int Mdesc; // number of base descriptors

  // local environmental variables
  bool eapod;
  bool localeapod;
  KK_FLOAT nActiveClusters; // average number of active clusters
  int nMaxActiveClusters; // maximum (possible) number of active clusters

  bool use_hermite;
  int nhermite_bins;
  t_pod_1d hermite_r0, hermite_invdr, rbf_hermite_coeffs;

  bool use_bspline;         // flag for two-body cubic B-splines RBF
  int bs_ileft;             // 0 if left open (knots=nrbf2), +3 if clamped both ends (knots=nrbf2+3)
  int bs_nb;                // knots + bs_ileft intervals
  t_pod_1d bs_r0, bs_invh;  // grid origin (rin), and knot spacing per pair
  t_pod_1i bs_base;         // index of the first active B-splines per neighbor

  t_pod_2d rin;  // inner cut-off radius
  t_pod_2d rcut; // outer cut-off radius
  t_pod_2d rdiff; // rcut - rin
  t_pod_2d invrdiff; // 1 / rdiff
  t_pod_2d rcutsq; // rcut*rcut

  t_pod_1d rr;          // r = norm(rj - ri) for all pairs (I,J)
  t_pod_1d rhat;        // (rj - ri)/r for all pairs (I, J), SoA: rhat(n + Nij*d), d = 0,1,2
  t_pod_1d fij;         // force for all pairs (I, J), only allocated for the native HIP kernels

  t_pod_1d ei;          // energy for each atom I
  t_pod_1i typeai;      // types of atoms I only
  t_pod_1i numij;       // number of pairs (I, J) for each atom I
  t_pod_1i idxi;        // storing linear indices of atom I for all pairs (I, J)
  t_pod_1i ai;          // IDs of atoms I for all pairs (I, J)
  t_pod_1i aj;          // IDs of atoms J for all pairs (I, J)
  t_pod_1i ti;          // types of atoms I for all pairs (I, J)
  t_pod_1i tj;          // types of atoms J for all pairs (I, J)

  t_pod_1d bessel_neg_alpha;
  t_pod_1d bessel_pi_inv_t1;
  t_pod_1d bessel_dx_factor;
  t_pod_1d Phi;  // eigenvector matrices, nelements*nelements * ns*ns
  t_pod_1d rbf;   // many-body radial basis functions   nij x nrbfmax
  t_pod_1d drbf;  // dR/dr / r of the above             nij x nrbfmax
  t_pod_1d rbf2;  // two-body radial basis: alias of rbf, or 4 B-spline
  t_pod_1d drbf2; // dR/dr / r of the above
  t_pod_1d rbft, drbft;  // scratch for the Bessel snapshots  nij x ns

  t_pod_1d sumU; // sum of radial basis functions ni x K3 x nrbfmax x nelements
  t_pod_1d forcecoeff; // force coefficients ni x K3 x nelements x nrbf3 (nrbf3 fastest)
  t_pod_1d Proj; // PCA Projection matrix
  t_pod_1d Centroids; // centroids of the clusters
  t_pod_1d invLeftClusterRcut;   // inverse left-hand side cutoff radius for each cluster (nClusters x nelements)
  t_pod_1d invRightClusterRcut;  // inverse right-hand side cutoff radius for each cluster (nClusters x nelements)
  t_pod_1d leftClusterEdges;   // Left-hand side edge activation position for each cluster (nClusters x nelements)
  t_pod_1d rightClusterEdges;  // Right-hand side edge activation position for each cluster (nClusters x nelements)
  t_pod_1d clusterKernelPar;   // eps^2 or 1/(2 sigma^2) for each cluster (nClusters x nelements)
  int kpar_uniform = 0;        // 1: clusterKernelPar is kpar0 for all clusters (Hf instances)
  double kpar0 = 0.0;
  int clusterCutoffType;       // 0 = hat, 1 = C-infinity
  int clusterKernelType;       // 0 = 1/(pc^2 + eps^2), 1 = Gaussian
  int gateType;                // 0 = cutoff x kernel, 1 = cubic B-spline
  PodBsplineGate<t_pod_1d, t_pod_1i> bsgate;

  t_pod_1d bd;   // base descriptors ni x Mdesc
  t_pod_1d cb;   // force coefficients for base descriptors ni x Mdesc
  t_pod_1d pd;   // environment probability descriptors ni x (1 + nComponents + 3*nClusters)
  t_pod_1d coefficients; // coefficients nCoeffPerElement x nelements
  t_pod_1i pq_m, pq_d, pn3, pc3; // arrays to compute 3-body angular basis functions
  t_pod_1i pq_ex;          // packed exponents of the 3-body monomials (native kernels)
  int hf_rows = 0;         // pq_ex holds the row table of the Hf force kernel (all monomials)
  t_pod_1i fc_qa, fc_qp;   // index tables of the native force coefficients (HIP_FC_TABLE)
  t_pod_1i p3_qrange;  // pn3[p3_active[a]] and pn3[p3_active[a]+1] for each active channel a
  t_pod_1i pa4, pb4, pc4; // arrays to compute 4-body angular basis functions
  t_pod_1i ind33l, ind33r; // nl33
  t_pod_1i ind34l, ind34r; // nl34
  t_pod_1i ind44l, ind44r; // nl44
  t_pod_1i p3_active;

  // gather tables (CSR) of forcecoeff34(), built by build_gather_tables(): row s = e + nelements*k
  // of an atom's sumU/forcecoeff slice lists the 3-body terms (b, cbx, coef) and the 4-body terms
  // (a, b, cbx, coef) of fc(s); a, b are slots of the same row of sumU, cbx the cb3/cb4 row
  t_pod_1i fc3_row, fc3_ent, fc4_row, fc4_ent;
  // gather table of fourbodydesc(): row p + nabf4*t (channel p, element triple t) lists the terms
  // (a1, a2, a3, coef) of the 4-body descriptor, a1 <= a2 <= a3 slots of a row of sumU
  t_pod_1i d4_row, d4_ent;

  t_pod_1i pq_f;         // [P3*K3] directions in {0,1,2,3}: 0->1.0, 1->u, 2->v, 3->w

  void build_monomial_factors(t_pod_1i d_pq_m, t_pod_1i d_pq_d, const int K3);

  void radialangularsum(t_pod_1d l_sumU, t_pod_1d l_rbf, t_pod_1d l_rhat,
                        t_pod_1i l_tj, t_pod_1i l_numij, const int l_nelements,
                        const int nrbf3, const int K3, const int P3, int Ni, int Nij);

  template<int NE, int NR, int MD>
  void radialangularsum_impl(t_pod_1d l_sumU, t_pod_1d l_rbf, t_pod_1d l_rhat,
                             t_pod_1i l_tj, t_pod_1i l_numij,
                             const int K3, int Ni, int Nij);

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  static void cutoff_exp(const KK_FLOAT, const KK_FLOAT, const KK_FLOAT, KK_FLOAT &, KK_FLOAT &);

  KOKKOS_INLINE_FUNCTION
  static void bspline4(const KK_FLOAT t, const KK_FLOAT dscale,
                       KK_FLOAT &B0,  KK_FLOAT &B1,  KK_FLOAT &B2,  KK_FLOAT &B3,
                       KK_FLOAT &dB0, KK_FLOAT &dB1, KK_FLOAT &dB2, KK_FLOAT &dB3);

  KOKKOS_INLINE_FUNCTION
  static KK_FLOAT sel4(const int i, const KK_FLOAT v0, const KK_FLOAT v1,
                                    const KK_FLOAT v2, const KK_FLOAT v3);

  void set_array_to_zero(t_pod_1d a, int N);
  void lowcoord_zero(t_pod_1d a, int nrow, int Ni, int njmin);

  int NeighborCount(t_pod_1i, int, int);
  int FusedNeighborList(int gi1, int Ni);
  int exact_pairs(int gi1);
  bool fused_abort_needed();

  void NeighborList(t_pod_1d l_rr, t_pod_1d l_rhat, t_pod_1i l_numij, t_pod_1i l_typeai,
    t_pod_1i l_idxi, t_pod_1i l_ai, t_pod_1i l_aj, t_pod_1i l_ti, t_pod_1i l_tj,
    int gi1, int Ni, int Nij);

  void radialbasis(
    t_pod_1d rbft, t_pod_1d drbft,
    t_pod_1d rr, t_pod_2d l_rin, t_pod_2d l_invrdiff,
    t_pod_1d l_neg_alpha, t_pod_1d l_pi_inv_t1, t_pod_1d l_dx_factor,
    t_pod_1i l_ti, t_pod_1i l_tj,
    int l_nelements, int l_besseldegree, int l_inversedegree, int l_nbesselpars, int Nij);

  void radialPhi(t_pod_1d rbft, t_pod_1d drbft, t_pod_1d Phi,
                 t_pod_1d rbf, t_pod_1d drbf,
                 t_pod_1i ti, t_pod_1i tj,
                 int nelements, int Nij, int ns, int nrbfmax);

  void radialbasis_hermite(t_pod_1d rbf, t_pod_1d drbf, t_pod_1d rr, t_pod_1i ti, t_pod_1i tj, int N);
  void ensure_rbf(int N);
  void ensure_bspline(int N);

  void radialbasis_bspline(t_pod_1d l_rbf2, t_pod_1d l_drbf2, t_pod_1d l_rr,
                           t_pod_1i l_base, t_pod_1i ti, t_pod_1i tj, int N);

  void twobodydesc_bspline(t_pod_1d d2, t_pod_1d l_rbf2, t_pod_1i l_base,
                           t_pod_1i l_idxi, t_pod_1i l_tj,
                           int l_nrbf2, const int Ni, const int Nij);

  void twobody_forces_bspline(t_pod_1d fij, t_pod_1d cb2, t_pod_1d l_drbf2, t_pod_1d l_rhat, t_pod_1d l_rr,
                              t_pod_1i l_base, t_pod_1i l_idxi, t_pod_1i l_tj,
                              int l_nrbf2, const int Ni, const int Nij);

  void twobodydesc(t_pod_1d d2, t_pod_1d l_rbf2, t_pod_1i l_idxi, t_pod_1i l_tj,
                   int l_nrbf2, const int Ni, const int Nij);

  void threebodydesc(t_pod_1d d3, t_pod_1d l_sumU, t_pod_1i l_pc3, t_pod_1i l_pn3, t_pod_1i p3_active,
        int l_nelements, int l_nrbf3, int l_nabf3_active, int l_K3, const int Ni);

  void fourbodydesc(t_pod_1d d4, t_pod_1d l_sumU, int Ni);

  void crossdesc(t_pod_1d d12, t_pod_1d d1, t_pod_1d d2, t_pod_1i ind1, t_pod_1i ind2, int n12, int Ni);

  void crossdesc_reduction(t_pod_1d cb1, t_pod_1d cb2, t_pod_1d c12, t_pod_1d d1,
        t_pod_1d d2, t_pod_1i ind1, t_pod_1i ind2, int n12, int Ni);
  void blockatom_base_descriptors(t_pod_1d bd, int Ni, int Nij);
  void base_descriptors34(t_pod_1d d3, t_pod_1d d4, int Ni, int Nij);
  bool lenv_wave_ok(int Nij) const;
  bool lenv_native_ok() const;
  void cb_strided(int Ni);
  void desc_layout(int Nij);
  bool hf_sizes(int Nij) const;
  void blockatom_base_coefficients(t_pod_1d ei, t_pod_1d cb, t_pod_1d B, int Ni);
  void blockatom_environment_descriptors(t_pod_1d ei, t_pod_1d cb, t_pod_1d B, int Ni);

  void blockatom_local_environment_descriptors(t_pod_1d ei, t_pod_1d cb, t_pod_1d B, int Ni);

  template<int NAC>
  void blockatom_local_environment_descriptors_impl(t_pod_1d ei, t_pod_1d cb, t_pod_1d B, int Ni);

  void twobody_forces(t_pod_1d fij, t_pod_1d cb2, t_pod_1d l_drbf2, t_pod_1d l_rhat, t_pod_1d l_rr,
                      t_pod_1i l_idxi, t_pod_1i l_tj, int l_nrbf2, const int Ni, const int Nij);

  void build_gather_tables();

  // fused 3- and 4-body force coefficients: writes every entry of fc once
  // km: layout [i][k][e][m] of allbody_forces(), otherwise [i][m][k][e] (native force kernels)
  void forcecoeff34(t_pod_1d fc, t_pod_1d cb3, t_pod_1d cb4, int Ni, bool km = true);
  bool fc_km = true;    // layout of forcecoeff written last

  // Fused pair forces + force tally + global/per-atom virial
  void allbody_forces(t_pod_1d l_cb2, int Ni, int Nij);

  template<int NR, int MD>
  void allbody_forces_impl(t_pod_1d l_cb2, int Ni, int Nij);

  void blockatom_energyforce(t_pod_1d l_ei, t_pod_1d l_fij, int Ni, int Nij);

  void tallyenergy(t_pod_1d l_ei, int istart, int Ni);
  void tallyforce(t_pod_1d l_fij, t_pod_1i l_ai, t_pod_1i l_aj, int Nij);
  void tallystress(t_pod_1d l_fij, t_pod_1d l_rr, t_pod_1d l_rhat, t_pod_1i l_ai, t_pod_1i l_aj, int Nij);

  int getStreamingProcessorCount();
};
}    // namespace LAMMPS_NS

#endif
#endif
