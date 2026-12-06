/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/ Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifndef LMP_EAPOD_H
#define LMP_EAPOD_H

#include "pointers.h"

#define DDOT ddot_
#define DGEMV dgemv_
#define DGEMM dgemm_
#define DGETRF dgetrf_
#define DGETRI dgetri_
#define DSYEV dsyev_
#define DPOSV dposv_
#define DPOTRF dpotrf_
#define DSYRK dsyrk_

extern "C" {
double DDOT(int *, double *, int *, double *, int *);
void DGEMV(char *, int *, int *, double *, double *, int *, double *, int *, double *, double *,
           int *);
void DGEMM(char *, char *, int *, int *, int *, double *, double *, int *, double *, int *,
           double *, double *, int *);
void DGETRF(int *, int *, double *, int *, int *, int *);
void DGETRI(int *, double *, int *, int *, double *, int *, int *);
void DSYEV(char *, char *, int *, double *, int *, double *, double *, int *, int *);
void DPOSV(char *, int *, int *, double *, int *, double *, int *, int *);
void DPOTRF(char *, int *, double *, int *, int *);
void DSYRK(char *, char *, int *, int *, double *, double *, int *, double *, double *, int *);
}

namespace LAMMPS_NS {

class EAPOD : protected Pointers {
 private:
  int crossindices(int *dabf1, int nabf1, int nrbf1, int nebf1, int *dabf2, int nabf2, int nrbf2,
                   int nebf2, int dabf12, int nrbf12);
  int crossindices(int *ind1, int *ind2, int *dabf1, int nabf1, int nrbf1, int nebf1, int *dabf2,
                   int nabf2, int nrbf2, int nebf2, int dabf12, int nrbf12);

  void init3bodyarray(int *np, int *pq_m, int *pq_d, int *pc, int *ps, int Pa3);

  void init4bodyarray(int *pa4, int *pb4, int *pc4, int Pa4);

  void init2body();

  void init3body(int Pa3);

  void init4body(int Pa4);

  void eigenvaluedecomposition(double *Phi, double *Lambda, double rin, double rmax, int N);

  void myneighbors(double *rij, double *x, int *ai, int *aj, int *ti, int *tj, int *jlist,
                   int *pairnumsum, int *atomtype, int *alist, int i);

  void init_bessel_const();
  void init_bspline_radialbasis();
  void init_hermite_radialbasis();

  static inline void bspline4(double t, double dscale, double *B, double *dB);
  void radialbasis_bspline(double *rbf2, double *drbf2, double *rij, int *base, int *ti, int *tj, int N);

  void radialbasis_hermite(double *rbf, double *drbf, double *rij, int *ti, int *tj, int N);

  void radialbasis(double *rbf, double *drbf, double *rij, double **rin, double **invrdiff,
                   int *ti, int *tj, int besseldegree, int inversedegree, int nbesselpars, int N);

  void radialPhi(double *rbf, double *drbf, double *rbft, double *drbft, int *ti, int *tj, int N);

  void angularbasis(double *abf, double *abfx, double *abfy, double *abfz, double *rij, double *tm,
                    int *pq_m, int *pq_d, int N, int K);

  void radialangularsum(double *sumU, double *rbf, double *abf, int *tj, int Nj, int K, int M, int Ne);

  void radialangularbasis(double *sumU, double *Ux, double *Uy, double *Uz, double *rbf, double *drbf, double *rij,
                          double *abf, double *abfx, double *abfy, double *abfz,
                          double *tm, int *atomtype, int N, int K, int M, int Ne);

 public:
  std::vector<std::string> species;

  struct BesselConst {
    double neg_alpha;
    double pi_inv_t1;
    double dx_factor;
  };

  std::vector<BesselConst> bessel_const_storage;
  // bessel_const[ntypes][ntypes][nbesselpars]
  inline const BesselConst* bessel_const(int it, int jt) const {
   return &bessel_const_storage[(it * nelements + jt) * nbesselpars];
  }

  int **elemindex;
  double **rin;
  double **rcut;
  double **rcutsq;
  double **invrdiff;
  double rcutmax;

  int nelements;  // number of elements
  int pbc[3];

  int onebody;    // one-body descriptors
  int nbesselrbf;
  int besseldegree;
  int inversedegree;
  int nbesselpars;
  int timing;
  double *besselparams;
  double *Phi;       // eigenvectors
  double *Lambda;    // eigenvalues
  double *coeff;     // coefficients
  // ---- two-body cubic B-spline radial basis ----
  bool use_bspline;      // flag for two-body cubic B-splines RBF
  bool bs_left_open;     // 1: keep the 3 left-truncated functions (nonzero at rin)
  int  bs_ileft;         // 0 if left open (knots=nrbf2), +3 if clamped both ends (knots=nrbf2+3)
  int  bs_nb;            // knots + bs_ileft intervals
  double *bs_r0;         // [ne*ne] grid origin (rin)
  double *bs_invh;       // [ne*ne] knot spacing
  int *bs_base;          // [Njmax] index of the first active B-splines per neighbor
  // --- precomputed Bessel radial basis with cubic Hermite polynomials ---
  bool use_hermite;           // enable cubic-Hermite spline interpolation of Bessel rbf
  int  nhermite_grid;         // number of hermite spline nodes per element pair
  int  nhermite_bins;         // = nhermite_grid - 1
  double *rbf_hermite_coeffs; // [pair][bin][k][4] cubic Hermite coeffs (in local t)
  double *hermite_r0;         // [nelements*nelements] grid origin (rin)
  double *hermite_invdr;      // [nelements*nelements] bin spacing
  //double *newcoeff ;  // coefficients
  double *tmpmem;

  // --- Variables for environment-adaptive MLIP (EA-POD)
  bool eapod; // flag for EAPOD
  bool localeapod; // flag for Local-EAPOD
  int nClusters;      // number of environment clusters
  int nMaxActiveClusters; // maximum (possible) number of active clusters
  int nComponents;    // number of principal components
  int Mdesc;    // number of base descriptors
  double nActiveClusters; // average number of active clusters
  int nproj;         // number of elements in projection matrix (nComponents * Mdesc * nelements)
  int ncentroids;    // number of centroids (nComponents * nClusters * nelements)

  double *Proj;         // PCA Projection matrix
  double *Centroids;    // centroids of the clusters
  double *invLeftClusterRcut2;   // Left-hand side squared cutoff redius for each cluster (nClusters)
  double *invRightClusterRcut2;  // Right-hand side squared cutoff redius for each cluster (nClusters)
  double *leftClusterEdges;   // Left-hand side edge activation position for each cluster (nClusters)
  double *rightClusterEdges;  // Right-hand side edge activation position for each cluster (nClusters)
  double *clusterKernelPar;   // per cluster: eps^2 in 1/(pc^2 + eps^2), or 1/(2 sigma^2) in exp(-pc^2/(2 sigma^2))
  double clusterBeta;         // cluster_kernel_softening: eps_k = beta*h_k
  double clusterAlpha;        // cluster_kernel_width: sigma_k = alpha*sqrt(r_k^- r_k^+)
  int clusterKernelType;      // cluster_kernel_type: 0 = 1/(pc^2 + eps^2), 1 = Gaussian

  // cubic B-spline gate (environment_gate_type 1): basis N_j on knots x_{j-2..j+2} with the
  // centroids as knots, four ghost knots per side, out-of-range bases folded into the end experts
  int gateType;              // environment_gate_type: 0 = cutoff x kernel, 1 = cubic B-spline
  int bsgKnots;              // bspline_gate_knots: 0 = centroids, 1 = uniform (fit only)
  int bsg_ncellmax;          // lookup cells per element
  double *bsg_x;             // [nelements*(nClusters+2)] interval starts x_{-1}..x_K
  double *bsg_invh;          // [nelements*(nClusters+1)] inverse interval widths
  double *bsg_coef;          // [nelements*(nClusters+1)*16] cubic coefficients of the 4 bases per interval
  double *bsg_invd;          // [nelements] inverse lookup cell width
  int *bsg_ncell;            // [nelements] number of lookup cells
  int *bsg_tab;              // [nelements*bsg_ncellmax] interval at the start of each cell
  int clusterCutoffType;      // cluster_cutoff_type: 0 = hat (1-(pc/r)^4)^4, 1 = C-infinity

  // ---- active learning: calibrated QBC + per-expert leverage ----
  int uncertaintyflag;
  int ncommittee;          // committee window size m
  double uq_eps;           // Gram regularization: lambda_k = eps*tr(G_k)/M
  double uq_wF;            // force weight in G_k (0 = energy-only)
  double *Lgram;           // [nelements*nClusters][M(M+1)/2] row-packed lower Cholesky factors
  double *uqref;           // [nelements*nClusters][3] = gamma_ref, sigmaE_ref, sigmaF_ref
  std::vector<double> uqbuf;
  std::vector<int> uqwin;

  void read_cluster_gram_file(const std::string &coeff_file);
  void uq_offsets(int *o, int Nj) const;
  int uq_scratch_size(int Nj) const;
  double *uq_scratch(int Nj);
  void uq_pca(double *pca, const double *bd, int typei) const;
  int uq_gate(double *P, double *dP, const double *pca, int typei, int &ks);
  int local_gate(double pca, int typei, double *P, double *dP, int &ks) const;
  int bspline_gate(double pca, int typei, double *P, double *dP, int &ks) const;
  void build_bspline_gate();
  int uq_window(int *win, const double *pca, int typei) const;
  void uq_committee(double &sE2, double &sF2, double *bd, double *bdd, int N,
                    const int *win, int typei, double *dc, double *F);
  void uq_training(double *Gram, double *val, int *grp, double *x, int *atomtype, int *alist,
                   int *jlist, int *pairnumsum, int natom, int pass);
  void peratom_uncertainty(double *out, double *bd, double *bdd, int Nj, double *tm, int *ti);

  double *bd;           // base descriptors
  double *bdd;          // derivatives of the base descriptors with respect to the atomic positions
  double *pd;           // multi-environment descriptors
  double *pdd;          // derivative of the multi-environment descriptors with respect to the atomic positions
  double *sumU;         // [Ne*K3*nrbf3]
  double *forcecoeff;   // [Ne*K3*nrbf3]
  double *tmpenvmem;    // [2*nMaxActiveClusters || 3*nClusters + 3*nComponents]


  int Njmax;
  int nCoeffPerElement;    // number of coefficients per element = (nl1 + Mdesc*nClusters)
  int nCoeffAll;    // number of coefficients for all elements = (nl1 + Mdesc*nClusters)*nelements
  int ncoeff;       // number of coefficients in the input file
  int ns;           // number of snapshots for Bessel radial basis functions
  int nrbfmax;      // number of orthogonal radial basis functions to keep (<=ns)

  int nd1, nd2, nd3, nd4, nd;     // number of global descriptors
  int nl1, nl2, nl3, nl4, nl;     // number of local descriptors
  int nrbf2, nrbf3, nrbf4;        // number of radial basis functions
  int nabf3, nabf4;               // number of angular basis functions
  int P3, P4;                     // angular polynomial degrees
  int K3, K4, Q4;                 // number of monomials
  int *pn3, *pq3_m, *pq3_d, *pc3; // arrays to compute 3-body angular basis functions
  int *pa4, *pb4, *pc4;           // arrays to compute 4-body angular basis functions
  int *ps3;                       // [K3] sign_k of monomial A_k for graded involution
  int *tmpint;
  int nintmem;    // number of integers in tmpint array
  int ndblmem;    // number of doubles in tmpmem array

  int L3min, L3max;
  int L4min, L4max;

  int nabf3_active, nabf4_active;
  int *p3_active, *p4_active;         // dense active -> full channel index
  int *dabf3_active, *dabf4_active;   // degree per active channel
  int *deg4_full;   // per-channel angular degree for full 4-body enumeration (length nabf4)

  // five-body descriptors
  int nrbf33, P33, nl33, nd33;

  // six-body descriptors
  int nrbf34, P34, nl34, nd34;

  // seven-body descriptors
  int nrbf44, P44, nl44, nd44;

  // cross descriptor indices (5-7 body)
  int *ind33l, *ind33r, *ind34l, *ind34r, *ind44l, *ind44r;

  EAPOD(LAMMPS *, const std::string &pod_file, const std::string &coeff_file);

  EAPOD(LAMMPS *lmp) : Pointers(lmp){};
  ~EAPOD() override;

  void read_pod_file(const std::string &pod_file);
  void read_model_coeff_file(const std::string &coeff_file);

  void read_pair_radii(double **&arr, const std::vector<std::string> &words,
                       int Ne, const char *name);

  int estimate_temp_memory(int Nj);
  void free_temp_memory();
  void allocate_temp_memory(int Nj);

  int estimate_temp_memory_md(int Nj);
  void grow_rij(int Nj);
  void allocate_desc_memory();

  //void mknewcoeff();

  void mknewcoeff(double *c, int nc);

  static inline int binom(int n, int k);
  static inline int npa(int d);
  static inline int nmono(int d);
  static inline int trinom(int p, int q, int r);
  static inline int monomial_idx(int p, int q, int r);
  static inline int fourbody_channels(int Pa, int *pa, int *deg);

  void snapshots(double *rbf, double *xij, double rin, double rmax, int N);

  void init_active_angular_ranges();

  static inline void cutoff_exp(double r, double invrmax, double e_v, double &fcut, double &dfcut);
  static inline void cutoff_hat(double r, double invrmax, double &fcut, double &dfcut);
  static inline void cluster_cutoff_hat(double pc, double inv_rcut2, double &fcut, double &dfcut);

  static inline void find_active_clusters(double pca, double* ledges, double* redges,
                                          const int nClusters, const int nMaxActiveClusters,
                                          int& ks, int& ke);

  void twobodydesc(double *d2, double *rbf2, int *tj, int N, int Ne);
  void twobodydescderiv(double *d2, double *dd2, double *rbf2, double *drbf2, double *rij, int *tj, int N);
  void twobody_forces(double *fij, double *cb2, double *drbf2, double *rij, int *tj, int Nj);

  void twobodydesc_bspline(double *d2, double *rbf2, int *base, int *tj, int N);
  void twobodydescderiv_bspline(double *d2, double *dd2, double *rbf2, double *drbf2, double *rij,
                                int *base, int *tj, int N);
  void twobody_forces_bspline(double *fij, double *cb2, double *drbf2, double *rij,
                              int *base, int *tj, int Nj);

  void threebodydesc(double *d3, double *sumU, int Ne);
  void threebodydescderiv(double *dd3, double *sumU, double *Ux, double *Uy, double *Uz,
                          int *tj, int N);
  void threebody_forcecoeff(double *fb3, double *cb3, double *sumU);

  void fourbodydesc(double *d4, double *sumU);
  void fourbodydescderiv(double *d4, double *dd4, double *sumU, double *Ux, double *Uy, double *Uz,
                         int *tj, int N);
  void fourbody_forcecoeff(double *fb4, double *cb4, double *sumU);

  void allbody_forces(double *fij, double *forcecoeff, double *rbf, double *drbf, double *rij,
                      double *abf, double *abfx, double *abfy, double *abfz, int *tj, int Nj);

  void descriptors(double *gd, double *gdd, double *basedesc, double *probdesc, double *x,
                   int *atomtype, int *alist, int *jlist, int *pairnumsum, int natom,
                   double *gdv = nullptr);

  void descriptors(double *gd, double *gdd, double *basedesc, double *x, int *atomtype, int *alist,
                   int *jlist, int *pairnumsum, int natom, double *gdv = nullptr);

  void peratombase_descriptors(double *bd, double *bdd, double *rij, double *temp, int *ti, int *tj, int Nj);
  double peratombase_coefficients(double *cb, double *bd, int *ti);
  double peratom_environment_descriptors(double *cb, double *bd, double *tm, int *ti);
  double peratom_local_environment_descriptors(double *cb, double *bd, double *tm, int *ti);

  void peratomenvironment_descriptors(double *P, double *dP_dR, double *B, double *dB_dR,
                                      double *tmp, int elem, int nNeighbors);

  void cluster_weight_derivatives(double *dP_dpca, const double *dD_dpca, const double *P, const double *D,
                                  double S1, int nk);
  void peratomlocalenvironment_descriptors(double *P, double *dP_dR, double *B, double *dB_dR,
                                           double *tmp, int elem, int nNeighbors);

  void base_descriptors(double *basedesc, double *x, int *atomtype, int *alist, int *jlist,
                        int *pairnumsum, int natom);

  void descriptors(double *basedesc, double *probdesc, double *x, int *atomtype, int *alist,
                   int *jlist, int *pairnumsum, int natom);

  double peratomenergyforce(double *fij, double *rij, double *temp, int *ti, int *tj, int Nj);
  double peratomenergyforce2(double *fij, double *rij, double *temp, int *ti, int *tj, int Nj);

  double energyforce(double *force, double *x, int *atomtype, int *alist, int *jlist,
                     int *pairnumsum, int natom, double *virial = nullptr);

  void tallyforce(double *force, double *fij, int *ai, int *aj, int N);

  void crossdesc(double *d12, double *d1, double *d2, int *ind1, int *ind2, int n12);
  void crossdescderiv(double *dd12, double *d1, double *d2, double *dd1, double *dd2, int *ind1,
                      int *ind2, int n12, int N);
  void crossdesc_reduction(double *cb1, double *cb2, double *c12, double *d1, double *d2, int *ind1,
                           int *ind2, int n12);

  void calculateClusterEdges(int nClusters, double nActiveClusters, int nComponents, int nelements);
};

}    // namespace LAMMPS_NS

#endif
