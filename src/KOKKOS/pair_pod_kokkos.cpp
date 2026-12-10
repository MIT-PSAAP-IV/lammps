// clang-format off
/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   aE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: Ngoc Cuong Nguyen (MIT) and Dionysios Sema (MIT)
------------------------------------------------------------------------- */

#include "pair_pod_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "math_const.h"
#include "memory_kokkos.h"
#include "neighbor_kokkos.h"
#include "neigh_request.h"

#include <cstring>
#include <utility>
#include <type_traits>
#include <algorithm>
#include <array>
#include <vector>

#include "eapod.h"

using namespace LAMMPS_NS;
using namespace MathConst;

static constexpr int GPU_CONCURRENCY_DIV = 1;

static constexpr int POD_MAX_NRBF  = 8;   // max nrbf3 held in registers
static constexpr int POD_MAX_NELEM = 2;   // max nelements in the fused sum
static constexpr int POD_MAX_DEG   = 4;   // max monomial degree (P3)
static constexpr int POD_MAX_ACT_CLS = 8; // max active clusters
static constexpr int POD_FC_TEAM = 256;       // team size of forcecoeff34()/fourbodydesc() on GPUs
static constexpr int POD_FC_ITEMS = 400;      // fc entries per team aimed at in forcecoeff34()
static constexpr int POD_FC_ATOMS = 16;       // max atoms per team of fourbodydesc()
static constexpr int POD_FC_SCRATCH = 16384;  // scratch bytes per team aimed at

// monomial direction table: 0 -> 1, 1 -> u, 2 -> v, 3 -> w
KOKKOS_FORCEINLINE_FUNCTION
KK_FLOAT pod_uvw_factor(const int c, const KK_FLOAT u, const KK_FLOAT v, const KK_FLOAT w)
{
  return (c == 1) ? u : ((c == 2) ? v : ((c == 3) ? w : (KK_FLOAT) 1.0));
}

enum{FS,FS_SHIFTEDSCALED};

KOKKOS_FORCEINLINE_FUNCTION constexpr int npa(int d)   { return d*(d+1)*(d+2)/6; }  // # monomials of degree < d
KOKKOS_FORCEINLINE_FUNCTION constexpr int nmono(int d) { return (d+1)*(d+2)/2;   }  // # monomials of degree == d

// Linear index of monomial u^p v^q w^r, d = p+q+r.
KOKKOS_FORCEINLINE_FUNCTION constexpr int pod_mono_index(int p, int q, int r) {
  const int d = p + q + r;
  return (d*(d+1)*(d+2))/6 + (d+1)*r - (r*(r-1))/2 + q;
}

/* ----------------------------------------------------------------------
   compile-time index usable on host and device
   (std::integral_constant::operator int is host-only under nvcc)
------------------------------------------------------------------------- */

template<int I>
struct pod_ic {
  static constexpr int value = I;
  KOKKOS_FORCEINLINE_FUNCTION constexpr operator int() const { return I; }
};

/* ----------------------------------------------------------------------
   compile-time loop: replaces #pragma unroll, index is a constant
------------------------------------------------------------------------- */

template<class F, int... I>
KOKKOS_FORCEINLINE_FUNCTION
void pod_static_for_impl(F &f, std::integer_sequence<int, I...>)
{
  (f(pod_ic<I>{}), ...);
}

template<int N, class F>
KOKKOS_FORCEINLINE_FUNCTION
void pod_static_for(F &&f)
{
  if constexpr (N > 0) pod_static_for_impl(f, std::make_integer_sequence<int, N>{});
}

/* ----------------------------------------------------------------------
   host-side runtime: compile-time integer dispatch, v in [Lo,Hi]
------------------------------------------------------------------------- */

template<int Lo, int Hi, class F>
inline void pod_dispatch_int(int v, F &&f)
{
  if constexpr (Lo <= Hi) {
    if (v == Lo) f(std::integral_constant<int, Lo>{});
    else pod_dispatch_int<Lo + 1, Hi>(v, f);
  }
}

/* ----------------------------------------------------------------------
   run a (j, EV_FLOAT&) kernel body without a reduction: the dummy
   accumulator is dead after inlining, so the global-virial code is removed
------------------------------------------------------------------------- */

template<class Body>
struct PODNoReduce {
  Body body;
  KOKKOS_INLINE_FUNCTION
  void operator()(const int j) const { EV_FLOAT ev; body(j, ev); }
};

/* ---------------------------------------------------------------------- */

template<class DeviceType>
PairPODKokkos<DeviceType>::PairPODKokkos(LAMMPS *lmp) : PairPOD(lmp)
{
  respa_enable = 0;

  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = EMPTY_MASK;
  datamask_modify = EMPTY_MASK;
  host_flag = (execution_space == HostKK);

  ni = 0;
  nimax = 0;
  nij = 0;
  nijmax = 0;
  atomBlockSize = getStreamingProcessorCount();
  if (comm->me == 0) utils::logmesg(lmp, "Atom Block Size: {:d}\n", atomBlockSize);
  nAtomBlocks = 0;
  timing = 0;
}

/* ----------------------------------------------------------------------
   check if allocated, since class can be destructed when incomplete
------------------------------------------------------------------------- */

template<class DeviceType>
PairPODKokkos<DeviceType>::~PairPODKokkos()
{
  if (copymode) return;

  memoryKK->destroy_kokkos(k_eatom,eatom);
  memoryKK->destroy_kokkos(k_vatom,vatom);
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

template<class DeviceType>
void PairPODKokkos<DeviceType>::init_style()
{
  // record the neighbor list style for both backends.  unlike other KOKKOS pair
  // styles the host backend does not fall back to the non-accelerated compute()
  // but runs the same kernels on a neighbor list copied over from a non-KOKKOS
  // list, and compute() reads neighflag to decide how the virial is tallied.

  neighflag = lmp->kokkos->neighflag;

  if (host_flag) {
    if (lmp->kokkos->nthreads > 1)
      error->all(FLERR,"Pair style pod/kk can currently only run on a single "
                         "CPU thread");

    PairPOD::init_style();
    return;
  }

  if (atom->tag_enable == 0) error->all(FLERR, "Pair style POD requires atom IDs");
  if (force->newton_pair == 0) error->all(FLERR, "Pair style POD requires newton pair on");

  auto request = neighbor->add_request(this, NeighConst::REQ_FULL);
  request->set_kokkos_host(std::is_same_v<DeviceType,LMPHostType> &&
                           !std::is_same_v<DeviceType,LMPDeviceType>);
  request->set_kokkos_device(std::is_same_v<DeviceType,LMPDeviceType>);
  if (neighflag == FULL)
    error->all(FLERR,"Must use half neighbor list style with pair pod/kk");
}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

template<class DeviceType>
double PairPODKokkos<DeviceType>::init_one(int i, int j)
{
  double cutone = PairPOD::init_one(i,j);

  k_cutsq.view_host()(i,j) = k_cutsq.view_host()(j,i) = static_cast<KK_FLOAT>(cutone*cutone);
  k_cutsq.modify_host();

  return cutone;
}

/* ----------------------------------------------------------------------
   set coeffs for one or more type pairs
------------------------------------------------------------------------- */

template<class DeviceType>
void PairPODKokkos<DeviceType>::coeff(int narg, char **arg)
{
  if (narg < 5) utils::missing_cmd_args(FLERR, "pair_coeff", error);

  PairPOD::coeff(narg,arg); // create a PairPOD object

  copy_from_pod_class(PairPOD::fastpodptr); // copy parameters and arrays from pod class

  int n = atom->ntypes + 1;
  MemKK::realloc_kokkos(d_map, "pair_pod:map", n);

  MemKK::realloc_kokkos(k_cutsq, "pair_pod:cutsq", n, n);
  //d_cutsq = k_cutsq.template view<DeviceType>();

  MemKK::realloc_kokkos(k_scale, "pair_pod:scale", n, n);
  d_scale = k_scale.template view<DeviceType>();

  // Set up element lists

  auto h_map = Kokkos::create_mirror_view(d_map);

  for (int i = 1; i <= atom->ntypes; i++)
    h_map(i) = map[i];

  Kokkos::deep_copy(d_map,h_map);

  MemKK::realloc_kokkos(rin, "pair_pod:rin", nelements, nelements);
  auto h_rin = Kokkos::create_mirror_view(rin);
  for (int i = 0; i < nelements; i++)
    for (int j = 0; j < nelements; j++) {
      h_rin(i, j) = static_cast<KK_FLOAT>(fastpodptr->rin[i][j]);
    }

  Kokkos::deep_copy(rin, h_rin);

  MemKK::realloc_kokkos(rcut, "pair_pod:rcut", nelements, nelements);
  auto h_rcut = Kokkos::create_mirror_view(rcut);
  for (int i = 0; i < nelements; i++)
    for (int j = 0; j < nelements; j++) {
      h_rcut(i, j) = static_cast<KK_FLOAT>(fastpodptr->rcut[i][j]);
    }

  Kokkos::deep_copy(rcut, h_rcut);

  MemKK::realloc_kokkos(invrdiff, "pair_pod:invrdiff", nelements, nelements);
  auto h_invrdiff = Kokkos::create_mirror_view(invrdiff);
  for (int i = 0; i < nelements; i++)
    for (int j = 0; j < nelements; j++) {
      h_invrdiff(i, j) = static_cast<KK_FLOAT>(fastpodptr->invrdiff[i][j]);
    }

  Kokkos::deep_copy(invrdiff, h_invrdiff);

  MemKK::realloc_kokkos(rcutsq, "pair_pod:rcutsq", nelements, nelements);
  auto h_rcutsq = Kokkos::create_mirror_view(rcutsq);
  for (int i = 0; i < nelements; i++)
    for (int j = 0; j < nelements; j++) {
      h_rcutsq(i, j) = static_cast<KK_FLOAT>(fastpodptr->rcutsq[i][j]);
    }
  d_cutsq = k_cutsq.template view<DeviceType>();
  Kokkos::deep_copy(rcutsq, h_rcutsq);

}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairPODKokkos<DeviceType>::allocate()
{
  PairPOD::allocate();
}

namespace {
template<class DeviceType>
struct FindMaxNumNeighs {
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  NeighListKokkos<DeviceType> k_list;

  FindMaxNumNeighs(NeighListKokkos<DeviceType>* nl): k_list(*nl) {}
  ~FindMaxNumNeighs() {k_list.copymode = 1;}

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator() (const int& ii, int& max_neighs) const {
    const int i = k_list.d_ilist[ii];
    const int num_neighs = k_list.d_numneigh[i];
    if (max_neighs<num_neighs) max_neighs = num_neighs;
  }
};
}    // namespace

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void PairPODKokkos<DeviceType>::compute(int eflag_in, int vflag_in)
{
  eflag = eflag_in;
  vflag = vflag_in;

  if (neighflag == FULL) no_virial_fdotr_compute = 1;

  ev_init(eflag,vflag,0);

  // reallocate per-atom arrays if necessary
  if (eflag_atom) {
    memoryKK->destroy_kokkos(k_eatom,eatom);
    memoryKK->create_kokkos(k_eatom,eatom,maxeatom,"pair:eatom");
    d_eatom = k_eatom.view<DeviceType>();
  }
  if (vflag_atom) {
    memoryKK->destroy_kokkos(k_vatom,vatom);
    memoryKK->create_kokkos(k_vatom,vatom,maxvatom,"pair:vatom");
    d_vatom = k_vatom.view<DeviceType>();
  }

  copymode = 1;
  int newton_pair = force->newton_pair;
  if (newton_pair == false)
    error->all(FLERR,"PairPODKokkos requires 'newton on'");

  atomKK->sync(execution_space,X_MASK|F_MASK|TYPE_MASK);
  x = atomKK->k_x.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();

  maxneigh = 0;
  if (host_flag) {
    inum = list->inum;
    d_numneigh = typename AT::t_int_1d("pair_pod:numneigh",inum);
    for (int i=0; i<inum; i++) d_numneigh(i) = list->numneigh[i];
    d_ilist = typename AT::t_int_1d("pair_pod:ilist",inum);
    for (int i=0; i<inum; i++) d_ilist(i) = list->ilist[i];

    int maxn = 0;
    for (int i=0; i<inum; i++)
      if (maxn < list->numneigh[i]) maxn = list->numneigh[i];
    MemoryKokkos::realloc_kokkos(d_neighbors,"neighlist:neighbors",inum,maxn);
    for (int i=0; i<inum; i++) {
      int gi = list->ilist[i];
      int m = list->numneigh[gi];
      if (maxneigh<m) maxneigh = m;
      for (int l = 0; l < m; l++) {           // loop over each atom around atom i
        d_neighbors(gi, l) = list->firstneigh[gi][l];
      }
    }
  }
  else {
    NeighListKokkos<DeviceType>* k_list = static_cast<NeighListKokkos<DeviceType>*>(list);
    d_numneigh = k_list->d_numneigh;
    d_neighbors = k_list->d_neighbors;
    d_ilist = k_list->d_ilist;
    inum = list->inum;
    int maxneighs;
    Kokkos::parallel_reduce("PairPODKokkos::find_max_neighs",inum, FindMaxNumNeighs<DeviceType>(k_list), Kokkos::Max<int>(maxneighs));
    maxneigh = maxneighs;
  }

  // determine the number of atom blocks and divide atoms into blocks
  nAtomBlocks = calculateNumberOfIntervals(inum, atomBlockSize);
  if (nAtomBlocks > 100) nAtomBlocks = 100;
  divideInterval(atomBlocks, inum, nAtomBlocks);

  int nmax = 0;
  for (int block=0; block<nAtomBlocks; block++) {
    int n = atomBlocks[block+1] - atomBlocks[block];
    if (nmax < n) nmax = n;
  }
  grow_atoms(nmax);
  grow_pairs(nmax*maxneigh);

  for (int block=0; block<nAtomBlocks; block++) {
    int gi1 = atomBlocks[block]-1;
    int gi2 = atomBlocks[block+1]-1;
    ni = gi2 - gi1; // total number of atoms in the current atom block

    // calculate the total number of pairs (i,j) in the current atom block
    nij = NeighborCount(numij, gi1, ni);

    // obtain the neighbors within rcut
    NeighborList(rr, rhat, numij, typeai, idxi, ai, aj, ti, tj, gi1, ni, nij);

    // compute atomic energy and force for the current atom block
    blockatom_energyforce(ei, ni, nij);

    // tally atomic energy to global energy
    tallyenergy(ei, gi1, ni);
  }

  if (vflag_fdotr) pair_virial_fdotr_compute(this);

  if (eflag_atom) {
    k_eatom.template modify<DeviceType>();
    k_eatom.sync_host();
  }

  if (vflag_atom) {
    k_vatom.template modify<DeviceType>();
    k_vatom.sync_host();
  }

  atomKK->modified(execution_space,F_MASK);

  copymode = 0;
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::copy_from_pod_class(EAPOD *podptr)
{
  nelements = podptr->nelements; // number of elements
  onebody = podptr->onebody;   // one-body descriptors
  besseldegree = podptr->besseldegree; // degree of Bessel functions
  inversedegree = podptr->inversedegree; // degree of inverse functions
  nbesselpars = podptr->nbesselpars;  // number of Bessel parameters
  nCoeffPerElement = podptr->nCoeffPerElement; // number of coefficients per element = (nl1 + Mdesc*nClusters)
  nl1 = podptr->nl1;  // number of one-body descriptors
  nl2 = podptr->nl2;  // number of two-body descriptors
  nl3 = podptr->nl3;  // number of three-body descriptors
  nl4 = podptr->nl4;  // number of four-body descriptors
  nl33 = podptr->nl33; // number of three-body x three-body descriptors
  nl34 = podptr->nl34; // number of three-body x four-body descriptors
  nl44 = podptr->nl44; // number of four-body x four-body descriptors
  nl = podptr->nl;   // number of local descriptors
  ns = podptr->ns;
  nrbfmax = podptr->nrbfmax;
  nrbf2 = podptr->nrbf2;
  nrbf3 = podptr->nrbf3;
  nrbf4 = podptr->nrbf4;
  nabf3 = podptr->nabf3;     // number of three-body angular basis functions
  nabf4 = podptr->nabf4;     // number of four-body angular basis functions
  nabf3_active = podptr->nabf3_active;     // number of three-body angular basis functions
  nabf4_active = podptr->nabf4_active;     // number of four-body angular basis functions
  P3 = podptr->P3;           // polynomial degree of three-body angular basis [0,...,P3]
  K3 = podptr->K3;           // number of three-body monomials
  K4 = podptr->K4;           // number of four-body monomials
  Q4 = podptr->Q4;           // number of four-body monomial coefficients
  nClusters = podptr->nClusters; // number of environment clusters
  nComponents = podptr->nComponents; // number of principal components
  Mdesc = podptr->Mdesc; // number of base descriptors
  eapod = podptr->eapod; // boolean for ea-pod method
  localeapod = podptr->localeapod; // boolean for local ea-pod method
  nActiveClusters = static_cast<KK_FLOAT>(podptr->nActiveClusters); // average number of active clusters
  nMaxActiveClusters = podptr->nMaxActiveClusters; // max number of active clusters
  clusterCutoffType = podptr->clusterCutoffType;
  clusterKernelType = podptr->clusterKernelType;
  gateType = podptr->gateType;
  use_hermite   = podptr->use_hermite;
  nhermite_bins = podptr->nhermite_bins;
  use_bspline   = podptr->use_bspline;
  bs_ileft = podptr->bs_ileft;
  bs_nb = podptr->bs_nb;

  // compile-time kernel limits
  if (nrbf3 < 0 || nrbf3 > POD_MAX_NRBF)
    error->all(FLERR, "pod/kk: nrbf3 = {} outside [0,{}]", nrbf3, POD_MAX_NRBF);
  if (nelements < 1 || nelements > POD_MAX_NELEM)
    error->all(FLERR, "pod/kk: nelements = {} outside [1,{}]", nelements, POD_MAX_NELEM);
  if (P3 < 1 || P3 > POD_MAX_DEG)
    error->all(FLERR, "pod/kk: P3 = {} outside [1,{}]", P3, POD_MAX_DEG);
  if (localeapod && (nMaxActiveClusters < 1 || nMaxActiveClusters > POD_MAX_ACT_CLS))
    error->all(FLERR, "pod/kk: nMaxActiveClusters = {} outside [1,{}]",
               nMaxActiveClusters, POD_MAX_ACT_CLS);

  MemKK::realloc_kokkos(coefficients, "pair_pod:coefficients", nCoeffPerElement * nelements);
  auto h_coefficients = Kokkos::create_mirror_view(coefficients);
  for (int i=0; i<nCoeffPerElement * nelements; i++) h_coefficients[i] = static_cast<KK_FLOAT>(podptr->coeff[i]);
  Kokkos::deep_copy(coefficients, h_coefficients);

  if (use_bspline) {
    const int npair = nelements * nelements;

    MemKK::realloc_kokkos(bs_r0, "pair_pod:bs_r0", npair);
    MemKK::realloc_kokkos(bs_invh, "pair_pod:bs_invh", npair);

    auto h_bsr0   = Kokkos::create_mirror_view(bs_r0);
    auto h_bsinvh = Kokkos::create_mirror_view(bs_invh);

    for (int i = 0; i < npair; ++i) {
      h_bsr0(i)   = static_cast<KK_FLOAT>(podptr->bs_r0[i]);
      h_bsinvh(i) = static_cast<KK_FLOAT>(podptr->bs_invh[i]);
    }

    Kokkos::deep_copy(bs_r0, h_bsr0);
    Kokkos::deep_copy(bs_invh, h_bsinvh);
  }

  if (use_hermite) {
    const int npair = nelements * nelements;
    const size_t ncoef = (size_t)npair * (size_t)nhermite_bins * (size_t)nrbfmax * 4ull;

    MemKK::realloc_kokkos(hermite_r0, "pair_pod:hermite_r0", npair);
    MemKK::realloc_kokkos(hermite_invdr, "pair_pod:hermite_invdr", npair);
    MemKK::realloc_kokkos(rbf_hermite_coeffs, "pair_pod:rbf_hermite_coeffs", ncoef);

    auto h_r0    = Kokkos::create_mirror_view(hermite_r0);
    auto h_invdr = Kokkos::create_mirror_view(hermite_invdr);
    auto h_coef  = Kokkos::create_mirror_view(rbf_hermite_coeffs);

    for (int i = 0; i < npair; ++i) {
      h_r0(i)    = static_cast<KK_FLOAT>(podptr->hermite_r0[i]);
      h_invdr(i) = static_cast<KK_FLOAT>(podptr->hermite_invdr[i]);
    }
    for (size_t i = 0; i < ncoef; ++i) {
      h_coef(i) = static_cast<KK_FLOAT>(podptr->rbf_hermite_coeffs[i]);
    }

    Kokkos::deep_copy(hermite_r0, h_r0);
    Kokkos::deep_copy(hermite_invdr, h_invdr);
    Kokkos::deep_copy(rbf_hermite_coeffs, h_coef);
  } else {
    const int nbc = nelements * nelements * nbesselpars;
    MemKK::realloc_kokkos(bessel_neg_alpha, "pair_pod:bessel_neg_alpha", nbc);
    MemKK::realloc_kokkos(bessel_pi_inv_t1, "pair_pod:bessel_pi_inv_t1", nbc);
    MemKK::realloc_kokkos(bessel_dx_factor, "pair_pod:bessel_dx_factor", nbc);

    auto h_neg_alpha = Kokkos::create_mirror_view(bessel_neg_alpha);
    auto h_pi_inv_t1 = Kokkos::create_mirror_view(bessel_pi_inv_t1);
    auto h_dx_factor = Kokkos::create_mirror_view(bessel_dx_factor);

    for (int it = 0; it < nelements; ++it) {
      for (int jt = 0; jt < nelements; ++jt) {
        const EAPOD::BesselConst *bc = podptr->bessel_const(it, jt);
        for (int j = 0; j < nbesselpars; ++j) {
          const int idx = (it * nelements + jt) * nbesselpars + j;
          h_neg_alpha[idx] = static_cast<KK_FLOAT>(bc[j].neg_alpha);
          h_pi_inv_t1[idx] = static_cast<KK_FLOAT>(bc[j].pi_inv_t1);
          h_dx_factor[idx] = static_cast<KK_FLOAT>(bc[j].dx_factor);
        }
      }
    }
    Kokkos::deep_copy(bessel_neg_alpha, h_neg_alpha);
    Kokkos::deep_copy(bessel_pi_inv_t1, h_pi_inv_t1);
    Kokkos::deep_copy(bessel_dx_factor, h_dx_factor);

    const int ns2   = ns * ns;
    const int npair = nelements * nelements;
    MemKK::realloc_kokkos(Phi, "pair_pod:Phi", npair * ns2);
    auto h_Phi = Kokkos::create_mirror_view(Phi);
    for (int i=0; i<npair * ns2; i++) h_Phi[i] = static_cast<KK_FLOAT>(podptr->Phi[i]);
    Kokkos::deep_copy(Phi, h_Phi);
  }

  if (eapod) {
    MemKK::realloc_kokkos(Proj, "pair_pod:Proj",  Mdesc * nComponents * nelements);
    auto h_Proj = Kokkos::create_mirror_view(Proj);
    for (int i=0; i<Mdesc * nComponents * nelements; i++) h_Proj[i] = static_cast<KK_FLOAT>(podptr->Proj[i]);
    Kokkos::deep_copy(Proj, h_Proj);

    int ncce = nClusters * nComponents * nelements;
    MemKK::realloc_kokkos(Centroids, "pair_pod:Centroids", ncce);
    auto h_Centroids = Kokkos::create_mirror_view(Centroids);
    for (int i=0; i<ncce; i++) h_Centroids[i] = static_cast<KK_FLOAT>(podptr->Centroids[i]);
    Kokkos::deep_copy(Centroids, h_Centroids);

    if (localeapod) {
      auto copy_d = [](t_pod_1d &v, const char *name, const double *src, int n) {
        MemKK::realloc_kokkos(v, name, n);
        auto h = Kokkos::create_mirror_view(v);
        for (int q = 0; q < n; q++) h[q] = static_cast<KK_FLOAT>(src[q]);
        Kokkos::deep_copy(v, h);
      };
      copy_d(invLeftClusterRcut, "pair_pod:invLeftClusterRcut", podptr->invLeftClusterRcut, ncce);
      copy_d(invRightClusterRcut, "pair_pod:invRightClusterRcut", podptr->invRightClusterRcut, ncce);
      copy_d(leftClusterEdges, "pair_pod:leftClusterEdges", podptr->leftClusterEdges, ncce);
      copy_d(rightClusterEdges, "pair_pod:rightClusterEdges", podptr->rightClusterEdges, ncce);
      copy_d(clusterKernelPar, "pair_pod:clusterKernelPar", podptr->clusterKernelPar, ncce);

      if (gateType == 1) {
        auto copy_i = [](t_pod_1i &v, const char *name, const int *src, int n) {
          MemKK::realloc_kokkos(v, name, n);
          auto h = Kokkos::create_mirror_view(v);
          for (int q = 0; q < n; q++) h[q] = src[q];
          Kokkos::deep_copy(v, h);
        };
        bsgate.K = nClusters;
        bsgate.ncellmax = podptr->bsg_ncellmax;
        copy_d(bsgate.x, "pair_pod:bsg_x", podptr->bsg_x, (nClusters + 2) * nelements);
        copy_d(bsgate.invh, "pair_pod:bsg_invh", podptr->bsg_invh, (nClusters + 1) * nelements);
        copy_d(bsgate.coef, "pair_pod:bsg_coef", podptr->bsg_coef, 16 * (nClusters + 1) * nelements);
        copy_d(bsgate.invd, "pair_pod:bsg_invd", podptr->bsg_invd, nelements);
        copy_i(bsgate.ncell, "pair_pod:bsg_ncell", podptr->bsg_ncell, nelements);
        copy_i(bsgate.tab, "pair_pod:bsg_tab", podptr->bsg_tab, podptr->bsg_ncellmax * nelements);
      }
    }
  }

  MemKK::realloc_kokkos(pn3, "pn3", nabf3+1);
  MemKK::realloc_kokkos(pq_m, "pq_m", K3);
  MemKK::realloc_kokkos(pq_d, "pq_d", K3);
  MemKK::realloc_kokkos(pc3, "pc3", K3);

  auto h_pn3 = Kokkos::create_mirror_view(pn3);
  for (int i=0; i<nabf3+1; i++) h_pn3[i] = podptr->pn3[i];
  Kokkos::deep_copy(pn3, h_pn3);

  auto h_pq_m = Kokkos::create_mirror_view(pq_m);
  auto h_pq_d = Kokkos::create_mirror_view(pq_d);
  for (int i = 0; i < K3; i++) {
    h_pq_m[i] = podptr->pq3_m[i];
    h_pq_d[i] = podptr->pq3_d[i];
  }
  Kokkos::deep_copy(pq_m, h_pq_m);
  Kokkos::deep_copy(pq_d, h_pq_d);

  auto h_pc3 = Kokkos::create_mirror_view(pc3);
  for (int i = 0; i < K3; i++) h_pc3[i] = podptr->pc3[i];
  Kokkos::deep_copy(pc3, h_pc3);

  MemKK::realloc_kokkos(p3_active, "p3_active", nabf3_active);
  auto h_p3_active = Kokkos::create_mirror_view(p3_active);
  for (int i=0; i<nabf3_active; i++) h_p3_active[i] = podptr->p3_active[i];
  Kokkos::deep_copy(p3_active, h_p3_active);

  build_monomial_factors(pq_m, pq_d, K3);

  if (nl4 > 0) {
    // restricted 4-body window: the active channels p4_active[a] = p0 + a are a contiguous block,
    // because the channel degrees deg4_full[p] do not decrease with p.  The device tables keep only
    // that block (offsets rebased to 0), so nabf4 and Q4 below count active channels and monomial
    // triples, and every 4-body kernel indexes d4/cb4 with stride nabf4_active as the CPU (nl4).
    const int p0 = podptr->p4_active[0];
    for (int a = 1; a < nabf4_active; a++)
      if (podptr->p4_active[a] != p0 + a)
        error->all(FLERR, "pod/kk: active four-body channels are not contiguous");
    const int q0 = podptr->pa4[p0];
    const int Q4full = podptr->Q4;
    nabf4 = nabf4_active;
    Q4 = podptr->pa4[p0 + nabf4] - q0;

    MemKK::realloc_kokkos(pa4, "pa4", nabf4+1);
    MemKK::realloc_kokkos(pb4, "pb4", Q4*3);
    MemKK::realloc_kokkos(pc4, "pc4", Q4);

    auto h_pa4 = Kokkos::create_mirror_view(pa4);
    for (int i = 0; i < nabf4+1; i++) h_pa4[i] = podptr->pa4[p0 + i] - q0;
    Kokkos::deep_copy(pa4, h_pa4);

    auto h_pb4 = Kokkos::create_mirror_view(pb4);
    for (int d = 0; d < 3; d++)
      for (int i = 0; i < Q4; i++) h_pb4[i + Q4 * d] = podptr->pb4[q0 + i + Q4full * d];
    Kokkos::deep_copy(pb4, h_pb4);

    auto h_pc4 = Kokkos::create_mirror_view(pc4);
    for (int i = 0; i < Q4; i++) h_pc4[i] = podptr->pc4[q0 + i];
    Kokkos::deep_copy(pc4, h_pc4);
  }

  build_gather_tables();

  if (nl33 > 0) {
    MemKK::realloc_kokkos(ind33l, "pair_pod:ind33l", nl33);
    MemKK::realloc_kokkos(ind33r, "pair_pod:ind33r", nl33);

    auto h_ind33l = Kokkos::create_mirror_view(ind33l);
    for (int i = 0; i < nl33; i++) h_ind33l[i] = podptr->ind33l[i];
    Kokkos::deep_copy(ind33l, h_ind33l);

    auto h_ind33r = Kokkos::create_mirror_view(ind33r);
    for (int i = 0; i < nl33; i++) h_ind33r[i] = podptr->ind33r[i];
    Kokkos::deep_copy(ind33r, h_ind33r);
  }

  if (nl34 > 0) {
    MemKK::realloc_kokkos(ind34l, "pair_pod:ind34l", nl34);
    MemKK::realloc_kokkos(ind34r, "pair_pod:ind34r", nl34);

    auto h_ind34l = Kokkos::create_mirror_view(ind34l);
    for (int i = 0; i < nl34; i++) h_ind34l[i] = podptr->ind34l[i];
    Kokkos::deep_copy(ind34l, h_ind34l);

    auto h_ind34r = Kokkos::create_mirror_view(ind34r);
    for (int i = 0; i < nl34; i++) h_ind34r[i] = podptr->ind34r[i];
    Kokkos::deep_copy(ind34r, h_ind34r);
  }

  if (nl44 > 0) {
    MemKK::realloc_kokkos(ind44l, "pair_pod:ind44l", nl44);
    MemKK::realloc_kokkos(ind44r, "pair_pod:ind44r", nl44);

    auto h_ind44l = Kokkos::create_mirror_view(ind44l);
    for (int i = 0; i < nl44; i++) h_ind44l[i] = podptr->ind44l[i];
    Kokkos::deep_copy(ind44l, h_ind44l);

    auto h_ind44r = Kokkos::create_mirror_view(ind44r);
    for (int i = 0; i < nl44; i++) h_ind44r[i] = podptr->ind44r[i];
    Kokkos::deep_copy(ind44r, h_ind44r);
  }
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::build_monomial_factors(t_pod_1i d_pq_m, t_pod_1i d_pq_d, const int K3)
{
  auto h_m = Kokkos::create_mirror_view(d_pq_m);  Kokkos::deep_copy(h_m, d_pq_m);
  auto h_d = Kokkos::create_mirror_view(d_pq_d);  Kokkos::deep_copy(h_d, d_pq_d);

  std::vector<int> deg(K3, 0), ex(3*K3, 0);   // exponents (p,q,r) per monomial
  for (int k = 1; k < K3; ++k) {
    const int par = h_m(k);
    deg[k] = deg[par] + 1;
    for (int c = 0; c < 3; ++c) ex[3*k+c] = ex[3*par+c];
    ex[3*k + h_d(k) - 1]++;
  }
  const int maxdeg = std::max(1, *std::max_element(deg.begin(), deg.end()));
  if (maxdeg != P3) error->all(FLERR, "pod/kk: monomial degrees mismatch with eapod.cpp");

  // allbody_forces relies on the closed-form ordering: verify it once
  for (int k = 0; k < K3; ++k) {
    const int q = ex[3*k+1], r = ex[3*k+2], d = deg[k];
    const int kk = npa(d) + (d+1)*r - (r*(r-1))/2 + q;
    if (kk != k) error->all(FLERR, "pod/kk: monomial ordering mismatch with allbody_forces");
  }

  MemKK::realloc_kokkos(pq_f, "pod:pq_f", P3*K3);
  auto h_f = Kokkos::create_mirror_view(pq_f);
  for (int k = 0; k < K3; ++k) {
    int tmp[POD_MAX_DEG], n = 0;
    for (int kk = k; kk != 0; kk = h_m(kk)) tmp[n++] = h_d(kk);
    for (int t = 0; t < n; ++t)  h_f(P3*k + t) = tmp[n-1-t];
    for (int t = n; t < P3; ++t) h_f(P3*k + t) = 0;   // padding: slot 0 = 1.0
  }
  Kokkos::deep_copy(pq_f, h_f);
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::divideInterval(int *intervals, int N, int M)
{
  int intervalSize = N / M; // Basic size of each interval
  int remainder = N % M;    // Remainder to distribute
  intervals[0] = 1;         // Start of the first interval
  for (int i = 1; i <= M; i++) {
    intervals[i] = intervals[i - 1] + intervalSize + (remainder > 0 ? 1 : 0);
    if (remainder > 0) {
      remainder--;
    }
  }
}

template<class DeviceType>
int PairPODKokkos<DeviceType>::calculateNumberOfIntervals(int N, int intervalSize)
{
  int M = N / intervalSize;
  if (N % intervalSize != 0) {
    M++; // Add an additional interval to cover the remainder
  }

  return M;
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::grow_atoms(int Ni)
{
  if (Ni > nimax) {
    nimax = Ni;
    MemKK::realloc_kokkos(numij, "pair_pod:numij", nimax+1);
    MemKK::realloc_kokkos(ei, "pair_pod:ei", nimax);
    MemKK::realloc_kokkos(typeai, "pair_pod:typeai", nimax);
    int n = nimax * nelements * K3 * nrbf3;
    MemKK::realloc_kokkos(sumU, "pair_pod:sumU", n);
    MemKK::realloc_kokkos(forcecoeff, "pair_pod:forcecoeff", n);
    MemKK::realloc_kokkos(bd, "pair_pod:bd", nimax * Mdesc);
    MemKK::realloc_kokkos(cb, "pair_pod:cb", nimax * Mdesc);

    if (!localeapod && eapod) {
      int envtmpmem = 1 + 2*nComponents + 3*nClusters;
      MemKK::realloc_kokkos(pd, "pair_pod:pd", nimax * envtmpmem);
    }

    Kokkos::deep_copy(numij, 0);
  }
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::grow_pairs(int Nij)
{
  if (Nij > nijmax) {
    nijmax = Nij;
    MemKK::realloc_kokkos(rr,   "pair_pod:rr",   nijmax);
    MemKK::realloc_kokkos(rhat, "pair_pod:rhat", 3 * nijmax);

    MemKK::realloc_kokkos(idxi, "pair_pod:idxi", nijmax);
    MemKK::realloc_kokkos(ai, "pair_pod:ai", nijmax);
    MemKK::realloc_kokkos(aj, "pair_pod:aj", nijmax);
    MemKK::realloc_kokkos(ti, "pair_pod:ti", nijmax);
    MemKK::realloc_kokkos(tj, "pair_pod:tj", nijmax);

    // Radial basis (nrbfmax = nrbf2 >= nrbf3)
    MemKK::realloc_kokkos(rbf, "pair_pod:rbf", nijmax * nrbfmax);
    MemKK::realloc_kokkos(drbf, "pair_pod:drbf", nijmax * nrbfmax);

    // Options:
    // 1) B-spline two-body radial basis: 4 active splines (of nrbf2 total)
    //    and Bessel for many-body (>= 3-body) radial basis (nrbfmax = nrbf3)
    // 2) Bessel for all body-order (nrbfmax = nrbf2)
    if (use_bspline) {
      MemKK::realloc_kokkos(rbf2, "pair_pod:rbf2", 4 * nijmax);
      MemKK::realloc_kokkos(drbf2, "pair_pod:drbf2", 4 * nijmax);
      MemKK::realloc_kokkos(bs_base, "pair_pod:bs_base", nijmax);
    } else {
      rbf2 = rbf;
      drbf2 = drbf;
    }

    if (!use_hermite) {
      MemKK::realloc_kokkos(rbft,  "pair_pod:rbft",  nijmax * ns);
      MemKK::realloc_kokkos(drbft, "pair_pod:drbft", nijmax * ns);
    }
  }
}

template<class DeviceType>
int PairPODKokkos<DeviceType>::NeighborCount(t_pod_1i l_numij, int gi1, int Ni)
{
  // create local shadow views for KOKKOS_LAMBDA to pass them into parallel_for
  auto l_ilist = d_ilist;
  auto l_x = x;
  auto l_numneigh = d_numneigh;
  auto l_neighbors = d_neighbors;
  auto l_map = d_map;
  auto l_type = type;
  auto l_rcutsq = rcutsq;

  // compute number of pairs for each atom i
  Kokkos::parallel_for("NeighborCount", typename Kokkos::TeamPolicy<DeviceType>(Ni, Kokkos::AUTO), KOKKOS_LAMBDA(const typename Kokkos::TeamPolicy<DeviceType>::member_type& team) {
    int i = team.league_rank();
    int gi = l_ilist(gi1 + i);
    int itype = l_map(l_type(gi));
    KK_FLOAT xi0 = l_x(gi, 0);
    KK_FLOAT xi1 = l_x(gi, 1);
    KK_FLOAT xi2 = l_x(gi, 2);
    int jnum = l_numneigh(gi);
    int ncount = 0;
    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team,jnum),
        [&] (const int jj, int& count) {
      int gj = l_neighbors(gi,jj);
      gj &= NEIGHMASK;
      int jtype = l_map(l_type(gj));
      KK_FLOAT delx = xi0 - l_x(gj,0);
      KK_FLOAT dely = xi1 - l_x(gj,1);
      KK_FLOAT delz = xi2 - l_x(gj,2);
      KK_FLOAT rsq = delx*delx + dely*dely + delz*delz;
      if (rsq < l_rcutsq(itype,jtype)) count++;
    },ncount);

    l_numij(i+1) = ncount;
  });

  // accumalative sum
  Kokkos::parallel_scan("InclusivePrefixSum", Kokkos::RangePolicy<DeviceType>(0,Ni + 1), KOKKOS_LAMBDA(int i, int& update, const bool final) {
    if (i > 0) {
      update += l_numij(i);
      if (final) {
        l_numij(i) = update;
      }
    }
  });

  int total_neighbors = 0;
  Kokkos::deep_copy(Kokkos::View<int,Kokkos::HostSpace>(&total_neighbors), Kokkos::subview(l_numij, Ni));

  return total_neighbors;
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::NeighborList(t_pod_1d l_rr, t_pod_1d l_rhat, t_pod_1i l_numij,
  t_pod_1i l_typeai, t_pod_1i l_idxi, t_pod_1i l_ai, t_pod_1i l_aj, t_pod_1i l_ti, t_pod_1i l_tj,
  int gi1, int Ni, int Nij)
{
  auto l_ilist = d_ilist;
  auto l_x = x;
  auto l_numneigh = d_numneigh;
  auto l_neighbors = d_neighbors;
  auto l_map = d_map;
  auto l_type = type;
  auto l_rcutsq = rcutsq;

  Kokkos::parallel_for("NeighborList", typename Kokkos::TeamPolicy<DeviceType>(Ni, Kokkos::AUTO),
    KOKKOS_LAMBDA(const typename Kokkos::TeamPolicy<DeviceType>::member_type& team) {
    const int i = team.league_rank();
    const int gi = l_ilist(gi1 + i);
    const int itype = l_map(l_type(gi));
    l_typeai(i) = itype;
    const KK_FLOAT xi0 = l_x(gi, 0);
    const KK_FLOAT xi1 = l_x(gi, 1);
    const KK_FLOAT xi2 = l_x(gi, 2);
    const int jnum = l_numneigh(gi);
    const int nij0 = l_numij(i);
    Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, jnum),
        [&] (const int jj, int& offset, bool final) {
      int gj = l_neighbors(gi, jj);
      gj &= NEIGHMASK;
      const int jtype = l_map(l_type(gj));
      const KK_FLOAT delx = l_x(gj,0) - xi0;
      const KK_FLOAT dely = l_x(gj,1) - xi1;
      const KK_FLOAT delz = l_x(gj,2) - xi2;
      const KK_FLOAT rsq = delx*delx + dely*dely + delz*delz;
      if (rsq >= l_rcutsq(itype,jtype)) return;
      if (final) {
        const int n = nij0 + offset;
        const KK_FLOAT r = Kokkos::sqrt(rsq);
        const KK_FLOAT s = (KK_FLOAT) 1.0 / r;
        l_rr(n)           = r;
        l_rhat(n)         = delx * s;
        l_rhat(n +   Nij) = dely * s;
        l_rhat(n + 2*Nij) = delz * s;
        l_idxi(n) = i;
        l_ai(n) = gi;
        l_aj(n) = gj;
        l_ti(n) = itype;
        l_tj(n) = jtype;
      }
      offset++;
    });
  });
}

template <class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void PairPODKokkos<DeviceType>::cutoff_exp(const KK_FLOAT y, const KK_FLOAT invrmax, const KK_FLOAT e_v,
                            KK_FLOAT &fcut, KK_FLOAT &dfcut)
{
  // y  = r * invrmax
  // f  = e_v * exp(-1/sqrt((y^3-1)^2 + 1e-6))
  // df = f * 3*invrmax*y^2*(y^3-1) / (y4*y5)
  //const KK_FLOAT y  = r * invrmax;
  const KK_FLOAT y2 = y * y;
  const KK_FLOAT y3 = y * y2 - static_cast<KK_FLOAT>(1.0);
  const KK_FLOAT y4 = y3 * y3 + static_cast<KK_FLOAT>(1.0e-6);
  const KK_FLOAT y5 = Kokkos::sqrt(y4);

  fcut  = e_v * Kokkos::exp(static_cast<KK_FLOAT>(-1.0) / y5);  // argument is always negative
  dfcut = fcut * (static_cast<KK_FLOAT>(3.0) * invrmax * y2 * y3) / (y4 * y5);
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::radialbasis(
    t_pod_1d rbft, t_pod_1d drbft,
    t_pod_1d l_rr, t_pod_2d l_rin, t_pod_2d l_invrdiff,
    t_pod_1d l_neg_alpha, t_pod_1d l_pi_inv_t1, t_pod_1d l_dx_factor,
    t_pod_1i l_ti, t_pod_1i l_tj,
    int l_nelements, int l_besseldegree, int l_inversedegree, int l_nbesselpars, int Nij)
{
  const KK_FLOAT E_V = static_cast<KK_FLOAT>(std::exp(1.0));

  Kokkos::parallel_for("ComputeRadialBasis",
    Kokkos::RangePolicy<DeviceType>(0, Nij), KOKKOS_LAMBDA(const int n)
  {
    const int itype   = l_ti(n);
    const int jtype   = l_tj(n);
    const int bc_base = (itype * l_nelements + jtype) * l_nbesselpars;

    const KK_FLOAT dij    = l_rr(n);
    const KK_FLOAT invdij = 1.0 / dij;

    const KK_FLOAT invrmax = l_invrdiff(itype, jtype);
    const KK_FLOAT r       = dij - l_rin(itype, jtype);
    const KK_FLOAT invr    = static_cast<KK_FLOAT>(1.0) / r;
    const KK_FLOAT y       = r * invrmax;

    // cutoff function for radial basis
    KK_FLOAT fcut, dfcut;
    cutoff_exp(y, invrmax, E_V, fcut, dfcut);

    // Shared Bessel constants
    const KK_FLOAT f1   = fcut * invr;
    const KK_FLOAT g1   = (dfcut - f1) * invr;
    const KK_FLOAT bfac = Kokkos::sqrt(static_cast<KK_FLOAT>(2.0) * invrmax);
    const KK_FLOAT bf1  = bfac * f1;
    const KK_FLOAT bg1  = bfac * g1;

    int nij = n;

    // Bessel radial basis
    for (int j = 0; j < l_nbesselpars; ++j) {
      const int bcj = bc_base + j;

      const KK_FLOAT mt2   = Kokkos::expm1(l_neg_alpha(bcj) * y);
      const KK_FLOAT xpi   = mt2 * l_pi_inv_t1(bcj);
      const KK_FLOAT pi_dx = l_dx_factor(bcj) * (static_cast<KK_FLOAT>(1.0) + mt2);
      const KK_FLOAT Kf1dx = bf1 * pi_dx;

      KK_ACC_FLOAT ix = static_cast<KK_ACC_FLOAT>(xpi);
      for (int i = 1; i <= l_besseldegree; ++i) {
        const KK_FLOAT cosax  = static_cast<KK_FLOAT>(Kokkos::cos(ix));
        const KK_FLOAT inv_i  = static_cast<KK_FLOAT>(1.0) / static_cast<KK_FLOAT>(i);
        const KK_FLOAT isinax = inv_i * static_cast<KK_FLOAT>(Kokkos::sin(ix));

        const KK_FLOAT rbfv    = bf1 * isinax;
        const KK_FLOAT drbftdr = bg1 * isinax + Kf1dx * cosax;

        rbft (nij) = rbfv;
        drbft(nij) = drbftdr;  // R'(r)

        ix  += static_cast<KK_ACC_FLOAT>(xpi);
        nij += Nij;
      }
    }

    // Inverse-poly radial basis
    // rbf_i = fcut * invdij^i
    // drbf_i/dr = (dfcut - i*fcut*invdij) * invdij^i
    const KK_FLOAT fcut_invd = fcut * invdij;
    KK_FLOAT dterm = dfcut;
    KK_FLOAT inva  = 1.0;

    for (int i = 1; i <= l_inversedegree; ++i) {
      dterm -= fcut_invd;
      inva  *= invdij;
      rbft (nij) = fcut * inva;
      drbft(nij) = dterm * inva;  // R'(r)
      nij += Nij;
    }
  });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::radialPhi(t_pod_1d rbft, t_pod_1d drbft, t_pod_1d Phi,
                                          t_pod_1d rbf, t_pod_1d drbf,
                                          t_pod_1i ti, t_pod_1i tj,
                                          int nelements, int Nij, int ns, int nrbfmax)
{
  using c_1d = Kokkos::View<const KK_FLOAT*, typename t_pod_1d::array_layout, DeviceType,
                            Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  const c_1d l_phi = Phi;

  const int ns2 = ns * ns;

  Kokkos::parallel_for("radialPhi",
    Kokkos::RangePolicy<DeviceType>(0, Nij * nrbfmax),
    KOKKOS_LAMBDA(const int idx) {
      const int j = idx / Nij;  // col in output (radial basis index)
      const int i = idx % Nij;  // row in output (pair index)

      const int pair     = ti(i) * nelements + tj(i);
      const int phi_base = pair * ns2 + ns * j;

      KK_ACC_FLOAT sum1 = 0.0;
      KK_ACC_FLOAT sum2 = 0.0;

      for (int k = 0; k < ns; ++k) {
        const KK_FLOAT phi_kj = l_phi(phi_base + k);
        sum1 += static_cast<KK_ACC_FLOAT>(rbft (i + Nij * k) * phi_kj);
        sum2 += static_cast<KK_ACC_FLOAT>(drbft(i + Nij * k) * phi_kj);
      }

      rbf (i + Nij * j) = static_cast<KK_FLOAT>(sum1);
      drbf(i + Nij * j) = static_cast<KK_FLOAT>(sum2);
    });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::radialbasis_hermite(
    t_pod_1d l_rbf, t_pod_1d l_drbf, t_pod_1d l_rr, t_pod_1i ti, t_pod_1i tj, int N)
{
  const int ne = nelements;
  const int nb = nhermite_bins;
  const int nr = nrbfmax;

  auto s_r0   = hermite_r0;
  auto s_invh = hermite_invdr;
  auto s_coef = rbf_hermite_coeffs;

  Kokkos::parallel_for("radialbasis_hermite",
    Kokkos::RangePolicy<DeviceType>(0, N),
    KOKKOS_LAMBDA(const int n) {

      const int itype = ti(n);
      const int jtype = tj(n);
      const int pair  = itype * ne + jtype;

      const KK_FLOAT r = l_rr(n);

      const KK_FLOAT r0   = s_r0(pair);
      const KK_FLOAT invh = s_invh(pair);

      const KK_FLOAT tg = (r - r0) * invh;
      int b = (int) tg;
      if (b < 0) b = 0;
      else if (b > nb-1) b = nb-1;

      const KK_FLOAT t = tg - (KK_FLOAT)b;

      const size_t cbase = ((size_t)pair * (size_t)nb + (size_t)b) * (size_t)nr * 4ull;

      for (int k = 0; k < nr; ++k) {
        const size_t off = cbase + (size_t)4*k;
        const KK_FLOAT c0 = s_coef(off + 0);
        const KK_FLOAT c1 = s_coef(off + 1);
        const KK_FLOAT c2 = s_coef(off + 2);
        const KK_FLOAT c3 = s_coef(off + 3);

        const KK_FLOAT f    = c0 + t * (c1 + t * (c2 + t * c3));
        const KK_FLOAT dfdt = c1 + t * (static_cast<KK_FLOAT>(2.0)*c2 + static_cast<KK_FLOAT>(3.0)*c3*t);

        const int idx = n + N*k;
        l_rbf (idx) = f;
        l_drbf(idx) = dfdt * invh;   // R'(r)
      }
    });
}

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
void PairPODKokkos<DeviceType>::bspline4(const KK_FLOAT t, const KK_FLOAT dscale,
    KK_FLOAT &B0,  KK_FLOAT &B1,  KK_FLOAT &B2,  KK_FLOAT &B3,
    KK_FLOAT &dB0, KK_FLOAT &dB1, KK_FLOAT &dB2, KK_FLOAT &dB3)
{
  constexpr KK_FLOAT S = (KK_FLOAT) (1.0/6.0);
  const KK_FLOAT t2 = t*t;
  const KK_FLOAT a  = (KK_FLOAT)1.0 - t;
  const KK_FLOAT a2 = a*a;
  const KK_FLOAT t3 = (KK_FLOAT)3.0*t;
  const KK_FLOAT hd = (KK_FLOAT)0.5*dscale;

  B0 = S*a2*a;
  B1 = (KK_FLOAT)4.0*S + (KK_FLOAT)0.5*t2*(t - (KK_FLOAT)2.0);
  B2 = S + (KK_FLOAT)0.5*t*((KK_FLOAT)1.0 + t*a);
  B3 = S*t2*t;

  dB0 = -a2*hd;
  dB1 = t*(t3 - (KK_FLOAT)4.0)*hd;
  dB2 = ((KK_FLOAT)1.0 + t*((KK_FLOAT)2.0 - t3))*hd;
  dB3 = t2*hd;
}

template<class DeviceType>
KOKKOS_INLINE_FUNCTION
KK_FLOAT PairPODKokkos<DeviceType>::sel4(const int i, const KK_FLOAT v0,
    const KK_FLOAT v1, const KK_FLOAT v2, const KK_FLOAT v3)
{
  KK_FLOAT r = (KK_FLOAT)0.0;
  r = (i == 0) ? v0 : r;
  r = (i == 1) ? v1 : r;
  r = (i == 2) ? v2 : r;
  r = (i == 3) ? v3 : r;
  return r;
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::radialbasis_bspline(
    t_pod_1d l_rbf2, t_pod_1d l_drbf2, t_pod_1d l_rr,
    t_pod_1i l_base, t_pod_1i ti, t_pod_1i tj, int N)
{
  const int ne   = nelements;
  const int nbm1 = bs_nb - 1;  // largest admissible bin index
  const int gmax = nrbf2 - 4;  // largest admissible base index
  const int ish  = bs_ileft;   // 0 if left open || 3 if clamped

  auto s_r0   = bs_r0;
  auto s_invh = bs_invh;

  Kokkos::parallel_for("radialbasis_bspline",
    Kokkos::RangePolicy<DeviceType>(0, N),
    KOKKOS_LAMBDA(const int n) {

      const int itype = ti(n);
      const int jtype = tj(n);
      const int pair  = itype * ne + jtype;

      const KK_FLOAT r    = l_rr(n);
      const KK_FLOAT invh = s_invh(pair);

      KK_FLOAT tg = (r - s_r0(pair)) * invh;

      // for r <= r_in the basis is extended as a constant, so forces vanish
      // fold that into the derivative scale instead of zeroing dB afterwards
      const bool     inside = (tg >= (KK_FLOAT)0.0);
      const KK_FLOAT dscale = inside ? invh : (KK_FLOAT)0.0;
      if (!inside) tg = (KK_FLOAT)0.0;

      int b = (int) tg;
      if (b > nbm1) b = nbm1;

      KK_FLOAT B0, B1, B2, B3, dB0, dB1, dB2, dB3;
      bspline4(tg - (KK_FLOAT)b, dscale, B0, B1, B2, B3, dB0, dB1, dB2, dB3);

      const int g0 = b - ish;
      int gb = g0;
      if (gb < 0) gb = 0;
      else if (gb > gmax) gb = gmax;
      l_base(n) = gb;

      const int sh = gb - g0;   // 0 in the interior, [-3,3] at the ends

      // slot s reads the shifted entry of the zero-padded window
      l_rbf2 (n      ) = sel4(sh    , B0, B1, B2, B3);
      l_rbf2 (n +   N) = sel4(sh + 1, B0, B1, B2, B3);
      l_rbf2 (n + 2*N) = sel4(sh + 2, B0, B1, B2, B3);
      l_rbf2 (n + 3*N) = sel4(sh + 3, B0, B1, B2, B3);

      l_drbf2(n      ) = sel4(sh    , dB0, dB1, dB2, dB3);   // R'(r)
      l_drbf2(n +   N) = sel4(sh + 1, dB0, dB1, dB2, dB3);
      l_drbf2(n + 2*N) = sel4(sh + 2, dB0, dB1, dB2, dB3);
      l_drbf2(n + 3*N) = sel4(sh + 3, dB0, dB1, dB2, dB3);
    });
}

template<class DeviceType>
template<int NE, int NR, int MD>
void PairPODKokkos<DeviceType>::radialangularsum_impl(
    t_pod_1d l_sumU, t_pod_1d l_rbf, t_pod_1d l_rhat, t_pod_1i l_tj, t_pod_1i l_numij,
    const int K3, int Ni, int Nij)
{
  using c_1d = Kokkos::View<const KK_FLOAT*, typename t_pod_1d::array_layout, DeviceType,
                            Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  using c_1i = Kokkos::View<const int*, typename t_pod_1i::array_layout, DeviceType,
                            Kokkos::MemoryTraits<Kokkos::RandomAccess>>;
  const c_1d rbf = l_rbf, uh = l_rhat;
  const c_1i tj = l_tj, numij = l_numij, pqf = pq_f;   // pq_f stride = P3 = MD
  auto sumU = l_sumU;

  Kokkos::parallel_for("RadialAngularSum",
    Kokkos::RangePolicy<DeviceType>(0, Ni*K3), KOKKOS_LAMBDA(const int idx) {
      const int i = idx / K3;
      const int k = idx - i*K3;   // k fastest -> coalesced sumU writes
      int c[MD];
      pod_static_for<MD>([&](auto t) { c[t] = pqf(MD*k + t); });

      const int start = numij(i);
      const int nj    = numij(i+1) - start;

      KK_ACC_FLOAT s[NE][NR];
      pod_static_for<NE>([&](auto e) {
        pod_static_for<NR>([&](auto m) { s[e][m] = 0.0; });
      });

      for (int j = 0; j < nj; ++j) {
        const int n = start + j;
        const KK_FLOAT u = uh(n), v = uh(n + Nij), w = uh(n + 2*Nij);
        KK_ACC_FLOAT a = pod_uvw_factor(c[0], u, v, w);
        pod_static_for<MD-1>([&](auto t) { a *= pod_uvw_factor(c[t + 1], u, v, w); });

        if (NE == 1) {
          pod_static_for<NR>([&](auto m) { s[0][m] += a * rbf(n + Nij*m); });
        } else {
          const int te = tj(n);
          pod_static_for<NE>([&](auto e) {
            if (e == te) {
              pod_static_for<NR>([&](auto m) { s[e][m] += a * rbf(n + Nij*m); });
            }
          });
        }
      }

      pod_static_for<NR>([&](auto m) {
        pod_static_for<NE>([&](auto e) {
          sumU(e + NE*(k + K3*(m + NR*i))) = s[e][m];
        });
      });
    });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::radialangularsum(
    t_pod_1d l_sumU, t_pod_1d l_rbf, t_pod_1d l_rhat, t_pod_1i l_tj, t_pod_1i l_numij,
    const int l_nelements, const int nrbf3, const int K3, const int P3, int Ni, int Nij)
{
  pod_dispatch_int<1, POD_MAX_NELEM>(l_nelements, [&](auto NE) {
    pod_dispatch_int<1, POD_MAX_NRBF>(nrbf3, [&](auto NR) {
      pod_dispatch_int<1, POD_MAX_DEG>(P3, [&](auto MD) {
        constexpr int ne = decltype(NE)::value, nr = decltype(NR)::value, md = decltype(MD)::value;
        this->template radialangularsum_impl<ne, nr, md>(
            l_sumU, l_rbf, l_rhat, l_tj, l_numij, K3, Ni, Nij);
      });
    });
  });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::twobodydesc(t_pod_1d d2, t_pod_1d l_rbf2, t_pod_1i l_idxi, t_pod_1i l_tj,
        int l_nrbf2, const int Ni, const int Nij)
{
  int totalIterations = l_nrbf2 * Nij;
  Kokkos::parallel_for("twobodydesc", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
    int n = idx / l_nrbf2;
    int m = idx % l_nrbf2;
    Kokkos::atomic_add(&d2(l_idxi(n) + Ni * (m + l_nrbf2 * l_tj(n))), l_rbf2(n + Nij * m));
  });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::twobodydesc_bspline(t_pod_1d d2, t_pod_1d l_rbf2, t_pod_1i l_base,
        t_pod_1i l_idxi, t_pod_1i l_tj, int l_nrbf2, const int Ni, const int Nij)
{
  Kokkos::parallel_for("twobodydesc_bspline",
    Kokkos::RangePolicy<DeviceType>(0, Nij), KOKKOS_LAMBDA(const int n) {
      const int i0 = l_idxi(n) + Ni * (l_base(n) + l_nrbf2 * l_tj(n));
      for (int s = 0; s < 4; ++s)
        Kokkos::atomic_add(&d2(i0 + Ni * s), l_rbf2(n + Nij * s));
    });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::twobody_forces(
    t_pod_1d cb2, t_pod_1d l_drbf2, t_pod_1d l_rhat,
    t_pod_1i l_idxi, t_pod_1i l_tj, int l_nrbf2, const int Ni, const int Nij)
{
  auto l_ai = ai;      auto l_aj = aj;
  auto l_f = f;
  Kokkos::parallel_for("twobody_forces",
    Kokkos::RangePolicy<DeviceType>(0, Nij),
    KOKKOS_LAMBDA(const int n) {
      const int ii = l_idxi(n) + Ni * l_nrbf2 * l_tj(n);

      KK_ACC_FLOAT cR = 0.0;
      for (int m = 0; m < l_nrbf2; ++m)
        cR += static_cast<KK_ACC_FLOAT>(cb2(ii + Ni * m) * l_drbf2(n + Nij * m));

      const KK_ACC_FLOAT fx = cR * l_rhat(n        );
      const KK_ACC_FLOAT fy = cR * l_rhat(n +   Nij);
      const KK_ACC_FLOAT fz = cR * l_rhat(n + 2*Nij);
      // force tally (full NeighList + newton on)
      const int gi = l_ai(n), gj = l_aj(n);
      Kokkos::atomic_add(&l_f(gi,0), fx);
      Kokkos::atomic_add(&l_f(gi,1), fy);
      Kokkos::atomic_add(&l_f(gi,2), fz);
      Kokkos::atomic_sub(&l_f(gj,0), fx);
      Kokkos::atomic_sub(&l_f(gj,1), fy);
      Kokkos::atomic_sub(&l_f(gj,2), fz);
    });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::twobody_forces_bspline(
    t_pod_1d cb2, t_pod_1d l_drbf2, t_pod_1d l_rhat,
    t_pod_1i l_base, t_pod_1i l_idxi, t_pod_1i l_tj, int l_nrbf2, const int Ni, const int Nij)
{
  auto l_ai = ai;      auto l_aj = aj;
  auto l_f = f;
  Kokkos::parallel_for("twobody_forces_bspline",
    Kokkos::RangePolicy<DeviceType>(0, Nij), KOKKOS_LAMBDA(const int n) {
      const int ii = l_idxi(n) + Ni * (l_base(n) + l_nrbf2 * l_tj(n));

      KK_ACC_FLOAT cR = 0.0;
      for (int s = 0; s < 4; ++s)
        cR += static_cast<KK_ACC_FLOAT>(cb2(ii + Ni * s) * l_drbf2(n + Nij * s));

      const KK_ACC_FLOAT fx = cR * l_rhat(n        );
      const KK_ACC_FLOAT fy = cR * l_rhat(n +   Nij);
      const KK_ACC_FLOAT fz = cR * l_rhat(n + 2*Nij);
      // force tally (full NeighList + newton on)
      const int gi = l_ai(n), gj = l_aj(n);
      Kokkos::atomic_add(&l_f(gi,0), fx);
      Kokkos::atomic_add(&l_f(gi,1), fy);
      Kokkos::atomic_add(&l_f(gi,2), fz);
      Kokkos::atomic_sub(&l_f(gj,0), fx);
      Kokkos::atomic_sub(&l_f(gj,1), fy);
      Kokkos::atomic_sub(&l_f(gj,2), fz);
    });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::threebodydesc(t_pod_1d d3, t_pod_1d l_sumU, t_pod_1i l_pc3, t_pod_1i l_pn3, t_pod_1i l_p3_active,
        int l_nelements, int l_nrbf3, int l_nabf3_active, int l_K3, const int Ni)
{
  const int totalIterations = Ni * l_nrbf3 * l_nabf3_active;
  if (l_nelements==1) {
    Kokkos::parallel_for("ThreeBodyDesc", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
      const int a =  idx % l_nabf3_active;
      const int m = (idx / l_nabf3_active) % l_nrbf3;
      const int i =  idx / (l_nabf3_active * l_nrbf3);
      int nmi = l_K3 * (m + l_nrbf3 * i);
      int p = l_p3_active(a);
      int n1 = l_pn3(p);
      int n2 = l_pn3(p + 1);
      KK_ACC_FLOAT tmp = 0.0;
      for (int q = n1; q < n2; q++) {
        const KK_FLOAT su = l_sumU(q + nmi);
        tmp += static_cast<KK_ACC_FLOAT>(static_cast<KK_FLOAT>(l_pc3(q)) * su * su);
      }
      d3(i + Ni * (a + l_nabf3_active * m)) = static_cast<KK_FLOAT>(tmp);
    });
  }
  else {
    Kokkos::parallel_for("ThreeBodyDesc2", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
      const int a =  idx % l_nabf3_active;
      const int m = (idx / l_nabf3_active) % l_nrbf3;
      const int i =  idx / (l_nabf3_active * l_nrbf3);
      int nmi = l_nelements * l_K3 * (m + l_nrbf3 * i);
      int nRA = Ni * l_nrbf3 * l_nabf3_active;
      int k = i + Ni * (a + l_nabf3_active * m);
      int p = l_p3_active(a);
      int n1 = l_pn3(p);
      int n2 = l_pn3(p + 1);
      for (int i1 = 0; i1 < l_nelements; i1++) {
        for (int i2 = i1; i2 < l_nelements; i2++) {
          KK_ACC_FLOAT tmp = 0.0;
          for (int q = n1; q < n2; q++) {
            tmp += static_cast<KK_ACC_FLOAT>(static_cast<KK_FLOAT>(l_pc3(q)) * l_sumU(i1 + l_nelements * q + nmi) * l_sumU(i2 + l_nelements * q + nmi));
          }
          d3(k) = static_cast<KK_FLOAT>(tmp);
          k += nRA;
        }
      }
    });
  }
}

/* ----------------------------------------------------------------------
   gather tables of forcecoeff34() and fourbodydesc(), built once on the
   host.  with the slots s = e + nelements*k of one row (atom i, radial
   function m) of sumU,

     fc(s) = sum over row s of fc3: coef * cb3(cbx + nabf3_active*m) * U(b)
           + sum over row s of fc4: coef * cb4(cbx + nabf4*m) * U(a) * U(b)

   (the second sum only for m < nrbf4), i.e. the derivatives of the 3-body
   and 4-body descriptors with respect to U(s), the same terms that
   threebody_forcecoeff() and fourbody_forcecoeff() scattered.  equal terms
   are merged (integer coefficients: exact), so e.g. the 3-body term of an
   element pair (e, e) has coef = 2 pc3(k).  the tables cover the active
   3-body channels and the compacted (active) 4-body tables only.  the
   table of fourbodydesc() lists the terms of each 4-body descriptor row
   (channel p, element triple t) with their slots sorted.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairPODKokkos<DeviceType>::build_gather_tables()
{
  // host copies of the 3-body tables and of the compacted 4-body tables
  auto h_pn3 = Kokkos::create_mirror_view_and_copy(LMPHostType(), pn3);
  auto h_pc3 = Kokkos::create_mirror_view_and_copy(LMPHostType(), pc3);
  auto h_p3_active = Kokkos::create_mirror_view_and_copy(LMPHostType(), p3_active);
  auto h_pa4 = Kokkos::create_mirror_view_and_copy(LMPHostType(), pa4);
  auto h_pb4 = Kokkos::create_mirror_view_and_copy(LMPHostType(), pb4);
  auto h_pc4 = Kokkos::create_mirror_view_and_copy(LMPHostType(), pc4);

  const int ne = nelements;
  const int nslot = ne * K3;

  // the element pairs i1 <= i2 and triples i1 <= i2 <= i3 in the order of the descriptors
  std::vector<int> e2, e3;
  for (int i1 = 0; i1 < ne; i1++)
    for (int i2 = i1; i2 < ne; i2++) {
      e2.push_back(i1);
      e2.push_back(i2);
      for (int i3 = i2; i3 < ne; i3++) {
        e3.push_back(i1);
        e3.push_back(i2);
        e3.push_back(i3);
      }
    }
  const int npair = static_cast<int>(e2.size()) / 2;
  const int ntrip = static_cast<int>(e3.size()) / 3;

  // per row: entries {a, b, cbx, coef}; the 3-body entries use a = b; the 4-body descriptor
  // rows p + nabf4*n hold {a1, a2, a3, coef}
  using entry = std::array<int, 4>;
  std::vector<std::vector<entry>> t3(nslot), t4(nslot), td((nl4 > 0) ? nabf4 * ntrip : 0);

  if (nl3 > 0) {
    for (int a = 0; a < nabf3_active; a++) {
      const int p = h_p3_active[a];
      for (int q = h_pn3[p]; q < h_pn3[p + 1]; q++)
        for (int n = 0; n < npair; n++) {
          const int s1 = e2[2 * n] + ne * q;
          const int s2 = e2[2 * n + 1] + ne * q;
          const int cbx = a + nabf3_active * nrbf3 * n;
          t3[s1].push_back({s2, s2, cbx, h_pc3[q]});
          t3[s2].push_back({s1, s1, cbx, h_pc3[q]});
        }
    }
  }

  if (nl4 > 0) {
    for (int p = 0; p < nabf4; p++)
      for (int q = h_pa4[p]; q < h_pa4[p + 1]; q++) {
        const int j1 = h_pb4[q], j2 = h_pb4[q + Q4], j3 = h_pb4[q + 2 * Q4];
        for (int n = 0; n < ntrip; n++) {
          const int s1 = e3[3 * n] + ne * j1;
          const int s2 = e3[3 * n + 1] + ne * j2;
          const int s3 = e3[3 * n + 2] + ne * j3;
          const int cbx = p + nabf4 * nrbf4 * n;
          t4[s1].push_back({std::min(s2, s3), std::max(s2, s3), cbx, h_pc4[q]});
          t4[s2].push_back({std::min(s1, s3), std::max(s1, s3), cbx, h_pc4[q]});
          t4[s3].push_back({std::min(s1, s2), std::max(s1, s2), cbx, h_pc4[q]});
          const int lo = std::min({s1, s2, s3}), hi = std::max({s1, s2, s3});
          td[p + nabf4 * n].push_back({lo, s1 + s2 + s3 - lo - hi, hi, h_pc4[q]});
        }
      }
  }

  // sort each row by (cbx, a, b), merge equal terms, and copy the CSR tables to the device
  auto pack = [](std::vector<std::vector<entry>> &t, t_pod_1i &row, t_pod_1i &ent,
                 const int width, const char *rname, const char *ename) {
    const int nrow = static_cast<int>(t.size());
    std::vector<int> r(nrow + 1, 0), e;
    for (int s = 0; s < nrow; s++) {
      auto &v = t[s];
      std::sort(v.begin(), v.end(), [](const entry &x, const entry &y) {
        if (x[2] != y[2]) return x[2] < y[2];
        if (x[0] != y[0]) return x[0] < y[0];
        return x[1] < y[1];
      });
      size_t n = 0;
      for (size_t k = 0; k < v.size(); k++) {
        if (n && (v[n - 1][0] == v[k][0]) && (v[n - 1][1] == v[k][1]) && (v[n - 1][2] == v[k][2]))
          v[n - 1][3] += v[k][3];
        else
          v[n++] = v[k];
      }
      v.resize(n);
      for (auto &x : v) {
        if (x[3] == 0) continue;
        if (width == 4) e.push_back(x[0]);
        e.push_back(x[1]);
        e.push_back(x[2]);
        e.push_back(x[3]);
      }
      r[s + 1] = static_cast<int>(e.size()) / width;
    }
    MemKK::realloc_kokkos(row, rname, nrow + 1);
    MemKK::realloc_kokkos(ent, ename, std::max(static_cast<int>(e.size()), 1));
    auto h_row = Kokkos::create_mirror_view(row);
    auto h_ent = Kokkos::create_mirror_view(ent);
    for (int s = 0; s <= nrow; s++) h_row[s] = r[s];
    for (size_t k = 0; k < e.size(); k++) h_ent[k] = e[k];
    Kokkos::deep_copy(row, h_row);
    Kokkos::deep_copy(ent, h_ent);
  };
  pack(t3, fc3_row, fc3_ent, 3, "pair_pod:fc3_row", "pair_pod:fc3_ent");
  pack(t4, fc4_row, fc4_ent, 4, "pair_pod:fc4_row", "pair_pod:fc4_ent");
  pack(td, d4_row, d4_ent, 4, "pair_pod:d4_row", "pair_pod:d4_ent");
}

/* ----------------------------------------------------------------------
   fused 3- and 4-body force coefficients (gather form):
   fc = d (3-body + 4-body energy) / d sumU, layout [i][k][e][m] (the
   nrbf3 values of a slot are contiguous for allbody_forces()); sumU has
   the layout [i][m][k][e].

   one team per few consecutive atoms (POD_FC_ITEMS): their sumU slices
   and their cb3/cb4 coefficients are staged in scratch (rows of the U
   slices padded to an odd stride against bank conflicts), each thread
   forms whole entries fc(s) from the gather tables of
   build_gather_tables() and writes them to scratch once, in the layout of
   fc, and the team then stores its contiguous fc block with coalesced
   writes.  there is no zeroing pass and no read-modify-write of fc.  the
   item order (m fastest, then atom, then slot) lets the threads of a
   wavefront walk the same table row.  the low-coordination tests are in cb3/cb4 (lowcoord_zero).
------------------------------------------------------------------------- */

template<class DeviceType>
void PairPODKokkos<DeviceType>::forcecoeff34(t_pod_1d l_fc, t_pod_1d l_cb3, t_pod_1d l_cb4,
                                              const int Ni)
{
  const int NK = nelements * K3;    // slots of one row (atom, radial function)
  const int NR = nrbf3;
  if ((NR <= 0) || (NK <= 0) || (Ni <= 0)) return;

  const int NR4 = (nl4 > 0) ? std::min(nrbf4, NR) : 0;    // rows with 4-body terms
  const int S = NK | 1;                                    // padded scratch row stride
  const int n3 = std::max(nl3, 0), n4 = std::max(nl4, 0);
  const int nA3 = nabf3_active, nA4 = nabf4;
  const int per_atom = NR * S + NR * NK + n3 + n4;         // scratch values per atom

  typedef Kokkos::View<KK_FLOAT*, typename DeviceType::scratch_memory_space,
                       Kokkos::MemoryTraits<Kokkos::Unmanaged>> t_scratch;
  typedef Kokkos::TeamPolicy<DeviceType> t_policy;

  // atoms per team: about POD_FC_ITEMS entries of fc per team (best on MI300A for 100 to 280
  // entries per atom), within the scratch budget
  int G = 1;
  if (!host_flag)
    G = std::max(1, std::min((POD_FC_ITEMS + NR * NK - 1) / (NR * NK), POD_FC_SCRATCH /
                             static_cast<int>(sizeof(KK_FLOAT) * per_atom)));
  const int nteams = (Ni + G - 1) / G;
  const size_t bytes = t_scratch::shmem_size(static_cast<size_t>(G) * per_atom);
  const int level = (bytes <= static_cast<size_t>(t_policy::scratch_size_max(0))) ? 0 : 1;
  const int ts = host_flag ? 1 : POD_FC_TEAM;

  auto l_sumU = sumU;
  auto r3 = fc3_row;  auto e3 = fc3_ent;
  auto r4 = fc4_row;  auto e4 = fc4_ent;

  t_policy policy(nteams, ts);
  Kokkos::parallel_for("forcecoeff34", policy.set_scratch_size(level, Kokkos::PerTeam(bytes)),
    KOKKOS_LAMBDA(const typename t_policy::member_type &team) {
      const int i0 = team.league_rank() * G;
      const int na = (Ni - i0 < G) ? Ni - i0 : G;
      const int nload = na * NR * NK;
      const int base = i0 * NR * NK;
      t_scratch scr(team.team_scratch(level), static_cast<size_t>(G) * per_atom);
      KK_FLOAT *us = scr.data();
      KK_FLOAT *fs = us + G * NR * S;        // fc block of the team, layout of fc
      KK_FLOAT *c3s = fs + G * NR * NK;
      KK_FLOAT *c4s = c3s + G * n3;

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nload), [&](const int x) {
        us[(x / NK) * S + x % NK] = l_sumU(base + x);
      });
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na * n3), [&](const int x) {
        const int g = x % na;
        const int k = x / na;
        c3s[g * n3 + k] = l_cb3(i0 + g + Ni * k);
      });
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na * n4), [&](const int x) {
        const int g = x % na;
        const int k = x / na;
        c4s[g * n4 + k] = l_cb4(i0 + g + Ni * k);
      });
      team.team_barrier();

      // entry s of row (g, m)
      auto entry = [&](const int g, const int m, const int s, const bool do4) {
        const KK_FLOAT *u = us + (g * NR + m) * S;
        KK_ACC_FLOAT acc = 0.0;
        const KK_FLOAT *c3 = c3s + g * n3 + nA3 * m;
        for (int r = r3(s); r < r3(s + 1); r++) {
          const KK_FLOAT c = static_cast<KK_FLOAT>(e3(3 * r + 2));
          acc += static_cast<KK_ACC_FLOAT>(c * c3[e3(3 * r + 1)] * u[e3(3 * r)]);
        }
        if (do4) {
          const KK_FLOAT *c4 = c4s + g * n4 + nA4 * m;
          for (int r = r4(s); r < r4(s + 1); r++) {
            const KK_FLOAT c = static_cast<KK_FLOAT>(e4(4 * r + 3)) * c4[e4(4 * r + 2)];
            acc += static_cast<KK_ACC_FLOAT>(c * u[e4(4 * r)] * u[e4(4 * r + 1)]);
          }
        }
        fs[(g * NK + s) * NR + m] = static_cast<KK_FLOAT>(acc);
      };

      // 3- and 4-body rows m < NR4, then 3-body only rows NR4 <= m < NR
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na * NR4 * NK), [&](const int x) {
        const int y = x / NR4;
        entry(y % na, x % NR4, y / na, true);
      });
      const int NR3 = NR - NR4;
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na * NR3 * NK), [&](const int x) {
        const int y = x / NR3;
        entry(y % na, NR4 + x % NR3, y / na, false);
      });
      team.team_barrier();

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nload), [&](const int x) {
        l_fc(base + x) = fs[x];
      });
    });
}

/* ----------------------------------------------------------------------
   four-body descriptors (gather form): d4(i + Ni*(p + nabf4*(m + nrbf4*t)))
   = sum over row p + nabf4*t of d4_ent: coef * U(a1) U(a2) U(a3) in row
   (i, m) of sumU (table of build_gather_tables(), compacted channels p,
   element triples t).  one team per POD_FC_ATOMS-or-fewer consecutive
   atoms with their sumU rows m < nrbf4 in scratch (padded as in
   forcecoeff34()); the item order (atom fastest, then m, then table row)
   gives contiguous stores of consecutive atoms and lets the threads of a
   wavefront walk the same table row.
------------------------------------------------------------------------- */

template<class DeviceType>
void PairPODKokkos<DeviceType>::fourbodydesc(t_pod_1d d4, t_pod_1d l_sumU, const int Ni)
{
  const int NK = nelements * K3;
  const int NR = nrbf3;
  const int NR4 = nrbf4;
  const int nrow = static_cast<int>(d4_row.extent(0)) - 1;    // nabf4 * element triples
  if ((NR4 <= 0) || (NK <= 0) || (nrow <= 0) || (Ni <= 0)) return;

  const int S = NK | 1;
  const int nA4 = nabf4;
  const int per_atom = NR4 * S;

  typedef Kokkos::View<KK_FLOAT*, typename DeviceType::scratch_memory_space,
                       Kokkos::MemoryTraits<Kokkos::Unmanaged>> t_scratch;
  typedef Kokkos::TeamPolicy<DeviceType> t_policy;

  int G = 1;
  if (!host_flag)
    G = std::max(1, std::min(POD_FC_ATOMS, POD_FC_SCRATCH /
                             static_cast<int>(sizeof(KK_FLOAT) * per_atom)));
  const int nteams = (Ni + G - 1) / G;
  const size_t bytes = t_scratch::shmem_size(static_cast<size_t>(G) * per_atom);
  const int level = (bytes <= static_cast<size_t>(t_policy::scratch_size_max(0))) ? 0 : 1;
  const int ts = host_flag ? 1 : POD_FC_TEAM;

  auto rw = d4_row;  auto ew = d4_ent;

  t_policy policy(nteams, ts);
  Kokkos::parallel_for("fourbodydesc", policy.set_scratch_size(level, Kokkos::PerTeam(bytes)),
    KOKKOS_LAMBDA(const typename t_policy::member_type &team) {
      const int i0 = team.league_rank() * G;
      const int na = (Ni - i0 < G) ? Ni - i0 : G;
      const int nu = NR4 * NK;    // values of one atom in scratch
      t_scratch scr(team.team_scratch(level), static_cast<size_t>(G) * per_atom);
      KK_FLOAT *us = scr.data();

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na * nu), [&](const int x) {
        const int g = x / nu;
        const int y = x % nu;
        us[(g * NR4 + y / NK) * S + y % NK] = l_sumU((i0 + g) * NR * NK + y);
      });
      team.team_barrier();

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, na * NR4 * nrow), [&](const int x) {
        const int g = x % na;
        const int y = x / na;
        const int m = y % NR4;
        const int r = y / NR4;
        const KK_FLOAT *u = us + (g * NR4 + m) * S;
        KK_ACC_FLOAT acc = 0.0;
        for (int q = rw(r); q < rw(r + 1); q++)
          acc += static_cast<KK_ACC_FLOAT>(static_cast<KK_FLOAT>(ew(4 * q + 3)) * u[ew(4 * q)] *
                                           u[ew(4 * q + 1)] * u[ew(4 * q + 2)]);
        d4(i0 + g + Ni * (r % nA4 + nA4 * (m + NR4 * (r / nA4)))) = static_cast<KK_FLOAT>(acc);
      });
    });
}

/* ----------------------------------------------------------------------
   many-body angular part for one pair, nested Horner (w -> v -> u):
   E  = sum fc*dR * u^p v^q w^r
   Du = sum fc* R * p u^(p-1) v^q w^r   (same for Dv, Dw)
   fc[stride*mono(p,q,r) + m], m < NR: the row of a monomial is contiguous,
   so that its loads are merged into wide (16-byte) loads.  NR = nrbf3 and
   MD = P3 are compile-time, so the loops over the radial functions and
   over the monomial degrees unroll completely
------------------------------------------------------------------------- */
template<int NR, int MD>
KOKKOS_FORCEINLINE_FUNCTION
void pod_horner_uvw(const KK_FLOAT *fc, const int stride,
                    const KK_FLOAT *rb, const KK_FLOAT *drb,
                    const KK_FLOAT u, const KK_FLOAT v, const KK_FLOAT w,
                    KK_ACC_FLOAT &E3, KK_ACC_FLOAT &Du, KK_ACC_FLOAT &Dv, KK_ACC_FLOAT &Dw)
{
  KK_ACC_FLOAT F3 = 0.0;
  E3 = 0.0; Du = 0.0; Dv = 0.0; Dw = 0.0;

  #pragma unroll
  for (int r = MD; r >= 0; --r) {
    const int QM = MD - r;
    // v-dir: value(dR) / value(R) / d/du / d/dv
    KK_ACC_FLOAT E2 = 0.0, F2 = 0.0, Gu2 = 0.0, Gv2 = 0.0;

    #pragma unroll
    for (int q = QM; q >= 0; --q) {
      const int PM = QM - q;
      // u-dir: value(dR) / value(R) / d/du
      KK_ACC_FLOAT E1 = 0.0, F1 = 0.0, Gu1 = 0.0;

      #pragma unroll
      for (int p = PM; p >= 0; --p) {
        const KK_FLOAT *row = fc + stride * pod_mono_index(p, q, r);
        KK_ACC_FLOAT fcR = 0.0, fcdR = 0.0;
        pod_static_for<NR>([&](auto m) {
          const KK_FLOAT c = row[m];
          fcR  += static_cast<KK_ACC_FLOAT>(c * rb[m]);
          fcdR += static_cast<KK_ACC_FLOAT>(c * drb[m]);
        });
        if (p == PM) {                   // leading term: no multiply
          E1 = fcdR;
          F1 = fcR;                      // Gu1 = 0
        } else {                         // derivative first (reuse F1)
          Gu1 = (p == PM-1) ? F1 : Gu1*u + F1;
          F1  = F1*u + fcR;
          E1  = E1*u + fcdR;
        }
      }

      // fold u- into v- polynomial
      if (q == QM) {                     // leading term (PM == 0 -> Gu1 = 0)
        E2 = E1;
        F2 = F1;                         // Gu2, Gv2 = 0
      } else {
        const bool second = (q == QM-1);
        Gv2 = second ? F2  : Gv2*v + F2; // d/dv, reuse F2
        Gu2 = second ? Gu1 : Gu2*v + Gu1;
        F2  = F2*v + F1;
        E2  = E2*v + E1;
      }
    }

    // fold v- into w- polynomial
    if (r == MD) {                       // leading term (QM == 0 -> Gu2, Gv2 = 0)
      E3 = E2;
      F3 = F2;                           // Du, Dv, Dw = 0
    } else {
      const bool third = (r == MD-1);
      Dw = third ? F3  : Dw*w + F3;      // d/dw, reuse F3
      Du = third ? Gu2 : Du*w + Gu2;
      Dv = third ? Gv2 : Dv*w + Gv2;
      F3 = F3*w + F2;
      E3 = E3*w + E2;
    }
  }
}

/* ----------------------------------------------------------------------
   compile-time dispatch on (nrbf3, P3); nrbf3 = 0 (no many-body radial
   functions) dispatches as well
------------------------------------------------------------------------- */

template<class DeviceType>
void PairPODKokkos<DeviceType>::allbody_forces(t_pod_1d l_cb2, int Ni, int Nij)
{
  if (Nij <= 0) return;
  pod_dispatch_int<0, POD_MAX_NRBF>(nrbf3, [&](auto NR) {
    pod_dispatch_int<1, POD_MAX_DEG>(P3, [&](auto MD) {
      this->template allbody_forces_impl<decltype(NR)::value, decltype(MD)::value>(l_cb2, Ni, Nij);
    });
  });
}

/* ----------------------------------------------------------------------
   per pair (i,j): f_ij = d/dr_j [ 2-body + many-body ], tally f, virial
------------------------------------------------------------------------- */

template<class DeviceType>
template<int NR, int MD>
void PairPODKokkos<DeviceType>::allbody_forces_impl(t_pod_1d l_cb2, const int Ni, const int Nij)
{
  auto l_rr = rr;      auto l_rhat = rhat;
  auto l_rbf = rbf;    auto l_drbf = drbf;   auto l_drbf2 = drbf2;
  auto l_fc = forcecoeff;
  auto l_idxi = idxi;  auto l_tj = tj;       auto l_base = bs_base;
  auto l_ai = ai;      auto l_aj = aj;
  auto l_f = f;        auto l_vatom = d_vatom;

  const bool l_bspline = use_bspline;
  const int  l_vatomflag = vflag_atom;
  const int  ne   = nelements;
  const int  nr2  = nrbf2;
  const int  NeK3 = nelements * K3;

  auto body = KOKKOS_LAMBDA(const int j, EV_FLOAT &ev) {
    const int ia = l_idxi(j);
    const int te = l_tj(j);

    const KK_FLOAT dij  = l_rr(j);
    const KK_FLOAT u    = l_rhat(j);
    const KK_FLOAT v    = l_rhat(j +   Nij);
    const KK_FLOAT w    = l_rhat(j + 2*Nij);
    const KK_FLOAT invr = static_cast<KK_FLOAT>(1.0) / dij;

    KK_FLOAT rb[NR > 0 ? NR : 1], drb[NR > 0 ? NR : 1];
    pod_static_for<NR>([&](auto m) {
      rb[m]  = l_rbf (j + Nij*m);
      drb[m] = l_drbf(j + Nij*m);
    });

    // two-body (drbf = R'): A00 = 1 -> accumulate to fr
    KK_ACC_FLOAT fr = 0.0;
    if (l_bspline) {
      const int i2 = ia + Ni*(l_base(j) + nr2*te);
      for (int s = 0; s < 4; ++s)
        fr += static_cast<KK_ACC_FLOAT>(l_cb2(i2 + Ni*s) * l_drbf2(j + Nij*s));
    } else {                               // drbf2 == drbf, nrbf2 >= nrbf3
      const int i2 = ia + Ni*nr2*te;
      pod_static_for<NR>([&](auto m) { fr += static_cast<KK_ACC_FLOAT>(l_cb2(i2 + Ni*m) * drb[m]); });
      for (int m = NR; m < nr2; ++m)
        fr += static_cast<KK_ACC_FLOAT>(l_cb2(i2 + Ni*m) * l_drbf2(j + Nij*m));
    }

    // many-body: radial (E) and angular (Du, Dv, Dw) components
    KK_ACC_FLOAT E, Du, Dv, Dw;
    pod_horner_uvw<NR, MD>(l_fc.data() + NR*(te + NeK3*ia), NR*ne, rb, drb, u, v, w,
                           E, Du, Dv, Dw);
    fr += E;

    // Jacobian: J = d(u,v,w) / d(x,y,z) = (I - rhat rhat^T) / r
    // f_ij = Dr_hat/r + (fr - (Dr_hat*r_hat)/r) r_hat
    const KK_ACC_FLOAT sr = fr - (Du*u + Dv*v + Dw*w)*invr;
    const KK_ACC_FLOAT fx = Du*invr + sr*u;
    const KK_ACC_FLOAT fy = Dv*invr + sr*v;
    const KK_ACC_FLOAT fz = Dw*invr + sr*w;

    // force tally (full NeighList + newton on)
    const int gi = l_ai(j), gj = l_aj(j);
    Kokkos::atomic_add(&l_f(gi,0), fx);
    Kokkos::atomic_add(&l_f(gi,1), fy);
    Kokkos::atomic_add(&l_f(gi,2), fz);
    Kokkos::atomic_sub(&l_f(gj,0), fx);
    Kokkos::atomic_sub(&l_f(gj,1), fy);
    Kokkos::atomic_sub(&l_f(gj,2), fz);

    // virial
    const KK_ACC_FLOAT delx = -dij*u, dely = -dij*v, delz = -dij*w;
    const KK_ACC_FLOAT vl[6] = {delx*fx, dely*fy, delz*fz, delx*fy, delx*fz, dely*fz};
    for (int d = 0; d < 6; ++d) ev.v[d] += vl[d];

    if (l_vatomflag) {
      const KK_ACC_FLOAT h = 0.5;
      for (int d = 0; d < 6; ++d) {
        Kokkos::atomic_add(&l_vatom(gi,d), h*vl[d]);
        Kokkos::atomic_add(&l_vatom(gj,d), h*vl[d]);
      }
    }
  };

  // without a global virial the reduction is dropped (PODNoReduce)
  // the launch bound (256 threads, 2 blocks per CU) caps the registers of the
  // uncapped device variant, so that the (5,4) instances keep two waves per SIMD
  const Kokkos::RangePolicy<DeviceType, Kokkos::LaunchBounds<256, 2>> policy(0, Nij);
  if (vflag_global) {
    EV_FLOAT ev;
    Kokkos::parallel_reduce("PairPODKokkos::allbody_forces_virial", policy, body, ev);
    for (int d = 0; d < 6; ++d) virial[d] += static_cast<double>(ev.v[d]);
  } else {
    Kokkos::parallel_for("PairPODKokkos::allbody_forces", policy, PODNoReduce<decltype(body)>{body});
  }
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::crossdesc(t_pod_1d d12, t_pod_1d d1, t_pod_1d d2, t_pod_1i ind1, t_pod_1i ind2, int n12, int Ni)
{
  int totalIterations = n12 * Ni;
  Kokkos::parallel_for("crossdesc", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
    int n = idx % Ni;
    int i = idx / Ni;

    d12(n + Ni * i) = d1(n + Ni * ind1(i)) * d2(n + Ni * ind2(i));
  });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::crossdesc_reduction(t_pod_1d cb1, t_pod_1d cb2, t_pod_1d c12, t_pod_1d d1,
        t_pod_1d d2, t_pod_1i ind1, t_pod_1i ind2, int n12, int Ni)
{
  int totalIterations = n12 * Ni;
  Kokkos::parallel_for("crossdesc_reduction", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
    int n = idx % Ni; // Ni
    int m = idx / Ni; // n12
    int k1 = ind1(m); // dd1
    int k2 = ind2(m); // dd2
    int m1 = n + Ni * k1; // d1
    int m2 = n + Ni * k2; // d2
    KK_FLOAT c = c12(n + Ni * m);
    Kokkos::atomic_add(&cb1(m1), c * d2(m2));
    Kokkos::atomic_add(&cb2(m2), c * d1(m1));
  });
}

// as CPU pair pod (EAPOD::peratomenergyforce2() and peratombase_descriptors() in
// ML-POD/eapod.cpp), the 3-body terms of an atom need more than one pair, the 4-body terms more
// than two, and the cross terms 33, 34 and 44 more than three, four and five: this zeroes the
// descriptors (or their coefficients) a[i + Ni*k], k < nrow, of the atoms of the block with fewer
// than njmin pairs
template<class DeviceType>
void PairPODKokkos<DeviceType>::lowcoord_zero(t_pod_1d a, int nrow, int Ni, int njmin)
{
  if ((nrow <= 0) || (Ni <= 0)) return;
  auto l_numij = numij;
  Kokkos::parallel_for("pod_lowcoord_zero", Kokkos::RangePolicy<DeviceType>(0, Ni * nrow),
    KOKKOS_LAMBDA(int idx) {
      const int i = idx % Ni;
      if (l_numij(i + 1) - l_numij(i) < njmin) a(idx) = 0.0;
    });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::set_array_to_zero(t_pod_1d a, int N)
{
  Kokkos::parallel_for("initialize_array", Kokkos::RangePolicy<DeviceType>(0,N), KOKKOS_LAMBDA(int i) {
    a(i) = 0.0;
  });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::blockatom_base_descriptors(t_pod_1d bd, int Ni, int Nij)
{

  auto d2 = Kokkos::subview(bd, std::make_pair(0, Ni * nl2));
  auto d3 = Kokkos::subview(bd, std::make_pair(Ni * nl2, Ni * (nl2 + nl3)));
  auto d4 = Kokkos::subview(bd, std::make_pair(Ni * (nl2 + nl3), Ni * (nl2 + nl3 + nl4)));
  auto d33 = Kokkos::subview(bd, std::make_pair(Ni * (nl2 + nl3 + nl4), Ni * (nl2 + nl3 + nl4 + nl33)));
  auto d34 = Kokkos::subview(bd, std::make_pair(Ni * (nl2 + nl3 + nl4 + nl33), Ni * (nl2 + nl3 + nl4 + nl33 + nl34)));
  auto d44 = Kokkos::subview(bd, std::make_pair(Ni * (nl2 + nl3 + nl4 + nl33 + nl34), Ni * (nl2 + nl3 + nl4 + nl33 + nl34 + nl44)));

  if (use_hermite) {
    // Directly fills final basis rbf/drbf (Phi-orthogonalized)
    radialbasis_hermite(rbf, drbf, rr, ti, tj, Nij);
  } else {
    // Original analytic path
    radialbasis(rbft, drbft, rr, rin, invrdiff,
                bessel_neg_alpha, bessel_pi_inv_t1, bessel_dx_factor, ti, tj,
                nelements, besseldegree, inversedegree, nbesselpars, Nij);

    radialPhi(rbft, drbft, Phi, rbf, drbf, ti, tj, nelements, Nij, ns, nrbfmax);
  }
  if (use_bspline) radialbasis_bspline(rbf2, drbf2, rr, bs_base, ti, tj, Nij);
  set_array_to_zero(d2, Ni*nl2);
  if (use_bspline) twobodydesc_bspline(d2, rbf2, bs_base, idxi, tj, nrbf2, Ni, Nij);
  else             twobodydesc(d2, rbf2, idxi, tj, nrbf2, Ni, Nij);

  if ((nl3 > 0) && (Nij>1)) {
    radialangularsum(sumU, rbf, rhat, tj, numij, nelements, nrbf3, K3, P3, Ni, Nij);
    threebodydesc(d3, sumU, pc3, pn3, p3_active, nelements, nrbf3, nabf3_active, K3, Ni);
  }

  if ((nl4 > 0) && (Nij>2)) {
    fourbodydesc(d4, sumU, Ni);
  }

  // per atom, as CPU pair pod: 3-body terms with more than one pair, 4-body with more than two
  // (the block tests above are only early-outs; this also clears the descriptors they skip)
  lowcoord_zero(d3, nl3, Ni, 2);
  lowcoord_zero(d4, nl4, Ni, 3);

  if ((nl33>0) && (Nij>3)) {
    crossdesc(d33, d3, d3, ind33l, ind33r, nl33, Ni);
  }

  if ((nl34>0) && (Nij>4)) {
    crossdesc(d34, d3, d4, ind34l, ind34r, nl34, Ni);
  }

  if ((nl44>0) && (Nij>5)) {
    crossdesc(d44, d4, d4, ind44l, ind44r, nl44, Ni);
  }

  // cross terms 33, 34 and 44 with more than three, four and five pairs
  lowcoord_zero(d33, nl33, Ni, 4);
  lowcoord_zero(d34, nl34, Ni, 5);
  lowcoord_zero(d44, nl44, Ni, 6);
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::blockatom_base_coefficients(t_pod_1d ei, t_pod_1d cb, t_pod_1d B, int Ni)
{
  auto cefs = coefficients;
  auto tyai = typeai;
  int nDes = Mdesc;
  int nCoeff = nCoeffPerElement;

  Kokkos::parallel_for("atomic_energies", Kokkos::RangePolicy<DeviceType>(0,Ni), KOKKOS_LAMBDA(int n) {
    int nc = nCoeff*tyai[n];
    ei[n] = cefs[0 + nc];
    for (int m=0; m<nDes; m++)
      ei[n] += cefs[1 + m + nc]*B[n + Ni*m];
  });

  int totalIterations = Ni*nDes;
  Kokkos::parallel_for("base_coefficients", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
    int n = idx % Ni;
    int m = idx / Ni;
    int nc = nCoeff*tyai[n];
    cb[n + Ni*m] = cefs[1 + m + nc];
  });
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
template<int NAC>
void PairPODKokkos<DeviceType>::blockatom_local_environment_descriptors_impl(
    t_pod_1d ei, t_pod_1d cb, t_pod_1d B, int Ni)
{
  const int nCls    = nClusters;
  const int nDes    = Mdesc;
  const int nCoeff  = nCoeffPerElement;

  auto proj = Proj;
  auto cent = Centroids;
  auto cefs = coefficients;
  auto tyai = typeai;

  auto ledges   = leftClusterEdges;
  auto redges   = rightClusterEdges;
  auto invlcut  = invLeftClusterRcut;
  auto invrcut  = invRightClusterRcut;
  auto kpar     = clusterKernelPar;
  const int ctype = clusterCutoffType;
  const int ktype = clusterKernelType;
  const int gtype = gateType;
  auto bsg = bsgate;

  Kokkos::parallel_for("MoE_local_env_descriptors",
    Kokkos::RangePolicy<DeviceType>(0, Ni), KOKKOS_LAMBDA(const int i) {
      const int typei = tyai[i];
      const int nc    = typei * nCoeff;
      const int ncdt  = typei * nDes;
      const int ncct  = typei * nCls;

      // 1) PCA
      KK_ACC_FLOAT pcai = 0.0;
      for (int m = 0; m < nDes; ++m)
        pcai += static_cast<KK_ACC_FLOAT>(proj[ncdt + m] * B[i + Ni * m]);

      // 2) gate
      KK_FLOAT P[NAC], dP[NAC];
      int kl;
      const int kni = (gtype == 1)
          ? bsg(pcai, typei, P, dP, kl)
          : pod_local_gate(pcai, ncct, nCls, NAC, ledges, redges, cent, invlcut, invrcut, kpar,
                           ctype, ktype, P, dP, kl);

      // 3) E = c0 + sum_k P_k e_k,
      // e_k = c_k B, U = dE/dpca = sum_k dP_k e_k
      const int knc = 1 + nc + kl*nDes;
      KK_ACC_FLOAT E[NAC];
      for (int k = 0; k < NAC; ++k) E[k] = 0;
      for (int m = 0; m < nDes; ++m) {
        const KK_FLOAT b = B[i + Ni * m];
        for (int k = 0; k < kni; ++k)
          E[k] += static_cast<KK_ACC_FLOAT>(cefs[knc + k * nDes + m] * b);
      }

      KK_ACC_FLOAT ET = 0, U = 0;
      for (int k = 0; k < kni; ++k) {
        ET += static_cast<KK_ACC_FLOAT>(P[k]) * E[k];
        U  += static_cast<KK_ACC_FLOAT>(dP[k]) * E[k];
      }
      ei[i] = static_cast<KK_FLOAT>(static_cast<KK_ACC_FLOAT>(cefs[nc]) + ET);

      // 4) Environment force coefficients, cb = U proj + sum_k P_k c_k
      for (int m = 0; m < nDes; ++m) {
        KK_ACC_FLOAT cbm = U * static_cast<KK_ACC_FLOAT>(proj[ncdt + m]);
        for (int k = 0; k < kni; ++k)
          cbm += static_cast<KK_ACC_FLOAT>(cefs[knc + k*nDes + m] * P[k]);
        cb[i + Ni*m] = static_cast<KK_FLOAT>(cbm);
      }
  });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::blockatom_local_environment_descriptors(
    t_pod_1d ei, t_pod_1d cb, t_pod_1d B, int Ni)
{
  // pod_dispatch_int() does nothing outside [1, POD_MAX_ACT_CLS]
  if ((nMaxActiveClusters < 1) || (nMaxActiveClusters > POD_MAX_ACT_CLS))
    error->one(FLERR, "Pair style pod/kk supports 1 to {} active clusters, not {}",
               POD_MAX_ACT_CLS, nMaxActiveClusters);
  pod_dispatch_int<1, POD_MAX_ACT_CLS>(nMaxActiveClusters, [&](auto NAC) {
      constexpr int nac = decltype(NAC)::value;
      this->template blockatom_local_environment_descriptors_impl<nac>(ei, cb, B, Ni);
    });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::blockatom_environment_descriptors(t_pod_1d ei, t_pod_1d cb, t_pod_1d B, int Ni)
{
  auto P = Kokkos::subview(pd, std::make_pair(0, Ni * nClusters));
  auto cp = Kokkos::subview(pd, std::make_pair(Ni * nClusters, 2 * Ni * nClusters));
  auto D = Kokkos::subview(pd, std::make_pair(2 * Ni * nClusters, 3 * Ni * nClusters));
  auto pca = Kokkos::subview(pd, std::make_pair(3 * Ni * nClusters, 3 * Ni * nClusters + Ni * nComponents));
  auto sumD = Kokkos::subview(pd, std::make_pair(3 * Ni * nClusters + Ni * nComponents, 3 * Ni * nClusters + Ni * nComponents + Ni));
  auto Upca = Kokkos::subview(pd, std::make_pair(3 * Ni * nClusters + Ni * nComponents + Ni, 3 * Ni * nClusters + 2 * Ni * nComponents + Ni));

  auto proj = Proj;
  auto cent = Centroids;
  auto cefs = coefficients;
  auto tyai = typeai;

  int nCom = nComponents;
  int nCls = nClusters;
  int nDes = Mdesc;
  int nCoeff = nCoeffPerElement;

  int totalIterations = Ni*nCom;
  Kokkos::parallel_for("pca", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
    int i = idx % Ni;
    int k = idx / Ni;
    KK_FLOAT sum = 0.0;
    int typei = tyai[i];
    for (int m = 0; m < nDes; m++) {
      sum += proj[k + nCom*m + nCom*nDes*typei] * B[i + Ni*m];
    }
    pca[i + Ni*k] = sum;
  });

  totalIterations = Ni*nCls;
  Kokkos::parallel_for("inverse_square_distances", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
    int i = idx % Ni;
    int j = idx / Ni;
    int typei = tyai[i];
    KK_FLOAT sum = static_cast<KK_FLOAT>(1e-20);
    for (int k = 0; k < nCom; k++) {
      KK_FLOAT c = cent[k + j * nCom + nCls*nCom*typei];
      KK_FLOAT p = pca[i + Ni*k];
      sum += (p - c) * (p - c);
    }
    D[i + Ni*j] = static_cast<KK_FLOAT>(1.0) / sum;
  });

  Kokkos::parallel_for("Probabilities", Kokkos::RangePolicy<DeviceType>(0,Ni), KOKKOS_LAMBDA(int i) {
    KK_FLOAT sum = 0;
    for (int j = 0; j < nCls; j++) sum += D[i + Ni*j];
    sumD[i] = sum;
    for (int j = 0; j < nCls; j++) P[i + Ni*j] = D[i + Ni*j]/sum;
  });

  Kokkos::parallel_for("atomic_energies", Kokkos::RangePolicy<DeviceType>(0,Ni), KOKKOS_LAMBDA(int n) {
    int nc = nCoeff*tyai[n];
    ei[n] = cefs[0 + nc];
    for (int k = 0; k<nCls; k++)
      for (int m=0; m<nDes; m++)
        ei[n] += cefs[1 + m + nDes*k + nc]*B[n + Ni*m]*P[n + Ni*k];
  });

  Kokkos::parallel_for("env_coefficients", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
    int n = idx % Ni;
    int k = idx / Ni;
    int nc = nCoeff*tyai[n];
    KK_FLOAT sum = 0;
    for (int m = 0; m<nDes; m++)
      sum += cefs[1 + m + k*nDes + nc]*B[n + Ni*m];
    cp[n + Ni*k] = sum;
  });

  totalIterations = Ni*nDes;
  Kokkos::parallel_for("base_coefficients", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
    int n = idx % Ni;
    int m = idx / Ni;
    int nc = nCoeff*tyai[n];
    KK_FLOAT sum = 0.0;
    for (int k = 0; k<nCls; k++)
      sum += cefs[1 + m + k*nDes + nc]*P[n + Ni*k];
    cb[n + Ni*m] = sum;
  });

  // dE/dpca about the cluster of largest weight, as CPU EAPOD::peratom_environment_descriptors():
  // no cancelling terms of order cp/pc next to a centroid
  Kokkos::parallel_for("env_pca_derivative", Kokkos::RangePolicy<DeviceType>(0,Ni), KOKKOS_LAMBDA(int i) {
    int typei = tyai[i];
    int kr = 0;
    for (int k = 1; k < nCls; k++)
      if (D[i + Ni*k] > D[i + Ni*kr]) kr = k;
    const KK_FLOAT cpr = cp[i + Ni*kr];
    KK_FLOAT pdk = 0.0;
    for (int k = 0; k < nCls; k++)
      if (k != kr) pdk += P[i + Ni*k] * (cp[i + Ni*k] - cpr);
    for (int n = 0; n < nCom; n++) {
      KK_FLOAT G = 0.0, u = 0.0;
      for (int k = 0; k < nCls; k++) {
        KK_FLOAT D2 = 2 * D[i + Ni*k] * D[i + Ni*k];
        KK_FLOAT dD_dpca = D2 * (cent[n + k * nCom + nCls*nCom*typei] - pca[i + Ni*n]);
        G += dD_dpca;
        if (k != kr) u += dD_dpca * (cp[i + Ni*k] - cpr);
      }
      Upca[i + Ni*n] = (sumD[i] != static_cast<KK_FLOAT>(0.0)) ? (u - G * pdk) / sumD[i] : static_cast<KK_FLOAT>(0.0);
    }
  });

  Kokkos::parallel_for("base_env_coefficients", Kokkos::RangePolicy<DeviceType>(0,totalIterations), KOKKOS_LAMBDA(int idx) {
    int i = idx % Ni;
    int m = idx / Ni;
    int typei = tyai[i];
    KK_FLOAT sum = 0.0;
    for (int n = 0; n < nCom; n++)
      sum += Upca[i + Ni*n] * proj[n + m * nCom + nCom*nDes*typei];
    cb[i + Ni*m] += sum;
  });
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::blockatom_energyforce(t_pod_1d l_ei, int Ni, int Nij)
{

  // calculate base descriptors and their derivatives with respect to atom coordinates
  blockatom_base_descriptors(bd, Ni, Nij);

  if (localeapod) blockatom_local_environment_descriptors(l_ei, cb, bd, Ni);
  else if (eapod) blockatom_environment_descriptors(l_ei, cb, bd, Ni);
  else            blockatom_base_coefficients(l_ei, cb, bd, Ni);

  auto d3 = Kokkos::subview(bd, std::make_pair(Ni * nl2, Ni * (nl2 + nl3)));
  auto d4 = Kokkos::subview(bd, std::make_pair(Ni * (nl2 + nl3), Ni * (nl2 + nl3 + nl4)));
  auto cb2 = Kokkos::subview(cb, std::make_pair(0, Ni * nl2));
  auto cb3 = Kokkos::subview(cb, std::make_pair(Ni * nl2, Ni * (nl2 + nl3)));
  auto cb4 = Kokkos::subview(cb, std::make_pair(Ni * (nl2 + nl3), Ni * (nl2 + nl3 + nl4)));
  auto cb33 = Kokkos::subview(cb, std::make_pair(Ni * (nl2 + nl3 + nl4), Ni * (nl2 + nl3 + nl4 + nl33)));
  auto cb34 = Kokkos::subview(cb, std::make_pair(Ni * (nl2 + nl3 + nl4 + nl33), Ni * (nl2 + nl3 + nl4 + nl33 + nl34)));
  auto cb44 = Kokkos::subview(cb, std::make_pair(Ni * (nl2 + nl3 + nl4 + nl33 + nl34), Ni * (nl2 + nl3 + nl4 + nl33 + nl34 + nl44)));

  // per atom, as CPU pair pod: no cross-term forces for atoms with at most three, four or
  // five pairs, no 3-body forces with at most one pair and no 4-body forces with at most two
  lowcoord_zero(cb33, nl33, Ni, 4);
  lowcoord_zero(cb34, nl34, Ni, 5);
  lowcoord_zero(cb44, nl44, Ni, 6);
  if (nl33 > 0) crossdesc_reduction(cb3, cb3, cb33, d3, d3, ind33l, ind33r, nl33, Ni);
  if (nl34 > 0) crossdesc_reduction(cb3, cb4, cb34, d3, d4, ind34l, ind34r, nl34, Ni);
  if (nl44 > 0) crossdesc_reduction(cb4, cb4, cb44, d4, d4, ind44l, ind44r, nl44, Ni);
  lowcoord_zero(cb3, nl3, Ni, 2);
  lowcoord_zero(cb4, nl4, Ni, 3);

  // all force coefficients are written, also when no block atom has 3-body terms
  forcecoeff34(forcecoeff, cb3, cb4, Ni);
  allbody_forces(cb2, Ni, Nij);
}

template<class DeviceType>
void PairPODKokkos<DeviceType>::tallyenergy(t_pod_1d l_ei, int istart, int Ni)
{
  auto l_eatom = d_eatom;

  // For global energy tally
  if (eflag_global) {
    KK_ACC_FLOAT local_eng_vdwl = 0.0;
    Kokkos::parallel_reduce("GlobalEnergyTally", Kokkos::RangePolicy<DeviceType>(0,Ni), KOKKOS_LAMBDA(int k, KK_ACC_FLOAT& update) {
      update += l_ei(k);
    }, local_eng_vdwl);

    // Update global energy on the host after the parallel region
    eng_vdwl += static_cast<double>(local_eng_vdwl);
  }

  // For per-atom energy tally
  if (eflag_atom) {
    Kokkos::parallel_for("PerAtomEnergyTally", Kokkos::RangePolicy<DeviceType>(0,Ni), KOKKOS_LAMBDA(int k) {
      l_eatom(istart + k) += static_cast<KK_ACC_FLOAT>(l_ei(k));
    });
  }
}

template<class DeviceType>
int PairPODKokkos<DeviceType>::getStreamingProcessorCount()
{
  int streaming_processors = 2048; // Default
  using exec_space_t = typename DeviceType::execution_space;

  int n = exec_space_t{}.concurrency();
  if (n <= 0) n = Kokkos::DefaultExecutionSpace{}.concurrency();
  if (n <= 0) n = streaming_processors;
  if (!host_flag) n = std::max(streaming_processors, n / GPU_CONCURRENCY_DIV);

  return n;
}

/* ----------------------------------------------------------------------
   memory usage of arrays
------------------------------------------------------------------------- */

template<class DeviceType>
double PairPODKokkos<DeviceType>::memory_usage()
{
  double bytes = 0;

  return bytes;
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class PairPODKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class PairPODKokkos<LMPHostType>;
#endif
}
