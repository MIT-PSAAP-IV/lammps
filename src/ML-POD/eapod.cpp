// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/ Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing authors: Ngoc Cuong Nguyen (MIT) and Dionysios Sema (MIT)
------------------------------------------------------------------------- */

// LAMMPS header files

#include "comm.h"
#include "error.h"
#include "math_const.h"
#include "math_special.h"
#include "memory.h"
#include "safe_pointers.h"
#include "tokenizer.h"

#include <cstring>
#include <algorithm>
#include <cmath>
#include <vector>

// header file. Moved down here to avoid polluting other headers with its defines
#include "eapod.h"

using namespace LAMMPS_NS;
using MathConst::MY_PI;
using MathSpecial::powint;
static const double e_v = std::exp(1.0);
static constexpr int MAXLINE=1024;

// constructor
EAPOD::EAPOD(LAMMPS *_lmp, const std::string &pod_file, const std::string &coeff_file) :
    Pointers(_lmp), elemindex(nullptr), rin(nullptr), rcut(nullptr),
    besselparams(nullptr), Phi(nullptr), coeff(nullptr), Proj(nullptr), Centroids(nullptr),
    invLeftClusterRcut(nullptr), invRightClusterRcut(nullptr),
    leftClusterEdges(nullptr), rightClusterEdges(nullptr), clusterKernelPar(nullptr),
    bsg_x(nullptr), bsg_invh(nullptr), bsg_coef(nullptr), bsg_invd(nullptr), bsg_ncell(nullptr),
    bsg_tab(nullptr),
    bd(nullptr), bdd(nullptr), pd(nullptr), pdd(nullptr),
    pn3(nullptr), pq3_m(nullptr), pq3_d(nullptr), pc3(nullptr), ps3(nullptr),
    pa4(nullptr), pb4(nullptr), pc4(nullptr),
    sumU(nullptr), forcecoeff(nullptr),
    tmpmem(nullptr), tmpint(nullptr), tmpenvmem(nullptr),
    ind33l(nullptr), ind33r(nullptr),
    ind34l(nullptr), ind34r(nullptr),
    ind44l(nullptr), ind44r(nullptr),
    p3_active(nullptr), dabf3_active(nullptr),
    p4_active(nullptr), dabf4_active(nullptr), deg4_full(nullptr),
    rbf_hermite_coeffs(nullptr), hermite_r0(nullptr), hermite_invdr(nullptr),
    bs_r0(nullptr), bs_invh(nullptr), bs_base(nullptr)
{
  nelements = 1;
  nClusters = 1;
  eapod = 0;
  localeapod = 0;
  nActiveClusters = 0;
  nComponents = 1;
  clusterBeta = 0.0;
  clusterAlpha = 0.5 / sqrt(2.0 * log(2.0));    // G(r/2) = 1/2
  clusterKernelType = 0;
  clusterCutoffType = 0;
  gateType = 0;
  bsgKnots = 0;
  bsg_ncellmax = 0;
  besseldegree = 4;
  inversedegree = 8;
  nbesselpars = 3;
  nbesselrbf = nbesselpars*besseldegree;
  ns = nbesselrbf + inversedegree;
  Njmax = 0;
  onebody = 1;
  nrbf2 = 8;
  nrbf3 = 6;
  nrbf4 = 0;
  nabf3 = 5;
  nabf4 = 0;
  nrbf33 = 0;
  nrbf34 = 0;
  nrbf44 = 0;
  P3 = 4;
  P4 = 0;
  P33 = 0;
  P34 = 0;
  P44 = 0;
  L3min = 0; L3max = -1;   // -1 => use full [0,P3]
  L4min = 0; L4max = -1;   // -1 => use full [0,P4]
  pbc[0] = 1;
  pbc[1] = 1;
  pbc[2] = 1;

  use_bspline = false;
  bs_left_open = true;
  bs_ileft = 0;

  use_hermite   = false;
  nhermite_grid = 1000;
  nhermite_bins = nhermite_grid-1;

  uncertaintyflag = 0;
  ncommittee = 0;          // auto
  uq_eps = 1.0e-8;
  uq_wF = 0.0;
  Lgram = nullptr;
  uqref = nullptr;

  // read pod input file to podstruct
  read_pod_file(pod_file);

  if (!coeff_file.empty()) {
    read_model_coeff_file(coeff_file);
  }
}

// destructor
EAPOD::~EAPOD()
{
  memory->destroy(elemindex);
  memory->destroy(Phi);
  memory->destroy(rin);
  memory->destroy(rcut);
  memory->destroy(rcutsq);
  memory->destroy(invrdiff);
  memory->destroy(Proj);
  memory->destroy(Centroids);
  memory->destroy(invLeftClusterRcut);
  memory->destroy(invRightClusterRcut);
  memory->destroy(leftClusterEdges);
  memory->destroy(rightClusterEdges);
  memory->destroy(clusterKernelPar);
  memory->destroy(bsg_x);
  memory->destroy(bsg_invh);
  memory->destroy(bsg_coef);
  memory->destroy(bsg_invd);
  memory->destroy(bsg_ncell);
  memory->destroy(bsg_tab);
  memory->destroy(bd);
  memory->destroy(bdd);
  memory->destroy(pd);
  memory->destroy(pdd);
  memory->destroy(coeff);
  memory->destroy(sumU);
  memory->destroy(forcecoeff);
  memory->destroy(tmpmem);
  memory->destroy(tmpint);
  memory->destroy(tmpenvmem);
  memory->destroy(pn3);
  memory->destroy(pq3_m);
  memory->destroy(pq3_d);
  memory->destroy(pc3);
  memory->destroy(ps3);
  memory->destroy(pa4);
  memory->destroy(pb4);
  memory->destroy(pc4);
  memory->destroy(ind33l);
  memory->destroy(ind34l);
  memory->destroy(ind44l);
  memory->destroy(ind33r);
  memory->destroy(ind34r);
  memory->destroy(ind44r);
  memory->destroy(besselparams);
  memory->destroy(p3_active);
  memory->destroy(p4_active);
  memory->destroy(dabf3_active);
  memory->destroy(dabf4_active);
  memory->destroy(deg4_full);
  memory->destroy(rbf_hermite_coeffs);
  memory->destroy(hermite_r0);
  memory->destroy(hermite_invdr);
  memory->destroy(bs_r0);
  memory->destroy(bs_invh);
  memory->destroy(bs_base);
  memory->destroy(Lgram);
  memory->destroy(uqref);
}

void EAPOD::read_pod_file(const std::string &pod_file)
{
  std::string podfilename = pod_file;
  SafeFilePtr fppod;
  if (comm->me == 0) {

    fppod = utils::open_potential(podfilename,lmp,nullptr);
    if (fppod == nullptr)
      error->one(FLERR,"Cannot open POD coefficient file {}: ",
                                   podfilename, utils::getsyserror());
  }

  // loop through lines of POD file and parse keywords

  char line[MAXLINE],*ptr;
  int eof = 0;

  // keywords whose size depends on other keywords are applied after the whole file is read

  std::vector<std::string> rin_words, rcut_words, bessel_words;

  while (true) {
    if (comm->me == 0) {
      ptr = fgets(line,MAXLINE,fppod);
      if (ptr == nullptr) {
        eof = 1;
      }
    }
    MPI_Bcast(&eof,1,MPI_INT,0,world);
    if (eof) break;
    MPI_Bcast(line,MAXLINE,MPI_CHAR,0,world);

    // words = ptrs to all words in line
    // strip single and double quotes from words

    std::vector<std::string> words;
    try {
      words = Tokenizer(utils::trim_comment(line),"\"' \t\n\r\f").as_vector();
    } catch (TokenizerException &) {
      // ignore
    }

    if (words.empty()) continue;

    const auto &keywd = words[0];

    if (keywd == "species") {
      nelements = words.size()-1;
      for (int ielem = 1; ielem <= nelements; ielem++) {
        species.push_back(words[ielem]);
      }
    }

    if (keywd == "pbc") {
      if (words.size() != 4) error->one(FLERR,"Improper POD file.", utils::getsyserror());
      pbc[0] = utils::inumeric(FLERR,words[1],false,lmp);
      pbc[1] = utils::inumeric(FLERR,words[2],false,lmp);
      pbc[2] = utils::inumeric(FLERR,words[3],false,lmp);
    }

    if (keywd == "rin") rin_words = words;
    if (keywd == "rcut") rcut_words = words;
    if (keywd == "bessel_parameters") bessel_words = words;

    if ((keywd != "#") && (keywd != "species") && (keywd != "pbc") &&
        (keywd != "rin") && (keywd != "rcut") && (keywd != "bessel_parameters")) {

      if (words.size() != 2)
        error->one(FLERR,"Improper POD file.", utils::getsyserror());

      if (keywd == "enable_active_learning")
        uncertaintyflag = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "committee_size")
        ncommittee = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "uq_gram_regularization")
        uq_eps = utils::numeric(FLERR,words[1],false,lmp);
      if (keywd == "uq_gram_force_weight")
        uq_wF = utils::numeric(FLERR,words[1],false,lmp);

      if (keywd == "number_of_environment_clusters")
        nClusters = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "number_of_active_clusters")
        nActiveClusters = utils::numeric(FLERR,words[1],false,lmp);
      if (keywd == "cluster_kernel_softening")
        clusterBeta = utils::numeric(FLERR,words[1],false,lmp);
      if (keywd == "environment_gate_type")
        gateType = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "bspline_gate_knots") {
        if (words[1] == "centroids") bsgKnots = 0;
        else if (words[1] == "uniform") bsgKnots = 1;
        else error->all(FLERR,"Unknown bspline_gate_knots {} in POD file", words[1]);
      }
      if (keywd == "cluster_kernel_type")
        clusterKernelType = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "cluster_kernel_width")
        clusterAlpha = utils::numeric(FLERR,words[1],false,lmp);
      if (keywd == "cluster_cutoff_type")
        clusterCutoffType = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "number_of_principal_components")
        nComponents = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "number_of_bessel_parameters")
        nbesselpars = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "bessel_polynomial_degree")
        besseldegree = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "inverse_polynomial_degree")
        inversedegree = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "threebody_angular_degree_min")
        L3min = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "threebody_angular_degree_max")
        L3max = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "fourbody_angular_degree_min")
        L4min = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "fourbody_angular_degree_max")
        L4max = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "enable_bspline")
        use_bspline = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "bspline_left_open")
        bs_left_open = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "enable_hermite_spline")
        use_hermite = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "radial_hermite_grid")
        nhermite_grid = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "onebody")
        onebody = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "twobody_number_radial_basis_functions")
        nrbf2 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "threebody_number_radial_basis_functions")
        nrbf3 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "threebody_angular_degree")
        P3 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "fourbody_number_radial_basis_functions")
        nrbf4 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "fourbody_angular_degree")
        P4 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "fivebody_number_radial_basis_functions")
        nrbf33 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "fivebody_angular_degree")
        P33 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "sixbody_number_radial_basis_functions")
        nrbf34 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "sixbody_angular_degree")
        P34 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "sevenbody_number_radial_basis_functions")
        nrbf44 = utils::inumeric(FLERR,words[1],false,lmp);
      if (keywd == "sevenbody_angular_degree")
        P44 = utils::inumeric(FLERR,words[1],false,lmp);
    }
  }

  if (P3 < P4) error->all(FLERR,"four-body angular degree must be equal or less than three-body angular degree");
  if (P4 < P33) error->all(FLERR,"five-body angular degree must be equal or less than four-body angular degree");
  if (P4 < P34) error->all(FLERR,"six-body angular degree must be equal or less than four-body angular degree");
  if (P4 < P44) error->all(FLERR,"seven-body angular degree must be equal or less than four-body angular degree");
  if (P3 > 12) error->all(FLERR,"three-body angular degree must be equal or less than 12");
  if (P4 > 6) error->all(FLERR,"four-body angular degree must be equal or less than 6");

  if (nrbf2 < nrbf3) error->all(FLERR,"number of three-body radial basis functions must be equal or less than number of two-body radial basis functions");
  if (nrbf3 < nrbf4) error->all(FLERR,"number of four-body radial basis functions must be equal or less than number of three-body radial basis functions");
  if (nrbf4 < nrbf33) error->all(FLERR,"number of five-body radial basis functions must be equal or less than number of four-body radial basis functions");
  if (nrbf4 < nrbf34) error->all(FLERR,"number of six-body radial basis functions must be equal or less than number of four-body radial basis functions");
  if (nrbf4 < nrbf44) error->all(FLERR,"number of seven-body radial basis functions must be equal or less than number of four-body radial basis functions");
  nrbfmax = nrbf2;

  if (use_bspline) {
    // B-splines for two-body radial basis (nrbf2) and descriptors (nl2)
    // Bessel for many-body radial basis (nrbf3) orthogonalized
    if (nrbf2 < 4) error->all(FLERR,"B-spline two-body radial basis requires at least 4 two-body radial basis functions");
    nrbfmax = nrbf3;
  }
  int Ne = nelements;

  // default cutoffs and Bessel parameters, as in the previous POD file format

  if (rin_words.empty()) rin_words = {"rin", "0.5"};
  if (rcut_words.empty()) rcut_words = {"rcut", "5.0"};
  read_pair_radii(rin,  rin_words, Ne, "rin");
  read_pair_radii(rcut, rcut_words, Ne, "rcut");

  if (bessel_words.empty()) {
    if (nbesselpars > 3)
      error->all(FLERR, "POD file must list bessel_parameters when number_of_bessel_parameters > 3");
    bessel_words = {"bessel_parameters", "1e-3", "2.0", "4.0"};
  }
  if ((int) bessel_words.size() - 1 < nbesselpars)
    error->all(FLERR, "POD file lists fewer bessel_parameters than number_of_bessel_parameters");
  memory->destroy(besselparams);
  memory->create(besselparams, nbesselpars, "besselparams");
  for (int i = 0; i < nbesselpars; i++)
    besselparams[i] = utils::numeric(FLERR, bessel_words[i+1], false, lmp);

  memory->create(rcutsq,   Ne, Ne, "rcutsq");
  memory->create(invrdiff, Ne, Ne, "invrdiff");

  rcutmax = rcut[0][0];
  for (int i = 0; i < Ne; i++)
    for (int j = 0; j < Ne; j++) {
      double rinij = rin[i][j];
      double rcutij = rcut[i][j];
      rcutsq[i][j]   = rcutij*rcutij;
      invrdiff[i][j] = 1.0 / (rcutij - rinij);
      rcutmax = MAX(rcutmax, rcutij);
    }

  nbesselrbf = besseldegree*nbesselpars;
  ns = nbesselrbf + inversedegree;
  if (ns < nrbfmax) {
    inversedegree = nrbfmax - nbesselrbf;
    ns = nrbfmax;
  }

  for (int i = 0; i < nbesselpars; i++)
    if (fabs(besselparams[i]) <= 1e-6) besselparams[i] = 1e-3;

  if (nActiveClusters == 1.0) nActiveClusters += 1e-3;
  if (nClusters < 1) nClusters = 1;
  if (nClusters == 1) nActiveClusters = 0;
  if ((nActiveClusters < 1.0) && (static_cast<int>(nActiveClusters) != 0))
    error->all(FLERR,"average number of active clusters must be greater or equal to 1.0");
  if (nClusters > 1) eapod = 1;
  if (nActiveClusters >= 1.0) localeapod = 1;
  if ( (localeapod) && (nComponents != 1))
    error->all(FLERR,"local EA-POD with multiple PCA components is not supported yet. Please use one principal component.");
  nMaxActiveClusters = std::ceil(nActiveClusters);
  if ((gateType != 0) && (gateType != 1))
    error->all(FLERR,"environment_gate_type must be 0 (cutoff gate) or 1 (cubic B-spline)");
  if (gateType == 1) {
    if (nClusters < 2) error->all(FLERR,"the cubic B-spline gate requires at least 2 clusters");
    if (nComponents != 1)
      error->all(FLERR,"the cubic B-spline gate requires one principal component");
    localeapod = 1;
    nActiveClusters = 4.0;    // sets the cluster edges, not used
    nMaxActiveClusters = MIN(4, nClusters);
  }
  if (clusterBeta < 0.0) error->all(FLERR,"cluster_kernel_softening must be non-negative");
  if ((clusterCutoffType != 0) && (clusterCutoffType != 1))
    error->all(FLERR,"cluster_cutoff_type must be 0 (hat) or 1 (smooth)");
  if ((clusterKernelType != 0) && (clusterKernelType != 1))
    error->all(FLERR,"cluster_kernel_type must be 0 (inverse square) or 1 (Gaussian)");
  if (clusterAlpha <= 0.0) error->all(FLERR,"cluster_kernel_width must be positive");

  if (ncommittee <= 0) ncommittee = MAX(2, nMaxActiveClusters);
  ncommittee = MIN(MAX(ncommittee, 2), nClusters);

  if (uncertaintyflag && !eapod) uncertaintyflag = 0;

  memory->create(elemindex, Ne, Ne, "elemindex");
  int k = 0;
  for (int i1 = 0; i1<Ne; i1++)
    for (int i2 = i1; i2<Ne; i2++) {
      elemindex[i1][i2] = k;
      elemindex[i2][i1] = k;
      k++;
    }

  init_bessel_const();

  init2body();
  init3body(P3);
  init4body(P4);

  if (use_bspline) init_bspline_radialbasis();
  if (use_hermite) init_hermite_radialbasis();

  if (L3max < 0) L3max = P3;
  if (L4max < 0) L4max = P4;

  if (L3min < 0 || L3min > L3max || L3max > P3)
    error->all(FLERR,"Invalid 3-body angular degree range");

  if (L4min < 0 || L4min > L4max || L4max > P4)
    error->all(FLERR,"Invalid 4-body angular degree range");

  init_active_angular_ranges();

  int nebf3 = Ne*(Ne+1)/2;
  int nebf4 = Ne*(Ne+1)*(Ne+2)/6;

  if (onebody==0)
    nd1 = 0;
  else {
    nd1 = Ne;
    onebody = 1;
  }

  nl1 = onebody;
  nl2 = nrbf2*Ne;

  nl3 = nabf3_active*nrbf3*nebf3;
  nl4 = nabf4_active*nrbf4*nebf4;

  nl33 = 0;
  nl34 = 0;
  nl44 = 0;
  if (nrbf33>0) {
    nl33 = crossindices(dabf3_active, nabf3_active, nrbf3, nebf3, dabf3_active, nabf3_active, nrbf3, nebf3, P33, nrbf33);
    memory->create(ind33l, nl33, "ind33l");
    memory->create(ind33r, nl33, "ind33r");
    crossindices(ind33l, ind33r, dabf3_active, nabf3_active, nrbf3, nebf3, dabf3_active, nabf3_active, nrbf3, nebf3, P33, nrbf33);
  }
  if (nrbf34>0) {
    nl34 = crossindices(dabf3_active, nabf3_active, nrbf3, nebf3, dabf4_active, nabf4_active, nrbf4, nebf4, P34, nrbf34);
    memory->create(ind34l, nl34, "ind34l");
    memory->create(ind34r, nl34, "ind34r");
    crossindices(ind34l, ind34r, dabf3_active, nabf3_active, nrbf3, nebf3, dabf4_active, nabf4_active, nrbf4, nebf4, P34, nrbf34);
  }
  if (nrbf44>0) {
    nl44 = crossindices(dabf4_active, nabf4_active, nrbf4, nebf4, dabf4_active, nabf4_active, nrbf4, nebf4, P44, nrbf44);
    memory->create(ind44l, nl44, "ind44l");
    memory->create(ind44r, nl44, "ind44r");
    crossindices(ind44l, ind44r, dabf4_active, nabf4_active, nrbf4, nebf4, dabf4_active, nabf4_active, nrbf4, nebf4, P44, nrbf44);
  }

  nd2 = nl2*Ne;
  nd3 = nl3*Ne;
  nd4 = nl4*Ne;
  nd33 = nl33*Ne;
  nd34 = nl34*Ne;
  nd44 = nl44*Ne;

  Mdesc = nl2 + nl3 + nl4 + nl33 + nl34 + nl44;
  nl = nl1 + nl2 + nl3 + nl4 + nl33 + nl34 + nl44;
  nd = nd1 + nd2 + nd3 + nd4 + nd33 + nd34 + nd44;
  nCoeffPerElement = nl1 + Mdesc*nClusters;
  nCoeffAll = nCoeffPerElement*nelements;

  if (comm->me == 0) {
    utils::logmesg(lmp, "**************** Begin of POD Potentials ****************\n");

    utils::logmesg(lmp, "periodic boundary conditions: {} {} {}\n", pbc[0], pbc[1], pbc[2]);
    utils::logmesg(lmp, "species:");
    for (int i=0; i<nelements; i++)
      utils::logmesg(lmp, " {}", species[i]);
    utils::logmesg(lmp, "\n");
    utils::logmesg(lmp, "inner cut-off radius for element pairs:\n");
    for (int i = 0; i < nelements; i++) {
      for (int j = 0; j < nelements; j++) {
        utils::logmesg(lmp, "  {}-{}: {}\n", species[i], species[j], rin[i][j]);
      }
    }
    utils::logmesg(lmp, "outer cut-off radius for element pairs:\n");
    for (int i = 0; i < nelements; i++) {
      for (int j = 0; j < nelements; j++) {
        utils::logmesg(lmp, "  {}-{}: {}\n", species[i], species[j], rcut[i][j]);
      }
    }
    utils::logmesg(lmp, "enable active learning: {}\n", (int)uncertaintyflag);
    utils::logmesg(lmp, "committee size: {}\n", ncommittee);
    utils::logmesg(lmp, "number of environment clusters: {}\n", nClusters);
    utils::logmesg(lmp, "enable local ea-pod: {}\n", (int)localeapod);
    if (gateType == 1) {
      utils::logmesg(lmp, "environment gate: cubic B-spline, knots at the {}\n",
                     bsgKnots ? "uniform grid" : "cluster centroids");
    } else if (localeapod) {
      utils::logmesg(lmp, "cluster kernel type: {}\n",
                     clusterKernelType ? "Gaussian" : "inverse square");
      if (clusterKernelType == 1) utils::logmesg(lmp, "cluster kernel width: {}\n", clusterAlpha);
      else utils::logmesg(lmp, "cluster kernel softening: {}\n", clusterBeta);
      utils::logmesg(lmp, "cluster cutoff type: {}\n", clusterCutoffType ? "smooth" : "hat");
    }
    utils::logmesg(lmp, "number of active clusters: {}\n", nActiveClusters);
    utils::logmesg(lmp, "number of principal components: {}\n", nComponents);

    utils::logmesg(lmp, "number of bessel parameters: {}\n", nbesselpars);
    utils::logmesg(lmp, "bessel polynomial degree: {}\n", besseldegree);
    utils::logmesg(lmp, "inverse polynomial degree: {}\n", inversedegree);

    utils::logmesg(lmp, "bessel parameters:");
    for (int i = 0; i < nbesselpars; i++) utils::logmesg(lmp, " {}", besselparams[i]);
    utils::logmesg(lmp, "\n");

    utils::logmesg(lmp,"3-body angular range: [{}:{}], active channels: {}\n", L3min,L3max,nabf3_active);
    utils::logmesg(lmp,"4-body angular range: [{}:{}], active channels: {}\n", L4min,L4max,nabf4_active);

    utils::logmesg(lmp, "enable radial hermite spline: {}\n", (int)use_hermite);
    if (use_hermite) utils::logmesg(lmp, "radial hermite grid resolution: {}\n", nhermite_grid);
    utils::logmesg(lmp, "enable B-spline two-body radial basis: {}\n", (int)use_bspline);
    if (use_bspline) utils::logmesg(lmp, "B-spline with sides open: {}\n", (int)bs_left_open);

    utils::logmesg(lmp, "one-body potential: {}\n", onebody);
    utils::logmesg(lmp, "two-body radial basis functions: {}\n", nrbf2);
    utils::logmesg(lmp, "three-body radial basis functions: {}\n", nrbf3);
    utils::logmesg(lmp, "three-body angular degree: {}\n", P3);
    utils::logmesg(lmp, "four-body radial basis functions: {}\n", nrbf4);
    utils::logmesg(lmp, "four-body angular degree: {}\n", P4);
    utils::logmesg(lmp, "five-body radial basis functions: {}\n", nrbf33);
    utils::logmesg(lmp, "five-body angular degree: {}\n", P33);
    utils::logmesg(lmp, "six-body radial basis functions: {}\n", nrbf34);
    utils::logmesg(lmp, "six-body angular degree: {}\n", P34);
    utils::logmesg(lmp, "seven-body radial basis functions: {}\n", nrbf44);
    utils::logmesg(lmp, "seven-body angular degree: {}\n", P44);
    utils::logmesg(lmp, "number of local descriptors per element for one-body potential: {}\n", nl1);
    utils::logmesg(lmp, "number of local descriptors per element for two-body potential: {}\n", nl2);
    utils::logmesg(lmp, "number of local descriptors per element for three-body potential: {}\n", nl3);
    utils::logmesg(lmp, "number of local descriptors per element for four-body potential: {}\n", nl4);
    utils::logmesg(lmp, "number of local descriptors per element for five-body potential: {}\n", nl33);
    utils::logmesg(lmp, "number of local descriptors per element for six-body potential: {}\n", nl34);
    utils::logmesg(lmp, "number of local descriptors per element for seven-body potential: {}\n", nl44);
    utils::logmesg(lmp, "number of local descriptors per element for all potentials: {}\n", nl);
    utils::logmesg(lmp, "number of global descriptors: {}\n", nCoeffAll);
    utils::logmesg(lmp, "**************** End of POD Potentials ****************\n\n");
  }
}

void EAPOD::read_pair_radii(double **&arr, const std::vector<std::string> &words,
                            int Ne, const char *name)
{
  int wsize = (int)words.size() - 1;
  if ((wsize != Ne*Ne) && (wsize != 1)) error->one(FLERR, "Improper POD file: {} needs 1 or nelements^2 values", name);
  memory->create(arr, Ne, Ne, name);
  for (int i = 0; i < Ne; i++)
    for (int j = 0; j < Ne; j++) {
      int k = (wsize == 1) ? 1 : (j + i*Ne + 1);
      arr[i][j] = utils::numeric(FLERR, words[k], false, lmp);
    }
}

void EAPOD::read_model_coeff_file(const std::string &coeff_file)
{
  std::string coefffilename = coeff_file;
  SafeFilePtr fpcoeff;
  if (comm->me == 0) {

    fpcoeff = utils::open_potential(coefffilename,lmp,nullptr);
    if (fpcoeff == nullptr)
      error->one(FLERR,"Cannot open model coefficient file {}: ", coefffilename, utils::getsyserror());
  }

  // check format for first line of file

  char line[MAXLINE],*ptr;
  int eof = 0;
  int nwords = 0;
  while (nwords == 0) {
    if (comm->me == 0) {
      ptr = fgets(line,MAXLINE,fpcoeff);
      if (ptr == nullptr) {
        eof = 1;
      }
    }
    MPI_Bcast(&eof,1,MPI_INT,0,world);
    if (eof) break;
    MPI_Bcast(line,MAXLINE,MPI_CHAR,0,world);

    // strip comment, skip line if blank
    nwords = utils::count_words(utils::trim_comment(line));
  }

  if (nwords != 4)
    error->all(FLERR,"Incorrect format in POD coefficient file");

  // strip single and double quotes from words

  int ncoeffall, nprojall, ncentall;
  std::string tmp_str;
  try {
    ValueTokenizer words(utils::trim_comment(line),"\"' \t\n\r\f");
    tmp_str = words.next_string();
    ncoeffall = words.next_int();
    nprojall = words.next_int();
    ncentall = words.next_int();
  } catch (TokenizerException &e) {
    error->all(FLERR,"Incorrect format in POD coefficient file: {}", e.what());
  }

  // loop over single block of coefficients and insert values in coeff

  memory->create(coeff, ncoeffall, "pod:pod_coeff");

  for (int icoeff = 0; icoeff < ncoeffall; icoeff++) {
    if (comm->me == 0) {
      ptr = fgets(line,MAXLINE,fpcoeff);
      if (ptr == nullptr) {
        eof = 1;
      }
    }

    MPI_Bcast(&eof,1,MPI_INT,0,world);
    if (eof) error->all(FLERR,"Incorrect format in model coefficient file");
    MPI_Bcast(line,MAXLINE,MPI_CHAR,0,world);

    try {
      ValueTokenizer cff(utils::trim_comment(line));
      if (cff.count() != 1) error->all(FLERR,"Incorrect format in model coefficient file");

      coeff[icoeff] = cff.next_double();
    } catch (TokenizerException &e) {
      error->all(FLERR,"Incorrect format in model coefficient file: {}", e.what());
    }
  }

  memory->create(Proj, nprojall, "pod:pca_proj");

  for (int iproj = 0; iproj < nprojall; iproj++) {
    if (comm->me == 0) {
      ptr = fgets(line,MAXLINE,fpcoeff);
      if (ptr == nullptr) {
        eof = 1;
      }
    }

    MPI_Bcast(&eof,1,MPI_INT,0,world);
    if (eof) error->all(FLERR,"Incorrect format in model coefficient file");
    MPI_Bcast(line,MAXLINE,MPI_CHAR,0,world);

    try {
      ValueTokenizer cff(utils::trim_comment(line));
      if (cff.count() != 1) error->all(FLERR,"Incorrect format in model coefficient file");

      Proj[iproj] = cff.next_double();
    } catch (TokenizerException &e) {
      error->all(FLERR,"Incorrect format in model coefficient file: {}", e.what());
    }
  }

  memory->create(Centroids, ncentall, "pod:pca_cent");

  for (int icent = 0; icent < ncentall; icent++) {
    if (comm->me == 0) {
      ptr = fgets(line,MAXLINE,fpcoeff);
      if (ptr == nullptr) {
        eof = 1;
      }
    }

    MPI_Bcast(&eof,1,MPI_INT,0,world);
    if (eof) error->all(FLERR,"Incorrect format in model coefficient file");
    MPI_Bcast(line,MAXLINE,MPI_CHAR,0,world);

    try {
      ValueTokenizer cff(utils::trim_comment(line));
      if (cff.count() != 1) error->all(FLERR,"Incorrect format in model coefficient file");

      Centroids[icent] = cff.next_double();
    } catch (TokenizerException &e) {
      error->all(FLERR,"Incorrect format in model coefficient file: {}", e.what());
    }
  }


  if (ncoeffall != nCoeffAll)
    error->all(FLERR,"number of coefficients in the coefficient file is not correct");

  if (eapod) {
    if (nprojall != nComponents*Mdesc*nelements)
      error->all(FLERR,"number of coefficients in the projection file is not correct");

    if (ncentall != nComponents*nClusters*nelements)
        error->all(FLERR,"number of coefficients in the projection file is not correct");

    if (uncertaintyflag == 1) {    // QBC + leverage
      read_cluster_gram_file(coeff_file);
    }

    if (localeapod) {
      memory->create(invLeftClusterRcut, ncentall, "pod:invLeftClusterRcut");
      memory->create(invRightClusterRcut, ncentall, "pod:invRightClusterRcut");
      memory->create(leftClusterEdges, ncentall, "pod:leftClusterEdges");
      memory->create(rightClusterEdges, ncentall, "pod:rightClusterEdges");
      memory->create(clusterKernelPar, ncentall, "pod:clusterKernelPar");
      calculateClusterEdges(nClusters, nActiveClusters, nComponents, nelements);
    }
  }

  if (comm->me == 0) {
    utils::logmesg(lmp, "**************** Begin of Model Coefficients ****************\n");
    utils::logmesg(lmp, "total number of coefficients for POD potential: {}\n", ncoeffall);
    utils::logmesg(lmp, "total number of elements for PCA projection matrix: {}\n", nprojall);
    utils::logmesg(lmp, "total number of elements for PCA centroids: {}\n", ncentall);
    utils::logmesg(lmp, "**************** End of Model Coefficients ****************\n\n");
  }
}

void EAPOD::read_cluster_gram_file(const std::string &coeff_file)
{
  std::string fname = coeff_file;
  auto pos = fname.rfind("_coefficients");
  if (pos != std::string::npos) fname.replace(pos, std::string("_coefficients").size(), "_cluster_gram");
  else {
    auto dot = fname.rfind(".pod");
    if (dot != std::string::npos) fname.erase(dot);
    fname += "_cluster_gram.pod";
  }

  const int ng = nelements*nClusters;
  const size_t npack = (size_t) Mdesc*(Mdesc+1)/2;
  const size_t nval = (size_t) ng*(3 + npack);
  std::vector<double> buf;
  int status = 0;   // 0 ok, 1 missing, 2 bad format, 3 mismatch

  if (comm->me == 0) {
    SafeFilePtr fp = utils::open_potential(fname, lmp, nullptr);
    if (fp == nullptr) status = 1;
    else {
      char line[MAXLINE];
      int ne = -1, nk = -1, nm = -1;
      if (fgets(line, MAXLINE, fp) == nullptr) status = 2;
      else {
        try {
          ValueTokenizer w(utils::trim_comment(line));
          w.next_string();  ne = w.next_int();  nk = w.next_int();  nm = w.next_int();
          uq_eps = w.next_double();  uq_wF = w.next_double();
        } catch (TokenizerException &) { status = 2; }
      }
      if ((status == 0) && ((ne != nelements) || (nk != nClusters) || (nm != Mdesc))) status = 3;
      if (status == 0) {
        buf.resize(nval);
        for (size_t q = 0; q < nval; q++)
          if (fscanf(fp, "%lf", &buf[q]) != 1) { status = 2; break; }
      }
    }
  }
  MPI_Bcast(&status, 1, MPI_INT, 0, world);
  if ((status == 1) || (status == 3)) {
    if (comm->me == 0)
      error->warning(FLERR, "Cluster gram file {} {}; QBC metrics are uncalibrated and the "
                     "extrapolation grade is disabled (output -1)", fname,
                     (status == 1) ? "not found" : "does not match the model");
    return;
  }
  if (status == 2) error->all(FLERR, "Incorrect format in cluster gram file {}", fname);

  if (comm->me != 0) buf.resize(nval);
  MPI_Bcast(buf.data(), (int) nval, MPI_DOUBLE, 0, world);

  memory->create(uqref, 3*ng, "pod:uqref");
  memory->create(Lgram, (bigint) ng*npack, "pod:Lgram");
  for (int g = 0; g < ng; g++) {
    const double *b = &buf[(size_t) g*(3 + npack)];
    for (int r = 0; r < 3; r++) uqref[3*g + r] = b[r];
    std::copy(b + 3, b + 3 + npack, &Lgram[(size_t) g*npack]);
  }
  if (comm->me == 0)
    utils::logmesg(lmp, "loaded cluster gram file {} (eps = {}, wF = {})\n", fname, uq_eps, uq_wF);
}

void EAPOD::peratombase_descriptors(double *bd1, double *bdd1, double *rij, double *temp,
        int *ti, int *tj, int Nj)
{
  memset(bd1, 0, Mdesc * sizeof(*bd1));
  memset(bdd1, 0, 3*Nj*Mdesc * sizeof(*bdd1));

  if (Nj == 0) return;

  double *d2 =  &bd1[0]; // nl2
  double *d3 =  &bd1[nl2]; // nl3
  double *d4 =  &bd1[nl2 + nl3]; // nl4
  double *d33 =  &bd1[nl2 + nl3 + nl4]; // nl33
  double *d34 =  &bd1[nl2 + nl3 + nl4 + nl33]; // nl34
  double *d44 =  &bd1[nl2 + nl3 + nl4 + nl33 + nl34]; // nl44

  double *dd2 = &bdd1[0]; // 3*Nj*nl2
  double *dd3 = &bdd1[3*Nj*nl2]; // 3*Nj*nl3
  double *dd4 = &bdd1[3*Nj*(nl2+nl3)]; // 3*Nj*nl4
  double *dd33 = &bdd1[3*Nj*(nl2+nl3+nl4)]; // 3*Nj*nl33
  double *dd34 = &bdd1[3*Nj*(nl2+nl3+nl4+nl33)]; // 3*Nj*nl34
  double *dd44 = &bdd1[3*Nj*(nl2+nl3+nl4+nl33+nl34)]; // 3*Nj*nl44

  // radial basis for the many-body (>= 3-body) descriptors
  int n1 = Nj*nrbfmax;
  int nt = 2*n1;
  double *rbf = &temp[0];    // Nj*nrbfmax
  double *drbf = &temp[n1];  // Nj*nrbfmax

  // B-splines two-body radial basis: 4 nonzero splines per neighbor (compact)
  double *rbf2 = rbf;
  double *drbf2 = drbf;
  if (use_bspline) {
    rbf2 = &temp[nt];          // 4*Nj
    drbf2 = &temp[nt + 4*Nj];  // 4*Nj
    nt += 8*Nj;
    radialbasis_bspline(rbf2, drbf2, rij, bs_base, ti, tj, Nj);
  }

  if (use_hermite) {
    radialbasis_hermite(rbf, drbf, rij, ti, tj, Nj);
  } else {
    int n2 = Nj*ns;
    double *rbft = &temp[nt];        // Nj*ns
    double *drbft = &temp[nt + n2];  // Nj*ns
    radialbasis(rbft, drbft, rij, rin, invrdiff, ti, tj, besseldegree, inversedegree, nbesselpars, Nj);
    radialPhi(rbf, drbf, rbft, drbft, ti, tj, Nj);
  }

  if (use_bspline) twobodydescderiv_bspline(d2, dd2, rbf2, drbf2, rij, bs_base, tj, Nj);
  else             twobodydescderiv(d2, dd2, rbf2, drbf2, rij, tj, Nj);

  if ((nl3 > 0) && (Nj>1)) {
    int n3 = Nj*K3*nrbf3;
    int n4 = K3*nrbf3*nelements;
    int n5 = Nj*K3;

    double *Ux = &temp[nt]; // Nj*K3*nrbf3
    double *Uy = &temp[nt + n3]; // Nj*K3*nrbf3
    double *Uz = &temp[nt + 2*n3]; // Nj*K3*nrbf3
    double *sumU = &temp[nt + 3*n3]; // K3*nrbf3*nelements

    double *abf = &temp[nt + 3*n3 + n4]; // Nj*K3
    double *abfx = &temp[nt + 3*n3 + n4 + n5]; // Nj*K3
    double *abfy = &temp[nt + 3*n3 + n4 + 2*n5]; // Nj*K3
    double *abfz = &temp[nt + 3*n3 + n4 + 3*n5]; // Nj*K3
    double *tm = &temp[nt + 3*n3 + n4 + 4*n5]; // 4*K3

    angularbasis(abf, abfx, abfy, abfz, rij, tm, pq3_m, pq3_d, Nj, K3);

    radialangularbasis(sumU, Ux, Uy, Uz, rbf, drbf, rij,
            abf, abfx, abfy, abfz, tm, tj, Nj, K3, nrbf3, nelements);

    threebodydesc(d3, sumU, nelements);
    threebodydescderiv(dd3, sumU, Ux, Uy, Uz, tj, Nj);

    if ((nl33>0) && (Nj>3)) {
      crossdesc(d33, d3, d3, ind33l, ind33r, nl33);
      crossdescderiv(dd33, d3, d3, dd3, dd3, ind33l, ind33r, nl33, 3*Nj);
    }

    if ((nl4 > 0) && (Nj>2)) {
      if (K4 < K3) {
        for (int m=0; m<nrbf4; m++)
          for (int k=0; k<K4; k++)
            for (int i=0; i<nelements; i++)
              sumU[i + nelements*k + nelements*K4*m] = sumU[i + nelements*k + nelements*K3*m];

        for (int m=0; m<nrbf4; m++)
          for (int k=0; k<K4; k++)
            for (int i=0; i<Nj; i++) {
              int ii = i + Nj*k + Nj*K4*m;
              int jj = i + Nj*k + Nj*K3*m;
              Ux[ii] = Ux[jj];
              Uy[ii] = Uy[jj];
              Uz[ii] = Uz[jj];
            }
      }
      fourbodydescderiv(d4, dd4, sumU, Ux, Uy, Uz, tj, Nj);

      if ((nl34>0) && (Nj>4)) {
        crossdesc(d34, d3, d4, ind34l, ind34r, nl34);
        crossdescderiv(dd34, d3, d4, dd3, dd4, ind34l, ind34r, nl34, 3*Nj);
      }

      if ((nl44>0) && (Nj>5)) {
        crossdesc(d44, d4, d4, ind44l, ind44r, nl44);
        crossdescderiv(dd44, d4, d4, dd4, dd4, ind44l, ind44r, nl44, 3*Nj);
      }
    }
  }
}

double EAPOD::peratombase_coefficients(double *cb, double *bd, int *ti)
{
  int nc = nCoeffPerElement*ti[0];

  double ei = coeff[0 + nc];
  for (int m=0; m<Mdesc; m++) {
    ei += coeff[1 + m + nc]*bd[m];
    cb[m] = coeff[1 + m + nc];
  }

  return ei;
}

// cubic B-spline gate on the knots x_j = centroids:
// P_k = N_k for interior experts, with ghost bases for boundaries:
// P_0 = 1 for pca < x_{-1} and P_{K-1} = 1 for pca >= x_K
// C-2 continuous, partition of unity, P >= 0
inline int EAPOD::bspline_gate(double pca, int typei, double *P, double *dP, int &ks) const
{
  const int K = nClusters;
  const double *x = &bsg_x[(K + 2)*typei];
  if (pca < x[0]) {
    ks = 0;
    P[0] = 1.0;
    dP[0] = 0.0;
    return 1;
  }
  if (pca >= x[K + 1]) {
    ks = K - 1;
    P[0] = 1.0;
    dP[0] = 0.0;
    return 1;
  }

  // interval ii = i+1 with x_i <= pca < x_{i+1}: table lookup, then step over the knots in the cell
  const int ncell = bsg_ncell[typei];
  int c = static_cast<int>((pca - x[0]) * bsg_invd[typei]);
  c = MIN(MAX(c, 0), ncell - 1);
  int ii = bsg_tab[bsg_ncellmax*typei + c];
  while ((ii < K) && (pca >= x[ii + 1])) ii++;

  const int i = ii - 1;
  const double invh = bsg_invh[(K + 1)*typei + ii];
  const double u = (pca - x[ii]) * invh;
  const double *a = &bsg_coef[16*((K + 1)*typei + ii)];

  ks = MAX(i - 1, 0);
  const int kn = MIN(i + 2, K - 1) - ks + 1;
  for (int k = 0; k < kn; k++) P[k] = dP[k] = 0.0;
  for (int b = 0; b < 4; b++) {
    const double *ab = &a[4*b];
    const int k = MIN(MAX(i - 1 + b, 0), K - 1) - ks;
    P[k] += ab[0] + u*(ab[1] + u*(ab[2] + u*ab[3]));
    dP[k] += (ab[1] + u*(2.0*ab[2] + 3.0*u*ab[3])) * invh;
  }
  return kn;
}

// knots x_{-4}..x_{K+3}: centroids + four ghost knots per side
// for each interval [x_i, x_{i+1}], i = -1..K-1,
// cubic spline has four nonzero bases N_{i-1}..N_{i+2}, in u = (pca - x_i)/h_i
// lookup table for 1-D latent axis + ghost cells
void EAPOD::build_bspline_gate()
{
  const int K = nClusters;
  const int nint = K + 1;
  constexpr int NCELLCAP = 4096;

  std::vector<double> t(K + 8);
  std::vector<int> ncell(nelements);
  std::vector<double> span(nelements), dmin(nelements);
  for (int e = 0; e < nelements; e++) {
    const double *c = &Centroids[K*e];
    span[e] = c[K - 1] - c[0];
    double d = span[e];
    for (int k = 0; k < K - 1; k++) d = MIN(d, c[k + 1] - c[k]);
    if ((span[e] <= 0.0) || (d <= 1e-12 * span[e]))
      error->all(FLERR, "B-spline gate: cluster centroids of element {} coincide", e + 1);
    dmin[e] = d;
  }

  bsg_ncellmax = 1;
  for (int e = 0; e < nelements; e++) {
    const double *c = &Centroids[K*e];
    const double w = span[e] + (c[1] - c[0]) + (c[K - 1] - c[K - 2]);
    ncell[e] = MIN(MAX(static_cast<int>(std::ceil(w / dmin[e])), 1), NCELLCAP);
    bsg_ncellmax = MAX(bsg_ncellmax, ncell[e]);
  }

  memory->destroy(bsg_x);
  memory->destroy(bsg_invh);
  memory->destroy(bsg_coef);
  memory->destroy(bsg_invd);
  memory->destroy(bsg_ncell);
  memory->destroy(bsg_tab);
  memory->create(bsg_x, (K + 2)*nelements, "pod:bsg_x");
  memory->create(bsg_invh, nint*nelements, "pod:bsg_invh");
  memory->create(bsg_coef, 16*nint*nelements, "pod:bsg_coef");
  memory->create(bsg_invd, nelements, "pod:bsg_invd");
  memory->create(bsg_ncell, nelements, "pod:bsg_ncell");
  memory->create(bsg_tab, bsg_ncellmax*nelements, "pod:bsg_tab");

  for (int e = 0; e < nelements; e++) {
    const double *c = &Centroids[K*e];
    const double d0 = c[1] - c[0], d1 = c[K - 1] - c[K - 2];
    for (int q = 0; q < 4; q++) {
      t[q] = c[0] - (4 - q) * d0;              // x_{-4} ... x_{-1}
      t[K + 4 + q] = c[K - 1] + (q + 1) * d1;  // x_K ... x_{K+3}
    }
    for (int k = 0; k < K; k++) t[k + 4] = c[k];

    double *x = &bsg_x[(K + 2)*e];
    for (int q = 0; q < K + 2; q++) x[q] = t[q + 3];  // x_{-1} ... x_K

    for (int ii = 0; ii < nint; ii++) {
      const int span_t = ii + 3;    // t[span_t] = x_i
      const double h = t[span_t + 1] - t[span_t];
      bsg_invh[nint*e + ii] = 1.0 / h;

      // values of the 4 bases at u = 0, 1/3, 2/3, 1 (Cox-de Boor),
      // Newton forward differences give the coefficients in u
      double v[4][4];
      for (int s = 0; s < 4; s++) {
        const double xs = t[span_t] + h * s / 3.0;
        double N[4] = {1.0, 0.0, 0.0, 0.0}, left[4], right[4];
        for (int j = 1; j <= 3; j++) {
          left[j] = xs - t[span_t + 1 - j];
          right[j] = t[span_t + j] - xs;
          double saved = 0.0;
          for (int r = 0; r < j; r++) {
            const double tmp = N[r] / (right[r + 1] + left[j - r]);
            N[r] = saved + right[r + 1] * tmp;
            saved = left[j - r] * tmp;
          }
          N[j] = saved;
        }
        for (int b = 0; b < 4; b++) v[b][s] = N[b];
      }
      double *a = &bsg_coef[16*(nint*e + ii)];
      for (int b = 0; b < 4; b++) {
        const double d1f = v[b][1] - v[b][0];
        const double d2f = v[b][2] - 2.0*v[b][1] + v[b][0];
        const double d3f = v[b][3] - 3.0*v[b][2] + 3.0*v[b][1] - v[b][0];
        a[4*b + 0] = v[b][0];
        a[4*b + 1] = 3.0 * (d1f - 0.5*d2f + d3f/3.0);
        a[4*b + 2] = 9.0 * (0.5*d2f - 0.5*d3f);
        a[4*b + 3] = 27.0 * (d3f/6.0);
      }
    }

    const double w = x[K + 1] - x[0];
    bsg_ncell[e] = ncell[e];
    bsg_invd[e] = ncell[e] / w;
    int ii = 0;
    for (int q = 0; q < ncell[e]; q++) {
      const double xq = x[0] + q * w / ncell[e];
      while ((ii < K) && (x[ii + 1] <= xq)) ii++;
      bsg_tab[bsg_ncellmax*e + q] = ii;
    }
    for (int q = ncell[e]; q < bsg_ncellmax; q++) bsg_tab[bsg_ncellmax*e + q] = K;
  }
}

// cluster cutoffs in s = pc/r_k: f and df/ds, with f = 1 at s = 0 and f = 0 at |s| = 1
// hat: f = (1 - s^4)^6, same order as before (p = 2, q = 2(p+1))
static inline void cluster_cutoff_hat(double s, double &f, double &dfds)
{
  const double y = s * s;
  const double omy = 1.0 - y * y;
  const double omy2 = omy * omy;
  const double omy5 = omy2 * omy2 * omy;
  f = omy5 * omy;
  dfds = -24.0 * s * y * omy5;
}

// C-infinity: f = Psi(1 - |s|), Psi(t) = 1/(1 + exp(1/t - 1/(1-t))), no plateau;
// df/dt = f (1 - f) (1/t^2 + 1/(1-t)^2).  Past a = 80 the cutoff is below 1e-34 and is set to zero.
static inline void cluster_cutoff_smooth(double s, double &f, double &dfds)
{
  const double as = fabs(s);
  f = (as == 0.0) ? 1.0 : 0.0;
  dfds = 0.0;
  if ((as == 0.0) || (as >= 1.0)) return;
  const double r = 1.0 / (as * (1.0 - as));
  const double it = as * r;            // 1/t
  const double is = (1.0 - as) * r;    // 1/(1-t)
  const double a = it - is;
  if (a > 80.0) return;
  f = 1.0 / (1.0 + exp(a));
  const double dfdt = f * (1.0 - f) * (it * it + is * is);
  dfds = (s > 0.0) ? -dfdt : dfdt;
}

// Main Routine to find active clusters.
// Binary searches O(Log(nClusters) + Log(nMaxActiveClusters))
// Active range in ledges[k] <= pca < redges[k]
inline void EAPOD::find_active_clusters(double pca, double* ledges, double* redges,
                                        const int nClusters, const int nMaxActiveClusters,
                                        int& ks, int& ke)
{
  ks = static_cast<int>(std::lower_bound(redges, redges + nClusters, pca) - redges);
  int kend = MIN(nClusters, ks + nMaxActiveClusters);
  ke = static_cast<int>(std::upper_bound(ledges + ks + 1, ledges + kend, pca) - ledges);
}

// gate for the 1-D latent space
// P_k = w_k / S and dP_k/dpca = (w'_k - P_k S') / S with w_k = fcut_k g_k, S = sum_k w_k, S' = sum_k w'_k.
// for an atom next to the centroid of cluster r the inverse-square kernel without softening has
// w_r ~ 1/pc^2 and w'_r ~ 1/pc^3, and w'_r - P_r S' loses all digits of order 1/pc^3 (the error of dP_r
// grows like 1/pc).  with Q_r = sum_{k!=r} P_k = 1 - P_r and S'_r = sum_{k!=r} w'_k the same row is
// dP_r = (w'_r Q_r - P_r S'_r) / S, which has no cancelling terms; r is the cluster of largest weight
inline int EAPOD::local_gate(double pca, int typei, double *P, double *dP, int &ks) const
{
  if (gateType == 1) return bspline_gate(pca, typei, P, dP, ks);
  const int ncct = nClusters*typei;
  int ke;
  find_active_clusters(pca, &leftClusterEdges[ncct], &rightClusterEdges[ncct], nClusters,
                       nMaxActiveClusters, ks, ke);
  const int kn = ke - ks;
  // exact for a single active cluster; avoids 0/0 when the Gaussian underflows far outside
  if (kn == 1) {
    P[0] = 1.0;
    dP[0] = 0.0;
    return 1;
  }

  double S = 0.0, dS = 0.0;
  int kr = 0;
  for (int k = 0; k < kn; k++) {
    const int kg = ncct + ks + k;
    const double pc = pca - Centroids[kg];
    const double pc2 = pc * pc;
    const double inv_rc = (pc >= 0.0) ? invRightClusterRcut[kg] : invLeftClusterRcut[kg];
    double fcut, dfds;
    if (clusterCutoffType == 1) cluster_cutoff_smooth(pc * inv_rc, fcut, dfds);
    else cluster_cutoff_hat(pc * inv_rc, fcut, dfds);
    // kernel g and dg/dpc = -2 pc g h, with h = g or 1/(2 sigma^2)
    double g, h;
    if (clusterKernelType == 1) {
      h = clusterKernelPar[kg];
      g = exp(-pc2 * h);
    } else {
      g = 1.0 / (pc2 + clusterKernelPar[kg]);
      h = g;
    }
    P[k] = fcut * g;
    dP[k] = g * (dfds * inv_rc - 2.0 * pc * h * fcut);
    S += P[k];
    dS += dP[k];
    if (P[k] > P[kr]) kr = k;
  }
  const double invS = 1.0 / S;
  double Qr = 0.0, dSr = 0.0;
  for (int k = 0; k < kn; k++) {
    P[k] *= invS;
    if (k != kr) {
      Qr += P[k];
      dSr += dP[k];
    }
  }
  for (int k = 0; k < kn; k++)
    dP[k] = (k == kr) ? (dP[kr]*Qr - P[kr]*dSr) * invS : (dP[k] - P[k]*dS) * invS;
  return kn;
}

double EAPOD::peratom_local_environment_descriptors(double *cb, double *bd, double *tm, int *ti)
{
  const int typei = ti[0];
  const int nc = nCoeffPerElement*typei;
  const double *proj = &Proj[Mdesc*typei];

  double pca = 0.0;
  for (int m = 0; m < Mdesc; m++) pca += proj[m] * bd[m];

  double *P = &tm[0];
  double *dP = &tm[nMaxActiveClusters];
  int ks;
  const int kn = local_gate(pca, typei, P, dP, ks);

  // E = c0 + sum_k P_k e_k
  // e_k = c_k B
  // dE/dB = U Proj + sum_k P_k c_k
  const double *ceffs = &coeff[1 + ks*Mdesc + nc];
  double ei = coeff[nc];
  double U = 0.0;
  for (int k = 0; k < kn; k++) {
    double e = 0.0;
    for (int m = 0; m < Mdesc; m++) e += ceffs[m + k*Mdesc] * bd[m];
    ei += P[k] * e;
    U += dP[k] * e;
  }

  for (int m = 0; m < Mdesc; m++) {
    double sum = U * proj[m];
    for (int k = 0; k < kn; k++) sum += ceffs[m + k*Mdesc] * P[k];
    cb[m] = sum;
  }

  return ei;
}

double EAPOD::peratom_environment_descriptors(double *cb, double *bd, double *tm, int *ti)
{
  double *P    = &tm[0];    // nClusters
  double *cp   = &tm[(nClusters)];  // nClusters
  double *D    = &tm[(2*nClusters)];   // nClusters
  double *pca  = &tm[(3*nClusters)]; // nComponents

  double *proj = &Proj[0];
  double *cent = &Centroids[0];
  int typei = ti[0];

  for (int k=0; k<nComponents; k++) {
    double sum = 0.0;
    for (int m = 0; m < Mdesc; m++) {
      sum += proj[k + nComponents*m + nComponents*Mdesc*typei] * bd[m];
    }
    pca[k] = sum;
  }

  for (int j=0; j<nClusters; j++) {
    double sum = 1e-20;
    for (int k = 0; k < nComponents; k++) {
      double c = cent[k + j * nComponents + nClusters*nComponents*typei];
      double p = pca[k];
      sum += (p - c) * (p - c);
    }
    D[j] = 1.0 / sum;
  }

  double sum = 0.0;
  for (int j = 0; j < nClusters; j++) sum += D[j];
  double sumD = sum;
  if (sum != 0.0) {
    for (int j = 0; j < nClusters; j++) P[j] = D[j]/sum;
  } else {
    for (int j = 0; j < nClusters; j++) P[j] = 0.0;
  }

  int nc = nCoeffPerElement*ti[0];
  double ei = coeff[0 + nc];
  for (int k = 0; k<nClusters; k++)
    for (int m=0; m<Mdesc; m++)
      ei += coeff[1 + m + Mdesc*k + nc]*bd[m]*P[k];

  for (int k=0; k<nClusters; k++) {
    double sum = 0;
    for (int m = 0; m<Mdesc; m++)
      sum += coeff[1 + m + k*Mdesc + nc]*bd[m];
    cp[k] = sum;
  }

  for (int m = 0; m<Mdesc; m++) {
    double sum = 0.0;
    for (int k = 0; k<nClusters; k++)
      sum += coeff[1 + m + k*Mdesc + nc]*P[k];
    cb[m] = sum;
  }

  // dE/dpca_n = sum_k cp_k dP_k/dpca_n = (sum_{k!=r} dD_k/dpca_n d_k - G_n sum_{k!=r} P_k d_k) / sum D with
  // d_k = cp_k - cp_r about the cluster r of largest weight and G_n = sum_k dD_k/dpca_n: next to a centroid
  // dD_r/dpca ~ D_r/pc and P_k ~ pc^2 (k != r), and the terms of order cp/pc that cancel in the expanded form
  // sum_k cp_k (dD_k - P_k G) never appear
  double *U = &tm[3*nClusters + nComponents];
  double *G = &tm[3*nClusters + 2*nComponents];
  int kr = 0;
  for (int k = 1; k < nClusters; k++)
    if (D[k] > D[kr]) kr = k;
  for (int n = 0; n < nComponents; n++) {
    U[n] = 0.0;
    G[n] = 0.0;
  }
  double pdk = 0.0;
  for (int k = 0; k < nClusters; k++) {
    double D2 = 2 * D[k] * D[k];
    double dk = cp[k] - cp[kr];
    if (k != kr) pdk += P[k] * dk;
    for (int n = 0; n < nComponents; n++) {
      double dD_dpca = D2 * (cent[n + k * nComponents + nClusters*nComponents*typei] - pca[n]);
      G[n] += dD_dpca;
      if (k != kr) U[n] += dD_dpca * dk;
    }
  }
  for (int n = 0; n < nComponents; n++) U[n] = (sumD != 0.0) ? (U[n] - G[n] * pdk) / sumD : 0.0;

  for (int m = 0; m<Mdesc; m++) {
    double sum = 0.0;
    for (int n = 0; n < nComponents; n++)
      sum += U[n] * proj[n + m * nComponents + nComponents*Mdesc*typei];
    cb[m] += sum;
  }

  return ei;
}

void EAPOD::twobody_forces_bspline(double *fij, double *cb2, double *drbf2, double *rij, int *base,
                                   int *tj, int Nj)
{
  for (int n = 0; n < Nj; ++n) {
    const double *c = &cb2[base[n] + nrbf2*tj[n]];
    double fr = 0.0;
    for (int s = 0; s < 4; ++s)
      fr += c[s]*drbf2[n + Nj*s];
    const int i1 = 3*n;
    fij[i1] += fr * rij[0 + i1];
    fij[i1+1] += fr * rij[1 + i1];
    fij[i1+2] += fr * rij[2 + i1];
  }
}

void EAPOD::twobody_forces(double *fij, double *cb2, double *drbf2, double *rij, int *tj, int Nj)
{
  for (int n = 0; n < Nj; ++n) {
    const double *c = &cb2[nrbf2*tj[n]];
    double fr = 0.0;
    for (int m = 0; m < nrbf2; ++m)
      fr += c[m]*drbf2[n + Nj*m];
    const int i1 = 3*n;
    fij[i1] += fr * rij[0 + i1];
    fij[i1+1] += fr * rij[1 + i1];
    fij[i1+2] += fr * rij[2 + i1];
  }
}

void EAPOD::threebody_forcecoeff(double *fb3, double *cb3, double *sumU)
{
  if (nelements == 1) {
    for (int m = 0; m < nrbf3; ++m) {
      const int idxU = K3 * m;
      for (int a = 0; a < nabf3_active; a++) {
        int p = p3_active[a];
        double c3 = 2.0 * cb3[a + nabf3_active * m];

        int n1 = pn3[p];
        int n2 = pn3[p + 1];
        int nn = n2 - n1;

        for (int q = 0; q < nn; q++) {
          int k = n1 + q;
          fb3[k + idxU] += c3 * pc3[k] * sumU[k + idxU];
        }
      }
    }
  } else {
    int NAR3 = nabf3_active * nrbf3;
    for (int m = 0; m < nrbf3; ++m) {
      for (int a = 0; a < nabf3_active; ++a) {
        const int p   = p3_active[a];
        const int n1  = pn3[p];
        const int n2  = pn3[p + 1];
        const int jmp = a + nabf3_active * m;

        for (int k = n1; k < n2; ++k) {
          const int pk = pc3[k];
          const int idxU  = nelements * (k + K3 * m);

          int em = jmp;
          for (int i1 = 0; i1 < nelements; ++i1) {
            const double u1 = sumU[idxU + i1];
            for (int i2 = i1; i2 < nelements; ++i2) {
              const double w  = pk * cb3[em];
              const double u2 = sumU[idxU + i2];

              fb3[idxU + i2] += w * u1;
              fb3[idxU + i1] += w * u2;
              em += NAR3;
            }
          }
        }
      }
    }
  }
}

void EAPOD::fourbody_forcecoeff(double *fb4, double *cb4, double *sumU)
{
  if (nelements == 1) {
    for (int m = 0; m < nrbf4; ++m) {
      int idxU = K3 * m;
      for (int a = 0; a < nabf4_active; a++) {
        int p  = p4_active[a];
        int n1 = pa4[p];
        int n2 = pa4[p + 1];
        int nn = n2 - n1;
        double c4 = cb4[a + nabf4_active * m];

        for (int q = 0; q < nn; q++) {
          int iq = n1 + q;
          double cc4 = c4 * pc4[iq];
          int j1 = idxU + pb4[iq];
          int j2 = idxU + pb4[iq + Q4];
          int j3 = idxU + pb4[iq + 2 * Q4];

          double c1 = sumU[j1];
          double c2 = sumU[j2];
          double c3 = sumU[j3];

          fb4[j3] += cc4 * c1 * c2;
          fb4[j2] += cc4 * c1 * c3;
          fb4[j1] += cc4 * c2 * c3;
        }
      }
    }
  } else {
    const int NAR4 = nabf4_active * nrbf4;
    for (int m = 0; m < nrbf4; ++m) {
      for (int a = 0; a < nabf4_active; a++) {
        int p  = p4_active[a];
        int n1 = pa4[p];
        int n2 = pa4[p + 1];
        int nn = n2 - n1;
        int jpm = a + nabf4_active * m;

        for (int q = 0; q < nn; q++) {
          int iq = n1 + q;
          int c  = pc4[iq];
          int j1 = pb4[iq];
          int j2 = pb4[iq + Q4];
          int j3 = pb4[iq + 2 * Q4];

          int idx1 = nelements * j1 + nelements * K3 * m;
          int idx2 = nelements * j2 + nelements * K3 * m;
          int idx3 = nelements * j3 + nelements * K3 * m;

          int k = jpm;
          for (int i1 = 0; i1 < nelements; i1++) {
            double c1 = sumU[idx1 + i1];
            for (int i2 = i1; i2 < nelements; i2++) {
              double c2 = sumU[idx2 + i2];
              for (int i3 = i2; i3 < nelements; i3++) {
                double c3 = sumU[idx3 + i3];
                double c4 = c * cb4[k];
                fb4[idx3 + i3] += c4 * (c1 * c2);
                fb4[idx2 + i2] += c4 * (c1 * c3);
                fb4[idx1 + i1] += c4 * (c2 * c3);
                k += NAR4;
              }
            }
          }
        }
      }
    }
  }
}

void EAPOD::allbody_forces(double *fij, double *forcecoeff, double *rbf, double *drbf, double *rij,
                           double *abf, double *abfx, double *abfy, double *abfz, int *tj, int Nj)
{
  const int Ne = nelements, K = K3;

  for (int n = 0; n < Nj; ++n) {
    const int e = tj[n];
    double fdRA  = 0.0;
    double fRdAx = 0.0;
    double fRdAy = 0.0;
    double fRdAz = 0.0;
    for (int k = 0; k < K; ++k) {
      double fdR = 0.0;
      double fR = 0.0;
      for (int m = 0; m < nrbf3; ++m) {
        const double fc = forcecoeff[e + Ne * (k + K * m)];
        const int id = n + Nj * m;
        fdR += fc * drbf[id];
        fR  += fc * rbf [id];
      }
      const int ia = n + Nj * k;
      fdRA += fdR * abf [ia];
      fRdAx += fR * abfx[ia];
      fRdAy += fR * abfy[ia];
      fRdAz += fR * abfz[ia];
    }
    const int i1 = 3 * n;
    fij[i1]     += fRdAx + fdRA * rij[i1];
    fij[i1 + 1] += fRdAy + fdRA * rij[i1 + 1];
    fij[i1 + 2] += fRdAz + fdRA * rij[i1 + 2];
  }
}

double EAPOD::peratomenergyforce2(double *fij, double *rij, double *temp,
        int *ti, int *tj, int Nj)
{
  //double *coeff1 = &coeff[nCoeffPerElement*ti[0]];
  if (Nj==0) return coeff[nCoeffPerElement*ti[0]];

  memset(fij, 0, 3*Nj * sizeof(*fij));
  memset(bd, 0, Mdesc * sizeof(*bd));

  double *d2  = &bd[0]; // nl2
  double *d3  = &bd[nl2]; // nl3
  double *d4  = &bd[nl2 + nl3]; // nl4
  double *d33 = &bd[nl2 + nl3 + nl4]; // nl33
  double *d34 = &bd[nl2 + nl3 + nl4 + nl33]; // nl34
  double *d44 = &bd[nl2 + nl3 + nl4 + nl33 + nl34]; // nl44

  // radial basis for the many-body (>= 3-body) descriptors
  int n1 = Nj*nrbfmax;
  int nt = 2*n1;
  double *rbf = &temp[0];    // Nj*nrbfmax
  double *drbf = &temp[n1];  // Nj*nrbfmax

  // B-splines two-body radial basis: 4 nonzero splines per neighbor (compact)
  double *rbf2 = rbf;
  double *drbf2 = drbf;
  if (use_bspline) {
    rbf2 = &temp[nt];          // 4*Nj
    drbf2 = &temp[nt + 4*Nj];  // 4*Nj
    nt += 8*Nj;
    radialbasis_bspline(rbf2, drbf2, rij, bs_base, ti, tj, Nj);
  }

  if (use_hermite) {
    radialbasis_hermite(rbf, drbf, rij, ti, tj, Nj);
  } else {
    int n2 = Nj*ns;
    double *rbft = &temp[nt];        // Nj*ns
    double *drbft = &temp[nt + n2];  // Nj*ns
    radialbasis(rbft, drbft, rij, rin, invrdiff, ti, tj, besseldegree, inversedegree, nbesselpars, Nj);
    radialPhi(rbf, drbf, rbft, drbft, ti, tj, Nj);
  }

  if (use_bspline) twobodydesc_bspline(d2, rbf2, bs_base, tj, Nj);
  else             twobodydesc(d2, rbf2, tj, Nj, nelements);

  int n3 = Nj*K3;
  double *abf  = &temp[nt];        // Nj*K3
  double *abfx = &temp[nt + n3];   // Nj*K3
  double *abfy = &temp[nt + 2*n3]; // Nj*K3
  double *abfz = &temp[nt + 3*n3]; // Nj*K3
  double *tm   = &temp[nt + 4*n3]; //  4*K3

  if ((nl3 > 0) && (Nj>1)) {
    angularbasis(abf, abfx, abfy, abfz, rij, tm, pq3_m, pq3_d, Nj, K3);

    radialangularsum(sumU, rbf, abf, tj, Nj, K3, nrbf3, nelements);

    threebodydesc(d3, sumU, nelements);

    if ((nl33>0) && (Nj>3)) crossdesc(d33, d3, d3, ind33l, ind33r, nl33);

    if ((nl4 > 0) && (Nj>2)) {
      fourbodydesc(d4, sumU);

      if ((nl34>0) && (Nj>4)) crossdesc(d34, d3, d4, ind34l, ind34r, nl34);
      if ((nl44>0) && (Nj>5)) crossdesc(d44, d4, d4, ind44l, ind44r, nl44);
    }
  }

  double e = 0.0;
  double *cb = &bdd[0];
  if (localeapod) e += peratom_local_environment_descriptors(cb, bd, tmpenvmem, ti);
  else if (eapod) e += peratom_environment_descriptors(cb, bd, tmpenvmem, ti);
  else            e += peratombase_coefficients(cb, bd, ti);

  double *cb2  = &cb[0]; // nl3
  double *cb3  = &cb[nl2]; // nl3
  double *cb4  = &cb[nl2 + nl3]; // nl4
  double *cb33 = &cb[nl2 + nl3 + nl4]; // nl33
  double *cb34 = &cb[nl2 + nl3 + nl4 + nl33]; // nl34
  double *cb44 = &cb[nl2 + nl3 + nl4 + nl33 + nl34]; // nl44

  if ((nl33>0) && (Nj>3)) crossdesc_reduction(cb3, cb3, cb33, d3, d3, ind33l, ind33r, nl33);
  if ((nl34>0) && (Nj>4)) crossdesc_reduction(cb3, cb4, cb34, d3, d4, ind34l, ind34r, nl34);
  if ((nl44>0) && (Nj>5)) crossdesc_reduction(cb4, cb4, cb44, d4, d4, ind44l, ind44r, nl44);

  if (use_bspline) twobody_forces_bspline(fij, cb2, drbf2, rij, bs_base, tj, Nj);
  else             twobody_forces(fij, cb2, drbf2, rij, tj, Nj);

  if ((nl3 > 0) && (Nj>1)) {
    // Initialize forcecoeff to zero
    memset(forcecoeff, 0, nelements*K3*nrbf3 * sizeof(*forcecoeff));
    threebody_forcecoeff(forcecoeff, cb3, sumU);
    if ((nl4 > 0) && (Nj>2)) fourbody_forcecoeff(forcecoeff, cb4, sumU);
    allbody_forces(fij, forcecoeff, rbf, drbf, rij, abf, abfx, abfy, abfz, tj, Nj);
  }

  return e;
}

double EAPOD::peratomenergyforce(double *fij, double *rij, double *temp,
        int *ti, int *tj, int Nj)
{
  double *coeff1 = &coeff[nCoeffPerElement*ti[0]];
  double e = coeff1[0];
  if (Nj==0) return e;

  int N = 3*Nj;
  memset(fij, 0, N * sizeof(*fij));

  // calculate base descriptors and their derivatives with respect to atom coordinates
  peratombase_descriptors(bd, bdd, rij, temp, ti, tj, Nj);

  if (eapod) { // multi-environment descriptors
    if (localeapod) peratomlocalenvironment_descriptors(pd, pdd, bd, bdd, temp, ti[0], Nj);
    else            peratomenvironment_descriptors(pd, pdd, bd, bdd, temp, ti[0], Nj);

    for (int j = 0; j<nClusters; j++)
      for (int m=0; m<Mdesc; m++)
        e += coeff1[1 + m + j*Mdesc]*bd[m]*pd[j];

    double *cb = &temp[0];
    double *cp = &temp[Mdesc];
    for (int m = 0; m<Mdesc; m++) cb[m] = 0.0;
    for (int j = 0; j<nClusters; j++) cp[j] = 0.0;
    for (int j = 0; j<nClusters; j++)
      for (int m = 0; m<Mdesc; m++)  {
        cb[m] += coeff1[1 + m + j*Mdesc]*pd[j];
        cp[j] += coeff1[1 + m + j*Mdesc]*bd[m];
      }
    char chn = 'N';
    double alpha = 1.0, beta = 0.0;
    int inc1 = 1;
    DGEMV(&chn, &N, &Mdesc, &alpha, bdd, &N, cb, &inc1, &beta, fij, &inc1);
    DGEMV(&chn, &N, &nClusters, &alpha, pdd, &N, cp, &inc1, &alpha, fij, &inc1);
  }
  else { // single-environment descriptors
    for (int m=0; m<Mdesc; m++)
      e += coeff1[1+m]*bd[m];

    char chn = 'N';
    double alpha = 1.0, beta = 0.0;
    int inc1 = 1;
    DGEMV(&chn, &N, &Mdesc, &alpha, bdd, &N, &coeff1[1], &inc1, &beta, fij, &inc1);
  }

  return e;
}

double EAPOD::energyforce(double *force, double *x, int *atomtype, int *alist,
          int *jlist, int *pairnumsum, int natom, double *virial)
{
  double etot = 0.0;
  memset(force, 0, 3*natom * sizeof(*force));
  if (virial) memset(virial, 0, 9 * sizeof(*virial));

  for (int i=0; i<natom; i++) {
    int Nj = pairnumsum[i+1] - pairnumsum[i]; // # neighbors around atom i

    if (Nj==0) {
      etot += coeff[nCoeffPerElement*(atomtype[i]-1)];
    }
    else
    {
      // reallocate temporary memory
      if (Nj>Njmax) {
        Njmax = Nj;
        free_temp_memory();
        allocate_temp_memory(Njmax);
      }

      double *rij = &tmpmem[0];    // 3*Nj
      double *fij = &tmpmem[3*Nj]; // 3*Nj
      int *ai = &tmpint[0];        // Nj
      int *aj = &tmpint[Nj];       // Nj
      int *ti = &tmpint[2*Nj];     // Nj
      int *tj = &tmpint[3*Nj];     // Nj

      myneighbors(rij, x, ai, aj, ti, tj, jlist, pairnumsum, atomtype, alist, i);

      etot += peratomenergyforce(fij, rij, &tmpmem[6*Nj], ti, tj, Nj);

      tallyforce(force, fij, ai, aj, Nj);

      // virial W_ab = -sum_n rij_a * fij_b, same convention as pair_pod.cpp
      if (virial) {
        for (int n=0; n<Nj; n++)
          for (int a=0; a<3; a++)
            for (int b=0; b<3; b++)
              virial[3*a + b] -= rij[a + 3*n]*fij[b + 3*n];
      }
    }
  }

  return etot;
}

void EAPOD::base_descriptors(double *basedesc, double *x,
        int *atomtype, int *alist, int *jlist, int *pairnumsum, int natom)
{
  memset(basedesc, 0, natom*Mdesc * sizeof(*basedesc));

  for (int i=0; i<natom; i++) {
    int Nj = pairnumsum[i+1] - pairnumsum[i]; // # neighbors around atom i

    if (Nj>0) {
      // reallocate temporary memory
      if (Nj>Njmax) {
        Njmax = Nj;
        free_temp_memory();
        allocate_temp_memory(Njmax);
        if (comm->me == 0) utils::logmesg(lmp, "reallocate temporary memory with Njmax = {:d} ...\n", Njmax);
      }

      double *rij = &tmpmem[0]; // 3*Nj
      int *ai = &tmpint[0];     // Nj
      int *aj = &tmpint[Nj];   // Nj
      int *ti = &tmpint[2*Nj]; // Nj
      int *tj = &tmpint[3*Nj]; // Nj

      myneighbors(rij, x, ai, aj, ti, tj, jlist, pairnumsum, atomtype, alist, i);

      // many-body descriptors
      peratombase_descriptors(bd, bdd, rij, &tmpmem[3*Nj], ti, tj, Nj);

      for (int m=0; m<Mdesc; m++) {
        basedesc[i + natom*m] = bd[m];
      }

    }
  }
}

void EAPOD::descriptors(double *gd, double *gdd, double *basedesc, double *x,
        int *atomtype, int *alist, int *jlist, int *pairnumsum, int natom, double *gdv)
{
  memset(gd, 0, nd * sizeof(*gd));
  memset(gdd, 0, 3*natom*nd * sizeof(*gdd));
  if (gdv) memset(gdv, 0, 9*nd * sizeof(*gdv));
  memset(basedesc, 0, natom*Mdesc * sizeof(*basedesc));

  for (int i=0; i<natom; i++) {
    int Nj = pairnumsum[i+1] - pairnumsum[i]; // # neighbors around atom i

    // one-body descriptor
    if (nd1>0) gd[nCoeffPerElement*(atomtype[i]-1)] += 1.0;

    if (Nj>0) {
      // reallocate temporary memory
      if (Nj>Njmax) {
        Njmax = Nj;
        free_temp_memory();
        allocate_temp_memory(Njmax);
        if (comm->me == 0) utils::logmesg(lmp, "reallocate temporary memory with Njmax = {:d} ...\n", Njmax);
      }

      double *rij = &tmpmem[0]; // 3*Nj
      int *ai = &tmpint[0];     // Nj
      int *aj = &tmpint[Nj];   // Nj
      int *ti = &tmpint[2*Nj]; // Nj
      int *tj = &tmpint[3*Nj]; // Nj

      myneighbors(rij, x, ai, aj, ti, tj, jlist, pairnumsum, atomtype, alist, i);

      peratombase_descriptors(bd, bdd, rij, &tmpmem[3*Nj], ti, tj, Nj);

      for (int m=0; m<Mdesc; m++) {
        basedesc[i + natom*m] = bd[m];
        int k = nCoeffPerElement*ti[0] + nl1 + m; // increment by nl1 because of the one-body descriptor
        gd[k] += bd[m];
        for (int n=0; n<Nj; n++) {
          int im = 3*ai[n] + 3*natom*k;
          int jm = 3*aj[n] + 3*natom*k;
          int nm = 3*n + 3*Nj*m;
          gdd[0 + im] += bdd[0 + nm];
          gdd[1 + im] += bdd[1 + nm];
          gdd[2 + im] += bdd[2 + nm];
          gdd[0 + jm] -= bdd[0 + nm];
          gdd[1 + jm] -= bdd[1 + nm];
          gdd[2 + jm] -= bdd[2 + nm];
        }
        // virial descriptors: gdv_ab += -rij_a * bdd_b
        if (gdv) {
          for (int n=0; n<Nj; n++)
            for (int a=0; a<3; a++)
              for (int b=0; b<3; b++)
                gdv[3*a + b + 9*k] -= rij[a + 3*n]*bdd[b + 3*n + 3*Nj*m];
        }
      }

    }
  }
}

void EAPOD::descriptors(double *gd, double *gdd, double *basedesc, double *probdesc, double *x,
        int *atomtype, int *alist, int *jlist, int *pairnumsum, int natom, double *gdv)
{
  memset(gd, 0, nCoeffAll * sizeof(*gd));
  memset(gdd, 0, 3*natom*nCoeffAll * sizeof(*gdd));
  if (gdv) memset(gdv, 0, 9*nCoeffAll * sizeof(*gdv));
  memset(basedesc, 0, natom*Mdesc * sizeof(*basedesc));
  memset(probdesc, 0, natom*nClusters * sizeof(*probdesc));
  std::vector<double> xij;

  for (int i=0; i<natom; i++) {
    int Nj = pairnumsum[i+1] - pairnumsum[i]; // # neighbors around atom i

    // one-body descriptor
    if (nd1>0) gd[nCoeffPerElement*(atomtype[i]-1)] += 1.0;

    if (Nj>0) {
      // reallocate temporary memory
      if (Nj>Njmax) {
        Njmax = Nj;
        free_temp_memory();
        allocate_temp_memory(Njmax);
        if (comm->me == 0) utils::logmesg(lmp, "reallocate temporary memory with Njmax = {:d} ...\n", Njmax);
      }

      double *rij = &tmpmem[0]; // 3*Nj
      int *ai = &tmpint[0];     // Nj
      int *aj = &tmpint[Nj];   // Nj
      int *ti = &tmpint[2*Nj]; // Nj
      int *tj = &tmpint[3*Nj]; // Nj

      myneighbors(rij, x, ai, aj, ti, tj, jlist, pairnumsum, atomtype, alist, i);

      // many-body descriptors
      peratombase_descriptors(bd, bdd, rij, &tmpmem[3*Nj], ti, tj, Nj);

      // the environment descriptors below use tmpmem as scratch and overwrite rij
      if (gdv) xij.assign(rij, rij + 3*Nj);

      // calculate multi-environment descriptors and their derivatives with respect to atom coordinates
      if (localeapod) peratomlocalenvironment_descriptors(pd, pdd, bd, bdd, tmpmem, ti[0], Nj);
      else            peratomenvironment_descriptors(pd, pdd, bd, bdd, tmpmem, ti[0], Nj);

      for (int j = 0; j < nClusters; j++) {
        probdesc[i + natom*j] = pd[j];
        if (pd[j] == 0) continue;  // skip for moe-ea-pod
        for (int m=0; m<Mdesc; m++) {
          basedesc[i + natom*m] = bd[m];
          int k = nCoeffPerElement*ti[0] + nl1 + m + j*Mdesc; // increment by nl1 because of the one-body descriptor
          gd[k] += pd[j]*bd[m];
          for (int n=0; n<Nj; n++) {
            int im = 3*ai[n] + 3*natom*k;
            int jm = 3*aj[n] + 3*natom*k;
            int nm = 3*n + 3*Nj*m;
            int nj = 3*n + 3*Nj*j;
            gdd[0 + im] += bdd[0 + nm]*pd[j] + bd[m]*pdd[0 + nj];
            gdd[1 + im] += bdd[1 + nm]*pd[j] + bd[m]*pdd[1 + nj];
            gdd[2 + im] += bdd[2 + nm]*pd[j] + bd[m]*pdd[2 + nj];
            gdd[0 + jm] -= bdd[0 + nm]*pd[j] + bd[m]*pdd[0 + nj];
            gdd[1 + jm] -= bdd[1 + nm]*pd[j] + bd[m]*pdd[1 + nj];
            gdd[2 + jm] -= bdd[2 + nm]*pd[j] + bd[m]*pdd[2 + nj];
          }
          // virial descriptors: gdv_ab += -rij_a * d(pd*bd)_b
          if (gdv) {
            for (int n=0; n<Nj; n++) {
              int nm = 3*n + 3*Nj*m;
              int nj = 3*n + 3*Nj*j;
              for (int b=0; b<3; b++) {
                double dpb = bdd[b + nm]*pd[j] + bd[m]*pdd[b + nj];
                for (int a=0; a<3; a++)
                  gdv[3*a + b + 9*k] -= xij[a + 3*n]*dpb;
              }
            }
          }
        }
      }

    }
  }
}

void EAPOD::crossdesc(double *d12, double *d1, double *d2, int *ind1, int *ind2, int n12)
{
  for (int i = 0; i<n12; i++)
    d12[i] = d1[ind1[i]]*d2[ind2[i]];
}

void EAPOD::crossdescderiv(double *dd12, double *d1, double *d2, double *dd1, double *dd2,
        int *ind1, int *ind2, int n12, int N)
{
  for (int i = 0; i<n12; i++)
    for (int n=0; n<N; n++)
      dd12[n + N*i] = d1[ind1[i]]*dd2[n + N*ind2[i]] + dd1[n + N*ind1[i]]*d2[ind2[i]];
}

void EAPOD::crossdesc_reduction(double *cb1, double *cb2, double *c12, double *d1,
        double *d2, int *ind1, int *ind2, int n12)
{
  for (int m = 0; m < n12; m++) {
    int k1 = ind1[m]; // dd1
    int k2 = ind2[m]; // dd2
    double c = c12[m];
    cb1[k1] += c * d2[k2];
    cb2[k2] += c * d1[k1];
  }
}

void EAPOD::myneighbors(double *rij, double *x, int *ai, int *aj, int *ti, int *tj,
        int *jlist, int *pairnumsum, int *atomtype, int *alist, int i)
{
  int itype = atomtype[i] - 1;
  int start = pairnumsum[i];
  int m = pairnumsum[i+1] - start; // number of neighbors around i
  for (int l=0; l<m ; l++) {   // loop over each atom around atom i
    int j = jlist[l + start];  // atom j
    ai[l]        = i;
    aj[l]        = alist[j];
    ti[l]        = itype;
    tj[l]        = atomtype[alist[j]] - 1;
    rij[0 + 3*l]   = x[0 + 3*j] -  x[0 + 3*i];
    rij[1 + 3*l]   = x[1 + 3*j] -  x[1 + 3*i];
    rij[2 + 3*l]   = x[2 + 3*j] -  x[2 + 3*i];
  }
}

void EAPOD::fourbodydesc(double *d4, double *sumU)
{
  const int Me = nelements * (nelements + 1) * (nelements + 2) / 6;
  memset(d4, 0, nabf4_active * nrbf4 * Me * sizeof(*d4));

  for (int m = 0; m < nrbf4; m++) {
    int idxU = nelements * K3 * m;
    for (int a = 0; a < nabf4_active; a++) {
      int p  = p4_active[a];
      int n1 = pa4[p];
      int n2 = pa4[p + 1];
      int nn = n2 - n1;

      for (int q = 0; q < nn; q++) {
        int iq = n1 + q;
        int c  = pc4[iq];
        int j1 = pb4[iq];
        int j2 = pb4[iq + Q4];
        int j3 = pb4[iq + 2 * Q4];

        int k = 0;
        for (int i1 = 0; i1 < nelements; i1++) {
          double c1 = sumU[idxU + i1 + nelements * j1];
          for (int i2 = i1; i2 < nelements; i2++) {
            double c2  = sumU[idxU + i2 + nelements * j2];
            double t12 = c * c1 * c2;
            for (int i3 = i2; i3 < nelements; i3++) {
              double c3 = sumU[idxU + i3 + nelements * j3];
              int kk = a + nabf4_active * m + nabf4_active * nrbf4 * k;
              d4[kk] += t12 * c3;
              k += 1;
            }
          }
        }
      }
    }
  }
}

void EAPOD::fourbodydescderiv(double *d4, double *dd4, double *sumU,
                              double *Ux, double *Uy, double *Uz, int *tj, int N)
{
  const int Me = nelements * (nelements + 1) * (nelements + 2) / 6;
  memset(d4, 0, nabf4_active * nrbf4 * Me * sizeof(*d4));
  memset(dd4, 0, 3 * N * nabf4_active * nrbf4 * Me * sizeof(*dd4));

  if (nelements == 1) {
    for (int m = 0; m < nrbf4; m++) {
      for (int a = 0; a < nabf4_active; a++) {
        int p  = p4_active[a];
        int n1 = pa4[p];
        int n2 = pa4[p + 1];
        int nn = n2 - n1;

        for (int q = 0; q < nn; q++) {
          int iq = n1 + q;
          int c  = pc4[iq];
          int j1 = pb4[iq];
          int j2 = pb4[iq + Q4];
          int j3 = pb4[iq + 2 * Q4];

          double c1  = c * sumU[j1 + K4 * m];
          double c2  = c * sumU[j2 + K4 * m];
          double t12 = c1 * sumU[j2 + K4 * m];
          double c3  = sumU[j3 + K4 * m];
          double t13 = c1 * c3;
          double t23 = c2 * c3;

          int kk = a + nabf4_active * m;
          int ii = 3 * N * (a + nabf4_active * m);
          d4[kk] += t12 * c3;

          for (int j = 0; j < N; j++) {
            int jj = j + N * j3 + N * K4 * m;
            dd4[0 + 3 * j + ii] += t12 * Ux[jj];
            dd4[1 + 3 * j + ii] += t12 * Uy[jj];
            dd4[2 + 3 * j + ii] += t12 * Uz[jj];

            jj = j + N * j2 + N * K4 * m;
            dd4[0 + 3 * j + ii] += t13 * Ux[jj];
            dd4[1 + 3 * j + ii] += t13 * Uy[jj];
            dd4[2 + 3 * j + ii] += t13 * Uz[jj];

            jj = j + N * j1 + N * K4 * m;
            dd4[0 + 3 * j + ii] += t23 * Ux[jj];
            dd4[1 + 3 * j + ii] += t23 * Uy[jj];
            dd4[2 + 3 * j + ii] += t23 * Uz[jj];
          }
        }
      }
    }
  } else {
    for (int m = 0; m < nrbf4; m++) {
      for (int a = 0; a < nabf4_active; a++) {
        int p  = p4_active[a];
        int n1 = pa4[p];
        int n2 = pa4[p + 1];
        int nn = n2 - n1;

        for (int q = 0; q < nn; q++) {
          int iq = n1 + q;
          int c  = pc4[iq];
          int j1 = pb4[iq];
          int j2 = pb4[iq + Q4];
          int j3 = pb4[iq + 2 * Q4];

          int k = 0;
          for (int i1 = 0; i1 < nelements; i1++) {
            double c1 = c * sumU[i1 + nelements * j1 + nelements * K4 * m];
            for (int i2 = i1; i2 < nelements; i2++) {
              double c2  = c * sumU[i2 + nelements * j2 + nelements * K4 * m];
              double t12 = c1 * sumU[i2 + nelements * j2 + nelements * K4 * m];
              for (int i3 = i2; i3 < nelements; i3++) {
                double c3  = sumU[i3 + nelements * j3 + nelements * K4 * m];
                double t13 = c1 * c3;
                double t23 = c2 * c3;

                int kk = a + nabf4_active * m + nabf4_active * nrbf4 * k;
                int ii = 3 * N * (a + nabf4_active * m + nabf4_active * nrbf4 * k);
                d4[kk] += t12 * c3;

                for (int j = 0; j < N; j++) {
                  int jtype = tj[j];
                  if (jtype == i3) {
                    int jj = j + N * j3 + N * K4 * m;
                    dd4[0 + 3 * j + ii] += t12 * Ux[jj];
                    dd4[1 + 3 * j + ii] += t12 * Uy[jj];
                    dd4[2 + 3 * j + ii] += t12 * Uz[jj];
                  }
                  if (jtype == i2) {
                    int jj = j + N * j2 + N * K4 * m;
                    dd4[0 + 3 * j + ii] += t13 * Ux[jj];
                    dd4[1 + 3 * j + ii] += t13 * Uy[jj];
                    dd4[2 + 3 * j + ii] += t13 * Uz[jj];
                  }
                  if (jtype == i1) {
                    int jj = j + N * j1 + N * K4 * m;
                    dd4[0 + 3 * j + ii] += t23 * Ux[jj];
                    dd4[1 + 3 * j + ii] += t23 * Uy[jj];
                    dd4[2 + 3 * j + ii] += t23 * Uz[jj];
                  }
                }
                k++;
              }
            }
          }
        }
      }
    }
  }
}

void EAPOD::threebodydesc(double *d3, double *sumU, int Ne)
{
  const int nAB  = nabf3_active * nrbf3;
  const int NeK3 = Ne * K3;

  if (Ne == 1) {
    for (int m = 0, mK3 = 0, mAB = 0; m < nrbf3; ++m, mK3 += K3, mAB += nabf3_active) {
      for (int a = 0; a < nabf3_active; ++a) {
        int p  = p3_active[a];
        int n1 = pn3[p];
        int n2 = pn3[p + 1];

        double acc = 0.0;
        int suIdx = mK3 + n1;
        for (int q = n1; q < n2; ++q, ++suIdx) {
          double u = sumU[suIdx];
          acc += pc3[q] * u * u;
        }
        d3[mAB + a] = acc;
      }
    }
  } else {
    for (int m = 0, mSu = 0, mAB = 0; m < nrbf3; ++m, mSu += NeK3, mAB += nabf3_active) {
      for (int a = 0; a < nabf3_active; ++a) {
        int p  = p3_active[a];
        int n1 = pn3[p];
        int n2 = pn3[p + 1];
        int d3base = mAB + a;

        int ep = 0;
        for (int i1 = 0; i1 < Ne; ++i1) {
          for (int i2 = i1; i2 < Ne; ++i2, ++ep) {
            double acc = 0.0;
            int suBase = mSu + Ne * n1;
            for (int q = n1; q < n2; ++q, suBase += Ne) {
              acc += pc3[q] * sumU[suBase + i1] * sumU[suBase + i2];
            }
            d3[d3base + nAB * ep] = acc;
          }
        }
      }
    }
  }
}

void EAPOD::threebodydescderiv(double *dd3, double *sumU, double *Ux, double *Uy, double *Uz,
                               int *tj, int N)
{
  int Me = nelements * (nelements + 1) / 2;
  memset(dd3, 0, 3 * N * nabf3_active * nrbf3 * Me * sizeof(*dd3));

  if (nelements == 1) {
    for (int m = 0; m < nrbf3; m++) {
      for (int a = 0; a < nabf3_active; a++) {
        int p  = p3_active[a];
        int n1 = pn3[p];
        int n2 = pn3[p + 1];
        int nn = n2 - n1;

        for (int q = 0; q < nn; q++) {
          int qq = n1 + q;
          double t1 = pc3[qq] * sumU[qq + K3 * m];
          for (int j = 0; j < N; j++) {
            double f  = 2.0 * t1;
            int ii = 3 * j + 3 * N * (a + nabf3_active * m);
            int jj = j + N * qq + N * K3 * m;
            dd3[0 + ii] += f * Ux[jj];
            dd3[1 + ii] += f * Uy[jj];
            dd3[2 + ii] += f * Uz[jj];
          }
        }
      }
    }
  } else {
    for (int m = 0; m < nrbf3; m++) {
      for (int a = 0; a < nabf3_active; a++) {
        int p  = p3_active[a];
        int n1 = pn3[p];
        int n2 = pn3[p + 1];
        int nn = n2 - n1;

        for (int q = 0; q < nn; q++) {
          int qq = n1 + q;
          for (int i1 = 0; i1 < nelements; i1++) {
            double t1 = pc3[qq] * sumU[i1 + nelements * qq + nelements * K3 * m];
            for (int j = 0; j < N; j++) {
              int i2 = tj[j];
              int k  = elemindex[i1][i2];
              double f = (i1 == i2) ? (2.0 * t1) : t1;
              int ii = 3 * j + 3 * N * (a + nabf3_active * m + nabf3_active * nrbf3 * k);
              int jj = j + N * qq + N * K3 * m;
              dd3[0 + ii] += f * Ux[jj];
              dd3[1 + ii] += f * Uy[jj];
              dd3[2 + ii] += f * Uz[jj];
            }
          }
        }
      }
    }
  }
}

void EAPOD::twobodydesc(double *d2, double *rbf2, int *tj, int N, int Ne)
{
  if (Ne == 1) {
    for (int m = 0, mN = 0; m < nrbf2; ++m, mN += N) {
      double sum = 0.0;
      for (int n = 0, i2 = mN; n < N; ++n, ++i2)
        sum += rbf2[i2];
      d2[m] = sum;
    }
  } else {
    memset(d2, 0, nl2 * sizeof(*d2));
    for (int n = 0; n < N; ++n) {
      int d2idx = nrbf2 * tj[n];
      int i2 = n;
      for (int m = 0; m < nrbf2; ++m, ++d2idx, i2 += N)
        d2[d2idx] += rbf2[i2];
    }
  }
}

void EAPOD::twobodydescderiv(double *d2, double *dd2, double *rbf2, double *drbf2, double *rij, int *tj, int N)
{
  memset(d2, 0, nl2 * sizeof(*d2));
  memset(dd2, 0, 3*N*nl2 * sizeof(*dd2));

  // Calculate the two-body descriptors and their derivatives
  for (int m=0; m<nrbf2; m++) {
    for (int n=0; n<N; n++) {
      int i2 = n + N*m;
      int i1 = n + N*m + N*nrbf2*tj[n];
      double drbfi2 = drbf2[i2];
      d2[m + nrbf2*tj[n]] += rbf2[i2];
      dd2[0 + 3*i1] += drbfi2 * rij[0 + 3*n];
      dd2[1 + 3*i1] += drbfi2 * rij[1 + 3*n];
      dd2[2 + 3*i1] += drbfi2 * rij[2 + 3*n];
    }
  }
}

void EAPOD::twobodydesc_bspline(double *d2, double *rbf2, int *base, int *tj, int N)
{
  memset(d2, 0, nl2 * sizeof(*d2));

  for (int n = 0; n < N; ++n) {
    const int d2idx = base[n] + nrbf2*tj[n];
    for (int s = 0; s < 4; ++s)
      d2[d2idx + s] += rbf2[n + N*s];
  }
}

void EAPOD::twobodydescderiv_bspline(double *d2, double *dd2, double *rbf2, double *drbf2, double *rij,
                                     int *base, int *tj, int N)
{
  memset(d2, 0, nl2 * sizeof(*d2));
  memset(dd2, 0, 3*N*nl2 * sizeof(*dd2));

  for (int n = 0; n < N; ++n) {
    const int m0 = base[n];
    const double xij = rij[0 + 3*n];
    const double yij = rij[1 + 3*n];
    const double zij = rij[2 + 3*n];
    for (int s = 0; s < 4; ++s) {
      const int m = m0 + s;
      const int i2 = n + N*s;
      const int i1 = n + N*m + N*nrbf2*tj[n];
      const double drbfi2 = drbf2[i2];
      d2[m + nrbf2*tj[n]] += rbf2[i2];
      dd2[0 + 3*i1] += drbfi2 * xij;
      dd2[1 + 3*i1] += drbfi2 * yij;
      dd2[2 + 3*i1] += drbfi2 * zij;
    }
  }
}

void EAPOD::init_bessel_const()
{
  bessel_const_storage.resize(nelements * nelements * nbesselpars);
  for (int it = 0; it < nelements; ++it) {
    for (int jt = 0; jt < nelements; ++jt) {
      double invrmax = invrdiff[it][jt];
      BesselConst *bc = &bessel_const_storage[(it*nelements + jt) * nbesselpars];
      for (int j = 0; j < nbesselpars; ++j) {
        double alpha = besselparams[j];
        double inv_t1 = MY_PI / expm1(-alpha);
        bc[j].neg_alpha = -alpha;
        bc[j].pi_inv_t1 = inv_t1;
        bc[j].dx_factor = -alpha * invrmax * inv_t1;
      }
    }
  }
}

inline void EAPOD::cutoff_exp(double r, double invrmax, double e_v,
                                  double &fcut, double &dfcut)
{
  double y  = r * invrmax;
  double y2 = y * y;
  double y3 = y * y2 - 1.0;
  double y4 = y3 * y3 + 1e-6;
  double y5 = sqrt(y4);
  fcut  = e_v * exp(-1.0 / y5);
  dfcut = fcut * 3.0 * invrmax * y2 * y3 / (y4 * y5);
}

inline void EAPOD::cutoff_hat(double r, double invrmax,
                                  double &fcut, double &dfcut)
{
  constexpr int p = 2;
  constexpr int q = 4;
  constexpr double TWO_PQ = -2.0 * p * q;

  double y = r * invrmax;

  double y2      = y * y;
  double y2_pm1  = powint(y2, p - 1);
  double u       = y2_pm1 * y2;
  double omu     = 1.0 - u;
  double omu_qm1 = powint(omu, q - 1);

  fcut  = omu_qm1 * omu;
  dfcut = TWO_PQ * invrmax * y * y2_pm1 * omu_qm1;
}

/**
 * @brief Calculates the radial basis functions and their derivatives.
 *
 * @param rbf           Pointer to the array of radial basis functions.
 * @param drbf          Pointer to the array of derivatives of radial basis functions with respect to r.
 * @param rij           Pointer to the relative positions of neighboring atoms and atom i.
 * @param rin           Minimum distance for radial basis functions.
 * @param rmax          Maximum distance for radial basis functions.
 * @param besseldegree  Degree of Bessel functions.
 * @param inversedegree Degree of inverse distance functions.
 * @param nbesselpars   Number of Bessel function parameters.
 * @param N             Number of neighboring atoms.
 */
void EAPOD::radialbasis(double *rbf, double *drbf, double *rij, double **rin, double **invrdiff,
                        int *ti, int *tj,
                        int besseldegree, int inversedegree, int nbesselpars, int N)
{
  const int itype = ti[0];

  for (int n = 0; n < N; n++) {
    int jtype = tj[n];
    const BesselConst *bc = bessel_const(itype, jtype);

    double xij = rij[3*n    ];
    double yij = rij[3*n + 1];
    double zij = rij[3*n + 2];
    double dij    = sqrt(xij*xij + yij*yij + zij*zij);
    double invdij = 1.0 / dij;

    double invrmax = invrdiff[itype][jtype];
    double r       = dij - rin[itype][jtype];
    double invr    = 1.0 / r;
    double y       = r * invrmax;

    // cutoff choice
    double fcut, dfcut;
    cutoff_exp(r, invrmax, e_v, fcut, dfcut);
    //cutoff_hat(r, invrmax, fcut, dfcut);

    // shared Bessel atom-constants
    double f1   = fcut * invr;
    double g1   = (dfcut - f1) * invr;
    double bfac = sqrt(2.0 * invrmax);
    double bf1  = bfac * f1;
    double bg1  = bfac * g1;

    int nij = n;

    // Bessel rbf
    for (int j = 0; j < nbesselpars; ++j) {
      double mt2   = expm1(bc[j].neg_alpha * y);
      double xpi   = mt2 * bc[j].pi_inv_t1;
      double ix    = xpi;
      double pi_dx = bc[j].dx_factor * (1.0 + mt2);
      double Kf1dx = bf1 * pi_dx;

      for (int i = 1; i <= besseldegree; ++i) {
        double cosax = cos(ix);
        double inv_i = 1.0 / (double)i;
        double isinax = inv_i * sin(ix);

        double drbfdr = bg1 * isinax + Kf1dx * cosax;

        rbf [nij] = bf1 * isinax;
        drbf[nij] = drbfdr * invdij; // R'/r
        ix += xpi;
        nij += N;
      }
    }

    // Inverse-poly rbf
    double fcut_invd = fcut * invdij;
    double dterm = dfcut;

    double inva  = 1.0;
    for (int i = 1; i <= inversedegree; ++i) {
      dterm -= fcut_invd;
      inva  *= invdij;
      rbf [nij] = fcut * inva;
      drbf[nij] = dterm * inva * invdij;  // R'/r
      nij += N;
    }
  }
}

// Orthogonalize rbf with Phi (eigenvectors)
// Apply Phi transformation for each atom pair
// rbf = Phi * rbft
void EAPOD::radialPhi(double *rbf, double *drbf,
                      double *rbft, double *drbft,
                      int *ti, int *tj, int N)
{
  const int ns2 = ns*ns;
  const int itypene = ti[0]*nelements;
  for (int n=0; n<N; n++) {
    int nsij = (tj[n] + itypene)*ns2;
    for (int k=0; k<nrbfmax; k++) {
      double sum_rbf = 0.0;
      double sum_drbf = 0.0;

      for (int j=0; j<ns; j++) {
        double Phis = Phi[j + k*ns + nsij];
        sum_rbf  += Phis * rbft[n + N*j];
        sum_drbf += Phis * drbft[n + N*j];
      }

      int nij = n + N * k;
      rbf[nij] = sum_rbf;
      drbf[nij] = sum_drbf;
    }
  }
}

void EAPOD::init_bspline_radialbasis()
{
  const int ne = nelements;
  bs_ileft = bs_left_open ? 0 : 3;
  bs_nb = nrbf2 + bs_ileft;

  memory->create(bs_r0,   ne*ne, "bs_r0");
  memory->create(bs_invh, ne*ne, "bs_invh");
  for (int it = 0; it < ne; ++it)
    for (int jt = 0; jt < ne; ++jt) {
      const int p = it*ne + jt;
      bs_r0[p]   = rin[it][jt];
      bs_invh[p] = ((double) bs_nb) * invrdiff[it][jt];
    }
}

inline void EAPOD::bspline4(double t, double dscale, double *B, double *dB)
{
  constexpr double S = 1.0/6.0;
  const double t2 = t*t;
  const double a = 1.0 - t;
  const double a2 = a*a;
  const double t3 = 3.0*t;
  const double hd = 0.5*dscale;

  B[0] = S*a2*a;
  B[1] = 4.0*S + 0.5*t2*(t - 2.0);
  B[2] = S + 0.5*t*(1.0 + t*a);
  B[3] = S*t2*t;

  dB[0] = -a2*hd;
  dB[1] = t*(t3 - 4.0)*hd;
  dB[2] = (1.0 + t*(2.0 - t3))*hd;
  dB[3] = t2*hd;
}

void EAPOD::radialbasis_bspline(double *rbf2, double *drbf2, double *rij,
                                int *base, int *ti, int *tj, int N)
{
  const int nbm1 = bs_nb - 1;  // largest admissible bin index
  const int gmax = nrbf2 - 4;  // largest admissible base index

  // rows of the per-pair grid parameters for the (fixed) type of atom i
  const double *r0row = &bs_r0[ti[0]*nelements];
  const double *invhrow = &bs_invh[ti[0]*nelements];

  // zero padding on both sides absorbs the out-of-range slots at the grid ends
  double Bpad[10] = {0.0}, dBpad[10] = {0.0};
  double *const B = &Bpad[3];
  double *const dB = &dBpad[3];

  for (int n = 0; n < N; ++n) {
    const int jt = tj[n];
    const double x = rij[3*n], y = rij[3*n+1], z = rij[3*n+2];
    const double dij = sqrt(x*x + y*y + z*z);
    const double invh = invhrow[jt];

    double tg = (dij - r0row[jt])*invh;

    // for r <= r_in the basis is extended as a constant, so forces vanish
    // fold that into the derivative scale instead of zeroing dB afterwards
    const bool   inside = (tg >= 0.0);
    const double dscale = inside ? invh/dij : 0.0;
    if (!inside) tg = 0.0;

    int b = (int) tg;
    if (b > nbm1) b = nbm1;
    bspline4(tg - (double) b, dscale, B, dB);

    const int g0 = b - bs_ileft;
    int gb = g0;
    if (gb < 0) gb = 0;
    else if (gb > gmax) gb = gmax;
    base[n] = gb;

    const int sh = gb - g0;         // 0 in the interior
    for (int s = 0; s < 4; ++s) {
      rbf2 [n + N*s] = B[sh + s];
      drbf2[n + N*s] = dB[sh + s];  // R'(r)/r
    }
  }
}

/* ----------------------------------------------------------------------
   Precompute C2 cubic-spline tables of the (Phi-orthogonalized)
   radial basis f_k(r) for every element pair.

   This builds a *clamped cubic spline* per (pair,k):
     - interpolates f_k at all nodes
     - enforces endpoint slopes from analytic df/dr (drbf)
     - is C2 across all interior knots
------------------------------------------------------------------------- */
void EAPOD::init_hermite_radialbasis()
{
  if (nhermite_grid < 4) nhermite_grid = 4;

  const int ne = nelements;
  const int Ng = nhermite_grid;   // nodes
  const int nb = Ng - 1;         // bins
  nhermite_bins = nb;

  memory->create(hermite_r0,    ne*ne,                   "hermite_r0");
  memory->create(hermite_invdr, ne*ne,                   "hermite_invdr");
  memory->create(rbf_hermite_coeffs, ne*ne*nb*nrbfmax*4, "rbf_hermite_coeffs");

  // scratch buffers for basis sampling
  double *rij, *rbft, *drbft;
  double *rbf, *drbf;
  int *tit, *tjt;
  memory->create(rij,   3*Ng,       "spl:rij");
  memory->create(rbft,  Ng*ns,      "spl:rbft");
  memory->create(drbft, Ng*ns,      "spl:drbft");
  memory->create(rbf,   Ng*nrbfmax, "spl:rbf");
  memory->create(drbf,  Ng*nrbfmax, "spl:drbf");
  memory->create(tit,   1,          "spl:tit");
  memory->create(tjt,   Ng,         "spl:tjt");

  // scratch for tridiagonal solve (size Ng), reused for each k
  double *y, *M, *dl, *dd, *du, *rhs;
  memory->create(y,   Ng, "spl:y");
  memory->create(M,   Ng, "spl:M");
  memory->create(dl,  Ng, "spl:dl");
  memory->create(dd,  Ng, "spl:dd");
  memory->create(du,  Ng, "spl:du");
  memory->create(rhs, Ng, "spl:rhs");

  for (int it = 0; it < ne; ++it) {
    for (int jt = 0; jt < ne; ++jt) {
      const int pair = it*ne + jt;

      // grid spans [rin+eps, rcut]
      const double r0    = rin[it][jt] + 1e-6;
      const double r1    = rcut[it][jt];
      const double dr    = (r1 - r0) / nb;
      const double invdr = 1.0 / dr;
      const double dr2   = dr * dr;

      hermite_r0[pair]    = r0;
      hermite_invdr[pair] = invdr;

      tit[0] = it;
      for (int i = 0; i < Ng; ++i) {
        const double r = r0 + i*dr;
        rij[3*i+0] = r;
        rij[3*i+1] = 0.0;
        rij[3*i+2] = 0.0;
        tjt[i] = jt;
      }

      // sample analytical rbf and df/dr at nodes
      radialbasis(rbft, drbft, rij, rin, invrdiff,
                  tit, tjt, besseldegree, inversedegree, nbesselpars, Ng);
      radialPhi(rbf, drbf, rbft, drbft, tit, tjt, Ng);

      // Build one clamped C2 cubic spline per basis channel k
      for (int k = 0; k < nrbfmax; ++k) {
        // y[i] = f(r_i)
        for (int i = 0; i < Ng; ++i) y[i] = rbf[i + Ng*k];

        // endpoint slopes m0,mN are df/dr from drbf
        const double m0 = drbf[0  + Ng*k];
        const double mN = drbf[nb + Ng*k];

        // Tridiagonal system for node second derivatives M[i] = f''(r_i)
        // Uniform-grid clamped cubic spline:
        dl[0] = 0.0; dd[0] = 2.0; du[0] = 1.0;
        rhs[0] = (6.0*invdr) * ((y[1] - y[0])*invdr - m0);

        for (int i = 1; i < nb; ++i) {
          dl[i] = 1.0; dd[i] = 4.0; du[i] = 1.0;
          rhs[i] = (6.0/dr2) * (y[i+1] - 2.0*y[i] + y[i-1]);
        }

        dl[nb] = 1.0; dd[nb] = 2.0; du[nb] = 0.0;
        rhs[nb] = (6.0*invdr) * (mN - (y[nb] - y[nb - 1])*invdr);

        // Thomas algorithm
        for (int i = 1; i < Ng; ++i) {
          const double w = dl[i] / dd[i - 1];
          dd[i]  -= w * du[i - 1];
          rhs[i] -= w * rhs[i - 1];
        }
        M[nb] = rhs[nb] / dd[nb];
        for (int i = nb - 1; i >= 0; --i) {
          M[i] = (rhs[i] - du[i] * M[i + 1]) / dd[i];
        }

        // Convert to local-t cubic coefficients per bin:
        // f(t)=c0 + c1 t + c2 t^2 + c3 t^3, t=(r-r_i)/dr
        for (int bin = 0; bin < nb; ++bin) {
          const double f0 = y[bin];
          const double f1 = y[bin + 1];
          const double Mi = M[bin];
          const double Mj = M[bin + 1];

          double *c = &rbf_hermite_coeffs[((pair*nb + bin)*nrbfmax + k)*4];
          c[0] = f0;
          c[1] = (f1 - f0) - (dr2/6.0) * (2.0*Mi + Mj);
          c[2] = 0.5 * dr2 * Mi;
          c[3] = (dr2/6.0) * (Mj - Mi);
        }
      }
    }
  }

  memory->destroy(rij);
  memory->destroy(rbft);  memory->destroy(drbft);
  memory->destroy(rbf);   memory->destroy(drbf);
  memory->destroy(tit);   memory->destroy(tjt);

  memory->destroy(y);   memory->destroy(M);
  memory->destroy(dl);  memory->destroy(dd);
  memory->destroy(du);  memory->destroy(rhs);
}

void EAPOD::radialbasis_hermite(double *rbf, double *drbf, double *rij, int *ti, int *tj, int N)
{
  const int nb = nhermite_bins;
  const int ncs = 4*nrbfmax;
  const int itypene = ti[0]*nelements;

  for (int n = 0; n < N; ++n) {
    int pair = itypene + tj[n];

    double x = rij[3*n+0];
    double y = rij[3*n+1];
    double z = rij[3*n+2];
    double dij = sqrt(x*x + y*y + z*z);

    double r0    = hermite_r0[pair];
    double invdr = hermite_invdr[pair];
    double invdrdij = invdr/dij;

    double tg = (dij - r0)*invdr;     // global "bin coordinate"
    int b = (int) tg;
    if (b < 0) b = 0;
    else if (b > nb-1) b = nb-1;
    double t = tg - (double) b;       // local coordinate in [0,1] (clamped ends extrapolate)

    const double *cbase = &rbf_hermite_coeffs[(pair*nb + b)*ncs];

    for (int k = 0; k < nrbfmax; ++k) {
      const double *c = cbase + 4*k;
      double c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];

      double f    = c0 + t*(c1 + t*(c2 + c3*t));
      double dfdt = c1 + t*(2.0*c2 + 3.0*c3*t);

      const int idx = n + N*k;
      rbf [idx] = f;
      drbf[idx] = dfdt*invdrdij;   // = f'(r)/r
    }
  }
}

/**
 * @brief Calculates the angular basis functions and their derivatives.
 *
 * @param abf   Pointer to the angular basis functions.
 * @param abfx  Pointer to the derivative of the angular basis functions w.r.t. x.
 * @param abfy  Pointer to the derivative of the angular basis functions w.r.t. y.
 * @param abfz  Pointer to the derivative of the angular basis functions w.r.t. z.
 * @param rij   Pointer to the relative positions of neighboring atoms and atom i.
 * @param tm    Pointer to temporary array.
 * @param pq_m  Pointer to array of monomial indices for angular basis functions.
 * @param pq_d  Pointer to array of monomial vector direction for angular basis functions.
 * @param N     Number of neighboring atoms.
 * @param K     Number of angular basis functions.
 */
void EAPOD::angularbasis(double *abf, double *abfx, double *abfy, double *abfz, double *rij, double *tm,
                         int *pq_m, int *pq_d, int N, int K)
{
  // Scratch: value + x/y/z derivatives for current j
  double *tmx = &tm[K];
  double *tmy = &tm[2*K];
  double *tmz = &tm[3*K];

  tm[0] = 1.0;  tmx[0] = 0.0;  tmy[0] = 0.0;  tmz[0] = 0.0;

  for (int j = 0; j < N; ++j) {
    const double x = rij[3*j + 0];
    const double y = rij[3*j + 1];
    const double z = rij[3*j + 2];

    const double xx = x*x, yy = y*y, zz = z*z;
    const double xy = x*y, xz = x*z, yz = y*z;

    const double invdij  = 1.0 / sqrt(xx + yy + zz);
    const double u = x * invdij;
    const double v = y * invdij;
    const double w = z * invdij;

    const double invdij3 = invdij * invdij * invdij;

    const double dudx = (yy + zz) * invdij3;
    const double dvdy = (xx + zz) * invdij3;
    const double dwdz = (xx + yy) * invdij3;

    const double dudy = -xy * invdij3;
    const double dudz = -xz * invdij3;
    const double dvdz = -yz * invdij3;

    // n = 0
    int out = j;
    abf[out]  = 1.0;
    abfx[out] = 0.0;
    abfy[out] = 0.0;
    abfz[out] = 0.0;

    // n = 1..K-1
    double c, dcx, dcy, dcz;
    for (int n = 1; n < K; ++n) {
      out += N;
      const int m = pq_m[n];
      const int d = pq_d[n];

      const double t0  = tm[m];
      const double tx0 = tmx[m];
      const double ty0 = tmy[m];
      const double tz0 = tmz[m];

      if (d == 1) {
        c = u; dcx = dudx; dcy = dudy; dcz = dudz;
      } else if (d == 2) {
        c = v; dcx = dudy; dcy = dvdy; dcz = dvdz;
      } else { // d == 3
        c = w; dcx = dudz; dcy = dvdz; dcz = dwdz;
      }

      const double t  = t0 * c;
      const double tx = tx0 * c + t0 * dcx;
      const double ty = ty0 * c + t0 * dcy;
      const double tz = tz0 * c + t0 * dcz;

      tm[n]  = t;
      tmx[n] = tx;
      tmy[n] = ty;
      tmz[n] = tz;

      abf[out]  = t;
      abfx[out] = tx;
      abfy[out] = ty;
      abfz[out] = tz;
    }
  }
}

void EAPOD::radialangularsum(double *sumU, double *rbf, double *abf, int *tj,
                             int Nj, int K, int M, int Ne)
{
  if (Ne == 1) {
    for (int m = 0; m < M; ++m) {
      const double *r = &rbf[Nj*m];
      double *su = &sumU[K*m];
      for (int k = 0; k < K; ++k) {
        const double *a = &abf[Nj*k];
        double sum = 0.0;
        for (int n = 0; n < Nj; ++n)
          sum += r[n] * a[n];
        su[k] = sum;
      }
    }
  } else {
    const int NeK = Ne*K;
    memset(sumU, 0, NeK*M * sizeof(*sumU));
    for (int n = 0; n < Nj; ++n) {
      const int e = tj[n];
      const double *a = &abf[n];
      for (int m = 0; m < M; ++m) {
        const double c = rbf[n + Nj*m];
        double *su = &sumU[e + NeK*m];
        for (int k = 0; k < K; ++k) su[Ne*k] += c * a[Nj*k];
      }
    }
  }
}

/**
 * @brief Calculates the radial-angular basis functions and their derivatives.
 *
 * @param sumU  Pointer to the array to store the sum of the basis functions.
 * @param Ux    Pointer to the array to store the derivative of U with respect to x.
 * @param Uy    Pointer to the array to store the derivative of U with respect to y.
 * @param Uz    Pointer to the array to store the derivative of U with respect to z.
 * @param rbf   Pointer to the radial basis function array.
 * @param drbf  Pointer to the derivative of rbf with respect to x.
 * @param abf   Pointer to the angular basis function array.
 * @param abfx  Pointer to the derivative of abf with respect to x.
 * @param abfy  Pointer to the derivative of abf with respect to y.
 * @param abfz  Pointer to the derivative of abf with respect to z.
 * @param tm    Pointer to the temporary memory array .
 * @param atomtype  Pointer to the array of atom types.
 * @param N     Number of neighboring atoms.
 * @param K     Number of angular basis functions.
 * @param M     Number of radial basis functions.
 * @param Ne    Number of elements.
 */
void EAPOD::radialangularbasis(double *sumU, double *Ux, double *Uy, double *Uz,
                               double *rbf, double *drbf, double *rij,
                               double *abf, double *abfx, double *abfy, double *abfz,
                               double *tm, int *tj, int N, int K, int M, int Ne)
{
  const int NK  = N * K;
  const int NeK = Ne * K;

  if (Ne == 1) {
    for (int m = 0, mN = 0, mNK = 0, sumM = 0; m < M; ++m, mN += N, mNK += NK, sumM += K) {
      for (int k = 0, kN = 0, sumIdx = sumM; k < K; ++k, kN += N, ++sumIdx) {
        int ia = kN;
        int ib = mN;
        int ii = mNK + kN;
        double sum = 0.0;
        for (int n = 0; n < N; ++n, ++ia, ++ib, ++ii) {
          double c1 = rbf[ib];
          double c2 = abf[ia];
          double c3 = drbf[ib];
          Ux[ii] = abfx[ia] * c1 + c2 * c3 * rij[3*n];
          Uy[ii] = abfy[ia] * c1 + c2 * c3 * rij[3*n+1];
          Uz[ii] = abfz[ia] * c1 + c2 * c3 * rij[3*n+2];
          sum += c1 * c2;
        }
        sumU[sumIdx] = sum;
      }
    }
  } else {
    for (int m = 0, mN = 0, mNK = 0, sumM = 0; m < M; ++m, mN += N, mNK += NK, sumM += NeK) {
      for (int k = 0, kN = 0, sumBase = sumM; k < K; ++k, kN += N, sumBase += Ne) {
        // zero per-element accumulator
        for (int e = 0; e < Ne; ++e) tm[e] = 0.0;
        int ia = kN;
        int ib = mN;
        int ii = mNK + kN;
        for (int n = 0; n < N; ++n, ++ia, ++ib, ++ii) {
          double c1 = rbf[ib];
          double c2 = abf[ia];
          double c3 = drbf[ib];
          Ux[ii] = abfx[ia] * c1 + c2 * c3 * rij[3*n];
          Uy[ii] = abfy[ia] * c1 + c2 * c3 * rij[3*n+1];
          Uz[ii] = abfz[ia] * c1 + c2 * c3 * rij[3*n+2];
          tm[tj[n]] += c1 * c2;  // accumulate per element type
        }
        // contiguous writeback
        for (int e = 0; e < Ne; ++e) sumU[sumBase + e] = tm[e];
      }
    }
  }
}

/**
 * @brief Tally the force on each atom i and its neighboring atoms.
 *
 * @param force Pointer to the output array for the global force
 * @param fij Pointer to the array of forces between each pair of neighboring atoms.
 * @param ai Pointer to the array of atom indices for each pair of neighboring atoms.
 * @param aj Pointer to the array of neighboring atom indices for each pair of neighboring atoms.
 * @param N Number of neighboring atom pairs.
 */
void EAPOD::tallyforce(double *force, double *fij,  int *ai, int *aj, int N)
{
  // Loop over all neighboring atoms
  for (int n=0; n<N; n++) {
    int im =  3*ai[n];
    int jm =  3*aj[n];
    int nm = 3*n;
    force[0 + im] += fij[0 + nm];
    force[1 + im] += fij[1 + nm];
    force[2 + im] += fij[2 + nm];
    force[0 + jm] -= fij[0 + nm];
    force[1 + jm] -= fij[1 + nm];
    force[2 + jm] -= fij[2 + nm];
  }
}

/**
 * @brief Create new coefficients for the local descriptors.
 *
 * @param c Pointer to the input array of original coefficients for the global descriptors.
 */
void EAPOD::mknewcoeff(double *c, int nc)
{
  // Allocate memory for the new coefficients
  memory->create(coeff, nc, "coeff");

  // Copy the  coefficients
  for (int n=0; n<nc; n++)
    coeff[n] = c[n];
}

/**
 * @brief Initialize the two-body coefficients for all element pairs.
 *
 * @param None
 */
void EAPOD::init2body()
{
  // Allocate memory for the eigenvectors and eigenvalues for all element pairs
  memory->create(Phi, ns * ns * nelements * nelements, "Phi");
  memory->create(Lambda, ns * nelements * nelements, "Lambda");

  // Perform eigenvalue decomposition for each element pair
  int NsnElms = 2000;
  for (int i = 0; i < nelements; i++) {
    for (int j = 0; j < nelements; j++) {
      int ijpair = j + i * nelements;
      double rinij = rin[i][j];
      double rdiffij = rcut[i][j] - rinij;
      eigenvaluedecomposition(&Phi[ijpair*ns*ns], &Lambda[ijpair*ns], rinij, rdiffij, NsnElms);
    }
  }

  memory->destroy(Lambda);
}

/**
 * @brief Perform eigenvalue decomposition of the snapshots matrix S and return the eigenvectors and eigenvalues.
 *
 * @param Phi Pointer to the output array for the eigenvectors.
 * @param Lambda Pointer to the output array for the eigenvalues.
 * @param N Number of points in the interval [rin, rcut].
 */
void EAPOD::eigenvaluedecomposition(double *Phi, double *Lambda, double rinij, double rdiffij, int N)
{
  double *xij;
  double *S;
  double *Q;
  double *A;
  double *work;
  double *b;

  memory->create(xij, N, "eapod:xij");
  memory->create(S, N*ns, "eapod:S");
  memory->create(Q, N*ns, "eapod:Q");
  memory->create(A, ns*ns, "eapod:A");
  memory->create(work, ns*ns, "eapod:work");
  memory->create(b, ns, "eapod:ns");

  // Generate the xij array
  for (int i=0; i<N; i++)
    xij[i] = (rinij+1e-6) + (rdiffij-1e-6)*(i*1.0/(N-1));

  // Compute the snapshots matrix S
  snapshots(S, xij, rinij, rdiffij, N);

  // Compute the matrix A = S^T * S
  char chn = 'N';
  char cht = 'T';
  double alpha = 1.0, beta = 0.0;
  DGEMM(&cht, &chn, &ns, &ns, &N, &alpha, S, &N, S, &N, &beta, A, &ns);

  // Normalize the matrix A by dividing by N
  for (int i=0; i<ns*ns; i++)
    A[i] = A[i]*(1.0/N);

  // Compute the eigenvectors and eigenvalues of A
  int lwork = ns * ns;  // the length of the array work, lwork >= max(1,3*N-1)
  int info = 1;     // = 0:  successful exit
  //double work[ns*ns];
  char chv = 'V';
  char chu = 'U';
  DSYEV(&chv, &chu, &ns, A, &ns, b, work, &lwork, &info);

  // Order eigenvalues and eigenvectors from largest to smallest
  for (int j=0; j<ns; j++)
    for (int i=0; i<ns; i++)
      Phi[i + ns*(ns-j-1)] = A[i + ns*j];

  for (int i=0; i<ns; i++)
    Lambda[(ns-i-1)] = b[i];

  // Compute the matrix Q = S * Phi
  DGEMM(&chn, &chn, &N, &ns, &ns, &alpha, S, &N, Phi, &ns, &beta, Q, &N);

  // Compute the area of each snapshot and normalize the eigenvectors
  for (int i=0; i<(N-1); i++)
    xij[i] = xij[i+1] - xij[i];
  double area;
  for (int m=0; m<ns; m++) {
    area = 0.0;
    for (int i=0; i<(N-1); i++)
      area += 0.5*xij[i]*(Q[i + N*m]*Q[i + N*m] + Q[i+1 + N*m]*Q[i+1 + N*m]);
    for (int i=0; i<ns; i++)
      Phi[i + ns*m] = Phi[i + ns*m]/sqrt(area);
  }

  // Enforce consistent signs for the eigenvectors
  for (int m=0; m<ns; m++) {
    if (Phi[m + ns*m] < 0.0) {
      for (int i=0; i<ns; i++)
        Phi[i + ns*m] = -Phi[i + ns*m];
    }
  }

  // Free temporary arrays
  memory->destroy(xij);
  memory->destroy(S);
  memory->destroy(A);
  memory->destroy(work);
  memory->destroy(b);
  memory->destroy(Q);
}

/**
 * @brief Compute the radial basis function (RBF) for each atom.
 *
 * @param rbf Pointer to the output array for the RBF.
 * @param xij Pointer to the array of distances between each pair of atoms.
 * @param N Number of points in the interval [rin, rcut].
 */
void EAPOD::snapshots(double *rbf, double *xij, double rinij, double rdiffij, int N)
{
  const double invrmax = 1.0 / rdiffij;
  const double bfac = sqrt(2.0 * invrmax);

  for (int n = 0; n < N; ++n) {
    double dij    = xij[n];
    double invdij = 1.0 / dij;
    double r      = dij - rinij;
    double invr   = 1.0 / r;
    double y      = r * invrmax;

    // cutoff choice
    double fcut, dfcut;
    cutoff_exp(r, invrmax, e_v, fcut, dfcut);
    //cutoff_hat(r, invrmax, fcut, dfcut);

    double bf1 = bfac * fcut * invr;

    int nij = n;

    // Bessel rbf
    for (int j = 0; j < nbesselpars; ++j) {
      double alpha   = besselparams[j];
      double mt2_t1  = expm1(-alpha * y) / expm1(-alpha);
      double xpi     = MY_PI * mt2_t1;
      double ix      = xpi;

      for (int i = 1; i <= besseldegree; ++i) {
        double bf1i = bf1 / i;
        rbf[nij] = bf1i * sin(ix);
        ix += xpi;
        nij += N;
      }
    }

    // Inverse-poly rbf
    double inva = fcut;
    for (int i = 1; i <= inversedegree; ++i) {
      inva *= invdij;
      rbf[nij] = inva;
      nij += N;
    }
  }
}

// row-packed lower Cholesky factor (row r at offset r(r+1)/2): returns ||L^{-1} d||^2
static inline double leverage(const double *Lp, const double *d, double *y, int M)
{
  double g = 0.0;
  for (int r = 0, off = 0; r < M; off += ++r) {
    double s = d[r];
    for (int c = 0; c < r; c++) s -= Lp[off + c] * y[c];
    y[r] = s / Lp[off + r];
    g += y[r] * y[r];
  }
  return g;
}

/* ----------------------------------------------------------------------
   out[0] = E_i            blended atomic energy (== MD per-atom energy)
   out[1] = sigmaE_hat     calibrated QBC energy disagreement
   out[2] = sigmaF_hat     calibrated QBC per-pair force disagreement
   out[3] = gamma_hat      sum_k P_k gamma_ik/gamma_ref,k  (-1 if no gram file)
   out[4] = phi            gate-force magnitude || J (Proj U) ||
   out[5] = eps_ext        latent-axis extrapolation (in units of end spacing)
   out[6] = pca            latent coordinate (1st pca component)
   out[7] = k*             nearest cluster
   out[8] = ks             first active cluster
   out[9] = kn             number of active clusters
------------------------------------------------------------------------- */
void EAPOD::peratom_uncertainty(double *out, double *bd, double *bdd, int Nj, double *tm, int *ti)
{
  const int typei = ti[0];
  const int K = nClusters, nC = nComponents;
  int M = Mdesc, N = 3*Nj;
  const int nc = nCoeffPerElement*typei;
  const double *c0 = &coeff[1 + nc];
  const double *cent = &Centroids[nC*K*typei];
  const double *proj = &Proj[nC*M*typei];

  int o[9];
  uq_offsets(o, Nj);
  double *pca = tm + o[0], *U = tm + o[1], *P = tm + o[2], *dP = tm + o[3];
  double *dc = tm + o[4], *F = tm + o[5], *v = tm + o[6], *y = tm + o[7];
  int *win = uqwin.data();

  uq_pca(pca, bd, typei);

  // (1) gate == MD path: blended energy and gate force coefficient U = dE/dpca
  int ks;
  const int kn = uq_gate(P, dP, pca, typei, ks);
  double Ebar = 0.0;
  for (int n = 0; n < nC; n++) U[n] = 0.0;
  for (int k = 0; k < kn; k++) {
    const double *ck = c0 + (size_t) (ks + k)*M;
    double e = 0.0;
    for (int j = 0; j < M; j++) e += ck[j] * bd[j];
    Ebar += P[k] * e;
    for (int n = 0; n < nC; n++) U[n] += e * dP[k + kn*n];
  }

  // (2) calibrated QBC on the gate-independent window
  const int kstar = uq_window(win, pca, typei);
  double sE2, sF2;
  uq_committee(sE2, sF2, bd, bdd, N, win, typei, dc, F);
  double sigE = sqrt(sE2), sigF = sqrt(sF2);
  if (uqref) {
    const double *ref = &uqref[3*(typei*K + kstar)];
    sigE /= ref[1];
    sigF /= ref[2];
  }

  // (3) per-expert extrapolation grade over the gate support
  double gam = -1.0;
  if (Lgram) {
    const size_t npack = (size_t) M*(M+1)/2;
    gam = 0.0;
    for (int k = 0; k < kn; k++) {
      if (P[k] < 1e-6) continue;      // negligible gate weight
      const int g = typei*K + ks + k;
      gam += P[k] * leverage(&Lgram[(size_t) g*npack], bd, y, M) / uqref[3*g];
    }
  }

  // (4a) latent-axis extrapolation
  double ext = 0.0;
  if (nC == 1) {
    const double p = pca[0];
    if (p < cent[0])        ext = (cent[0] - p) / MAX(cent[1] - cent[0], 1e-20);
    else if (p > cent[K-1]) ext = (p - cent[K-1]) / MAX(cent[K-1] - cent[K-2], 1e-20);
  } else {
    for (int n = 0; n < nC; n++) {
      double lo = cent[n], hi = cent[n];
      for (int k = 1; k < K; k++) { lo = MIN(lo, cent[n + nC*k]); hi = MAX(hi, cent[n + nC*k]); }
      const double dl = MAX((hi - lo)/(K - 1), 1e-20);
      ext = MAX(ext, MAX(0.0, MAX(lo - pca[n], pca[n] - hi)) / dl);
    }
  }

  // (4b) gate-force magnitude phi = || bdd * (Proj U) ||   (F reused as N-vector)
  for (int j = 0; j < M; j++) {
    double s = 0.0;
    for (int n = 0; n < nC; n++) s += proj[n + nC*j] * U[n];
    v[j] = s;
  }
  char chn = 'N';
  double one = 1.0, zero = 0.0;
  int inc1 = 1;
  DGEMV(&chn, &N, &M, &one, bdd, &N, v, &inc1, &zero, F, &inc1);
  double phi = 0.0;
  for (int q = 0; q < N; q++) phi += F[q]*F[q];

  out[0] = coeff[nc] + Ebar;
  out[1] = sigE;
  out[2] = sigF;
  out[3] = gam;
  out[4] = sqrt(phi);
  out[5] = ext;
  out[6] = pca[0];
  out[7] = kstar;
  out[8] = ks;
  out[9] = kn;
}


/**
 * @brief Estimate the amount of memory needed for training and compute/pod commands.
 *
 * @param Nj Number of neighboring atoms.
 * @return int The estimated amount of memory needed.
 */
int EAPOD::estimate_temp_memory(int Nj)
{
  // Maximum number of >=5-body cross descriptors: d33, d34, d44
  int nld = MAX(MAX(nl33, nl34), nl44);

  // d2, d3, d4, nld
  int nmaxnl = nl2 + nl3 + nl4 + nld;

  // dd2, dd3, dd4
  int nmaxnd = 3*Nj*nmaxnl;

  // rij, fij, d2, d3, d4, dd2, dd3, dd4
  int nmax1 = 6*Nj + nmaxnl + nmaxnd;

  // Ux, Uy, Uz (K3>=K4, nrbf3>=nrbf4)
  int nmax2 = 3*Nj*K3*nrbf3;

  // sumU and cU
  int nmax3 = 2*nelements*K3*nrbf3;

  // rbf, drbf for the many-body descriptors
  // plus 4 B-spline slots for each
  int nmax4 = 2*Nj*nrbfmax;
  if (use_bspline) nmax4 += 8*Nj;

  // rbft, drbft
  int nmax5 = 0;
  if (!use_hermite) nmax5 = 2*Nj*ns;

  // abf, abfx, abfy, abfz, tm
  int nmax6 = 4*Nj*K3 + 4*K3;

  // Determine the total amount of memory needed for all double memory
  ndblmem = nmax1 + nmax2 + nmax3 + nmax4 + MAX(nmax5, nmax6);

  int eatmpmem = nComponents;
  if (localeapod) eatmpmem += 2*nMaxActiveClusters;
  else if (eapod) eatmpmem += nClusters*(1 + nComponents + nClusters + 2*Mdesc);

  int nmax9 = 6*Nj + eatmpmem;
  if (ndblmem < nmax9) ndblmem = nmax9;

  // Determine the total amount of memory needed for all integer memory
  nintmem = 4*Nj;

  // Return the estimated amount of memory needed
  return ndblmem;
}

void EAPOD::allocate_temp_memory(int Nj)
{
  // guarantee all buffers exist even for atoms without neighbors
  if (Nj < 1) Nj = 1;
  estimate_temp_memory(Nj);
  memory->create(tmpmem, ndblmem, "tmpmem");
  memory->create(tmpint, nintmem, "tmpint");
  memory->create(bd, Mdesc, "bd");
  memory->create(bdd, 3*Nj*Mdesc, "bdd");
  memory->create(pd, nClusters, "pd");
  memory->create(pdd, 3*Nj*nClusters, "pdd");
  if (use_bspline) memory->create(bs_base, Nj, "bs_base");
}

void EAPOD::free_temp_memory()
{
  memory->destroy(tmpmem);
  memory->destroy(tmpint);
  memory->destroy(bd);
  memory->destroy(bdd);
  memory->destroy(pd);
  memory->destroy(pdd);
  memory->destroy(bs_base);
}

/**
 * @brief Estimate the temporary memory needed by PairPOD.
 *
 * @param Nj Number of neighboring atoms.
 * @return int The estimated number of doubles needed.
 */
int EAPOD::estimate_temp_memory_md(int Nj)
{
  int n2 = 2*Nj*nrbfmax;          // rbf, drbf for the many-body descriptors
  if (use_bspline) n2 += 8*Nj;    // plus 4 B-spline slots for each
  int n3 = 0;
  if (!use_hermite) n3 = 2*Nj*ns; // rbft, drbft
  int n4 = 4*Nj*K3+4*K3;          // abf, abfx, abfy, abfz, tm

  int ntemp = n2 + MAX(n3, n4);

  // rij, fij, tmpmem
  ndblmem = 6*Nj + ntemp;

  // ai, aj, ti, tj
  nintmem = 4*Nj;

  return ndblmem;
}

void EAPOD::grow_rij(int Nj)
{
  estimate_temp_memory_md(Nj);

  memory->destroy(tmpmem);
  memory->destroy(tmpint);
  memory->create(tmpmem, ndblmem, "tmpmem");
  memory->create(tmpint, nintmem, "tmpint");

  if (use_bspline) {
    memory->destroy(bs_base);
    memory->create(bs_base, Nj, "bs_base");
  }
}

void EAPOD::allocate_desc_memory()
{
  memory->destroy(bd);
  memory->destroy(bdd);
  memory->destroy(sumU);
  memory->destroy(forcecoeff);

  memory->create(bd, Mdesc, "bd");
  memory->create(bdd, Mdesc, "bdd");
  int n5 = nelements*K3*nrbf3;  // sumU, forcecoeff
  memory->create(sumU, n5, "sumU");
  memory->create(forcecoeff, n5, "forcecoeff");

  if (eapod) {
    int neamem = 3*nClusters + 3*nComponents;
    if (localeapod) neamem = 2*nMaxActiveClusters;
    memory->destroy(tmpenvmem);
    memory->create(tmpenvmem, neamem, "tmpenvmem");
  }
}

/**
 * @brief Calculate the number of cross descriptors between two sets of descriptors.
 *
 * @return int The number of cross descriptors between two sets of descriptors.
 */
int EAPOD::crossindices(int *dabf1, int nabf1, int nrbf1, int nebf1,
         int *dabf2, int nabf2, int nrbf2, int nebf2, int dabf12, int nrbf12)
{
  int n = 0;

  // Loop over the first set of descriptors
  for (int i1=0; i1<nebf1; i1++)
    for (int j1=0; j1<nrbf1; j1++)
      for (int k1=0; k1<nabf1; k1++) {
        int m1 = k1 + j1*nabf1;
        int a1 = dabf1[k1];
        // Loop over the second set of descriptors
        for (int i2=0; i2<nebf2; i2++)
          for (int j2=0; j2<nrbf2; j2++)
            for (int k2=0; k2<nabf2; k2++) {
              int m2 = k2 + j2*nabf2;
              int a2 = dabf2[k2];
              // Check if the sum of the angular degrees is less than or equal to dabf12,
              // the number of radial basis functions is less than nrbf12, and the indices are in the correct order
              if ((m2 >= m1) && (i2 >= i1) && (a1 + a2 <= dabf12) && (j1+j2 < nrbf12)) {
                n += 1;
              }
            }
      }

  return n;
}

/**
 * @brief Calculate the number of cross descriptors between two sets of descriptors and store the indices in two arrays.
 *
 * @return int The number of cross descriptors between two sets of descriptors.
 */
int EAPOD::crossindices(int *ind1, int *ind2, int *dabf1, int nabf1, int nrbf1, int nebf1,
         int *dabf2, int nabf2, int nrbf2, int nebf2, int dabf12, int nrbf12)
{
  int n = 0;

  // Loop over the first set of descriptors
  for (int i1=0; i1<nebf1; i1++)
    for (int j1=0; j1<nrbf1; j1++)
      for (int k1=0; k1<nabf1; k1++) {
        int m1 = k1 + j1*nabf1;
        int n1 = m1 + i1*nabf1*nrbf1;
        int a1 = dabf1[k1];
        // Loop over the second set of descriptors
        for (int i2=0; i2<nebf2; i2++)
          for (int j2=0; j2<nrbf2; j2++)
            for (int k2=0; k2<nabf2; k2++) {
              int m2 = k2 + j2*nabf2;
              int n2 = m2 + i2*nabf2*nrbf2;
              int a2 = dabf2[k2];
              // Check if the sum of the angular degrees is less than or equal to dabf12,
              // the number of radial basis functions is less than nrbf12, and the indices are in the correct order
              if ((m2 >= m1) && (i2 >= i1) && (a1 + a2 <= dabf12) && (j1+j2 < nrbf12)) {
                ind1[n] = n1;
                ind2[n] = n2;
                n += 1;
              }
            }
      }

  return n;
}

void EAPOD::calculateClusterEdges(int nClusters, double nActiveClusters, int nComponents, int nelements)
{
  double lrange = 0.5 * nActiveClusters;
  int l = lrange; // number of clusters to consider on each side
  double fac = lrange - l;

  for (int elem = 0; elem < nelements; elem++) {
    double *centroids = &Centroids[nComponents*nClusters*elem];
    double *ledges = &leftClusterEdges[nComponents*nClusters*elem];
    double *redges = &rightClusterEdges[nComponents*nClusters*elem];
    double *invlc = &invLeftClusterRcut[nComponents*nClusters*elem];
    double *invrc = &invRightClusterRcut[nComponents*nClusters*elem];
    double *kpar = &clusterKernelPar[nComponents*nClusters*elem];

    std::vector<double> dist(nClusters-1);
    for (int k = 0; k < nClusters-1; k++) {
        dist[k] = centroids[k+1] - centroids[k];
    }
    // Calculate left edge positions of clusters
    for (int k = 1; k < nClusters; k++) {
      double lsum = 0.0;
      for (int j = 0; j < l && k - j > 0; j++) {
        lsum += dist[k - j - 1];
      }
      double lrcut = lsum + fac * dist[(k - l - 1) > 0 ? (k - l - 1) : 0];
      ledges[k] = centroids[k] - lrcut;
      invlc[k] = 1.0 / lrcut;
    }
    // Calculate right edge positions of clusters
    for (int k = 0; k < nClusters-1; k++) {
      double rsum = 0.0;
      for (int j = 0; j < l && k + j < nClusters-1; j++) {
        rsum += dist[k + j];
      }
      double rrcut = rsum + fac * dist[(k + l < nClusters-1) ? (k + l) : (nClusters-2)];
      redges[k] = centroids[k] + rrcut;
      invrc[k] = 1.0 / rrcut;
    }

    double infty = std::numeric_limits<double>::infinity();
    ledges[0] = -infty;
    redges[nClusters-1] = infty;
    invlc[0] = 0.0;
    invrc[nClusters-1] = 0.0;

    if (clusterKernelType == 1) {
      // symmetric Gaussian, sigma_k = alpha * sqrt(lr_k rr_k)
      double rmax = 1.0;
      for (int k = 0; k < nClusters; k++) {
        double r2;
        if (nClusters == 1) r2 = 0.0;
        else if (k == 0) r2 = 1.0 / (invrc[k] * invrc[k]);
        else if (k == nClusters-1) r2 = 1.0 / (invlc[k] * invlc[k]);
        else {
          r2 = 1.0 / (invlc[k] * invrc[k]);
          const double q = invlc[k] / invrc[k];
          rmax = MAX(rmax, MAX(q, 1.0 / q));
        }
        kpar[k] = (r2 > 0.0) ? 0.5 / (clusterAlpha * clusterAlpha * r2) : 0.0;
      }
      if (comm->me == 0)
        utils::logmesg(lmp, "element {}: Gaussian cluster kernel, max r+/r- = {:.4g}\n", elem + 1, rmax);
    } else {
      // softening length beta*h_k
      for (int k = 0; k < nClusters; k++) {
        double h = 0.0;
        if (k == 0) h = dist[0];
        else if (k == nClusters-1) h = dist[nClusters-2];
        else h = 0.5 * (dist[k-1] + dist[k]);
        double epsk = clusterBeta * h;
        kpar[k] = MAX(epsk * epsk, 1e-20);
      }
    }
  }
  if (gateType == 1) build_bspline_gate();
}

// UQ scratch layout
void EAPOD::uq_offsets(int *o, int Nj) const
{
  const int KW = localeapod ? nMaxActiveClusters : nClusters;   // max gate support
  const int m = ncommittee;
  o[0] = 0;                        // pca  [nComponents]
  o[1] = o[0] + nComponents;       // U    [nComponents]  dE/dpca
  o[2] = o[1] + nComponents;       // P    [KW]
  o[3] = o[2] + KW;                // dP   [KW*nComponents]
  o[4] = o[3] + KW*nComponents;    // dc   [Mdesc*m]   c_k - cbar
  o[5] = o[4] + Mdesc*m;           // F    [3*Nj*m]    J*(c_k - cbar)
  o[6] = o[5] + 3*Nj*m;            // v    [Mdesc]     Pi*U
  o[7] = o[6] + Mdesc;             // y    [Mdesc]     triangular-solve work
  o[8] = o[7] + Mdesc;
}

int EAPOD::uq_scratch_size(int Nj) const
{
  int o[9];
  uq_offsets(o, Nj);
  return o[8];
}

double *EAPOD::uq_scratch(int Nj)
{
  const size_t n = uq_scratch_size(Nj);
  if (uqbuf.size() < n) uqbuf.resize(n);
  if ((int) uqwin.size() < ncommittee) uqwin.resize(ncommittee);
  return uqbuf.data();
}

void EAPOD::uq_pca(double *pca, const double *bd, int typei) const
{
  const double *proj = &Proj[nComponents*Mdesc*typei];
  for (int n = 0; n < nComponents; n++) {
    double s = 0.0;
    for (int m = 0; m < Mdesc; m++) s += proj[n + nComponents*m] * bd[m];
    pca[n] = s;
  }
}

// gate weights: P[k], dP[k + kn*n] = dP_k/dpca_n
// for clusters ks..ks+kn-1
int EAPOD::uq_gate(double *P, double *dP, const double *pca, int typei, int &ks)
{
  const int K = nClusters, nC = nComponents;
  const int ncct = nC*K*typei;
  const double *cent = &Centroids[ncct];

  if (localeapod) return local_gate(pca[0], typei, P, dP, ks);

  // global EA-POD == peratom_environment_descriptors (unnormalized distances)
  // the row of the cluster r of largest weight without cancelling terms, as in local_gate()
  ks = 0;
  double S = 0.0;
  int kr = 0;
  for (int k = 0; k < K; k++) {
    double s = 1e-20;
    for (int n = 0; n < nC; n++) { double d = pca[n] - cent[n + nC*k]; s += d*d; }
    const double D = 1.0 / s;
    P[k] = D;
    S += D;
    if (D > P[kr]) kr = k;
    for (int n = 0; n < nC; n++) dP[k + K*n] = -2.0 * (pca[n] - cent[n + nC*k]) * D * D;
  }
  const double invS = 1.0 / S;
  double Qr = 0.0;
  for (int k = 0; k < K; k++) {
    P[k] *= invS;
    if (k != kr) Qr += P[k];
  }
  for (int n = 0; n < nC; n++) {
    double *g = &dP[K*n];
    double dSr = 0.0;
    for (int k = 0; k < K; k++)
      if (k != kr) dSr += g[k];
    const double dS = dSr + g[kr];
    for (int k = 0; k < K; k++)
      g[k] = (k == kr) ? (g[kr]*Qr - P[kr]*dSr) * invS : (g[k] - P[k]*dS) * invS;
  }
  return K;
}

// committee window: the m centroids nearest to pca, independent of the gate
// win[0] = nearest cluster k*
int EAPOD::uq_window(int *win, const double *pca, int typei) const
{
  const int K = nClusters, m = ncommittee, nC = nComponents;
  const double *cent = &Centroids[nC*K*typei];
  if (nC == 1) {      // sorted 1-D centroids: contiguous window
    const double p = pca[0];
    int r = (int) (std::lower_bound(cent, cent + K, p) - cent);
    int l = r - 1;
    for (int w = 0; w < m; w++) {
      if ((r >= K) || ((l >= 0) && (p - cent[l] <= cent[r] - p))) win[w] = l--;
      else win[w] = r++;
    }
  } else {            // general case (global EA-POD, nComponents > 1): O(K m^2), K small
    for (int w = 0; w < m; w++) {
      double dmin = 1e300;
      int kmin = 0;
      for (int k = 0; k < K; k++) {
        bool used = false;
        for (int u = 0; u < w; u++) if (win[u] == k) { used = true; break; }
        if (used) continue;
        double s = 0.0;
        for (int n = 0; n < nC; n++) { double d = pca[n] - cent[n + nC*k]; s += d*d; }
        if (s < dmin) { dmin = s; kmin = k; }
      }
      win[w] = kmin;
    }
  }
  return win[0];
}

// sigma_E^2 = 1/m sum_k [(c_k - cbar).D]^2
// sigma_F^2 = 1/m sum_k sum_j ||J_ij (c_k - cbar)||^2 = ||bdd*dc||_F^2 / m
void EAPOD::uq_committee(double &sE2, double &sF2, double *bd, double *bdd, int N,
                         const int *win, int typei, double *dc, double *F)
{
  int M = Mdesc, m = ncommittee;
  const double *c0 = &coeff[1 + nCoeffPerElement*typei];
  const double invm = 1.0 / m;

  for (int w = 0; w < m; w++)
    memcpy(&dc[(size_t) M*w], c0 + (size_t) M*win[w], M*sizeof(double));
  for (int j = 0; j < M; j++) {
    double s = 0.0;
    for (int w = 0; w < m; w++) s += dc[j + M*w];
    s *= invm;
    for (int w = 0; w < m; w++) dc[j + M*w] -= s;
  }

  sE2 = 0.0;
  for (int w = 0; w < m; w++) {
    double e = 0.0;
    for (int j = 0; j < M; j++) e += dc[j + M*w] * bd[j];
    sE2 += e*e;
  }
  sE2 *= invm;

  char chn = 'N';
  double one = 1.0, zero = 0.0;
  DGEMM(&chn, &chn, &N, &m, &M, &one, bdd, &N, dc, &M, &zero, F, &N);
  double s = 0.0;
  for (int q = 0; q < N*m; q++) s += F[q]*F[q];
  sF2 = s * invm;
}

// derivatives of the cluster weights P_k = D_k / sum D with respect to the PCA coordinates:
// dP_k/dpca_n = (dD_k/dpca_n - P_k G_n) / sum D, G_n = sum_j dD_j/dpca_n.  next to a centroid the weight D_r of
// the nearest cluster r grows like 1/pc^2 and dD_r/dpca like 1/pc^3, and the expanded form loses all digits of
// order 1/pc for k = r; there dP_r/dpca_n = (dD_r/dpca_n sum_{j!=r} P_j - P_r sum_{j!=r} dD_j/dpca_n) / sum D,
// which has no cancelling terms.  dD_dpca and dP_dpca are [n*nk + k], S1 = 1 / sum D

void EAPOD::cluster_weight_derivatives(double *dP_dpca, const double *dD_dpca, const double *P, const double *D,
                                       double S1, int nk)
{
  int kr = 0;
  for (int k = 1; k < nk; k++)
    if (D[k] > D[kr]) kr = k;
  double Qr = 0.0;
  for (int k = 0; k < nk; k++)
    if (k != kr) Qr += P[k];
  for (int n = 0; n < nComponents; n++) {
    const double *g = &dD_dpca[n * nk];
    double Gr = 0.0;
    for (int k = 0; k < nk; k++)
      if (k != kr) Gr += g[k];
    const double G = Gr + g[kr];
    for (int k = 0; k < nk; k++)
      dP_dpca[k + n * nk] = (k == kr) ? (g[kr] * Qr - P[kr] * Gr) * S1 : (g[k] - P[k] * G) * S1;
  }
}

// dP_k/dR = dP_k/dpca dB/dR Proj, with nComponents == 1
void EAPOD::peratomlocalenvironment_descriptors(double *P, double *dP_dR, double *B, double *dB_dR, double *tmp, int elem, int nNeighbors)
{
  int N = 3*nNeighbors;
  memset(P, 0, nClusters * sizeof(*P));
  memset(dP_dR, 0, N*nClusters * sizeof(*dP_dR));

  double *proj = &Proj[Mdesc*elem];
  double pca = 0.0;
  for (int m = 0; m < Mdesc; m++) pca += proj[m] * B[m];

  double *Pa = &tmp[0];
  double *dPa = &tmp[nMaxActiveClusters];
  int ks;
  const int kn = local_gate(pca, elem, Pa, dPa, ks);
  for (int k = 0; k < kn; k++) P[ks + k] = Pa[k];

  // g = dB_dR Proj goes into the column of cluster ks, then is scaled into each active column
  double *g = &dP_dR[N*ks];
  char chn = 'N';
  int inc1 = 1;
  double one = 1.0, zero = 0.0;
  DGEMV(&chn, &N, &Mdesc, &one, dB_dR, &N, proj, &inc1, &zero, g, &inc1);
  for (int k = 1; k < kn; k++) {
    double *col = &dP_dR[N*(ks + k)];
    for (int i = 0; i < N; i++) col[i] = dPa[k] * g[i];
  }
  for (int i = 0; i < N; i++) g[i] *= dPa[0];
}

void EAPOD::peratomenvironment_descriptors(double *P, double *dP_dR, double *B, double *dB_dR, double *tmp, int elem, int nNeighbors)
{
  double *ProjMat = &Proj[nComponents*Mdesc*elem];
  double *centroids = &Centroids[nComponents*nClusters*elem];
  double *pca = &tmp[0];
  double *D = &tmp[nComponents];
  double *dD_dpca = &tmp[nComponents + nClusters];
  double *dD_dB = &tmp[nComponents + nClusters + nClusters*nComponents];
  double *dP_dB = &tmp[nComponents + nClusters + nClusters*nComponents + nClusters*Mdesc + nClusters*nClusters];

  // calculate principal components
  for (int k = 0; k < nComponents; k++) {
    pca[k] = 0.0;
    for (int m = 0; m < Mdesc; m++) {
      pca[k] += ProjMat[k + nComponents*m] * B[m];
    }
  }

  // calculate inverse square distances
  double sumD = 0.0;
  for (int j = 0; j < nClusters; j++) {
    D[j] = 1e-20; // fix for zero distances
    for (int k = 0; k < nComponents; k++) {
      D[j] += (pca[k] - centroids[k + j * nComponents]) * (pca[k] - centroids[k + j * nComponents]);
    }
    D[j] = 1.0 / D[j];
    sumD += D[j];
  }

  // calculate probabilities
  for (int j = 0; j < nClusters; j++) {
    P[j] = D[j] / sumD;
  }

  // calculate dD_dpca
  for (int n = 0; n < nComponents; n++) {
    for (int k = 0; k < nClusters; k++) {
      dD_dpca[k + n * nClusters] = 2 * D[k] * D[k] * (centroids[n + k * nComponents] - pca[n]);
    }
  }

  // dP/dpca, stored in dD_dB (nClusters*nComponents <= nClusters*Mdesc)
  double *dP_dpca = dD_dB;
  cluster_weight_derivatives(dP_dpca, dD_dpca, P, D, 1.0 / sumD, nClusters);

  // calculate dP_dB = dP_dpca * Proj, which are derivatives of probabilities with respect to local descriptors
  char chn = 'N';
  char cht = 'T';
  double alpha = 1.0, beta = 0.0;
  DGEMM(&chn, &chn, &nClusters, &Mdesc, &nComponents, &alpha, dP_dpca, &nClusters, ProjMat, &nComponents, &beta, dP_dB, &nClusters);

  // calculate dP_dR = dB_dR * dP_dB , which are derivatives of probabilities with respect to atomic coordinates
  int N = 3*nNeighbors;
  DGEMM(&chn, &cht, &N, &nClusters, &Mdesc, &alpha, dB_dR, &N, dP_dB, &nClusters, &beta, dP_dR, &N);
}

// pass 1: Gram[g] += P_k (D D^T + wF J^T J);  val[2i] = sigmaE, val[2i+1] = sigmaF
// pass 2: val[i] = gamma_{i,k*} (needs Lgram);  grp[i] = elem*K + k*  (-1: no neighbors)
void EAPOD::uq_training(double *Gram, double *val, int *grp, double *x, int *atomtype,
                        int *alist, int *jlist, int *pairnumsum, int natom, int pass)
{
  int M = Mdesc, ione = 1;
  const size_t MM = (size_t) M*M, npack = (size_t) M*(M+1)/2;
  char chu = 'U', chn = 'N', cht = 'T';
  double one = 1.0;

  for (int i = 0; i < natom; i++) {
    grp[i] = -1;
    int Nj = pairnumsum[i+1] - pairnumsum[i];
    if (Nj == 0) continue;
    if (Nj > Njmax) {
      Njmax = Nj;
      free_temp_memory();
      allocate_temp_memory(Njmax);
    }

    double *rij = &tmpmem[0];
    int *ai = &tmpint[0], *aj = &tmpint[Nj], *ti = &tmpint[2*Nj], *tj = &tmpint[3*Nj];
    myneighbors(rij, x, ai, aj, ti, tj, jlist, pairnumsum, atomtype, alist, i);
    peratombase_descriptors(bd, bdd, rij, &tmpmem[3*Nj], ti, tj, Nj);

    const int typei = ti[0];
    int N = 3*Nj;
    double *tm = uq_scratch(Nj);
    int o[9];
    uq_offsets(o, Nj);
    double *pca = tm + o[0], *P = tm + o[2], *dP = tm + o[3];
    double *dc = tm + o[4], *F = tm + o[5], *y = tm + o[7];

    uq_pca(pca, bd, typei);
    const int kstar = uq_window(uqwin.data(), pca, typei);
    grp[i] = typei*nClusters + kstar;

    if (pass == 1) {
      int ks;
      const int kn = uq_gate(P, dP, pca, typei, ks);
      for (int k = 0; k < kn; k++) {
        if (P[k] <= 0.0) continue;
        double *G = &Gram[(size_t) (typei*nClusters + ks + k)*MM];
        double a = P[k];
        DSYRK(&chu, &chn, &M, &ione, &a, bd, &M, &one, G, &M);     // G += P D D^T
        if (uq_wF > 0.0) {
          double aw = uq_wF * a;
          DSYRK(&chu, &cht, &M, &N, &aw, bdd, &N, &one, G, &M);    // G += wF P sum_j J^T J
        }
      }
      double sE2, sF2;
      uq_committee(sE2, sF2, bd, bdd, N, uqwin.data(), typei, dc, F);
      val[2*i] = sqrt(sE2);
      val[2*i+1] = sqrt(sF2);
    } else {
      val[i] = leverage(&Lgram[(size_t) grp[i]*npack], bd, y, M);
    }
  }
}

inline int EAPOD::binom(int n, int k) {
  if (k == 0 || k == n) return 1;
  if (k > n - k) k = n - k;   // symmetry C(n,k)=C(n,n-k)
  int facni = 1;
  int faci = 1;
  for (int i = 0; i < k; ++i) {
    facni *= (n - i);
    faci *= (i + 1);
  }
  return facni / faci;
}

// number of monomials of total degree < d
inline int EAPOD::npa(int d) {
  return d * (d + 1) * (d + 2) / 6;
}

// number of monomials of total degree, d
inline int EAPOD::nmono(int d) {
  return (d + 1) * (d + 2) / 2;
}

inline int EAPOD::trinom(int p, int q, int r) {
  return binom(p + q + r, p) * binom(q + r, q);
}

inline int EAPOD::monomial_idx(int p, int q, int r) {
  int d = p + q + r;
  return npa(d) + (d + 1) * r - r * (r - 1) / 2 + q;
}

inline int EAPOD::fourbody_channels(int Pa, int *pa, int *deg)
{
  int n = 0;
  int total = 0;
  for (int d = 0; d <= Pa; ++d) {
    for (int a = d; a >= 0; --a) {
      for (int c = MIN(a, d - a); c >= 0; --c) {
        const int b = d - a - c;
        if (b > c) break;           // keep a >= c >= b
        if (pa) pa[n] = total;
        if (deg) deg[n] = d;
        total += nmono(a) * nmono(b) * nmono(c);
        ++n;
      }
    }
  }
  if (pa) pa[n] = total;
  return n;
}

void EAPOD::init_active_angular_ranges()
{
  // cleanup in case this is called again
  memory->destroy(p3_active);
  memory->destroy(p4_active);
  memory->destroy(dabf3_active);
  memory->destroy(dabf4_active);

  // 3-body: for a full channel p, its degree equals p
  nabf3_active = 0;
  for (int p = 0; p < nabf3; ++p)
    if (p >= L3min && p <= L3max) ++nabf3_active;

  memory->create(p3_active,    nabf3_active, "p3_active");
  memory->create(dabf3_active, nabf3_active, "dabf3_active");

  for (int p = 0, a = 0; p < nabf3; ++p) {
    if (p >= L3min && p <= L3max) {
      p3_active[a]    = p;
      dabf3_active[a] = p;
      ++a;
    }
  }

  // 4-body: use cached degrees
  nabf4_active = 0;
  for (int p = 0; p < nabf4; ++p) {
    const int d = deg4_full[p];
    if (d >= L4min && d <= L4max) ++nabf4_active;
  }

  memory->create(p4_active,    nabf4_active, "p4_active");
  memory->create(dabf4_active, nabf4_active, "dabf4_active");

  for (int p = 0, a = 0; p < nabf4; ++p) {
    const int d = deg4_full[p];
    if (d >= L4min && d <= L4max) {
      p4_active[a]    = p;
      dabf4_active[a] = d;
      ++a;
    }
  }
}

/**
 * @brief Initialize arrays for the three-body descriptors.
 *
 * @param Pa3 The degree of the angular basis functions of the three-body descriptors.
 */
void EAPOD::init3body(int Pa3)
{
  nabf3 = Pa3 + 1;  // Number of angular basis functions
  K3 = npa(nabf3);  // number of monomials

  // Allocate memory for the coefficients, the basis functions, and the cutoff function
  memory->create(pn3, nabf3+1, "pn3");  // array stores the number of monomials for each degree
  memory->create(pq3_m, K3, "pq3_m");   // array for the monomial index in recursive computation of the angular basis functions
  memory->create(pq3_d, K3, "pq3_d");   // array for the direction in recursive computation of the angular basis functions
  memory->create(pc3, K3, "pc3");       // array for the computation of the three-body descriptors
  memory->create(ps3, K3, "ps3");       // array for signs of monomial involution: A_k(-r) -> (-1)^(deg A_k) A_k(r)

  // Initialize the arrays
  init3bodyarray(pn3, pq3_m, pq3_d, pc3, ps3, Pa3);
}

/**
 * @brief Initialize arrays for the four-body descriptors.
 *
 * @param Pa4 The degree of the angular basis functions of the four-body descriptors.
 */
void EAPOD::init4body(int Pa4)
{
  // Set the number of monomials for the angular basis functions of the four-body descriptors
  K4 = npa(Pa4+1);

  // Enumerate 4-body channels: get count, offsets, and per-channel degrees.
  nabf4 = fourbody_channels(Pa4, nullptr, nullptr);
  memory->create(pa4,       nabf4 + 1, "pa4");
  memory->create(deg4_full, nabf4,     "deg4_full");
  fourbody_channels(Pa4, pa4, deg4_full);
  Q4 = pa4[nabf4];

  memory->create(pb4, Q4*3, "pb4");
  memory->create(pc4, Q4, "pc4");

  init4bodyarray(pa4, pb4, pc4, Pa4);
}

void EAPOD::init3bodyarray(int *np, int *pq_m, int *pq_d, int *pc, int *ps, int Pa)
{
  const int maxD = Pa + 1;
  for (int d = 0; d <= maxD; ++d) np[d] = npa(d);

  // seed: monomial (0,0,0)
  ps[0] = 1;    // sign(0) = 1
  pc[0] = 1;    // trinom(0,0,0) = 1
  pq_m[0] = 0;  // parent monomial index (unused for d=0)
  pq_d[0] = 0;  // recursion direction   (unused for d=0)

  int idx = 1;
  for (int d = 1; d < maxD; ++d) {
    for (int r = 0; r <= d; ++r) {
      for (int q = 0; q <= d - r; ++q) {
        ps[idx] = powint(-1, d);
        const int p = d - q - r;
        pc[idx] = trinom(p, q, r);

        int pp = p, qq = q, rr = r, dir;
        if      (r > 0) { rr = r - 1; dir = 3; }
        else if (q > 0) { qq = q - 1; dir = 2; }
        else            { pp = p - 1; dir = 1; }

        pq_m[idx] = monomial_idx(pp, qq, rr);
        pq_d[idx] = dir;
        idx++;
      }
    }
  }
}

void EAPOD::init4bodyarray(int *pa4, int *pb4, int *pc4, int Pa)
{
  int iq = 0;
  for (int d = 0; d <= Pa; ++d) {
    for (int a = d; a >= 0; --a) {
      for (int c = MIN(a, d - a); c >= 0; --c) {
        const int b = d - a - c;
        if (b > c) break;
        for (int s1 = 0; s1 <= a + c; ++s1) {
          for (int r1 = 0; r1 <= s1; ++r1) {
            const int p1 = a + c - s1, q1 = s1 - r1;
            for (int s2 = 0; s2 <= a + b; ++s2) {
              for (int r2 = 0; r2 <= s2; ++r2) {
                const int p2 = a + b - s2, q2 = s2 - r2;
                for (int s3 = 0; s3 <= b + c; ++s3) {
                  for (int r3 = 0; r3 <= s3; ++r3) {
                    const int p3 = b + c - s3, q3 = s3 - r3;
                    const int tp = p1 + p2 - p3, tq = q1 + q2 - q3, tr = r1 + r2 - r3;
                    if ((tp < 0) || (tq < 0) || (tr < 0)) continue;
                    if (((tp | tq | tr) & 1) != 0)     continue;
                    const int up = tp / 2, uq = tq / 2, ur = tr / 2;
                    const int vp = p2 - up, vq = q2 - uq, vr = r2 - ur;
                    const int wp = p1 - up, wq = q1 - uq, wr = r1 - ur;
                    if ((vp < 0) || (vq < 0) || (vr < 0)) continue;
                    if ((wp < 0) || (wq < 0) || (wr < 0)) continue;

                    pb4[iq       ] = monomial_idx(p1, q1, r1);
                    pb4[iq +   Q4] = monomial_idx(p2, q2, r2);
                    pb4[iq + 2*Q4] = monomial_idx(p3, q3, r3);
                    pc4[iq]        = trinom(up, uq, ur) *
                                     trinom(vp, vq, vr) *
                                     trinom(wp, wq, wr);
                    ++iq;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
