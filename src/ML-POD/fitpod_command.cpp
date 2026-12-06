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
   Contributing authors: Ngoc Cuong Nguyen (MIT), Dionysios Sema (MIT),
                         Andrew Rohskopf (SNL)
------------------------------------------------------------------------- */

#include "fitpod_command.h"

#include "comm.h"
#include "error.h"
#include "memory.h"
#include "safe_pointers.h"
#include "tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <random>
#include <unordered_map>
#include <utility>

#include "eapod.h"

using namespace LAMMPS_NS;

static constexpr int MAXLINE = 1024;
static constexpr double SMALL = 1.0e-10;

// isotonic fit: L2 regularization, dmin spacing
// regression (pool adjacent clusters) of y_k = x_k - k*dmin
// keeps order and mean
static void enforce_min_spacing(double *x, int K, double dmin)
{
  std::vector<double> val(K);
  std::vector<int> cnt(K);
  int nb = 0;
  for (int k = 0; k < K; k++) {
    val[nb] = x[k] - k * dmin;
    cnt[nb] = 1;
    nb++;
    while ((nb > 1) && (val[nb - 2] > val[nb - 1])) {
      val[nb - 2] = (val[nb - 2] * cnt[nb - 2] + val[nb - 1] * cnt[nb - 1]) /
          (cnt[nb - 2] + cnt[nb - 1]);
      cnt[nb - 2] += cnt[nb - 1];
      nb--;
    }
  }
  for (int b = 0, k = 0; b < nb; b++)
    for (int c = 0; c < cnt[b]; c++, k++) x[k] = val[b] + k * dmin;
}

FitPOD::datastruct::datastruct() :
    file_format("extxyz"), file_extension("xyz"), filenametag("pod"), group_weight_type("global"),
    lattice(nullptr), energy(nullptr), stress(nullptr), position(nullptr), force(nullptr),
    atomtype(nullptr), hasstress(nullptr), we(nullptr), wf(nullptr), ws(nullptr),
    fitting_weights{100.0, 1.0, 0.0, 1, 1, 0, 0, 1, 1, 1, 1, 1e-10,
                    /*12 kappa*/ 0.0, /*13 escheme*/ 0.0,
                    /*14 dE*/ 1.0,   /*15 dF*/ 1.0, /*16 Ftol2*/ 1e-8,   /*17 wzero*/ 1e-3,
                    /*18 cluster smoothing*/ 0.0, /*19 curvature penalty*/ 0.0,
                    /*20 slope penalty*/ 0.0, /*21 min spacing fraction*/ 0.0}
{
  training = 1;
  normalizeenergy = 1;
  training_analysis = 1;
  test_analysis = 1;
  training_calculation = 0;
  test_calculation = 0;
  randomize = 1;
  precision = 17;
  fraction = 1.0;
}

void FitPOD::datastruct::copydatainfo(datastruct &data) const
{
  data.data_path = data_path;
  data.file_format = file_format;
  data.file_extension = file_extension;
  data.data_files = data_files;
  data.filenametag = filenametag;
  data.filenames = filenames;
  data.training_analysis = training_analysis;
  data.test_analysis = test_analysis;
  data.training_calculation = training_calculation;
  data.test_calculation = test_calculation;
  data.fraction = fraction;
  data.randomize = randomize;
  data.precision = precision;
  data.training = training;
  data.normalizeenergy = normalizeenergy;
  for (int i = 0; i < 24; i++) data.fitting_weights[i] = fitting_weights[i];
  data.we_map = we_map;
  data.wf_map = wf_map;
  data.ws_map = ws_map;
}

FitPOD::neighborstruct::neighborstruct() :
    alist(nullptr), pairnum(nullptr), pairnum_cumsum(nullptr), pairlist(nullptr), y(nullptr)
{
  natom_max = 0;
  sze = 0;
  sza = 0;
  szy = 0;
  szp = 0;
}

FitPOD::descriptorstruct::descriptorstruct() :
    bd(nullptr), pd(nullptr), gd(nullptr), gdd(nullptr), gdv(nullptr), A(nullptr), b(nullptr),
    c(nullptr)
{
  szd = 0;
  nCoeffAll = 0;
  nClusters = 0;
}

FitPOD::FitPOD(LAMMPS *_lmp) : Command(_lmp), fastpodptr(nullptr)
{
  save_descriptors = 0;
  compute_descriptors = 0;
  kmeans_init = 0;
  kmeans_max_iter = 100;
  cluster_min_configs = 0;
}

void FitPOD::command(int narg, char **arg)
{
  if (narg < 2) utils::missing_cmd_args(FLERR, "fitpod", error);

  std::string pod_file = std::string(arg[0]);      // pod input file
  std::string data_file = std::string(arg[1]);     // data input file
  std::string coeff_file, proj_file, cent_file;    // coefficient input files

  if (narg > 2)
    coeff_file = std::string(arg[2]);    // coefficient input file
  else
    coeff_file = "";

  fastpodptr = new EAPOD(lmp, pod_file, coeff_file);

  desc.nCoeffAll = fastpodptr->nCoeffAll;
  desc.nClusters = fastpodptr->nClusters;
  read_data_files(data_file, fastpodptr->species);

  estimate_memory_neighborstruct(traindata, fastpodptr->pbc, fastpodptr->rcutmax,
                                 fastpodptr->nelements);
  estimate_memory_neighborstruct(testdata, fastpodptr->pbc, fastpodptr->rcutmax,
                                 fastpodptr->nelements);
  if (((int) envdata.data_path.size() > 1))
    estimate_memory_neighborstruct(envdata, fastpodptr->pbc, fastpodptr->rcutmax,
                                   fastpodptr->nelements);
  allocate_memory_neighborstruct();
  estimate_memory_fastpod(traindata);
  estimate_memory_fastpod(testdata);
  allocate_memory_descriptorstruct(fastpodptr->nCoeffAll);

  if (!coeff_file.empty()) podArrayCopy(desc.c, fastpodptr->coeff, fastpodptr->nCoeffAll);

  if ((int) envdata.data_path.size() > 1) {
    const bool same_env_and_train_path = (envdata.data_path == traindata.data_path);

    if (same_env_and_train_path) { // Same paths: do projection + clustering in one pass
      if (comm->me == 0)
        utils::logmesg(lmp, "same env and train data paths, reusing env clustering descriptors.\n");
      environment_cluster_calculation(envdata);
    } else { // Different datasets: split workflow
      environment_proj_calculation(envdata);
    }

    deallocate_memory_datastruct(envdata);

    if (!same_env_and_train_path)
      training_cluster_calculation(traindata);

    if ((fastpodptr->nClusters > 1) && (fastpodptr->nComponents == 1) && 
        (compute_descriptors == 0) && coeff_file.empty())
      training_cluster_support(traindata);
  }

  if (compute_descriptors == 0) {

    // compute POD coefficients using least-squares method
    if (coeff_file.empty()) {
      least_squares_fit(traindata);

      if (comm->me == 0) {    // save coefficients into a text file
        std::string filename = traindata.filenametag + "_coefficients" + ".pod";
        SafeFilePtr fp = fopen(filename.c_str(), "w");

        int nCoeffAll = desc.nCoeffAll;
        int n1 = 0, n2 = 0;
        if (((int) envdata.data_path.size() > 1)) {
          n1 = fastpodptr->nComponents * fastpodptr->Mdesc * fastpodptr->nelements;
          n2 = fastpodptr->nComponents * fastpodptr->nClusters * fastpodptr->nelements;
        }

        utils::print(fp, "model_coefficients: {} {} {}\n", nCoeffAll, n1, n2);
        for (int count = 0; count < nCoeffAll; count++) {
          utils::print(fp, "{:.{}g}\n", desc.c[count], traindata.precision);
        }
        for (int count = 0; count < n1; count++) {
          utils::print(fp, "{:.{}g}\n", fastpodptr->Proj[count], traindata.precision);
        }
        for (int count = 0; count < n2; count++) {
          utils::print(fp, "{:.{}g}\n", fastpodptr->Centroids[count], traindata.precision);
        }
      }
    }

    if ((fastpodptr->uncertaintyflag == 1) && fastpodptr->eapod)
      uq_reference_calculation(traindata);

    // calculate errors for the training data set

    if ((traindata.training_analysis) && ((int) traindata.data_path.size() > 1))
      error_analysis(traindata, desc.c);

    //error->all(FLERR, "stop after error_analysis");

    // calculate energy and force for the training data set

    if ((traindata.training_calculation) && ((int) traindata.data_path.size() > 1))
      energyforce_calculation(traindata);

    if (!((testdata.data_path == traindata.data_path) && (testdata.fraction == 1.0) &&
          (traindata.fraction == 1.0))) {
      // calculate errors for the test data set

      if ((testdata.test_analysis) && ((int) testdata.data_path.size() > 1) &&
          (testdata.fraction > 0)) {
        error_analysis(testdata, desc.c);
      }

      // calculate energy and force for the test data set

      if ((testdata.test_analysis) && (testdata.test_calculation) &&
          ((int) testdata.data_path.size() > 1) && (testdata.fraction > 0))
        energyforce_calculation(testdata);

      // deallocate testing data

      if ((int) testdata.data_path.size() > 1 && (testdata.test_analysis) &&
          (testdata.fraction > 0)) {
        deallocate_memory_datastruct(testdata);
      }
    }
  } else if (compute_descriptors > 0) {
    // compute and save POD descriptors
    descriptors_calculation(traindata);

    if (!((testdata.data_path == traindata.data_path) && (testdata.fraction == 1.0))) {
      if ((int) testdata.data_path.size() > 1) {
        descriptors_calculation(testdata);
        deallocate_memory_datastruct(testdata);
      }
    }
  }

  // deallocate training data

  if ((int) traindata.data_path.size() > 1) {
    deallocate_memory_datastruct(traindata);
  }

  // deallocate descriptors

  memory->destroy(desc.A);
  memory->destroy(desc.b);
  memory->destroy(desc.c);
  memory->destroy(desc.bd);
  memory->destroy(desc.pd);
  memory->destroy(desc.gd);
  memory->destroy(desc.gdd);
  memory->destroy(desc.gdv);

  // // deallocate neighbor data
  memory->destroy(nb.alist);
  memory->destroy(nb.pairnum);
  memory->destroy(nb.pairnum_cumsum);
  memory->destroy(nb.pairlist);
  memory->destroy(nb.y);
  
  delete fastpodptr;
}

int FitPOD::read_data_file(double *fitting_weights, std::string &file_format,
                           std::string &file_extension, std::string &env_path,
                           std::string &test_path, std::string &training_path,
                           std::string &filenametag, const std::string &data_file,
                           std::string &group_weight_type,
                           std::unordered_map<std::string, double> &we_map,
                           std::unordered_map<std::string, double> &wf_map,
                           std::unordered_map<std::string, double> &ws_map)
{
  int precision = traindata.precision;

  std::string datafilename = data_file;
  SafeFilePtr fpdata;
  if (comm->me == 0) {

    fpdata = utils::open_potential(datafilename, lmp, nullptr);
    if (fpdata == nullptr)
      error->one(FLERR, "Cannot open training data file {}: ", datafilename, utils::getsyserror());
  }

  // loop through lines of training data file and parse keywords

  char line[MAXLINE], *ptr;
  int eof = 0;
  while (true) {
    if (comm->me == 0) {
      ptr = fgets(line, MAXLINE, fpdata);
      if (ptr == nullptr) {
        eof = 1;
      }
    }
    MPI_Bcast(&eof, 1, MPI_INT, 0, world);
    if (eof) break;
    MPI_Bcast(line, MAXLINE, MPI_CHAR, 0, world);

    // words = ptrs to all words in line
    // strip single and double quotes from words

    std::vector<std::string> words;
    try {
      words = Tokenizer(utils::trim_comment(line), "\"' \t\n\r\f").as_vector();
    } catch (TokenizerException &) {
      // ignore
    }

    if (words.empty()) continue;

    auto keywd = words[0];

    if (words.size() != 2) error->one(FLERR, "Improper POD data file.", utils::getsyserror());

    // settings for fitting weights

    if (keywd == "fitting_weight_energy")
      fitting_weights[0] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "fitting_weight_force")
      fitting_weights[1] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "fitting_weight_stress")
      fitting_weights[2] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "error_analysis_for_training_data_set")
      fitting_weights[3] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "error_analysis_for_test_data_set")
      fitting_weights[4] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "energy_force_calculation_for_training_data_set")
      fitting_weights[5] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "energy_force_calculation_for_test_data_set")
      fitting_weights[6] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "fraction_training_data_set")
      fitting_weights[7] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "fraction_test_data_set")
      fitting_weights[8] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "randomize_training_data_set")
      fitting_weights[9] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "randomize_test_data_set")
      fitting_weights[10] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "fitting_regularization_parameter")
      fitting_weights[11] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "fitting_weight_kappa")
      fitting_weights[12] = utils::numeric(FLERR,words[1],false,lmp);
    if (keywd == "energy_weighting_scheme")
      fitting_weights[13] = utils::numeric(FLERR,words[1],false,lmp); // 0=legacy, 1=pace, 2=flatE+paceF
    if (keywd == "energy_weight_shift")
      fitting_weights[14] = utils::numeric(FLERR,words[1],false,lmp); // ΔE
    if (keywd == "force_weight_shift")
      fitting_weights[15] = utils::numeric(FLERR,words[1],false,lmp); // ΔF
    if (keywd == "zero_force_tol")
      fitting_weights[16] = utils::numeric(FLERR,words[1],false,lmp); // |F|^2 below this = "zero force"
    if (keywd == "zero_force_weight")
      fitting_weights[17] = utils::numeric(FLERR,words[1],false,lmp); // fixed weight for those atoms
    if (keywd == "cluster_smoothing_parameter")
      fitting_weights[18] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "cluster_curvature_penalty")
      fitting_weights[19] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "cluster_slope_penalty")
      fitting_weights[20] = utils::numeric(FLERR, words[1], false, lmp);
    if (keywd == "cluster_min_spacing_fraction") {
      fitting_weights[21] = utils::numeric(FLERR, words[1], false, lmp);
      if ((fitting_weights[21] < 0.0) || (fitting_weights[21] > 1.0))
        error->all(FLERR, "cluster_min_spacing_fraction must be between 0 and 1");
    }
    if (keywd == "precision_for_pod_coefficients")
      precision = utils::inumeric(FLERR, words[1], false, lmp);
    if (keywd == "save_pod_descriptors")
      save_descriptors = utils::inumeric(FLERR, words[1], false, lmp);
    if (keywd == "compute_pod_descriptors")
      compute_descriptors = utils::inumeric(FLERR, words[1], false, lmp);
    if (keywd == "kmeans_initialization") {
      if (words[1] == "sequential") kmeans_init = 0;
      else if (words[1] == "quantile") kmeans_init = 1;
      else error->all(FLERR, "Unknown kmeans_initialization {} in POD data file", words[1]);
    }
    if (keywd == "kmeans_max_iterations")
      kmeans_max_iter = utils::inumeric(FLERR, words[1], false, lmp);
    if (keywd == "cluster_min_training_configs")
      cluster_min_configs = utils::inumeric(FLERR, words[1], false, lmp);

    // other settings

    if (keywd == "file_format") file_format = words[1];
    if (keywd == "file_extension") file_extension = words[1];
    if (keywd == "path_to_training_data_set") training_path = words[1];
    if (keywd == "path_to_test_data_set") test_path = words[1];
    if (keywd == "path_to_environment_configuration_set") env_path = words[1];
    if (keywd == "basename_for_output_files") filenametag = words[1];

    // group weight table
    if (keywd == "group_weights") group_weight_type = words[1];
    if (std::strcmp(group_weight_type.c_str(), "table") == 0) {
      // Read the table as a hash map.
      // Get next line.
      if (comm->me == 0) {
        ptr = fgets(line, MAXLINE, fpdata);
        if (ptr == nullptr) eof = 1;
      }
      MPI_Bcast(&eof, 1, MPI_INT, 0, world);
      if (eof) break;
      MPI_Bcast(line, MAXLINE, MPI_CHAR, 0, world);
      // Tokenize.
      try {
        words = Tokenizer(utils::trim_comment(line), "\"' \t\n\r\f").as_vector();
      } catch (TokenizerException &) {
        // ignore
      }
      int numwords = words.size();

      // Group table columns: name, ew, fw, sw (optional)
      while ((numwords == 3) || (numwords == 4)) {

        // Insert in map.
        we_map[words[0]] = utils::numeric(FLERR, words[1], false, lmp);
        wf_map[words[0]] = utils::numeric(FLERR, words[2], false, lmp);
        if (numwords == 4) ws_map[words[0]] = utils::numeric(FLERR, words[3], false, lmp);

        // Get next line.
        if (comm->me == 0) {
          ptr = fgets(line, MAXLINE, fpdata);
          if (ptr == nullptr) eof = 1;
        }
        MPI_Bcast(&eof, 1, MPI_INT, 0, world);
        if (eof) break;
        MPI_Bcast(line, MAXLINE, MPI_CHAR, 0, world);
        // Tokenize.
        try {
          words = Tokenizer(utils::trim_comment(line), "\"' \t\n\r\f").as_vector();
        } catch (TokenizerException &) {
          // ignore
        }
        numwords = words.size();
      }
    }
  }

  if (comm->me == 0) {
    utils::logmesg(lmp, "**************** Begin of Data File ****************\n");
    utils::logmesg(lmp, "file format: {}\n", file_format);
    utils::logmesg(lmp, "file extension: {}\n", file_extension);
    utils::logmesg(lmp, "path to training data set: {}\n", training_path);
    utils::logmesg(lmp, "path to test data set: {}\n", test_path);
    utils::logmesg(lmp, "path to environment configuration set: {}\n", env_path);
    utils::logmesg(lmp, "basename for output files: {}\n", filenametag);
    utils::logmesg(lmp, "training fraction: {}\n", fitting_weights[7]);
    utils::logmesg(lmp, "test fraction: {}\n", fitting_weights[8]);
    utils::logmesg(lmp, "randomize training data set: {}\n", fitting_weights[9]);
    utils::logmesg(lmp, "randomize test data set: {}\n", fitting_weights[10]);
    utils::logmesg(lmp, "error analysis for training data set: {}\n", fitting_weights[3]);
    utils::logmesg(lmp, "error analysis for test data set: {}\n", fitting_weights[4]);
    utils::logmesg(lmp, "energy/force calculation for training data set: {}\n", fitting_weights[5]);
    utils::logmesg(lmp, "energy/force calculation for test data set: {}\n", fitting_weights[6]);
    utils::logmesg(lmp, "fitting weight for energy: {}\n", fitting_weights[0]);
    utils::logmesg(lmp, "fitting weight for force: {}\n", fitting_weights[1]);
    utils::logmesg(lmp, "fitting weight for stress: {}\n", fitting_weights[2]);
    utils::logmesg(lmp, "fitting_regularization_parameter: {}\n", fitting_weights[11]);
    utils::logmesg(lmp, "fitting_weight_kappa: {}\n", fitting_weights[12]);
    utils::logmesg(lmp, "energy_weighting_scheme: {}\n", fitting_weights[13]);
    utils::logmesg(lmp, "energy_weight_shift: {}\n", fitting_weights[14]);
    utils::logmesg(lmp, "force_weight_shift: {}\n", fitting_weights[15]);
    utils::logmesg(lmp, "zero_force_tol: {}\n", fitting_weights[16]);
    utils::logmesg(lmp, "zero_force_weight: {}\n", fitting_weights[17]);
    utils::logmesg(lmp, "cluster_smoothing_parameter: {}\n", fitting_weights[18]);
    utils::logmesg(lmp, "cluster_curvature_penalty: {}\n", fitting_weights[19]);
    utils::logmesg(lmp, "cluster_slope_penalty: {}\n", fitting_weights[20]);
    utils::logmesg(lmp, "cluster_min_spacing_fraction: {}\n", fitting_weights[21]);
    utils::logmesg(lmp, "kmeans_initialization: {}\n", kmeans_init ? "quantile" : "sequential");
    utils::logmesg(lmp, "kmeans_max_iterations: {}\n", kmeans_max_iter);
    utils::logmesg(lmp, "cluster_min_training_configs: {}\n", cluster_min_configs);
    utils::logmesg(lmp, "save pod descriptors: {}\n", save_descriptors);
    utils::logmesg(lmp, "compute pod descriptors: {}\n", compute_descriptors);
    utils::logmesg(lmp, "**************** End of Data File ****************\n");
  }

  return precision;
}

void FitPOD::get_exyz_files(std::vector<std::string> &files, std::vector<std::string> &group_names,
                            const std::string &datapath, const std::string &extension)
{
  auto allfiles = platform::list_directory(datapath);
  std::sort(allfiles.begin(), allfiles.end());
  for (const auto &fname : allfiles) {
    if (utils::strmatch(fname, fmt::format(".*\\.{}$", extension))) {
      files.push_back(datapath + platform::filepathsep + fname); // NOLINT
      int start_pos_erase = fname.find(extension) - 1;
      std::string substr = fname.substr(0, start_pos_erase);
      group_names.push_back(substr);
    }
  }
}

int FitPOD::get_number_atom_exyz(std::vector<int> &num_atom, int &num_atom_sum, std::string file)
{
  std::string filename = std::move(file);
  SafeFilePtr fp;
  if (comm->me == 0) {
    fp = utils::open_potential(filename, lmp, nullptr);
    if (fp == nullptr)
      error->one(FLERR, "Cannot open POD coefficient file {}: ", filename, utils::getsyserror());
  }

  char line[MAXLINE], *ptr;
  int eof = 0;
  int num_configs = 0;
  num_atom_sum = 0;

  // loop over all lines of this xyz file and extract number of atoms and number of configs

  while (true) {
    if (comm->me == 0) {
      ptr = fgets(line, MAXLINE, fp);
      if (ptr == nullptr) {
        eof = 1;
      }
    }
    MPI_Bcast(&eof, 1, MPI_INT, 0, world);
    if (eof) break;
    MPI_Bcast(line, MAXLINE, MPI_CHAR, 0, world);

    // words = ptrs to all words in line
    // strip single and double quotes from words

    std::vector<std::string> words;
    try {
      words = Tokenizer(utils::trim_comment(line), "\"' \t\n\r\f").as_vector();
    } catch (TokenizerException &) {
      // ignore
    }

    if (words.empty()) continue;

    int natom;
    if (words.size() == 1) {
      natom = utils::inumeric(FLERR, words[0], false, lmp);
      num_atom.push_back(natom);
      num_configs += 1;
      num_atom_sum += natom;
    }
  }
  return num_configs;
}

int FitPOD::get_number_atoms(std::vector<int> &num_atom, std::vector<int> &num_atom_sum,
                             std::vector<int> &num_config, std::vector<std::string> training_files)
{
  int nfiles = training_files.size();    // number of files
  int d, n;

  for (int i = 0; i < nfiles; i++) {
    d = get_number_atom_exyz(num_atom, n, training_files[i]);
    num_config.push_back(d);
    num_atom_sum.push_back(n);
  }

  int num_atom_all = 0;
  for (auto i : num_atom) num_atom_all += i;

  return num_atom_all;
}

void FitPOD::read_exyz_file(double *lattice, double *stress, double *energy, double *we, double *wf,
                            double *ws, int *hasstress, double *pos, double *forces,
                            int *atomtype, std::string file, std::vector<std::string> species,
                            double we_group, double wf_group, double ws_group)
{

  std::string filename = std::move(file);
  SafeFilePtr fp;
  if (comm->me == 0) {
    fp = utils::open_potential(filename, lmp, nullptr);
    if (fp == nullptr)
      error->one(FLERR, "Cannot open POD coefficient file {}: ", filename, utils::getsyserror());
  }

  char line[MAXLINE], *ptr;
  int eof = 0;
  int cfi = 0;
  int nat = 0;
  int ns = species.size();

  // loop over all lines of this xyz file and extract training data

  while (true) {
    if (comm->me == 0) {
      ptr = fgets(line, MAXLINE, fp);
      if (ptr == nullptr) {
        eof = 1;
      }
    }
    MPI_Bcast(&eof, 1, MPI_INT, 0, world);
    if (eof) break;
    MPI_Bcast(line, MAXLINE, MPI_CHAR, 0, world);

    // words = ptrs to all words in line
    // strip single and double quotes from words

    std::vector<std::string> words;
    try {
      words = Tokenizer(utils::trim_comment(line), "\"' \t\n\r\f").as_vector();
    } catch (TokenizerException &) {
      // ignore
    }

    if (words.empty()) continue;

    ValueTokenizer text(utils::trim_comment(line), "\"' \t\n\r\f");
    if (text.contains("attice")) {

      // find the word containing "lattice"

      auto it = std::find_if(words.begin(), words.end(), [](const std::string &str) {
        return str.find("attice") != std::string::npos;
      });

      // get index of element from iterator

      int index = std::distance(words.begin(), it);

      if (words[index].find('=') != std::string::npos) {

        // lattice numbers start at index + 1

        for (int k = 0; k < 9; k++) {
          lattice[k + 9 * cfi] = utils::numeric(FLERR, words[index + 1 + k], false, lmp);
        }
      } else {

        // lattice numbers start at index + 2

        for (int k = 0; k < 9; k++) {
          lattice[k + 9 * cfi] = utils::numeric(FLERR, words[index + 2 + k], false, lmp);
        }
      }

      if (compute_descriptors == 0) {

        // find the word containing "energy"

        it = std::find_if(words.begin(), words.end(), [](const std::string &str) {
          return str.find("nergy") != std::string::npos;
        });

        // get index of element from iterator

        index = std::distance(words.begin(), it);

        if (words[index].find('=') != std::string::npos) {

          // energy is after "=" inside this string

          std::size_t found = words[index].find('=');
          energy[cfi] = utils::numeric(FLERR, words[index].substr(found + 1), false, lmp);
        } else {

          // energy is at index + 2

          energy[cfi] = utils::numeric(FLERR, words[index + 2], false, lmp);
        }

        // find the word containing "stress"

        it = std::find_if(words.begin(), words.end(), [](const std::string &str) {
          return str.find("tress") != std::string::npos;
        });

        // get index of element from iterator

        index = std::distance(words.begin(), it);

        for (int k = 0; k < 9; k++) stress[k + 9 * cfi] = 0.0;
        hasstress[cfi] = 0;
        if (index < std::distance(words.begin(), words.end())) {
          hasstress[cfi] = 1;
          if (words[index].find('=') != std::string::npos) {

            // stress numbers start at index + 1

            for (int k = 0; k < 9; k++) {
              stress[k + 9 * cfi] = utils::numeric(FLERR, words[index + 1 + k], false, lmp);
            }
          } else {

            // stress numbers start at index + 2

            for (int k = 0; k < 9; k++) {
              stress[k + 9 * cfi] = utils::numeric(FLERR, words[index + 2 + k], false, lmp);
            }
          }
        }
      }

      // set fitting weights for this config

      we[cfi] = we_group;
      wf[cfi] = wf_group;
      ws[cfi] = ws_group;

      cfi += 1;
    }

    // loop over atoms

    else if (words.size() > 1) {

      for (int ii = 0; ii < ns; ii++)
        if (species[ii] == words[0]) atomtype[nat] = ii + 1;

      if (compute_descriptors > 0) {
        for (int k = 0; k < 3; k++)
          pos[k + 3 * nat] = utils::numeric(FLERR, words[1 + k], false, lmp);
      } else {
        for (int k = 0; k < 6; k++) {
          if (k <= 2) pos[k + 3 * nat] = utils::numeric(FLERR, words[1 + k], false, lmp);
          if (k > 2) forces[k - 3 + 3 * nat] = utils::numeric(FLERR, words[1 + k], false, lmp);
        }
      }

      nat += 1;
    }
  }
}

void FitPOD::get_data(datastruct &data, const std::vector<std::string> &species)
{
  get_exyz_files(data.data_files, data.group_names, data.data_path, data.file_extension);

  if (data.data_files.empty())
    error->all(FLERR,
               "Cannot fit potential without data files. The data paths may not be valid. Please "
               "check the data paths in the POD data file.");

  data.num_atom_sum =
      get_number_atoms(data.num_atom, data.num_atom_each_file, data.num_config, data.data_files);
  data.num_config_sum = data.num_atom.size();

  int n = data.num_config_sum;
  memory->create(data.lattice, 9 * n, "fitpod:lattice");
  memory->create(data.stress, 9 * n, "fitpod:stress");
  memory->create(data.energy, n, "fitpod:energy");
  // Group weights have same size as energy.
  memory->create(data.we, n, "fitpod:we");
  memory->create(data.wf, n, "fitpod:wf");
  memory->create(data.ws, n, "fitpod:ws");
  memory->create(data.hasstress, n, "fitpod:hasstress");
  for (int i = 0; i < n; i++) {
    data.hasstress[i] = 0;
    for (int k = 0; k < 9; k++) data.stress[k + 9 * i] = 0.0;
  }

  n = data.num_atom_sum;
  memory->create(data.position, 3 * n, "fitpod:position");
  memory->create(data.force, 3 * n, "fitpod:force");
  memory->create(data.atomtype, n, "fitpod:atomtype");

  double we_group, wf_group, ws_group;    // group weights
  int nfiles = data.data_files.size();    // number of files
  int nconfigs = 0;
  int natoms = 0;
  for (int i = 0; i < nfiles; i++) {
    std::string group_name = data.group_names[i];
    // If weight maps have this group, assign weight based on map.
    // Else assign weight based on global value.
    if (data.we_map.find(group_name) != data.we_map.end()) {
      we_group = data.we_map[group_name];
      wf_group = data.wf_map[group_name];
    } else {
      we_group = data.fitting_weights[0];
      wf_group = data.fitting_weights[1];
    }
    if (data.ws_map.find(group_name) != data.ws_map.end())
      ws_group = data.ws_map[group_name];
    else
      ws_group = data.fitting_weights[2];
    //utils::logmesg(lmp, "Read xyz file: {}\n", group_name);
    read_exyz_file(&data.lattice[9 * nconfigs], &data.stress[9 * nconfigs], &data.energy[nconfigs],
                   &data.we[nconfigs], &data.wf[nconfigs], &data.ws[nconfigs],
                   &data.hasstress[nconfigs], &data.position[3 * natoms], &data.force[3 * natoms],
                   &data.atomtype[natoms], data.data_files[i], species, we_group, wf_group,
                   ws_group);

    // all-zero stress tensors: a) not computed, or b) isolated system (stress follows from forces)

    if ((ws_group > 0.0) && (compute_descriptors == 0) && (comm->me == 0)) {
      int nzero = 0;
      for (int ci = nconfigs; ci < nconfigs + data.num_config[i]; ci++) {
        if (!data.hasstress[ci]) continue;
        int allzero = 1;
        for (int k = 0; k < 9; k++)
          if (data.stress[k + 9 * ci] != 0.0) allzero = 0;
        nzero += allzero;
      }
      if (nzero > 0)
        error->warning(FLERR,
                       "{} configurations in group {} have a stress tensor that is exactly zero. "
                       "If the stress was not computed (e.g. for molecules in vacuum), set the "
                       "stress weight of this group to 0",
                       nzero, group_name);
    }
    nconfigs += data.num_config[i];
    natoms += data.num_atom_each_file[i];
  }

  int len = data.num_atom.size();
  data.num_atom_min = podArrayMin(data.num_atom.data(), len);
  data.num_atom_max = podArrayMax(data.num_atom.data(), len);
  data.num_atom_cumsum.resize(len + 1);
  podCumsum(data.num_atom_cumsum.data(), data.num_atom.data(), len + 1);

  data.num_config_cumsum.resize(nfiles + 1);
  podCumsum(data.num_config_cumsum.data(), data.num_config.data(), nfiles + 1);

  // convert all structures to triclinic system

  constexpr int DIM = 3;
  double Qmat[DIM * DIM];
  for (int ci = 0; ci < len; ci++) {
    int natom = data.num_atom[ci];
    int natom_cumsum = data.num_atom_cumsum[ci];
    double *x = &data.position[DIM * natom_cumsum];
    double *f = &data.force[DIM * natom_cumsum];
    double *lattice = &data.lattice[9 * ci];
    double *a1 = &lattice[0];
    double *a2 = &lattice[3];
    double *a3 = &lattice[6];

    matrix33_inverse(Qmat, a1, a2, a3);
    triclinic_lattice_conversion(a1, a2, a3, a1, a2, a3);
    matrix33_multiplication(Qmat, lattice, Qmat, DIM);
    matrix33_multiplication(x, Qmat, x, natom);
    matrix33_multiplication(f, Qmat, f, natom);

    // rotate stress tensor: S' = Q S Q^T

    double *s = &data.stress[9 * ci];
    double QS[9];
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) {
        QS[3 * a + b] = 0.0;
        for (int c = 0; c < 3; c++) QS[3 * a + b] += Qmat[a + 3 * c] * s[3 * c + b];
      }
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) {
        s[3 * a + b] = 0.0;
        for (int c = 0; c < 3; c++) s[3 * a + b] += QS[3 * a + c] * Qmat[b + 3 * c];
      }
  }

  size_t maxname = 9;
  for (const auto &fname : data.data_files) maxname = MAX(maxname, fname.size());
  maxname -= data.data_path.size() + 1;
  const std::string sepline(maxname + 24 + 15 + 13 + 12 + 13 + 16, '-');
  if (comm->me == 0)
    utils::logmesg(lmp, "{}\n {:^{}} | number of configurations | number of atoms | energy weight | force weight | virial weight \n{}\n", sepline, "data file", maxname, sepline);
  int i = 0;
  for (const auto &fname : data.data_files) {
    std::string filename = fname.substr(data.data_path.size() + 1);
    data.filenames.push_back(filename);
    std::string group_name = data.group_names[i];
    if (data.we_map.find(group_name) != data.we_map.end()) {
      we_group = data.we_map[group_name];
      wf_group = data.wf_map[group_name];
    } else {
      we_group = data.fitting_weights[0];
      wf_group = data.fitting_weights[1];
    }
    if (data.ws_map.find(group_name) != data.ws_map.end())
      ws_group = data.ws_map[group_name];
    else
      ws_group = data.fitting_weights[2];
    if (comm->me == 0)
      utils::logmesg(lmp, " {:<{}} | {:>24} | {:>15} | {:>13} | {:>12} | {:>13}\n", filename, maxname,
                     data.num_config[i], data.num_atom_each_file[i], we_group, wf_group, ws_group);
    ++i;
  }

  if (comm->me == 0) {
    utils::logmesg(lmp, "{}\n", sepline);
    utils::logmesg(lmp, "number of files: {}\n", data.data_files.size());
    utils::logmesg(lmp, "number of configurations in all files: {}\n", data.num_config_sum);
    utils::logmesg(lmp, "number of atoms in all files: {}\n", data.num_atom_sum);
    utils::logmesg(lmp, "minimum number of atoms: {}\n", data.num_atom_min);
    utils::logmesg(lmp, "maximum number of atoms: {}\n", data.num_atom_max);
  }
}

std::vector<int> FitPOD::linspace(int start_in, int end_in, int num_in)
{

  std::vector<int> linspaced;

  auto start = static_cast<double>(start_in);
  auto end = static_cast<double>(end_in);
  auto num = static_cast<double>(num_in);

  int elm;

  if (num == 0) { return linspaced; }
  if (num == 1) {
    elm = (int) std::round(start);
    linspaced.push_back(elm);
    return linspaced;
  }

  double delta = (end - start) / (num - 1);

  for (int i = 0; i < num - 1; ++i) {
    elm = (int) std::round(start + delta * i);
    linspaced.push_back(elm);
  }

  elm = (int) std::round(end);
  linspaced.push_back(elm);

  return linspaced;
}

std::vector<int> FitPOD::shuffle(int start_in, int end_in, int num_in)
{
  int sz = end_in - start_in + 1;
  std::vector<int> myvector(sz);

  for (int i = 0; i < sz; i++) myvector[i] = start_in + i;

  //unsigned seed = (unsigned) platform::walltime()*1.0e9;
  //std::shuffle (myvector.begin(), myvector.end(), std::default_random_engine(seed));
  std::shuffle(myvector.begin(), myvector.end(), std::random_device());

  std::vector<int> shuffle_vec(num_in);
  for (int i = 0; i < num_in; i++) shuffle_vec[i] = myvector[i];

  return shuffle_vec;
}

std::vector<int> FitPOD::select(int n, double fraction, int randomize)
{
  std::vector<int> selected;

  int m = (int) std::round(n * fraction);
  m = MAX(m, 1);

  selected = (randomize == 1) ? shuffle(1, n, m) : linspace(1, n, m);

  return selected;
}

void FitPOD::select_data(datastruct &newdata, const datastruct &data)
{
  double fraction = data.fraction;
  int randomize = data.randomize;

  if (comm->me == 0) {
    if (randomize == 1)
      utils::logmesg(lmp, "Select {} fraction of the data set at random using shuffle\n",
                     data.fraction);
    else
      utils::logmesg(lmp, "Select {} fraction of the data set deterministically using linspace\n",
                     data.fraction);
  }

  int nfiles = data.data_files.size();    // number of files
  std::vector<std::vector<int>> selected(nfiles);

  newdata.num_config.resize(nfiles);
  newdata.num_config_cumsum.resize(nfiles + 1);
  newdata.num_atom_each_file.resize(nfiles);

  for (int file = 0; file < nfiles; file++) {
    int nconfigs = data.num_config[file];
    selected[file] = select(nconfigs, fraction, randomize);
    int ns = (int) selected[file].size();    // number of selected configurations

    newdata.num_config[file] = ns;
    int num_atom_sum = 0;
    for (int ii = 0; ii < ns; ii++) {    // loop over each selected configuration in a file
      int ci = data.num_config_cumsum[file] + selected[file][ii] - 1;
      int natom = data.num_atom[ci];
      newdata.num_atom.push_back(natom);
      num_atom_sum += natom;
    }
    newdata.num_atom_each_file[file] = num_atom_sum;
  }
  int len = newdata.num_atom.size();
  newdata.num_atom_min = podArrayMin(newdata.num_atom.data(), len);
  newdata.num_atom_max = podArrayMax(newdata.num_atom.data(), len);
  newdata.num_atom_cumsum.resize(len + 1);
  podCumsum(newdata.num_atom_cumsum.data(), newdata.num_atom.data(), len + 1);
  newdata.num_atom_sum = newdata.num_atom_cumsum[len];
  podCumsum(newdata.num_config_cumsum.data(), newdata.num_config.data(), nfiles + 1);
  newdata.num_config_sum = newdata.num_atom.size();

  int n = newdata.num_config_sum;
  memory->create(newdata.lattice, 9 * n, "fitpod:newdata_lattice");
  memory->create(newdata.stress, 9 * n, "fitpod:newdata_stress");
  memory->create(newdata.energy, n, "fitpod:newdata_energy");
  // Group weights have same size as energy.
  memory->create(newdata.we, n, "fitpod:we");
  memory->create(newdata.wf, n, "fitpod:wf");
  memory->create(newdata.ws, n, "fitpod:ws");
  memory->create(newdata.hasstress, n, "fitpod:hasstress");

  n = newdata.num_atom_sum;
  memory->create(newdata.position, 3 * n, "fitpod:newdata_position");
  memory->create(newdata.force, 3 * n, "fitpod:newdata_force");
  memory->create(newdata.atomtype, n, "fitpod:newdata_atomtype");

  int cn = 0;
  int dim = 3;
  for (int file = 0; file < nfiles; file++) {
    int ns = (int) selected[file].size();    // number of selected configurations
    for (int ii = 0; ii < ns; ii++) {        // loop over each selected configuration in a file
      int ci = data.num_config_cumsum[file] + selected[file][ii] - 1;
      int natom = data.num_atom[ci];
      int natom_cumsum = data.num_atom_cumsum[ci];

      int natomnew = newdata.num_atom[cn];
      int natomnew_cumsum = newdata.num_atom_cumsum[cn];

      if (natom != natomnew)
        error->all(
            FLERR,
            "number of atoms in the new data set must be the same as that in the old data set.");

      int *atomtype = &data.atomtype[natom_cumsum];
      double *position = &data.position[dim * natom_cumsum];
      double *force = &data.force[dim * natom_cumsum];

      newdata.energy[cn] = data.energy[ci];
      newdata.we[cn] = data.we[ci];
      newdata.wf[cn] = data.wf[ci];
      newdata.ws[cn] = data.ws[ci];
      newdata.hasstress[cn] = data.hasstress[ci];
      for (int j = 0; j < 9; j++) {
        newdata.stress[j + 9 * cn] = data.stress[j + 9 * ci];
        newdata.lattice[j + 9 * cn] = data.lattice[j + 9 * ci];
      }

      for (int na = 0; na < natom; na++) {
        newdata.atomtype[na + natomnew_cumsum] = atomtype[na];
        for (int j = 0; j < dim; j++) {
          newdata.position[j + 3 * na + dim * natomnew_cumsum] = position[j + 3 * na];
          newdata.force[j + 3 * na + dim * natomnew_cumsum] = force[j + 3 * na];
        }
      }
      cn += 1;
    }
  }

  data.copydatainfo(newdata);
  size_t maxname = 9;
  for (const auto &fname : data.data_files) maxname = MAX(maxname, fname.size());
  maxname -= data.data_path.size() + 1;

  if (comm->me == 0)
    utils::logmesg(lmp,
                   "{:-<{}}\n {:^{}} | # configs (selected) | # atoms (selected) "
                   "| # configs (original) | # atoms (original)\n{:-<{}}\n",
                   "", maxname + 90, "data_file", maxname, "", maxname + 90);
  for (int i = 0; i < (int) newdata.data_files.size(); i++) {
    std::string filename =
        newdata.data_files[i].substr(newdata.data_path.size() + 1, newdata.data_files[i].size());
    newdata.filenames.emplace_back(filename.c_str());
    if (comm->me == 0)
      utils::logmesg(
          lmp, " {:<{}} |       {:>8}       |      {:>8}      |       {:>8}       |     {:>8}\n",
          newdata.filenames[i], maxname, newdata.num_config[i], newdata.num_atom_each_file[i],
          data.num_config[i], data.num_atom_each_file[i]);
  }
  if (comm->me == 0) {
    utils::logmesg(lmp, "{:-<{}}\nnumber of files: {}\n", "", maxname + 90,
                   newdata.data_files.size());
    utils::logmesg(lmp,
                   "number of configurations in all files (selected and original): {} and {}\n",
                   newdata.num_config_sum, data.num_config_sum);
    utils::logmesg(lmp, "number of atoms in all files (selected and original: {} and {}\n",
                   newdata.num_atom_sum, data.num_atom_sum);
  }
}

void FitPOD::read_data_files(const std::string &data_file, const std::vector<std::string> &species)
{
  datastruct data;

  // read data input file to datastruct

  data.precision =
      read_data_file(data.fitting_weights, data.file_format, data.file_extension, envdata.data_path,
                     testdata.data_path, data.data_path, data.filenametag, data_file,
                     data.group_weight_type, data.we_map, data.wf_map, data.ws_map);

  data.training_analysis = (int) data.fitting_weights[3];
  data.test_analysis = (int) data.fitting_weights[4];
  data.training_calculation = (int) data.fitting_weights[5];
  data.test_calculation = (int) data.fitting_weights[6];
  data.fraction = data.fitting_weights[7];
  data.randomize = (int) data.fitting_weights[9];

  data.copydatainfo(traindata);

  if (data.fraction >= 1.0) {
    if (comm->me == 0)
      utils::logmesg(lmp, "**************** Begin of Training Data Set ****************\n");
    if (traindata.data_path.size() > 1)
      get_data(traindata, species);
    else
      error->all(FLERR, "data set is not found");
    if (comm->me == 0)
      utils::logmesg(lmp, "**************** End of Training Data Set ****************\n");
  } else {
    if (comm->me == 0)
      utils::logmesg(lmp, "**************** Begin of Training Data Set ****************\n");
    if (data.data_path.size() > 1)
      get_data(data, species);
    else
      error->all(FLERR, "data set is not found");
    if (comm->me == 0)
      utils::logmesg(lmp, "**************** End of Training Data Set ****************\n");

    if (comm->me == 0)
      utils::logmesg(lmp, "**************** Begin of Select Training Data Set ****************\n");
    select_data(traindata, data);
    if (comm->me == 0)
      utils::logmesg(lmp, "**************** End of Select Training Data Set ****************\n");

    deallocate_memory_datastruct(data);
  }

  testdata.fraction = traindata.fitting_weights[8];
  testdata.test_analysis = traindata.test_analysis;
  testdata.filenametag = traindata.filenametag;

  if (((int) envdata.data_path.size() > 1)) {
    envdata.filenametag = traindata.filenametag;
    envdata.file_format = traindata.file_format;
    envdata.file_extension = traindata.file_extension;
    int tmp = compute_descriptors;
    compute_descriptors = 1;
    if (comm->me == 0)
      utils::logmesg(lmp,
                     "**************** Begin of Environment Configuration Set ****************\n");
    get_data(envdata, species);
    if (comm->me == 0)
      utils::logmesg(lmp,
                     "**************** End of Environment Configuration Set ****************\n");
    compute_descriptors = tmp;
  }

  if ((testdata.data_path == traindata.data_path) && (testdata.fraction == 1.0) &&
      (traindata.fraction == 1.0)) {
    testdata.data_path = traindata.data_path;
  } else if (((int) testdata.data_path.size() > 1) && (testdata.fraction > 0) &&
             (testdata.test_analysis)) {
    testdata.training = 0;
    testdata.file_format = traindata.file_format;
    testdata.file_extension = traindata.file_extension;
    testdata.training_analysis = traindata.training_analysis;
    testdata.training_calculation = traindata.training_calculation;
    testdata.test_calculation = traindata.test_calculation;
    testdata.randomize = (int) traindata.fitting_weights[10];

    if (testdata.fraction >= 1.0) {
      if (comm->me == 0)
        utils::logmesg(lmp, "**************** Begin of Test Data Set ****************\n");
      get_data(testdata, species);
      if (comm->me == 0)
        utils::logmesg(lmp, "**************** End of Test Data Set ****************\n");
    } else {
      datastruct datatm;
      testdata.copydatainfo(datatm);

      if (comm->me == 0)
        utils::logmesg(lmp, "**************** Begin of Test Data Set ****************\n");
      get_data(datatm, species);
      if (comm->me == 0)
        utils::logmesg(lmp, "**************** End of Test Data Set ****************\n");

      if (comm->me == 0)
        utils::logmesg(lmp, "**************** Begin of Select Test Data Set ****************\n");
      select_data(testdata, datatm);
      if (comm->me == 0)
        utils::logmesg(lmp, "**************** End of Select Test Data Set ****************\n");

      deallocate_memory_datastruct(datatm);
    }
  } else {
    testdata.data_path = traindata.data_path;
  }
}

int FitPOD::latticecoords(double *y, int *alist, double *x, double *a1, double *a2, double *a3,
                          double rcutmax, int *pbc, int nx)
{
  int m = 0, n = 0, p = 0;
  if (pbc[0] == 1) m = (int) ceil(rcutmax / a1[0]);
  if (pbc[1] == 1) n = (int) ceil(rcutmax / a2[1]);
  if (pbc[2] == 1) p = (int) ceil(rcutmax / a3[2]);

  // index for the center lattice

  int ind = m + (2 * m + 1) * n + (2 * m + 1) * (2 * n + 1) * p;

  // number of lattices

  int nl = (2 * m + 1) * (2 * n + 1) * (2 * p + 1);

  for (int j = 0; j < 3 * nx; j++) y[j] = x[j];
  int q = nx;

  for (int i = 0; i < (2 * p + 1); i++)
    for (int j = 0; j < (2 * n + 1); j++)
      for (int k = 0; k < (2 * m + 1); k++) {
        int ii = k + (2 * m + 1) * j + (2 * m + 1) * (2 * n + 1) * i;
        if (ii != ind) {
          double x0 = a1[0] * (k - m) + a2[0] * (j - n) + a3[0] * (i - p);
          double x1 = a1[1] * (k - m) + a2[1] * (j - n) + a3[1] * (i - p);
          double x2 = a1[2] * (k - m) + a2[2] * (j - n) + a3[2] * (i - p);
          for (int jj = 0; jj < nx; jj++) {
            y[0 + 3 * q] = x0 + x[0 + 3 * jj];
            y[1 + 3 * q] = x1 + x[1 + 3 * jj];
            y[2 + 3 * q] = x2 + x[2 + 3 * jj];
            q++;
          }
        }
      }

  for (int i = 0; i < nl; i++)
    for (int j = 0; j < nx; j++) alist[j + nx * i] = j;

  return nl;
}

int FitPOD::podneighborlist(int *neighlist, int *numneigh, double *r, double **rcutsq, 
                            int *atomtype, int *alist, int nx, int N, int dim, int nelements)
{
  int k = 0;
  for (int i = 0; i < nx; i++) {
    double *ri = &r[i * dim];
    int inc = 0;
    int itype = atomtype[i] - 1;
    for (int j = 0; j < N; j++) {
      double *rj = &r[j * dim];
      double rijsq = (ri[0] - rj[0]) * (ri[0] - rj[0]) + 
                     (ri[1] - rj[1]) * (ri[1] - rj[1]) + 
                     (ri[2] - rj[2]) * (ri[2] - rj[2]);
      
      int jtype = atomtype[alist[j]] - 1;
      
      if ((rijsq > SMALL) && (rijsq < rcutsq[itype][jtype])) {
        inc += 1;
        neighlist[k] = j;
        k += 1;
      }
    }
    numneigh[i] = inc;
  }
  return k;
}

int FitPOD::podfullneighborlist(double *y, int *alist, int *neighlist, int *numneigh,
                                int *numneighsum, double *x, double *a1, double *a2, 
                                double *a3, double **rcutsq, int *pbc, int *atomtype, 
                                int nx, int nelements)
{
  int dim = 3, nl = 0, nn = 0;
  
  // maximum cutoff for the neighbor list construction
  // number of lattices
  nl = latticecoords(y, alist, x, a1, a2, a3, fastpodptr->rcutmax, pbc, nx);
  int N = nx * nl;

  // total number of neighbors
  nn = podneighborlist(neighlist, numneigh, y, rcutsq, atomtype, alist, nx, N, dim, nelements);
  podCumsum(numneighsum, numneigh, nx + 1);
  
  return nn;
}

void FitPOD::estimate_memory_neighborstruct(const datastruct &data, int *pbc,
                                            double rcutmax, int nelements)
{
  int dim = 3;
  int natom_max = data.num_atom_max;
  int m = 0, n = 0, p = 0, nl = 0, ny = 0, na = 0, np = 0;

  for (int ci = 0; ci < (int) data.num_atom.size(); ci++) {
    int natom = data.num_atom[ci];
    double *lattice = &data.lattice[9 * ci];
    double *a1 = &lattice[0];
    double *a2 = &lattice[3];
    double *a3 = &lattice[6];
    if (pbc[0] == 1) m = (int) ceil(rcutmax / a1[0]);
    if (pbc[1] == 1) n = (int) ceil(rcutmax / a2[1]);
    if (pbc[2] == 1) p = (int) ceil(rcutmax / a3[2]);

    // number of lattices

    nl = (2 * m + 1) * (2 * n + 1) * (2 * p + 1);
    ny = MAX(ny, dim * natom * nl);
    na = MAX(na, natom * nl);
    np = MAX(np, natom * natom * nl);
  }

  nb.natom_max = MAX(nb.natom_max, natom_max);
  nb.sze = nelements * nelements;
  nb.sza = MAX(nb.sza, na);
  nb.szy = MAX(nb.szy, ny);
  nb.szp = MAX(nb.szp, np);
}

void FitPOD::allocate_memory_neighborstruct()
{
  memory->create(nb.y, nb.szy, "fitpod:nb_y");
  memory->create(nb.alist, nb.sza, "fitpod:nb_alist");
  memory->create(nb.pairnum, nb.natom_max, "fitpod:nb_pairnum");
  memory->create(nb.pairnum_cumsum, nb.natom_max + 1, "fitpod:nb_pairnum_cumsum");
  memory->create(nb.pairlist, nb.szp, "fitpod:nb_pairlist");
}

void FitPOD::allocate_memory_descriptorstruct(int nCoeffAll)
{
  memory->create(desc.bd, nb.natom_max * fastpodptr->Mdesc, "fitpod:desc_ld");
  memory->create(desc.pd, nb.natom_max * fastpodptr->nClusters, "fitpod:desc_ld");
  memory->create(desc.gd, nCoeffAll, "fitpod:desc_gd");
  memory->create(desc.A, nCoeffAll * nCoeffAll, "fitpod:desc_A");
  memory->create(desc.b, nCoeffAll, "fitpod:desc_b");
  memory->create(desc.c, nCoeffAll, "fitpod:desc_c");
  memory->create(desc.gdd, desc.szd, "fitpod:desc_gdd");
  memory->create(desc.gdv, 9 * nCoeffAll, "fitpod:desc_gdv");
  podArraySetValue(desc.A, 0.0, nCoeffAll * nCoeffAll);
  podArraySetValue(desc.b, 0.0, nCoeffAll);
  podArraySetValue(desc.c, 0.0, nCoeffAll);

  if (comm->me == 0) {
    utils::logmesg(lmp, "**************** Begin of Memory Allocation ****************\n");
    utils::logmesg(lmp, "maximum number of atoms in periodic domain: {}\n", nb.natom_max);
    utils::logmesg(lmp, "maximum number of atoms in extended domain: {}\n", nb.sza);
    utils::logmesg(lmp, "maximum number of neighbors in extended domain: {}\n", nb.szp);
    utils::logmesg(lmp, "size of double memory: {}\n", desc.szd);
    utils::logmesg(lmp, "size of descriptor matrix: {} x {}\n", nCoeffAll, nCoeffAll);
    utils::logmesg(lmp, "**************** End of Memory Allocation ****************\n");
  }
}

void FitPOD::deallocate_memory_datastruct(datastruct &data)
{
  memory->destroy(data.lattice);
  memory->destroy(data.energy);
  memory->destroy(data.stress);
  memory->destroy(data.position);
  memory->destroy(data.force);
  memory->destroy(data.atomtype);
  memory->destroy(data.we);
  memory->destroy(data.wf);
  memory->destroy(data.ws);
  memory->destroy(data.hasstress);
}

void FitPOD::estimate_memory_fastpod(const datastruct &data)
{
  int dim = 3;
  int *pbc = fastpodptr->pbc;
  double **rcutsq = fastpodptr->rcutsq;

  int Nij = 0, Nijmax = 0;
  for (int ci = 0; ci < (int) data.num_atom.size(); ci++) {
    int natom = data.num_atom[ci];
    int natom_cumsum = data.num_atom_cumsum[ci];
    int *atomtype = &data.atomtype[natom_cumsum];
    double *x = &data.position[dim * natom_cumsum];
    double *lattice = &data.lattice[9 * ci];
    double *a1 = &lattice[0];
    double *a2 = &lattice[3];
    double *a3 = &lattice[6];

    Nij = podfullneighborlist(nb.y, nb.alist, nb.pairlist, nb.pairnum, nb.pairnum_cumsum, 
                              x, a1, a2, a3, rcutsq, pbc, atomtype, natom, 
                              fastpodptr->nelements);

    Nijmax = MAX(Nijmax, Nij);
  }

  desc.szd = MAX(desc.szd, 3 * Nijmax * fastpodptr->nCoeffAll);
}

void FitPOD::local_descriptors_fastpod(const datastruct &data, int ci, double *gdv)
{
  int dim = 3;
  int *pbc = fastpodptr->pbc;
  double **rcutsq = fastpodptr->rcutsq;

  int natom = data.num_atom[ci];
  int natom_cumsum = data.num_atom_cumsum[ci];
  int *atomtype = &data.atomtype[natom_cumsum];
  double *position = &data.position[dim * natom_cumsum];
  double *lattice = &data.lattice[9 * ci];
  double *a1 = &lattice[0];
  double *a2 = &lattice[3];
  double *a3 = &lattice[6];

  // neighbor list
  podfullneighborlist(nb.y, nb.alist, nb.pairlist, nb.pairnum, nb.pairnum_cumsum, position,
                      a1, a2, a3, rcutsq, pbc, atomtype, natom, fastpodptr->nelements);

  if (desc.nClusters > 1) {
    fastpodptr->descriptors(desc.gd, desc.gdd, desc.bd, desc.pd, nb.y, atomtype, nb.alist,
                            nb.pairlist, nb.pairnum_cumsum, natom, gdv);
  } else {
    fastpodptr->descriptors(desc.gd, desc.gdd, desc.bd, nb.y, atomtype, nb.alist, nb.pairlist,
                            nb.pairnum_cumsum, natom, gdv);
  }
}

void FitPOD::base_descriptors_fastpod(const datastruct &data, int ci)
{
  int dim = 3;
  int *pbc = fastpodptr->pbc;
  double **rcutsq = fastpodptr->rcutsq;

  int natom = data.num_atom[ci];
  int natom_cumsum = data.num_atom_cumsum[ci];
  int *atomtype = &data.atomtype[natom_cumsum];
  double *position = &data.position[dim * natom_cumsum];
  double *lattice = &data.lattice[9 * ci];
  double *a1 = &lattice[0];
  double *a2 = &lattice[3];
  double *a3 = &lattice[6];

  // neighbor list
  podfullneighborlist(nb.y, nb.alist, nb.pairlist, nb.pairnum, nb.pairnum_cumsum, position,
                      a1, a2, a3, rcutsq, pbc, atomtype, natom, fastpodptr->nelements);

  fastpodptr->base_descriptors(desc.bd, nb.y, atomtype, nb.alist, nb.pairlist, nb.pairnum_cumsum,
                               natom);
}

void FitPOD::descriptors_calculation(const datastruct &data)
{
  if (comm->me == 0)
    utils::logmesg(lmp, "**************** Begin Calculating Descriptors ****************\n");

  // loop over each configuration in the training data set

  double sz[2];
  for (int ci = 0; ci < (int) data.num_atom.size(); ci++) {

    if ((ci % 100) == 0) {
      if (comm->me == 0) utils::logmesg(lmp, "Configuration: # {}\n", ci + 1);
    }

    if ((ci % comm->nprocs) == comm->me) {

      // compute local POD descriptors
      local_descriptors_fastpod(data, ci);

      std::string filename0 =
          data.data_path + "/basedescriptors_config" + std::to_string(ci + 1) + ".bin";
      SafeFilePtr fp0 = fopen(filename0.c_str(), "wb");
      sz[0] = (double) data.num_atom[ci];
      sz[1] = (double) fastpodptr->Mdesc;
      fwrite(reinterpret_cast<char *>(sz), sizeof(double) * 2, 1, fp0);
      fwrite(reinterpret_cast<char *>(desc.bd),
             sizeof(double) * (data.num_atom[ci] * fastpodptr->Mdesc), 1, fp0);

      if (desc.nClusters > 1) {
        std::string filename1 =
            data.data_path + "/environmentdescriptors_config" + std::to_string(ci + 1) + ".bin";
        SafeFilePtr fp1 = fopen(filename1.c_str(), "wb");
        sz[0] = (double) data.num_atom[ci];
        sz[1] = (double) fastpodptr->nClusters;
        fwrite(reinterpret_cast<char *>(sz), sizeof(double) * 2, 1, fp1);
        fwrite(reinterpret_cast<char *>(desc.pd),
               sizeof(double) * (data.num_atom[ci] * fastpodptr->nClusters), 1, fp1);
      }

      std::string filename =
          data.data_path + "/globaldescriptors_config" + std::to_string(ci + 1) + ".bin";
      SafeFilePtr fp = fopen(filename.c_str(), "wb");

      sz[0] = (double) data.num_atom[ci];
      sz[1] = (double) desc.nCoeffAll;
      fwrite(reinterpret_cast<char *>(sz), sizeof(double) * 2, 1, fp);
      fwrite(reinterpret_cast<char *>(desc.gd), sizeof(double) * (desc.nCoeffAll), 1, fp);
      if (compute_descriptors == 2) {
        fwrite(reinterpret_cast<char *>(desc.gdd),
               sizeof(double) * (3 * data.num_atom[ci] * desc.nCoeffAll), 1, fp);
      }
    }
  }

  if (comm->me == 0)
    utils::logmesg(lmp, "**************** End Calculating Descriptors ****************\n");
}

void FitPOD::environment_pipeline(const datastruct &data, int mode)
{
  const bool do_proj   = (mode == 0 || mode == 1);
  const bool do_kmeans = (mode == 0 || mode == 2);
  const bool localeapod = fastpodptr->localeapod;

  int nComponents = fastpodptr->nComponents;
  int Mdesc       = fastpodptr->Mdesc;
  int nClusters   = fastpodptr->nClusters;
  int nelements   = fastpodptr->nelements;
  double nActiveClusters = fastpodptr->nActiveClusters;

  if (do_proj && fastpodptr->Proj == nullptr)
    memory->create(fastpodptr->Proj, Mdesc * nComponents * nelements, "fitpod:P");

  if (do_kmeans && fastpodptr->Centroids == nullptr)
    memory->create(fastpodptr->Centroids, nClusters * nComponents * nelements, "fitpod:centroids");

  if (do_kmeans && localeapod) {
    if (fastpodptr->invLeftClusterRcut2 == nullptr)
      memory->create(fastpodptr->invLeftClusterRcut2, nClusters * nComponents * nelements, "fitpod:invLeftClusterRcut2");
    if (fastpodptr->invRightClusterRcut2 == nullptr)
      memory->create(fastpodptr->invRightClusterRcut2, nClusters * nComponents * nelements, "fitpod:invRightClusterRcut2");
    if (fastpodptr->leftClusterEdges == nullptr)
      memory->create(fastpodptr->leftClusterEdges, nClusters * nComponents * nelements, "fitpod:leftClusterEdges");
    if (fastpodptr->rightClusterEdges == nullptr)
      memory->create(fastpodptr->rightClusterEdges, nClusters * nComponents * nelements, "fitpod:rightClusterEdges");
    if (fastpodptr->clusterKernelPar == nullptr)
      memory->create(fastpodptr->clusterKernelPar, nClusters * nComponents * nelements, "fitpod:clusterKernelPar");
  }

  int nAtoms = 0, nTotalAtoms = 0;
  for (int ci = 0; ci < (int)data.num_atom.size(); ci++) {
    if ((ci % comm->nprocs) == comm->me) nAtoms += data.num_atom[ci];
    nTotalAtoms += data.num_atom[ci];
  }

  double *basedescmatrix = nullptr;
  double *pca = nullptr;
  double *A = nullptr, *work = nullptr, *b = nullptr, *Lambda = nullptr;
  int *clusterSizes = nullptr, *assignments = nullptr;
  int *nElemAtoms = nullptr, *nElemAtomsCumSum = nullptr, *nElemAtomsCount = nullptr;

  memory->create(basedescmatrix, nAtoms * Mdesc, "fitpod:basedescmatrix");
  if (do_kmeans) {
    memory->create(pca, nAtoms * nComponents, "fitpod:pca");
    memory->create(clusterSizes, nClusters * nelements, "fitpod:clusterSizes");
    memory->create(assignments, nAtoms, "fitpod:assignments");
  }
  if (do_proj) {
    memory->create(A, Mdesc * Mdesc, "fitpod:A");
    memory->create(work, Mdesc * Mdesc, "fitpod:work");
    memory->create(b, Mdesc, "fitpod:b");
    memory->create(Lambda, Mdesc * nelements, "fitpod:Lambda");
  }

  memory->create(nElemAtoms, nelements, "fitpod:nElemAtoms");
  memory->create(nElemAtomsCumSum, 1 + nelements, "fitpod:nElemAtomsCumSum");
  memory->create(nElemAtomsCount, nelements, "fitpod:nElemAtomsCount");

  char chn = 'N', cht = 'T', chv = 'V', chu = 'U';
  double alpha = 1.0, beta = 0.0;

  for (int elem = 0; elem < nelements; elem++) nElemAtoms[elem] = 0;

  for (int ci = 0; ci < (int)data.num_atom.size(); ci++) {
    if ((ci % comm->nprocs) == comm->me) {
      int natom = data.num_atom[ci];
      int natom_cumsum = data.num_atom_cumsum[ci];
      int *atomtype = &data.atomtype[natom_cumsum];
      for (int n = 0; n < natom; n++) nElemAtoms[atomtype[n] - 1] += 1;
    }
  }

  nElemAtomsCumSum[0] = 0;
  for (int elem = 0; elem < nelements; elem++) {
    nElemAtomsCumSum[elem + 1] = nElemAtomsCumSum[elem] + nElemAtoms[elem];
    nElemAtomsCount[elem] = 0;
  }

  for (int ci = 0; ci < (int)data.num_atom.size(); ci++) {
    if ((ci % 100) == 0 && comm->me == 0) utils::logmesg(lmp, "Configuration: # {}\n", ci + 1);

    if ((ci % comm->nprocs) == comm->me) {
      base_descriptors_fastpod(data, ci);

      int natom = data.num_atom[ci];
      int natom_cumsum = data.num_atom_cumsum[ci];
      int *atomtype = &data.atomtype[natom_cumsum];

      for (int n = 0; n < natom; n++) {
        int elem = atomtype[n] - 1;
        nElemAtomsCount[elem] += 1;
        int k = nElemAtomsCumSum[elem] + nElemAtomsCount[elem] - 1;
        for (int m = 0; m < Mdesc; m++) basedescmatrix[m + Mdesc * k] = desc.bd[n + natom * m];
      }
    }
  }

  for (int elem = 0; elem < nelements; elem++) {
    nAtoms = nElemAtoms[elem];
    nTotalAtoms = nAtoms;
    MPI_Allreduce(MPI_IN_PLACE, &nTotalAtoms, 1, MPI_INT, MPI_SUM, world);

    double *descmatrix = &basedescmatrix[Mdesc * nElemAtomsCumSum[elem]];
    double *Proj = &fastpodptr->Proj[nComponents * Mdesc * elem];

    if (do_proj) {
      DGEMM(&chn, &cht, &Mdesc, &Mdesc, &nAtoms, &alpha, descmatrix, &Mdesc, descmatrix, &Mdesc,
            &beta, A, &Mdesc);
      MPI_Allreduce(MPI_IN_PLACE, A, Mdesc * Mdesc, MPI_DOUBLE, MPI_SUM, world);

      int lwork = Mdesc * Mdesc, info = 1;
      DSYEV(&chv, &chu, &Mdesc, A, &Mdesc, b, work, &lwork, &info);

      for (int i = 0; i < Mdesc; i++) Lambda[Mdesc - i - 1] = b[i];

      for (int j = 0; j < nComponents; j++)
        for (int i = 0; i < Mdesc; i++)
          Proj[j + nComponents * i] =
              A[i + Mdesc * (Mdesc - j - 1)] * sqrt(fabs(b[Mdesc - j - 1] / Lambda[0]));
    }

    if (do_kmeans) {
      if (Proj == nullptr) error->all(FLERR, "Projection matrix is not initialized for k-means stage");

      double *centroids = &fastpodptr->Centroids[nComponents * nClusters * elem];

      DGEMM(&chn, &chn, &nComponents, &nAtoms, &Mdesc, &alpha, Proj, &nComponents, descmatrix, &Mdesc,
            &beta, pca, &nComponents);

      if ((fastpodptr->gateType == 1) && (fastpodptr->bsgKnots == 1)) {
        uniform_knots(pca, centroids, nAtoms, nClusters);
        continue;
      }

      if (kmeans_init == 1) {
        quantile_centroids(pca, centroids, nAtoms, nClusters, nComponents);
      } else {
        for (int i = 0; i < nClusters * nComponents; i++) centroids[i] = 0.0;
        for (int i = 0; i < nAtoms; i++) {
          int m = (i * nClusters) / nAtoms;
          for (int j = 0; j < nComponents; j++) centroids[j + nComponents * m] += pca[j + nComponents * i];
        }

        MPI_Allreduce(MPI_IN_PLACE, centroids, nClusters * nComponents, MPI_DOUBLE, MPI_SUM, world);
        double fac = ((double)nClusters) / ((double)nTotalAtoms);
        for (int i = 0; i < nClusters * nComponents; i++) centroids[i] *= fac;
      }

      KmeansClustering(pca, centroids, assignments, clusterSizes, nAtoms, nClusters, nComponents,
                       kmeans_max_iter);

      if (nComponents == 1) std::sort(centroids, centroids + nClusters);
    }
  }

  if (do_kmeans && localeapod)
    fastpodptr->calculateClusterEdges(nClusters, nActiveClusters, nComponents, nelements);

  memory->destroy(basedescmatrix);
  if (do_kmeans) {
    memory->destroy(pca);
    memory->destroy(clusterSizes);
    memory->destroy(assignments);
  }
  if (do_proj) {
    memory->destroy(A);
    memory->destroy(work);
    memory->destroy(b);
    memory->destroy(Lambda);
  }
  memory->destroy(nElemAtoms);
  memory->destroy(nElemAtomsCumSum);
  memory->destroy(nElemAtomsCount);
}

void FitPOD::environment_cluster_calculation(const datastruct &data)
{
  if (comm->me == 0)
    utils::logmesg(lmp, "**************** Begin Calculating Environment Descriptor Matrix ****************\n");
  environment_pipeline(data, 0);
  if (comm->me == 0)
    utils::logmesg(lmp, "**************** End Calculating Environment Descriptor Matrix ****************\n");
}

void FitPOD::environment_proj_calculation(const datastruct &data)
{
  if (comm->me == 0)
    utils::logmesg(lmp, "**************** Begin Calculating Environment Projection Matrix ****************\n");
  environment_pipeline(data, 1);
  if (comm->me == 0)
    utils::logmesg(lmp, "**************** End Calculating Environment PCA Matrix ****************\n");
}

void FitPOD::training_cluster_calculation(const datastruct &data)
{
  if (comm->me == 0)
    utils::logmesg(lmp, "**************** Begin Calculating Training K-means Clustering ****************\n");
  environment_pipeline(data, 2);
  if (comm->me == 0)
    utils::logmesg(lmp, "**************** End Calculating Training K-means Clustering ****************\n");
}

// count the training configurations supporting each cluster (configurations with at least one
// atom of that element nearest to the cluster centroid) and write them to a file.
// Option: cluster_min_training_configs > 0 for a one-dimensional latent space:
// merge clusters that are sparsely sampled and
// split the best supported clusters, so the number of clusters stays the same.
void FitPOD::training_cluster_support(const datastruct &data)
{
  const int nComponents = fastpodptr->nComponents;
  const int Mdesc = fastpodptr->Mdesc;
  const int nClusters = fastpodptr->nClusters;
  const int nelements = fastpodptr->nelements;
  const int nconfig = (int) data.num_atom.size();
  // uniform B-spline knots are fixed: no merge/split and no spacing floor
  const bool fixed = (fastpodptr->gateType == 1) && (fastpodptr->bsgKnots == 1);
  const int minconf = fixed ? 0 : cluster_min_configs;
  const double fspace = fixed ? 0.0 : data.fitting_weights[21];

  if (comm->me == 0)
    utils::logmesg(lmp, "**************** Begin Training Cluster Support ****************\n");

  // principal components and configuration index of every local training atom, per element
  std::vector<std::vector<double>> lpca(nelements);
  std::vector<std::vector<int>> lconf(nelements);
  for (int ci = 0; ci < nconfig; ci++) {
    if ((ci % comm->nprocs) != comm->me) continue;
    base_descriptors_fastpod(data, ci);
    const int natom = data.num_atom[ci];
    const int *atomtype = &data.atomtype[data.num_atom_cumsum[ci]];
    for (int n = 0; n < natom; n++) {
      const int elem = atomtype[n] - 1;
      const double *proj = &fastpodptr->Proj[nComponents * Mdesc * elem];
      for (int c = 0; c < nComponents; c++) {
        double v = 0.0;
        for (int m = 0; m < Mdesc; m++) v += proj[c + nComponents * m] * desc.bd[n + natom * m];
        lpca[elem].push_back(v);
      }
      lconf[elem].push_back(ci);
    }
  }

  std::vector<int> before(nClusters * nelements, 0), after(nClusters * nelements, 0);
  std::vector<int> atomocc(nClusters * nelements, 0);
  int changed = 0;

  for (int elem = 0; elem < nelements; elem++) {
    // gather all training atoms of this element on rank 0
    const int np = comm->nprocs;
    int n = (int) lconf[elem].size();
    std::vector<int> counts(np), displs(np);
    MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
    int ntot = 0;
    for (int p = 0; p < np; p++) {
      displs[p] = ntot;
      ntot += counts[p];
    }
    std::vector<int> conf((comm->me == 0) ? MAX(ntot, 1) : 1);
    MPI_Gatherv(lconf[elem].data(), n, MPI_INT, conf.data(), counts.data(), displs.data(),
                MPI_INT, 0, world);
    int nc = n * nComponents;
    std::vector<int> ccounts(np), cdispls(np);
    for (int p = 0; p < np; p++) {
      ccounts[p] = counts[p] * nComponents;
      cdispls[p] = displs[p] * nComponents;
    }
    std::vector<double> pca((comm->me == 0) ? MAX(ntot * nComponents, 1) : 1);
    MPI_Gatherv(lpca[elem].data(), nc, MPI_DOUBLE, pca.data(), ccounts.data(), cdispls.data(),
                MPI_DOUBLE, 0, world);

    double *centroids = &fastpodptr->Centroids[nComponents * nClusters * elem];

    if ((comm->me == 0) && (ntot > 0)) {
      // number of distinct configurations among the atoms of each cluster
      std::vector<int> mark(nconfig, -1);
      auto support = [&](const std::vector<int> &assign, int *cnt) {
        for (int k = 0; k < nClusters; k++) cnt[k] = 0;
        std::fill(mark.begin(), mark.end(), -1);
        std::vector<int> idx(ntot);
        for (int i = 0; i < ntot; i++) idx[i] = i;
        std::stable_sort(idx.begin(), idx.end(),
                         [&assign](int a, int b) { return assign[a] < assign[b]; });
        for (int i : idx) {
          const int k = assign[i];
          if (mark[conf[i]] != k) {
            mark[conf[i]] = k;
            cnt[k]++;
          }
        }
      };

      // nearest-centroid assignment of each training atom
      std::vector<int> assign(ntot);
      auto nearest = [&]() {
        for (int i = 0; i < ntot; i++) {
          const double *x = &pca[(size_t) i * nComponents];
          double dmin = squareDistance(x, &centroids[0], nComponents);
          int kbest = 0;
          for (int k = 1; k < nClusters; k++) {
            const double d = squareDistance(x, &centroids[nComponents * k], nComponents);
            if (d < dmin) {
              dmin = d;
              kbest = k;
            }
          }
          assign[i] = kbest;
        }
      };

      nearest();
      support(assign, &before[nClusters * elem]);

      if (minconf > 0) {
        // clusters as contiguous ranges [lo[k], lo[k+1]) of the atoms sorted along the latent axis
        std::vector<int> order(ntot);
        for (int i = 0; i < ntot; i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&pca](int a, int b) { return pca[a] < pca[b]; });
        std::vector<int> lo(nClusters + 1, 0);
        {
          int k = 0;
          for (int r = 0; r < ntot; r++) {
            while ((k < nClusters) && (assign[order[r]] >= k)) lo[k++] = r;
          }
          while (k <= nClusters) lo[k++] = ntot;
        }

        // distinct configurations in a range; a new stamp per call avoids clearing the marks
        std::vector<int> stamp(nconfig, -1);
        int nstamp = 0;
        auto range_support = [&](int r0, int r1) {
          int c = 0;
          for (int r = r0; r < r1; r++) {
            if (stamp[conf[order[r]]] != nstamp) {
              stamp[conf[order[r]]] = nstamp;
              c++;
            }
          }
          nstamp++;
          return c;
        };

        // each pass removes the least supported cluster; the cap guards against cycling
        for (int iter = 0; iter < 4 * nClusters; iter++) {
          std::vector<int> cnt(nClusters);
          for (int k = 0; k < nClusters; k++) cnt[k] = range_support(lo[k], lo[k + 1]);

          int kmin = 0, kmax = 0;
          for (int k = 1; k < nClusters; k++) {
            if (cnt[k] < cnt[kmin]) kmin = k;
            if (cnt[k] > cnt[kmax]) kmax = k;
          }
          if (cnt[kmin] >= minconf) break;

          // split the best supported cluster at its median atom; both halves must keep the
          // minimum support, otherwise the requested support cannot be reached
          const int split = (lo[kmax] + lo[kmax + 1]) / 2;
          if ((lo[kmax + 1] - lo[kmax] < 2) || (range_support(lo[kmax], split) < minconf) ||
              (range_support(split, lo[kmax + 1]) < minconf)) {
            const int nbelow = (int) std::count_if(cnt.begin(), cnt.end(),
                                                   [minconf](int c) { return c < minconf; });
            error->warning(FLERR,
                           "Element {}: {} clusters have fewer than {} training configurations "
                           "and cannot be merged further",
                           elem + 1, nbelow, minconf);
            break;
          }

          // merge cluster kmin into its neighbor with fewer configurations by dropping the
          // boundary between them, then add the split boundary.  the split point lies strictly
          // inside cluster kmax, so no cluster becomes empty.
          std::vector<int> bnd(lo.begin() + 1, lo.end() - 1);    // nClusters-1 inner boundaries
          int drop;
          if (kmin == 0) drop = 0;
          else if (kmin == nClusters - 1) drop = nClusters - 2;
          else drop = (cnt[kmin - 1] <= cnt[kmin + 1]) ? kmin - 1 : kmin;
          bnd.erase(bnd.begin() + drop);
          bnd.push_back(split);
          std::sort(bnd.begin(), bnd.end());
          for (int k = 1; k < nClusters; k++) lo[k] = bnd[k - 1];
          changed = 1;
        }

        // new centroids are the means of the cluster ranges
        for (int k = 0; k < nClusters; k++) {
          double sum = 0.0;
          for (int r = lo[k]; r < lo[k + 1]; r++) sum += pca[order[r]];
          if (lo[k + 1] > lo[k]) centroids[k] = sum / (double) (lo[k + 1] - lo[k]);
        }
        std::sort(centroids, centroids + nClusters);
        nearest();
      }

      // floor on the centroid gaps, applied once after the merge/split loop
      // re-running collapses the centroids back
      if ((fspace > 0.0) && (nClusters > 1)) {
        const std::vector<double> x0(centroids, centroids + nClusters);
        std::sort(centroids, centroids + nClusters);
        const double S = centroids[nClusters - 1] - centroids[0];
        if (S > 0.0) {
          const double dbar = S / (nClusters - 1);
          auto gap_ratio = [&](double &rmin, double &rmax) {
            rmin = rmax = (centroids[1] - centroids[0]) / dbar;
            for (int k = 1; k < nClusters - 1; k++) {
              const double r = (centroids[k + 1] - centroids[k]) / dbar;
              rmin = MIN(rmin, r);
              rmax = MAX(rmax, r);
            }
          };
          double rmin0, rmax0, rmin1, rmax1;
          gap_ratio(rmin0, rmax0);
          enforce_min_spacing(centroids, nClusters, fspace * dbar);
          gap_ratio(rmin1, rmax1);
          int moved = 0;
          for (int k = 0; k < nClusters; k++)
            if (fabs(centroids[k] - x0[k]) > 1e-12 * S) moved = 1;
          if (moved) {
            changed = 1;
            nearest();
          }
          utils::logmesg(lmp,
                         "element {}: centroid gap / mean gap: min {:.4g} max {:.4g} before, "
                         "min {:.4g} max {:.4g} after the spacing floor {}\n",
                         elem + 1, rmin0, rmax0, rmin1, rmax1, fspace);
        }
      }

      support(assign, &after[nClusters * elem]);
      if ((fspace > 0.0) && (minconf > 0)) {
        const int *c = &after[nClusters * elem];
        int nbelow = 0;
        for (int k = 0; k < nClusters; k++) {
          if (c[k] < minconf) {
            utils::logmesg(lmp, "element {}: cluster {} has {} training configurations\n",
                           elem + 1, k + 1, c[k]);
            nbelow++;
          }
        }
        if (nbelow > 0)
          error->warning(FLERR,
                         "Element {}: {} clusters have fewer than {} training configurations "
                         "after the centroid spacing floor; consider a smaller "
                         "cluster_min_spacing_fraction",
                         elem + 1, nbelow, minconf);
      }
      for (int i = 0; i < ntot; i++) atomocc[assign[i] + nClusters * elem]++;
    }
    MPI_Bcast(centroids, nComponents * nClusters, MPI_DOUBLE, 0, world);
  }

  MPI_Bcast(&changed, 1, MPI_INT, 0, world);
  if (changed) {
    if (fastpodptr->localeapod)
      fastpodptr->calculateClusterEdges(nClusters, fastpodptr->nActiveClusters, nComponents,
                                        nelements);
  }

  if (comm->me == 0) {
    std::string filename = data.filenametag + "_cluster_training_support.pod";
    SafeFilePtr fp = fopen(filename.c_str(), "w");
    utils::print(fp, "# training configurations per cluster (nearest centroid)\n");
    utils::print(fp, "# element cluster centroid configs_before configs_after\n");
    for (int elem = 0; elem < nelements; elem++)
      for (int k = 0; k < nClusters; k++)
        utils::print(fp, "{} {} {:.14g} {} {}\n", elem + 1, k + 1,
                     fastpodptr->Centroids[nComponents * (k + nClusters * elem)],
                     before[k + nClusters * elem], after[k + nClusters * elem]);

    for (int elem = 0; elem < nelements; elem++) {
      const int *c = &after[nClusters * elem];
      utils::logmesg(lmp, "element {}: training configurations per cluster: min {} max {}\n",
                     elem + 1, *std::min_element(c, c + nClusters),
                     *std::max_element(c, c + nClusters));
    }

    // the occupancy file must describe the final centroids
    if (changed) {
      utils::logmesg(lmp, "cluster centroids changed to meet the minimum training support "
                          "or the minimum spacing; cluster occupancy file now counts training "
                          "atoms\n");
      std::string occname = data.filenametag + "_cluster_occupancy.pod";
      SafeFilePtr fo = fopen(occname.c_str(), "w");
      utils::print(fo, "cluster_occupancy: {} {}\n", nClusters, nelements);
      for (int i = 0; i < nClusters * nelements; i++) utils::print(fo, "{}\n", atomocc[i]);
    }
    utils::logmesg(lmp, "**************** End Training Cluster Support ****************\n");
  }
}

// adds lambda * w_m * (c_{k,m} - c_{k+1,m})^2 for adjacent clusters k, k+1 along the sorted
// one-dimensional latent axis, with w_m the mean diagonal entry of descriptor m over all clusters
// of the element, so that the penalty is independent of the scale of each descriptor
void FitPOD::add_cluster_smoothing(double *A, double lambda)
{
  const int nClusters = fastpodptr->nClusters;
  const int Mdesc = fastpodptr->Mdesc;
  const int nl1 = fastpodptr->nl1;
  const int nce = fastpodptr->nCoeffPerElement;
  const int n = desc.nCoeffAll;

  for (int elem = 0; elem < fastpodptr->nelements; elem++) {
    const int c0 = nce * elem + nl1;
    for (int m = 0; m < Mdesc; m++) {
      double w = 0.0;
      for (int k = 0; k < nClusters; k++) {
        const int i = c0 + m + k * Mdesc;
        w += A[i + n * i];
      }
      w *= lambda / nClusters;
      for (int k = 0; k < nClusters - 1; k++) {
        const int i = c0 + m + k * Mdesc;
        const int j = i + Mdesc;
        A[i + n * i] += w;
        A[j + n * j] += w;
        A[i + n * j] -= w;
        A[j + n * i] -= w;
      }
    }
  }
}

// roughness penalty on c_m(pc) sampled at the sorted centroids x_k, with spacings d_k and span S:
//   slope:     lam1 * W_m * S   * sum_k (c_{k+1,m} - c_{k,m})^2 / d_k  ~ lam1 * W_m * S   * int c'^2
//   curvature: lam2 * W_m * S^3 * sum_k h_k * s_k^2                    ~ lam2 * W_m * S^3 * int c''^2
// s_k is the second divided difference and h_k = (d_{k-1} + d_k)/2. W_m = sum_k diag(A) for
// descriptor m before the ridge step, so lam1 and lam2 are dimensionless and independent of K.
void FitPOD::add_cluster_smoothing(double *A, const double *Wall, double lam1, double lam2)
{
  const int K = fastpodptr->nClusters;
  const int M = fastpodptr->Mdesc;
  const int nl1 = fastpodptr->nl1;
  const int nce = fastpodptr->nCoeffPerElement;
  const size_t n = desc.nCoeffAll;

  std::vector<double> d(K - 1);
  for (int e = 0; e < fastpodptr->nelements; e++) {
    const double *x = &fastpodptr->Centroids[K * e];
    const double S = x[K - 1] - x[0];
    if (S <= 0.0) continue;
    for (int k = 0; k < K - 1; k++) d[k] = std::max(x[k + 1] - x[k], 1e-12 * S);
    const int c0 = nce * e + nl1;
    for (int m = 0; m < M; m++) {
      const double W = Wall[M * e + m];
      auto add = [&](int k0, const double *r, int nr, double w) {    // A += w r r^T
        for (int a = 0; a < nr; a++) {
          const size_t i = c0 + m + (k0 + a) * M;
          for (int b = 0; b < nr; b++) A[i + n * (c0 + m + (k0 + b) * M)] += w * r[a] * r[b];
        }
      };
      if (lam1 > 0.0) {
        const double r1[2] = {-1.0, 1.0};
        for (int k = 0; k < K - 1; k++) add(k, r1, 2, lam1 * W * S / d[k]);
      }
      if (lam2 > 0.0)
        for (int k = 1; k < K - 1; k++) {
          const double h = 0.5 * (d[k - 1] + d[k]);
          const double r2[3] = {1.0 / (d[k - 1] * h), -(1.0 / d[k - 1] + 1.0 / d[k]) / h,
                                1.0 / (d[k] * h)};
          add(k - 1, r2, 3, lam2 * W * S * S * S * h);
        }
    }
  }
}

// g_k = sqrt(sum_m W_m (c_{k+1,m} - c_{k,m})^2 / sum_m W_m) / d_k: the W-weighted slope of the
// cluster coefficients between neighboring centroids
void FitPOD::write_cluster_coefficient_slope(const std::string &filename, const double *Wall)
{
  const int K = fastpodptr->nClusters;
  const int M = fastpodptr->Mdesc;
  const int nl1 = fastpodptr->nl1;
  const int nce = fastpodptr->nCoeffPerElement;

  SafeFilePtr fp = fopen(filename.c_str(), "w");
  utils::print(fp, "# W-weighted slope of the cluster coefficients between centroids k and k+1\n");
  utils::print(fp, "# element k x_k d_k g_k\n");
  for (int e = 0; e < fastpodptr->nelements; e++) {
    const double *x = &fastpodptr->Centroids[K * e];
    const double *c = &desc.c[nce * e + nl1];
    double wsum = 0.0;
    for (int m = 0; m < M; m++) wsum += Wall[M * e + m];
    for (int k = 0; k < K - 1; k++) {
      const double dk = x[k + 1] - x[k];
      double s = 0.0;
      for (int m = 0; m < M; m++) {
        const double dc = c[m + (k + 1) * M] - c[m + k * M];
        s += Wall[M * e + m] * dc * dc;
      }
      const double g = ((wsum > 0.0) && (dk > 0.0)) ? sqrt(s / wsum) / dk : 0.0;
      utils::print(fp, "{} {} {:.14g} {:.14g} {:.14g}\n", e + 1, k + 1, x[k], dk, g);
    }
  }
}

static double latticevolume(double *lattice)
{
  double *v1 = &lattice[0];
  double *v2 = &lattice[3];
  double *v3 = &lattice[6];

  double b0 = v1[1] * v2[2] - v1[2] * v2[1];
  double b1 = v1[2] * v2[0] - v1[0] * v2[2];
  double b2 = v1[0] * v2[1] - v1[1] * v2[0];

  return (b0 * v3[0] + b1 * v3[1] + b2 * v3[2]);
}

void FitPOD::least_squares_matrix(const datastruct &data, int ci,
                                  double eweight, double *fweight, double sweight)
{
  int dim = 3;
  int natom = data.num_atom[ci];
  int natom_cumsum = data.num_atom_cumsum[ci];
  int nCoeffAll = desc.nCoeffAll;
  int nforce = dim * natom;

  double normconst = (data.normalizeenergy == 1) ? 1.0/natom : 1.0;
  double energy = data.energy[ci];
  double *force = &data.force[dim * natom_cumsum];

  // --- energy block:  A += we2 * gd^T gd ,  b += we2*energy * gd^T
  double we2 = eweight * (normconst * normconst);
  podKron(desc.A, desc.gd, desc.gd, we2, nCoeffAll, nCoeffAll);
  double wee = we2 * energy;
  for (int i = 0; i < nCoeffAll; i++) desc.b[i] += wee * desc.gd[i];

  // --- force block with per-atom weights:  A += gdd^T Wf gdd , b += gdd^T Wf force
  std::vector<double> fw(nforce);
  for (int a = 0; a < natom; a++) {
    double s = sqrt(fweight[a]);
    for (int d = 0; d < 3; d++) {
      int row = 3*a + d;
      fw[row] = s * force[row];
      double *col = &desc.gdd[row];                 // stride nforce over columns
      for (int j = 0; j < nCoeffAll; j++) col[nforce*j] *= s;
    }
  }

  char cht = 'T', chn = 'N';
  double one = 1.0;
  int inc1 = 1;
  DGEMM(&cht, &chn, &nCoeffAll, &nCoeffAll, &nforce, &one,
        desc.gdd, &nforce, desc.gdd, &nforce, &one, desc.A, &nCoeffAll);
  DGEMV(&cht, &nforce, &nCoeffAll, &one, desc.gdd, &nforce,
        fw.data(), &inc1, &one, desc.b, &inc1);

  // --- stress block (9 virial components, W = -V*stress):
  //     A += ws2 * gdv^T gdv ,  b += ws2 * gdv^T W
  // W/N and E/N have same units: normalize on the energe-scale
  if (sweight > 0.0) {
    int nvirial = 9;
    double ws2 = sweight * (normconst * normconst);
    double vol = latticevolume(&data.lattice[9 * ci]);
    double wv[9];
    for (int v = 0; v < 9; v++) wv[v] = -vol * data.stress[v + 9 * ci];
    DGEMM(&cht, &chn, &nCoeffAll, &nCoeffAll, &nvirial, &ws2,
          desc.gdv, &nvirial, desc.gdv, &nvirial, &one, desc.A, &nCoeffAll);
    DGEMV(&cht, &nvirial, &nCoeffAll, &ws2, desc.gdv, &nvirial,
          wv, &inc1, &one, desc.b, &inc1);
  }
}

void FitPOD::least_squares_fit(const datastruct &data)
{
  if (comm->me == 0)
    utils::logmesg(lmp, "**************** Begin of Least-Squares Fitting ****************\n");

  int nconfig = (int) data.num_atom.size();
  std::vector<double> ew(nconfig);
  std::vector<double> fwt(data.num_atom_sum);
  std::vector<double> sw(nconfig);
  compute_loss_weights(data, ew.data(), fwt.data(), sw.data());

  for (int ci = 0; ci < nconfig; ci++) {
    if ((ci % 100) == 0 && comm->me == 0)
      utils::logmesg(lmp, "Configuration: # {}\n", ci + 1);

    if ((ci % comm->nprocs) == comm->me) {
      local_descriptors_fastpod(data, ci, (sw[ci] > 0.0) ? desc.gdv : nullptr);

      if (save_descriptors > 0) {
        std::string filename =
            data.data_path + "/descriptors_config" + std::to_string(ci + 1) + ".bin";
        SafeFilePtr fp = fopen(filename.c_str(), "wb");
        fwrite(reinterpret_cast<char *>(desc.gd), sizeof(double) * (desc.nCoeffAll), 1, fp);
        if (save_descriptors == 2) {
          fwrite(reinterpret_cast<char *>(desc.gdd),
                 sizeof(double) * (3 * data.num_atom[ci] * desc.nCoeffAll), 1, fp);
        }
      }

      least_squares_matrix(data, ci, ew[ci], &fwt[data.num_atom_cumsum[ci]], sw[ci]);
    }
  }

  int nCoeffAll = desc.nCoeffAll;
  MPI_Allreduce(MPI_IN_PLACE, desc.b, nCoeffAll, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(MPI_IN_PLACE, desc.A, nCoeffAll*nCoeffAll, MPI_DOUBLE, MPI_SUM, world);

  if (comm->me == 0) {
    // symmetrize A
    for (int i = 0; i < nCoeffAll; i++)
      for (int j = i; j < nCoeffAll; j++) {
        double a = 0.5*(desc.A[i+nCoeffAll*j] + desc.A[j+nCoeffAll*i]);
        desc.A[i+nCoeffAll*j] = a;
        desc.A[j+nCoeffAll*i] = a;
      }

    // per-descriptor data scale for the roughness penalty, applied before the ridge step
    const int K = fastpodptr->nClusters;
    const int M = fastpodptr->Mdesc;
    const bool clustered = (K > 1) && (fastpodptr->nComponents == 1);
    std::vector<double> Wall;
    if (clustered) {
      Wall.assign(M * fastpodptr->nelements, 0.0);
      for (int e = 0; e < fastpodptr->nelements; e++) {
        const int c0 = fastpodptr->nCoeffPerElement * e + fastpodptr->nl1;
        for (int m = 0; m < M; m++)
          for (int k = 0; k < K; k++) {
            const int i = c0 + m + k * M;
            Wall[M * e + m] += desc.A[i + nCoeffAll * i];
          }
      }
    }

    double regularizing_parameter = data.fitting_weights[11];

    for (int i = 0; i < nCoeffAll; i++) {
      desc.c[i] = desc.b[i];
      desc.A[i + nCoeffAll * i] = desc.A[i + nCoeffAll * i] * (1.0 + regularizing_parameter);
      if (desc.A[i + nCoeffAll * i] < regularizing_parameter)
        desc.A[i + nCoeffAll * i] = regularizing_parameter;
    }

    // couple the coefficients of neighboring clusters along the latent axis
    const double smoothing_parameter = data.fitting_weights[18];
    if ((smoothing_parameter > 0.0) && clustered)
      add_cluster_smoothing(desc.A, smoothing_parameter);

    // roughness penalty on the cluster coefficients along the latent axis
    const double lam2 = data.fitting_weights[19];
    const double lam1 = data.fitting_weights[20];
    if (((lam2 > 0.0) || (lam1 > 0.0)) && clustered) {
      // effective smoothing length ell ~ S * lam2^(1/4), reported relative to the spacings
      if (lam2 > 0.0)
        for (int e = 0; e < fastpodptr->nelements; e++) {
          const double *x = &fastpodptr->Centroids[K * e];
          const double S = x[K - 1] - x[0];
          double dmin = S;
          for (int k = 0; k < K - 1; k++) dmin = std::min(dmin, x[k + 1] - x[k]);
          const double ellS = std::pow(lam2, 0.25);
          utils::logmesg(lmp,
                         "element {}: curvature smoothing length {:.6g}, length/min spacing "
                         "{:.3g}, length/mean spacing {:.3g}\n",
                         e + 1, ellS * S, (dmin > 0.0) ? ellS * S / dmin : 0.0, ellS * (K - 1));
        }
      add_cluster_smoothing(desc.A, Wall.data(), lam1, lam2);
    }

    // solving the linear system A * c = b
    int nrhs = 1, info;
    char chu = 'U';
    DPOSV(&chu, &nCoeffAll, &nrhs, desc.A, &nCoeffAll, desc.c, &nCoeffAll, &info);
    if (info != 0) error->all(FLERR, "DPOSV failed (info={}): not SPD?", info);

    if (clustered)
      write_cluster_coefficient_slope(data.filenametag + "_cluster_coefficient_slope.pod",
                                      Wall.data());
  }

  MPI_Bcast(desc.c, nCoeffAll, MPI_DOUBLE, 0, world);
  // update coefficients in POD class to compute energy and force
  fastpodptr->mknewcoeff(desc.c, nCoeffAll);
}

void FitPOD::compute_loss_weights(const datastruct &data, double *ew, double *fw, double *sw)
{
  int    nconfig = (int) data.num_atom.size();
  int    escheme = (int) data.fitting_weights[13];
  double kappa   = data.fitting_weights[12];
  double dE      = data.fitting_weights[14];
  double dF      = data.fitting_weights[15];
  double Ftol2   = data.fitting_weights[16];   // normF threshold for zero-force
  double wzero   = data.fitting_weights[17];   // fixed weight for zero-force atoms
  if (dE <= 0.0) dE = 1.0;
  if (dF <= 0.0) dF = 1.0;

  // ---------- stress weights ----------
  if (escheme == 0) {
    for (int ci = 0; ci < nconfig; ci++)
      sw[ci] = data.hasstress[ci] ? data.ws[ci]*data.ws[ci] : 0.0;
  } else {
    double sumS = 0.0;
    for (int ci = 0; ci < nconfig; ci++) {
      sw[ci] = data.hasstress[ci] ? data.ws[ci] : 0.0;
      sumS += sw[ci];
    }
    if (sumS <= 0.0) sumS = 1.0;
    for (int ci = 0; ci < nconfig; ci++) sw[ci] /= sumS;
  }

  // ---------- legacy path (scheme 0): original ----------
  if (escheme == 0) {
    for (int ci = 0; ci < nconfig; ci++) ew[ci] = data.we[ci]*data.we[ci];
    for (int ci = 0; ci < nconfig; ci++) {
      double w = data.wf[ci]*data.wf[ci];
      int nc = data.num_atom_cumsum[ci];
      for (int a = 0; a < data.num_atom[ci]; a++) fw[nc + a] = w;
    }
    return;
  }

  // ---------- per-atom weights (schemes 1,2) ----------
  // ---------- energy weights ----------
  if (escheme == 1) { // adjust near-ground-state structures
    double emin = 1e300;
    for (int ci = 0; ci < nconfig; ci++) {
      double epa = data.energy[ci] / data.num_atom[ci];
      if (epa < emin) emin = epa;
    }
    double sumE = 0.0;
    for (int ci = 0; ci < nconfig; ci++) {
      double epa = data.energy[ci] / data.num_atom[ci];
      double d   = epa - emin + dE;
      ew[ci] = data.we[ci] / (d*d);
      sumE  += ew[ci];
    }
    if (sumE <= 0.0) sumE = 1.0;
    for (int ci = 0; ci < nconfig; ci++) ew[ci] /= sumE;
  }
  else {  // escheme == 2 : flat / group energy weighting
    double sumE = 0.0;
    for (int ci = 0; ci < nconfig; ci++) { ew[ci] = data.we[ci]; sumE += ew[ci]; }
    if (sumE <= 0.0) sumE = 1.0;
    for (int ci = 0; ci < nconfig; ci++) ew[ci] /= sumE;
  }

  // ---------- force weights ----------
  // 1/(|F|^2+dF)
  double sumF = 0.0;
  for (int ci = 0; ci < nconfig; ci++) {
    int natom = data.num_atom[ci];
    int nc    = data.num_atom_cumsum[ci];
    double *force = &data.force[3*nc];
    double wE = ew[ci];
    for (int a = 0; a < natom; a++) {
      double F2 = force[3*a]*force[3*a] + force[3*a+1]*force[3*a+1]
                + force[3*a+2]*force[3*a+2];
      if (F2 <= Ftol2) {
        fw[nc + a] = data.wf[ci] * wzero;  // normalize to group weights
        //sumF += fw[nc + a];
      } else {
        fw[nc + a] = data.wf[ci] * wE / (F2 + dF);
        sumF += fw[nc + a];
      }
    }
  }
  if (sumF <= 0.0) sumF = 1.0;
  for (int ci = 0; ci < nconfig; ci++) {
    int natom = data.num_atom[ci];
    int nc    = data.num_atom_cumsum[ci];
    double *force = &data.force[3*nc];
    for (int a = 0; a < natom; a++) {
      double F2 = force[3*a]*force[3*a] + force[3*a+1]*force[3*a+1]
                + force[3*a+2]*force[3*a+2];
      if (F2 > Ftol2) fw[nc + a] /= sumF;   // only non-zero-force atoms renormalized
    }
  }

  // ---------- kappa blending: L = (1-kappa) E + kappa F ----------
  for (int ci = 0; ci < nconfig; ci++)        ew[ci] *= (1.0 - kappa);
  for (int i = 0; i < data.num_atom_sum; i++) fw[i]  *= kappa;
}

double FitPOD::energyforce_calculation_fastpod(double *force, const datastruct &data, int ci,
                                               double *virial)
{
  int dim = 3;
  int *pbc = fastpodptr->pbc;
  double **rcutsq = fastpodptr->rcutsq;

  int natom = data.num_atom[ci];
  int natom_cumsum2 = data.num_atom_cumsum[ci];
  int *atomtype = &data.atomtype[natom_cumsum2];
  double *position = &data.position[dim * natom_cumsum2];
  double *lattice = &data.lattice[9 * ci];
  double *a1 = &lattice[0];
  double *a2 = &lattice[3];
  double *a3 = &lattice[6];

  podfullneighborlist(nb.y, nb.alist, nb.pairlist, nb.pairnum, nb.pairnum_cumsum, 
                      position, a1, a2, a3, rcutsq, pbc, atomtype, natom, 
                      fastpodptr->nelements);

  double energy = fastpodptr->energyforce(force, nb.y, atomtype, nb.alist, nb.pairlist,
                                          nb.pairnum_cumsum, natom, virial);

  return energy;
}

void FitPOD::print_analysis(const datastruct &data, double *outarray, double *errors)
{
  int nfiles = data.data_files.size();    // number of files
  int lm = 10;
  for (int i = 0; i < nfiles; i++) lm = MAX(lm, (int) data.filenames[i].size());
  lm = lm + 2;

  std::string filename_errors =
      fmt::format("{}_{}_errors.pod", data.filenametag, data.training ? "training" : "test");
  std::string filename_analysis =
      fmt::format("{}_{}_analysis.pod", data.filenametag, data.training ? "training" : "test");

  SafeFilePtr fp_errors(fopen(filename_errors.c_str(), "w"));
  SafeFilePtr fp_analysis(fopen(filename_analysis.c_str(), "w"));
  if (!fp_errors || !fp_analysis) return;

  std::string mystr =
      fmt::format("**************** Begin of Error Analysis for the {} Data Set ****************\n",
                  data.training ? "Training" : "Test");

  utils::logmesg(lmp, mystr);
  utils::print(fp_errors, mystr);

  std::string sa(lm + 108, '-');
  sa += '\n';
  std::string sb = fmt::format(
      " {:^{}} | # configs |  # atoms  | MAE energy  | RMSE energy | MAE force  | RMSE force  "
      "| MAE stress  | RMSE stress\n",
      "File", lm);
  utils::logmesg(lmp, sa + sb + sa);
  utils::print(fp_errors, sa + sb + sa);

  int ci = 0, m = 11, ne = 6, nc = 0, nf = 0;
  for (int file = 0; file < nfiles; file++) {
    utils::print(fp_analysis, "# {}\n", data.filenames[file]);
    utils::print(fp_analysis,
               "  config   # atoms       volume        energy        DFT energy     energy error   "
               "  force          DFT force       force error     stress          DFT stress    "
               "  stress error\n");

    int nforceall = 0;
    int nconfigs = data.num_config[file];
    nc += nconfigs;
    for (int ii = 0; ii < nconfigs; ii++) {    // loop over each configuration in a file
      utils::print(fp_analysis, "{:6}   {:8}    ", outarray[m * ci], outarray[1 + m * ci]);

      double vol = latticevolume(&data.lattice[9 * ci]);
      utils::print(fp_analysis, "{:<15.10} ", vol);

      for (int count = 2; count < m; count++)
        utils::print(fp_analysis, "{:<15.10} ", outarray[count + m * ci]);
      utils::print(fp_analysis, "\n");

      nforceall += 3 * data.num_atom[ci];
      ci += 1;
    }
    nf += nforceall;

    int q = file + 1;
    auto s = fmt::format("{:<{}} {:>10} {:>11}     {:<10.8f}    {:<10.8f}    {:<10.8f}    "
                         "{:<10.8f}    {:<10.8f}    {:<10.8f}\n",
                         data.filenames[file], lm, nconfigs, nforceall / 3, errors[0 + ne * q],
                         errors[1 + ne * q], errors[2 + ne * q], errors[3 + ne * q],
                         errors[4 + ne * q], errors[5 + ne * q]);
    utils::logmesg(lmp, s);
    utils::print(fp_errors, s);
  }
  utils::logmesg(lmp, sa);
  utils::print(fp_errors, sa);

  auto s = fmt::format("{:<{}} {:>10} {:>11}     {:<10.8f}    {:<10.8f}    {:<10.8f}    "
                       "{:<10.8f}    {:<10.8f}    {:<10.8f}\n",
                       "All files", lm, nc, nf / 3, errors[0], errors[1], errors[2], errors[3],
                       errors[4], errors[5]);
  utils::logmesg(lmp, s + sa);
  utils::print(fp_errors, "{}", s + sa);

  mystr =
      fmt::format("**************** End of Error Analysis for the {} Data Set ****************\n",
                  data.training ? "Training" : "Test");

  utils::logmesg(lmp, mystr);
  utils::print(fp_errors, mystr);
}

void FitPOD::error_analysis(const datastruct &data, double *coeff)
{
  int dim = 3;
  int nCoeffAll = desc.nCoeffAll;
  double energy;
  std::vector<double> force(dim * data.num_atom_max);

  int nfiles = data.data_files.size();       // number of files
  int num_configs = data.num_atom.size();    // number of configurations in all files

  int m = 11;
  std::vector<double> outarray(m * num_configs);
  for (int i = 0; i < m * num_configs; i++) outarray[i] = 0.0;

  std::vector<double> ssrarray(num_configs);
  for (int i = 0; i < num_configs; i++) ssrarray[i] = 0.0;

  // sum of squared stress errors per configuration:
  // stress statistics use only configurations with a stress tensor,
  // except all-zero tensors with zero stress weight

  std::vector<double> sssrarray(num_configs);
  std::vector<int> usestress(num_configs);
  for (int i = 0; i < num_configs; i++) {
    sssrarray[i] = 0.0;
    int allzero = 1;
    for (int k = 0; k < 9; k++)
      if (data.stress[k + 9 * i] != 0.0) allzero = 0;
    usestress[i] = (data.hasstress[i] && !(allzero && (data.ws[i] == 0.0))) ? 1 : 0;
  }

  int ne = 6;
  std::vector<double> errors(ne * (nfiles + 1));
  for (int i = 0; i < ne * (nfiles + 1); i++) errors[i] = 0.0;
  double virial[9], podstress[9];

  std::vector<double> newcoeff(nCoeffAll);
  for (int j = 0; j < nCoeffAll; j++) newcoeff[j] = coeff[j];

  if (comm->me == 0)
    utils::logmesg(lmp, "**************** Begin of Error Calculation ****************\n");

  int ci = 0;                                    // configuration counter
  for (int file = 0; file < nfiles; file++) {    // loop over each file in the training data set

    int nconfigs = data.num_config[file];
    for (int ii = 0; ii < nconfigs; ii++) {    // loop over each configuration in a file

      if ((ci % 100) == 0) {
        if (comm->me == 0) utils::logmesg(lmp, "Configuration: # {}\n", ci + 1);
      }

      if ((ci % comm->nprocs) == comm->me) {
        int natom = data.num_atom[ci];
        int nforce = dim * natom;

        energy = energyforce_calculation_fastpod(force.data(), data, ci, virial);

        double DFTenergy = data.energy[ci];
        int natom_cumsum = data.num_atom_cumsum[ci];
        double *DFTforce = &data.force[dim * natom_cumsum];

        outarray[0 + m * ci] = ci + 1;
        outarray[1 + m * ci] = natom;
        outarray[2 + m * ci] = energy;
        outarray[3 + m * ci] = DFTenergy;
        outarray[4 + m * ci] = fabs(DFTenergy - energy) / natom;
        outarray[5 + m * ci] = podArrayNorm(force.data(), nforce);
        outarray[6 + m * ci] = podArrayNorm(DFTforce, nforce);

        double diff, sum = 0.0, ssr = 0.0;
        for (int j = 0; j < dim * natom; j++) {
          diff = DFTforce[j] - force[j];
          sum += fabs(diff);
          ssr += diff * diff;
        }
        outarray[7 + m * ci] = sum / nforce;
        ssrarray[ci] = ssr;

        // stress = -W/V
        double vol = latticevolume(&data.lattice[9 * ci]);
        for (int k = 0; k < 9; k++) podstress[k] = -virial[k] / vol;
        double *DFTstress = &data.stress[9 * ci];
        outarray[8 + m * ci] = podArrayNorm(podstress, 9);
        outarray[9 + m * ci] = podArrayNorm(DFTstress, 9);
        sum = ssr = 0.0;
        for (int k = 0; k < 9; k++) {
          diff = DFTstress[k] - podstress[k];
          sum += fabs(diff);
          ssr += diff * diff;
        }
        outarray[10 + m * ci] = sum / 9.0;
        sssrarray[ci] = ssr;
      }

      ci += 1;
    }
  }

  MPI_Allreduce(MPI_IN_PLACE, outarray.data(), m * num_configs, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(MPI_IN_PLACE, ssrarray.data(), num_configs, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(MPI_IN_PLACE, sssrarray.data(), num_configs, MPI_DOUBLE, MPI_SUM, world);

  ci = 0;    // configuration counter
  int nc = 0, nf = 0, ns = 0;
  for (int file = 0; file < nfiles; file++) {    // loop over each file in the training data set

    double emae = 0.0, essr = 0.0, fmae = 0.0, fssr = 0.0, smae = 0.0, sssr = 0.0;
    int nforceall = 0, nstressall = 0;

    int nconfigs = data.num_config[file];
    nc += nconfigs;
    for (int ii = 0; ii < nconfigs; ii++) {    // loop over each configuration in a file

      int natom = data.num_atom[ci];
      int nforce = dim * natom;

      emae += outarray[4 + m * ci];    // sum_c |ePOD_c - eDFT_c|/natom_c
      essr +=
          outarray[4 + m * ci] * outarray[4 + m * ci];    // sum_c |ePOD_c - eDFT_c|^2/(natom_c)^2
      fmae += outarray[7 + m * ci] * nforce;              // sum_c |fPOD_c - fDFT_c|
      fssr += ssrarray[ci];
      nforceall += nforce;
      if (usestress[ci]) {
        smae += outarray[10 + m * ci] * 9.0;    // sum_c |sPOD_c - sDFT_c|
        sssr += sssrarray[ci];
        nstressall += 9;
      }
      ci += 1;
    }

    int q = file + 1;
    if (nconfigs == 0) nconfigs = 1;
    if (nforceall == 0) nforceall = 1;
    errors[0 + ne * q] = emae / nconfigs;
    errors[1 + ne * q] = sqrt(essr / nconfigs);
    errors[2 + ne * q] = fmae / nforceall;
    errors[3 + ne * q] = sqrt(fssr / nforceall);
    errors[4 + ne * q] = (nstressall > 0) ? smae / nstressall : 0.0;
    errors[5 + ne * q] = (nstressall > 0) ? sqrt(sssr / nstressall) : 0.0;

    nf += nforceall;
    ns += nstressall;
    errors[0] += emae;    // sum_c |ePOD_c - eDFT_c|/natom_c
    errors[1] += essr;    // sum_c |ePOD_c - eDFT_c|^2/(natom_c)^2
    errors[2] += fmae;
    errors[3] += fssr;
    errors[4] += smae;
    errors[5] += sssr;
  }

  if (nc == 0) nc = 1;
  if (nf == 0) nf = 1;
  errors[0] = errors[0] / nc;          // (1/Nc) * sum_c |ePOD_c - eDFT_c|/natom_c
  errors[1] = sqrt(errors[1] / nc);    // sqrt { (1/Nc) *  sum_c |ePOD_c - eDFT_c|^2/(natom_c)^2 }
  errors[2] = errors[2] / nf;
  errors[3] = sqrt(errors[3] / nf);
  errors[4] = (ns > 0) ? errors[4] / ns : 0.0;
  errors[5] = (ns > 0) ? sqrt(errors[5] / ns) : 0.0;

  if (comm->me == 0) {
    utils::logmesg(lmp, "**************** End of Error Calculation ****************\n");
    print_analysis(data, outarray.data(), errors.data());
  }
}

void FitPOD::energyforce_calculation(const datastruct &data)
{
  int dim = 3;
  double energy;
  std::vector<double> force(1 + dim * data.num_atom_max + 9);

  int nfiles = data.data_files.size();    // number of files

  if (comm->me == 0)
    utils::logmesg(lmp, "**************** Begin of Energy/Force Calculation ****************\n");

  int ci = 0;                                    // configuration counter
  for (int file = 0; file < nfiles; file++) {    // loop over each file in the data set

    int nconfigs = data.num_config[file];
    for (int ii = 0; ii < nconfigs; ii++) {    // loop over each configuration in a file
      if ((ci % 100) == 0) {
        if (comm->me == 0) utils::logmesg(lmp, "Configuration: # {}\n", ci + 1);
      }

      int natom = data.num_atom[ci];
      int nforce = dim * natom;

      if ((ci % comm->nprocs) == comm->me) {
        double *stress = &force[1 + nforce];
        energy = energyforce_calculation_fastpod(force.data() + 1, data, ci, stress);

        // stress = -W/V
        double vol = latticevolume(&data.lattice[9 * ci]);
        for (int k = 0; k < 9; k++) stress[k] = -stress[k] / vol;

        // save energy, forces, and stress into a binary file
        force[0] = energy;
        std::string filename = "energyforce_config" + std::to_string(ci + 1) + ".bin";

        SafeFilePtr fp = fopen(filename.c_str(), "wb");

        fwrite(reinterpret_cast<char *>(force.data()), sizeof(double) * (1 + nforce + 9), 1, fp);
      }
      ci += 1;
    }
  }
  if (comm->me == 0)
    utils::logmesg(lmp, "**************** End of Energy/Force Calculation ****************\n");
}

void FitPOD::group_percentile(std::vector<double> &val, std::vector<int> &grp, int ngroups,
                              double q, double *out)
{
  int n = (int) val.size();
  const int np = comm->nprocs;
  std::vector<int> counts(np), displs(np);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
  int ntot = 0;
  for (int p = 0; p < np; p++) { displs[p] = ntot; ntot += counts[p]; }
  std::vector<double> allv((comm->me == 0) ? MAX(ntot, 1) : 1);
  std::vector<int> allg((comm->me == 0) ? MAX(ntot, 1) : 1);
  MPI_Gatherv(val.data(), n, MPI_DOUBLE, allv.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, world);
  MPI_Gatherv(grp.data(), n, MPI_INT, allg.data(), counts.data(), displs.data(), MPI_INT, 0, world);

  if (comm->me == 0) {
    std::vector<std::vector<double>> bucket(ngroups);
    for (int i = 0; i < ntot; i++) bucket[allg[i]].push_back(allv[i]);
    for (int g = 0; g < ngroups; g++) {
      auto &b = bucket[g];
      if (b.empty()) { out[g] = 0.0; continue; }
      size_t r = (size_t) std::ceil(q * b.size());
      r = (r > 0) ? r - 1 : 0;
      if (r >= b.size()) r = b.size() - 1;
      std::nth_element(b.begin(), b.begin() + r, b.end());
      out[g] = b[r];
    }
  }
  MPI_Bcast(out, ngroups, MPI_DOUBLE, 0, world);
}

void FitPOD::uq_reference_calculation(const datastruct &data)
{
  EAPOD *pod = fastpodptr;
  int M = pod->Mdesc;
  const int K = pod->nClusters, Ne = pod->nelements, ng = Ne*K, dim = 3;
  const size_t MM = (size_t) M*M, npack = (size_t) M*(M+1)/2;

  if (comm->me == 0)
    utils::logmesg(lmp, "**************** Begin of UQ Reference Calculation ****************\n");

  std::vector<double> Gram((size_t) ng*MM, 0.0);
  std::vector<double> val(2*nb.natom_max);
  std::vector<int> g(nb.natom_max);
  std::vector<double> sigE, sigF, gam;
  std::vector<int> grp;

  for (int pass = 1; pass <= 2; pass++) {
    for (int ci = 0; ci < (int) data.num_atom.size(); ci++) {
      if ((ci % comm->nprocs) != comm->me) continue;
      int natom = data.num_atom[ci];
      int natom_cumsum = data.num_atom_cumsum[ci];
      int *atomtype = &data.atomtype[natom_cumsum];
      double *lattice = &data.lattice[9*ci];
      podfullneighborlist(nb.y, nb.alist, nb.pairlist, nb.pairnum, nb.pairnum_cumsum,
                          &data.position[dim*natom_cumsum], &lattice[0], &lattice[3], &lattice[6],
                          pod->rcutsq, pod->pbc, atomtype, natom, Ne);
      pod->uq_training(Gram.data(), val.data(), g.data(), nb.y, atomtype, nb.alist, nb.pairlist,
                       nb.pairnum_cumsum, natom, pass);
      for (int a = 0; a < natom; a++) {
        if (g[a] < 0) continue;
        if (pass == 1) { sigE.push_back(val[2*a]); sigF.push_back(val[2*a+1]); grp.push_back(g[a]); }
        else gam.push_back(val[a]);
      }
    }

    if (pass == 1) {
      MPI_Allreduce(MPI_IN_PLACE, Gram.data(), (int) (ng*MM), MPI_DOUBLE, MPI_SUM, world);
      memory->destroy(pod->Lgram);
      memory->create(pod->Lgram, (bigint) ng*npack, "fitpod:Lgram");

      if (comm->me == 0) {
        char chu = 'U';
        std::vector<double> A(MM);
        const double eps = MAX(pod->uq_eps, 1e-14);
        for (int e = 0; e < Ne; e++) {
          std::vector<double> tr(K, 0.0);
          double trsum = 0.0;
          int ntr = 0;
          for (int k = 0; k < K; k++) {
            const double *G = &Gram[(size_t) (e*K + k)*MM];
            for (int j = 0; j < M; j++) tr[k] += G[j + (size_t) M*j];
            if (tr[k] > 0.0) { trsum += tr[k]; ntr++; }
          }
          const double trfb = (ntr > 0) ? trsum/ntr : 1.0;   // empty clusters
          for (int k = 0; k < K; k++) {
            const double *G = &Gram[(size_t) (e*K + k)*MM];
            double lambda = eps * ((tr[k] > 0.0) ? tr[k] : trfb) / M;
            int info = 1;
            for (int att = 0; (att < 6) && (info != 0); att++, lambda *= 100.0) {
              std::copy(G, G + MM, A.begin());
              for (int j = 0; j < M; j++) A[j + (size_t) M*j] += lambda;
              DPOTRF(&chu, &M, A.data(), &M, &info);           // G = U^T U, L = U^T
            }
            if (info != 0)
              error->one(FLERR, "Cholesky of cluster information matrix failed (elem {}, cluster {})", e, k);
            double *Lp = &pod->Lgram[(size_t) (e*K + k)*npack];
            for (int r = 0, off = 0; r < M; off += ++r)
              for (int c = 0; c <= r; c++) Lp[off + c] = A[c + (size_t) M*r];
          }
        }
      }
      MPI_Bcast(pod->Lgram, (int) (ng*npack), MPI_DOUBLE, 0, world);
    }
  }

  // per-cluster percentiles (atoms grouped by nearest centroid k*)
  std::vector<double> gref(ng), eref(ng), fref(ng);
  group_percentile(gam,  grp, ng, 0.99, gref.data());
  group_percentile(sigE, grp, ng, 0.95, eref.data());
  group_percentile(sigF, grp, ng, 0.95, fref.data());
  for (double *r : {gref.data(), eref.data(), fref.data()})
    for (int e = 0; e < Ne; e++) {        // empty clusters: smallest positive ref (conservative)
      double rmin = 1e300;
      for (int k = 0; k < K; k++) if (r[e*K + k] > 0.0) rmin = MIN(rmin, r[e*K + k]);
      if (rmin == 1e300) rmin = 1.0;
      for (int k = 0; k < K; k++) if (r[e*K + k] <= 0.0) r[e*K + k] = rmin;
    }

  memory->destroy(pod->uqref);
  memory->create(pod->uqref, 3*ng, "fitpod:uqref");
  for (int q = 0; q < ng; q++) {
    pod->uqref[3*q] = gref[q];
    pod->uqref[3*q+1] = eref[q];
    pod->uqref[3*q+2] = fref[q];
  }

  if (comm->me == 0) {
    std::string filename = data.filenametag + "_cluster_gram.pod";
    SafeFilePtr fp = fopen(filename.c_str(), "w");
    utils::print(fp, "cluster_gram: {} {} {} {} {}\n", Ne, K, M, pod->uq_eps, pod->uq_wF);
    for (int q = 0; q < ng; q++) {
      utils::print(fp, "{:.17g} {:.17g} {:.17g}\n", pod->uqref[3*q], pod->uqref[3*q+1], pod->uqref[3*q+2]);
      const double *Lp = &pod->Lgram[(size_t) q*npack];
      for (size_t t = 0; t < npack; t++) utils::print(fp, "{:.17g}\n", Lp[t]);
    }
    utils::logmesg(lmp, "wrote {} ({} clusters x {} elements)\n", filename, K, Ne);
    utils::logmesg(lmp, "**************** End of UQ Reference Calculation ****************\n");
  }
}

void FitPOD::podArrayFill(int *output, int start, int length)
{
  for (int j = 0; j < length; ++j) output[j] = start + j;
}

double FitPOD::podArraySum(double *a, int n)
{
  double e = a[0];
  for (int i = 1; i < n; i++) e += a[i];
  return e;
}

double FitPOD::podArrayMin(double *a, int n)
{
  double b = a[0];
  for (int i = 1; i < n; i++)
    if (a[i] < b) b = a[i];
  return b;
}

double FitPOD::podArrayMax(double *a, int n)
{
  double b = a[0];
  for (int i = 1; i < n; i++)
    if (a[i] > b) b = a[i];
  return b;
}

int FitPOD::podArrayMin(int *a, int n)
{
  int b = a[0];
  for (int i = 1; i < n; i++)
    if (a[i] < b) b = a[i];
  return b;
}

int FitPOD::podArrayMax(int *a, int n)
{
  int b = a[0];
  for (int i = 1; i < n; i++)
    if (a[i] > b) b = a[i];
  return b;
}

void FitPOD::podKron(double *C, double *A, double *B, double alpha, int M1, int M2)
{
  int M = M1 * M2;
  for (int idx = 0; idx < M; idx++) {
    int ib = idx % M2;
    int ia = (idx - ib) / M2;
    C[idx] += alpha * A[ia] * B[ib];
  }
}

void FitPOD::podCumsum(int *output, int *input, int length)
{
  output[0] = 0;
  for (int j = 1; j < length; ++j) output[j] = input[j - 1] + output[j - 1];
}

double FitPOD::podArrayNorm(double *a, int n)
{
  double e = a[0] * a[0];
  for (int i = 1; i < n; i++) e += a[i] * a[i];
  return sqrt(e);
}

double FitPOD::podArrayErrorNorm(double *a, double *b, int n)
{
  double e = (a[0] - b[0]) * (a[0] - b[0]);
  for (int i = 1; i < n; i++) e += (a[i] - b[i]) * (a[i] - b[i]);
  return sqrt(e);
}

void FitPOD::podArraySetValue(double *y, double a, int n)
{
  for (int i = 0; i < n; i++) y[i] = a;
}

void FitPOD::podArrayCopy(double *y, double *x, int n)
{
  for (int i = 0; i < n; i++) y[i] = x[i];
}

void FitPOD::rotation_matrix(double *Rmat, double alpha, double beta, double gamma)
{
  double ca = cos(alpha);
  double cb = cos(beta);
  double cg = cos(gamma);
  double sa = sin(alpha);
  double sb = sin(beta);
  double sg = sin(gamma);

  Rmat[0] = ca * cg * cb - sa * sg;
  Rmat[3] = -ca * cb * sg - sa * cg;
  Rmat[6] = ca * sb;

  Rmat[1] = sa * cg * cb + ca * sg;
  Rmat[4] = -sa * cb * sg + ca * cg;
  Rmat[7] = sa * sb;

  Rmat[2] = -sb * cg;
  Rmat[5] = sb * sg;
  Rmat[8] = cb;
}

void FitPOD::matrix33_multiplication(double *xrot, double *Rmat, double *x, int natom)
{
  double x1, x2, x3;
  for (int i = 0; i < natom; i++) {
    x1 = x[0 + 3 * i];
    x2 = x[1 + 3 * i];
    x3 = x[2 + 3 * i];
    xrot[0 + 3 * i] = Rmat[0] * x1 + Rmat[3] * x2 + Rmat[6] * x3;
    xrot[1 + 3 * i] = Rmat[1] * x1 + Rmat[4] * x2 + Rmat[7] * x3;
    xrot[2 + 3 * i] = Rmat[2] * x1 + Rmat[5] * x2 + Rmat[8] * x3;
  }
}

void FitPOD::matrix33_inverse(double *invA, double *A1, double *A2, double *A3)
{
  double a11 = A1[0];
  double a21 = A1[1];
  double a31 = A1[2];
  double a12 = A2[0];
  double a22 = A2[1];
  double a32 = A2[2];
  double a13 = A3[0];
  double a23 = A3[1];
  double a33 = A3[2];
  double detA = (a11 * a22 * a33 - a11 * a23 * a32 - a12 * a21 * a33 + a12 * a23 * a31 +
                 a13 * a21 * a32 - a13 * a22 * a31);

  invA[0] = (a22 * a33 - a23 * a32) / detA;
  invA[1] = (a23 * a31 - a21 * a33) / detA;
  invA[2] = (a21 * a32 - a22 * a31) / detA;
  invA[3] = (a13 * a32 - a12 * a33) / detA;
  invA[4] = (a11 * a33 - a13 * a31) / detA;
  invA[5] = (a12 * a31 - a11 * a32) / detA;
  invA[6] = (a12 * a23 - a13 * a22) / detA;
  invA[7] = (a13 * a21 - a11 * a23) / detA;
  invA[8] = (a11 * a22 - a12 * a21) / detA;
}

void FitPOD::triclinic_lattice_conversion(double *a, double *b, double *c, double *A, double *B,
                                          double *C)
{
  double Anorm = sqrt(A[0] * A[0] + A[1] * A[1] + A[2] * A[2]);
  double Bnorm = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
  double Cnorm = sqrt(C[0] * C[0] + C[1] * C[1] + C[2] * C[2]);

  double Ahat[3];
  Ahat[0] = A[0] / Anorm;
  Ahat[1] = A[1] / Anorm;
  Ahat[2] = A[2] / Anorm;

  double ax = Anorm;
  double bx = B[0] * Ahat[0] + B[1] * Ahat[1] + B[2] * Ahat[2];    //dot(B,Ahat);
  double by = sqrt(Bnorm * Bnorm - bx * bx);    //sqrt(Bnorm^2 - bx^2);// #norm(cross(Ahat,B));
  double cx = C[0] * Ahat[0] + C[1] * Ahat[1] + C[2] * Ahat[2];    // dot(C,Ahat);
  double cy =
      (B[0] * C[0] + B[1] * C[1] + B[2] * C[2] - bx * cx) / by;    // (dot(B, C) - bx*cx)/by;
  double cz = sqrt(Cnorm * Cnorm - cx * cx - cy * cy);             // sqrt(Cnorm^2 - cx^2 - cy^2);

  a[0] = ax;
  a[1] = 0.0;
  a[2] = 0.0;
  b[0] = bx;
  b[1] = by;
  b[2] = 0.0;
  c[0] = cx;
  c[1] = cy;
  c[2] = cz;
}

// Function to calculate Euclidean distance between two points in N-dimensional space
double FitPOD::squareDistance(const double *a, const double *b, int DIMENSIONS)
{
  double sum = 0.0;
  for (int i = 0; i < DIMENSIONS; i++) { sum += (a[i] - b[i]) * (a[i] - b[i]); }
  return sum;
}

// Function to assign points to the nearest cluster
void FitPOD::assignPointsToClusters(double *points, double *centroids, int *assignments,
                                    int *clusterSizes, int NUM_POINTS, int NUM_CLUSTERS,
                                    int DIMENSIONS)
{
  // Initialize clusterSizes to zero
  for (int i = 0; i < NUM_CLUSTERS; i++) clusterSizes[i] = 0;

  for (int i = 0; i < NUM_POINTS; i++) {
    double minDist = squareDistance(&points[i * DIMENSIONS], &centroids[0], DIMENSIONS);
    int closestCluster = 0;
    for (int j = 1; j < NUM_CLUSTERS; j++) {
      double dist = squareDistance(&points[i * DIMENSIONS], &centroids[j * DIMENSIONS], DIMENSIONS);
      if (dist < minDist) {
        minDist = dist;
        closestCluster = j;
      }
    }
    assignments[i] = closestCluster;
    clusterSizes[closestCluster]++;
  }
}

// Function to update centroids based on point assignments
void FitPOD::updateCentroids(double *points, double *centroids, int *assignments, int *clusterSizes,
                             int NUM_POINTS, int NUM_CLUSTERS, int DIMENSIONS)
{
  // Accumulate sum of points in each cluster in a separate buffer, so that the centroid of a
  // cluster without points keeps its previous position instead of being reset to zero
  std::vector<double> sums(NUM_CLUSTERS * DIMENSIONS, 0.0);
  for (int i = 0; i < NUM_POINTS; i++) {
    int cluster = assignments[i];
    for (int j = 0; j < DIMENSIONS; j++) {
      sums[cluster * DIMENSIONS + j] += points[i * DIMENSIONS + j];
    }
  }

  // Use MPI_Allreduce to sum up the local sums and cluster sizes across all processes
  MPI_Allreduce(MPI_IN_PLACE, sums.data(), NUM_CLUSTERS * DIMENSIONS, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(MPI_IN_PLACE, clusterSizes, NUM_CLUSTERS, MPI_INT, MPI_SUM, world);

  // Divide by number of points to get the mean (centroid); empty clusters are left unchanged
  for (int i = 0; i < NUM_CLUSTERS; i++) {
    if (clusterSizes[i] != 0) {
      for (int j = 0; j < DIMENSIONS; j++) {
        centroids[i * DIMENSIONS + j] = sums[i * DIMENSIONS + j] / clusterSizes[i];
      }
    }
  }
}

// Function for K-means clustering
void FitPOD::KmeansClustering(double *points, double *centroids, int *assignments,
                              int *clusterSizes, int NUM_POINTS, int NUM_CLUSTERS, int DIMENSIONS,
                              int MAX_ITER)
{
  // stop once no assignment changes: further iterations would reproduce the same centroids
  std::vector<int> previous(NUM_POINTS, -1);
  int iter = 0;
  for (; iter < MAX_ITER; iter++) {
    assignPointsToClusters(points, centroids, assignments, clusterSizes, NUM_POINTS, NUM_CLUSTERS,
                           DIMENSIONS);
    int nchanged = 0;
    for (int i = 0; i < NUM_POINTS; i++) {
      if (assignments[i] != previous[i]) nchanged++;
      previous[i] = assignments[i];
    }
    MPI_Allreduce(MPI_IN_PLACE, &nchanged, 1, MPI_INT, MPI_SUM, world);
    if (nchanged == 0) break;
    updateCentroids(points, centroids, assignments, clusterSizes, NUM_POINTS, NUM_CLUSTERS,
                    DIMENSIONS);
  }
  if (comm->me == 0) {
    if (iter < MAX_ITER)
      utils::logmesg(lmp, "k-means clustering converged after {} iterations\n", iter);
    else
      utils::logmesg(lmp, "k-means clustering did not converge within {} iterations\n", MAX_ITER);
  }
}

// uniform B-spline gate knots between the 0.1-th and 99.9-th quantiles of the 1-D latent axis
void FitPOD::uniform_knots(double *points, double *centroids, int NUM_POINTS, int NUM_CLUSTERS)
{
  const int np = comm->nprocs;
  std::vector<int> counts(np), displs(np);
  MPI_Allgather(&NUM_POINTS, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
  int ntot = 0;
  for (int p = 0; p < np; p++) {
    displs[p] = ntot;
    ntot += counts[p];
  }
  std::vector<double> all((comm->me == 0) ? MAX(ntot, 1) : 1);
  MPI_Gatherv(points, NUM_POINTS, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE,
              0, world);

  if (comm->me == 0) {
    if (ntot < 2) error->one(FLERR, "B-spline gate: too few training atoms to place the knots");
    std::sort(all.begin(), all.begin() + ntot);
    const double lo = all[(size_t) (0.001 * (ntot - 1))];
    const double hi = all[(size_t) (0.999 * (ntot - 1))];
    for (int k = 0; k < NUM_CLUSTERS; k++)
      centroids[k] = lo + (hi - lo) * k / (double) (NUM_CLUSTERS - 1);
    utils::logmesg(lmp, "B-spline gate: {} uniform knots on [{:.8g}, {:.8g}]\n", NUM_CLUSTERS, lo,
                   hi);
  }
  MPI_Bcast(centroids, NUM_CLUSTERS, MPI_DOUBLE, 0, world);
}

// initial centroids from equal-count chunks of all points sorted along the first component;
// for a 1-D latent space these are the means of the K quantile intervals of the data
void FitPOD::quantile_centroids(double *points, double *centroids, int NUM_POINTS,
                                int NUM_CLUSTERS, int DIMENSIONS)
{
  const int np = comm->nprocs;
  int n = NUM_POINTS * DIMENSIONS;
  std::vector<int> counts(np), displs(np);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
  int ntot = 0;
  for (int p = 0; p < np; p++) {
    displs[p] = ntot;
    ntot += counts[p];
  }
  std::vector<double> all((comm->me == 0) ? MAX(ntot, 1) : 1);
  MPI_Gatherv(points, n, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0,
              world);

  if (comm->me == 0) {
    const int npoints = ntot / DIMENSIONS;
    std::vector<int> order(npoints);
    for (int i = 0; i < npoints; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&all, DIMENSIONS](int a, int b) {
      return all[(size_t) a * DIMENSIONS] < all[(size_t) b * DIMENSIONS];
    });
    for (int i = 0; i < NUM_CLUSTERS * DIMENSIONS; i++) centroids[i] = 0.0;
    for (int k = 0; k < NUM_CLUSTERS; k++) {
      const int i0 = (int) (((long long) k * npoints) / NUM_CLUSTERS);
      const int i1 = (int) (((long long) (k + 1) * npoints) / NUM_CLUSTERS);
      for (int i = i0; i < i1; i++)
        for (int j = 0; j < DIMENSIONS; j++)
          centroids[j + DIMENSIONS * k] += all[(size_t) order[i] * DIMENSIONS + j];
      if (i1 > i0)
        for (int j = 0; j < DIMENSIONS; j++) centroids[j + DIMENSIONS * k] /= (double) (i1 - i0);
    }
  }
  MPI_Bcast(centroids, NUM_CLUSTERS * DIMENSIONS, MPI_DOUBLE, 0, world);
}

void FitPOD::savematrix2binfile(const std::string &filename, double *A, int nrows, int ncols)
{
  SafeFilePtr fp = fopen(filename.c_str(), "wb");
  double sz[2];
  sz[0] = (double) nrows;
  sz[1] = (double) ncols;
  fwrite(reinterpret_cast<char *>(sz), sizeof(double) * 2, 1, fp);
  fwrite(reinterpret_cast<char *>(A), sizeof(double) * (nrows * ncols), 1, fp);
}

void FitPOD::saveintmatrix2binfile(const std::string &filename, int *A, int nrows, int ncols)
{
  SafeFilePtr fp = fopen(filename.c_str(), "wb");
  int sz[2];
  sz[0] = nrows;
  sz[1] = ncols;
  fwrite(reinterpret_cast<char *>(sz), sizeof(int) * 2, 1, fp);
  fwrite(reinterpret_cast<char *>(A), sizeof(int) * (nrows * ncols), 1, fp);
}

void FitPOD::savedata2textfile(const std::string &filename, const std::string &text, double *A,
                               int n, int m, int dim)
{
  if (comm->me == 0) {
    int precision = traindata.precision;
    SafeFilePtr fp = fopen(filename.c_str(), "w");
    if (dim == 1) {
      utils::print(fp, text, n);
      for (int i = 0; i < n; i++) utils::print(fp, "{:.{}g} \n", A[i], precision);
    } else if (dim == 2) {
      utils::print(fp, text, n);
      utils::print(fp, "{} \n", m);
      for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) utils::print(fp, "{:.{}g}     ", A[j + i * n], precision);
        utils::print(fp, "   \n");
      }
    }
  }
}
