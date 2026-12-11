.. index:: fitpod

fitpod command
==============

Syntax
""""""

.. code-block:: LAMMPS

   fitpod Ta_param.pod Ta_data.pod Ta_coefficients.pod

* fitpod = style name of this command
* Ta_param.pod = an input file that describes proper orthogonal descriptors (PODs)
* Ta_data.pod = an input file that specifies DFT data used to fit a POD potential
* Ta_coefficients.pod (optional) = an input file that specifies trainable coefficients of a POD potential

Examples
""""""""

.. code-block:: LAMMPS

   fitpod Ta_param.pod Ta_data.pod
   fitpod Ta_param.pod Ta_data.pod Ta_coefficients.pod

Description
"""""""""""
.. versionadded:: 22Dec2022

Fit a machine-learning interatomic potential (ML-IAP) based on proper
orthogonal descriptors (POD); please see :ref:`(Nguyen and Rohskopf)
<Nguyen20222a>`, :ref:`(Nguyen2023) <Nguyen20232a>`, :ref:`(Nguyen2024)
<Nguyen20242a>`, and :ref:`(Nguyen and Sema) <Nguyen20243a>` for details.
The fitted POD potential can be used to run MD simulations via
:doc:`pair_style pod <pair_pod>`.

Two input files are required for this command. The first input file
describes a POD potential parameter settings, while the second input
file specifies the DFT data used for the fitting procedure. All keywords
except *species* have default values. If a keyword is not set in the
input file, its default value is used. The table below has one-line
descriptions of all the keywords that can be used in the first input
file (i.e. ``Ta_param.pod``)

.. list-table::
   :header-rows: 1
   :widths: 40 9 10 41

   * - Keyword
     - Default
     - Type
     - Description
   * - species
     - (none)
     - STRING
     - Chemical symbols for all elements in the system and have to match XYZ training files.
   * - pbc
     - 1 1 1
     - INT
     - three integer constants specify boundary conditions
   * - rin
     - 0.5
     - REAL
     - inner cut-off radius: one value, or one value per element pair (see below)
   * - rcut
     - 5.0
     - REAL
     - outer cut-off radius: one value, or one value per element pair (see below)
   * - number_of_bessel_parameters
     - 3
     - INT
     - number of scaling parameters of the Bessel radial basis functions
   * - bessel_parameters
     - 1e-3 2.0 4.0
     - REAL
     - scaling parameters of the Bessel radial basis functions (see below)
   * - bessel_polynomial_degree
     - 4
     - INT
     - the maximum degree of Bessel polynomials
   * - inverse_polynomial_degree
     - 8
     - INT
     - the maximum degree of inverse radial basis functions
   * - enable_bspline
     - 0
     - BOOL
     - use cubic B-splines as two-body radial basis functions (see below)
   * - bspline_left_open
     - 1
     - BOOL
     - keep the B-splines that do not vanish at the inner cut-off
   * - enable_hermite_spline
     - 0
     - BOOL
     - evaluate the radial basis functions from cubic splines (see below)
   * - radial_hermite_grid
     - 1000
     - INT
     - number of spline nodes per element pair
   * - number_of_environment_clusters
     - 1
     - INT
     - the number of clusters for environment-adaptive potentials
   * - number_of_principal_components
     - 2
     - INT
     - the number of principal components for dimensionality reduction
   * - number_of_active_clusters
     - 0
     - REAL
     - average number of clusters that contribute to the energy of an atom; 0 = all clusters (see below)
   * - environment_gate_type
     - 0
     - INT
     - ``0`` = cut-off times kernel, ``1`` = cubic B-spline gate (see below)
   * - bspline_gate_knots
     - centroids
     - STRING
     - ``centroids`` or ``uniform`` knots of the cubic B-spline gate
   * - cluster_kernel_type
     - 0
     - INT
     - ``0`` = inverse-square kernel, ``1`` = Gaussian kernel
   * - cluster_kernel_width
     - 0.4247
     - REAL
     - width of the Gaussian kernel relative to the cluster cut-off radii
   * - cluster_kernel_softening
     - 0.0
     - REAL
     - softening length of the inverse-square kernel relative to the centroid spacing
   * - cluster_cutoff_type
     - 0
     - INT
     - ``0`` = polynomial, ``1`` = infinitely smooth cut-off function of the clusters
   * - enable_active_learning
     - 0
     - BOOL
     - turns on/off uncertainty metrics for active learning (see below)
   * - committee_size
     - 0
     - INT
     - number of clusters in the committee; 0 = automatic
   * - uq_gram_regularization
     - 1.0e-8
     - REAL
     - relative regularization of the cluster Gram matrices
   * - uq_gram_force_weight
     - 0.0
     - REAL
     - weight of the forces in the cluster Gram matrices
   * - onebody
     - 1
     - BOOL
     - turns on/off one-body potential
   * - twobody_number_radial_basis_functions
     - 8
     - INT
     - number of radial basis functions for two-body potential
   * - threebody_number_radial_basis_functions
     - 6
     - INT
     - number of radial basis functions for three-body potential
   * - threebody_angular_degree
     - 5
     - INT
     - angular degree for three-body potential
   * - threebody_angular_degree_min
     - 0
     - INT
     - lowest angular degree of the three-body descriptors
   * - threebody_angular_degree_max
     - (P3)
     - INT
     - highest angular degree of the three-body descriptors
   * - fourbody_number_radial_basis_functions
     - 4
     - INT
     - number of radial basis functions for four-body potential
   * - fourbody_angular_degree
     - 3
     - INT
     - angular degree for four-body potential
   * - fourbody_angular_degree_min
     - 0
     - INT
     - lowest angular degree of the four-body descriptors
   * - fourbody_angular_degree_max
     - (P4)
     - INT
     - highest angular degree of the four-body descriptors
   * - fivebody_number_radial_basis_functions
     - 0
     - INT
     - number of radial basis functions for five-body potential
   * - fivebody_angular_degree
     - 0
     - INT
     - angular degree for five-body potential
   * - sixbody_number_radial_basis_functions
     - 0
     - INT
     - number of radial basis functions for six-body potential
   * - sixbody_angular_degree
     - 0
     - INT
     - angular degree for six-body potential
   * - sevenbody_number_radial_basis_functions
     - 0
     - INT
     - number of radial basis functions for seven-body potential
   * - sevenbody_angular_degree
     - 0
     - INT
     - angular degree for seven-body potential

Note that both the number of radial basis functions and angular degree
must decrease as the body order increases. The next table describes all
keywords that can be used in the second input file (i.e. ``Ta_data.pod``
in the example above):


.. list-table::
   :header-rows: 1
   :widths: 38 9 10 43

   * - Keyword
     - Default
     - Type
     - Description
   * - file_format
     - extxyz
     - STRING
     - only the extended xyz format (extxyz) is currently supported
   * - file_extension
     - xyz
     - STRING
     - extension of the data files
   * - path_to_training_data_set
     - (none)
     - STRING
     - specifies the path to training data files in double quotes
   * - path_to_test_data_set
     - ""
     - STRING
     - specifies the path to test data files in double quotes
   * - path_to_environment_configuration_set
     - ""
     - STRING
     - specifies the path to environment configuration files in double quotes
   * - fraction_training_data_set
     - 1.0
     - REAL
     - a real number (<= 1.0) specifies the fraction of the training set used to fit POD
   * - randomize_training_data_set
     - 0
     - BOOL
     - turns on/off randomization of the training set
   * - fraction_test_data_set
     - 1.0
     - REAL
     - a real number (<= 1.0) specifies the fraction of the test set used to validate POD
   * - randomize_test_data_set
     - 0
     - BOOL
     - turns on/off randomization of the test set
   * - fitting_weight_energy
     - 100.0
     - REAL
     - a real constant specifies the weight for energy in the least-squares fit
   * - fitting_weight_force
     - 1.0
     - REAL
     - a real constant specifies the weight for force in the least-squares fit
   * - fitting_weight_stress
     - 0.0
     - REAL
     - a real constant specifies the weight for stress in the least-squares fit
   * - energy_weighting_scheme
     - 0
     - INT
     - ``0`` = constant, ``1`` and ``2`` = per-configuration and per-atom weights (see below)
   * - fitting_weight_kappa
     - 0.0
     - REAL
     - relative weight of the forces for weighting schemes 1 and 2
   * - energy_weight_shift
     - 1.0
     - REAL
     - energy shift of the energy weights of scheme 1
   * - force_weight_shift
     - 1.0
     - REAL
     - shift of the force weights of schemes 1 and 2
   * - zero_force_tol
     - 1.0e-8
     - REAL
     - squared force below which an atom has a fixed weight
   * - zero_force_weight
     - 1.0e-3
     - REAL
     - fixed force weight of these atoms
   * - fitting_regularization_parameter
     - 1.0e-10
     - REAL
     - a real constant specifies the regularization parameter in the least-squares fit
   * - cluster_smoothing_parameter
     - 0.0
     - REAL
     - couples the coefficients of neighboring environment clusters (see below)
   * - cluster_slope_penalty
     - 0.0
     - REAL
     - penalizes the slope of the cluster coefficients along the latent axis (see below)
   * - cluster_curvature_penalty
     - 0.0
     - REAL
     - penalizes the curvature of the cluster coefficients along the latent axis (see below)
   * - cluster_min_spacing_fraction
     - 0.0
     - REAL
     - minimum spacing of the cluster centroids relative to the mean spacing (see below)
   * - kmeans_initialization
     - sequential
     - STRING
     - ``sequential`` or ``quantile`` starting centroids for the k-means clustering
   * - kmeans_max_iterations
     - 100
     - INT
     - maximum number of k-means iterations
   * - cluster_min_training_configs
     - 0
     - INT
     - minimum number of training configurations for each environment cluster (see below)
   * - error_analysis_for_training_data_set
     - 0
     - BOOL
     - turns on/off error analysis for the training data set
   * - error_analysis_for_test_data_set
     - 0
     - BOOL
     - turns on/off error analysis for the test data set
   * - basename_for_output_files
     - pod
     - STRING
     - a basename string added to the output files
   * - precision_for_pod_coefficients
     - 8
     - INT
     - number of digits after the decimal points for numbers in the coefficient file
   * - group_weights
     - global
     - STRING
     - ``table`` uses group weights defined for each group named by filename

All keywords except *path_to_training_data_set* have default values. If
a keyword is not set in the input file, its default value is used.  After
successful training, a number of output files are produced, if enabled:

* ``<basename>_training_errors.pod``  reports the errors in energy and forces for the training data set
* ``<basename>_training_analysis.pod`` reports detailed errors for all training configurations
* ``<basename>_test_errors.pod`` reports errors for the test data set
* ``<basename>_test_analysis.pod`` reports detailed errors for all test configurations
* ``<basename>_coefficients.pod`` contains the coefficients of the POD potential
* ``<basename>_cluster_training_support.pod`` reports the number of training configurations for each environment cluster
* ``<basename>_cluster_coefficient_slope.pod`` reports how much the coefficients change between neighboring environment clusters
* ``<basename>_cluster_gram.pod`` contains the data for the uncertainty metrics (only with *enable_active_learning*)

After training the POD potential, ``Ta_param.pod`` and
``<basename>_coefficients.pod`` are the two files needed to use the POD
potential in LAMMPS.  See :doc:`pair_style pod <pair_pod>` for using the
POD potential. Examples about training and using POD potentials are
found in the directory lammps/examples/PACKAGES/pod and the Github repo
https://github.com/cesmix-mit/pod-examples.

Loss Function Group Weights
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The *group_weights* keyword in the ``data.pod`` file is responsible for
weighting certain groups of configurations in the loss function. For
example:

.. code-block:: LAMMPS

    group_weights table
    Displaced_A15 100.0 1.0
    Displaced_BCC 100.0 1.0
    Displaced_FCC 100.0 1.0
    Elastic_BCC   100.0 1.0
    Elastic_FCC   100.0 1.0
    GSF_110       100.0 1.0
    GSF_112       100.0 1.0
    Liquid        100.0 1.0
    Surface       100.0 1.0
    Volume_A15    100.0 1.0
    Volume_BCC    100.0 1.0
    Volume_FCC    100.0 1.0

This will apply an energy weight of ``100.0`` and a force weight of
``1.0`` for all groups in the ``Ta`` example. The groups are named by
their respective filename. If certain groups are left out of this table,
then the globally defined weights from the ``fitting_weight_energy`` and
``fitting_weight_force`` keywords will be used.

.. versionadded:: TBD

A fourth column sets the stress weight of a group.  If it is missing,
the global *fitting_weight_stress* is used.  The stress is read from the
``stress`` property of the extended XYZ files.  A stress tensor that is
exactly zero usually means that the stress was not computed (for
example for molecules in vacuum); LAMMPS prints a warning for such
configurations, and the stress weight of their group should then be set
to zero.

POD Potential
"""""""""""""

We consider a multi-element system of *N* atoms with :math:`N_\mathrm{e}`
unique elements.  We denote by :math:`\boldsymbol r_n` and :math:`Z_n`
position vector and type of an atom *n* in the system,
respectively. Note that we have :math:`Z_n \in \{1, \ldots, N_\mathrm{e}
\}`, :math:`\boldsymbol R = (\boldsymbol r_1, \boldsymbol r_2, \ldots,
\boldsymbol r_N) \in \mathbb{R}^{3N}`, and :math:`\boldsymbol Z = (Z_1,
Z_2, \ldots, Z_N) \in \mathbb{N}^{N}`. The total energy of the
POD potential is expressed as :math:`E(\boldsymbol R, \boldsymbol Z) =
\sum_{i=1}^N E_i(\boldsymbol R_i, \boldsymbol Z_i)`, where

.. math::

    E_i(\boldsymbol R_i, \boldsymbol Z_i) \ = \ \sum_{m=1}^M c_m \mathcal{D}_{im}(\boldsymbol R_i, \boldsymbol Z_i)


Here :math:`c_m` are trainable coefficients and
:math:`\mathcal{D}_{im}(\boldsymbol R_i, \boldsymbol Z_i)` are per-atom
POD descriptors. Summing the per-atom descriptors over :math:`i` yields
the global descriptors :math:`d_m(\boldsymbol R, \boldsymbol Z) =
\sum_{i=1}^N \mathcal{D}_{im}(\boldsymbol R_i, \boldsymbol Z_i)`.  It
thus follows that :math:`E(\boldsymbol R, \boldsymbol Z) = \sum_{m=1}^M
c_m d_m(\boldsymbol R, \boldsymbol Z)`.

The per-atom POD descriptors include one, two, three, four, five, six,
and seven-body descriptors, which can be specified in the first input
file. Furthermore, the per-atom POD descriptors also depend on the
number of environment clusters specified in the first input file.
Please see :ref:`(Nguyen2024) <Nguyen20242a>` and :ref:`(Nguyen and Sema)
<Nguyen20243a>` for the detailed description of the per-atom POD
descriptors.

Radial basis and cut-off radii
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. versionadded:: TBD

The *rin* and *rcut* keywords accept either one value for all element
pairs or one value for each element pair.  In the second case the
:math:`N_\mathrm{e}^2` values are given row by row in the order of the
*species* keyword, so for two elements A and B the order is AA AB BA BB.
For example:

.. code-block:: LAMMPS

   species In P
   rin  0.8 0.9 0.9 1.0
   rcut 5.0 5.5 5.5 6.0

The Bessel radial basis functions use *number_of_bessel_parameters*
scaling parameters, listed with *bessel_parameters*.  The default is
three parameters, ``1e-3 2.0 4.0``; with more than three parameters,
*bessel_parameters* must be given.

With *enable_bspline* set to 1, the two-body descriptors use
*twobody_number_radial_basis_functions* uniform cubic B-splines on the
interval from *rin* to *rcut* instead of the orthogonalized Bessel and
inverse functions; this requires at least 4 functions.  The three-body
and higher descriptors keep the orthogonalized Bessel basis.  By default
(*bspline_left_open* = 1) the B-splines that do not vanish at the inner
cut-off are kept; with *bspline_left_open* = 0 they are removed, so all
two-body functions vanish at *rin*.

With *enable_hermite_spline* set to 1, the radial basis functions are
not evaluated directly, but interpolated with a clamped cubic spline
through *radial_hermite_grid* equally spaced nodes between *rin* and
*rcut* for each element pair.  The spline matches the functions at all
nodes and their derivatives at both ends.  This is faster for large
numbers of radial basis functions; the interpolation error decreases
with the fourth power of the node spacing.

Angular degree windows
^^^^^^^^^^^^^^^^^^^^^^

.. versionadded:: TBD

The keywords *threebody_angular_degree_min* and
*threebody_angular_degree_max* restrict the three-body descriptors to
the angular degrees in this range, and *fourbody_angular_degree_min*
and *fourbody_angular_degree_max* do the same for the four-body
descriptors.  The maximum values default to *threebody_angular_degree*
and *fourbody_angular_degree*, respectively, and must not exceed them.
Descriptors outside the range are not computed and have no
coefficients.

Environment gate
^^^^^^^^^^^^^^^^

.. versionadded:: TBD

With more than one environment cluster, the energy of an atom is a
weighted sum of the energies predicted by the clusters,
:math:`E_i = c_0 + \sum_k P_k(p_i)\, \boldsymbol c_k \cdot
\boldsymbol D_i`, where :math:`p_i` is the latent (principal component)
coordinate of the atom and the weights :math:`P_k` sum to one.  By
default (*number_of_active_clusters* = 0) all clusters contribute.  A
value of at least 1.0 selects local environment-adaptive POD: each
cluster has a cut-off on the latent axis that reaches about half of
*number_of_active_clusters* centroid spacings to each side, so on
average this many clusters contribute to an atom.  Local
environment-adaptive POD requires one principal component.

With *environment_gate_type* = 0 the weight of cluster :math:`k` is
proportional to :math:`f_c(s)\, g(d)`, where :math:`d` is the distance
of :math:`p_i` from the centroid, :math:`s` is :math:`d` divided by the
cut-off radius of the cluster on that side, :math:`f_c` is the cut-off
function selected by *cluster_cutoff_type* (``0``: :math:`(1 -
s^4)^6`; ``1``: an infinitely smooth function that has no flat part),
and :math:`g` is the kernel selected by *cluster_kernel_type*:

* ``0``: :math:`g = 1/(d^2 + \epsilon_k^2)`, where :math:`\epsilon_k`
  is *cluster_kernel_softening* times the mean distance to the
  neighboring centroids.  Without softening an atom at a centroid
  belongs to that cluster only.
* ``1``: :math:`g = \exp(-d^2/(2 \sigma_k^2))`, where :math:`\sigma_k`
  is *cluster_kernel_width* times the geometric mean of the left and
  right cut-off radii of the cluster.  The default width makes the
  kernel drop to one half at half the cut-off radius.

With *environment_gate_type* = 1 the weights are the cubic B-spline
basis functions with the centroids as knots, so at most four clusters
contribute to an atom and the weights are twice continuously
differentiable.  This requires at least 2 clusters and one principal
component; *number_of_active_clusters* is then not used.  With
*bspline_gate_knots* = ``uniform``, :doc:`fitpod <fitpod_command>`
places the knots at equal spacing between the 0.1 and 99.9 percentiles
of the latent coordinates of the training atoms instead of using the
k-means centroids; the knots are written to the coefficient file in
place of the centroids.

Training
""""""""

A POD potential is trained using the least-squares regression against
density functional theory (DFT) data.  Let :math:`J` be the number of
training configurations, with :math:`N_j` being the number of atoms in
the j-th configuration. The training configurations are extracted from
the extended XYZ files located in a directory (i.e.,
path_to_training_data_set in the second input file).  Let
:math:`\{E^{\star}_j\}_{j=1}^{J}` and :math:`\{\boldsymbol
F^{\star}_j\}_{j=1}^{J}` be the DFT energies and forces for :math:`J`
configurations. Next, we calculate the global descriptors and their
derivatives for all training configurations. Let :math:`d_{jm}, 1 \le m
\le M`, be the global descriptors associated with the j-th
configuration, where :math:`M` is the number of global descriptors. We
then form a matrix :math:`\boldsymbol A \in \mathbb{R}^{J \times M}`
with entries :math:`A_{jm} = d_{jm}/ N_j` for :math:`j=1,\ldots,J` and
:math:`m=1,\ldots,M`.  Moreover, we form a matrix :math:`\boldsymbol B
\in \mathbb{R}^{\mathcal{N} \times M}` by stacking the derivatives of
the global descriptors for all training configurations from top to
bottom, where :math:`\mathcal{N} = 3\sum_{j=1}^{J} N_j`.

The coefficient vector :math:`\boldsymbol c` of the POD potential is
found by solving the following least-squares problem

.. math::

    {\min}_{\boldsymbol c \in \mathbb{R}^{M}} \ w_E \|\boldsymbol A \boldsymbol c - \bar{\boldsymbol E}^{\star} \|^2 + w_F \|\boldsymbol B \boldsymbol c + \boldsymbol F^{\star} \|^2 + w_R \|\boldsymbol c \|^2,

where :math:`w_E` and :math:`w_F` are weights for the energy
(*fitting_weight_energy*) and force (*fitting_weight_force*),
respectively; and :math:`w_R` is the regularization parameter
(*fitting_regularization_parameter*).  Here :math:`\bar{\boldsymbol
E}^{\star} \in \mathbb{R}^{J}` is a vector of with entries
:math:`\bar{E}^{\star}_j = E^{\star}_j/N_j` and :math:`\boldsymbol
F^{\star}` is a vector of :math:`\mathcal{N}` entries obtained by
stacking :math:`\{\boldsymbol F^{\star}_j\}_{j=1}^{J}` from top to
bottom.

Loss weighting schemes
^^^^^^^^^^^^^^^^^^^^^^

.. versionadded:: TBD

The weights :math:`w_E` and :math:`w_F` above are the same for all
configurations and atoms (*energy_weighting_scheme* = 0, the default);
stresses are weighted with *fitting_weight_stress* and the group weight
table.  Schemes 1 and 2 use normalized weights for each configuration
and atom instead.  With scheme 1 the energy weight of configuration
:math:`j` is proportional to :math:`w_{E,j} / (\bar{E}^{\star}_j -
\bar{E}^{\star}_\mathrm{min} + \Delta_E)^2`, so configurations close to
the lowest energy per atom :math:`\bar{E}^{\star}_\mathrm{min}` are
fitted more closely; with scheme 2 it is proportional to the group
energy weight :math:`w_{E,j}`.  In both schemes the force weight of atom
:math:`n` is proportional to :math:`w_{F,j}\, e_j / (|\boldsymbol
F^{\star}_n|^2 + \Delta_F)`, where :math:`e_j` is the energy weight of
its configuration, and the energy, force and stress weights are each
normalized to sum to one.  Atoms with :math:`|\boldsymbol
F^{\star}_n|^2` below *zero_force_tol* get the fixed weight
:math:`w_{F,j}` times *zero_force_weight* instead.  Finally, the energy
weights are multiplied by :math:`1 - \kappa` and the force weights by
:math:`\kappa`, where :math:`\kappa` is *fitting_weight_kappa*.  Here
:math:`w_{E,j}` and :math:`w_{F,j}` are the energy and force weights of
the group of configuration :math:`j`, and :math:`\Delta_E` and
:math:`\Delta_F` are *energy_weight_shift* and *force_weight_shift*.

Environment clusters
""""""""""""""""""""

.. versionadded:: TBD

For environment-adaptive POD potentials with more than one environment
cluster, every cluster has its own set of coefficients.  The cluster
centroids are obtained by k-means clustering of the latent (principal
component) descriptors of the environment configuration set.  Real data
sets sample the latent space unevenly: the clusters at the edges of the
latent space, which often describe high-energy atomic environments, can
contain atoms from only a few training configurations.  The coefficients
of such clusters are then poorly determined, and adding more clusters
can lower the training errors while raising the test errors.  Four
keywords in the second input file control this behavior, together
with the three keywords described at the end of this section.

The *cluster_smoothing_parameter* :math:`w_S` adds the penalty

.. math::

    w_S \sum_{m=1}^{M_d} \bar{A}_{m} \sum_{k=1}^{K-1} \left(c_{k,m} - c_{k+1,m}\right)^2

to the least-squares problem, where :math:`c_{k,m}` is the coefficient
of base descriptor :math:`m` in cluster :math:`k`, the :math:`K`
clusters are ordered along the latent axis, and :math:`\bar{A}_{m}` is
the average diagonal entry of the least-squares matrix for descriptor
:math:`m` over all clusters, which makes :math:`w_S` independent of the
descriptor scale.  Clusters with many training configurations are
hardly affected, while the coefficients of clusters with few training
configurations are pulled toward those of their neighbors rather than
toward zero.  This also reduces spurious forces caused by large
differences between the energies predicted by neighboring clusters.
Values between 1.0e-4 and 1.0e-1 are a reasonable starting range; a
value of zero turns the penalty off.  This keyword requires a
one-dimensional latent space.

The *kmeans_initialization* keyword selects the starting centroids of
the k-means clustering.  With *sequential*, the atoms are split into
groups of equal size in the order in which they are read.  With
*quantile*, the atoms are sorted along the first latent component
before they are split, so the starting centroids already follow the
distribution of the data.  The clustering stops as soon as no atom
changes its cluster, or after *kmeans_max_iterations* iterations.

After the clustering, the number of training configurations that have
at least one atom nearest to each cluster centroid is written to the
file ``<basename>_cluster_training_support.pod``.  This number can be
much smaller than the number of atoms in a cluster, in particular when
the environment configuration set contains configurations that are not
part of the training set.  If *cluster_min_training_configs* is larger
than zero, clusters with fewer training configurations are merged into
their neighbor with fewer training configurations, and the clusters
freed this way are used to split the clusters with the most training
configurations, so the total number of clusters stays the same.  The
cluster occupancy file is then rewritten from the training atoms.  This
keyword requires a one-dimensional latent space.

.. versionadded:: TBD

*cluster_slope_penalty* :math:`\lambda_1` and
*cluster_curvature_penalty* :math:`\lambda_2` add a roughness penalty on
the coefficients :math:`c_m(p)` of each base descriptor as a function of
the latent coordinate, sampled at the sorted centroids:

.. math::

    \lambda_1 W_m S \int c_m'(p)^2\,dp + \lambda_2 W_m S^3 \int c_m''(p)^2\,dp

approximated with divided differences.  Here :math:`S` is the distance
between the first and the last centroid and :math:`W_m` is the sum of
the diagonal entries of the least-squares matrix for descriptor
:math:`m`, so both parameters are dimensionless and do not depend on the
number of clusters.  Unlike *cluster_smoothing_parameter*, the penalty
accounts for unequal centroid spacings.  The curvature penalty acts over
a length of about :math:`\lambda_2^{1/4} S`, which is printed to the
screen.  The coefficient changes between neighboring clusters are
written to ``<basename>_cluster_coefficient_slope.pod``.

*cluster_min_spacing_fraction* (between 0 and 1) sets a minimum distance
between neighboring centroids, as a fraction of the mean centroid
spacing.  Closer centroids are moved apart after the k-means clustering
and after *cluster_min_training_configs* is applied.  Very close
centroids make the gate weights change quickly with the latent
coordinate, which can cause large forces.  Neither this keyword nor
*cluster_min_training_configs* is applied with uniform B-spline gate
knots.  These three keywords require a one-dimensional latent space.

Uncertainty metrics for active learning
"""""""""""""""""""""""""""""""""""""""

.. versionadded:: TBD

For environment-adaptive potentials (more than one environment
cluster), *enable_active_learning* = 1 makes :doc:`compute pod/atom
<compute_pod_atom>` output per-atom uncertainty metrics instead of
descriptors.  They are meant to select new configurations for training:

* a committee estimate: the spread of the energies and forces predicted
  by the coefficients of the *committee_size* clusters nearest to the
  atom on the latent axis (by default the maximum number of active
  clusters, at least 2), which does not depend on the gate;
* an extrapolation grade: how far the descriptors of the atom are
  outside the training data of the clusters that contribute to its
  energy, measured with the Gram matrix of the training descriptors of
  each cluster (plus *uq_gram_force_weight* times the force
  contributions), regularized by *uq_gram_regularization* times its mean
  diagonal entry;
* the distance of the atom outside the range of the centroids, and the
  magnitude of the forces that come from the gate.

After the fit, :doc:`fitpod <fitpod_command>` writes the Cholesky
factors of the Gram matrices and reference values of the metrics for
each cluster (the 99th percentile of the extrapolation grade and the
95th percentiles of the committee estimates over the training atoms of
the cluster) to ``<basename>_cluster_gram.pod``.  The metrics are
divided by these reference values, so values above 1 mark atoms that
are less well described than most training atoms.  The file must have
the name of the coefficient file with ``_coefficients`` replaced by
``_cluster_gram`` and be in the same directory.  Without it the
committee estimates are not normalized and the extrapolation grade is
-1.  See :doc:`compute pod/atom <compute_pod_atom>` for the output.

Validation
""""""""""

POD potential can be validated on a test dataset in a directory
specified by setting path_to_test_data_set in the second input file.  It
is possible to validate the POD potential after the training is
complete.  This is done by providing the coefficient file as an input to
:doc:`fitpod <fitpod_command>`, for example,

.. code-block:: LAMMPS

   fitpod Ta_param.pod Ta_data.pod Ta_coefficients.pod

Restrictions
""""""""""""

This command is part of the ML-POD package.  It is only enabled if
LAMMPS was built with that package. See the :doc:`Build package
<Build_package>` page for more info.

Related commands
""""""""""""""""

:doc:`pair_style pod <pair_pod>`,
:doc:`compute pod/atom <compute_pod_atom>`,
:doc:`compute podd/atom <compute_pod_atom>`,
:doc:`compute pod/local <compute_pod_atom>`,
:doc:`compute pod/global <compute_pod_atom>`

Default
"""""""

The keyword defaults are also given in the description of the input files.

----------

.. _Nguyen20222a:

**(Nguyen and Rohskopf)** Nguyen and Rohskopf,  Journal of Computational Physics, 480, 112030, (2023).

.. _Nguyen20232a:

**(Nguyen2023)** Nguyen, Physical Review B, 107(14), 144103, (2023).

.. _Nguyen20242a:

**(Nguyen2024)** Nguyen, Journal of Computational Physics, 113102, (2024).

.. _Nguyen20243a:

**(Nguyen and Sema)** Nguyen and Sema, https://arxiv.org/abs/2405.00306, (2024).


