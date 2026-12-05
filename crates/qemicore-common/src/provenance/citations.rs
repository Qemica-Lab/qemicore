//! The citation registry, generated from the method cards.
//!
//! **Do not edit.** `cargo run -p manual-gen` regenerates this file and
//! `manual-gen --check` fails the build when it disagrees with the cards.
//! The cards are the source; this is a compiled-in copy, because a shipped
//! binary has no repository to read them from.
//!
//! Every reference here is one `card-check` already binds to the equations
//! that cite it, so a methods paragraph built from this cannot cite a paper
//! for something the code stopped doing.

use super::{Citation, MethodCitations};

/// Every reference named by a method card, by citation key.
// rustfmt would rewrap these arrays, and then `cargo fmt --check` and
// `manual-gen --check` could not both pass: two gates, one file, no
// agreement. Formatting a generated file is the generator's job.
#[rustfmt::skip]
pub static CITATIONS: [Citation; 740] = [
    Citation {
        key: "aaronson2004",
        reference: "S. Aaronson and D. Gottesman, \"Improved simulation of stabilizer circuits\", Phys. Rev. A 70, 052328 (2004).",
        modules: &["qemicore_estim::grouping", "qemicore_sim::frame", "qemicore_sim::stabilizer"],
    },
    Citation {
        key: "abinit_wavefunctions",
        reference: "ABINIT documentation, Theory, Wavefunctions: plane-wave representation and FFT box. https://docs.abinit.org/theory/wavefunctions/ .",
        modules: &["qemicore_pbc::plane_wave"],
    },
    Citation {
        key: "abramowitz1964",
        reference: "M. Abramowitz and I. A. Stegun (eds.), Handbook of Mathematical Functions, National Bureau of Standards Applied Mathematics Series 55 (1964), inequality 7.1.13.",
        modules: &["qemicore_corr::cc::eom::factorized", "qemicore_pbc::ewald"],
    },
    Citation {
        key: "acwfscripts",
        reference: "AiiDA common workflows verification scripts, github.com/aiidateam/acwf-verification-scripts, commit 8eb1e9a35b512780c4462ceb8f3db815096c25cf (MIT licence, 2021 AiiDA team and individual contributors).",
        modules: &["qemicore_resource::materials::eos", "qemicore_resource::materials::pseudopotential"],
    },
    Citation {
        key: "adamo1999",
        reference: "C. Adamo and V. Barone, \"Toward reliable density functional methods without adjustable parameters: The PBE0 model\", J. Chem. Phys. 110, 6158 (1999).",
        modules: &["qemicore_dft::functional::mixture", "qemicore_dft::functional::pbe", "qemicore_gbloch::rks", "qemicore_gbloch::uks", "qemicore_pw::exchange"],
    },
    Citation {
        key: "adler1962",
        reference: "S. L. Adler, \"Quantum theory of the dielectric constant in real solids\", Phys. Rev. 126, 413 (1962).",
        modules: &["qemicore_wannier::frequency", "qemicore_wannier::gw", "qemicore_wannier::head", "qemicore_wannier::polarisation", "qemicore_wannier::spectral"],
    },
    Citation {
        key: "aitken1926",
        reference: "A. C. Aitken, \"On Bernoulli's numerical solution of algebraic equations\", Proc. R. Soc. Edinburgh 46, 289 (1926).",
        modules: &["qemicore_opt::cluster_continuum::cycle", "qemicore_resource::materials::convergence"],
    },
    Citation {
        key: "alibakhshi2021mlpcm",
        reference: "A. Alibakhshi and B. Hartke, \"Improved prediction of solvation free energies by machine-learning polarizable continuum solvation model\", Nat. Commun. 12, 3584 (2021), doi:10.1038/s41467-021-23724-6, https://pmc.ncbi.nlm.nih.gov/articles/PMC8213834.",
        modules: &["qemicore_solv::residual_features", "qemicore_uq::learned::residual"],
    },
    Citation {
        key: "almlof1982",
        reference: "J. Almlöf, K. Faegri Jr. and K. Korsell, \"Principles for a direct SCF approach to LCAO-MO ab-initio calculations\", J. Comput. Chem. 3, 385 (1982).",
        modules: &["qemicore_dist::fock", "qemicore_ints::screening", "qemicore_scf::provider::screened"],
    },
    Citation {
        key: "almlof1987",
        reference: "J. Almlöf and P. R. Taylor, \"General contraction of Gaussian basis sets. I. Atomic natural orbitals for first- and second-row atoms\", J. Chem. Phys. 86, 4070 (1987).",
        modules: &["qemicore_corr::basis_natural"],
    },
    Citation {
        key: "altun2020",
        reference: "A. Altun, F. Neese and G. Bistoni, \"Extrapolation to the Limit of a Complete Pair Natural Orbital Space in Local Coupled-Cluster Calculations\", J. Chem. Theory Comput. 16, 6142 (2020).",
        modules: &["qemicore_corr::cc::pno::extrapolation"],
    },
    Citation {
        key: "alvarez2013",
        reference: "S. Alvarez, \"A cartography of the van der Waals territories\", Dalton Trans. 42, 8617 (2013), doi:10.1039/C3DT50599E.",
        modules: &["qemicore_solv::cavity"],
    },
    Citation {
        key: "ame2020_isotope_mass",
        reference: "Meng Wang, W. J. Huang, F. G. Kondev, G. Audi and S. Naimi, The AME2020 atomic mass evaluation (II). Tables, graphs and references, Chinese Physics C 45 (2021) 030003, doi:10.1088/1674-1137/abddaf. CC BY 3.0 attribution/license/adaptation retained in data/isotopes/README.md and manifest.json.",
        modules: &["qemicore_mol::isotope::mixture"],
    },
    Citation {
        key: "amos1961",
        reference: "A. T. Amos and G. G. Hall, \"Single determinant wave functions\" (1961).",
        modules: &["qemicore_gbloch::uhf", "qemicore_scf::uhf"],
    },
    Citation {
        key: "anderson1961",
        reference: "P. W. Anderson, Localized Magnetic States in Metals, Physical Review 124, 41-53 (1961).",
        modules: &["qemicore_wannier::active_ed"],
    },
    Citation {
        key: "andersson1990",
        reference: "K. Andersson, P.-A. Malmqvist, B. O. Roos, A. J. Sadlej and K. Wolinski, \"Second-order perturbation theory with a CASSCF reference function\", J. Phys. Chem. 94, 5483 (1990).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "andersson1992",
        reference: "K. Andersson, P.-A. Malmqvist and B. O. Roos, \"Second-order perturbation theory with a complete active space self-consistent field reference function\", J. Chem. Phys. 96, 1218 (1992).",
        modules: &["qemicore_corr::mrpt", "qemicore_corr::mrpt::caspt2", "qemicore_corr::mrpt::factorized"],
    },
    Citation {
        key: "andreussi2012",
        reference: "O. Andreussi, I. Dabo and N. Marzari, \"Revised self-consistent continuum solvation in electronic-structure calculations\", J. Chem. Phys. 136, 064102 (2012); arXiv:1112.5332.",
        modules: &["qemicore_pw::solvation", "qemicore_solv::sccs::molecular"],
    },
    Citation {
        key: "andreussi2014",
        reference: "O. Andreussi and N. Marzari, \"Electrostatics of solvated systems in periodic boundary conditions\", Phys. Rev. B 90, 245101 (2014); arXiv:1410.7948.",
        modules: &["qemicore_pw::solvation"],
    },
    Citation {
        key: "angeli2001",
        reference: "C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger and J.-P. Malrieu, \"Introduction of n-electron valence states for multireference perturbation theory\", J. Chem. Phys. 114, 10252 (2001).",
        modules: &["qemicore_corr::mrpt", "qemicore_corr::mrpt::factorized", "qemicore_corr::mrpt::nevpt2"],
    },
    Citation {
        key: "angeli2002",
        reference: "C. Angeli, R. Cimiraglia and J.-P. Malrieu, \"n-electron valence state perturbation theory: A spinless formulation and an efficient implementation of the strongly contracted and of the partially contracted variants\", J. Chem. Phys. 117, 9138 (2002).",
        modules: &["qemicore_corr::mrpt::nevpt2"],
    },
    Citation {
        key: "angeli2004",
        reference: "C. Angeli, S. Borini, M. Cestari and R. Cimiraglia, \"A quasidegenerate formulation of the second order n-electron valence state perturbation theory approach\", J. Chem. Phys. 121, 4043 (2004).",
        modules: &["qemicore_corr::mrpt::nevpt2"],
    },
    Citation {
        key: "angelopoulos2022split",
        reference: "A. N. Angelopoulos and S. Bates, A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification, arXiv:2107.07511v6 (2022), section 1.1 and appendix D, https://arxiv.org/html/2107.07511v6.",
        modules: &["qemicore_uq::estimator::group", "qemicore_uq::estimator::split", "qemicore_uq::learned::calibrate", "qemicore_uq::learned::forces", "qemicore_uq::learned::residual", "qemicore_uq::reference_class"],
    },
    Citation {
        key: "anisimov1991",
        reference: "V. I. Anisimov, J. Zaanen and O. K. Andersen, \"Band theory and Mott insulators: Hubbard U instead of Stoner I\", Phys. Rev. B 44, 943 (1991).",
        modules: &["qemicore_pw::hubbard"],
    },
    Citation {
        key: "aquilante2008",
        reference: "F. Aquilante, T. B. Pedersen, R. Lindh, B. O. Roos, A. Sanchez de Meras and H. Koch, \"Accurate ab initio density fitting for multiconfigurational self-consistent field methods\", J. Chem. Phys. 129, 024113 (2008).",
        modules: &["qemicore_corr::casscf::factorized", "qemicore_corr::sci::factorized"],
    },
    Citation {
        key: "aquilante2008b",
        reference: "F. Aquilante, P.-A. Malmqvist, T. B. Pedersen, A. Ghosh and B. O. Roos, \"Cholesky Decomposition-Based Multiconfiguration Second-Order Perturbation Theory (CD-CASPT2): Application to the Spin-State Energetics of Co(III)(diiminato)(NPh)\", J. Chem. Theory Comput. 4, 694 (2008).",
        modules: &["qemicore_corr::mrpt::factorized"],
    },
    Citation {
        key: "aryasetiawan2004",
        reference: "F. Aryasetiawan, M. Imada, A. Georges, G. Kotliar, S. Biermann and A. I. Lichtenstein, \"Frequency-dependent local interactions and low-energy effective models from electronic structure calculations\", Phys. Rev. B 70, 195104 (2004).",
        modules: &["qemicore_embed::qdet", "qemicore_wannier::crpa", "qemicore_wannier::frequency", "qemicore_wannier::interactions", "qemicore_wannier::model", "qemicore_wannier::polarisation", "qemicore_wannier::spectral"],
    },
    Citation {
        key: "axial_source_rights",
        reference: "Vandeputte et al., PCCP supporting information c2cp41114h, p. 28, https://www.rsc.org/suppdata/cp/c2/c2cp41114h/c2cp41114h.pdf; NIST https://cccbdb.nist.gov/thermox.asp and https://www.nist.gov/open/license reviewed.",
        modules: &["qemicore_opt::thermo::rotor::axial_symmetry"],
    },
    Citation {
        key: "axilrod1943",
        reference: "B. M. Axilrod and E. Teller, \"Interaction of the van der Waals type between three atoms\", J. Chem. Phys. 11, 299 (1943).",
        modules: &["qemicore_dft::dispersion::d3", "qemicore_dft::dispersion::d4"],
    },
    Citation {
        key: "babbush2018",
        reference: "R. Babbush, C. Gidney, D. W. Berry, N. Wiebe, J. McClean, A. Paler, A. Fowler and H. Neven, \"Encoding Electronic Spectra in Quantum Circuits with Linear T Complexity\", Phys. Rev. X 8, 041015 (2018).",
        modules: &["qemicore_qir::block_encoding", "qemicore_qir::walk", "qemicore_resource::hubbard::block_encoding", "qemicore_resource::hubbard::qubitization"],
    },
    Citation {
        key: "babbush2018materials",
        reference: "R. Babbush, N. Wiebe, J. McClean, J. McClain, H. Neven and G. K.-L. Chan, \"Low-Depth Quantum Simulation of Materials\", Phys. Rev. X 8, 011044 (2018).",
        modules: &["qemicore_pbc::plane_wave::coulomb"],
    },
    Citation {
        key: "bai2000",
        reference: "Z. Bai, J. Demmel, J. Dongarra, A. Ruhe and H. van der Vorst (eds.), Templates for the Solution of Algebraic Eigenvalue Problems: A Practical Guide, SIAM (2000).",
        modules: &["qemicore_resource::hamiltonian::sector::block"],
    },
    Citation {
        key: "baker1986",
        reference: "J. Baker, \"An algorithm for the location of transition states\", J. Comput. Chem. 7, 385 (1986).",
        modules: &["qemicore_opt::saddle"],
    },
    Citation {
        key: "banerjee1985",
        reference: "A. Banerjee, N. Adams, J. Simons and R. Shepard, \"Search for stationary points on surfaces\", J. Phys. Chem. 89, 52 (1985).",
        modules: &["qemicore_opt::cell", "qemicore_opt::internal::optimizer", "qemicore_opt::internal::optimizer::reset", "qemicore_opt::rfo", "qemicore_opt::saddle"],
    },
    Citation {
        key: "barenco1995",
        reference: "A. Barenco, C. H. Bennett, R. Cleve, D. P. DiVincenzo, N. Margolus, P. Shor, T. Sleator, J. A. Smolin and H. Weinfurter, \"Elementary gates for quantum computation\", Phys. Rev. A 52, 3457 (1995).",
        modules: &["qemicore_qir::optimize", "qemicore_qir::walk", "qemicore_sim::mps", "qemicore_stateprep::sum_of_slaters"],
    },
    Citation {
        key: "barone1998",
        reference: "V. Barone and M. Cossi, \"Quantum Calculation of Molecular Energies and Energy Gradients in Solution by a Conductor Solvent Model\", J. Phys. Chem. A 102, 1995 (1998).",
        modules: &["qemicore_solv::cpcm", "qemicore_solv::gradient", "qemicore_solv::nonequilibrium", "qemicore_solv::outlying", "qemicore_solv::sensitivity"],
    },
    Citation {
        key: "barone2005",
        reference: "V. Barone, \"Anharmonic vibrational properties by a fully automated second-order perturbative approach\", J. Chem. Phys. 122, 014108 (2005).",
        modules: &["qemicore_opt::anharmonic::displacements", "qemicore_opt::anharmonic::force_field", "qemicore_opt::anharmonic::gvpt2", "qemicore_opt::anharmonic::resonance", "qemicore_opt::anharmonic::vpt2"],
    },
    Citation {
        key: "barone2026",
        reference: "V. Barone, F. Lazzari, and M. Mendolicchio, \"Accurate and Affordable Vibrational Spectra of Large Molecules: Primary, Auxiliary, and Spectator Modes in a Perturb-then-Diagonalize Framework\", J. Chem. Theory Comput. 22, 2453 (2026), doi:10.1021/acs.jctc.5c02123.",
        modules: &["qemicore_opt::anharmonic::ensemble", "qemicore_opt::anharmonic::partition"],
    },
    Citation {
        key: "baroni1986",
        reference: "S. Baroni and R. Resta, \"Ab initio calculation of the macroscopic dielectric constant in silicon\", Phys. Rev. B 33, 7017 (1986).",
        modules: &["qemicore_pw::dfpt", "qemicore_wannier::head", "qemicore_wannier::velocity"],
    },
    Citation {
        key: "baroni2001",
        reference: "S. Baroni, S. de Gironcoli, A. Dal Corso and P. Giannozzi, \"Phonons and related properties of extended systems from density-functional perturbation theory\", Rev. Mod. Phys. 73, 515 (2001), arXiv:cond-mat/0012092.",
        modules: &["qemicore_opt::phonons::reciprocal", "qemicore_pw::dfpt", "qemicore_pw::dfpt::phonon", "qemicore_pw::dfpt::quadrupole"],
    },
    Citation {
        key: "bartmess_1994",
        reference: "J. E. Bartmess, Thermodynamics of the Electron and the Proton, J. Phys. Chem. 98, 6420 (1994).",
        modules: &["qemicore_opt::answers::redox"],
    },
    Citation {
        key: "bartok2019",
        reference: "A. P. Bartok and J. R. Yates, \"Regularized SCAN functional\" (2019).",
        modules: &["qemicore_dft::functional::r2scan", "qemicore_dft::functional::scan"],
    },
    Citation {
        key: "bartok2019rscan",
        reference: "A. P. Bartók and J. R. Yates, \"Regularized SCAN functional\", J. Chem. Phys. 150, 161101 (2019).",
        modules: &["qemicore_pw::scf"],
    },
    Citation {
        key: "bartok2019uspp",
        reference: "A. P. Bartók and J. R. Yates, \"Ultrasoft pseudopotentials with kinetic energy density support: Implementing the Tran-Blaha potential\", Phys. Rev. B 99, 235103 (2019).",
        modules: &["qemicore_pw::scf"],
    },
    Citation {
        key: "battaglia2020",
        reference: "S. Battaglia and R. Lindh, \"Extended dynamically weighted CASPT2: the best of two worlds\", J. Chem. Theory Comput. 16, 1555 (2020).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "battaglia2022",
        reference: "S. Battaglia, L. Fransén, I. Fdez. Galván and R. Lindh, \"Regularized CASPT2: an intruder-state-free approach\", J. Chem. Theory Comput. 18, 4814 (2022).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "bauer1960",
        reference: "F. L. Bauer and C. T. Fike, \"Norms and exclusion theorems\", Numer. Math. 2, 137 (1960).",
        modules: &["qemicore_estim::hadamard_test"],
    },
    Citation {
        key: "bauer2016",
        reference: "B. Bauer, D. Wecker, A. J. Millis, M. B. Hastings and M. Troyer, Hybrid Quantum-Classical Approach to Correlated Materials, Physical Review X 6, 031045 (2016).",
        modules: &["qemicore_embed::dmft", "qemicore_estim::krylov_solver", "qemicore_wannier::active_ed"],
    },
    Citation {
        key: "bauernschmitt1996",
        reference: "R. Bauernschmitt and R. Ahlrichs, Treatment of electronic excitations within the adiabatic approximation of time dependent density functional theory, Chemical Physics Letters 256, 454-464 (1996).",
        modules: &["qemicore_dft::tddft::casida", "qemicore_dft::tddft::tda"],
    },
    Citation {
        key: "bauschke_dykstra_2020",
        reference: "H. H. Bauschke, R. S. Burachik, D. B. Herman and C. Y. Kaya, On Dykstra's algorithm: finite convergence, stalling, and the method of alternating projections, arXiv:2001.06747v1 (2020). https://arxiv.org/html/2001.06747v1",
        modules: &["qemicore_pbc::symmetry::joint_fit", "qemicore_pbc::symmetry::joint_fit::primitive"],
    },
    Citation {
        key: "becke1988",
        reference: "A. D. Becke, \"Density-functional exchange-energy approximation with correct asymptotic behavior\" (1988).",
        modules: &["qemicore_dft::functional::b3lyp"],
    },
    Citation {
        key: "becke1988grid",
        reference: "A. D. Becke, \"A multicenter numerical integration scheme for polyatomic molecules\", J. Chem. Phys. 88, 2547 (1988).",
        modules: &["qemicore_dft::contribution", "qemicore_gbloch::grid"],
    },
    Citation {
        key: "becke1993",
        reference: "A. D. Becke, \"Density-functional thermochemistry. III. The role of exact exchange\", J. Chem. Phys. 98, 5648 (1993).",
        modules: &["qemicore_dft::functional::b3lyp", "qemicore_dft::functional::mixture", "qemicore_gbloch::rks", "qemicore_gbloch::uks", "qemicore_solv::sum"],
    },
    Citation {
        key: "beebe1977",
        reference: "N. H. F. Beebe and J. Linderberg, \"Simplifications in the generation and transformation of two-electron integrals in molecular calculations\", Int. J. Quantum Chem. 12, 683 (1977).",
        modules: &["qemicore_corr::casscf::factorized", "qemicore_corr::cc::factorized::ccsd", "qemicore_corr::cc::unrestricted::factorized::ccsd", "qemicore_corr::mrpt::factorized", "qemicore_corr::sci::factorized", "qemicore_ints::cholesky"],
    },
    Citation {
        key: "bell2020",
        reference: "I. H. Bell, E. Mickoleit, C.-M. Hsieh, S.-T. Lin, J. Vrabec, C. Breitkopf and A. Jager, \"A Benchmark Open-Source Implementation of COSMO-SAC\", J. Chem. Theory Comput. 16, 2635 (2020).",
        modules: &["qemicore_solv::conductor", "qemicore_solv::cosmosac", "qemicore_solv::residual_features"],
    },
    Citation {
        key: "ben_naim_1978",
        reference: "A. Ben-Naim, Standard thermodynamics of transfer. Uses and misuses, J. Phys. Chem. 82, 792 (1978).",
        modules: &["qemicore_opt::answers::acidity", "qemicore_opt::cluster_continuum::cycle", "qemicore_solv::cosmosac"],
    },
    Citation {
        key: "bengtsson1999",
        reference: "L. Bengtsson, \"Dipole correction for surface supercell calculations\", Phys. Rev. B 59, 12301 (1999).",
        modules: &["qemicore_pw::dipole", "qemicore_pw::forces"],
    },
    Citation {
        key: "berry2019",
        reference: "D. W. Berry, C. Gidney, M. Motta, J. R. McClean and R. Babbush, \"Qubitization of Arbitrary Basis Quantum Chemistry Leveraging Sparsity and Low Rank Factorization\", Quantum 3, 208 (2019).",
        modules: &["qemicore_resource::encoding", "qemicore_resource::sparsity"],
    },
    Citation {
        key: "berry2024",
        reference: "D. W. Berry, N. C. Rubin, A. O. Elnabawy, G. Ahlers, A. E. DePrince III, J. Lee, C. Gogolin and R. Babbush, \"Quantum simulation of realistic materials in first quantization using non-local pseudopotentials\", npj Quantum Information 10, 130 (2024). Read as arXiv:2312.07654v2.",
        modules: &["qemicore_resource::first_quantized::pseudopotential"],
    },
    Citation {
        key: "beverland2022",
        reference: "M. E. Beverland, P. Murali, M. Troyer, K. M. Svore, T. Hoefler, V. Kliuchnikov, G. H. Low, M. Soeken, A. Sundaram and A. Vaschillo, \"Assessing requirements to scale to practical quantum advantage\", arXiv:2211.07629v1 [quant-ph] (14 November 2022), https://arxiv.org/abs/2211.07629v1.",
        modules: &["qemicore_resource::counts"],
    },
    Citation {
        key: "bhatia1984",
        reference: "R. Bhatia and C. Davis, \"A bound for the spectral variation of a unitary operator\", Linear Multilinear Algebra 15, 71 (1984).",
        modules: &["qemicore_opt::anharmonic::quantum"],
    },
    Citation {
        key: "birch1947",
        reference: "F. Birch, \"Finite elastic strain of cubic crystals\", Phys. Rev. 71, 809 (1947).",
        modules: &["qemicore_opt::phonons::qha", "qemicore_resource::materials::eos"],
    },
    Citation {
        key: "bitzek2006",
        reference: "E. Bitzek, P. Koskinen, F. Gahler, M. Moseler and P. Gumbsch, \"Structural relaxation made simple\", Phys. Rev. Lett. 97, 170201 (2006).",
        modules: &["qemicore_opt::neb"],
    },
    Citation {
        key: "bjorck1973",
        reference: "A. Bjorck and G. H. Golub, \"Numerical methods for computing angles between linear subspaces\", Math. Comp. 27, 579 (1973).",
        modules: &["qemicore_workflow::stationary::overlap"],
    },
    Citation {
        key: "blase2018",
        reference: "X. Blase, I. Duchemin and D. Jacquemin, \"The Bethe-Salpeter equation in chemistry: relations with TD-DFT, applications and challenges\", Chem. Soc. Rev. 47, 1022 (2018), doi:10.1039/C7CS00049A (bibliographic record checked 2026-10-18; the review was not read).",
        modules: &["qemicore_corr::bse"],
    },
    Citation {
        key: "bofill1994",
        reference: "J. M. Bofill, \"Updated Hessian matrix and the restricted step method for locating transition structures\", J. Comput. Chem. 15, 1 (1994).",
        modules: &["qemicore_opt::irc", "qemicore_opt::saddle"],
    },
    Citation {
        key: "bondi1964",
        reference: "A. Bondi, \"van der Waals Volumes and Radii\", J. Phys. Chem. 68, 441 (1964).",
        modules: &["qemicore_opt::cluster_continuum::placement", "qemicore_opt::hessian::o1numhess", "qemicore_opt::thermo::solvation", "qemicore_solv::cavity", "qemicore_solv::smd"],
    },
    Citation {
        key: "born1920",
        reference: "M. Born, \"Volumen und Hydratationswarme der Ionen\", Z. Phys. 1, 45 (1920).",
        modules: &["qemicore_solv::cpcm", "qemicore_solv::sensitivity"],
    },
    Citation {
        key: "born1954",
        reference: "M. Born and K. Huang, Dynamical Theory of Crystal Lattices (Oxford University Press, Oxford, 1954).",
        modules: &["qemicore_opt::phonons", "qemicore_opt::phonons::invariance", "qemicore_opt::phonons::non_analytic", "qemicore_opt::phonons::regression", "qemicore_opt::phonons::symmetric"],
    },
    Citation {
        key: "borwein2013",
        reference: "J. M. Borwein, M. L. Glasser, R. C. McPhedran, J. G. Wan and I. J. Zucker, Lattice Sums Then and Now, Cambridge University Press (2013).",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "bosoni2024",
        reference: "E. Bosoni et al., \"How to verify the precision of density-functional-theory implementations via reproducible and universal workflows\", Nat. Rev. Phys. 6, 45 (2024).",
        modules: &["qemicore_resource::materials::eos", "qemicore_resource::materials::pseudopotential"],
    },
    Citation {
        key: "boucheron2013",
        reference: "S. Boucheron, G. Lugosi and P. Massart, \"Concentration Inequalities: A Nonasymptotic Theory of Independence\", Oxford University Press, 2013.",
        modules: &["qemicore_estim::fermionic_shadows", "qemicore_estim::shadows"],
    },
    Citation {
        key: "bowdler1968",
        reference: "H. Bowdler, R. S. Martin, C. Reinsch and J. H. Wilkinson, The QR and QL Algorithms for Symmetric Matrices, Numerische Mathematik 11, 293-306 (1968).",
        modules: &["qemicore_wannier::active_ed"],
    },
    Citation {
        key: "bowman1978",
        reference: "J. M. Bowman, \"Self-consistent field energies and wavefunctions for coupled oscillators\", J. Chem. Phys. 68, 608 (1978).",
        modules: &["qemicore_opt::anharmonic::vscf"],
    },
    Citation {
        key: "bowman1986",
        reference: "J. M. Bowman, \"The self-consistent-field approach to polyatomic vibrations\", Acc. Chem. Res. 19, 202 (1986).",
        modules: &["qemicore_opt::anharmonic::vci", "qemicore_opt::anharmonic::vscf"],
    },
    Citation {
        key: "boyd2011",
        reference: "S. Boyd, N. Parikh, E. Chu, B. Peleato and J. Eckstein, \"Distributed optimization and statistical learning via the alternating direction method of multipliers\", Foundations and Trends in Machine Learning 3, 1-122 (2011).",
        modules: &["qemicore_estim::purification"],
    },
    Citation {
        key: "boyd_vandenberghe_convex_2004",
        reference: "S. Boyd and L. Vandenberghe, Convex Optimization, Cambridge University Press (2004), corrected seventh printing (2009), Example 3.4 and Appendix A.5.5. https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf",
        modules: &["qemicore_pbc::symmetry::joint_fit", "qemicore_pbc::symmetry::joint_fit::primitive"],
    },
    Citation {
        key: "boys1950",
        reference: "S. F. Boys, \"Electronic wave functions. I. A general method of calculation for the stationary states of any molecular system\" (1950).",
        modules: &["qemicore_ints::backend::native::mcmurchie_davidson", "qemicore_ints::backend::native::s_only", "qemicore_ints::f12", "qemicore_ints::range_separated", "qemicore_resource::budget::active_subspace::gaussian"],
    },
    Citation {
        key: "boys1970counterpoise",
        reference: "S. F. Boys and F. Bernardi, The calculation of small molecular interactions by the differences of separate total energies. Some procedures with reduced errors, Molecular Physics 19, 553-566 (1970), doi:10.1080/00268977000101561.",
        modules: &["qemicore_workflow::counterpoise"],
    },
    Citation {
        key: "braams2009pip",
        reference: "B. J. Braams and J. M. Bowman, \"Permutationally invariant potential energy surfaces in high dimensionality\", Int. Rev. Phys. Chem. 28, 577 (2009).",
        modules: &["qemicore_uq::learned::invariants"],
    },
    Citation {
        key: "bradley1972",
        reference: "C. J. Bradley and A. P. Cracknell, The Mathematical Theory of Symmetry in Solids: Representation Theory for Point Groups and Space Groups, Clarendon Press, Oxford (1972).",
        modules: &["qemicore_pbc::kpoints"],
    },
    Citation {
        key: "bravyi2005",
        reference: "S. Bravyi and A. Kitaev, \"Universal quantum computation with ideal Clifford gates and noisy ancillas\", Phys. Rev. A 71, 022316 (2005).",
        modules: &["qemicore_sim::logical"],
    },
    Citation {
        key: "bravyi2021readout",
        reference: "S. Bravyi, S. Sheldon, A. Kandala, D. C. Mckay and J. M. Gambetta, \"Mitigating measurement errors in multi-qubit experiments\", Phys. Rev. A 103, 042605 (2021), arXiv:2006.14044; title, authors and journal reference read from the arXiv abstract page on 2026-10-19.",
        modules: &["qemicore_estim::readout_mitigation", "qemicore_interop::hardware_combine"],
    },
    Citation {
        key: "bravyi2024",
        reference: "S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall and T. J. Yoder, \"High-threshold and low-overhead fault-tolerant quantum memory\", Nature 627, 778-782 (2024), arXiv:2308.07915.",
        modules: &["qemicore_resource::qec::bivariate_bicycle"],
    },
    Citation {
        key: "brunin2020",
        reference: "G. Brunin, H. P. C. Miranda, M. Giantomassi, M. Royo, M. Stengel, M. J. Verstraete, X. Gonze, G.-M. Rignanese and G. Hautier, \"Electron-phonon beyond Fröhlich: dynamical quadrupoles in polar and covalent solids\", Phys. Rev. Lett. 125, 136601 (2020), arXiv:2002.00628.",
        modules: &["qemicore_pw::dfpt::quadrupole"],
    },
    Citation {
        key: "bryantsev_diallo_goddard_2008",
        reference: "V. S. Bryantsev, M. S. Diallo and W. A. Goddard III, Calculation of Solvation Free Energies of Charged Solutes Using Mixed Cluster/Continuum Models, J. Phys. Chem. B 112, 9709 (2008).",
        modules: &["qemicore_opt::cluster_continuum::cycle"],
    },
    Citation {
        key: "buckingham1959",
        reference: "A. D. Buckingham, \"Molecular quadrupole moments\", Q. Rev. Chem. Soc. 13, 183 (1959).",
        modules: &["qemicore_props::operators"],
    },
    Citation {
        key: "bultinck2007hirshfeldi",
        reference: "P. Bultinck, C. Van Alsenoy, P. W. Ayers and R. Carbo-Dorca, Critical analysis and extension of the Hirshfeld atoms in molecules, J. Chem. Phys. 126, 144111 (2007), doi:10.1063/1.2715563.",
        modules: &["qemicore_props::hirshfeld_i"],
    },
    Citation {
        key: "bursch2022",
        reference: "M. Bursch, H. Neugebauer, S. Ehlert and S. Grimme, \"Dispersion corrected r2SCAN based global hybrid functionals: r2SCANh, r2SCAN0, and r2SCAN50\", J. Chem. Phys. 156, 134105 (2022).",
        modules: &["qemicore_dft::functional::r2scan"],
    },
    Citation {
        key: "bussi2007",
        reference: "G. Bussi, D. Donadio and M. Parrinello, \"Canonical sampling through velocity rescaling\", J. Chem. Phys. 126, 014101 (2007), doi:10.1063/1.2408420; arXiv:0803.4060.",
        modules: &["qemicore_opt::md"],
    },
    Citation {
        key: "caffarel1994",
        reference: "M. Caffarel and W. Krauth, \"Exact diagonalization approach to correlated fermions in infinite dimensions: Mott transition and superconductivity\", Phys. Rev. Lett. 72, 1545 (1994).",
        modules: &["qemicore_embed::dmft", "qemicore_wannier::active_ed", "qemicore_wannier::dmft"],
    },
    Citation {
        key: "caldeweyher2019",
        reference: "E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer, S. Spicher, C. Bannwarth and S. Grimme, \"A generally applicable atomic-charge dependent London dispersion correction\", J. Chem. Phys. 150, 154122 (2019).",
        modules: &["qemicore_dft::dispersion::d4", "qemicore_dft::functional::b97m_v", "qemicore_dft::functional::wb97x_v"],
    },
    Citation {
        key: "campbell2022",
        reference: "E. T. Campbell, \"Early fault-tolerant simulations of the Hubbard model\", Quantum Sci. Technol. 7, 015007 (2022). Read as arXiv:2012.09238v4.",
        modules: &["qemicore_resource::bosonic", "qemicore_resource::hubbard::trotter"],
    },
    Citation {
        key: "cances1997",
        reference: "E. Cances, B. Mennucci and J. Tomasi, \"A new integral equation formalism for the polarizable continuum model: Theoretical background and applications to isotropic and anisotropic dielectrics\", J. Chem. Phys. 107, 3032 (1997).",
        modules: &["qemicore_solv::sensitivity", "qemicore_solv::smd"],
    },
    Citation {
        key: "cances2020",
        reference: "E. Cances, V. Ehrlacher, D. Gontier, A. Levitt and D. Lombardi, \"Numerical quadrature in the Brillouin zone for periodic Schroedinger operators\", Numer. Math. 144, 479 (2020).",
        modules: &["qemicore_pw::twoscale"],
    },
    Citation {
        key: "caricato2006",
        reference: "M. Caricato, B. Mennucci, J. Tomasi, F. Ingrosso, R. Cammi, S. Corni and G. Scalmani, J. Chem. Phys. 124, 124520 (2006).",
        modules: &["qemicore_dft::tddft::solvent"],
    },
    Citation {
        key: "carlson2015",
        reference: "R. K. Carlson, D. G. Truhlar and L. Gagliardi, \"Multiconfiguration Pair-Density Functional Theory: A Fully Translated Gradient Approximation and Its Performance for Transition Metal Dimers and the Spectroscopy of Re2Cl8(2-)\", J. Chem. Theory Comput. 11, 4077 (2015).",
        modules: &["qemicore_dft::mcpdft"],
    },
    Citation {
        key: "carter1997",
        reference: "S. Carter, S. J. Culik, and J. M. Bowman, \"Vibrational self-consistent field method for many-mode systems: A new approach and application to the vibrations of CO adsorbed on Cu(100)\", J. Chem. Phys. 107, 10458 (1997).",
        modules: &["qemicore_opt::anharmonic::vci"],
    },
    Citation {
        key: "casida1995",
        reference: "M. E. Casida, Time-dependent density functional response theory for molecules, in Recent Advances in Density Functional Methods, Part I, edited by D. P. Chong (World Scientific, Singapore, 1995), pp. 155-192.",
        modules: &["qemicore_corr::bse", "qemicore_dft::tddft::casida", "qemicore_wannier::bse"],
    },
    Citation {
        key: "ceperley1980",
        reference: "D. M. Ceperley and B. J. Alder, \"Ground State of the Electron Gas by a Stochastic Method\" (1980).",
        modules: &["qemicore_dft::functional::lda"],
    },
    Citation {
        key: "chadi1973",
        reference: "D. J. Chadi and M. L. Cohen, \"Special Points in the Brillouin Zone\", Phys. Rev. B 8, 5747 (1973).",
        modules: &["qemicore_pw::scf", "qemicore_pw::symmetry"],
    },
    Citation {
        key: "chen2020multipoles",
        reference: "H. Chen, M. Liu and T. Yan, Molecular multipoles and (hyper)polarizabilities from the Buckingham expansion: revisited, Commun. Theor. Phys. 72, 075503 (2020), doi:10.1088/1572-9494/ab8a0d; arXiv:2002.03170, Eq. (22c).",
        modules: &["qemicore_ints::backend::native::mcmurchie_davidson"],
    },
    Citation {
        key: "childs2012",
        reference: "A. M. Childs and N. Wiebe, \"Hamiltonian simulation using linear combinations of unitary operations\", Quantum Inf. Comput. 12, 901 (2012).",
        modules: &["qemicore_qir::block_encoding", "qemicore_resource::hubbard::block_encoding"],
    },
    Citation {
        key: "childs2021",
        reference: "A. M. Childs, Y. Su, M. C. Tran, N. Wiebe and S. Zhu, \"Theory of Trotter error with commutator scaling\", Phys. Rev. X 11, 011020 (2021).",
        modules: &["qemicore_estim::hadamard_test", "qemicore_opt::anharmonic::quantum", "qemicore_qir::trotter", "qemicore_resource::bosonic", "qemicore_resource::dynamics", "qemicore_resource::trotter_check"],
    },
    Citation {
        key: "claudino2019",
        reference: "D. Claudino and N. J. Mayhall, Simple and Efficient Truncation of Virtual Spaces in Embedded Wave Functions via Concentric Localization, Journal of Chemical Theory and Computation 15, 6085 (2019), doi:10.1021/acs.jctc.9b00682.",
        modules: &["qemicore_embed::projection"],
    },
    Citation {
        key: "cleve1998",
        reference: "R. Cleve, A. Ekert, C. Macchiavello and M. Mosca, \"Quantum algorithms revisited\", Proc. R. Soc. Lond. A 454, 339 (1998).",
        modules: &["qemicore_estim::hadamard_test", "qemicore_qir::qpe"],
    },
    Citation {
        key: "cococcioni2005",
        reference: "M. Cococcioni and S. de Gironcoli, \"Linear response approach to the calculation of the effective interaction parameters in the LDA+U method\", Phys. Rev. B 71, 035105 (2005).",
        modules: &["qemicore_pw::hubbard"],
    },
    Citation {
        key: "codata2018_magnetic",
        reference: "CODATA recommended values of the fundamental physical constants: 2018, NIST https://physics.nist.gov/cuu/Constants/ArchiveASCII/allascii_2018.txt.",
        modules: &["qemicore_props::hyperfine"],
    },
    Citation {
        key: "codata2018_x2c",
        reference: "CODATA recommended values of the fundamental physical constants: 2018, inverse fine-structure constant 137.035999084. https://physics.nist.gov/cuu/pdf/wall_2018.pdf",
        modules: &["qemicore_dft::x2c", "qemicore_dft::x2c::gradient", "qemicore_ints::relativistic::x2c", "qemicore_scf::x2c", "qemicore_scf::x2c::ks"],
    },
    Citation {
        key: "coleman1963",
        reference: "A. J. Coleman, \"Structure of fermion density matrices\", Rev. Mod. Phys. 35, 668 (1963).",
        modules: &["qemicore_estim::purification", "qemicore_estim::rdm"],
    },
    Citation {
        key: "condon1930ci",
        reference: "E. U. Condon, The Theory of Complex Spectra, Physical Review 36, 1121-1133 (1930), doi:10.1103/PhysRev.36.1121.",
        modules: &["qemicore_corr::casci", "qemicore_corr::sci", "qemicore_props::soc"],
    },
    Citation {
        key: "conn1991",
        reference: "A. R. Conn, N. I. M. Gould and Ph. L. Toint, \"Convergence of quasi-Newton matrices generated by the symmetric rank one update\", Math. Program. 50, 177-195 (1991).",
        modules: &["qemicore_corr::casscf"],
    },
    Citation {
        key: "conventional_affine_transport",
        reference: "A. Togo, K. Shinohara and I. Tanaka, Spglib: a software library for crystal symmetry search, arXiv:1808.01590v2 (2024), appendix C, equations C1-C4. https://arxiv.org/abs/1808.01590",
        modules: &["qemicore_pbc::conventional::crystal"],
    },
    Citation {
        key: "conventional_axis_rules",
        reference: "A. Togo, K. Shinohara and I. Tanaka, Spglib: a software library for crystal symmetry search, arXiv:1808.01590v2 (2024), section VI B. https://arxiv.org/abs/1808.01590",
        modules: &["qemicore_pbc::conventional"],
    },
    Citation {
        key: "conway1992",
        reference: "J. H. Conway and N. J. A. Sloane, \"Low-dimensional lattices. VI. Voronoi reduction of three-dimensional lattices\", Proc. R. Soc. Lond. A 436, 55 (1992).",
        modules: &["qemicore_wannier::overlaps"],
    },
    Citation {
        key: "cordero2008",
        reference: "B. Cordero, V. Gomez, A. E. Platero-Prats, M. Reves, J. Echeverria, E. Cremades, F. Barragan and S. Alvarez, \"Covalent radii revisited\", Dalton Trans. 2008, 2832.",
        modules: &["qemicore_opt::thermo::rotor::torsions", "qemicore_solv::cosmosac"],
    },
    Citation {
        key: "cp2ksigma",
        reference: "CP2K, src/rpa_sigma_functional.F (master, retrieved 2026-11-17, GPL-2.0-or-later; read, not copied).",
        modules: &["qemicore_corr::rpa"],
    },
    Citation {
        key: "crawford2021",
        reference: "O. Crawford, B. van Straaten, D. Wang, T. Parks, E. Campbell and S. Brierley, \"Efficient quantum measurement of Pauli operators in the presence of finite sampling error\", Quantum 5, 385 (2021).",
        modules: &["qemicore_estim::coefficient_splitting", "qemicore_estim::grouping", "qemicore_estim::pauli_estimation", "qemicore_estim::readout_mitigation", "qemicore_interop::hardware", "qemicore_interop::hardware_combine"],
    },
    Citation {
        key: "cross2017",
        reference: "A. W. Cross, L. S. Bishop, J. A. Smolin and J. M. Gambetta, \"Open Quantum Assembly Language\", arXiv:1707.03429 (2017).",
        modules: &["qemicore_interop::qasm3"],
    },
    Citation {
        key: "cross2022",
        reference: "A. W. Cross, A. Javadi-Abhari, T. Alexander et al., \"OpenQASM 3: A Broader and Deeper Quantum Assembly Language\", ACM Transactions on Quantum Computing 3, 12 (2022).",
        modules: &["qemicore_interop::qasm3"],
    },
    Citation {
        key: "crystallographic_translation_subgroups",
        reference: "International Tables for Crystallography, Volume A, Chapter 8.1, introduction to space-group symmetry. https://it.iucr.org/Ab/ch8o1v0001/ch8o1.pdf",
        modules: &["qemicore_pbc::primitive"],
    },
    Citation {
        key: "csaszar1998",
        reference: "A. G. Csaszar, W. D. Allen and H. F. Schaefer III, \"In pursuit of the ab initio limit for conformational energy prototypes\", J. Chem. Phys. 108, 9751 (1998).",
        modules: &["qemicore_workflow::focal_point"],
    },
    Citation {
        key: "dalcorso2005",
        reference: "A. Dal Corso and A. Mosca Conte, \"Spin-orbit coupling with ultrasoft pseudopotentials: Application to Au and Pt\", Phys. Rev. B 71, 115106 (2005), doi:10.1103/PhysRevB.71.115106.",
        modules: &["qemicore_pw::noncollinear"],
    },
    Citation {
        key: "davidson1973",
        reference: "E. R. Davidson, \"Spin-restricted open-shell self-consistent field theory\" (1973).",
        modules: &["qemicore_scf::finite_basis", "qemicore_scf::model", "qemicore_scf::model::extended", "qemicore_scf::model::general", "qemicore_scf::rohf"],
    },
    Citation {
        key: "davidson1975",
        reference: "E. R. Davidson, \"The iterative calculation of a few of the lowest eigenvalues and corresponding eigenvectors of large real-symmetric matrices\", J. Comput. Phys. 17, 87 (1975).",
        modules: &["qemicore_corr::casci::direct", "qemicore_corr::cc::eom", "qemicore_corr::cc::eom::factorized", "qemicore_corr::sci", "qemicore_dft::tddft::casida", "qemicore_dft::tddft::tda", "qemicore_opt::anharmonic::selected_vci", "qemicore_opt::hessian::davidson", "qemicore_pw::bands", "qemicore_pw::davidson", "qemicore_stateprep::dmrg", "qemicore_wannier::bloch"],
    },
    Citation {
        key: "davison1997",
        reference: "A. C. Davison and D. V. Hinkley, Bootstrap Methods and their Application, Cambridge University Press (1997).",
        modules: &["qemicore_estim::bootstrap"],
    },
    Citation {
        key: "deleeuw1980",
        reference: "S. W. de Leeuw, J. W. Perram and E. R. Smith, \"Simulation of electrostatic systems in periodic boundary conditions. I. Lattice sums and dielectric constants\", Proc. R. Soc. Lond. A 373, 27-56 (1980).",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "delfosse2020",
        reference: "N. Delfosse and G. Zemor, \"Linear-time maximum likelihood decoding of surface codes over the quantum erasure channel\", Phys. Rev. Research 2, 033042 (2020), arXiv:1703.01517.",
        modules: &["qemicore_sim::memory"],
    },
    Citation {
        key: "delfosse2021",
        reference: "N. Delfosse and N. H. Nickerson, \"Almost-linear time decoding algorithm for topological codes\", Quantum 5, 595 (2021), arXiv:1709.06218.",
        modules: &["qemicore_sim::memory"],
    },
    Citation {
        key: "delsole1993",
        reference: "R. Del Sole and R. Girlanda, \"Optical properties of semiconductors within the independent-quasiparticle approximation\", Phys. Rev. B 48, 11789 (1993), doi:10.1103/PhysRevB.48.11789 (bibliographic record checked 2026-10-19; the paper was not read).",
        modules: &["qemicore_wannier::bse"],
    },
    Citation {
        key: "dennis2002",
        reference: "E. Dennis, A. Kitaev, A. Landahl and J. Preskill, \"Topological quantum memory\", J. Math. Phys. 43, 4452 (2002).",
        modules: &["qemicore_resource::qec", "qemicore_sim::memory"],
    },
    Citation {
        key: "deprince2013",
        reference: "A. E. DePrince III and C. D. Sherrill, \"Accuracy and Efficiency of Coupled-Cluster Theory Using Density Fitting/Cholesky Decomposition, Frozen Natural Orbitals, and a t1-Transformed Hamiltonian\", J. Chem. Theory Comput. 9, 2687 (2013).",
        modules: &["qemicore_corr::cc::eom::factorized", "qemicore_corr::cc::factorized::ccsd", "qemicore_corr::cc::factorized::triples", "qemicore_corr::cc::frozen_natural", "qemicore_corr::cc::pno::domain", "qemicore_corr::cc::unrestricted::factorized::ccsd"],
    },
    Citation {
        key: "deraedt2007",
        reference: "K. De Raedt, K. Michielsen, H. De Raedt, B. Trieu, G. Arnold, M. Richter, Th. Lippert, H. Watanabe and N. Ito, \"Massive Parallel Quantum Computer Simulator\", Comput. Phys. Commun., doi:10.1016/j.cpc.2006.08.007 (arXiv:quant-ph/0608239).",
        modules: &["qemicore_dist::statevector"],
    },
    Citation {
        key: "dftd4",
        reference: "dftd4 v4.3.0, https://github.com/dftd4/dftd4, commit d5f891808c2145becdcce742f67ecc7e711067d7 (LGPL-3.0-or-later); multicharge v0.5.0, https://github.com/grimme-lab/multicharge, commit 6a5d63f9e9e29dcf13cc47cc27f33bf9015681bf (Apache-2.0); mctc-lib v0.6.1, https://github.com/grimme-lab/mctc-lib, commit c86c80002e74e7cfc48b7cc9878dd9caa85d4e70 (Apache-2.0).",
        modules: &["qemicore_dft::dispersion::d4"],
    },
    Citation {
        key: "ding2023",
        reference: "Z. Ding and L. Lin, \"Even shorter quantum circuit for phase estimation on early fault-tolerant quantum computers with applications to ground-state energy estimation\", PRX Quantum 4, 020331 (2023).",
        modules: &["qemicore_estim::gaussian_filter", "qemicore_estim::qcels"],
    },
    Citation {
        key: "ding2023b",
        reference: "Z. Ding and L. Lin, \"Simultaneous estimation of multiple eigenvalues with short-depth quantum circuit on early fault-tolerant quantum computers\", Quantum 7, 1136 (2023).",
        modules: &["qemicore_estim::qcels"],
    },
    Citation {
        key: "dirac1930",
        reference: "P. A. M. Dirac, \"Note on Exchange Phenomena in the Thomas Atom\" (1930).",
        modules: &["qemicore_dft::functional::lda"],
    },
    Citation {
        key: "dirac_picture_change",
        reference: "DIRAC X2C tutorial, picture-change transformation of property operators. https://www.diracprogram.org/doc/release-13/tutorials/two_component_hamiltonians/x2c_mol_loc.html",
        modules: &["qemicore_ints::relativistic::x2c"],
    },
    Citation {
        key: "dlmf_bessel",
        reference: "NIST Digital Library of Mathematical Functions, modified spherical Bessel functions: https://dlmf.nist.gov/10.47, https://dlmf.nist.gov/10.49, https://dlmf.nist.gov/10.51 and https://dlmf.nist.gov/10.53.",
        modules: &["qemicore_ints::relativistic::semilocal::general"],
    },
    Citation {
        key: "doktorov1977",
        reference: "E. V. Doktorov, I. A. Malkin, and V. I. Man'ko, \"Dynamical symmetry of vibronic transitions in polyatomic molecules and the Franck-Condon principle\", J. Mol. Spectrosc. 64, 302 (1977).",
        modules: &["qemicore_opt::anharmonic::duschinsky"],
    },
    Citation {
        key: "dudarev1998",
        reference: "S. L. Dudarev, G. A. Botton, S. Y. Savrasov, C. J. Humphreys and A. P. Sutton, \"Electron-energy-loss spectra and the structural stability of nickel oxide: An LSDA+U study\", Phys. Rev. B 57, 1505 (1998).",
        modules: &["qemicore_pw::forces", "qemicore_pw::hubbard"],
    },
    Citation {
        key: "dunlap1979",
        reference: "B. I. Dunlap, J. W. D. Connolly and J. R. Sabin, \"On some approximations in applications of Xα theory\", J. Chem. Phys. 71, 3396 (1979).",
        modules: &["qemicore_ints::df"],
    },
    Citation {
        key: "dupont2013",
        reference: "C. Dupont, O. Andreussi and N. Marzari, \"Self-consistent continuum solvation (SCCS): The case of charged systems\", J. Chem. Phys. 139, 214110 (2013).",
        modules: &["qemicore_pw::solvation"],
    },
    Citation {
        key: "duschinsky1937",
        reference: "F. Duschinsky, \"Zur Deutung der Elektronenspektren mehratomiger Molekuele. I. Ueber das Franck-Condon-Prinzip\", Acta Physicochim. URSS 7, 551 (1937).",
        modules: &["qemicore_opt::anharmonic::duschinsky", "qemicore_opt::anharmonic::hybrid", "qemicore_workflow::vibronic::analysis"],
    },
    Citation {
        key: "dyall1995",
        reference: "K. G. Dyall, \"The choice of a zeroth-order Hamiltonian for second-order perturbation theory with a complete active space self-consistent-field reference function\", J. Chem. Phys. 102, 4909 (1995).",
        modules: &["qemicore_corr::mrpt::nevpt2"],
    },
    Citation {
        key: "east1993",
        reference: "A. L. L. East and W. D. Allen, \"The heat of formation of NCO\", J. Chem. Phys. 99, 4638 (1993).",
        modules: &["qemicore_workflow::focal_point"],
    },
    Citation {
        key: "eckart1930",
        reference: "C. Eckart, \"The Theory and Calculation of Screening Constants\", Phys. Rev. 36, 878 (1930).",
        modules: &["qemicore_stateprep::overlap"],
    },
    Citation {
        key: "eckart1935",
        reference: "C. Eckart, \"Some Studies Concerning Rotating Axes and Polyatomic Molecules\", Phys. Rev. 47, 552 (1935).",
        modules: &["qemicore_opt::anharmonic::duschinsky"],
    },
    Citation {
        key: "eckart_1930",
        reference: "C. Eckart, The Penetration of a Potential Barrier by Electrons, Phys. Rev. 35, 1303 (1930).",
        modules: &["qemicore_opt::answers::transmission", "qemicore_opt::answers::tunnelling"],
    },
    Citation {
        key: "ecp_moment_definition",
        reference: "NWChem documentation, Effective Core Potentials, https://nwchemgit.github.io/ECP.html; ORCA 6.1 Manual, Electrical Properties, https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/electric.html",
        modules: &["qemicore_props::ecp"],
    },
    Citation {
        key: "edmonds1965",
        reference: "J. Edmonds, \"Paths, trees, and flowers\", Canad. J. Math. 17, 449-467 (1965); J. Edmonds, \"Maximum matching and a polyhedron with 0,1-vertices\", J. Res. Natl. Bur. Stand. 69B, 125-130 (1965).",
        modules: &["qemicore_sim::memory"],
    },
    Citation {
        key: "efron1979",
        reference: "B. Efron, \"Bootstrap methods: another look at the jackknife\", Annals of Statistics 7, 1-26 (1979).",
        modules: &["qemicore_estim::bootstrap"],
    },
    Citation {
        key: "engelage2018",
        reference: "E. Engelage, N. Schulz, F. Heinen, S. M. Huber, D. G. Truhlar and C. J. Cramer, \"Refined SMD Parameters for Bromine and Iodine Accurately Model Halogen-Bonding Interactions in Solution\", Chem. Eur. J. 24, 15983 (2018), doi:10.1002/chem.201803652.",
        modules: &["qemicore_solv::smd"],
    },
    Citation {
        key: "environ_input",
        reference: "Environ documentation, input reference (environ.readthedocs.io/en/latest/input/environ_input.html), read 2026-11-09.",
        modules: &["qemicore_pw::solvation"],
    },
    Citation {
        key: "epperly2022",
        reference: "E. N. Epperly, L. Lin and Y. Nakatsukasa, \"A theory of quantum subspace diagonalization\", SIAM J. Matrix Anal. Appl. 43, 1263 (2022).",
        modules: &["qemicore_estim::krylov", "qemicore_estim::krylov_solver", "qemicore_estim::subspace_expansion"],
    },
    Citation {
        key: "erhard2022",
        reference: "J. Erhard, S. Fauser, E. Trushin and A. Goerling, \"Scaled sigma-functionals for the Kohn-Sham correlation energy with scaling functions from the homogeneous electron gas\", J. Chem. Phys. 157, 114105 (2022), doi:10.1063/5.0101641 (bibliographic record checked against Crossref 2026-11-17; the paper was not read).",
        modules: &["qemicore_corr::rpa"],
    },
    Citation {
        key: "eriksson2019",
        reference: "F. Eriksson, E. Fransson and P. Erhart, \"The hiphive package for the extraction of high-order force constants by machine learning\", Adv. Theory Simul. 2, 1800184 (2019).",
        modules: &["qemicore_opt::phonons::regression"],
    },
    Citation {
        key: "ewald1921",
        reference: "P. P. Ewald, \"Die Berechnung optischer und elektrostatischer Gitterpotentiale\", Ann. Phys. 369, 253 (1921).",
        modules: &["qemicore_gbloch::fitting", "qemicore_pbc::ewald", "qemicore_pw::dfpt", "qemicore_pw::dfpt::phonon"],
    },
    Citation {
        key: "eyring_1935",
        reference: "H. Eyring, The Activated Complex in Chemical Reactions, J. Chem. Phys. 3, 107 (1935).",
        modules: &["qemicore_opt::answers::tst"],
    },
    Citation {
        key: "fauser2021",
        reference: "S. Fauser, E. Trushin, C. Neiss and A. Goerling, \"Chemical accuracy with sigma-functionals for the Kohn-Sham correlation energy optimized for different input orbitals and eigenvalues\", J. Chem. Phys. 155, 134111 (2021), doi:10.1063/5.0059641 (record as listed by the sigma4pyscf README; the paper was not read).",
        modules: &["qemicore_corr::rpa"],
    },
    Citation {
        key: "feit1982",
        reference: "M. D. Feit, J. A. Fleck Jr., and A. Steiger, \"Solution of the Schrödinger equation by a spectral method\", J. Comput. Phys. 47, 412 (1982).",
        modules: &["qemicore_opt::anharmonic::quantum", "qemicore_qir::nuclear"],
    },
    Citation {
        key: "fernandez_ramos_2007",
        reference: "A. Fernandez-Ramos, B. A. Ellingson, R. Meana-Paneda, J. M. C. Marques and D. G. Truhlar, Symmetry numbers and chemical reaction rates, Theor. Chem. Acc. 118, 813 (2007).",
        modules: &["qemicore_opt::answers::tst"],
    },
    Citation {
        key: "feyereisen1993",
        reference: "M. Feyereisen, G. Fitzgerald and A. Komornicki, \"Use of approximate integrals in ab initio theory. An application in MP2 energy calculations\", Chem. Phys. Lett. 208, 359 (1993).",
        modules: &["qemicore_gbloch::mp2"],
    },
    Citation {
        key: "feynman1939",
        reference: "R. P. Feynman, \"Forces in molecules\", Phys. Rev. 56, 340 (1939).",
        modules: &["qemicore_estim::force_cost", "qemicore_pw::forces", "qemicore_resource::materials::downfolding", "qemicore_wannier::kanamori", "qemicore_workflow::force_cost"],
    },
    Citation {
        key: "field1990",
        reference: "M. J. Field, P. A. Bash and M. Karplus, \"A combined quantum mechanical and molecular mechanical potential for molecular dynamics simulations\", J. Comput. Chem. 11, 700 (1990).",
        modules: &["qemicore_solv::embedding", "qemicore_solv::gradient"],
    },
    Citation {
        key: "finley1998",
        reference: "J. Finley, P.-A. Malmqvist, B. O. Roos and L. Serrano-Andres, \"The multi-state CASPT2 method\", Chem. Phys. Lett. 288, 299 (1998).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "fisicaro2016",
        reference: "G. Fisicaro, L. Genovese, O. Andreussi, N. Marzari and S. Goedecker, \"A generalized Poisson and Poisson-Boltzmann solver for electrostatic environments\", J. Chem. Phys. 144, 014103 (2016); arXiv:1509.00680.",
        modules: &["qemicore_solv::sccs::molecular"],
    },
    Citation {
        key: "fletcher1970",
        reference: "R. Fletcher, \"A new approach to variable metric algorithms\", Comput. J. 13, 317 (1970).",
        modules: &["qemicore_opt::cell", "qemicore_opt::internal::optimizer", "qemicore_opt::internal::optimizer::reset", "qemicore_opt::rfo"],
    },
    Citation {
        key: "floresmoreno2006",
        reference: "R. Flores-Moreno, R. J. Alvarez-Mendez, A. Vela and A. M. Koster, \"Half-numerical evaluation of pseudopotential integrals\", J. Comput. Chem. 27, 1009 (2006) (entered from memory, unverified).",
        modules: &["qemicore_ints::relativistic::semilocal::general"],
    },
    Citation {
        key: "flyvbjerg1989",
        reference: "H. Flyvbjerg and H. G. Petersen, \"Error estimates on averages of correlated data\", J. Chem. Phys. 91, 461 (1989).",
        modules: &["qemicore_opt::md", "qemicore_wannier::afqmc"],
    },
    Citation {
        key: "fomichev2024",
        reference: "S. Fomichev, K. Hejazi, M. S. Zini, M. Kiser, J. Fraxanet, P. A. M. Casares, A. Delgado, J. Huh, A.-C. Voigt, J. E. Mueller and J. M. Arrazola, \"Initial state preparation for quantum chemistry on quantum computers\", PRX Quantum 5, 040339 (2024).",
        modules: &["qemicore_stateprep::sum_of_slaters"],
    },
    Citation {
        key: "foresman1992cis",
        reference: "J. B. Foresman, M. Head-Gordon, J. A. Pople and M. J. Frisch, Toward a systematic molecular orbital theory for excited states, The Journal of Physical Chemistry 96, 135-149 (1992).",
        modules: &["qemicore_dft::tddft::tda"],
    },
    Citation {
        key: "forsberg1997",
        reference: "N. Forsberg and P.-A. Malmqvist, \"Multiconfiguration perturbation theory with imaginary level shift\", Chem. Phys. Lett. 274, 196 (1997).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "foulkes1989",
        reference: "W. M. C. Foulkes and R. Haydock, \"Tight-binding models and density-functional theory\", Phys. Rev. B 39, 12520 (1989).",
        modules: &["qemicore_pw::scf"],
    },
    Citation {
        key: "fowler2012",
        reference: "A. G. Fowler, M. Mariantoni, J. M. Martinis and A. N. Cleland, \"Surface codes: Towards practical large-scale quantum computation\", Phys. Rev. A 86, 032324 (2012).",
        modules: &["qemicore_resource::qec", "qemicore_sim::memory"],
    },
    Citation {
        key: "friesner1985",
        reference: "R. A. Friesner, \"Solution of self-consistent field electronic structure equations by a pseudospectral method\", Chem. Phys. Lett. 116, 39 (1985).",
        modules: &["qemicore_dft::cosx", "qemicore_ints::seminumerical_k"],
    },
    Citation {
        key: "frisch2016",
        reference: "M. J. Frisch et al., Gaussian 16 (Gaussian, Inc., Wallingford CT, 2016): the program whose input and output layouts are read; a program citation, not a paper.",
        modules: &["qemicore_interop::chem::gaussian_input", "qemicore_interop::chem::gaussian_log", "qemicore_interop::chem::translate", "qemicore_interop::fchk"],
    },
    Citation {
        key: "fukui1970",
        reference: "K. Fukui, \"A formulation of the reaction coordinate\", J. Phys. Chem. 74, 4161 (1970).",
        modules: &["qemicore_opt::irc"],
    },
    Citation {
        key: "furness2020",
        reference: "J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew and J. Sun, \"Accurate and Numerically Efficient r2SCAN Meta-Generalized Gradient Approximation\" (2020).",
        modules: &["qemicore_dft::functional::r2scan", "qemicore_dft::functional::scan"],
    },
    Citation {
        key: "galil1986",
        reference: "Z. Galil, \"Efficient algorithms for finding maximum matching in graphs\", ACM Comput. Surv. 18, 23-38 (1986).",
        modules: &["qemicore_sim::memory"],
    },
    Citation {
        key: "gamess_rohf",
        reference: "GAMESS documentation, \"Further information: High spin open shell SCF (ROHF)\" (discussion attributed to J. A. Montgomery), read at https://open.spec.org/hpc96/docs/RelatedPublications/gamess/refs.html on 2026-11-30.",
        modules: &["qemicore_scf::rohf"],
    },
    Citation {
        key: "garrod1964",
        reference: "C. Garrod and J. K. Percus, \"Reduction of the N-particle variational problem\", J. Math. Phys. 5, 1756 (1964).",
        modules: &["qemicore_estim::purification"],
    },
    Citation {
        key: "garza2019",
        reference: "A. J. Garza, \"Solvation Entropy Made Simple\", J. Chem. Theory Comput. 15, 3204 (2019), doi:10.1021/acs.jctc.9b00214; arXiv:1901.11128.",
        modules: &["qemicore_opt::thermo::solvation"],
    },
    Citation {
        key: "geometricHessianTransform",
        reference: "geomeTRIC developer source, geometric/internal.py, InternalCoordinates.calcHess and calcHessCart. https://github.com/leeping/geomeTRIC/blob/master/geometric/internal.py (accessed 2026-09-17).",
        modules: &["qemicore_opt::internal::optimizer", "qemicore_opt::internal::optimizer::reset"],
    },
    Citation {
        key: "geometricHowItWorks",
        reference: "geomeTRIC 1.1 documentation, How It Works, Internal coordinate setup and Conversion to Cartesian step. https://geometric.readthedocs.io/en/latest/how-it-works.html (accessed 2026-09-16).",
        modules: &["qemicore_opt::internal::optimizer", "qemicore_opt::internal::optimizer::reset"],
    },
    Citation {
        key: "georges1996",
        reference: "A. Georges, G. Kotliar, W. Krauth and M. J. Rozenberg, \"Dynamical mean-field theory of strongly correlated fermion systems and the limit of infinite dimensions\", Rev. Mod. Phys. 68, 13 (1996).",
        modules: &["qemicore_embed::dmft", "qemicore_resource::materials::downfolding", "qemicore_wannier::active_ed", "qemicore_wannier::crossover", "qemicore_wannier::dmft"],
    },
    Citation {
        key: "georges2013",
        reference: "A. Georges, L. de' Medici and J. Mravlje, \"Strong Correlations from Hund's Coupling\", Annu. Rev. Condens. Matter Phys. 4, 137 (2013).",
        modules: &["qemicore_wannier::kanamori"],
    },
    Citation {
        key: "ghigo2004",
        reference: "G. Ghigo, B. O. Roos and P.-A. Malmqvist, \"A modified definition of the zeroth-order Hamiltonian in multiconfigurational perturbation theory (CASPT2)\", Chem. Phys. Lett. 396, 142 (2004).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "giannozzi2009",
        reference: "P. Giannozzi et al., \"QUANTUM ESPRESSO: a modular and open-source software project for quantum simulations of materials\", J. Phys.: Condens. Matter 21, 395502 (2009).",
        modules: &["qemicore_interop::materials::qe_xml", "qemicore_pw::noncollinear"],
    },
    Citation {
        key: "giannozzi2017",
        reference: "P. Giannozzi et al., \"Advanced capabilities for materials modelling with Quantum ESPRESSO\", J. Phys.: Condens. Matter 29, 465901 (2017).",
        modules: &["qemicore_interop::materials::qe_xml"],
    },
    Citation {
        key: "gidney2018",
        reference: "C. Gidney, \"Halving the cost of quantum addition\", Quantum 2, 74 (2018).",
        modules: &["qemicore_resource::hubbard::trotter"],
    },
    Citation {
        key: "gidney2021",
        reference: "C. Gidney, \"Stim: a fast stabilizer circuit simulator\", Quantum 5, 497 (2021), arXiv:2103.02202.",
        modules: &["qemicore_sim::frame", "qemicore_sim::memory"],
    },
    Citation {
        key: "gidney2021honeycomb",
        reference: "C. Gidney, M. Newman, A. Fowler and M. Broughton, \"A Fault-Tolerant Honeycomb Memory\", Quantum 5, 605 (2021), arXiv:2108.10457.",
        modules: &["qemicore_sim::memory"],
    },
    Citation {
        key: "gidney2024cultivation",
        reference: "C. Gidney, N. Shutty and C. Jones, \"Magic state cultivation: growing T states as cheap as CNOT gates\", arXiv:2409.17595 (2024).",
        modules: &["qemicore_resource::factory"],
    },
    Citation {
        key: "gilson_irikura_2010",
        reference: "Gilson and Irikura, J. Phys. Chem. B 114 (2010), 16304-16317, DOI 10.1021/jp110434s; https://pmc.ncbi.nlm.nih.gov/articles/PMC3079527/. The 2013 correction DOI 10.1021/jp401194k concerns a binding example not implemented here.",
        modules: &["qemicore_opt::thermo::rotor::axial_symmetry", "qemicore_opt::thermo::rotor::counting", "qemicore_opt::thermo::rotor::equivariance"],
    },
    Citation {
        key: "giner2020",
        reference: "E. Giner, A. Scemama, P.-F. Loos and J. Toulouse, \"A basis-set error correction based on density-functional theory for strongly correlated molecular systems\", read as arXiv:2001.11832; the journal reference, J. Chem. Phys. 152, 174104 (2020), was not checked.",
        modules: &["qemicore_corr::dbbsc"],
    },
    Citation {
        key: "giuliani2005",
        reference: "G. F. Giuliani and G. Vignale, Quantum Theory of the Electron Liquid, Cambridge University Press (2005).",
        modules: &["qemicore_pbc::plane_wave::coulomb"],
    },
    Citation {
        key: "golub1969",
        reference: "G. H. Golub and J. H. Welsch, \"Calculation of Gauss quadrature rules\", Math. Comp. 23, 221 (1969).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "gonzalez1990",
        reference: "C. Gonzalez and H. B. Schlegel, \"Reaction path following in mass-weighted internal coordinates\", J. Phys. Chem. 94, 5523 (1990).",
        modules: &["qemicore_opt::irc"],
    },
    Citation {
        key: "gonzalez2010",
        reference: "A. Gonzalez, Measurement of areas on a sphere using Fibonacci and latitude-longitude lattices, Math. Geosci. 42, 49 (2010).",
        modules: &["qemicore_opt::cluster_continuum::placement"],
    },
    Citation {
        key: "gonze1997",
        reference: "X. Gonze and C. Lee, \"Dynamical matrices, Born effective charges, dielectric permittivity tensors, and interatomic force constants from density-functional perturbation theory\", Phys. Rev. B 55, 10355 (1997).",
        modules: &["qemicore_opt::phonons::non_analytic", "qemicore_opt::phonons::reciprocal", "qemicore_pw::dfpt", "qemicore_pw::dfpt::phonon"],
    },
    Citation {
        key: "good1953",
        reference: "I. J. Good, \"The population frequencies of species and the estimation of population parameters\", Biometrika 40, 237 (1953).",
        modules: &["qemicore_estim::sample_diagonalisation"],
    },
    Citation {
        key: "gorigiorgi2006",
        reference: "P. Gori-Giorgi and A. Savin, \"Properties of short-range and long-range correlation energy density functionals from electron-electron coalescence\", read as arXiv:cond-mat/0511221; the journal reference, Phys. Rev. A 73, 032506 (2006), was not checked.",
        modules: &["qemicore_corr::dbbsc"],
    },
    Citation {
        key: "gottesman1998",
        reference: "D. Gottesman, \"The Heisenberg representation of quantum computers\", arXiv:quant-ph/9807006 (1998).",
        modules: &["qemicore_sim::stabilizer"],
    },
    Citation {
        key: "granovsky2011",
        reference: "A. A. Granovsky, \"Extended multi-configuration quasi-degenerate perturbation theory: The new approach to multi-state multi-reference perturbation theory\", J. Chem. Phys. 134, 214113 (2011).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "grimme2003",
        reference: "S. Grimme, \"Improved second-order Moller-Plesset perturbation theory by separate scaling of parallel- and antiparallel-spin pair correlation energies\", J. Chem. Phys. 118, 9095 (2003).",
        modules: &["qemicore_corr::mp2", "qemicore_gbloch::mp2", "qemicore_workflow::double_hybrid"],
    },
    Citation {
        key: "grimme2006doublehybrid",
        reference: "S. Grimme, \"Semiempirical hybrid density functional with perturbative second-order correlation\", J. Chem. Phys. 124, 034108 (2006).",
        modules: &["qemicore_workflow::double_hybrid"],
    },
    Citation {
        key: "grimme2010",
        reference: "S. Grimme, J. Antony, S. Ehrlich and H. Krieg, \"A consistent and accurate ab initio parametrization of density functional dispersion correction (DFT-D) for the 94 elements H-Pu\", J. Chem. Phys. 132, 154104 (2010).",
        modules: &["qemicore_dft::dispersion::d3"],
    },
    Citation {
        key: "grimme2011",
        reference: "S. Grimme, S. Ehrlich and L. Goerigk, \"Effect of the damping function in dispersion corrected density functional theory\", J. Comput. Chem. 32, 1456 (2011).",
        modules: &["qemicore_dft::dispersion::d3"],
    },
    Citation {
        key: "grimme2012",
        reference: "S. Grimme, \"Supramolecular Binding Thermodynamics by Dispersion-Corrected Density Functional Theory\", Chem. Eur. J. 18, 9955 (2012).",
        modules: &["qemicore_opt::thermo", "qemicore_opt::vibrations::uncertainty"],
    },
    Citation {
        key: "guido2016pisalr",
        reference: "C. A. Guido and S. Caprasecca, \"Corrected Linear Response: State-specific correction to solvent polarization response\", MoLECoLab white paper, University of Pisa (March 2016).",
        modules: &["qemicore_dft::tddft::solvent", "qemicore_solv::nonequilibrium"],
    },
    Citation {
        key: "gum_2008",
        reference: "Joint Committee for Guides in Metrology, Evaluation of measurement data - Guide to the expression of uncertainty in measurement, JCGM 100:2008 (GUM 1995 with minor corrections), BIPM, 2008.",
        modules: &["qemicore_uq::propagate::delta", "qemicore_uq::propagate::linear", "qemicore_workflow::stationary::budget"],
    },
    Citation {
        key: "guo2016nevpt",
        reference: "S. Guo, M. A. Watson, W. Hu, Q. Sun and G. K.-L. Chan, N-electron valence state perturbation theory based on a density matrix renormalization group reference function, with applications to the chromium dimer and poly-p-phenylene vinylene oligomer, arXiv:1512.08137v4 (2016), section 2.3.",
        modules: &["qemicore_corr::dyall"],
    },
    Citation {
        key: "guo2018",
        reference: "Y. Guo, C. Riplinger, U. Becker, D. G. Liakos, Y. Minenkov, L. Cavallo and F. Neese, \"Communication: An improved linear scaling perturbative triples correction for the domain based local pair-natural orbital based singles and doubles coupled cluster method [DLPNO-CCSD(T)]\", J. Chem. Phys. 148, 011101 (2018).",
        modules: &["qemicore_corr::cc::pno::domain"],
    },
    Citation {
        key: "gyevinagy2021",
        reference: "L. Gyevi-Nagy, M. Kallay and P. R. Nagy, \"Accurate Reduced-Cost CCSD(T) Energies: Parallel Implementation, Benchmarks, and Large-Scale Applications\", J. Chem. Theory Comput. 17, 860 (2021).",
        modules: &["qemicore_corr::cc::frozen_natural"],
    },
    Citation {
        key: "gygi1986",
        reference: "F. Gygi and A. Baldereschi, \"Self-consistent Hartree-Fock and screened-exchange calculations in solids: Application to silicon\", Phys. Rev. B 34, 4405 (1986).",
        modules: &["qemicore_embed::qdet_pw", "qemicore_pw::exchange", "qemicore_wannier::bse", "qemicore_wannier::crpa", "qemicore_wannier::gw"],
    },
    Citation {
        key: "hall_crystal_reference",
        reference: "Spglib v2.7.0, commit 12355c77fb7c505a55f52cae36341d73b781a065, explicitly BSD-3-Clause reference tables src/spg_database.c and src/sitesym_database.c. https://github.com/spglib/spglib/tree/12355c77fb7c505a55f52cae36341d73b781a065/src",
        modules: &["qemicore_pbc::hall::crystal", "qemicore_pbc::hall::fit"],
    },
    Citation {
        key: "hamann2013",
        reference: "D. R. Hamann, \"Optimized norm-conserving Vanderbilt pseudopotentials\", Phys. Rev. B 88, 085117 (2013).",
        modules: &["qemicore_pw::hamiltonian", "qemicore_pw::noncollinear"],
    },
    Citation {
        key: "haner2017",
        reference: "T. Häner and D. S. Steiger, \"0.5 Petabyte Simulation of a 45-Qubit Quantum Circuit\", Proceedings of SC17, the International Conference for High Performance Computing, Networking, Storage and Analysis, Article 33 (2017), doi:10.1145/3126908.3126947.",
        modules: &["qemicore_dist::statevector"],
    },
    Citation {
        key: "hansen2015bob",
        reference: "K. Hansen, F. Biegler, R. Ramakrishnan, W. Pronobis, O. A. von Lilienfeld, K.-R. Mueller and A. Tkatchenko, \"Machine Learning Predictions of Molecular Properties: Accurate Many-Body Potentials and Nonlocality in Chemical Space\", J. Phys. Chem. Lett. 6, 2326 (2015).",
        modules: &["qemicore_uq::learned::invariants"],
    },
    Citation {
        key: "harris1985",
        reference: "J. Harris, \"Simplified method for calculating the energy of weakly interacting fragments\", Phys. Rev. B 31, 1770 (1985).",
        modules: &["qemicore_pw::noncollinear", "qemicore_pw::scf", "qemicore_pw::twoscale"],
    },
    Citation {
        key: "harris2008",
        reference: "F. E. Harris, \"Incomplete Bessel, generalized incomplete gamma, or leaky aquifer functions\", J. Comput. Appl. Math. 215, 260-269 (2008).",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "haser1989",
        reference: "M. Häser and R. Ahlrichs, \"Improvements on the direct SCF method\", J. Comput. Chem. 10, 104 (1989).",
        modules: &["qemicore_dist::fock", "qemicore_ints::backend::native::mcmurchie_davidson", "qemicore_ints::backend::native::s_only", "qemicore_ints::cholesky", "qemicore_ints::screening", "qemicore_scf::provider::screened"],
    },
    Citation {
        key: "haydock1972",
        reference: "R. Haydock, V. Heine and M. J. Kelly, Electronic structure based on the local atomic environment for tight-binding bands, Journal of Physics C: Solid State Physics 5, 2845-2858 (1972).",
        modules: &["qemicore_estim::krylov_solver", "qemicore_wannier::active_ed"],
    },
    Citation {
        key: "hedin1965",
        reference: "L. Hedin, \"New Method for Calculating the One-Particle Green's Function with Application to the Electron-Gas Problem\", Phys. Rev. 139, A796 (1965), doi:10.1103/PhysRev.139.A796 (bibliographic record checked 2026-10-18; the paper was not read).",
        modules: &["qemicore_corr::gw", "qemicore_wannier::gw"],
    },
    Citation {
        key: "helgaker1997",
        reference: "T. Helgaker, W. Klopper, H. Koch and J. Noga, \"Basis-set convergence of correlated calculations on water\", J. Chem. Phys. 106, 9639 (1997).",
        modules: &["qemicore_workflow::focal_point"],
    },
    Citation {
        key: "helgaker2000",
        reference: "T. Helgaker, P. Jorgensen and J. Olsen, \"Molecular Electronic-Structure Theory\", Wiley, 2000.",
        modules: &["qemicore_corr::casscf", "qemicore_corr::casscf::factorized", "qemicore_estim::property", "qemicore_estim::rdm", "qemicore_gbloch::fitting", "qemicore_gbloch::overlap", "qemicore_ints::backend::native::mcmurchie_davidson", "qemicore_ints::magnetic", "qemicore_ints::relativistic::soc::mean_field", "qemicore_props::gtensor", "qemicore_props::operators", "qemicore_props::soc"],
    },
    Citation {
        key: "hellman2011",
        reference: "O. Hellman, I. A. Abrikosov and S. I. Simak, \"Lattice dynamics of anharmonic solids from first principles\", Phys. Rev. B 84, 180301 (2011).",
        modules: &["qemicore_opt::phonons::tdep"],
    },
    Citation {
        key: "helmichparis2021",
        reference: "B. Helmich-Paris, B. de Souza, F. Neese and R. Izsák, \"An improved chain of spheres for exchange algorithm\", J. Chem. Phys. 155, 104109 (2021), doi:10.1063/5.0058766.",
        modules: &["qemicore_scf::provider::rijcosx"],
    },
    Citation {
        key: "henkelman2000a",
        reference: "G. Henkelman and H. Jonsson, \"Improved tangent estimate in the nudged elastic band method for finding minimum energy paths and saddle points\", J. Chem. Phys. 113, 9978 (2000).",
        modules: &["qemicore_opt::neb"],
    },
    Citation {
        key: "henkelman2000b",
        reference: "G. Henkelman, B. P. Uberuaga and H. Jonsson, \"A climbing image nudged elastic band method for finding saddle points and minimum energy paths\", J. Chem. Phys. 113, 9901 (2000).",
        modules: &["qemicore_opt::neb"],
    },
    Citation {
        key: "herbert2022",
        reference: "J. M. Herbert, \"Dielectric continuum methods for quantum chemistry\", arXiv:2203.06846 (2022).",
        modules: &["qemicore_dft::tddft::solvent", "qemicore_solv::nonequilibrium", "qemicore_solv::outlying", "qemicore_solv::sensitivity"],
    },
    Citation {
        key: "herbst2021ldos",
        reference: "M. F. Herbst and A. Levitt, \"Black-box inhomogeneous preconditioning for self-consistent field iterations in density functional theory\", J. Phys.: Condens. Matter 33, 085503 (2021).",
        modules: &["qemicore_pw::scf"],
    },
    Citation {
        key: "hess1996amfi",
        reference: "B. A. Hess, C. M. Marian, U. Wahlgren and O. Gropen, \"A mean-field spin-orbit method applicable to correlated wavefunctions\", Chem. Phys. Lett. 251, 365-371 (1996).",
        modules: &["qemicore_ints::relativistic::soc::mean_field", "qemicore_props::gtensor"],
    },
    Citation {
        key: "hestenes1952",
        reference: "M. R. Hestenes and E. Stiefel, \"Methods of conjugate gradients for solving linear systems\", J. Res. Natl. Bur. Stand. 49, 409 (1952).",
        modules: &["qemicore_corr::mrpt::caspt2", "qemicore_solv::cpcm", "qemicore_solv::smd"],
    },
    Citation {
        key: "hestenes1958",
        reference: "M. R. Hestenes, \"Inversion of matrices by biorthogonalization and related results\", J. Soc. Indust. Appl. Math. 6, 51 (1958).",
        modules: &["qemicore_sim::mps"],
    },
    Citation {
        key: "heyd2003",
        reference: "J. Heyd, G. E. Scuseria and M. Ernzerhof, \"Hybrid functionals based on a screened Coulomb potential\", J. Chem. Phys. 118, 8207 (2003).",
        modules: &["qemicore_pw::exchange"],
    },
    Citation {
        key: "heyes1977",
        reference: "D. M. Heyes, M. Barber and J. H. R. Clarke, \"Molecular dynamics computer simulation of surface properties of crystalline potassium chloride\", J. Chem. Soc., Faraday Trans. 2 73, 1485-1496 (1977).",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "hirao1982",
        reference: "K. Hirao and H. Nakatsuji, \"A generalization of the Davidson's method to large nonsymmetric eigenvalue problems\", J. Comput. Phys. 45, 246 (1982).",
        modules: &["qemicore_corr::cc::eom", "qemicore_corr::cc::eom::factorized"],
    },
    Citation {
        key: "hirata1999tda",
        reference: "S. Hirata and M. Head-Gordon, Time-dependent density functional theory within the Tamm-Dancoff approximation, Chemical Physics Letters 314, 291-299 (1999).",
        modules: &["qemicore_dft::tddft::tda"],
    },
    Citation {
        key: "hirata2004",
        reference: "S. Hirata, R. Podeszwa, M. Tobita and R. J. Bartlett, \"Coupled-cluster singles and doubles for extended systems\", J. Chem. Phys. 120, 2581 (2004).",
        modules: &["qemicore_corr::cc::ccsd"],
    },
    Citation {
        key: "hirsch1983",
        reference: "J. E. Hirsch, \"Discrete Hubbard-Stratonovich transformation for fermion lattice models\", Phys. Rev. B 28, 4059 (1983).",
        modules: &["qemicore_wannier::afqmc"],
    },
    Citation {
        key: "ho_coote_2010",
        reference: "J. Ho and M. L. Coote, A universal approach for continuum solvent pKa calculations: are we there yet?, Theor. Chem. Acc. 125, 3 (2010).",
        modules: &["qemicore_opt::answers::acidity"],
    },
    Citation {
        key: "hoeffding1963",
        reference: "W. Hoeffding, \"Probability inequalities for sums of bounded random variables\", J. Am. Stat. Assoc. 58, 13 (1963).",
        modules: &["qemicore_estim::force_cost", "qemicore_estim::gaussian_filter", "qemicore_estim::hadamard_test", "qemicore_estim::pauli_estimation", "qemicore_estim::property", "qemicore_estim::robust_phase_estimation", "qemicore_estim::shadows", "qemicore_estim::statistical_phase_estimation", "qemicore_opt::anharmonic::quantum", "qemicore_resource::bosonic"],
    },
    Citation {
        key: "holmes2016",
        reference: "A. A. Holmes, N. M. Tubman and C. J. Umrigar, \"Heat-Bath Configuration Interaction: An Efficient Selected Configuration Interaction Algorithm Inspired by Heat-Bath Sampling\", J. Chem. Theory Comput. 12, 3674 (2016).",
        modules: &["qemicore_corr::sci", "qemicore_corr::sci::factorized"],
    },
    Citation {
        key: "holmes2017",
        reference: "A. A. Holmes, C. J. Umrigar and S. Sharma, \"Excited states using semistochastic heat-bath configuration interaction\", arXiv:1708.03456, doi:10.1063/1.4998614.",
        modules: &["qemicore_corr::sci"],
    },
    Citation {
        key: "horn1987",
        reference: "B. K. P. Horn, \"Closed-form solution of absolute orientation using unit quaternions\", J. Opt. Soc. Am. A 4, 629 (1987).",
        modules: &["qemicore_opt::anharmonic::duschinsky"],
    },
    Citation {
        key: "hougen1965",
        reference: "J. T. Hougen and J. K. G. Watson, \"Anomalous rotational line intensities in electronic transitions of polyatomic molecules: axis-switching\", Can. J. Phys. 43, 298 (1965).",
        modules: &["qemicore_opt::anharmonic::duschinsky"],
    },
    Citation {
        key: "householder1958",
        reference: "A. S. Householder, \"Unitary Triangularization of a Nonsymmetric Matrix\", J. ACM 5, 339 (1958).",
        modules: &["qemicore_stateprep::mps_prep"],
    },
    Citation {
        key: "hsieh2010",
        reference: "C.-M. Hsieh, S. I. Sandler and S.-T. Lin, \"Improvements of COSMO-SAC for vapor-liquid and liquid-liquid equilibrium predictions\", Fluid Phase Equilib. 297, 90 (2010).",
        modules: &["qemicore_solv::cosmosac"],
    },
    Citation {
        key: "huang1950",
        reference: "K. Huang and A. Rhys, \"Theory of light absorption and non-radiative transitions in F-centres\", Proc. R. Soc. London A 204, 406 (1950).",
        modules: &["qemicore_workflow::vibronic::analysis"],
    },
    Citation {
        key: "huang2020",
        reference: "H.-Y. Huang, R. Kueng and J. Preskill, \"Predicting many properties of a quantum system from very few measurements\", Nature Physics 16, 1050 (2020).",
        modules: &["qemicore_estim::fermionic_shadows", "qemicore_estim::force_cost", "qemicore_estim::shadows"],
    },
    Citation {
        key: "huang2020weighted",
        reference: "S. Huang, M. Newman and K. R. Brown, \"Fault-tolerant weighted union-find decoding on the toric code\", Phys. Rev. A 102, 012419 (2020), arXiv:2004.04693.",
        modules: &["qemicore_sim::memory"],
    },
    Citation {
        key: "hubbard1963",
        reference: "J. Hubbard, \"Electron correlations in narrow energy bands\", Proc. R. Soc. Lond. A 276, 238 (1963).",
        modules: &["qemicore_embed::lattice", "qemicore_resource::materials::downfolding", "qemicore_wannier::ed", "qemicore_wannier::interactions", "qemicore_wannier::model"],
    },
    Citation {
        key: "huh2015",
        reference: "J. Huh, G. G. Guerreschi, B. Peropadre, J. R. McClean, and A. Aspuru-Guzik, \"Boson sampling for molecular vibronic spectra\", Nat. Photonics 9, 615 (2015).",
        modules: &["qemicore_opt::anharmonic::duschinsky", "qemicore_opt::anharmonic::quantum", "qemicore_qir::vibronic", "qemicore_resource::bosonic"],
    },
    Citation {
        key: "huron1973",
        reference: "B. Huron, J. P. Malrieu and P. Rancurel, \"Iterative perturbation calculations of ground and excited state energies from multiconfigurational zeroth-order wavefunctions\", J. Chem. Phys. 58, 5745 (1973).",
        modules: &["qemicore_corr::sci"],
    },
    Citation {
        key: "hybertsen1987",
        reference: "M. S. Hybertsen and S. G. Louie, \"Ab initio static dielectric matrices from the density-functional approach. I. Formulation and application to semiconductors and insulators\", Phys. Rev. B 35, 5585 (1987).",
        modules: &["qemicore_corr::gw", "qemicore_wannier::crpa", "qemicore_wannier::frequency", "qemicore_wannier::gw", "qemicore_wannier::head", "qemicore_wannier::polarisation", "qemicore_wannier::velocity"],
    },
    Citation {
        key: "ihm1979",
        reference: "J. Ihm, A. Zunger and M. L. Cohen, \"Momentum-space formalism for the total energy of solids\", J. Phys. C: Solid State Phys. 12, 4409 (1979).",
        modules: &["qemicore_pw::forces", "qemicore_pw::scf"],
    },
    Citation {
        key: "integer_row_hermite",
        reference: "FLINT documentation, fmpz_mat.h, Hermite normal form. https://flintlib.org/doc/fmpz_mat.html",
        modules: &["qemicore_pbc::primitive"],
    },
    Citation {
        key: "islam2023",
        reference: "S. M. R. Islam, F. Khezeli, S. Ringe and C. Plaisance, \"A nonlocal and nonlinear implicit electrolyte model for plane wave density functional theory\", arXiv:2307.04551 (2023).",
        modules: &["qemicore_pw::fixed_potential", "qemicore_pw::solvation"],
    },
    Citation {
        key: "ismailbeigi2006",
        reference: "S. Ismail-Beigi, \"Truncation of periodic image interactions for confined systems\", Phys. Rev. B 73, 233103 (2006).",
        modules: &["qemicore_wannier::crpa", "qemicore_wannier::interactions"],
    },
    Citation {
        key: "iucr_point_group_visualization",
        reference: "IUCr, Teaching crystallographic and magnetic point group symmetry using three-dimensional rendered visualizations, Table 1, nonmagnetic column. https://www.iucr.org/what-we-do/education/pamphlets/teaching-crystallographic-and-magnetic-point-group-symmetry-using",
        modules: &["qemicore_pbc::point_group"],
    },
    Citation {
        key: "izsak2011",
        reference: "R. Izsák and F. Neese, \"An overlap fitted chain of spheres exchange method\", J. Chem. Phys. 135, 144105 (2011).",
        modules: &["qemicore_dft::cosx", "qemicore_scf::provider::rijcosx"],
    },
    Citation {
        key: "jerrum1986",
        reference: "M. R. Jerrum, L. G. Valiant and V. V. Vazirani, \"Random generation of combinatorial structures from a uniform distribution\", Theoret. Comput. Sci. 43, 169 (1986).",
        modules: &["qemicore_estim::fermionic_shadows", "qemicore_estim::shadows"],
    },
    Citation {
        key: "johnston_heicklen_1962",
        reference: "H. S. Johnston and J. Heicklen, Tunnelling Corrections for Unsymmetrical Eckart Potential Energy Barriers, J. Phys. Chem. 66, 532 (1962).",
        modules: &["qemicore_opt::answers::transmission", "qemicore_opt::answers::tunnelling"],
    },
    Citation {
        key: "jones2013toffoli",
        reference: "C. Jones, Low-overhead constructions for the fault-tolerant Toffoli gate, Physical Review A 87, 022328 (2013), https://doi.org/10.1103/PhysRevA.87.022328; https://arxiv.org/abs/1212.5069.",
        modules: &["qemicore_resource::counts", "qemicore_resource::factory"],
    },
    Citation {
        key: "jonsson1998",
        reference: "H. Jonsson, G. Mills and K. W. Jacobsen, \"Nudged elastic band method for finding minimum energy paths of transitions\", in Classical and Quantum Dynamics in Condensed Phase Simulations, World Scientific (1998).",
        modules: &["qemicore_opt::neb"],
    },
    Citation {
        key: "jordan1928",
        reference: "P. Jordan and E. Wigner, \"Ueber das Paulische Aequivalenzverbot\", Z. Phys. 47, 631 (1928).",
        modules: &["qemicore_estim::property", "qemicore_estim::rdm", "qemicore_interop::operator_text", "qemicore_resource::hubbard::block_encoding"],
    },
    Citation {
        key: "jorgensen1983",
        reference: "W. L. Jorgensen, J. Chandrasekhar, J. D. Madura, R. W. Impey and M. L. Klein, Comparison of simple potential functions for simulating liquid water, J. Chem. Phys. 79, 926 (1983).",
        modules: &["qemicore_opt::cluster_continuum::placement"],
    },
    Citation {
        key: "jung2004",
        reference: "Y. Jung, R. C. Lochan, A. D. Dutoi and M. Head-Gordon, \"Scaled opposite-spin second order Moller-Plesset correlation energy: An economical electronic structure method\", J. Chem. Phys. 121, 9793 (2004).",
        modules: &["qemicore_corr::mp2"],
    },
    Citation {
        key: "kabsch1976",
        reference: "W. Kabsch, \"A solution for the best rotation to relate two sets of vectors\", Acta Cryst. A32, 922 (1976).",
        modules: &["qemicore_workflow::stationary::overlap"],
    },
    Citation {
        key: "kahl2017deflated",
        reference: "K. Kahl and H. Rittich, \"The Deflated Conjugate Gradient Method: Convergence, Perturbation and Accuracy\", arXiv:1209.1963v4 (2017).",
        modules: &["qemicore_scf::rhf", "qemicore_scf::rohf", "qemicore_scf::uhf"],
    },
    Citation {
        key: "kallay2014",
        reference: "M. Kallay, \"A systematic way for the cost reduction of density fitting methods\", J. Chem. Phys. 141, 244113 (2014).",
        modules: &["qemicore_corr::cc::frozen_natural"],
    },
    Citation {
        key: "kanamori1963",
        reference: "J. Kanamori, \"Electron Correlation and Ferromagnetism of Transition Metals\", Prog. Theor. Phys. 30, 275 (1963).",
        modules: &["qemicore_embed::lattice", "qemicore_resource::materials::downfolding", "qemicore_wannier::kanamori"],
    },
    Citation {
        key: "kanno2023",
        reference: "K. Kanno, M. Kohda, R. Imai, S. Koh, K. Mitarai, W. Mizukami and Y. O. Nakagawa, \"Quantum-selected configuration interaction: classical diagonalization of Hamiltonians in subspaces selected by quantum computers\", arXiv:2302.11320 (2023).",
        modules: &["qemicore_estim::sample_diagonalisation"],
    },
    Citation {
        key: "kassal2008",
        reference: "I. Kassal, S. P. Jordan, P. J. Love, M. Mohseni, and A. Aspuru-Guzik, \"Polynomial-time quantum algorithm for the simulation of chemical dynamics\", Proc. Natl. Acad. Sci. USA 105, 18681 (2008).",
        modules: &["qemicore_opt::anharmonic::quantum", "qemicore_qir::nuclear"],
    },
    Citation {
        key: "kelly_cramer_truhlar_2006_explicit",
        reference: "C. P. Kelly, C. J. Cramer and D. G. Truhlar, Adding Explicit Solvent Molecules to Continuum Solvent Calculations for the Calculation of Aqueous Acid Dissociation Constants, J. Phys. Chem. A 110, 2493 (2006).",
        modules: &["qemicore_opt::cluster_continuum::cycle"],
    },
    Citation {
        key: "kerker1981",
        reference: "G. P. Kerker, \"Efficient iteration scheme for self-consistent pseudopotential calculations\", Phys. Rev. B 23, 3082 (1981).",
        modules: &["qemicore_pw::noncollinear", "qemicore_pw::scf"],
    },
    Citation {
        key: "kimmel2015",
        reference: "S. Kimmel, G. H. Low and T. J. Yoder, \"Robust calibration of a universal single-qubit gate set via robust phase estimation\", Phys. Rev. A 92, 062315 (2015).",
        modules: &["qemicore_estim::robust_phase_estimation"],
    },
    Citation {
        key: "king2022",
        reference: "D. S. King, M. R. Hermes, D. G. Truhlar and L. Gagliardi, \"Large-Scale Benchmarking of Multireference Vertical-Excitation Calculations via Automated Active-Space Selection\", J. Chem. Theory Comput. 18, 6065 (2022); read at PMC9558375.",
        modules: &["qemicore_dft::mcpdft", "qemicore_workflow::mcpdft"],
    },
    Citation {
        key: "kirby2023",
        reference: "W. Kirby, M. Motta and A. Mezzacapo, \"Exact and efficient Lanczos method on a quantum computer\", Quantum 7, 1018 (2023).",
        modules: &["qemicore_estim::krylov"],
    },
    Citation {
        key: "kirkwood1934",
        reference: "J. G. Kirkwood, \"Theory of Solutions of Molecules Containing Widely Separated Charges with Special Application to Zwitterions\", J. Chem. Phys. 2, 351 (1934).",
        modules: &["qemicore_solv::smd"],
    },
    Citation {
        key: "kitaev1995",
        reference: "A. Yu. Kitaev, \"Quantum measurements and the Abelian stabilizer problem\", arXiv:quant-ph/9511026 (1995).",
        modules: &["qemicore_estim::hadamard_test", "qemicore_estim::robust_phase_estimation", "qemicore_qir::qpe"],
    },
    Citation {
        key: "kittel2005",
        reference: "C. Kittel, Introduction to Solid State Physics, 8th edition, Wiley (2005), chapter 3, evaluation of the Madelung constant.",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "kivlichan2018",
        reference: "I. D. Kivlichan, J. McClean, N. Wiebe, C. Gidney, A. Aspuru-Guzik, G. K.-L. Chan and R. Babbush, \"Quantum simulation of electronic structure with linear depth and connectivity\", Physical Review Letters 120, 110501 (2018).",
        modules: &["qemicore_estim::sector"],
    },
    Citation {
        key: "kivlichan2020",
        reference: "I. D. Kivlichan, C. Gidney, D. W. Berry, N. Wiebe, J. McClean, W. Sun, Z. Jiang, N. Rubin, A. Fowler, A. Aspuru-Guzik, H. Neven and R. Babbush, \"Improved fault-tolerant quantum simulation of condensed-phase correlated electrons via Trotterization\", Quantum 4, 296 (2020). Read as arXiv:1902.10673v4.",
        modules: &["qemicore_resource::hubbard::trotter"],
    },
    Citation {
        key: "klamt1993",
        reference: "A. Klamt and G. Schuurmann, \"COSMO: a new approach to dielectric screening in solvents with explicit expressions for the screening energy and its gradient\", J. Chem. Soc., Perkin Trans. 2, 799 (1993).",
        modules: &["qemicore_solv::cavity", "qemicore_solv::conductor", "qemicore_solv::cpcm", "qemicore_solv::nonequilibrium"],
    },
    Citation {
        key: "kleinman1982",
        reference: "L. Kleinman and D. M. Bylander, \"Efficacious Form for Model Pseudopotentials\", Phys. Rev. Lett. 48, 1425 (1982).",
        modules: &["qemicore_pw::dfpt", "qemicore_pw::forces", "qemicore_pw::hamiltonian", "qemicore_pw::stress"],
    },
    Citation {
        key: "knizia2012",
        reference: "G. Knizia and G. K.-L. Chan, Density Matrix Embedding: A Simple Alternative to Dynamical Mean-Field Theory, Physical Review Letters 109, 186404 (2012), doi:10.1103/PhysRevLett.109.186404.",
        modules: &["qemicore_embed::dmet", "qemicore_embed::periodic_dmet", "qemicore_embed::pipeline", "qemicore_embed::sc_dmet", "qemicore_embed::sie", "qemicore_embed::udmet"],
    },
    Citation {
        key: "knizia2013",
        reference: "G. Knizia, Intrinsic Atomic Orbitals: An Unbiased Bridge between Quantum Theory and Chemical Concepts, Journal of Chemical Theory and Computation 9, 4834-4843 (2013), doi:10.1021/ct400687b.",
        modules: &["qemicore_embed::fragment"],
    },
    Citation {
        key: "knowles1984",
        reference: "P. J. Knowles and N. C. Handy, \"A new determinant-based full configuration interaction method\", Chem. Phys. Lett. 111, 315 (1984), doi:10.1016/0009-2614(84)85513-X.",
        modules: &["qemicore_corr::casci::direct"],
    },
    Citation {
        key: "knowles1989",
        reference: "P. J. Knowles and N. C. Handy, \"A determinant based full configuration interaction program\", Comput. Phys. Commun. 54, 75 (1989).",
        modules: &["qemicore_interop::fcidump"],
    },
    Citation {
        key: "koch1990",
        reference: "H. Koch and P. Jorgensen, \"Coupled cluster response functions\", J. Chem. Phys. 93, 3333 (1990).",
        modules: &["qemicore_corr::cc::eom", "qemicore_corr::cc::eom::factorized"],
    },
    Citation {
        key: "koch2003",
        reference: "H. Koch, A. Sánchez de Merás and T. B. Pedersen, \"Reduced scaling in electronic structure calculations using Cholesky decompositions\", J. Chem. Phys. 118, 9481 (2003).",
        modules: &["qemicore_corr::casscf::factorized", "qemicore_corr::cc::factorized::ccsd", "qemicore_corr::cc::factorized::triples", "qemicore_corr::cc::unrestricted::factorized::ccsd", "qemicore_corr::cc::unrestricted::factorized::triples", "qemicore_corr::mrpt::factorized", "qemicore_ints::cholesky"],
    },
    Citation {
        key: "koelling1986",
        reference: "D. D. Koelling and J. H. Wood, \"On the interpolation of eigenvalues and a resultant integration scheme\", J. Comput. Phys. 67, 253 (1986).",
        modules: &["qemicore_pw::twoscale"],
    },
    Citation {
        key: "kohn1965",
        reference: "W. Kohn and L. J. Sham, \"Self-Consistent Equations Including Exchange and Correlation Effects\", Phys. Rev. 140, A1133 (1965).",
        modules: &["qemicore_dft::contribution", "qemicore_dft::density_corrected", "qemicore_dft::x2c", "qemicore_dft::x2c::gradient", "qemicore_dft::xc::sampled", "qemicore_gbloch::rks", "qemicore_gbloch::uks", "qemicore_gbloch::xc", "qemicore_pw::bands", "qemicore_pw::scf", "qemicore_scf::rhf", "qemicore_scf::x2c::ks", "qemicore_wannier::bloch", "qemicore_workflow::density_corrected"],
    },
    Citation {
        key: "kollmar2021nevpt",
        reference: "C. Kollmar, K. Sivalingam, Q. Guo and F. Neese, An efficient implementation of the NEVPT2 and CASPT2 methods avoiding higher-order density matrices, Journal of Chemical Physics 155, 234104 (2021), doi:10.1063/5.0072129.",
        modules: &["qemicore_corr::dyall", "qemicore_corr::mrpt::nevpt2"],
    },
    Citation {
        key: "kolmogorov2009",
        reference: "V. Kolmogorov, \"Blossom V: a new implementation of a minimum cost perfect matching algorithm\", Math. Prog. Comp. 1, 43-67 (2009).",
        modules: &["qemicore_sim::memory"],
    },
    Citation {
        key: "kozuch2013",
        reference: "S. Kozuch and J. M. L. Martin, \"Spin-component-scaled double hybrids: An extensive search for the best fifth-rung functionals blending DFT and perturbation theory\", J. Comput. Chem. 34, 2327 (2013).",
        modules: &["qemicore_workflow::double_hybrid"],
    },
    Citation {
        key: "kresse1995",
        reference: "G. Kresse, J. Furthmuller and J. Hafner, \"Ab initio force constant approach to phonon dispersion relations of diamond and graphite\", Europhys. Lett. 32, 729 (1995).",
        modules: &["qemicore_opt::phonons"],
    },
    Citation {
        key: "kresse1996",
        reference: "G. Kresse and J. Furthmueller, \"Efficient iterative schemes for ab initio total-energy calculations using a plane-wave basis set\", Phys. Rev. B 54, 11169 (1996).",
        modules: &["qemicore_interop::materials::chgcar", "qemicore_interop::materials::outcar", "qemicore_interop::materials::vasprun", "qemicore_pw::davidson", "qemicore_pw::scf"],
    },
    Citation {
        key: "kubler1988",
        reference: "J. Kubler, K.-H. Hock, J. Sticht and A. R. Williams, \"Density functional theory of non-collinear magnetism\", J. Phys. F: Met. Phys. 18, 469 (1988).",
        modules: &["qemicore_pw::noncollinear"],
    },
    Citation {
        key: "lanczos1950",
        reference: "C. Lanczos, \"An iteration method for the solution of the eigenvalue problem of linear differential and integral operators\", J. Res. Natl. Bur. Stand. 45, 255 (1950).",
        modules: &["qemicore_corr::mrpt::caspt2", "qemicore_wannier::active_ed", "qemicore_wannier::crossover", "qemicore_wannier::ed", "qemicore_wannier::kanamori"],
    },
    Citation {
        key: "lang2012",
        reference: "B. E. Lang, \"Solubility of Water in 1-Octanol from 2 C to 96 C\", J. Chem. Eng. Data 57 (2012).",
        modules: &["qemicore_solv::cosmosac"],
    },
    Citation {
        key: "lange2010",
        reference: "A. W. Lange and J. M. Herbert, \"A smooth, nonsingular, and faithful discretization scheme for polarizable continuum models: The switching/Gaussian approach\", J. Chem. Phys. 133, 244111 (2010).",
        modules: &["qemicore_solv::cavity", "qemicore_solv::conductor", "qemicore_solv::cpcm", "qemicore_solv::gradient", "qemicore_solv::sensitivity", "qemicore_solv::smd"],
    },
    Citation {
        key: "lattner2004",
        reference: "C. Lattner and V. Adve, \"LLVM: A Compilation Framework for Lifelong Program Analysis & Transformation\", Proceedings of the International Symposium on Code Generation and Optimization (CGO), 75 (2004).",
        modules: &["qemicore_interop::qir_llvm"],
    },
    Citation {
        key: "lau2021",
        reference: "B. T. G. Lau, G. Knizia and T. C. Berkelbach, Regional Embedding Enables High-Level Quantum Chemistry for Surface Science, arXiv:2010.00527 (2020).",
        modules: &["qemicore_embed::periodic_sie"],
    },
    Citation {
        key: "lee1989",
        reference: "T. J. Lee and P. R. Taylor, \"A diagnostic for determining the quality of single-reference electron correlation methods\", Int. J. Quantum Chem. Symp. 23, 199 (1989).",
        modules: &["qemicore_corr::cc::ccsd", "qemicore_corr::cc::unrestricted::ccsd"],
    },
    Citation {
        key: "lee1997",
        reference: "M. S. Lee and M. Head-Gordon, \"Polarized atomic orbitals for self-consistent field electronic structure calculations\", J. Chem. Phys. 107, 9085-9095 (1997), doi:10.1063/1.475199.",
        modules: &["qemicore_scf::basis_adapt"],
    },
    Citation {
        key: "lee2021",
        reference: "J. Lee, D. W. Berry, C. Gidney, W. J. Huggins, J. R. McClean, N. Wiebe and R. Babbush, \"Even More Efficient Quantum Computations of Chemistry Through Tensor Hypercontraction\", PRX Quantum 2, 030305 (2021).",
        modules: &["qemicore_resource::bloch::double_factorization", "qemicore_resource::bloch::single_factorization", "qemicore_resource::counts", "qemicore_resource::encoding", "qemicore_resource::encoding::thc", "qemicore_resource::thc"],
    },
    Citation {
        key: "legeza2003",
        reference: "O. Legeza and J. Solyom, \"Optimizing the density-matrix renormalization group method using quantum information entropy\", Phys. Rev. B 68, 195116 (2003).",
        modules: &["qemicore_stateprep::entropy"],
    },
    Citation {
        key: "lehtola2021",
        reference: "S. Lehtola, \"Straightforward and accurate automatic auxiliary basis set generation for molecular calculations with atomic orbital basis sets\", J. Chem. Theory Comput. 17, 6886 (2021).",
        modules: &["qemicore_ints::autoaux"],
    },
    Citation {
        key: "lehtola2023",
        reference: "S. Lehtola, \"Automatic generation of accurate and cost-efficient auxiliary basis sets\", arXiv:2306.11039 (2023).",
        modules: &["qemicore_ints::autoaux"],
    },
    Citation {
        key: "leimkuhler2013",
        reference: "B. Leimkuhler and C. Matthews, \"Rational construction of stochastic numerical methods for molecular sampling\", Applied Mathematics Research eXpress 2013(1), 34-56 (2013), doi:10.1093/amrx/abs010; arXiv:1203.5428.",
        modules: &["qemicore_opt::md"],
    },
    Citation {
        key: "lejaeghere2016",
        reference: "K. Lejaeghere et al., \"Reproducibility in density functional theory calculations of solids\", Science 351, aad3000 (2016).",
        modules: &["qemicore_resource::materials::eos", "qemicore_resource::materials::pseudopotential"],
    },
    Citation {
        key: "levenberg1944",
        reference: "K. Levenberg, A Method for the Solution of Certain Non-Linear Problems in Least Squares, Quarterly of Applied Mathematics 2, 164-168 (1944).",
        modules: &["qemicore_embed::dmft", "qemicore_embed::periodic_dmet"],
    },
    Citation {
        key: "li2012spinseparation",
        reference: "Z. Li, Y. Xiao and W. Liu, \"On the spin separation of algebraic two-component relativistic Hamiltonians\", J. Chem. Phys. 137, 154114 (2012).",
        modules: &["qemicore_ints::relativistic::soc::x2c"],
    },
    Citation {
        key: "li2014spinseparation",
        reference: "Z. Li, Y. Xiao and W. Liu, J. Chem. Phys. 141, 054111 (2014).",
        modules: &["qemicore_ints::relativistic::soc::x2c"],
    },
    Citation {
        key: "li2015qrrho",
        reference: "Y.-P. Li, J. Gomes, S. M. Sharada, A. T. Bell and M. Head-Gordon, \"Improved Force-Field Parameters for QM/MM Simulations of the Energies of Adsorption for Molecules in Zeolites and a Free Rotor Correction to the Rigid Rotor Harmonic Oscillator Model for Adsorption Enthalpies\", J. Phys. Chem. C 119, 1840 (2015), doi:10.1021/jp509921r.",
        modules: &["qemicore_opt::thermo", "qemicore_opt::vibrations::uncertainty"],
    },
    Citation {
        key: "li2018",
        reference: "J. Li, M. Otten, A. A. Holmes, S. Sharma and C. J. Umrigar, \"Fast semistochastic heat-bath configuration interaction\", J. Chem. Phys. 149, 214110 (2018), arXiv:1809.04600.",
        modules: &["qemicore_corr::sci"],
    },
    Citation {
        key: "liakos2015",
        reference: "D. G. Liakos, M. Sparta, M. K. Kesharwani, J. M. L. Martin and F. Neese, \"Exploring the Accuracy Limits of Local Pair Natural Orbital Coupled-Cluster Theory\", J. Chem. Theory Comput. 11, 1525 (2015).",
        modules: &["qemicore_corr::cc::pno::domain"],
    },
    Citation {
        key: "libxc2018",
        reference: "S. Lehtola, C. Steigemann, M. J. T. Oliveira and M. A. L. Marques, \"Recent developments in libxc - A comprehensive library of functionals for density functional theory\" (2018).",
        modules: &["qemicore_dft::functional::b97m_v", "qemicore_dft::functional::lda", "qemicore_dft::functional::p86", "qemicore_dft::functional::pbe", "qemicore_dft::functional::r2scan", "qemicore_dft::functional::scan", "qemicore_dft::functional::wb97m_v", "qemicore_dft::functional::wb97x_v"],
    },
    Citation {
        key: "lieb1981",
        reference: "E. H. Lieb and S. Oxford, \"An improved lower bound on the indirect Coulomb energy\" (1981).",
        modules: &["qemicore_dft::functional::pbe"],
    },
    Citation {
        key: "liechtenstein1995",
        reference: "A. I. Liechtenstein, V. I. Anisimov and J. Zaanen, \"Density-functional theory and strong interactions: Orbital ordering in Mott-Hubbard insulators\", Phys. Rev. B 52, R5467 (1995).",
        modules: &["qemicore_pw::hubbard"],
    },
    Citation {
        key: "limanni2014",
        reference: "G. Li Manni, R. K. Carlson, S. Luo, D. Ma, J. Olsen, D. G. Truhlar and L. Gagliardi, \"Multiconfiguration Pair-Density Functional Theory\", J. Chem. Theory Comput. 10, 3669 (2014).",
        modules: &["qemicore_dft::mcpdft", "qemicore_workflow::mcpdft"],
    },
    Citation {
        key: "lin2002",
        reference: "S.-T. Lin and S. I. Sandler, \"A Priori Phase Equilibrium Prediction from a Segment Contribution Solvation Model\", Ind. Eng. Chem. Res. 41, 899 (2002).",
        modules: &["qemicore_solv::cosmosac"],
    },
    Citation {
        key: "lin2016",
        reference: "L. Lin, \"Adaptively Compressed Exchange Operator\", J. Chem. Theory Comput. 12, 2242 (2016).",
        modules: &["qemicore_pw::bands", "qemicore_pw::exchange"],
    },
    Citation {
        key: "lin2022",
        reference: "L. Lin and Y. Tong, \"Heisenberg-limited ground-state energy estimation for early fault-tolerant quantum computers\", PRX Quantum 3, 010318 (2022).",
        modules: &["qemicore_estim::statistical_phase_estimation"],
    },
    Citation {
        key: "lin2022invariance",
        reference: "C. Lin, S. Poncé and N. Marzari, \"General invariance and equilibrium conditions for lattice dynamics in 1D, 2D, and 3D materials\", npj Comput. Mater. 8, 236 (2022).",
        modules: &["qemicore_opt::phonons::invariance"],
    },
    Citation {
        key: "lindh1995",
        reference: "R. Lindh, A. Bernhardsson, G. Karlstrom and P.-A. Malmqvist, \"On the use of a Hessian model function in molecular geometry optimizations\", Chem. Phys. Lett. 241, 423 (1995).",
        modules: &["qemicore_opt::rfo"],
    },
    Citation {
        key: "lindhard1954",
        reference: "J. Lindhard, \"On the properties of a gas of charged particles\", Kongelige Danske Videnskabernes Selskab, Matematisk-fysiske Meddelelser 28, no. 8 (1954).",
        modules: &["qemicore_wannier::crpa", "qemicore_wannier::polarisation"],
    },
    Citation {
        key: "liptak_shields_2001",
        reference: "M. D. Liptak and G. C. Shields, Accurate pKa Calculations for Carboxylic Acids Using Complete Basis Set and Gaussian-n Models Combined with CPCM Continuum Solvation Methods, J. Am. Chem. Soc. 123, 7314 (2001).",
        modules: &["qemicore_opt::answers::acidity"],
    },
    Citation {
        key: "lischner2011",
        reference: "J. Lischner and T. A. Arias, \"A joint time-dependent density-functional theory for excited states of electronic systems in solution\", arXiv:1104.3175 (2011).",
        modules: &["qemicore_dft::tddft::solvent"],
    },
    Citation {
        key: "litinski2019",
        reference: "D. Litinski, \"A Game of Surface Codes: Large-Scale Quantum Computing with Lattice Surgery\", Quantum 3, 128 (2019).",
        modules: &["qemicore_resource::qec", "qemicore_resource::qec::bivariate_bicycle"],
    },
    Citation {
        key: "litinski2019game",
        reference: "D. Litinski, A Game of Surface Codes: Large-Scale Quantum Computing with Lattice Surgery, Quantum 3, 128 (2019), https://doi.org/10.22331/q-2019-03-05-128; https://arxiv.org/abs/1808.02892.",
        modules: &["qemicore_resource::factory"],
    },
    Citation {
        key: "lloyd1996",
        reference: "S. Lloyd, \"Universal quantum simulators\", Science 273, 1073 (1996).",
        modules: &["qemicore_resource::dynamics"],
    },
    Citation {
        key: "loos2019",
        reference: "P.-F. Loos, B. Pradines, A. Scemama, J. Toulouse and E. Giner, \"A Density-Based Basis-Set Correction for Wave Function Theory\", read as arXiv:1904.10913v2 (16 May 2019); the journal reference, J. Phys. Chem. Lett. 10, 2931 (2019), was not checked.",
        modules: &["qemicore_corr::dbbsc"],
    },
    Citation {
        key: "louie1982",
        reference: "S. G. Louie, S. Froyen and M. L. Cohen, \"Nonlinear ionic pseudopotentials in spin-density-functional calculations\", Phys. Rev. B 26, 1738 (1982).",
        modules: &["qemicore_pw::dfpt", "qemicore_pw::forces", "qemicore_pw::scf", "qemicore_pw::stress"],
    },
    Citation {
        key: "low2019",
        reference: "G. H. Low and I. L. Chuang, \"Hamiltonian Simulation by Qubitization\", Quantum 3, 163 (2019).",
        modules: &["qemicore_estim::hadamard_test", "qemicore_qir::block_encoding", "qemicore_qir::walk"],
    },
    Citation {
        key: "lowdin1950",
        reference: "P.-O. Lowdin, \"On the non-orthogonality problem connected with the use of atomic wave functions in the theory of molecules and crystals\", J. Chem. Phys. 18, 365 (1950).",
        modules: &["qemicore_embed::dmet", "qemicore_embed::fragment", "qemicore_embed::projection", "qemicore_embed::qdet", "qemicore_props::operators", "qemicore_resource::budget::active_subspace::determinants::transformed::metric", "qemicore_scf::rhf", "qemicore_wannier::mlwf", "qemicore_workflow::stationary::overlap"],
    },
    Citation {
        key: "lowdin1970",
        reference: "P.-O. Lowdin, \"On the nonorthogonality problem\", Adv. Quantum Chem. 5, 185 (1970).",
        modules: &["qemicore_gbloch::overlap", "qemicore_gbloch::rhf"],
    },
    Citation {
        key: "lyp1988",
        reference: "C. Lee, W. Yang and R. G. Parr, \"Development of the Colle-Salvetti correlation-energy formula into a functional of the electron density\" (1988).",
        modules: &["qemicore_dft::functional::b3lyp"],
    },
    Citation {
        key: "ma2021",
        reference: "H. Ma, N. Sheng, M. Govoni and G. Galli, Quantum Embedding Theory for Strongly Correlated States in Materials, Journal of Chemical Theory and Computation 17, 2116-2125 (2021).",
        modules: &["qemicore_embed::qdet", "qemicore_embed::qdet_pw"],
    },
    Citation {
        key: "macdonald1933",
        reference: "J. K. L. MacDonald, \"Successive Approximations by the Rayleigh-Ritz Variation Method\", Phys. Rev. 43, 830 (1933).",
        modules: &["qemicore_opt::anharmonic::vci"],
    },
    Citation {
        key: "mackay1992",
        reference: "D. J. C. MacKay, \"Bayesian interpolation\", Neural Computation 4, 415-447 (1992); doi:10.1162/neco.1992.4.3.415.",
        modules: &["qemicore_uq::posterior"],
    },
    Citation {
        key: "makov1995",
        reference: "G. Makov and M. C. Payne, \"Periodic boundary conditions in ab initio calculations\", Phys. Rev. B 51, 4014 (1995).",
        modules: &["qemicore_embed::qdet_pw", "qemicore_gbloch::rhf", "qemicore_gbloch::rks", "qemicore_gbloch::uhf", "qemicore_resource::materials::convergence", "qemicore_wannier::crpa", "qemicore_wannier::interactions"],
    },
    Citation {
        key: "manby2012",
        reference: "F. R. Manby, M. Stoll, J. D. Goodpaster and T. F. Miller III, A Simple, Exact Density-Functional-Theory Embedding Scheme, Journal of Chemical Theory and Computation 8, 2564-2568 (2012), doi:10.1021/ct300544e.",
        modules: &["qemicore_embed::pipeline", "qemicore_embed::projection"],
    },
    Citation {
        key: "mantina2009",
        reference: "M. Mantina, A. C. Chamberlin, R. Valero, C. J. Cramer and D. G. Truhlar, \"Consistent van der Waals Radii for the Whole Main Group\", J. Phys. Chem. A 113, 5806 (2009).",
        modules: &["qemicore_opt::hessian::o1numhess", "qemicore_solv::cavity"],
    },
    Citation {
        key: "mardirossian2014",
        reference: "N. Mardirossian and M. Head-Gordon, \"wB97X-V: A 10-parameter, range-separated hybrid, generalized gradient approximation density functional with nonlocal correlation, designed by a survival-of-the-fittest strategy\", Phys. Chem. Chem. Phys. 16, 9904 (2014); read as the copy at eScholarship, item 7297t9vf.",
        modules: &["qemicore_dft::functional::wb97x_v"],
    },
    Citation {
        key: "mardirossian2015",
        reference: "N. Mardirossian and M. Head-Gordon, \"Mapping the genome of meta-generalized gradient approximation density functionals: The search for B97M-V\", J. Chem. Phys. 142, 074111 (2015); read as the copy at eScholarship, item 55p9q3bg.",
        modules: &["qemicore_dft::functional::b97m_v", "qemicore_dft::nonlocal_xc"],
    },
    Citation {
        key: "mardirossian2016",
        reference: "N. Mardirossian and M. Head-Gordon, \"wB97M-V: A combinatorially optimized, range-separated hybrid, meta-GGA density functional with VV10 nonlocal correlation\", J. Chem. Phys. 144, 214110 (2016); read as the accepted manuscript at eScholarship, item 3q00h6bb.",
        modules: &["qemicore_dft::functional::wb97m_v", "qemicore_dft::functional::wb97x_v", "qemicore_dft::range_separated", "qemicore_ints::range_separated"],
    },
    Citation {
        key: "marenich2009",
        reference: "A. V. Marenich, C. J. Cramer and D. G. Truhlar, \"Universal Solvation Model Based on Solute Electron Density and on a Continuum Model of the Solvent Defined by the Bulk Dielectric Constant and Atomic Surface Tensions\", J. Phys. Chem. B 113, 6378 (2009).",
        modules: &["qemicore_solv::cpcm", "qemicore_solv::residual_features", "qemicore_solv::sensitivity", "qemicore_solv::smd"],
    },
    Citation {
        key: "marenich2009si",
        reference: "A. V. Marenich, C. J. Cramer and D. G. Truhlar, Supporting Information (Parts I-III, revised March 27, 2009) to J. Phys. Chem. B 113, 6378 (2009).",
        modules: &["qemicore_solv::smd"],
    },
    Citation {
        key: "marenich_2014",
        reference: "A. V. Marenich, J. Ho, M. L. Coote, C. J. Cramer and D. G. Truhlar, Computational electrochemistry: prediction of liquid-phase reduction potentials, Phys. Chem. Chem. Phys. 16, 15068 (2014).",
        modules: &["qemicore_opt::answers::redox"],
    },
    Citation {
        key: "markov2008",
        reference: "I. L. Markov and Y. Shi, \"Simulating quantum computation by contracting tensor networks\", SIAM J. Comput. 38, 963 (2008).",
        modules: &["qemicore_sim::tensornet"],
    },
    Citation {
        key: "marquardt1963",
        reference: "D. W. Marquardt, \"An algorithm for least-squares estimation of nonlinear parameters\", J. Soc. Ind. Appl. Math. 11, 431 (1963).",
        modules: &["qemicore_embed::dmft", "qemicore_embed::periodic_dmet", "qemicore_wannier::dmft"],
    },
    Citation {
        key: "martin1995",
        reference: "J. M. L. Martin, T. J. Lee, P. R. Taylor, and J.-P. Francois, \"The anharmonic force field of ethylene, C2H4, by means of accurate ab initio calculations\", J. Chem. Phys. 103, 2589 (1995).",
        modules: &["qemicore_opt::anharmonic::gvpt2", "qemicore_opt::anharmonic::resonance", "qemicore_opt::anharmonic::vpt2"],
    },
    Citation {
        key: "martyna1999",
        reference: "G. J. Martyna and M. E. Tuckerman, \"A reciprocal space based method for treating long range interactions in ab initio and force-field-based calculations in clusters\", J. Chem. Phys. 110, 2810 (1999).",
        modules: &["qemicore_solv::sccs::molecular"],
    },
    Citation {
        key: "marzari1997",
        reference: "N. Marzari and D. Vanderbilt, \"Maximally localized generalized Wannier functions for composite energy bands\", Phys. Rev. B 56, 12847 (1997).",
        modules: &["qemicore_interop::materials::wannier90::amn", "qemicore_interop::materials::wannier90::mmn", "qemicore_wannier::bloch", "qemicore_wannier::disentangle", "qemicore_wannier::interpolate", "qemicore_wannier::mlwf", "qemicore_wannier::overlaps"],
    },
    Citation {
        key: "marzari1999",
        reference: "N. Marzari, D. Vanderbilt, A. De Vita and M. C. Payne, \"Thermal Contraction and Disordering of the Al(110) Surface\", Phys. Rev. Lett. 82, 3296 (1999).",
        modules: &["qemicore_pw::scf"],
    },
    Citation {
        key: "marzari2012",
        reference: "N. Marzari, A. A. Mostofi, J. R. Yates, I. Souza and D. Vanderbilt, \"Maximally localized Wannier functions: Theory and applications\", Rev. Mod. Phys. 84, 1419 (2012).",
        modules: &["qemicore_wannier::disentangle", "qemicore_wannier::interactions", "qemicore_wannier::interpolate", "qemicore_wannier::mlwf", "qemicore_wannier::model", "qemicore_wannier::overlaps"],
    },
    Citation {
        key: "mathew2019",
        reference: "K. Mathew, V. S. C. Kolluru, S. Mula, S. N. Steinmann and R. G. Hennig, \"Implicit self-consistent electrolyte model in plane-wave density-functional theory\", J. Chem. Phys. 151, 234101 (2019).",
        modules: &["qemicore_pw::solvation"],
    },
    Citation {
        key: "matsumoto2008",
        reference: "K. Matsumoto and K. Amano, \"Representation of Quantum Circuits with Clifford and pi/8 Gates\", arXiv preprint (2008).",
        modules: &["qemicore_sim::logical", "qemicore_sim::synthesis"],
    },
    Citation {
        key: "maurer2012",
        reference: "S. A. Maurer, D. S. Lambrecht, J. Kussmann and C. Ochsenfeld, \"Efficient distance-including integral screening in linear-scaling Møller-Plesset perturbation theory\", J. Chem. Phys. 136, 144107 (2012).",
        modules: &["qemicore_ints::screening"],
    },
    Citation {
        key: "mazziotti2002",
        reference: "D. A. Mazziotti, \"Purification of correlated reduced density matrices\", Phys. Rev. E 65, 026704 (2002).",
        modules: &["qemicore_estim::purification"],
    },
    Citation {
        key: "mcardle2019",
        reference: "S. McArdle, A. Mayorov, X. Shan, S. Benjamin, and X. Yuan, \"Digital quantum simulation of molecular vibrations\", Chem. Sci. 10, 5725 (2019).",
        modules: &["qemicore_opt::anharmonic::bosonic_resource", "qemicore_opt::anharmonic::quantum", "qemicore_qir::vibrational"],
    },
    Citation {
        key: "mcclean2017",
        reference: "J. R. McClean, M. E. Kimchi-Schwartz, J. Carter and W. A. de Jong, \"Hybrid quantum-classical hierarchy for mitigation of decoherence and determination of excited states\", Phys. Rev. A 95, 042308 (2017).",
        modules: &["qemicore_estim::subspace_expansion"],
    },
    Citation {
        key: "mcclean2020",
        reference: "J. R. McClean et al., \"OpenFermion: the electronic structure package for quantum computers\", Quantum Sci. Technol. 5, 034014 (2020).",
        modules: &["qemicore_interop::operator_text"],
    },
    Citation {
        key: "mcmurchie1978",
        reference: "L. E. McMurchie and E. R. Davidson, \"One- and two-electron integrals over Cartesian Gaussian functions\", J. Comput. Phys. 26, 218 (1978).",
        modules: &["qemicore_gbloch::fitting", "qemicore_gbloch::overlap", "qemicore_ints::backend::native::mcmurchie_davidson", "qemicore_ints::f12", "qemicore_ints::magnetic", "qemicore_ints::range_separated", "qemicore_ints::relativistic::semilocal::general", "qemicore_ints::relativistic::soc::mean_field", "qemicore_ints::seminumerical_k", "qemicore_workflow::frequency_response::spectroscopy"],
    },
    Citation {
        key: "mcmurchie1981ecp",
        reference: "L. E. McMurchie and E. R. Davidson, \"Calculation of integrals over ab initio pseudopotentials\", J. Comput. Phys. 44, 289 (1981) (entered from memory, unverified).",
        modules: &["qemicore_ints::relativistic::semilocal::general"],
    },
    Citation {
        key: "mcquarrie2000",
        reference: "D. A. McQuarrie and J. D. Simon, \"Molecular Thermodynamics\", University Science Books (1999); D. A. McQuarrie, \"Statistical Mechanics\", University Science Books (2000).",
        modules: &["qemicore_opt::thermo"],
    },
    Citation {
        key: "mcquarrie_1976",
        reference: "D. A. McQuarrie, Statistical Mechanics, Harper and Row, New York, 1976.",
        modules: &["qemicore_opt::answers::equilibrium", "qemicore_opt::answers::redox"],
    },
    Citation {
        key: "mcweeny1960",
        reference: "R. McWeeny, \"Some recent advances in density matrix theory\", Rev. Mod. Phys. 32, 335 (1960).",
        modules: &["qemicore_estim::purification"],
    },
    Citation {
        key: "mehta2022",
        reference: "N. Mehta, G. Santra and J. M. L. Martin, \"Is explicitly correlated double-hybrid density functional theory advantageous for vibrational frequencies?\", arXiv:2211.03105 (2022).",
        modules: &["qemicore_dft::functional::p86"],
    },
    Citation {
        key: "mermin1965",
        reference: "N. D. Mermin, \"Thermal Properties of the Inhomogeneous Electron Gas\", Phys. Rev. 137, A1441 (1965).",
        modules: &["qemicore_gbloch::forces", "qemicore_gbloch::rhf", "qemicore_gbloch::rks", "qemicore_gbloch::uhf", "qemicore_gbloch::uks", "qemicore_pw::scf"],
    },
    Citation {
        key: "mermin1970",
        reference: "N. D. Mermin, \"Lindhard dielectric function in the relaxation-time approximation\", Phys. Rev. B 1, 2362 (1970).",
        modules: &["qemicore_wannier::spectral"],
    },
    Citation {
        key: "methfessel1989",
        reference: "M. Methfessel and A. T. Paxton, \"High-precision sampling for Brillouin-zone integration in metals\", Phys. Rev. B 40, 3616 (1989).",
        modules: &["qemicore_gbloch::rhf", "qemicore_gbloch::uhf", "qemicore_pw::dos", "qemicore_pw::scf"],
    },
    Citation {
        key: "metzner1989",
        reference: "W. Metzner and D. Vollhardt, \"Correlated lattice fermions in d = infinity dimensions\", Phys. Rev. Lett. 62, 324 (1989).",
        modules: &["qemicore_embed::dmft", "qemicore_wannier::dmft"],
    },
    Citation {
        key: "miehlich1989",
        reference: "B. Miehlich, A. Savin, H. Stoll and H. Preuss, \"Results obtained with the correlation energy density functionals of Becke and Lee, Yang and Parr\" (1989).",
        modules: &["qemicore_dft::functional::b3lyp"],
    },
    Citation {
        key: "mills1972",
        reference: "I. M. Mills, \"Vibration-Rotation Structure in Asymmetric- and Symmetric-Top Molecules\", in Molecular Spectroscopy: Modern Research, Vol. 1, edited by K. N. Rao and C. W. Mathews (Academic Press, New York, 1972).",
        modules: &["qemicore_opt::anharmonic::vpt2"],
    },
    Citation {
        key: "module_derivation",
        reference: "Derivation in the module documentation of crates/qemicore-stateprep/src/overlap.rs (Qemicore, 2026): spectral decomposition of the energy and variance of a trial state, and the geometric distribution of independent trials. Not a published source.",
        modules: &["qemicore_stateprep::overlap"],
    },
    Citation {
        key: "moller1934",
        reference: "C. Moller and M. S. Plesset, \"Note on an approximation treatment for many-electron systems\", Phys. Rev. 46, 618 (1934).",
        modules: &["qemicore_corr::mp2", "qemicore_corr::mp2_f12", "qemicore_embed::periodic_sie", "qemicore_embed::sie", "qemicore_gbloch::mp2", "qemicore_stateprep::sum_of_slaters"],
    },
    Citation {
        key: "monkhorst1976",
        reference: "H. J. Monkhorst and J. D. Pack, \"Special points for Brillouin-zone integrations\", Phys. Rev. B 13, 5188 (1976).",
        modules: &["qemicore_pbc::kpoints", "qemicore_pw::dos", "qemicore_pw::ladder", "qemicore_pw::scf", "qemicore_pw::symmetry"],
    },
    Citation {
        key: "moore_1966",
        reference: "R. E. Moore, Interval Analysis, Prentice-Hall, Englewood Cliffs, 1966.",
        modules: &["qemicore_uq::propagate::monotone"],
    },
    Citation {
        key: "mostafanejad2019",
        reference: "M. Mostafanejad and A. E. DePrince III, \"Combining Pair-Density Functional Theory and Variational Two-Electron Reduced-Density Matrix Methods\", read as arXiv:1810.00753 (the journal reference, J. Chem. Theory Comput. 15, 290 (2019), was not checked).",
        modules: &["qemicore_dft::mcpdft", "qemicore_workflow::mcpdft"],
    },
    Citation {
        key: "mostofi2008",
        reference: "A. A. Mostofi, J. R. Yates, Y.-S. Lee, I. Souza, D. Vanderbilt and N. Marzari, \"wannier90: A tool for obtaining maximally-localised Wannier functions\", Comput. Phys. Commun. 178, 685 (2008).",
        modules: &["qemicore_interop::materials::wannier90::amn", "qemicore_interop::materials::wannier90::eig", "qemicore_interop::materials::wannier90::hr", "qemicore_interop::materials::wannier90::mmn", "qemicore_interop::materials::wannier90::win", "qemicore_wannier::interpolate", "qemicore_wannier::mlwf", "qemicore_wannier::overlaps"],
    },
    Citation {
        key: "mottonen2004",
        reference: "M. Mottonen, J. J. Vartiainen, V. Bergholm and M. M. Salomaa, \"Quantum Circuits for General Multiqubit Gates\", Phys. Rev. Lett. 93, 130502 (2004).",
        modules: &["qemicore_qir::block_encoding", "qemicore_qir::state_prep", "qemicore_stateprep::mps_prep", "qemicore_stateprep::sum_of_slaters"],
    },
    Citation {
        key: "mulliken1955",
        reference: "R. S. Mulliken, \"Electronic population analysis on LCAO-MO molecular wave functions. I\", J. Chem. Phys. 23, 1833 (1955).",
        modules: &["qemicore_corr::cc::pno::domain", "qemicore_props::operators"],
    },
    Citation {
        key: "mura1996",
        reference: "M. E. Mura and P. J. Knowles, \"Improved radial grids for quadrature in molecular density-functional calculations\", J. Chem. Phys. 104, 9848 (1996).",
        modules: &["qemicore_dft::contribution", "qemicore_gbloch::grid"],
    },
    Citation {
        key: "murray1992",
        reference: "C. W. Murray, S. C. Racine and E. R. Davidson, \"Improved algorithms for the lowest few eigenvalues and associated eigenvectors of large matrices\", J. Comput. Phys. 103, 382 (1992).",
        modules: &["qemicore_corr::casci::direct"],
    },
    Citation {
        key: "najibi2020",
        reference: "A. Najibi and L. Goerigk, \"DFT-D4 counterparts of leading meta-generalized-gradient approximation and hybrid density functionals for energetics and geometries\", J. Comput. Chem. 41, 2562 (2020); read as the accepted manuscript at the University of Melbourne's Minerva Access repository.",
        modules: &["qemicore_dft::functional::b97m_v", "qemicore_dft::functional::wb97x_v"],
    },
    Citation {
        key: "nam2018",
        reference: "Y. Nam, N. J. Ross, Y. Su, A. M. Childs and D. Maslov, \"Automated optimization of large quantum circuits with continuous parameters\", npj Quantum Inf. 4, 23 (2018).",
        modules: &["qemicore_qir::optimize"],
    },
    Citation {
        key: "nation2021",
        reference: "P. D. Nation, H. Kang, N. Sundaresan and J. M. Gambetta, \"Scalable mitigation of measurement errors on quantum computers\", PRX Quantum 2, 040326 (2021), arXiv:2108.12518; title, authors and journal reference read from the arXiv abstract page on 2026-10-19.",
        modules: &["qemicore_estim::readout_mitigation"],
    },
    Citation {
        key: "native_complex_directional_response",
        reference: "Qemicore contributors, complex moving-metric supplied response derivation and native implementation (2026-10-07).",
        modules: &["qemicore_scf::cpks::complex::directional"],
    },
    Citation {
        key: "native_complex_projection",
        reference: "Qemicore contributors, complex supplied active Hamiltonian derivation and native implementation (2026-10-06).",
        modules: &["qemicore_corr::active::complex"],
    },
    Citation {
        key: "native_complex_response",
        reference: "Qemicore contributors, complex supplied-operator static response derivation and native implementation (2026-10-06).",
        modules: &["qemicore_scf::cpks::complex"],
    },
    Citation {
        key: "native_complex_scf",
        reference: "Qemicore contributors, complex supplied-Hamiltonian SCF derivation and native implementation (2026-10-06).",
        modules: &["qemicore_scf::finite_basis::complex"],
    },
    Citation {
        key: "native_contributed_derivative",
        reference: "Qemicore contributors, native hybrid model Lagrangian and stationary contributed ECP gradient decisions (2026-10-09).",
        modules: &["qemicore_scf::model::ks::general::gradient", "qemicore_scf::model::ks::gradient"],
    },
    Citation {
        key: "neese2003",
        reference: "F. Neese, \"An improvement of the resolution of the identity approximation for the formation of the Coulomb matrix\", J. Comput. Chem. 24, 1740-1747 (2003), doi:10.1002/jcc.10318.",
        modules: &["qemicore_ints::rij", "qemicore_scf::provider::rijcosx"],
    },
    Citation {
        key: "neese2005somf",
        reference: "F. Neese, \"Efficient and accurate approximations to the molecular spin-orbit coupling operator and their use in molecular g-tensor calculations\", J. Chem. Phys. 122, 034107 (2005), doi:10.1063/1.1829047.",
        modules: &["qemicore_ints::relativistic::soc::mean_field", "qemicore_ints::relativistic::soc::x2c", "qemicore_props::gtensor", "qemicore_props::soc"],
    },
    Citation {
        key: "neese2009",
        reference: "F. Neese, F. Wennmohs, A. Hansen and U. Becker, \"Efficient, approximate and parallel Hartree-Fock and hybrid DFT calculations. A 'chain-of-spheres' algorithm for the Hartree-Fock exchange\", Chem. Phys. 356, 98 (2009).",
        modules: &["qemicore_dft::cosx", "qemicore_ints::seminumerical_k", "qemicore_scf::provider::rijcosx"],
    },
    Citation {
        key: "neese2009ccsd",
        reference: "F. Neese, A. Hansen and D. G. Liakos, \"Efficient and accurate approximations to the local coupled cluster singles doubles method using a truncated pair natural orbital basis\", J. Chem. Phys. 131, 064103 (2009).",
        modules: &["qemicore_corr::cc::pno::domain"],
    },
    Citation {
        key: "neese2012",
        reference: "F. Neese, \"The ORCA program system\", WIREs Comput. Mol. Sci. 2, 73 (2012).",
        modules: &["qemicore_interop::chem::orca_input", "qemicore_interop::chem::orca_log", "qemicore_interop::chem::translate"],
    },
    Citation {
        key: "neiss2023",
        reference: "C. Neiss, S. Fauser and A. Goerling, \"Geometries and vibrational frequencies with Kohn-Sham methods using sigma-functionals for the correlation energy\", J. Chem. Phys. 158, 044107 (2023), doi:10.1063/5.0129524 (bibliographic record checked against Crossref 2026-11-17; the paper was not read).",
        modules: &["qemicore_corr::rpa"],
    },
    Citation {
        key: "neugebauer1992",
        reference: "J. Neugebauer and M. Scheffler, \"Adsorbate-substrate and adsorbate-adsorbate interactions of Na and K adlayers on Al(111)\", Phys. Rev. B 46, 16067 (1992).",
        modules: &["qemicore_pw::dipole"],
    },
    Citation {
        key: "neumann1996",
        reference: "R. Neumann, R. H. Nobes and N. C. Handy, \"Exchange functionals and potentials\", Mol. Phys. 87, 1 (1996).",
        modules: &["qemicore_dft::functional::b97m_v", "qemicore_dft::functional::r2scan", "qemicore_dft::functional::scan", "qemicore_dft::functional::wb97m_v", "qemicore_pw::scf"],
    },
    Citation {
        key: "nielsen1951",
        reference: "H. H. Nielsen, \"The Vibration-Rotation Energies of Molecules\", Rev. Mod. Phys. 23, 90 (1951).",
        modules: &["qemicore_opt::anharmonic::force_field", "qemicore_opt::anharmonic::gvpt2", "qemicore_opt::anharmonic::vpt2"],
    },
    Citation {
        key: "nielsen1985",
        reference: "O. H. Nielsen and R. M. Martin, \"Quantum-mechanical theory of stress and force\", Phys. Rev. B 32, 3780 (1985).",
        modules: &["qemicore_opt::cell", "qemicore_pbc::plane_wave", "qemicore_pw::forces", "qemicore_pw::stress"],
    },
    Citation {
        key: "nielsen2000",
        reference: "M. A. Nielsen and I. L. Chuang, \"Quantum Computation and Quantum Information\", Cambridge University Press, 2000.",
        modules: &["qemicore_dist::statevector", "qemicore_qir::qpe", "qemicore_sim::logical", "qemicore_sim::statevector", "qemicore_sim::synthesis"],
    },
    Citation {
        key: "niggli_algorithm_specification",
        reference: "Atsushi Togo, Niggli cell documentation, Algorithm to determine Niggli cell. https://atztogo.github.io/niggli/ . Mathematical specification referencing Krivy and Gruber (1976), Gruber (1973), and Grosse-Kunstleve, Sauter and Adams (2004).",
        modules: &["qemicore_pbc::niggli"],
    },
    Citation {
        key: "niggli_crystal_basis_conventions",
        reference: "Spglib documentation, Definitions and conventions, transformation of basis vectors and atomic point coordinates. https://spglib.readthedocs.io/en/stable/definition.html",
        modules: &["qemicore_pbc::niggli::crystal"],
    },
    Citation {
        key: "nubase2020_abundance",
        reference: "F. G. Kondev, M. Wang, W. J. Huang, S. Naimi and G. Audi, The NUBASE2020 evaluation of nuclear physics properties, Chinese Physics C 45 (2021) 030001, doi:10.1088/1674-1137/abddae. Selected Table I IS entries, pages 20-33; section 2.6 and table definitions. CC BY 3.0 attribution/license/adaptation retained in data/isotopes/ABUNDANCES.md and abundance-manifest.json.",
        modules: &["qemicore_mol::isotope::mixture"],
    },
    Citation {
        key: "nusspickel2022",
        reference: "M. Nusspickel and G. H. Booth, Systematic Improvability in Quantum Embedding for Real Materials, Physical Review X 12, 011046 (2022), doi:10.1103/PhysRevX.12.011046.",
        modules: &["qemicore_embed::dmet", "qemicore_embed::periodic_sie", "qemicore_embed::sie", "qemicore_embed::udmet"],
    },
    Citation {
        key: "oboyle2008",
        reference: "N. M. O'Boyle, A. L. Tenderholt and K. M. Langner, \"cclib: A library for package-independent computational chemistry algorithms\", J. Comput. Chem. 29, 839 (2008).",
        modules: &["qemicore_interop::chem::gaussian_log", "qemicore_interop::chem::orca_log"],
    },
    Citation {
        key: "oliver1979",
        reference: "G. L. Oliver and J. P. Perdew, \"Spin-density gradient expansion for the kinetic energy\" (1979).",
        modules: &["qemicore_dft::functional::lda", "qemicore_dft::functional::pbe", "qemicore_dft::functional::r2scan", "qemicore_dft::functional::scan"],
    },
    Citation {
        key: "ollitrault2020",
        reference: "P. J. Ollitrault, A. Baiardi, M. Reiher, and I. Tavernelli, \"Hardware efficient quantum algorithms for vibrational structure calculations\", Chem. Sci. 11, 6842 (2020).",
        modules: &["qemicore_opt::anharmonic::bosonic_resource", "qemicore_opt::anharmonic::quantum", "qemicore_qir::vibrational"],
    },
    Citation {
        key: "ollitrault2020nonadiabatic",
        reference: "P. J. Ollitrault, G. Mazzola, and I. Tavernelli, \"Nonadiabatic molecular quantum dynamics with quantum computers\", Phys. Rev. Lett. 125, 260511 (2020).",
        modules: &["qemicore_opt::anharmonic::quantum", "qemicore_qir::nuclear"],
    },
    Citation {
        key: "olsen1988",
        reference: "J. Olsen, B. O. Roos, P. Jørgensen and H. J. Aa. Jensen, \"Determinant based configuration interaction algorithms for complete and restricted configuration interaction spaces\", J. Chem. Phys. 89, 2185 (1988), doi:10.1063/1.455063.",
        modules: &["qemicore_corr::casci::direct", "qemicore_estim::sector"],
    },
    Citation {
        key: "onegin2023",
        reference: "A. S. Onegin, G. S. Demyanov and P. R. Levashov, preprint arXiv:2309.05427, https://arxiv.org/abs/2309.05427 .",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "onida2002",
        reference: "G. Onida, L. Reining and A. Rubio, \"Electronic excitations: density-functional versus many-body Green's-function approaches\", Rev. Mod. Phys. 74, 601 (2002), doi:10.1103/RevModPhys.74.601 (bibliographic record checked 2026-10-19; the review was not read).",
        modules: &["qemicore_wannier::bse"],
    },
    Citation {
        key: "onsager1936",
        reference: "L. Onsager, \"Electric Moments of Molecules in Liquids\", J. Am. Chem. Soc. 58, 1486 (1936).",
        modules: &["qemicore_solv::cpcm"],
    },
    Citation {
        key: "openfermion_thc_cost",
        reference: "OpenFermion contributors, resource_estimates/thc/compute_cost_thc.py and compute_cost_thc_test.py, Apache-2.0, accessed 2026-09-12. https://github.com/quantumlib/OpenFermion/tree/main/src/openfermion/resource_estimates/thc",
        modules: &["qemicore_resource::encoding::thc"],
    },
    Citation {
        key: "openff_resp",
        reference: "Open Force Field Consortium, OpenFF Recharge: RESP charges, https://docs.openforcefield.org/projects/recharge/en/stable/users/resp.html (accessed 2026-09-12).",
        modules: &["qemicore_props::esp::resp"],
    },
    Citation {
        key: "openqasm_spec",
        reference: "OpenQASM 3 language specification, https://openqasm.com and the openqasm/openqasm repository: source/language/gates.rst, standard_library.rst, insts.rst, types.rst and examples/stdgates.inc, branches stable/3.0, stable/3.1 and main as read on 2026-10-14.",
        modules: &["qemicore_interop::hardware", "qemicore_interop::qasm3"],
    },
    Citation {
        key: "orca61population",
        reference: "ORCA 6.1 Manual, Population Analysis, sections 5.1.2 and 5.1.4. https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html",
        modules: &["qemicore_props::bond_order"],
    },
    Citation {
        key: "orca_x2c_equations",
        reference: "ORCA 6.1.1 Manual, section 2.12.5, Exact Two-Component Theory (X2C), equations 2.48-2.51. https://orca-manual.mpi-muelheim.mpg.de/contents/essentialelements/relativistic.html#exact-two-component-theory-x2c",
        modules: &["qemicore_dft::x2c", "qemicore_dft::x2c::gradient", "qemicore_ints::relativistic::x2c", "qemicore_scf::x2c", "qemicore_scf::x2c::ks"],
    },
    Citation {
        key: "origin_affine_convention",
        reference: "Spglib documentation, Definitions and conventions, Space group operation and change of basis, equations 5 and 8 (definitions valid since 1.8.1). https://spglib.readthedocs.io/en/stable/definition.html",
        modules: &["qemicore_pbc::hall::matching", "qemicore_pbc::origin"],
    },
    Citation {
        key: "paier2005",
        reference: "J. Paier, R. Hirschl, M. Marsman and G. Kresse, \"The Perdew-Burke-Ernzerhof exchange-correlation functional applied to the G2-1 test set using a plane-wave basis set\", J. Chem. Phys. 122, 234102 (2005).",
        modules: &["qemicore_embed::periodic_sie", "qemicore_gbloch::rhf", "qemicore_gbloch::rks", "qemicore_gbloch::uhf", "qemicore_gbloch::uks"],
    },
    Citation {
        key: "pandharkar2020",
        reference: "R. Pandharkar, M. R. Hermes, D. G. Truhlar and L. Gagliardi, \"A New Mixing of Nonlocal Exchange and Nonlocal Correlation with Multiconfiguration Pair-Density Functional Theory\", J. Phys. Chem. Lett. 11, 10158 (2020).",
        modules: &["qemicore_dft::mcpdft", "qemicore_workflow::mcpdft"],
    },
    Citation {
        key: "parlinski1997",
        reference: "K. Parlinski, Z. Q. Li and Y. Kawazoe, \"First-principles determination of the soft mode in cubic ZrO2\", Phys. Rev. Lett. 78, 4063 (1997).",
        modules: &["qemicore_opt::phonons", "qemicore_opt::phonons::symmetric"],
    },
    Citation {
        key: "parrinello1981",
        reference: "M. Parrinello and A. Rahman, \"Polymorphic transitions in single crystals: A new molecular dynamics method\", J. Appl. Phys. 52, 7182 (1981).",
        modules: &["qemicore_opt::cell"],
    },
    Citation {
        key: "parrish2019",
        reference: "R. M. Parrish and P. L. McMahon, \"Quantum filter diagonalization: quantum eigendecomposition without full quantum phase estimation\", arXiv:1909.08925 (2019).",
        modules: &["qemicore_estim::krylov", "qemicore_estim::krylov_solver"],
    },
    Citation {
        key: "parry1975",
        reference: "D. E. Parry, \"The electrostatic potential in the surface region of an ionic crystal\", Surf. Sci. 49, 433-440 (1975); erratum Surf. Sci. 54, 195 (1976).",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "payne1992",
        reference: "M. C. Payne, M. P. Teter, D. C. Allan, T. A. Arias and J. D. Joannopoulos, \"Iterative minimization techniques for ab initio total-energy calculations: molecular dynamics and conjugate gradients\", Rev. Mod. Phys. 64, 1045 (1992).",
        modules: &["qemicore_pbc::plane_wave", "qemicore_pw::davidson", "qemicore_pw::exchange", "qemicore_pw::hamiltonian", "qemicore_pw::ladder"],
    },
    Citation {
        key: "pbe1996",
        reference: "J. P. Perdew, K. Burke and M. Ernzerhof, \"Generalized Gradient Approximation Made Simple\" (1996).",
        modules: &["qemicore_dft::functional::pbe"],
    },
    Citation {
        key: "perdew1981",
        reference: "J. P. Perdew and A. Zunger, \"Self-interaction correction to density-functional approximations for many-electron systems\", Phys. Rev. B 23, 5048 (1981).",
        modules: &["qemicore_dft::functional::lda", "qemicore_dft::functional::p86"],
    },
    Citation {
        key: "perdew1986",
        reference: "J. P. Perdew, \"Density-functional approximation for the correlation energy of the inhomogeneous electron gas\", Phys. Rev. B 33, 8822 (1986); erratum Phys. Rev. B 34, 7406 (1986).",
        modules: &["qemicore_dft::functional::p86"],
    },
    Citation {
        key: "perdew1996",
        reference: "J. P. Perdew, K. Burke and M. Ernzerhof, \"Generalized gradient approximation made simple\", Phys. Rev. Lett. 77, 3865 (1996).",
        modules: &["qemicore_corr::dbbsc", "qemicore_gbloch::rks", "qemicore_gbloch::uks"],
    },
    Citation {
        key: "pfrommer1997",
        reference: "B. G. Pfrommer, M. Cote, S. G. Louie and M. L. Cohen, \"Relaxation of crystals with the quasi-Newton method\", J. Comput. Phys. 131, 233 (1997).",
        modules: &["qemicore_opt::cell"],
    },
    Citation {
        key: "piccardo2015",
        reference: "M. Piccardo, J. Bloino, and V. Barone, \"Generalized Vibrational Perturbation Theory for Rotovibrational Energies of Linear, Symmetric and Asymmetric Tops: Theory, Approximations, and Automated Approaches to Deal with Medium-to-Large Molecular Systems\", Int. J. Quantum Chem. 115, 948-982 (2015), doi:10.1002/qua.24931.",
        modules: &["qemicore_opt::anharmonic::hdcpt2"],
    },
    Citation {
        key: "pickett1988",
        reference: "W. E. Pickett, H. Krakauer and P. B. Allen, \"Smooth Fourier interpolation of periodic functions\", Phys. Rev. B 38, 2721 (1988).",
        modules: &["qemicore_pw::twoscale"],
    },
    Citation {
        key: "pipek1989",
        reference: "J. Pipek and P. G. Mezey, \"A fast intrinsic localization procedure applicable for ab initio and semiempirical linear combination of atomic orbital wave functions\", J. Chem. Phys. 90, 4916 (1989).",
        modules: &["qemicore_embed::projection"],
    },
    Citation {
        key: "pisani1988",
        reference: "C. Pisani, R. Dovesi and C. Roetti, Hartree-Fock Ab Initio Treatment of Crystalline Systems, Lecture Notes in Chemistry 48, Springer (1988).",
        modules: &["qemicore_gbloch::overlap", "qemicore_gbloch::rhf", "qemicore_gbloch::uhf"],
    },
    Citation {
        key: "pitzer1942",
        reference: "K. S. Pitzer and W. D. Gwinn, \"Energy Levels and Thermodynamic Functions for Molecules with Internal Rotation I. Rigid Frame with Attached Tops\", J. Chem. Phys. 10, 428 (1942).",
        modules: &["qemicore_opt::thermo::rotor::torsions"],
    },
    Citation {
        key: "pizzi2020",
        reference: "G. Pizzi et al., \"Wannier90 as a community code: new features and applications\", J. Phys.: Condens. Matter 32, 165902 (2020).",
        modules: &["qemicore_interop::materials::wannier90::amn", "qemicore_interop::materials::wannier90::eig", "qemicore_interop::materials::wannier90::hr", "qemicore_interop::materials::wannier90::mmn", "qemicore_interop::materials::wannier90::win"],
    },
    Citation {
        key: "pople1954",
        reference: "J. A. Pople and R. K. Nesbet, \"Self-Consistent Orbitals for Radicals\", J. Chem. Phys. 22, 571 (1954).",
        modules: &["qemicore_dist::df", "qemicore_dist::fock", "qemicore_gbloch::uhf", "qemicore_gbloch::uks", "qemicore_scf::finite_basis", "qemicore_scf::model", "qemicore_scf::model::extended", "qemicore_scf::model::general", "qemicore_scf::provider", "qemicore_scf::rohf", "qemicore_scf::uhf"],
    },
    Citation {
        key: "pople1976",
        reference: "J. A. Pople, J. S. Binkley and R. Seeger, \"Theoretical models incorporating electron correlation\", Int. J. Quantum Chem. Symp. 10, 1 (1976).",
        modules: &["qemicore_corr::mp2"],
    },
    Citation {
        key: "pople1979derivatives",
        reference: "J. A. Pople, R. Krishnan, H. B. Schlegel and J. S. Binkley, Derivative studies in Hartree-Fock and Moller-Plesset theories (1979), doi:10.1002/qua.560160825.",
        modules: &["qemicore_scf::rhf"],
    },
    Citation {
        key: "pople1992",
        reference: "J. A. Pople, P. M. W. Gill and B. G. Johnson, \"Kohn-Sham density-functional theory within a finite basis set\", Chem. Phys. Lett. 199, 557 (1992).",
        modules: &["qemicore_dft::contribution", "qemicore_dft::xc::sampled", "qemicore_gbloch::xc"],
    },
    Citation {
        key: "porezag1996",
        reference: "D. Porezag and M. R. Pederson, Infrared intensities and Raman-scattering activities within density-functional theory, Phys. Rev. B 54, 7830 (1996), doi:10.1103/PhysRevB.54.7830.",
        modules: &["qemicore_opt::raman", "qemicore_opt::vibrations"],
    },
    Citation {
        key: "porto2000",
        reference: "M. Porto, \"Ewald summation of electrostatic interactions of systems with finite extent in two of three dimensions\", J. Phys. A: Math. Gen. 33, 6211-6218 (2000).",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "prc2012",
        reference: "Physical Review C 85, 015807 (2012), appendix on the Ewald sum with a uniform neutralising background, https://doi.org/10.1103/PhysRevC.85.015807 .",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "primitive_basis_conventions",
        reference: "Spglib documentation, Definitions and conventions, change of basis and transformation to the primitive cell. https://spglib.readthedocs.io/en/stable/definition.html",
        modules: &["qemicore_pbc::primitive"],
    },
    Citation {
        key: "psi4f12",
        reference: "Psi4, psi4/src/psi4/f12/mp2.cc and f12_intermediates.cc (MP2F12::form_B, form_C, V_Tilde, B_Tilde, t_, form_cabs_singles), master branch read 2026-10-18 (LGPL-3.0; read, not copied).",
        modules: &["qemicore_corr::dbbsc", "qemicore_corr::mp2_f12"],
    },
    Citation {
        key: "psi4fit",
        reference: "Psi4, psi4/src/psi4/libmints/integralparameters.cc, FittedSlaterCorrelationFactor, commit aa0f3f839a19a84f8ddb1a5ad4937191984faa28 (LGPL-3.0; twelve constants read, no code used).",
        modules: &["qemicore_ints::f12"],
    },
    Citation {
        key: "pulay1969",
        reference: "P. Pulay, \"Ab initio calculation of force constants and equilibrium geometries in polyatomic molecules. I. Theory\", Mol. Phys. 17, 197 (1969).",
        modules: &["qemicore_scf::basis_adapt", "qemicore_workflow::force_cost"],
    },
    Citation {
        key: "pulay1980",
        reference: "P. Pulay, \"Convergence acceleration of iterative sequences. The case of SCF iteration\", Chem. Phys. Lett. 73, 393 (1980).",
        modules: &["qemicore_corr::cc::ccsd", "qemicore_corr::cc::unrestricted::ccsd", "qemicore_pw::noncollinear", "qemicore_pw::scf", "qemicore_scf::rhf", "qemicore_scf::rohf", "qemicore_scf::uhf"],
    },
    Citation {
        key: "pulay1982",
        reference: "P. Pulay, \"Improved SCF convergence acceleration\", J. Comput. Chem. 3, 556 (1982).",
        modules: &["qemicore_gbloch::rhf", "qemicore_gbloch::uhf"],
    },
    Citation {
        key: "pulay1983",
        reference: "P. Pulay, \"Localizability of dynamic electron correlation\", Chem. Phys. Lett. 100, 151 (1983).",
        modules: &["qemicore_corr::cc::pno::domain"],
    },
    Citation {
        key: "pulay1986",
        reference: "P. Pulay and S. Saebo, \"Orbital-invariant formulation and second-order gradient evaluation in Moller-Plesset perturbation theory\", Theor. Chim. Acta 69, 357 (1986).",
        modules: &["qemicore_corr::cc::pno::domain"],
    },
    Citation {
        key: "purvis1982",
        reference: "G. D. Purvis III and R. J. Bartlett, \"A full coupled-cluster singles and doubles model: The inclusion of disconnected triples\", J. Chem. Phys. 76, 1910 (1982).",
        modules: &["qemicore_corr::cc::ccsd", "qemicore_corr::cc::unrestricted::ccsd", "qemicore_corr::cc::unrestricted::factorized::ccsd"],
    },
    Citation {
        key: "pw1992",
        reference: "J. P. Perdew and Y. Wang, \"Accurate and simple analytic representation of the electron-gas correlation energy\" (1992).",
        modules: &["qemicore_dft::functional::b97m_v", "qemicore_dft::functional::lda", "qemicore_dft::functional::pbe", "qemicore_dft::functional::r2scan", "qemicore_dft::functional::scan", "qemicore_dft::functional::wb97m_v", "qemicore_dft::functional::wb97x_v"],
    },
    Citation {
        key: "pyscfgw",
        reference: "PySCF 2.13.0, pyscf/gw/gw_exact.py, pyscf/gw/gw_ac.py and pyscf/gw/utils/ac_grid.py (Apache-2.0; read, not copied).",
        modules: &["qemicore_corr::gw"],
    },
    Citation {
        key: "pyscfrpa",
        reference: "PySCF 2.13.0, pyscf/gw/rpa.py (Apache-2.0; read, not copied).",
        modules: &["qemicore_corr::rpa"],
    },
    Citation {
        key: "pyscfslow",
        reference: "PySCF 2.13.0, pyscf/mp/mp2f12_slow.py, energy_f12 and find_cabs (Apache-2.0; read, not copied). Its docstring cites JCC 32, 2492 (2011), DOI:10.1002/jcc.21825 and JCP 139, 084112 (2013), DOI:10.1063/1.4818753, which were not read.",
        modules: &["qemicore_corr::mp2_f12"],
    },
    Citation {
        key: "qe_noncollinear_source",
        reference: "Quantum ESPRESSO source files PW/src/compute_rho.f90, PW/src/gradcorr.f90 and PW/src/compute_ux.f90, develop branch, https://gitlab.com/QEF/q-e (read 2026-10-18).",
        modules: &["qemicore_pw::noncollinear"],
    },
    Citation {
        key: "qemicore_active_operator_comparison",
        reference: "Qemicore actual active-operator comparison derivation and original implementation, 2026-10-04, crates/qemicore-resource/src/budget/active_subspace/determinants/transformed/comparison.rs.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::comparison"],
    },
    Citation {
        key: "qemicore_active_subspace_bound",
        reference: "Qemicore finite-matrix active-subspace bound derivation and original implementation, 2026-10-04, crates/qemicore-resource/src/budget/active_subspace.rs.",
        modules: &["qemicore_resource::budget::active_subspace"],
    },
    Citation {
        key: "qemicore_actual_factor_residual",
        reference: "Qemicore actual AO-factorization residual derivation and original native implementation, 2026-10-05.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::residual"],
    },
    Citation {
        key: "qemicore_affine_canonical",
        reference: "Qemicore source-bound affine canonicalization contract, derived for this implementation; scoped pre-code native-reuse adoption, 2026-09-23, and lifted-cochain retention amendment, 2026-09-24.",
        modules: &["qemicore_pbc::symmetry::affine_canonical"],
    },
    Citation {
        key: "qemicore_affine_compare",
        reference: "Qemicore cross-frame affine comparison contract, derived for this implementation; scoped native-reuse adoption, 2026-09-23.",
        modules: &["qemicore_pbc::symmetry::affine_canonical::compare"],
    },
    Citation {
        key: "qemicore_affine_containment",
        reference: "Qemicore source-bound cross-frame containment review/contract and scoped native/API licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::affine_canonical::containment"],
    },
    Citation {
        key: "qemicore_anchored_action_groups",
        reference: "Qemicore contributors, Selecting compatible anchored actions and adopted aggregate action/group contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::action_groups"],
    },
    Citation {
        key: "qemicore_anchored_site_bounds",
        reference: "Qemicore contributors, Anchored site-candidate radius, image convention and edge-pool contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::action_groups", "qemicore_pbc::symmetry::site_candidates"],
    },
    Citation {
        key: "qemicore_answers_derivation_acidity",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-opt/src/answers/acidity.rs, 2026-10-14.",
        modules: &["qemicore_opt::answers::acidity"],
    },
    Citation {
        key: "qemicore_answers_derivation_equilibrium",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-opt/src/answers/equilibrium.rs, 2026-10-14.",
        modules: &["qemicore_opt::answers::equilibrium"],
    },
    Citation {
        key: "qemicore_answers_derivation_redox",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-opt/src/answers/redox.rs, 2026-10-14.",
        modules: &["qemicore_opt::answers::redox"],
    },
    Citation {
        key: "qemicore_answers_derivation_target",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-opt/src/answers/target.rs, 2026-10-14.",
        modules: &["qemicore_opt::answers::target"],
    },
    Citation {
        key: "qemicore_answers_derivation_transmission",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-opt/src/answers/transmission.rs, 2026-10-14.",
        modules: &["qemicore_opt::answers::transmission"],
    },
    Citation {
        key: "qemicore_answers_derivation_tst",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-opt/src/answers/tst.rs, 2026-10-14.",
        modules: &["qemicore_opt::answers::tst"],
    },
    Citation {
        key: "qemicore_answers_derivation_tunnelling",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-opt/src/answers/tunnelling.rs, 2026-10-14.",
        modules: &["qemicore_opt::answers::tunnelling"],
    },
    Citation {
        key: "qemicore_automatic_symmetry",
        reference: "Qemicore native automatic symmetry orchestration contract and scoped native/API licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::automatic"],
    },
    Citation {
        key: "qemicore_axial_groups",
        reference: "Qemicore axial rotor symmetry derivation, 2026-10-02; native geometry and Topology contracts. Original implementation under workspace Apache-2.0; https://www.apache.org/licenses/LICENSE-2.0 reviewed.",
        modules: &["qemicore_opt::thermo::rotor::axial_symmetry"],
    },
    Citation {
        key: "qemicore_barrier_budget",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-workflow/src/stationary.rs and crates/qemicore-workflow/src/stationary/budget.rs, 2026-10-14.",
        modules: &["qemicore_workflow::stationary::budget"],
    },
    Citation {
        key: "qemicore_canonical_eri_source",
        reference: "Qemicore native AO-source binding derivation and canonical source implementation, 2026-10-05.",
        modules: &["qemicore_ints::backend::native::mcmurchie_davidson::canonical_eri"],
    },
    Citation {
        key: "qemicore_cluster_continuum_derivation",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-opt/src/cluster_continuum/cycle.rs, 2026-11-09.",
        modules: &["qemicore_opt::cluster_continuum::cycle"],
    },
    Citation {
        key: "qemicore_complex_density_contract",
        reference: "Qemicore contributors, native coefficient-density field convention and complex sampled XC design note (2026-10-06).",
        modules: &["qemicore_dft::xc::sampled"],
    },
    Citation {
        key: "qemicore_contribution_contract",
        reference: "Qemicore contributors, native supplied finite-basis contribution contract and pre-implementation decisions (2026-10-06).",
        modules: &["qemicore_dft::ecp", "qemicore_dft::ecp::general", "qemicore_scf::finite_basis::contributed", "qemicore_scf::finite_basis::contributed::adapter", "qemicore_scf::model::ks", "qemicore_scf::model::ks::general"],
    },
    Citation {
        key: "qemicore_delta_derivation",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-uq/src/learned.rs and its submodules, 2026-10-14.",
        modules: &["qemicore_uq::learned::calibrate", "qemicore_uq::learned::descriptor", "qemicore_uq::learned::gp", "qemicore_uq::learned::train"],
    },
    Citation {
        key: "qemicore_determinant_bound",
        reference: "Qemicore enclosed determinant active-space derivation and original implementation, 2026-10-04, crates/qemicore-resource/src/budget/active_subspace/determinants.rs.",
        modules: &["qemicore_resource::budget::active_subspace::determinants"],
    },
    Citation {
        key: "qemicore_empirical_interval",
        reference: "Qemicore 0.1.0 native empirical interval implementation, crates/qemicore-uq/src/conformal.rs, interval(), minimum_sample() and Interval::deviations(); recorded estimator adapter in crates/qemicore-uq/src/estimator.rs (2026).",
        modules: &["qemicore_uq::estimator::empirical"],
    },
    Citation {
        key: "qemicore_enclosed_df_allocation",
        reference: "Qemicore enclosed DF family allocation derivation and original implementation, 2026-10-06.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::df::allocation"],
    },
    Citation {
        key: "qemicore_enclosed_thc_allocation",
        reference: "Qemicore enclosed THC width allocation derivation and original implementation, 2026-10-05.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::thc::allocation"],
    },
    Citation {
        key: "qemicore_enclosed_thc_family",
        reference: "Qemicore enclosed THC rank/width family derivation and original implementation, 2026-10-05.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::thc::allocation::family"],
    },
    Citation {
        key: "qemicore_energy_resolution",
        reference: "Qemicore explicit internal-optimizer energy-resolution derivation, 2026-10-01, internal/optimizer/resolution.rs.",
        modules: &["qemicore_opt::internal::optimizer::resolution"],
    },
    Citation {
        key: "qemicore_exact_origin",
        reference: "Qemicore native exact rational origin-matching contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::origin::exact"],
    },
    Citation {
        key: "qemicore_exact_origin_inclusion",
        reference: "Qemicore exact directional origin inclusion contract and scoped native/API licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::origin::exact::inclusion"],
    },
    Citation {
        key: "qemicore_factor_enclosure",
        reference: "Qemicore enclosed factor-input active comparison derivation and original native implementation, 2026-10-05.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized"],
    },
    Citation {
        key: "qemicore_finite_df_enclosure",
        reference: "Qemicore finite-table/angle DF operator enclosure derivation and original implementation, 2026-10-05.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::df"],
    },
    Citation {
        key: "qemicore_finite_sf_enclosure",
        reference: "Qemicore finite-table SF operator enclosure derivation and original implementation, 2026-10-05.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::sf"],
    },
    Citation {
        key: "qemicore_finite_thc_enclosure",
        reference: "Qemicore finite-table/angle THC operator enclosure derivation and original implementation, 2026-10-05.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::thc"],
    },
    Citation {
        key: "qemicore_force_assembly",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-workflow/src/force_cost.rs, 2026-10-14.",
        modules: &["qemicore_workflow::force_cost"],
    },
    Citation {
        key: "qemicore_guarded_primitive_search",
        reference: "Qemicore contributors, Guarded supplied-primitive action search contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::primitive_search"],
    },
    Citation {
        key: "qemicore_guarded_rotation_bounds",
        reference: "Qemicore contributors, Candidate-search bounds and adopted arithmetic contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::candidates"],
    },
    Citation {
        key: "qemicore_hermitian_projection",
        reference: "Qemicore explicit Hermitian active-operator construction derivation and original implementation, 2026-10-05.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::projection"],
    },
    Citation {
        key: "qemicore_integer_orbital_enclosure",
        reference: "Qemicore integer-turn orbital enclosure derivation and original implementation, 2026-10-05; mathematical identities: https://dlmf.nist.gov/4.19 and https://dlmf.nist.gov/4.24.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::orbital"],
    },
    Citation {
        key: "qemicore_isotope_ir",
        reference: "Qemicore isotope-resolved harmonic IR composition derivation, 2026-10-03; qemicore_opt::vibrations and qemicore_mol::isotope::mixture conventions and source cards.",
        modules: &["qemicore_opt::isotope_spectra"],
    },
    Citation {
        key: "qemicore_isotope_orbits",
        reference: "Qemicore complete isotope assignment orbit derivation, 2026-10-03; qemicore_opt::proper_symmetry and qemicore_mol::isotope::mixture source contracts.",
        modules: &["qemicore_opt::isotope_species"],
    },
    Citation {
        key: "qemicore_isotope_product",
        reference: "Qemicore complete bounded isotope enumeration derivation, 2026-10-03; original implementation under the workspace Apache-2.0 license.",
        modules: &["qemicore_mol::isotope::mixture"],
    },
    Citation {
        key: "qemicore_isotope_raman",
        reference: "Qemicore isotope-resolved Raman composition derivation, 2026-10-03; native qemicore_opt::vibrations Raman invariants, qemicore_opt::raman source-reviewed cross sections and qemicore_mol::isotope::mixture conventions.",
        modules: &["qemicore_opt::isotope_spectra::raman"],
    },
    Citation {
        key: "qemicore_isotope_thermo",
        reference: "Qemicore native fixed-composition isotope thermochemistry derivation, 2026-10-03. NIST CCCBDB thermodynamic conventions: https://cccbdb.nist.gov/thermox.asp (conceptual reference only).",
        modules: &["qemicore_opt::isotope_spectra::thermo"],
    },
    Citation {
        key: "qemicore_joint_counting_2026",
        reference: "Qemicore joint rigid-torsion counting derivation, 2026-10-02; native align::superpose, rigid mass projection, Topology and axial_symmetry conventions. Original workspace Apache-2.0 source; official https://www.apache.org/licenses/LICENSE-2.0 reviewed.",
        modules: &["qemicore_opt::thermo::rotor::counting"],
    },
    Citation {
        key: "qemicore_joint_inverse_metric",
        reference: "Qemicore contributors, Joint inverse-metric formulation and native product-space fitting contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::joint_fit", "qemicore_pbc::symmetry::joint_fit::primitive"],
    },
    Citation {
        key: "qemicore_joint_rotor",
        reference: "Qemicore joint rotor model-grid and spectrum refinement derivation and original implementation, 2026-10-02, crates/qemicore-opt/src/thermo/rotor/scan/model/refinement.rs.",
        modules: &["qemicore_opt::thermo::rotor::scan::model::refinement"],
    },
    Citation {
        key: "qemicore_learned_forces_derivation",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-uq/src/learned/forces.rs, exchange.rs and invariants.rs, 2026-10-15.",
        modules: &["qemicore_uq::learned::exchange", "qemicore_uq::learned::forces", "qemicore_uq::learned::invariants"],
    },
    Citation {
        key: "qemicore_lifted_affine_derivation",
        reference: "Qemicore contributors, Exact action and unknown translation (2026-09-22), derived for this implementation, with executable identities in crates/qemicore-pbc/src/symmetry/lifted/tests.rs.",
        modules: &["qemicore_pbc::symmetry::lifted"],
    },
    Citation {
        key: "qemicore_md_force_work",
        reference: "Qemicore BOMD sampler, 2026-10-18; crates/qemicore-opt/src/md.rs module documentation.",
        modules: &["qemicore_opt::md"],
    },
    Citation {
        key: "qemicore_molecular_gradient_contract",
        reference: "Qemicore contributors, native molecular XC/ECP gradient design note (2026-10-09).",
        modules: &["qemicore_dft::ecp::general::gradient", "qemicore_dft::ecp::gradient", "qemicore_dft::ecp::response::contribution"],
    },
    Citation {
        key: "qemicore_on_top_fold",
        reference: "Qemicore contributors, pair folding of the active two-particle density and closed-form core terms of the on-top pair density (2026-11-15).",
        modules: &["qemicore_dft::mcpdft"],
    },
    Citation {
        key: "qemicore_periodic_association",
        reference: "Qemicore periodic supplied-basin site association derivation and original implementation, 2026-10-02, crates/qemicore-props/src/bader/association.rs.",
        modules: &["qemicore_props::bader::association"],
    },
    Citation {
        key: "qemicore_periodic_grid_stability",
        reference: "Qemicore periodic population spacing/phase convergence derivation and original implementation, 2026-10-04, crates/qemicore-props/src/bader/periodic/convergence.rs.",
        modules: &["qemicore_props::bader::periodic::convergence"],
    },
    Citation {
        key: "qemicore_periodic_populations",
        reference: "Qemicore periodic density-to-site populations derivation and original implementation, 2026-10-04, crates/qemicore-props/src/bader/periodic.rs.",
        modules: &["qemicore_props::bader::periodic"],
    },
    Citation {
        key: "qemicore_placement_derivation",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-opt/src/cluster_continuum/placement.rs, 2026-11-09.",
        modules: &["qemicore_opt::cluster_continuum::placement"],
    },
    Citation {
        key: "qemicore_posterior_derivation",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-uq/src/posterior.rs, 2026-11-10.",
        modules: &["qemicore_uq::posterior"],
    },
    Citation {
        key: "qemicore_primitive_composition",
        reference: "Qemicore contributors, Supplied primitive-frame fitting contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::joint_fit::primitive"],
    },
    Citation {
        key: "qemicore_primitive_fits",
        reference: "Qemicore contributors, All-candidate primitive fitting contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::primitive_fits"],
    },
    Citation {
        key: "qemicore_primitive_searches",
        reference: "Qemicore contributors, Source-bound primitive-search family contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::primitive_searches"],
    },
    Citation {
        key: "qemicore_propagation_derivation",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-uq/src/propagate.rs and its submodules, 2026-10-13.",
        modules: &["qemicore_uq::propagate::delta", "qemicore_uq::propagate::linear", "qemicore_uq::propagate::monotone"],
    },
    Citation {
        key: "qemicore_proper_action",
        reference: "Qemicore complete proper-permutation derivation, 2026-10-03; existing qemicore_opt::align and thermo::rotor::counting native conventions.",
        modules: &["qemicore_opt::proper_symmetry"],
    },
    Citation {
        key: "qemicore_raman_cross_sections",
        reference: "Qemicore native harmonic Raman cross-section adoption and atomic/SI derivation, 2026-09-25; Rust standard-library exp_m1 documentation, https://doc.rust-lang.org/std/primitive.f64.html#method.exp_m1; exact SI h/c definitions, NIST SP330 section 2, https://www.nist.gov/pml/special-publication-330/sp-330-section-2.",
        modules: &["qemicore_opt::raman"],
    },
    Citation {
        key: "qemicore_relaxed_scan",
        reference: "Qemicore native relaxed torsional scan derivation, 2026-10-01, thermo/rotor/scan/relaxed.rs.",
        modules: &["qemicore_opt::thermo::rotor::scan::relaxed"],
    },
    Citation {
        key: "qemicore_relaxed_scan_audit",
        reference: "Qemicore scan-wide relaxed curvature/metric audit derivation, 2026-10-01, thermo/rotor/scan/relaxed/audit.rs.",
        modules: &["qemicore_opt::thermo::rotor::scan::relaxed::audit"],
    },
    Citation {
        key: "qemicore_residual_derivation",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-uq/src/learned/residual.rs, 2026-11-09.",
        modules: &["qemicore_uq::learned::residual"],
    },
    Citation {
        key: "qemicore_retained_source_active",
        reference: "Qemicore provider-neutral enclosed active comparison derivation and original native implementation, 2026-10-06.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::retained"],
    },
    Citation {
        key: "qemicore_rigid_scan",
        reference: "Qemicore native rigid torsional scan/fitting derivation, 2026-10-01, thermo/rotor/scan.rs.",
        modules: &["qemicore_opt::thermo::rotor::scan"],
    },
    Citation {
        key: "qemicore_rotor_composition",
        reference: "Qemicore selected-mode rotor composition contract and source/licence review, 2026-10-01; native thermo.rs and thermo/rotor.rs.",
        modules: &["qemicore_opt::thermo::rotor::replacement"],
    },
    Citation {
        key: "qemicore_rotor_correspondence",
        reference: "Qemicore rotor-mode correspondence derivation, 2026-10-02; native vibrations::NormalMode and thermo::rotor::geometry conventions. Apache-2.0 terms reviewed at https://www.apache.org/licenses/LICENSE-2.0.",
        modules: &["qemicore_opt::thermo::rotor::correspondence"],
    },
    Citation {
        key: "qemicore_rotor_derivation",
        reference: "Qemicore native Fourier rotor derivation and rights review, 2026-10-01, crates/qemicore-opt/src/thermo/rotor.rs.",
        modules: &["qemicore_opt::thermo::rotor"],
    },
    Citation {
        key: "qemicore_rotor_equivariance_2026",
        reference: "Qemicore joint counting adoption design note, 2026-10-02. Original workspace Apache-2.0 source; official https://www.apache.org/licenses/LICENSE-2.0.txt reviewed.",
        modules: &["qemicore_opt::thermo::rotor::equivariance"],
    },
    Citation {
        key: "qemicore_rotor_geometry",
        reference: "Qemicore molecular rotor geometry/local-inertia design note and independent projection derivation, 2026-10-01; native project::RigidModes.",
        modules: &["qemicore_opt::thermo::rotor::geometry"],
    },
    Citation {
        key: "qemicore_rotor_model_paths",
        reference: "Qemicore model-path mode correspondence derivation, 2026-10-03; native thermo::rotor::path and correspondence conventions. Official Apache-2.0 terms reviewed at https://www.apache.org/licenses/LICENSE-2.0.txt.",
        modules: &["qemicore_opt::thermo::rotor::correspondence::paths"],
    },
    Citation {
        key: "qemicore_rotor_path",
        reference: "Qemicore local constrained rotor curvature/path derivation, 2026-10-01, thermo/rotor/path.rs.",
        modules: &["qemicore_opt::thermo::rotor::path"],
    },
    Citation {
        key: "qemicore_rotor_refinement",
        reference: "Qemicore rotor cutoff-refinement contract, tail derivation and licensing review, 2026-10-01, thermo/rotor/refinement.rs.",
        modules: &["qemicore_opt::thermo::rotor::refinement"],
    },
    Citation {
        key: "qemicore_s_gaussian_enclosure",
        reference: "Qemicore enclosed s-type Gaussian AO integrals, original implementation, 2026-10-12, crates/qemicore-resource/src/budget/active_subspace/gaussian.rs.",
        modules: &["qemicore_resource::budget::active_subspace::gaussian"],
    },
    Citation {
        key: "qemicore_scan_metric",
        reference: "Qemicore native scan-derived variable-inertia model derivation and original implementation, 2026-10-02, crates/qemicore-opt/src/thermo/rotor/scan/model.rs.",
        modules: &["qemicore_opt::thermo::rotor::scan::model"],
    },
    Citation {
        key: "qemicore_sccs_molecular_derivation",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-solv/src/sccs/free_space.rs and crates/qemicore-solv/src/sccs/molecular.rs, 2026-11-10.",
        modules: &["qemicore_solv::sccs::molecular"],
    },
    Citation {
        key: "qemicore_site_constraints",
        reference: "Qemicore exact source-site row-space contract and pre-code native licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::affine_canonical::constraints"],
    },
    Citation {
        key: "qemicore_site_projector",
        reference: "Qemicore source-site numerical projector contract and scoped licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::affine_canonical::constraints::projector"],
    },
    Citation {
        key: "qemicore_source_family_cross",
        reference: "Qemicore complete-family cross-validation contract and scoped native/API licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::joint_fit::source::family::cross"],
    },
    Citation {
        key: "qemicore_source_fit",
        reference: "Qemicore original-source joint fitting contract and scoped native composition licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::joint_fit::source"],
    },
    Citation {
        key: "qemicore_source_fit_family",
        reference: "Qemicore original-source fitting-family contract and native composition licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::joint_fit::source::family"],
    },
    Citation {
        key: "qemicore_source_selection",
        reference: "Qemicore witness-backed candidate selection contract and scoped native/API licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::joint_fit::source::family::selection"],
    },
    Citation {
        key: "qemicore_source_validation",
        reference: "Qemicore stored-source witness validation contract and scoped native/API licensing adoption, 2026-09-24, derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::joint_fit::source::validation"],
    },
    Citation {
        key: "qemicore_supplied_overlap_metric",
        reference: "Qemicore supplied-overlap orthonormality enclosure, original implementation, 2026-10-11, crates/qemicore-resource/src/budget/active_subspace/determinants/transformed/metric.rs.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::metric"],
    },
    Citation {
        key: "qemicore_supplied_response_contract",
        reference: "Qemicore contributors, native CPKS implementation and supplied-operator static KS response design note (2026-10-06).",
        modules: &["qemicore_scf::cpks", "qemicore_scf::cpks::directional", "qemicore_scf::cpks::directional::operators", "qemicore_scf::cpks::operators"],
    },
    Citation {
        key: "qemicore_thc_preparation_enclosure",
        reference: "Qemicore enclosed flagged THC preparation derivation and original implementation, 2026-10-05.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::thc::preparation"],
    },
    Citation {
        key: "qemicore_transformed_bound",
        reference: "Qemicore enclosed orbital-transform active-space derivation and original implementation, 2026-10-04, crates/qemicore-resource/src/budget/active_subspace/determinants/transformed.rs.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed"],
    },
    Citation {
        key: "qemicore_translation_frame",
        reference: "Qemicore contributors, Primitive-frame observations and exact translation-frame implementation contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::joint_fit::primitive", "qemicore_pbc::symmetry::translation_frame"],
    },
    Citation {
        key: "qemicore_translation_frames",
        reference: "Qemicore contributors, Source-bound translation-frame family contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::translation_frames"],
    },
    Citation {
        key: "qemicore_translation_search",
        reference: "Qemicore contributors, Pure-translation candidate discovery contract (2026-09-23), derived for this implementation.",
        modules: &["qemicore_pbc::symmetry::translation_search"],
    },
    Citation {
        key: "qemicore_uniform_enclosure",
        reference: "Qemicore enclosed flagged uniform preparation derivation and original implementation, 2026-10-05. Existing circuit source: Lee et al., Even more efficient quantum computations of chemistry through tensor hypercontraction, PRX Quantum 2, 030305 (2021), https://arxiv.org/abs/2011.03494.",
        modules: &["qemicore_resource::budget::active_subspace::determinants::transformed::factorized::uniform"],
    },
    Citation {
        key: "qemicore_variable_rotor",
        reference: "Qemicore variable-inertia rotor design note and original weak-form derivation, 2026-10-01; general metric-Laplacian reference: Boettcher et al., Phys. Rev. A 102, 032208 (2020), doi:10.1103/PhysRevA.102.032208, Eq. (5).",
        modules: &["qemicore_opt::thermo::rotor::variable"],
    },
    Citation {
        key: "qemicore_variable_tail",
        reference: "Qemicore variable-inertia cutoff/thermal design note and original derivation, 2026-10-02; general min-max principle: J. P. Solovej, The min-max theorem, https://www.math.ku.dk/~solovej/MANYBODY/minmax.pdf.",
        modules: &["qemicore_opt::thermo::rotor::variable::refinement"],
    },
    Citation {
        key: "qemicore_vibronic_workflow",
        reference: "Qemicore native derivation, module documentation of crates/qemicore-workflow/src/vibronic.rs and crates/qemicore-workflow/src/vibronic/analysis.rs, 2026-10-14.",
        modules: &["qemicore_workflow::vibronic::analysis"],
    },
    Citation {
        key: "qeschemas",
        reference: "Quantum ESPRESSO Foundation, repository QEF/qeschemas on GitHub, file PW_CPV/qes_current_master.xsd, datecode 250521, in tree 02afc7df576658492a9b2f1aa47218a3b153ebd9, read on 2026-10-14: the XML schema of the data file, not a paper.",
        modules: &["qemicore_interop::materials::qe_xml"],
    },
    Citation {
        key: "qewiki",
        reference: "Quantum ESPRESSO developer documentation, wiki of the repository QEF/q-e on GitLab, page \"Format of data files\", section \"Format of xml file\", as served on 2026-10-14.",
        modules: &["qemicore_interop::materials::qe_xml"],
    },
    Citation {
        key: "qirspec",
        reference: "QIR Alliance, \"QIR Specification\", github.com/qir-alliance/qir-spec: specification/profiles/Base_Profile.md, specification/Instruction_Set.md and specification/output_schemas/Labeled.md at the tags 1.0 and 2.1 and on main, as read on 2026-10-14; a specification document, not a journal paper.",
        modules: &["qemicore_interop::qir_llvm"],
    },
    Citation {
        key: "qp2",
        reference: "Quantum Package 2, github.com/QuantumPackage/qp2, src/mu_of_r/mu_of_r_conditions.irp.f (mu_of_r_hf) and src/dft_utils_func/ecmd_pbe_general.irp.f, master branch as described by a fetch on 2026-11-17 (conventions read, no code taken).",
        modules: &["qemicore_corr::dbbsc"],
    },
    Citation {
        key: "raghavachari1989",
        reference: "K. Raghavachari, G. W. Trucks, J. A. Pople and M. Head-Gordon, \"A fifth-order perturbation comparison of electron correlation theories\", Chem. Phys. Lett. 157, 479 (1989).",
        modules: &["qemicore_corr::cc::factorized::triples", "qemicore_corr::cc::triples", "qemicore_corr::cc::unrestricted::factorized::triples", "qemicore_corr::cc::unrestricted::triples", "qemicore_embed::periodic_sie", "qemicore_embed::sie"],
    },
    Citation {
        key: "ramakrishnan2015",
        reference: "R. Ramakrishnan, P. O. Dral, M. Rupp and O. A. von Lilienfeld, \"Big Data Meets Quantum Chemistry Approximations: The Delta-Machine Learning Approach\", J. Chem. Theory Comput. 11, 2087-2096 (2015).",
        modules: &["qemicore_uq::learned::train"],
    },
    Citation {
        key: "ramirez2004",
        reference: "R. Ramirez, T. Lopez-Ciudad, P. Kumar P and D. Marx, \"Quantum corrections to classical time-correlation functions: Hydrogen bonding and anharmonic floppy modes\", J. Chem. Phys. 121, 3973 (2004), doi:10.1063/1.1774986.",
        modules: &["qemicore_opt::md::infrared"],
    },
    Citation {
        key: "rasmussen_williams_2006",
        reference: "C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for Machine Learning, MIT Press, Cambridge MA, 2006.",
        modules: &["qemicore_uq::learned::gp"],
    },
    Citation {
        key: "reiher2003",
        reference: "M. Reiher and J. Neugebauer, \"A mode-selective quantum chemical method for tracking molecular vibrations applied to functionalized carbon nanotubes\", J. Chem. Phys. 118, 1634 (2003).",
        modules: &["qemicore_opt::hessian::davidson"],
    },
    Citation {
        key: "reinholdt2025",
        reference: "P. Reinholdt, K. M. Ziems, E. R. Kjellgren, S. Coriani, S. P. A. Sauer and J. Kongsted, \"Critical limitations in quantum-selected configuration interaction methods\", Journal of Chemical Theory and Computation 21, 6811 (2025).",
        modules: &["qemicore_estim::sample_diagonalisation"],
    },
    Citation {
        key: "ren2012",
        reference: "X. Ren, P. Rinke, V. Blum, J. Wieferink, A. Tkatchenko, A. Sanfilippo, K. Reuter and M. Scheffler, \"Resolution-of-identity approach to Hartree-Fock, hybrid density functionals, RPA, MP2 and GW with numeric atom-centered orbital basis functions\", New J. Phys. 14, 053020 (2012), doi:10.1088/1367-2630/14/5/053020 (bibliographic record checked 2026-10-18; the paper was not read).",
        modules: &["qemicore_corr::bse", "qemicore_corr::gw", "qemicore_corr::rpa"],
    },
    Citation {
        key: "ren2020",
        reference: "J. Ren, W. Li, T. Jiang and Z. Shuai, \"A general automatic method for optimal construction of matrix product operators using bipartite graph theory\", J. Chem. Phys. 153, 084118 (2020).",
        modules: &["qemicore_stateprep::dmrg"],
    },
    Citation {
        key: "rendell1991",
        reference: "A. P. Rendell, T. J. Lee and A. Komornicki, \"A parallel vectorized implementation of triple excitations in CCSD(T): application to the binding energies of the AlH3, AlH2F, AlHF2 and AlF3 dimers\", Chem. Phys. Lett. 178, 462 (1991).",
        modules: &["qemicore_corr::cc::factorized::triples", "qemicore_corr::cc::triples"],
    },
    Citation {
        key: "rendell1994",
        reference: "A. P. Rendell and T. J. Lee, \"Coupled-cluster theory employing approximate integrals: An approach to avoid the input/output and storage bottlenecks\", J. Chem. Phys. 101, 400 (1994).",
        modules: &["qemicore_corr::cc::factorized::ccsd", "qemicore_corr::cc::factorized::triples", "qemicore_corr::cc::unrestricted::factorized::ccsd", "qemicore_corr::cc::unrestricted::factorized::triples"],
    },
    Citation {
        key: "rfc3339",
        reference: "G. Klyne and C. Newman, \"Date and Time on the Internet: Timestamps\", RFC 3339, IETF (July 2002), https://www.rfc-editor.org/rfc/rfc3339, as read on 2026-10-18.",
        modules: &["qemicore_interop::hardware", "qemicore_interop::hardware_combine"],
    },
    Citation {
        key: "richardson1911",
        reference: "L. F. Richardson, \"The approximate arithmetical solution by finite differences of physical problems involving differential equations, with an application to the stresses in a masonry dam\", Phil. Trans. R. Soc. Lond. A 210, 307 (1911).",
        modules: &["qemicore_gbloch::forces", "qemicore_opt::vibrations::uncertainty", "qemicore_pw::dfpt::quadrupole", "qemicore_resource::materials::convergence", "qemicore_resource::materials::downfolding"],
    },
    Citation {
        key: "rife1974",
        reference: "D. C. Rife and R. R. Boorstyn, \"Single-tone parameter estimation from discrete-time observations\", IEEE Trans. Inf. Theory 20, 591 (1974).",
        modules: &["qemicore_estim::qcels"],
    },
    Citation {
        key: "rigault_metric_symmetry",
        reference: "G. Rigault, Metric tensor and symmetry operations in crystallography, IUCr Teaching Pamphlets. https://www.iucr.org/what-we-do/education/pamphlets/metric-tensor-and-symmetry-operations-in-crystallography",
        modules: &["qemicore_pbc::point_group"],
    },
    Citation {
        key: "riplinger2013ccsd",
        reference: "C. Riplinger and F. Neese, \"An efficient and near linear scaling pair natural orbital based local coupled cluster method\", J. Chem. Phys. 138, 034106 (2013).",
        modules: &["qemicore_corr::cc::pno::domain", "qemicore_corr::cc::pno::extrapolation"],
    },
    Citation {
        key: "riplinger2013triples",
        reference: "C. Riplinger, B. Sandhoefer, A. Hansen and F. Neese, \"Natural triple excitations in local coupled cluster calculations with pair natural orbitals\", J. Chem. Phys. 139, 134101 (2013).",
        modules: &["qemicore_corr::cc::pno::domain"],
    },
    Citation {
        key: "riplinger2016",
        reference: "C. Riplinger, P. Pinski, U. Becker, E. F. Valeev and F. Neese, \"Sparse maps - A systematic infrastructure for reduced-scaling electronic structure methods. II. Linear scaling domain based pair natural orbital coupled cluster theory\", J. Chem. Phys. 144, 024109 (2016).",
        modules: &["qemicore_corr::cc::pno::domain"],
    },
    Citation {
        key: "rissler2006",
        reference: "J. Rissler, R. M. Noack and S. R. White, \"Measuring orbital interaction using quantum information theory\", Chem. Phys. 323, 519 (2006).",
        modules: &["qemicore_stateprep::entropy"],
    },
    Citation {
        key: "rmg_hindered_rotor",
        reference: "RMG-Py documentation, Torsional degrees of freedom, https://reactionmechanismgenerator.github.io/RMG-Py/reference/statmech/hinderedrotor.html (reviewed 2026-10-01).",
        modules: &["qemicore_opt::thermo::rotor"],
    },
    Citation {
        key: "rmg_inertia_comparison",
        reference: "RMG-Py conformer documentation, https://reactionmechanismgenerator.github.io/RMG-Py/reference/statmech/conformer.html ; upstream MIT terms at https://raw.githubusercontent.com/ReactionMechanismGenerator/RMG-Py/main/LICENSE.txt (reviewed 2026-10-01).",
        modules: &["qemicore_opt::thermo::rotor::geometry"],
    },
    Citation {
        key: "rmg_scan_context",
        reference: "RMG-Py torsional degrees of freedom, https://reactionmechanismgenerator.github.io/RMG-Py/reference/statmech/hinderedrotor.html ; MIT terms https://raw.githubusercontent.com/ReactionMechanismGenerator/RMG-Py/main/LICENSE.txt (reviewed 2026-10-01).",
        modules: &["qemicore_opt::thermo::rotor::scan"],
    },
    Citation {
        key: "robledo2025",
        reference: "J. Robledo-Moreno, M. Motta, H. Haas, A. Javadi-Abhari, P. Jurcevic, W. Kirby, S. Martiel, K. Sharma, S. Sharma, T. Shirakawa, I. Sitdikov, R.-Y. Sun, K. J. Sung, M. Takita, M. C. Tran, S. Yunoki and A. Mezzacapo, \"Chemistry beyond the scale of exact diagonalization on a quantum-centric supercomputer\", Science Advances 11, eadu9991 (2025).",
        modules: &["qemicore_estim::sample_diagonalisation"],
    },
    Citation {
        key: "rohlfing2000",
        reference: "M. Rohlfing and S. G. Louie, \"Electron-hole excitations and optical spectra from first principles\", Phys. Rev. B 62, 4927 (2000), doi:10.1103/PhysRevB.62.4927 (bibliographic record checked 2026-10-19; the paper was not read).",
        modules: &["qemicore_wannier::bse"],
    },
    Citation {
        key: "roos1980",
        reference: "B. O. Roos, P. R. Taylor and P. E. M. Siegbahn, \"A complete active space SCF method (CASSCF) using a density matrix formulated super-CI approach\", Chem. Phys. 48, 157 (1980).",
        modules: &["qemicore_corr::casscf"],
    },
    Citation {
        key: "roos1995",
        reference: "B. O. Roos and K. Andersson, \"Multiconfigurational perturbation theory with level shift - the Cr2 potential revisited\", Chem. Phys. Lett. 245, 215 (1995).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "roothaan1951",
        reference: "C. C. J. Roothaan, \"New Developments in Molecular Orbital Theory\", Rev. Mod. Phys. 23, 69 (1951).",
        modules: &["qemicore_dist::df", "qemicore_dist::fock", "qemicore_scf::finite_basis", "qemicore_scf::provider", "qemicore_scf::rhf", "qemicore_scf::rhf::analytic_model", "qemicore_scf::rhf::analytic_model::wide", "qemicore_solv::sum"],
    },
    Citation {
        key: "roothaan1960",
        reference: "C. C. J. Roothaan, \"Self-Consistent Field Theory for Open Shells of Electronic Systems\" (1960).",
        modules: &["qemicore_scf::finite_basis", "qemicore_scf::model", "qemicore_scf::model::extended", "qemicore_scf::model::general", "qemicore_scf::provider", "qemicore_scf::rohf"],
    },
    Citation {
        key: "royo2019",
        reference: "M. Royo and M. Stengel, \"First-principles theory of spatial dispersion: dynamical quadrupoles and flexoelectricity\", Phys. Rev. X 9, 021050 (2019), arXiv:1812.05935.",
        modules: &["qemicore_opt::phonons::reciprocal", "qemicore_pw::dfpt::quadrupole"],
    },
    Citation {
        key: "royo2020",
        reference: "M. Royo, K. R. Hahn and M. Stengel, \"Using high multipolar orders to reconstruct the sound velocity in piezoelectrics from lattice dynamics\", Phys. Rev. Lett. 125, 217602 (2020), arXiv:2004.08875.",
        modules: &["qemicore_opt::phonons::reciprocal"],
    },
    Citation {
        key: "rubin2023",
        reference: "N. C. Rubin, D. W. Berry, F. D. Malone, A. F. White, T. Khattar, A. E. DePrince III, S. Sicolo, M. Kuhn, M. Kaicher, J. Lee and R. Babbush, \"Fault-tolerant quantum simulation of materials using Bloch orbitals\", PRX Quantum 4, 040303 (2023). Read as arXiv:2302.05531v1.",
        modules: &["qemicore_resource::bloch::double_factorization", "qemicore_resource::bloch::single_factorization", "qemicore_resource::bloch::sparse"],
    },
    Citation {
        key: "rupp2012",
        reference: "M. Rupp, A. Tkatchenko, K.-R. Mueller and O. A. von Lilienfeld, \"Fast and Accurate Modeling of Molecular Atomization Energies with Machine Learning\", Phys. Rev. Lett. 108, 058301 (2012).",
        modules: &["qemicore_uq::learned::descriptor"],
    },
    Citation {
        key: "rust_binary64_endpoints",
        reference: "Rust 1.97.1 standard-library f64 sqrt and core f64 next_up/next_down contracts; library/std/src/num/f64.rs and library/core/src/num/f64.rs. Public API reference: https://doc.rust-lang.org/std/primitive.f64.html.",
        modules: &["qemicore_pbc::symmetry::action_groups", "qemicore_pbc::symmetry::candidates", "qemicore_pbc::symmetry::site_candidates"],
    },
    Citation {
        key: "saad1986",
        reference: "Y. Saad and M. H. Schultz, \"GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems\", SIAM J. Sci. Stat. Comput. 7, 856 (1986).",
        modules: &["qemicore_solv::smd"],
    },
    Citation {
        key: "santra2019",
        reference: "G. Santra, N. Sylvetsky and J. M. L. Martin, \"Minimally empirical double-hybrid functionals trained against the GMTKN55 database: revDSD-PBEP86-D4, revDOD-PBE-D4, and DOD-SCAN-D4\", J. Phys. Chem. A 123, 5129 (2019).",
        modules: &["qemicore_dft::dispersion::d3", "qemicore_dft::dispersion::d4", "qemicore_workflow::double_hybrid"],
    },
    Citation {
        key: "sasioglu2011",
        reference: "E. Sasioglu, C. Friedrich and S. Blugel, \"Effective Coulomb interaction in transition metals from constrained random-phase approximation\", Phys. Rev. B 83, 121101(R) (2011).",
        modules: &["qemicore_wannier::crpa", "qemicore_wannier::polarisation"],
    },
    Citation {
        key: "saue_gaussian_nucleus",
        reference: "Trond Saue, Principles and Applications of Relativistic Molecular Calculations (University of Oslo, 1996), section 1.7, equations 1.120-1.125, printed page 37. https://www.diracprogram.org/lib/exe/fetch.php?media=dissertations:trond_saue.pdf",
        modules: &["qemicore_ints::relativistic::x2c"],
    },
    Citation {
        key: "sawaya2020",
        reference: "N. P. D. Sawaya, T. Menke, T. H. Kyaw, S. Johri, A. Aspuru-Guzik, and G. G. Guerreschi, \"Resource-efficient digital quantum simulation of d-level systems for photonic, vibrational, and spin-s Hamiltonians\", npj Quantum Inf. 6, 49 (2020).",
        modules: &["qemicore_opt::anharmonic::bosonic_resource", "qemicore_qir::vibrational"],
    },
    Citation {
        key: "schlegel1995",
        reference: "H. B. Schlegel and M. J. Frisch, \"Transformation between Cartesian and pure spherical harmonic Gaussians\", Int. J. Quantum Chem. 54, 83 (1995).",
        modules: &["qemicore_ints::relativistic::semilocal::general"],
    },
    Citation {
        key: "schollwock2011",
        reference: "U. Schollwock, \"The density-matrix renormalization group in the age of matrix product states\", Ann. Phys. 326, 96 (2011).",
        modules: &["qemicore_sim::mps", "qemicore_stateprep::dmrg"],
    },
    Citation {
        key: "schon2005",
        reference: "C. Schon, E. Solano, F. Verstraete, J. I. Cirac and M. M. Wolf, \"Sequential Generation of Entangled Multiqubit States\", Phys. Rev. Lett. 95, 110503 (2005).",
        modules: &["qemicore_stateprep::mps_prep"],
    },
    Citation {
        key: "scuseria1986",
        reference: "G. E. Scuseria, T. J. Lee and H. F. Schaefer III, \"Accelerating the convergence of the coupled-cluster approach: The use of the DIIS method\", Chem. Phys. Lett. 130, 236 (1986).",
        modules: &["qemicore_corr::cc::ccsd", "qemicore_corr::cc::unrestricted::ccsd"],
    },
    Citation {
        key: "scuseria1988",
        reference: "G. E. Scuseria, C. L. Janssen and H. F. Schaefer III, \"An efficient reformulation of the closed-shell coupled cluster single and double excitation (CCSD) equations\", J. Chem. Phys. 89, 7382 (1988).",
        modules: &["qemicore_corr::cc::ccsd", "qemicore_corr::cc::factorized::ccsd"],
    },
    Citation {
        key: "sdftd3",
        reference: "simple-dftd3 v1.6.0, https://github.com/dftd3/simple-dftd3, commit 6004cfd62ad2a248ad32167392bd08c674da6161 (LGPL-3.0-or-later); dftd4 v4.3.0, https://github.com/dftd4/dftd4, commit d5f891808c2145becdcce742f67ecc7e711067d7.",
        modules: &["qemicore_dft::dispersion::d3"],
    },
    Citation {
        key: "seeger1977",
        reference: "R. Seeger and J. A. Pople, Self-consistent molecular orbital methods. XVIII. Constraints and stability in Hartree-Fock theory, The Journal of Chemical Physics 66, 3045-3050 (1977).",
        modules: &["qemicore_dft::tddft::casida", "qemicore_scf::rhf", "qemicore_scf::uhf", "qemicore_uq::reference_class"],
    },
    Citation {
        key: "seko2024",
        reference: "A. Seko and A. Togo, \"Projector-based efficient estimation of force constants\", Phys. Rev. B 110, 214302 (2024).",
        modules: &["qemicore_opt::phonons::regression"],
    },
    Citation {
        key: "setyawan2010",
        reference: "W. Setyawan and S. Curtarolo, \"High-throughput electronic band structure calculations: Challenges and tools\", Comput. Mater. Sci. 49, 299 (2010).",
        modules: &["qemicore_pw::bands"],
    },
    Citation {
        key: "shafer2008conformal",
        reference: "G. Shafer and V. Vovk, A Tutorial on Conformal Prediction, Journal of Machine Learning Research 9(12), 371-421 (2008), https://www.jmlr.org/papers/v9/shafer08a.html.",
        modules: &["qemicore_resource::materials::pseudopotential", "qemicore_uq::estimator::empirical", "qemicore_uq::learned::exchange"],
    },
    Citation {
        key: "sharma2017",
        reference: "S. Sharma, A. A. Holmes, G. Jeanmairet, A. Alavi and C. J. Umrigar, \"Semistochastic Heat-bath Configuration Interaction method: selected configuration interaction with semistochastic perturbation theory\", arXiv:1610.06660, doi:10.1021/acs.jctc.6b01028.",
        modules: &["qemicore_corr::sci"],
    },
    Citation {
        key: "sharp1964",
        reference: "T. E. Sharp and H. M. Rosenstock, \"Franck-Condon Factors for Polyatomic Molecules\", J. Chem. Phys. 41, 3453 (1964).",
        modules: &["qemicore_opt::anharmonic::duschinsky", "qemicore_workflow::vibronic::analysis"],
    },
    Citation {
        key: "shaw2017",
        reference: "R. A. Shaw and J. G. Hill, \"Prescreening and efficiency in the evaluation of integrals over ab initio effective core potentials\", J. Chem. Phys. 147, 074108 (2017) (entered from memory, unverified).",
        modules: &["qemicore_ints::relativistic::semilocal::general"],
    },
    Citation {
        key: "shee2021",
        reference: "J. Shee, M. Loipersberger, A. Rettig, J. Lee and M. Head-Gordon, \"Regularized second-order Moller-Plesset theory: A more accurate alternative to conventional MP2 for noncovalent interactions and transition metal thermochemistry for the same computational cost\", J. Phys. Chem. Lett. 12 (50), 2021, doi:10.1021/acs.jpclett.1c03468.",
        modules: &["qemicore_corr::mp2", "qemicore_gbloch::mp2"],
    },
    Citation {
        key: "shen2025",
        reference: "Y. Shen, D. Camps, A. Szasz, S. Darbha, K. Klymko, D. B. Williams-Young, N. M. Tubman and R. Van Beeumen, \"Estimating Eigenenergies from Quantum Dynamics: A Unified Noise-Resilient Measurement-Driven Approach\", Quantum 9, 1836 (2025).",
        modules: &["qemicore_estim::odmd"],
    },
    Citation {
        key: "shende2006",
        reference: "V. V. Shende, S. S. Bullock and I. L. Markov, \"Synthesis of quantum-logic circuits\", IEEE Trans. Comput.-Aided Des. Integr. Circuits Syst. 25, 1000 (2006).",
        modules: &["qemicore_qir::state_prep"],
    },
    Citation {
        key: "sheng2022",
        reference: "N. Sheng, C. Vorwerk, M. Govoni and G. Galli, Green's Function Formulation of Quantum Defect Embedding Theory, Journal of Chemical Theory and Computation 18 (2022).",
        modules: &["qemicore_embed::qdet", "qemicore_embed::qdet_pw"],
    },
    Citation {
        key: "shiozaki2011",
        reference: "T. Shiozaki, W. Gyorffy, P. Celani and H.-J. Werner, \"Communication: Extended multi-state complete active space second-order perturbation theory: Energy and nuclear gradients\", J. Chem. Phys. 135, 081106 (2011).",
        modules: &["qemicore_corr::mrpt::caspt2"],
    },
    Citation {
        key: "shirley1996",
        reference: "E. L. Shirley, \"Optimal basis sets for detailed Brillouin-zone integrations\", Phys. Rev. B 54, 16464 (1996).",
        modules: &["qemicore_pw::twoscale"],
    },
    Citation {
        key: "shulumba2017",
        reference: "N. Shulumba, O. Hellman and A. J. Minnich, \"Lattice thermal conductivity of polyethylene molecular crystals from first-principles including nuclear quantum effects\", Phys. Rev. Lett. 119, 185901 (2017).",
        modules: &["qemicore_opt::phonons::tdep"],
    },
    Citation {
        key: "siegbahn1981",
        reference: "P. E. M. Siegbahn, J. Almlof, A. Heiberg and B. O. Roos, \"The complete active space SCF (CASSCF) method in a Newton-Raphson formulation with application to the HNO molecule\", J. Chem. Phys. 74, 2384 (1981).",
        modules: &["qemicore_corr::casscf", "qemicore_corr::casscf::factorized"],
    },
    Citation {
        key: "sigma4pyscf",
        reference: "E. Trushin and co-workers, sigma4pyscf, https://github.com/EgorTrushin/sigma4pyscf (branch main, retrieved 2026-11-17, MIT): sigma/json/params.json (SHA-256 943c54a54fc01656346ebfba7ecddeec60e9781dc8b927693a41c716a69d594c) and sigma/sigma.py (read, not copied, not run).",
        modules: &["qemicore_corr::rpa"],
    },
    Citation {
        key: "sim2018",
        reference: "E. Sim, S. Song and K. Burke, \"Quantifying Density Errors in DFT\", J. Phys. Chem. Lett. 9, 6385 (2018).",
        modules: &["qemicore_dft::density_corrected", "qemicore_workflow::density_corrected"],
    },
    Citation {
        key: "simoncelli2019",
        reference: "M. Simoncelli, N. Marzari and F. Mauri, \"Unified theory of thermal transport in crystals and glasses\", Nat. Phys. 15, 809 (2019).",
        modules: &["qemicore_opt::phonons::conductivity"],
    },
    Citation {
        key: "slater1964",
        reference: "J. C. Slater, \"Atomic Radii in Crystals\" (1964).",
        modules: &["qemicore_dft::contribution"],
    },
    Citation {
        key: "slattery2023quotr",
        reference: "S. A. Slattery, K. A. Surjuse, C. C. Peterson, D. A. Penchoff and E. F. Valeev, \"Economical Quasi-Newton Unitary Optimization of Electronic Orbitals\", arXiv:2307.00560v2 (2023).",
        modules: &["qemicore_scf::uhf"],
    },
    Citation {
        key: "sleijpen1996",
        reference: "G. L. G. Sleijpen and H. A. van der Vorst, \"A Jacobi-Davidson iteration method for linear eigenvalue problems\", SIAM J. Matrix Anal. Appl. 17, 401 (1996), doi:10.1137/S0895479894270427.",
        modules: &["qemicore_opt::hessian::davidson"],
    },
    Citation {
        key: "souza2001",
        reference: "I. Souza, N. Marzari and D. Vanderbilt, \"Maximally localized Wannier functions for entangled energy bands\", Phys. Rev. B 65, 035109 (2001).",
        modules: &["qemicore_interop::materials::wannier90::amn", "qemicore_wannier::disentangle", "qemicore_wannier::model"],
    },
    Citation {
        key: "spencer2008",
        reference: "J. Spencer and A. Alavi, \"Efficient calculation of the exact exchange energy in periodic systems using a truncated Coulomb potential\", Phys. Rev. B 77, 193110 (2008).",
        modules: &["qemicore_pw::exchange", "qemicore_pw::stress", "qemicore_wannier::gw"],
    },
    Citation {
        key: "spglib_pinned_hall_table",
        reference: "Spglib v2.7.0, commit 12355c77fb7c505a55f52cae36341d73b781a065, src/spg_database.c: ordinary spacegroup_types, symmetry_operations, symmetry_operation_index and spgdb_decode_symmetry. https://raw.githubusercontent.com/spglib/spglib/12355c77fb7c505a55f52cae36341d73b781a065/src/spg_database.c",
        modules: &["qemicore_pbc::hall"],
    },
    Citation {
        key: "stair2020",
        reference: "N. H. Stair, R. Huang and F. A. Evangelista, \"A multireference quantum Krylov algorithm for strongly correlated electrons\", J. Chem. Theory Comput. 16, 2236 (2020).",
        modules: &["qemicore_estim::krylov", "qemicore_estim::krylov_solver"],
    },
    Citation {
        key: "stanton1991",
        reference: "J. F. Stanton, J. Gauss, J. D. Watts and R. J. Bartlett, \"A direct product decomposition approach for symmetry exploitation in many-body methods. I. Energy calculations\", J. Chem. Phys. 94, 4334 (1991).",
        modules: &["qemicore_corr::cc::ccsd", "qemicore_corr::cc::unrestricted::ccsd", "qemicore_corr::cc::unrestricted::factorized::ccsd"],
    },
    Citation {
        key: "stanton1993",
        reference: "J. F. Stanton and R. J. Bartlett, \"The equation of motion coupled-cluster method. A systematic biorthogonal approach to molecular excitation energies, transition probabilities, and excited state properties\", J. Chem. Phys. 98, 7029 (1993).",
        modules: &["qemicore_corr::cc::eom", "qemicore_corr::cc::eom::factorized"],
    },
    Citation {
        key: "steele2014",
        reference: "G. L. Steele Jr., D. Lea and C. H. Flood, \"Fast splittable pseudorandom number generators\", Proceedings of the 2014 ACM International Conference on Object Oriented Programming Systems Languages and Applications (OOPSLA '14), 2014.",
        modules: &["qemicore_opt::md", "qemicore_sim::frame", "qemicore_sim::logical", "qemicore_sim::mps", "qemicore_sim::stabilizer", "qemicore_sim::statevector"],
    },
    Citation {
        key: "stephens1994",
        reference: "P. J. Stephens, F. J. Devlin, C. F. Chabalowski and M. J. Frisch, \"Ab initio calculation of vibrational absorption and circular dichroism spectra using density functional force fields\", J. Phys. Chem. 98, 11623 (1994).",
        modules: &["qemicore_dft::functional::b3lyp", "qemicore_dft::functional::mixture", "qemicore_interop::chem::translate"],
    },
    Citation {
        key: "stone2014_moments",
        reference: "N. J. Stone, \"Table of Nuclear Magnetic Dipole and Electric Quadrupole Moments\", IAEA INDC(NDS)-0658 (2014), as tabulated in the EasySpin nuclear isotope database distributed with PySCF 2.13 (pyscf/data/nuclear_g_factor.dat).",
        modules: &["qemicore_props::hyperfine"],
    },
    Citation {
        key: "stratmann1996",
        reference: "R. E. Stratmann, G. E. Scuseria and M. J. Frisch, \"Achieving linear scaling in exchange-correlation density functional quadratures\", Chem. Phys. Lett. 257, 213 (1996).",
        modules: &["qemicore_gbloch::grid"],
    },
    Citation {
        key: "stratmann1998",
        reference: "R. E. Stratmann, G. E. Scuseria and M. J. Frisch, An efficient implementation of time-dependent density-functional theory for the calculation of excitation energies of large molecules, The Journal of Chemical Physics 109, 8218-8224 (1998).",
        modules: &["qemicore_dft::tddft::casida"],
    },
    Citation {
        key: "su2021",
        reference: "Y. Su, D. W. Berry, N. Wiebe, N. Rubin and R. Babbush, \"Fault-tolerant quantum simulation of chemistry in first quantization\", PRX Quantum 2, 040332 (2021). Read as arXiv:2105.12767v3.",
        modules: &["qemicore_resource::first_quantized", "qemicore_resource::first_quantized::pseudopotential"],
    },
    Citation {
        key: "sun2011",
        reference: "J. Sun, M. Marsman, G. I. Csonka, A. Ruzsinszky, P. Hao, Y.-S. Kim, G. Kresse and J. P. Perdew, \"Self-consistent meta-generalized gradient approximation within the projector-augmented-wave method\", Phys. Rev. B 84, 035117 (2011).",
        modules: &["qemicore_pw::hamiltonian", "qemicore_pw::scf", "qemicore_pw::stress"],
    },
    Citation {
        key: "sun2014",
        reference: "Q. Sun and G. K.-L. Chan, Journal of Chemical Theory and Computation 10, 3784 (2014).",
        modules: &["qemicore_embed::fragment"],
    },
    Citation {
        key: "sun2015",
        reference: "J. Sun, A. Ruzsinszky and J. P. Perdew, \"Strongly Constrained and Appropriately Normed Semilocal Density Functional\", Phys. Rev. Lett. 115, 036402 (2015).",
        modules: &["qemicore_dft::functional::r2scan", "qemicore_dft::functional::scan", "qemicore_pw::scf"],
    },
    Citation {
        key: "sun2017",
        reference: "Q. Sun, T. C. Berkelbach, J. D. McClain and G. K.-L. Chan, \"Gaussian and plane-wave mixed density fitting for periodic systems\", J. Chem. Phys. 147, 164119 (2017).",
        modules: &["qemicore_embed::periodic_sie", "qemicore_gbloch::fitting", "qemicore_gbloch::mp2", "qemicore_gbloch::rhf", "qemicore_gbloch::uhf"],
    },
    Citation {
        key: "sun2018",
        reference: "Q. Sun et al., \"PySCF: the Python-based simulations of chemistry framework\", WIREs Comput. Mol. Sci. 8, e1340 (2018).",
        modules: &["qemicore_interop::chem::pyscf_input", "qemicore_interop::chem::translate", "qemicore_props::gtensor", "qemicore_props::hyperfine", "qemicore_props::nmr"],
    },
    Citation {
        key: "sundararaman2013",
        reference: "R. Sundararaman and T. A. Arias, \"Regularization of the Coulomb singularity in exact exchange by Wigner-Seitz truncated interactions\", Phys. Rev. B 87, 165122 (2013).",
        modules: &["qemicore_gbloch::rhf"],
    },
    Citation {
        key: "sundararaman2015",
        reference: "R. Sundararaman and W. A. Goddard III, \"The charge-asymmetric nonlocally determined local-electric (CANDLE) solvation model\", J. Chem. Phys. 142, 064107 (2015); arXiv:1410.2922.",
        modules: &["qemicore_pw::solvation"],
    },
    Citation {
        key: "sung2026",
        reference: "K. J. Sung, I. Choi, M. Amico, B. Andrews, E. Ayantuna, Y. Kawashima, W.-H. Lin, D. Omanovic, S. Piccinelli, J. Robledo Moreno, A. A. Saki, J. Shee, S. Shin, M. C. Tran, K. Ueda, H. Zhang and M. Motta, \"ffsim: Faster simulation of fermionic quantum circuits\", arXiv:2605.03123 (2026).",
        modules: &["qemicore_estim::sector"],
    },
    Citation {
        key: "suzuki1991",
        reference: "M. Suzuki, \"General theory of fractal path integrals with applications to many-body theories and statistical physics\", J. Math. Phys. 32, 400 (1991).",
        modules: &["qemicore_qir::trotter", "qemicore_resource::trotter_check"],
    },
    Citation {
        key: "swope1982",
        reference: "W. C. Swope, H. C. Andersen, P. H. Berens and K. R. Wilson, J. Chem. Phys. 76, 637 (1982).",
        modules: &["qemicore_opt::md", "qemicore_opt::md::infrared"],
    },
    Citation {
        key: "szabo1996",
        reference: "A. Szabo and N. S. Ostlund, \"Modern Quantum Chemistry: Introduction to Advanced Electronic Structure Theory\" (Dover, 1996).",
        modules: &["qemicore_corr::active::operators", "qemicore_dft::x2c", "qemicore_dft::x2c::gradient", "qemicore_estim::subspace_expansion", "qemicore_interop::fchk", "qemicore_interop::fcidump", "qemicore_ints::backend::native::s_only", "qemicore_resource::budget::active_subspace::gaussian", "qemicore_scf::finite_basis", "qemicore_scf::rhf", "qemicore_scf::rohf", "qemicore_scf::uhf", "qemicore_scf::x2c", "qemicore_scf::x2c::ks"],
    },
    Citation {
        key: "takahasi1974",
        reference: "H. Takahasi and M. Mori, \"Double exponential formulas for numerical integration\", Publ. Res. Inst. Math. Sci. Kyoto Univ. 9, 721-741 (1974).",
        modules: &["qemicore_pbc::ewald"],
    },
    Citation {
        key: "talezer1984",
        reference: "H. Tal-Ezer and R. Kosloff, \"An accurate and efficient scheme for propagating the time dependent Schroedinger equation\", Journal of Chemical Physics 81, 3967 (1984).",
        modules: &["qemicore_estim::sector"],
    },
    Citation {
        key: "taube2005",
        reference: "A. G. Taube and R. J. Bartlett, \"Frozen natural orbitals: systematic basis set truncation for coupled-cluster theory\", Collect. Czech. Chem. Commun. 70, 837 (2005).",
        modules: &["qemicore_corr::cc::frozen_natural"],
    },
    Citation {
        key: "taube2008",
        reference: "A. G. Taube and R. J. Bartlett, \"Frozen natural orbital coupled-cluster theory: Forces and application to decomposition of nitroethane\", J. Chem. Phys. 128, 164101 (2008).",
        modules: &["qemicore_corr::cc::frozen_natural"],
    },
    Citation {
        key: "tenno2004",
        reference: "S. Ten-no, \"Initiation of explicitly correlated Slater-type geminal theory\", Chem. Phys. Lett. 398, 56-61 (2004), doi:10.1016/j.cplett.2004.09.041 (bibliographic record read 2026-10-18; the paper itself was not read).",
        modules: &["qemicore_corr::mp2_f12", "qemicore_ints::f12"],
    },
    Citation {
        key: "teschl_minmax_rotor",
        reference: "G. Teschl, Mathematical Methods in Quantum Mechanics (2009 online edition), section 4.3, theorem 4.10 and corollary 4.11, https://www.mat.univie.ac.at/~gerald/ftp/book-schroe/schroe.pdf (reviewed 2026-10-01).",
        modules: &["qemicore_opt::thermo::rotor::refinement"],
    },
    Citation {
        key: "teter1989",
        reference: "M. P. Teter, M. C. Payne and D. C. Allan, \"Solution of Schroedinger's equation for large systems\", Phys. Rev. B 40, 12255 (1989).",
        modules: &["qemicore_pw::davidson"],
    },
    Citation {
        key: "tew2005",
        reference: "D. P. Tew and W. Klopper, \"New correlation factors for explicitly correlated electronic wave functions\", J. Chem. Phys. 123, 074101 (2005), doi:10.1063/1.1999632 (bibliographic record read 2026-10-18 at the University of Bristol research portal; the paper itself was not read).",
        modules: &["qemicore_ints::f12"],
    },
    Citation {
        key: "thc_coefficient_triangle",
        reference: "Qemicore original fixed-operator THC coefficient derivation (2026-10-03), using centered occupations in Lee et al. Eqs. (14)-(21), the native alias sampler, and triangle/Weyl inequalities.",
        modules: &["qemicore_resource::encoding::thc"],
    },
    Citation {
        key: "thc_rotation_triangle",
        reference: "Qemicore original THC coefficient-plus-orbital composition (2026-10-03), using the existing native Givens projector bound and triangle/product-norm inequalities; individual controlled orbitals are the setting of Lee et al. sections II.4 and III.3.",
        modules: &["qemicore_resource::encoding::thc"],
    },
    Citation {
        key: "thomas2013",
        reference: "M. Thomas, M. Brehm, R. Fligg, P. Vohringer and B. Kirchner, \"Computing vibrational spectra from ab initio molecular dynamics\", Phys. Chem. Chem. Phys. 15, 6608 (2013), doi:10.1039/C3CP44302G.",
        modules: &["qemicore_opt::md::infrared"],
    },
    Citation {
        key: "thouless1960",
        reference: "D. J. Thouless, Stability conditions and nuclear rotations in the Hartree-Fock theory, Nuclear Physics 21, 225-232 (1960).",
        modules: &["qemicore_dft::tddft::casida", "qemicore_estim::sector"],
    },
    Citation {
        key: "tiesinga2021",
        reference: "E. Tiesinga, P. J. Mohr, D. B. Newell and B. N. Taylor, \"CODATA recommended values of the fundamental physical constants: 2018\", Rev. Mod. Phys. 93, 025010 (2021).",
        modules: &["qemicore_interop::chem::gaussian_input", "qemicore_interop::chem::gaussian_log", "qemicore_interop::chem::orca_input", "qemicore_interop::chem::orca_log", "qemicore_interop::chem::pyscf_input"],
    },
    Citation {
        key: "togo2015",
        reference: "A. Togo and I. Tanaka, \"First principles phonon calculations in materials science\", Scr. Mater. 108, 1 (2015).",
        modules: &["qemicore_opt::phonons", "qemicore_opt::phonons::qha", "qemicore_opt::phonons::regression", "qemicore_opt::phonons::symmetric"],
    },
    Citation {
        key: "togo2015lifetimes",
        reference: "A. Togo, L. Chaput and I. Tanaka, \"Distributions of phonon lifetimes in Brillouin zones\", Phys. Rev. B 91, 094306 (2015).",
        modules: &["qemicore_opt::phonons::conductivity"],
    },
    Citation {
        key: "towler1996",
        reference: "M. D. Towler, A. Zupan and M. Causa, \"Density functional theory in periodic systems using local Gaussian basis sets\", Comput. Phys. Commun. 98, 181 (1996).",
        modules: &["qemicore_gbloch::grid", "qemicore_gbloch::rks", "qemicore_gbloch::uks", "qemicore_gbloch::xc"],
    },
    Citation {
        key: "tran2023",
        reference: "H. K. Tran and T. C. Berkelbach, \"Vibrational heat-bath configuration interaction with semistochastic perturbation theory using harmonic oscillator or VSCF modals\", J. Chem. Phys. 159, 194101 (2023), doi:10.1063/5.0172702.",
        modules: &["qemicore_opt::anharmonic::ensemble", "qemicore_opt::anharmonic::selected_vci"],
    },
    Citation {
        key: "trotter1959",
        reference: "H. F. Trotter, \"On the product of semi-groups of operators\", Proc. Amer. Math. Soc. 10, 545 (1959).",
        modules: &["qemicore_qir::trotter"],
    },
    Citation {
        key: "trushin2021",
        reference: "E. Trushin, A. Thierbach and A. Goerling, \"Toward chemical accuracy at low computational cost: Density-functional theory with sigma-functionals for the correlation energy\", J. Chem. Phys. 154, 014104 (2021), doi:10.1063/5.0026849 (record as listed by the sigma4pyscf README; the paper was not read).",
        modules: &["qemicore_corr::rpa"],
    },
    Citation {
        key: "tu2014",
        reference: "J. H. Tu, C. W. Rowley, D. M. Luchtenburg, S. L. Brunton and J. N. Kutz, \"On dynamic mode decomposition: Theory and applications\", J. Comput. Dyn. 1, 391 (2014).",
        modules: &["qemicore_estim::odmd"],
    },
    Citation {
        key: "vahtras1993",
        reference: "O. Vahtras, J. Almlöf and M. W. Feyereisen, \"Integral approximations for LCAO-SCF calculations\", Chem. Phys. Lett. 213, 514 (1993).",
        modules: &["qemicore_corr::casscf::factorized", "qemicore_corr::cc::factorized::ccsd", "qemicore_corr::cc::unrestricted::factorized::ccsd", "qemicore_corr::mrpt::factorized", "qemicore_corr::sci::factorized", "qemicore_dist::df", "qemicore_ints::df", "qemicore_ints::rij"],
    },
    Citation {
        key: "vansetten2013",
        reference: "M. J. van Setten, F. Weigend and F. Evers, \"The GW-Method for Quantum Chemistry Applications: Theory and Implementation\", J. Chem. Theory Comput. 9, 232 (2013), doi:10.1021/ct300648t (bibliographic record checked 2026-10-18; the paper was not read).",
        modules: &["qemicore_corr::gw", "qemicore_embed::qdet", "qemicore_embed::qdet_pw"],
    },
    Citation {
        key: "vansetten2018",
        reference: "M. J. van Setten, M. Giantomassi, E. Bousquet, M. J. Verstraete, D. R. Hamann, X. Gonze and G.-M. Rignanese, \"The PseudoDojo: Training and grading a 85 element optimized norm-conserving pseudopotential table\", Comput. Phys. Commun. 226, 39 (2018).",
        modules: &["qemicore_pw::hamiltonian", "qemicore_pw::noncollinear", "qemicore_pw::scf", "qemicore_resource::materials::pseudopotential"],
    },
    Citation {
        key: "vasp_kpoints",
        reference: "VASP Wiki, KPOINTS, regular k-point mesh conventions. https://vasp.at/wiki/KPOINTS .",
        modules: &["qemicore_pbc::kpoints"],
    },
    Citation {
        key: "vaspwiki_chgcar",
        reference: "The VASP Manual (wiki), https://vasp.at/wiki/, pages CHGCAR (sections Format and Magnetic calculations), POSCAR (Full format specification), PARCHG, CHG, TAUCAR, POT and LMAXMIX, as read on 2026-10-14: program documentation, not a paper.",
        modules: &["qemicore_interop::materials::chgcar"],
    },
    Citation {
        key: "vaspwiki_outcar",
        reference: "The VASP Manual (wiki), https://vasp.at/wiki/, pages OUTCAR, NWRITE, ISIF, PSTRESS, EFOR, VCAIMAGES, Energy cutoff and FFT meshes, Volume relaxation, Molecular-dynamics calculations, Thermodynamic integration between a machine-learned force field and a density functional, and the tutorials O atom, Cd Si relaxation, Cd Si volume relaxation and Ni 100 surface relaxation, as read on 2026-10-14: program documentation, not a paper.",
        modules: &["qemicore_interop::materials::outcar"],
    },
    Citation {
        key: "vaspwiki_vasprun",
        reference: "The VASP Wiki, https://vasp.at/wiki/, wikitext of the pages \"vasprun.xml\", \"LORBIT\", \"ISPIN\", \"NBANDS\", \"NELECT\", \"LSORBIT\" and \"Fcc Si DOS\" as served on 2026-10-14: program documentation, not a paper.",
        modules: &["qemicore_interop::materials::vasprun"],
    },
    Citation {
        key: "verteletskyi2020",
        reference: "V. Verteletskyi, T.-C. Yen and A. F. Izmaylov, \"Measurement optimization in the variational quantum eigensolver using a minimum clique cover\", J. Chem. Phys. 152, 124114 (2020).",
        modules: &["qemicore_estim::grouping"],
    },
    Citation {
        key: "vidal2003",
        reference: "G. Vidal, \"Efficient classical simulation of slightly entangled quantum computations\", Phys. Rev. Lett. 91, 147902 (2003).",
        modules: &["qemicore_sim::mps"],
    },
    Citation {
        key: "vidberg1977",
        reference: "H. J. Vidberg and J. W. Serene, \"Solving the Eliashberg equations by means of N-point Pade approximants\", J. Low Temp. Phys. 29, 179 (1977), doi:10.1007/BF00655090 (bibliographic record checked 2026-10-18; the paper was not read).",
        modules: &["qemicore_corr::gw", "qemicore_wannier::gw"],
    },
    Citation {
        key: "vonbarth1972",
        reference: "U. von Barth and L. Hedin, \"A local exchange-correlation potential for the spin polarized case: I\", J. Phys. C: Solid State Phys. 5, 1629 (1972).",
        modules: &["qemicore_gbloch::uks", "qemicore_pw::noncollinear"],
    },
    Citation {
        key: "vonburg2021",
        reference: "V. von Burg, G. H. Low, T. Häner, D. S. Steiger, M. Reiher, M. Roetteler and M. Troyer, \"Quantum computing enhanced computational catalysis\", Phys. Rev. Research 3, 033055 (2021).",
        modules: &["qemicore_resource::encoding"],
    },
    Citation {
        key: "vosko1980",
        reference: "S. H. Vosko, L. Wilk and M. Nusair, \"Accurate spin-dependent electron liquid correlation energies for local spin density calculations: a critical analysis\", Can. J. Phys. 58, 1200 (1980).",
        modules: &["qemicore_interop::chem::translate"],
    },
    Citation {
        key: "vovk2005algorithmic",
        reference: "V. Vovk, A. Gammerman and G. Shafer, Algorithmic Learning in a Random World, Springer, New York (2005).",
        modules: &["qemicore_uq::learned::exchange"],
    },
    Citation {
        key: "vwn1980",
        reference: "S. H. Vosko, L. Wilk and M. Nusair, \"Accurate spin-dependent electron liquid correlation energies for local spin density calculations: a critical analysis\" (1980).",
        modules: &["qemicore_dft::functional::b3lyp", "qemicore_dft::functional::lda"],
    },
    Citation {
        key: "vydrov2010",
        reference: "O. A. Vydrov and T. Van Voorhis, \"Nonlocal van der Waals density functional: The simpler the better\", J. Chem. Phys. 133, 244103 (2010); read as arXiv:1009.1421v2.",
        modules: &["qemicore_dft::functional::b97m_v", "qemicore_dft::functional::wb97m_v", "qemicore_dft::functional::wb97x_v", "qemicore_dft::nonlocal", "qemicore_dft::nonlocal_xc", "qemicore_dft::range_separated"],
    },
    Citation {
        key: "vydrov2010polarizability",
        reference: "O. A. Vydrov and T. Van Voorhis, \"Dispersion interactions from a local polarizability model\", Phys. Rev. A 81, 062708 (2010); read as arXiv:1004.4850v2.",
        modules: &["qemicore_dft::nonlocal"],
    },
    Citation {
        key: "w90guide_amn",
        reference: "Wannier90 User Guide, Markdown sources in the repository wannier-developers/wannier90, branch develop, tree 86e487dfb580a66389eed1f3100568411b38bfdb: docs/docs/user_guide/wannier90/postproc.md, section `seedname.amn` file. Read 2026-10-14.",
        modules: &["qemicore_interop::materials::wannier90::amn"],
    },
    Citation {
        key: "w90guide_eig",
        reference: "Wannier90 User Guide, Markdown sources in the repository wannier-developers/wannier90, branch develop, tree 86e487dfb580a66389eed1f3100568411b38bfdb: docs/docs/user_guide/wannier90/postproc.md, section `seedname.eig` file. Read 2026-10-14.",
        modules: &["qemicore_interop::materials::wannier90::eig"],
    },
    Citation {
        key: "w90guide_hr",
        reference: "Wannier90 User Guide, Markdown sources in the repository wannier-developers/wannier90, branch develop, tree 86e487dfb580a66389eed1f3100568411b38bfdb: docs/docs/user_guide/wannier90/files.md, section `seedname_hr.dat` and Units. Read 2026-10-14.",
        modules: &["qemicore_interop::materials::wannier90::hr"],
    },
    Citation {
        key: "w90guide_mmn",
        reference: "Wannier90 User Guide, Markdown sources in the repository wannier-developers/wannier90, branch develop, tree 86e487dfb580a66389eed1f3100568411b38bfdb: docs/docs/user_guide/wannier90/postproc.md, section `seedname.mmn` file and `nnkpts` block. Read 2026-10-14.",
        modules: &["qemicore_interop::materials::wannier90::mmn"],
    },
    Citation {
        key: "w90guide_win",
        reference: "Wannier90 User Guide, Markdown sources in the repository wannier-developers/wannier90, branch develop, tree 86e487dfb580a66389eed1f3100568411b38bfdb: docs/docs/user_guide/wannier90/parameters.md, section `seedname.win` File, System (num_wann, num_bands, Cell Lattice Vectors, Ionic Positions, mp_grid, K-points) and Projection; files.md, section Units. Read 2026-10-14.",
        modules: &["qemicore_interop::materials::wannier90::win"],
    },
    Citation {
        key: "wang2023",
        reference: "G. Wang, D. S. Franca, R. Zhang, S. Zhu and P. D. Johnson, \"Quantum algorithm for ground state energy estimation using circuit depth with exponentially improved dependence on precision\", Quantum 7, 1167 (2023).",
        modules: &["qemicore_estim::gaussian_filter"],
    },
    Citation {
        key: "wang2025o1numhess",
        reference: "B. Wang, S. Luo, Z. Wang and W. Liu, \"O1NumHess: a fast and accurate seminumerical Hessian algorithm using only O(1) gradients\", arXiv:2508.07544 (2025), preprint.",
        modules: &["qemicore_opt::hessian::o1numhess"],
    },
    Citation {
        key: "warshel1976",
        reference: "A. Warshel and M. Levitt, \"Theoretical studies of enzymic reactions: Dielectric, electrostatic and steric stabilization of the carbonium ion in the reaction of lysozyme\", J. Mol. Biol. 103, 227 (1976).",
        modules: &["qemicore_solv::embedding"],
    },
    Citation {
        key: "watson1968",
        reference: "J. K. G. Watson, \"Simplification of the molecular vibration-rotation hamiltonian\", Mol. Phys. 15, 479 (1968).",
        modules: &["qemicore_opt::anharmonic::bosonic_resource", "qemicore_opt::anharmonic::vci", "qemicore_opt::anharmonic::vscf"],
    },
    Citation {
        key: "watts1993",
        reference: "J. D. Watts, J. Gauss and R. J. Bartlett, \"Coupled-cluster methods with noniterative triple excitations for restricted open-shell Hartree-Fock and other general single determinant reference functions. Energies and analytical gradients\", J. Chem. Phys. 98, 8718 (1993).",
        modules: &["qemicore_corr::cc::triples", "qemicore_corr::cc::unrestricted::factorized::triples", "qemicore_corr::cc::unrestricted::triples"],
    },
    Citation {
        key: "wecker2015",
        reference: "D. Wecker, M. B. Hastings and M. Troyer, \"Progress towards practical quantum variational algorithms\", Phys. Rev. A 92, 042303 (2015).",
        modules: &["qemicore_estim::pauli_estimation"],
    },
    Citation {
        key: "wehling2011",
        reference: "T. O. Wehling, E. Sasioglu, C. Friedrich, A. I. Lichtenstein, M. I. Katsnelson and S. Blugel, \"Strength of effective Coulomb interactions in graphene and graphite\", Phys. Rev. Lett. 106, 236805 (2011), doi:10.1103/PhysRevLett.106.236805.",
        modules: &["qemicore_wannier::crpa"],
    },
    Citation {
        key: "weigend2002",
        reference: "F. Weigend, A. Köhn and C. Hättig, \"Efficient use of the correlation consistent basis sets in resolution of the identity MP2 calculations\", J. Chem. Phys. 116, 3175 (2002).",
        modules: &["qemicore_corr::casscf::factorized", "qemicore_corr::cc::factorized::ccsd", "qemicore_corr::cc::factorized::triples", "qemicore_corr::cc::unrestricted::factorized::ccsd", "qemicore_corr::cc::unrestricted::factorized::triples", "qemicore_corr::mp2", "qemicore_corr::mp2_f12", "qemicore_corr::mrpt::factorized", "qemicore_gbloch::mp2", "qemicore_ints::df"],
    },
    Citation {
        key: "weigend2008",
        reference: "F. Weigend, J. Comput. Chem. 29, 167-175 (2008), doi:10.1002/jcc.20702. Cited as recorded with the vendored def2-universal-JKFIT data in data/basis/def2-universal-jkfit.qbas and data/basis/manifest.toml.",
        modules: &["qemicore_dist::df", "qemicore_ints::df", "qemicore_ints::rij"],
    },
    Citation {
        key: "werner1981",
        reference: "H.-J. Werner and W. Meyer, \"A quadratically convergent MCSCF method for the simultaneous optimization of several states\", J. Chem. Phys. 74, 5794 (1981).",
        modules: &["qemicore_corr::casscf"],
    },
    Citation {
        key: "werner2003",
        reference: "H.-J. Werner, F. R. Manby and P. J. Knowles, \"Fast linear scaling second-order Moller-Plesset perturbation theory (MP2) using local and density fitting approximations\", J. Chem. Phys. 118, 8149 (2003).",
        modules: &["qemicore_corr::cc::pno::domain"],
    },
    Citation {
        key: "white1992",
        reference: "S. R. White, \"Density matrix formulation for quantum renormalization groups\", Phys. Rev. Lett. 69, 2863 (1992).",
        modules: &["qemicore_stateprep::dmrg"],
    },
    Citation {
        key: "white1994",
        reference: "J. A. White and D. M. Bird, \"Implementation of gradient-corrected exchange-correlation potentials in Car-Parrinello total-energy calculations\", Phys. Rev. B 50, 4954 (1994).",
        modules: &["qemicore_pw::scf", "qemicore_pw::stress"],
    },
    Citation {
        key: "white1999",
        reference: "S. R. White and R. L. Martin, \"Ab initio quantum chemistry using the density matrix renormalization group\", J. Chem. Phys. 110, 4127 (1999).",
        modules: &["qemicore_stateprep::dmrg"],
    },
    Citation {
        key: "whitten1973",
        reference: "J. L. Whitten, \"Coulombic potential energy integrals and approximations\", J. Chem. Phys. 58, 4496 (1973).",
        modules: &["qemicore_ints::df"],
    },
    Citation {
        key: "wigner_1932",
        reference: "E. Wigner, Ueber das Ueberschreiten von Potentialschwellen bei chemischen Reaktionen, Z. Phys. Chem. B 19, 203 (1932).",
        modules: &["qemicore_opt::answers::transmission", "qemicore_opt::answers::tunnelling"],
    },
    Citation {
        key: "wilson1955",
        reference: "E. B. Wilson, J. C. Decius and P. C. Cross, \"Molecular Vibrations: The Theory of Infrared and Raman Vibrational Spectra\", McGraw-Hill (1955).",
        modules: &["qemicore_opt::vibrations", "qemicore_opt::vibrations::uncertainty"],
    },
    Citation {
        key: "winget1999mnsddb",
        reference: "P. Winget, D. M. Dolney, D. J. Giesen, C. J. Cramer and D. G. Truhlar, \"Minnesota Solvent Descriptor Database\", University of Minnesota, version date July 9, 1999, updated June 6, 2010, May 22, 2021 (DMSO) and January 6, 2026 (water), https://comp.chem.umn.edu/solvation/mnsddb.pdf.",
        modules: &["qemicore_solv::smd"],
    },
    Citation {
        key: "wiser1963",
        reference: "N. Wiser, \"Dielectric constant with local field effects included\", Phys. Rev. 129, 62 (1963).",
        modules: &["qemicore_embed::qdet_pw", "qemicore_wannier::bse", "qemicore_wannier::crpa", "qemicore_wannier::frequency", "qemicore_wannier::gw", "qemicore_wannier::head", "qemicore_wannier::polarisation", "qemicore_wannier::spectral"],
    },
    Citation {
        key: "wouters2016",
        reference: "S. Wouters, C. A. Jiménez-Hoyos, Q. Sun and G. K.-L. Chan, A Practical Guide to Density Matrix Embedding Theory in Quantum Chemistry, Journal of Chemical Theory and Computation 12, 2706-2719 (2016).",
        modules: &["qemicore_embed::dmet", "qemicore_embed::periodic_dmet", "qemicore_embed::sc_dmet", "qemicore_embed::udmet"],
    },
    Citation {
        key: "wyckoff_reference_data",
        reference: "Spglib v2.7.0, commit 12355c77fb7c505a55f52cae36341d73b781a065, src/sitesym_database.c (Copyright (C) 2011 Atsushi Togo; SPDX BSD-3-Clause). https://github.com/spglib/spglib/blob/12355c77fb7c505a55f52cae36341d73b781a065/src/sitesym_database.c",
        modules: &["qemicore_pbc::wyckoff"],
    },
    Citation {
        key: "wyckoff_site_reference",
        reference: "Spglib v2.7.0, commit 12355c77fb7c505a55f52cae36341d73b781a065, src/sitesym_database.c, explicitly BSD-3-Clause. https://github.com/spglib/spglib/blob/12355c77fb7c505a55f52cae36341d73b781a065/src/sitesym_database.c",
        modules: &["qemicore_pbc::wyckoff::parameters", "qemicore_pbc::wyckoff::site"],
    },
    Citation {
        key: "xing2021",
        reference: "X. Xing, X. Li and L. Lin, \"Staggered mesh method for correlation energy calculations of solids: Second order Moller-Plesset perturbation theory\", J. Chem. Theory Comput. 17, 4733 (2021).",
        modules: &["qemicore_gbloch::finite_size"],
    },
    Citation {
        key: "xing2024",
        reference: "X. Xing, X. Li and L. Lin, \"Unified analysis of finite-size error for periodic Hartree-Fock and second order Moller-Plesset perturbation theory\", arXiv:2108.00206, doi:10.1090/mcom/3877.",
        modules: &["qemicore_gbloch::finite_size"],
    },
    Citation {
        key: "xml2008",
        reference: "T. Bray, J. Paoli, C. M. Sperberg-McQueen, E. Maler and F. Yergeau (eds.), \"Extensible Markup Language (XML) 1.0 (Fifth Edition)\", W3C Recommendation, 26 November 2008.",
        modules: &["qemicore_interop::materials::qe_xml", "qemicore_interop::materials::vasprun"],
    },
    Citation {
        key: "yan2011",
        reference: "J. Yan, J. J. Mortensen, K. W. Jacobsen and K. S. Thygesen, \"Linear density response function in the projector-augmented wave method: Applications to solids, surfaces, and interfaces\", Phys. Rev. B 83, 245122 (2011).",
        modules: &["qemicore_wannier::head"],
    },
    Citation {
        key: "yang2007",
        reference: "R. Yang, A. P. Rendell and M. J. Frisch, \"Automatically generated Coulomb fitting basis sets: Design and accuracy for systems containing H to Kr\", J. Chem. Phys. 127, 074102 (2007).",
        modules: &["qemicore_ints::autoaux"],
    },
    Citation {
        key: "yang2021",
        reference: "Q. Yang, M. Mendolicchio, V. Barone, and J. Bloino, \"Accuracy and Reliability in the Simulation of Vibrational Spectra: A Comprehensive Benchmark of Energies and Intensities Issuing From Generalized Vibrational Perturbation Theory to Second Order (GVPT2)\", Front. Astron. Space Sci. 8, 665232 (2021), doi:10.3389/fspas.2021.665232.",
        modules: &["qemicore_opt::anharmonic::ensemble", "qemicore_opt::anharmonic::hdcpt2", "qemicore_opt::anharmonic::hybrid", "qemicore_opt::anharmonic::intensity", "qemicore_opt::anharmonic::resonance"],
    },
    Citation {
        key: "yang2022",
        reference: "Q. Yang and J. Bloino, \"An Effective and Automated Processing of Resonances in Vibrational Perturbation Theory Applied to Spectroscopy\", J. Phys. Chem. A 126, 9276 (2022), doi:10.1021/acs.jpca.2c06460.",
        modules: &["qemicore_opt::anharmonic::ensemble", "qemicore_opt::anharmonic::resonance"],
    },
    Citation {
        key: "yang2025",
        reference: "Q. Yang, V. Andrushchenko, J. Hudecova, J. Kapitan, J. Bloino, I. Bowker, and P. Bour, \"Black-Box Simulations of Anharmonic Vibrational Chiroptical Spectra: Problems with Property Third Derivatives and the Solvent\", J. Chem. Theory Comput. 21, 10489 (2025), doi:10.1021/acs.jctc.5c01132.",
        modules: &["qemicore_opt::anharmonic::intensity"],
    },
    Citation {
        key: "yao2017",
        reference: "Y. Yao and Y. Kanai, \"Plane-wave pseudopotential implementation and performance of SCAN meta-GGA exchange-correlation functional for extended systems\", J. Chem. Phys. 146, 224105 (2017).",
        modules: &["qemicore_pw::scf"],
    },
    Citation {
        key: "yates2007",
        reference: "J. R. Yates, X. Wang, D. Vanderbilt and I. Souza, \"Spectral and Fermi surface properties from Wannier interpolation\", Phys. Rev. B 75, 195121 (2007).",
        modules: &["qemicore_wannier::interpolate"],
    },
    Citation {
        key: "ye2021",
        reference: "H.-Z. Ye and T. C. Berkelbach, \"Fast periodic Gaussian density fitting by range separation\", J. Chem. Phys. 154, 131104 (2021).",
        modules: &["qemicore_gbloch::fitting"],
    },
    Citation {
        key: "yeh1999",
        reference: "I.-C. Yeh and M. L. Berkowitz, \"Ewald summation for systems with slab geometry\", J. Chem. Phys. 111, 3155 (1999).",
        modules: &["qemicore_pbc::ewald", "qemicore_pw::dipole"],
    },
    Citation {
        key: "yen2023",
        reference: "T.-C. Yen, A. Ganeshram and A. F. Izmaylov, \"Deterministic improvements of quantum measurements with grouping of compatible operators, non-local transformations, and covariance estimates\", npj Quantum Information 9, 14 (2023). Read as arXiv:2201.01471v3.",
        modules: &["qemicore_estim::coefficient_splitting"],
    },
    Citation {
        key: "york1999",
        reference: "D. M. York and M. Karplus, \"A Smooth Solvation Potential Based on the Conductor-Like Screening Model\", J. Phys. Chem. A 103, 11060 (1999).",
        modules: &["qemicore_solv::cavity", "qemicore_solv::cpcm", "qemicore_solv::embedding", "qemicore_solv::sensitivity"],
    },
    Citation {
        key: "yu2011bader",
        reference: "M. Yu and D. R. Trinkle, Accurate and efficient algorithm for Bader charge integration, J. Chem. Phys. 134, 064111 (2011), doi:10.1063/1.3553716; https://arxiv.org/abs/1010.4916.",
        modules: &["qemicore_props::bader"],
    },
    Citation {
        key: "yu2025",
        reference: "J. Yu, J. Robledo Moreno, J. T. Iosue, M. Amico, L. Bertels, D. Claudino, B. Fuller, P. Groszkowski, T. S. Humble, P. Jurcevic, W. Kirby, T. A. Maier, M. Motta, B. Pokharel, A. Seif, A. Shehata, K. J. Sung, M. C. Tran, V. Tripathi, A. Mezzacapo and K. Sharma, \"Quantum-centric algorithm for sample-based Krylov diagonalization\", arXiv:2501.09702 (2025).",
        modules: &["qemicore_estim::sample_diagonalisation"],
    },
    Citation {
        key: "zhang1997",
        reference: "S. Zhang, J. Carlson and J. E. Gubernatis, \"Constrained path Monte Carlo method for fermion ground states\", Phys. Rev. B 55, 7464 (1997).",
        modules: &["qemicore_wannier::afqmc", "qemicore_wannier::crossover"],
    },
    Citation {
        key: "zhang2022soici",
        reference: "N. Zhang, Y. Xiao and W. Liu, \"SOiCI and iCISO: Combining iterative configuration interaction with spin-orbit coupling in two ways\", arXiv:2201.10783 (2022).",
        modules: &["qemicore_ints::relativistic::soc::x2c"],
    },
    Citation {
        key: "zhao2021",
        reference: "A. Zhao, N. C. Rubin and A. Miyake, \"Fermionic partial tomography via classical shadows\", Phys. Rev. Lett. 127, 110504 (2021).",
        modules: &["qemicore_estim::fermionic_shadows", "qemicore_estim::force_cost", "qemicore_estim::property"],
    },
    Citation {
        key: "zheng2016",
        reference: "B.-X. Zheng and G. K.-L. Chan, Ground-state phase diagram of the square lattice Hubbard model from density matrix embedding theory, Physical Review B 93, 035126 (2016).",
        modules: &["qemicore_embed::udmet"],
    },
    Citation {
        key: "zhu2021",
        reference: "T. Zhu and G. K.-L. Chan, \"All-Electron Gaussian-Based G0W0 for Valence and Core Excitation Energies of Periodic Systems\", J. Chem. Theory Comput. 17, 727 (2021), doi:10.1021/acs.jctc.0c00704 (bibliographic record checked 2026-10-18; the paper was not read).",
        modules: &["qemicore_corr::gw", "qemicore_wannier::gw"],
    },
];

/// Which citation keys each method module claims.
#[rustfmt::skip]
pub const BY_MODULE: [MethodCitations; 453] = [
    MethodCitations {
        module_path: "qemicore_corr::active::complex",
        name: "Complex supplied active Hamiltonians and native Pauli mapping",
        keys: &["native_complex_projection"],
    },
    MethodCitations {
        module_path: "qemicore_corr::active::operators",
        name: "Shared-operator active Hamiltonian projection",
        keys: &["szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_corr::basis_natural",
        name: "MP2 natural basis-set contraction",
        keys: &["almlof1987"],
    },
    MethodCitations {
        module_path: "qemicore_corr::bse",
        name: "Bethe-Salpeter equation on G0W0, closed-shell molecules (research track)",
        keys: &["blase2018", "casida1995", "ren2012"],
    },
    MethodCitations {
        module_path: "qemicore_corr::casci",
        name: "Native fixed-orbital determinant-sector CI",
        keys: &["condon1930ci"],
    },
    MethodCitations {
        module_path: "qemicore_corr::casci::direct",
        name: "Direct configuration interaction (string-driven products, block Davidson)",
        keys: &["davidson1975", "knowles1984", "murray1992", "olsen1988"],
    },
    MethodCitations {
        module_path: "qemicore_corr::casscf",
        name: "CASSCF",
        keys: &["conn1991", "helgaker2000", "roos1980", "siegbahn1981", "werner1981"],
    },
    MethodCitations {
        module_path: "qemicore_corr::casscf::factorized",
        name: "CASSCF from three-index integral factors",
        keys: &["aquilante2008", "beebe1977", "helgaker2000", "koch2003", "siegbahn1981", "vahtras1993", "weigend2002"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::ccsd",
        name: "CCSD",
        keys: &["hirata2004", "lee1989", "pulay1980", "purvis1982", "scuseria1986", "scuseria1988", "stanton1991"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::eom",
        name: "EOM-EE-CCSD excited states",
        keys: &["davidson1975", "hirao1982", "koch1990", "stanton1993"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::eom::factorized",
        name: "Singlet EOM-EE-CCSD from three-index integral factors",
        keys: &["abramowitz1964", "davidson1975", "deprince2013", "hirao1982", "koch1990", "stanton1993"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::factorized::ccsd",
        name: "CCSD from three-index integral factors",
        keys: &["beebe1977", "deprince2013", "koch2003", "rendell1994", "scuseria1988", "vahtras1993", "weigend2002"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::factorized::triples",
        name: "CCSD(T) perturbative triples correction from three-index integral factors",
        keys: &["deprince2013", "koch2003", "raghavachari1989", "rendell1991", "rendell1994", "weigend2002"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::frozen_natural",
        name: "Coupled cluster in frozen natural orbitals",
        keys: &["deprince2013", "gyevinagy2021", "kallay2014", "taube2005", "taube2008"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::pno::domain",
        name: "PNO-LCCSD(T) in projected-atomic-orbital domains, with dipole pair screening, sparse maps, domain-local density fitting and (T0) or (T1) in triple natural orbitals",
        keys: &["deprince2013", "guo2018", "liakos2015", "mulliken1955", "neese2009ccsd", "pulay1983", "pulay1986", "riplinger2013ccsd", "riplinger2013triples", "riplinger2016", "werner2003"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::pno::extrapolation",
        name: "Two-point extrapolation of PNO-LCCSD(T) to the complete pair natural orbital space",
        keys: &["altun2020", "riplinger2013ccsd"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::triples",
        name: "CCSD(T) perturbative triples correction",
        keys: &["raghavachari1989", "rendell1991", "watts1993"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::unrestricted::ccsd",
        name: "UCCSD",
        keys: &["lee1989", "pulay1980", "purvis1982", "scuseria1986", "stanton1991"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::unrestricted::factorized::ccsd",
        name: "Unrestricted CCSD from three-index integral factors",
        keys: &["beebe1977", "deprince2013", "koch2003", "purvis1982", "rendell1994", "stanton1991", "vahtras1993", "weigend2002"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::unrestricted::factorized::triples",
        name: "UCCSD(T) perturbative triples correction from three-index integral factors",
        keys: &["koch2003", "raghavachari1989", "rendell1994", "watts1993", "weigend2002"],
    },
    MethodCitations {
        module_path: "qemicore_corr::cc::unrestricted::triples",
        name: "UCCSD(T) perturbative triples correction",
        keys: &["raghavachari1989", "watts1993"],
    },
    MethodCitations {
        module_path: "qemicore_corr::dbbsc",
        name: "Density-based basis-set correction (PBE-UEG, PBE-OT) with CABS singles",
        keys: &["giner2020", "gorigiorgi2006", "loos2019", "perdew1996", "psi4f12", "qp2"],
    },
    MethodCitations {
        module_path: "qemicore_corr::dyall",
        name: "Native fixed-orbital Dyall operator",
        keys: &["guo2016nevpt", "kollmar2021nevpt"],
    },
    MethodCitations {
        module_path: "qemicore_corr::gw",
        name: "G0W0 quasiparticle energies, closed-shell molecules (research track)",
        keys: &["hedin1965", "hybertsen1987", "pyscfgw", "ren2012", "vansetten2013", "vidberg1977", "zhu2021"],
    },
    MethodCitations {
        module_path: "qemicore_corr::mp2",
        name: "MP2",
        keys: &["grimme2003", "jung2004", "moller1934", "pople1976", "shee2021", "weigend2002"],
    },
    MethodCitations {
        module_path: "qemicore_corr::mp2_f12",
        name: "MP2-F12/3C(FIX), closed shell (research track)",
        keys: &["moller1934", "psi4f12", "pyscfslow", "tenno2004", "weigend2002"],
    },
    MethodCitations {
        module_path: "qemicore_corr::mrpt",
        name: "Multireference perturbation baseline",
        keys: &["andersson1992", "angeli2001"],
    },
    MethodCitations {
        module_path: "qemicore_corr::mrpt::caspt2",
        name: "CASPT2",
        keys: &["andersson1990", "andersson1992", "battaglia2020", "battaglia2022", "finley1998", "forsberg1997", "ghigo2004", "golub1969", "granovsky2011", "hestenes1952", "lanczos1950", "roos1995", "shiozaki2011"],
    },
    MethodCitations {
        module_path: "qemicore_corr::mrpt::factorized",
        name: "NEVPT2 and CASPT2 from three-index integral factors",
        keys: &["andersson1992", "angeli2001", "aquilante2008b", "beebe1977", "koch2003", "vahtras1993", "weigend2002"],
    },
    MethodCitations {
        module_path: "qemicore_corr::mrpt::nevpt2",
        name: "NEVPT2",
        keys: &["angeli2001", "angeli2002", "angeli2004", "dyall1995", "kollmar2021nevpt"],
    },
    MethodCitations {
        module_path: "qemicore_corr::rpa",
        name: "Direct-RPA correlation energy and sigma-functionals, closed-shell molecules",
        keys: &["cp2ksigma", "erhard2022", "fauser2021", "neiss2023", "pyscfrpa", "ren2012", "sigma4pyscf", "trushin2021"],
    },
    MethodCitations {
        module_path: "qemicore_corr::sci",
        name: "Selected CI",
        keys: &["condon1930ci", "davidson1975", "holmes2016", "holmes2017", "huron1973", "li2018", "sharma2017"],
    },
    MethodCitations {
        module_path: "qemicore_corr::sci::factorized",
        name: "Selected CI with the active Hamiltonian from three-index integral factors",
        keys: &["aquilante2008", "beebe1977", "holmes2016", "vahtras1993"],
    },
    MethodCitations {
        module_path: "qemicore_dft::contribution",
        name: "Exchange-correlation Fock contribution",
        keys: &["becke1988grid", "kohn1965", "mura1996", "pople1992", "slater1964"],
    },
    MethodCitations {
        module_path: "qemicore_dft::cosx",
        name: "Seminumerical exchange (chain of spheres)",
        keys: &["friesner1985", "izsak2011", "neese2009"],
    },
    MethodCitations {
        module_path: "qemicore_dft::density_corrected",
        name: "Density-corrected DFT (HF-DFT) energy and density sensitivity",
        keys: &["kohn1965", "sim2018"],
    },
    MethodCitations {
        module_path: "qemicore_dft::dispersion::d3",
        name: "DFT-D3 dispersion correction with Becke-Johnson damping",
        keys: &["axilrod1943", "grimme2010", "grimme2011", "santra2019", "sdftd3"],
    },
    MethodCitations {
        module_path: "qemicore_dft::dispersion::d4",
        name: "DFT-D4 dispersion correction with EEQ charges and Becke-Johnson damping",
        keys: &["axilrod1943", "caldeweyher2019", "dftd4", "santra2019"],
    },
    MethodCitations {
        module_path: "qemicore_dft::ecp",
        name: "Native valence ECP density-functional adapter",
        keys: &["qemicore_contribution_contract"],
    },
    MethodCitations {
        module_path: "qemicore_dft::ecp::general",
        name: "Native valence density-functional energies on the general ECP model",
        keys: &["qemicore_contribution_contract"],
    },
    MethodCitations {
        module_path: "qemicore_dft::ecp::general::gradient",
        name: "Native valence density-functional gradients on the general ECP model",
        keys: &["qemicore_molecular_gradient_contract"],
    },
    MethodCitations {
        module_path: "qemicore_dft::ecp::gradient",
        name: "Native molecular valence ECP density-functional gradients",
        keys: &["qemicore_molecular_gradient_contract"],
    },
    MethodCitations {
        module_path: "qemicore_dft::ecp::response::contribution",
        name: "Retained native molecular valence KS nuclear response",
        keys: &["qemicore_molecular_gradient_contract"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::b3lyp",
        name: "B3LYP (with VWN5 local correlation)",
        keys: &["becke1988", "becke1993", "lyp1988", "miehlich1989", "stephens1994", "vwn1980"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::b97m_v",
        name: "B97M-V and B97M-D4 (meta-GGA with no exact exchange, with VV10 nonlocal correlation or without it): the semilocal part and the declarations",
        keys: &["caldeweyher2019", "libxc2018", "mardirossian2015", "najibi2020", "neumann1996", "pw1992", "vydrov2010"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::lda",
        name: "SVWN (local spin density approximation)",
        keys: &["ceperley1980", "dirac1930", "libxc2018", "oliver1979", "perdew1981", "pw1992", "vwn1980"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::mixture",
        name: "Composable hybrid functional",
        keys: &["adamo1999", "becke1993", "stephens1994"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::p86",
        name: "Perdew 1986 gradient-corrected correlation (P86)",
        keys: &["libxc2018", "mehta2022", "perdew1981", "perdew1986"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::pbe",
        name: "PBE and PBE0",
        keys: &["adamo1999", "libxc2018", "lieb1981", "oliver1979", "pbe1996", "pw1992"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::r2scan",
        name: "r2SCAN (regularised-restored SCAN meta-GGA) and its global hybrids",
        keys: &["bartok2019", "bursch2022", "furness2020", "libxc2018", "neumann1996", "oliver1979", "pw1992", "sun2015"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::scan",
        name: "SCAN (strongly constrained and appropriately normed meta-GGA)",
        keys: &["bartok2019", "furness2020", "libxc2018", "neumann1996", "oliver1979", "pw1992", "sun2015"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::wb97m_v",
        name: "wB97M-V (range-separated hybrid meta-GGA with VV10 nonlocal correlation): the semilocal part and the declarations",
        keys: &["libxc2018", "mardirossian2016", "neumann1996", "pw1992", "vydrov2010"],
    },
    MethodCitations {
        module_path: "qemicore_dft::functional::wb97x_v",
        name: "wB97X-V and wB97X-D4 (range-separated hybrid GGA, with VV10 nonlocal correlation or without it): the semilocal part and the declarations",
        keys: &["caldeweyher2019", "libxc2018", "mardirossian2014", "mardirossian2016", "najibi2020", "pw1992", "vydrov2010"],
    },
    MethodCitations {
        module_path: "qemicore_dft::mcpdft",
        name: "Multiconfiguration pair-density functional theory (translated on-top functionals, hybrid)",
        keys: &["carlson2015", "king2022", "limanni2014", "mostafanejad2019", "pandharkar2020", "qemicore_on_top_fold"],
    },
    MethodCitations {
        module_path: "qemicore_dft::nonlocal",
        name: "VV10 nonlocal correlation",
        keys: &["vydrov2010", "vydrov2010polarizability"],
    },
    MethodCitations {
        module_path: "qemicore_dft::nonlocal_xc",
        name: "A functional with VV10 nonlocal correlation and no range separation as a Kohn-Sham term",
        keys: &["mardirossian2015", "vydrov2010"],
    },
    MethodCitations {
        module_path: "qemicore_dft::range_separated",
        name: "Kohn-Sham single points for range-separated hybrid functionals with nonlocal correlation",
        keys: &["mardirossian2016", "vydrov2010"],
    },
    MethodCitations {
        module_path: "qemicore_dft::tddft::casida",
        name: "Linear-response TDDFT (Casida) and TDHF",
        keys: &["bauernschmitt1996", "casida1995", "davidson1975", "seeger1977", "stratmann1998", "thouless1960"],
    },
    MethodCitations {
        module_path: "qemicore_dft::tddft::solvent",
        name: "Nonequilibrium continuum solvation of vertical excitations (LR-PCM and ptSS/cLR)",
        keys: &["caricato2006", "guido2016pisalr", "herbert2022", "lischner2011"],
    },
    MethodCitations {
        module_path: "qemicore_dft::tddft::tda",
        name: "Tamm-Dancoff approximation (TDA) and CIS",
        keys: &["bauernschmitt1996", "davidson1975", "foresman1992cis", "hirata1999tda"],
    },
    MethodCitations {
        module_path: "qemicore_dft::x2c",
        name: "Native SF-X2C-1e density-functional reference",
        keys: &["codata2018_x2c", "kohn1965", "orca_x2c_equations", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_dft::x2c::gradient",
        name: "Native SF-X2C-1e stationary KS nuclear gradients",
        keys: &["codata2018_x2c", "kohn1965", "orca_x2c_equations", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_dft::xc::sampled",
        name: "Representation-independent real and complex sampled XC quadrature",
        keys: &["kohn1965", "pople1992", "qemicore_complex_density_contract"],
    },
    MethodCitations {
        module_path: "qemicore_dist::df",
        name: "Distributed density-fitted (RI-J/RI-K) Coulomb/exchange build and restricted and unrestricted SCF over worker processes",
        keys: &["pople1954", "roothaan1951", "vahtras1993", "weigend2008"],
    },
    MethodCitations {
        module_path: "qemicore_dist::fock",
        name: "Distributed integral-direct Coulomb/exchange build and restricted and unrestricted SCF over worker processes",
        keys: &["almlof1982", "haser1989", "pople1954", "roothaan1951"],
    },
    MethodCitations {
        module_path: "qemicore_dist::statevector",
        name: "Distributed statevector simulation: one register sharded over worker processes",
        keys: &["deraedt2007", "haner2017", "nielsen2000"],
    },
    MethodCitations {
        module_path: "qemicore_embed::dmet",
        name: "One-shot density-matrix embedding theory",
        keys: &["knizia2012", "lowdin1950", "nusspickel2022", "wouters2016"],
    },
    MethodCitations {
        module_path: "qemicore_embed::dmft",
        name: "Single-site dynamical mean-field theory with a discretised bath",
        keys: &["bauer2016", "caffarel1994", "georges1996", "levenberg1944", "marquardt1963", "metzner1989"],
    },
    MethodCitations {
        module_path: "qemicore_embed::fragment",
        name: "Fragments in Löwdin, intrinsic atomic or meta-Löwdin orbitals",
        keys: &["knizia2013", "lowdin1950", "sun2014"],
    },
    MethodCitations {
        module_path: "qemicore_embed::lattice",
        name: "Lattice model on a periodic cluster and its restricted Hartree-Fock mean field",
        keys: &["hubbard1963", "kanamori1963"],
    },
    MethodCitations {
        module_path: "qemicore_embed::periodic_dmet",
        name: "Self-consistent density-matrix embedding of a lattice model",
        keys: &["knizia2012", "levenberg1944", "marquardt1963", "wouters2016"],
    },
    MethodCitations {
        module_path: "qemicore_embed::periodic_sie",
        name: "Periodic fragment correction (Gaussian-Bloch embedding bridge)",
        keys: &["lau2021", "moller1934", "nusspickel2022", "paier2005", "raghavachari1989", "sun2017"],
    },
    MethodCitations {
        module_path: "qemicore_embed::pipeline",
        name: "Fragment to active space to quantum region",
        keys: &["knizia2012", "manby2012"],
    },
    MethodCitations {
        module_path: "qemicore_embed::projection",
        name: "Projection-based wavefunction-in-DFT embedding",
        keys: &["claudino2019", "lowdin1950", "manby2012", "pipek1989"],
    },
    MethodCitations {
        module_path: "qemicore_embed::qdet",
        name: "Quantum defect embedding with bare or constrained-RPA screened interactions",
        keys: &["aryasetiawan2004", "lowdin1950", "ma2021", "sheng2022", "vansetten2013"],
    },
    MethodCitations {
        module_path: "qemicore_embed::qdet_pw",
        name: "Point-defect pipeline: supercell, plane-wave Kohn-Sham reference at Gamma and quantum defect embedding with a pluggable solver step",
        keys: &["gygi1986", "ma2021", "makov1995", "sheng2022", "vansetten2013", "wiser1963"],
    },
    MethodCitations {
        module_path: "qemicore_embed::sc_dmet",
        name: "Self-consistent density-matrix embedding theory for molecules",
        keys: &["knizia2012", "wouters2016"],
    },
    MethodCitations {
        module_path: "qemicore_embed::sie",
        name: "Systematically improvable embedding",
        keys: &["knizia2012", "moller1934", "nusspickel2022", "raghavachari1989"],
    },
    MethodCitations {
        module_path: "qemicore_embed::udmet",
        name: "One-shot unrestricted density-matrix embedding theory",
        keys: &["knizia2012", "nusspickel2022", "wouters2016", "zheng2016"],
    },
    MethodCitations {
        module_path: "qemicore_estim::bootstrap",
        name: "Seeded bootstrap error bars over measured shots",
        keys: &["davison1997", "efron1979"],
    },
    MethodCitations {
        module_path: "qemicore_estim::coefficient_splitting",
        name: "Coefficient splitting over overlapping measurement groups",
        keys: &["crawford2021", "yen2023"],
    },
    MethodCitations {
        module_path: "qemicore_estim::fermionic_shadows",
        name: "Fermionic classical shadows from random Majorana pairings",
        keys: &["boucheron2013", "huang2020", "jerrum1986", "zhao2021"],
    },
    MethodCitations {
        module_path: "qemicore_estim::force_cost",
        name: "Quantum-force sampling cost model",
        keys: &["feynman1939", "hoeffding1963", "huang2020", "zhao2021"],
    },
    MethodCitations {
        module_path: "qemicore_estim::gaussian_filter",
        name: "Gaussian-filtered energy estimation",
        keys: &["ding2023", "hoeffding1963", "wang2023"],
    },
    MethodCitations {
        module_path: "qemicore_estim::grouping",
        name: "Pauli-string measurement grouping",
        keys: &["aaronson2004", "crawford2021", "verteletskyi2020"],
    },
    MethodCitations {
        module_path: "qemicore_estim::hadamard_test",
        name: "Hadamard test",
        keys: &["bauer1960", "childs2021", "cleve1998", "hoeffding1963", "kitaev1995", "low2019"],
    },
    MethodCitations {
        module_path: "qemicore_estim::krylov",
        name: "Quantum Krylov subspace diagonalisation",
        keys: &["epperly2022", "kirby2023", "parrish2019", "stair2020"],
    },
    MethodCitations {
        module_path: "qemicore_estim::krylov_solver",
        name: "Quantum Krylov impurity and active-space solver behind the solver seam",
        keys: &["bauer2016", "epperly2022", "haydock1972", "parrish2019", "stair2020"],
    },
    MethodCitations {
        module_path: "qemicore_estim::odmd",
        name: "Observable dynamic mode decomposition",
        keys: &["shen2025", "tu2014"],
    },
    MethodCitations {
        module_path: "qemicore_estim::pauli_estimation",
        name: "Grouped Pauli estimation",
        keys: &["crawford2021", "hoeffding1963", "wecker2015"],
    },
    MethodCitations {
        module_path: "qemicore_estim::property",
        name: "Property readout: one-body properties estimated as observables",
        keys: &["helgaker2000", "hoeffding1963", "jordan1928", "zhao2021"],
    },
    MethodCitations {
        module_path: "qemicore_estim::purification",
        name: "Purification of measured reduced density matrices and symmetry postselection",
        keys: &["boyd2011", "coleman1963", "garrod1964", "mazziotti2002", "mcweeny1960"],
    },
    MethodCitations {
        module_path: "qemicore_estim::qcels",
        name: "Quantum complex exponential least squares",
        keys: &["ding2023", "ding2023b", "rife1974"],
    },
    MethodCitations {
        module_path: "qemicore_estim::rdm",
        name: "Reduced density matrices of a qubit state",
        keys: &["coleman1963", "helgaker2000", "jordan1928"],
    },
    MethodCitations {
        module_path: "qemicore_estim::readout_mitigation",
        name: "Readout-error mitigation and grouped combination of counted outcomes",
        keys: &["bravyi2021readout", "crawford2021", "nation2021"],
    },
    MethodCitations {
        module_path: "qemicore_estim::robust_phase_estimation",
        name: "Robust phase estimation",
        keys: &["hoeffding1963", "kimmel2015", "kitaev1995"],
    },
    MethodCitations {
        module_path: "qemicore_estim::sample_diagonalisation",
        name: "Sample-based quantum diagonalisation",
        keys: &["good1953", "kanno2023", "reinholdt2025", "robledo2025", "yu2025"],
    },
    MethodCitations {
        module_path: "qemicore_estim::sector",
        name: "Particle-number-sector simulation of fermionic circuits",
        keys: &["kivlichan2018", "olsen1988", "sung2026", "talezer1984", "thouless1960"],
    },
    MethodCitations {
        module_path: "qemicore_estim::shadows",
        name: "Classical shadows from random Pauli measurements",
        keys: &["boucheron2013", "hoeffding1963", "huang2020", "jerrum1986"],
    },
    MethodCitations {
        module_path: "qemicore_estim::statistical_phase_estimation",
        name: "Statistical phase estimation",
        keys: &["hoeffding1963", "lin2022"],
    },
    MethodCitations {
        module_path: "qemicore_estim::subspace_expansion",
        name: "Quantum subspace expansion",
        keys: &["epperly2022", "mcclean2017", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::finite_size",
        name: "Two-mesh extrapolation of a periodic energy in the inverse number of k-points",
        keys: &["xing2021", "xing2024"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::fitting",
        name: "Range-separated Gaussian density fitting of the periodic Coulomb problem",
        keys: &["ewald1921", "helgaker2000", "mcmurchie1978", "sun2017", "ye2021"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::forces",
        name: "Finite-difference nuclear forces of the Gaussian Bloch route",
        keys: &["mermin1965", "richardson1911"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::grid",
        name: "Atom-centred quadrature over one unit cell with an exactly local periodic partition of unity",
        keys: &["becke1988grid", "mura1996", "stratmann1996", "towler1996"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::mp2",
        name: "Density-fitted MP2 over a k-mesh with Gaussian Bloch orbitals",
        keys: &["feyereisen1993", "grimme2003", "moller1934", "shee2021", "sun2017", "weigend2002"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::overlap",
        name: "Bloch-summed overlap and kinetic matrices with linear-dependency control",
        keys: &["helgaker2000", "lowdin1970", "mcmurchie1978", "pisani1988"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::rhf",
        name: "Restricted Hartree-Fock over a k-mesh with Gaussian Bloch orbitals",
        keys: &["lowdin1970", "makov1995", "mermin1965", "methfessel1989", "paier2005", "pisani1988", "pulay1982", "sun2017", "sundararaman2013"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::rks",
        name: "Restricted Kohn-Sham and global hybrids over a k-mesh with Gaussian Bloch orbitals",
        keys: &["adamo1999", "becke1993", "kohn1965", "makov1995", "mermin1965", "paier2005", "perdew1996", "towler1996"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::uhf",
        name: "Unrestricted Hartree-Fock over a k-mesh with Gaussian Bloch orbitals",
        keys: &["amos1961", "makov1995", "mermin1965", "methfessel1989", "paier2005", "pisani1988", "pople1954", "pulay1982", "sun2017"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::uks",
        name: "Unrestricted Kohn-Sham and global hybrids over a k-mesh with Gaussian Bloch orbitals",
        keys: &["adamo1999", "becke1993", "kohn1965", "mermin1965", "paier2005", "perdew1996", "pople1954", "towler1996", "vonbarth1972"],
    },
    MethodCitations {
        module_path: "qemicore_gbloch::xc",
        name: "Exchange-correlation energy and matrices of a semilocal functional in Gaussian Bloch orbitals",
        keys: &["kohn1965", "pople1992", "towler1996"],
    },
    MethodCitations {
        module_path: "qemicore_interop::chem::gaussian_input",
        name: "Gaussian input deck reader",
        keys: &["frisch2016", "tiesinga2021"],
    },
    MethodCitations {
        module_path: "qemicore_interop::chem::gaussian_log",
        name: "Gaussian log reader",
        keys: &["frisch2016", "oboyle2008", "tiesinga2021"],
    },
    MethodCitations {
        module_path: "qemicore_interop::chem::orca_input",
        name: "ORCA input deck reader",
        keys: &["neese2012", "tiesinga2021"],
    },
    MethodCitations {
        module_path: "qemicore_interop::chem::orca_log",
        name: "ORCA output reader",
        keys: &["neese2012", "oboyle2008", "tiesinga2021"],
    },
    MethodCitations {
        module_path: "qemicore_interop::chem::pyscf_input",
        name: "PySCF script reader (literal subset, not executed)",
        keys: &["sun2018", "tiesinga2021"],
    },
    MethodCitations {
        module_path: "qemicore_interop::chem::translate",
        name: "Foreign deck to native job translation",
        keys: &["frisch2016", "neese2012", "stephens1994", "sun2018", "vosko1980"],
    },
    MethodCitations {
        module_path: "qemicore_interop::fchk",
        name: "Formatted checkpoint (fchk) export, s and p shells",
        keys: &["frisch2016", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_interop::fcidump",
        name: "FCIDUMP integral file reader and writer",
        keys: &["knowles1989", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_interop::hardware",
        name: "Hardware-result import (counts, expectation values, calibration)",
        keys: &["crawford2021", "openqasm_spec", "rfc3339"],
    },
    MethodCitations {
        module_path: "qemicore_interop::hardware_combine",
        name: "Hamiltonian expectation from several hardware-result documents",
        keys: &["bravyi2021readout", "crawford2021", "rfc3339"],
    },
    MethodCitations {
        module_path: "qemicore_interop::materials::chgcar",
        name: "VASP CHGCAR reader",
        keys: &["kresse1996", "vaspwiki_chgcar"],
    },
    MethodCitations {
        module_path: "qemicore_interop::materials::outcar",
        name: "VASP OUTCAR reader",
        keys: &["kresse1996", "vaspwiki_outcar"],
    },
    MethodCitations {
        module_path: "qemicore_interop::materials::qe_xml",
        name: "Quantum ESPRESSO data-file-schema.xml reader",
        keys: &["giannozzi2009", "giannozzi2017", "qeschemas", "qewiki", "xml2008"],
    },
    MethodCitations {
        module_path: "qemicore_interop::materials::vasprun",
        name: "vasprun.xml reader",
        keys: &["kresse1996", "vaspwiki_vasprun", "xml2008"],
    },
    MethodCitations {
        module_path: "qemicore_interop::materials::wannier90::amn",
        name: "Wannier90 projection file (.amn) reader and writer",
        keys: &["marzari1997", "mostofi2008", "pizzi2020", "souza2001", "w90guide_amn"],
    },
    MethodCitations {
        module_path: "qemicore_interop::materials::wannier90::eig",
        name: "Wannier90 eigenvalue file (.eig) reader and writer",
        keys: &["mostofi2008", "pizzi2020", "w90guide_eig"],
    },
    MethodCitations {
        module_path: "qemicore_interop::materials::wannier90::hr",
        name: "Wannier90 real-space Hamiltonian file (_hr.dat) reader and writer",
        keys: &["mostofi2008", "pizzi2020", "w90guide_hr"],
    },
    MethodCitations {
        module_path: "qemicore_interop::materials::wannier90::mmn",
        name: "Wannier90 overlap file (.mmn) reader and writer",
        keys: &["marzari1997", "mostofi2008", "pizzi2020", "w90guide_mmn"],
    },
    MethodCitations {
        module_path: "qemicore_interop::materials::wannier90::win",
        name: "Wannier90 master input (.win) reader and writer, system subset",
        keys: &["mostofi2008", "pizzi2020", "w90guide_win"],
    },
    MethodCitations {
        module_path: "qemicore_interop::operator_text",
        name: "Plain-text qubit and fermion operators",
        keys: &["jordan1928", "mcclean2020"],
    },
    MethodCitations {
        module_path: "qemicore_interop::qasm3",
        name: "OpenQASM 3 circuit export and import",
        keys: &["cross2017", "cross2022", "openqasm_spec"],
    },
    MethodCitations {
        module_path: "qemicore_interop::qir_llvm",
        name: "QIR base-profile export and import",
        keys: &["lattner2004", "qirspec"],
    },
    MethodCitations {
        module_path: "qemicore_ints::autoaux",
        name: "Automatic auxiliary basis sets by pivoted Cholesky of the one-centre product space",
        keys: &["lehtola2021", "lehtola2023", "yang2007"],
    },
    MethodCitations {
        module_path: "qemicore_ints::backend::native::mcmurchie_davidson",
        name: "McMurchie-Davidson integral engine",
        keys: &["boys1950", "chen2020multipoles", "haser1989", "helgaker2000", "mcmurchie1978"],
    },
    MethodCitations {
        module_path: "qemicore_ints::backend::native::mcmurchie_davidson::canonical_eri",
        name: "Canonical streamed native AO integrals",
        keys: &["qemicore_canonical_eri_source"],
    },
    MethodCitations {
        module_path: "qemicore_ints::backend::native::s_only",
        name: "s-only closed-form integral engine",
        keys: &["boys1950", "haser1989", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_ints::cholesky",
        name: "Pivoted Cholesky decomposition of the two-electron integrals",
        keys: &["beebe1977", "haser1989", "koch2003"],
    },
    MethodCitations {
        module_path: "qemicore_ints::df",
        name: "Density fitting of the two-electron integrals in the Coulomb metric",
        keys: &["dunlap1979", "vahtras1993", "weigend2002", "weigend2008", "whitten1973"],
    },
    MethodCitations {
        module_path: "qemicore_ints::f12",
        name: "Gaussian-geminal (F12) two-electron integrals (research track)",
        keys: &["boys1950", "mcmurchie1978", "psi4fit", "tenno2004", "tew2005"],
    },
    MethodCitations {
        module_path: "qemicore_ints::magnetic",
        name: "Magnetic, hyperfine and spin-orbit one-electron integrals and two-electron London derivatives",
        keys: &["helgaker2000", "mcmurchie1978"],
    },
    MethodCitations {
        module_path: "qemicore_ints::range_separated",
        name: "Range-separated two-electron integrals (erf- and erfc-attenuated Coulomb operators)",
        keys: &["boys1950", "mardirossian2016", "mcmurchie1978"],
    },
    MethodCitations {
        module_path: "qemicore_ints::relativistic::semilocal::general",
        name: "General semilocal ECP integrals (local plus s-f projectors, streamed, no atom/AO envelope)",
        keys: &["dlmf_bessel", "floresmoreno2006", "mcmurchie1978", "mcmurchie1981ecp", "schlegel1995", "shaw2017"],
    },
    MethodCitations {
        module_path: "qemicore_ints::relativistic::soc::mean_field",
        name: "Two-electron spin-orbit integrals and the spin-orbit mean field (SOMF, one-centre AMFI-style)",
        keys: &["helgaker2000", "hess1996amfi", "mcmurchie1978", "neese2005somf"],
    },
    MethodCitations {
        module_path: "qemicore_ints::relativistic::soc::x2c",
        name: "X2C picture change of the one-electron spin-orbit operator (sf-X2C + so-DKH1 one-electron term) and the spin-orbit mean field built on it",
        keys: &["li2012spinseparation", "li2014spinseparation", "neese2005somf", "zhang2022soici"],
    },
    MethodCitations {
        module_path: "qemicore_ints::relativistic::x2c",
        name: "Native spin-free one-electron X2C",
        keys: &["codata2018_x2c", "dirac_picture_change", "orca_x2c_equations", "saue_gaussian_nucleus"],
    },
    MethodCitations {
        module_path: "qemicore_ints::rij",
        name: "Density-fitted Coulomb and exchange builds",
        keys: &["neese2003", "vahtras1993", "weigend2008"],
    },
    MethodCitations {
        module_path: "qemicore_ints::screening",
        name: "Density-weighted Schwarz screening with an accumulated bound",
        keys: &["almlof1982", "haser1989", "maurer2012"],
    },
    MethodCitations {
        module_path: "qemicore_ints::seminumerical_k",
        name: "Batched point-potential integrals",
        keys: &["friesner1985", "mcmurchie1978", "neese2009"],
    },
    MethodCitations {
        module_path: "qemicore_mol::isotope::mixture",
        name: "Complete independent-site isotope assignments",
        keys: &["ame2020_isotope_mass", "nubase2020_abundance", "qemicore_isotope_product"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::bosonic_resource",
        name: "Bosonic simulation resources for the Watson Hamiltonian",
        keys: &["mcardle2019", "ollitrault2020", "sawaya2020", "watson1968"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::displacements",
        name: "Force-field stencil plans with dipoles at displaced points",
        keys: &["barone2005"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::duschinsky",
        name: "Duschinsky rotation and Franck-Condon factors",
        keys: &["doktorov1977", "duschinsky1937", "eckart1935", "horn1987", "hougen1965", "huh2015", "sharp1964"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::ensemble",
        name: "Resonance-threshold ensemble for GVPT2 with automatic escalation to local selected VCI",
        keys: &["barone2026", "tran2023", "yang2021", "yang2022"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::force_field",
        name: "Quartic force field by finite differences of the gradient",
        keys: &["barone2005", "nielsen1951"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::gvpt2",
        name: "Second-order vibrational perturbation theory with Fermi resonances treated",
        keys: &["barone2005", "martin1995", "nielsen1951"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::hdcpt2",
        name: "Degeneracy-corrected and hybrid degeneracy-corrected second-order vibrational perturbation theory",
        keys: &["piccardo2015", "yang2021"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::hybrid",
        name: "Hybrid-level anharmonic force field with a Duschinsky consistency gate",
        keys: &["duschinsky1937", "yang2021"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::intensity",
        name: "Anharmonic infrared intensities from second-order transition moments",
        keys: &["yang2021", "yang2025"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::partition",
        name: "Primary, auxiliary and spectator mode-partitioned force field",
        keys: &["barone2026"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::quantum",
        name: "Quantum solvers for vibrations and dynamics behind a solver seam",
        keys: &["bhatia1984", "childs2021", "feit1982", "hoeffding1963", "huh2015", "kassal2008", "mcardle2019", "ollitrault2020", "ollitrault2020nonadiabatic"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::resonance",
        name: "Generalised second-order vibrational perturbation theory with Fermi and Darling-Dennison polyads",
        keys: &["barone2005", "martin1995", "yang2021", "yang2022"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::selected_vci",
        name: "Selected vibrational configuration interaction with heat-bath selection and Epstein-Nesbet PT2",
        keys: &["davidson1975", "tran2023"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::vci",
        name: "Vibrational configuration interaction",
        keys: &["bowman1986", "carter1997", "macdonald1933", "watson1968"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::vpt2",
        name: "Second-order vibrational perturbation theory",
        keys: &["barone2005", "martin1995", "mills1972", "nielsen1951"],
    },
    MethodCitations {
        module_path: "qemicore_opt::anharmonic::vscf",
        name: "Vibrational self-consistent field",
        keys: &["bowman1978", "bowman1986", "watson1968"],
    },
    MethodCitations {
        module_path: "qemicore_opt::answers::acidity",
        name: "pKa by the direct and the relative thermodynamic cycle",
        keys: &["ben_naim_1978", "ho_coote_2010", "liptak_shields_2001", "qemicore_answers_derivation_acidity"],
    },
    MethodCitations {
        module_path: "qemicore_opt::answers::equilibrium",
        name: "Equilibrium constants, van 't Hoff dependence and Boltzmann populations",
        keys: &["mcquarrie_1976", "qemicore_answers_derivation_equilibrium"],
    },
    MethodCitations {
        module_path: "qemicore_opt::answers::redox",
        name: "Reduction potential against a stated reference electrode",
        keys: &["bartmess_1994", "marenich_2014", "mcquarrie_1976", "qemicore_answers_derivation_redox"],
    },
    MethodCitations {
        module_path: "qemicore_opt::answers::target",
        name: "Targets in the answer's units resolved to an energy tolerance",
        keys: &["qemicore_answers_derivation_target"],
    },
    MethodCitations {
        module_path: "qemicore_opt::answers::transmission",
        name: "Transmission-coefficient uncertainty carried into a TST rate",
        keys: &["eckart_1930", "johnston_heicklen_1962", "qemicore_answers_derivation_transmission", "wigner_1932"],
    },
    MethodCitations {
        module_path: "qemicore_opt::answers::tst",
        name: "Canonical transition-state-theory rate constant",
        keys: &["eyring_1935", "fernandez_ramos_2007", "qemicore_answers_derivation_tst"],
    },
    MethodCitations {
        module_path: "qemicore_opt::answers::tunnelling",
        name: "Wigner and Eckart tunnelling transmission coefficients",
        keys: &["eckart_1930", "johnston_heicklen_1962", "qemicore_answers_derivation_tunnelling", "wigner_1932"],
    },
    MethodCitations {
        module_path: "qemicore_opt::cell",
        name: "Cell relaxation",
        keys: &["banerjee1985", "fletcher1970", "nielsen1985", "parrinello1981", "pfrommer1997"],
    },
    MethodCitations {
        module_path: "qemicore_opt::cluster_continuum::cycle",
        name: "Cluster-continuum solvation free energy by the monomer and water-cluster cycles",
        keys: &["aitken1926", "ben_naim_1978", "bryantsev_diallo_goddard_2008", "kelly_cramer_truhlar_2006_explicit", "qemicore_cluster_continuum_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_opt::cluster_continuum::placement",
        name: "Explicit first-shell water placement from the solute's electrostatic potential",
        keys: &["bondi1964", "gonzalez2010", "jorgensen1983", "qemicore_placement_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_opt::hessian::davidson",
        name: "Jacobi-Davidson lowest vibrational modes from Hessian-vector products",
        keys: &["davidson1975", "reiher2003", "sleijpen1996"],
    },
    MethodCitations {
        module_path: "qemicore_opt::hessian::o1numhess",
        name: "O1NumHess seminumerical Hessian",
        keys: &["bondi1964", "mantina2009", "wang2025o1numhess"],
    },
    MethodCitations {
        module_path: "qemicore_opt::internal::optimizer",
        name: "Delocalized internal-coordinate RFO optimization",
        keys: &["banerjee1985", "fletcher1970", "geometricHessianTransform", "geometricHowItWorks"],
    },
    MethodCitations {
        module_path: "qemicore_opt::internal::optimizer::reset",
        name: "Explicit chart-reset internal-coordinate RFO",
        keys: &["banerjee1985", "fletcher1970", "geometricHessianTransform", "geometricHowItWorks"],
    },
    MethodCitations {
        module_path: "qemicore_opt::internal::optimizer::resolution",
        name: "Explicit internal-optimizer energy-resolution recovery",
        keys: &["qemicore_energy_resolution"],
    },
    MethodCitations {
        module_path: "qemicore_opt::irc",
        name: "Intrinsic reaction coordinate",
        keys: &["bofill1994", "fukui1970", "gonzalez1990"],
    },
    MethodCitations {
        module_path: "qemicore_opt::isotope_species",
        name: "Complete proper-rotation isotope assignment orbits",
        keys: &["qemicore_isotope_orbits"],
    },
    MethodCitations {
        module_path: "qemicore_opt::isotope_spectra",
        name: "Complete isotope-resolved harmonic IR composition",
        keys: &["qemicore_isotope_ir"],
    },
    MethodCitations {
        module_path: "qemicore_opt::isotope_spectra::raman",
        name: "Complete isotope-resolved harmonic Raman composition",
        keys: &["qemicore_isotope_raman"],
    },
    MethodCitations {
        module_path: "qemicore_opt::isotope_spectra::thermo",
        name: "Native fixed-composition isotope mixture thermochemistry",
        keys: &["qemicore_isotope_thermo"],
    },
    MethodCitations {
        module_path: "qemicore_opt::md",
        name: "Born-Oppenheimer molecular dynamics for sampling",
        keys: &["bussi2007", "flyvbjerg1989", "leimkuhler2013", "qemicore_md_force_work", "steele2014", "swope1982"],
    },
    MethodCitations {
        module_path: "qemicore_opt::md::infrared",
        name: "MD dipole-autocorrelation infrared spectrum",
        keys: &["ramirez2004", "swope1982", "thomas2013"],
    },
    MethodCitations {
        module_path: "qemicore_opt::neb",
        name: "Climbing-image nudged elastic band",
        keys: &["bitzek2006", "henkelman2000a", "henkelman2000b", "jonsson1998"],
    },
    MethodCitations {
        module_path: "qemicore_opt::phonons",
        name: "Phonons by finite displacement in a supercell",
        keys: &["born1954", "kresse1995", "parlinski1997", "togo2015"],
    },
    MethodCitations {
        module_path: "qemicore_opt::phonons::conductivity",
        name: "Three-phonon lattice thermal conductivity",
        keys: &["simoncelli2019", "togo2015lifetimes"],
    },
    MethodCitations {
        module_path: "qemicore_opt::phonons::invariance",
        name: "Rotational invariance and equilibrium conditions for second-order force constants",
        keys: &["born1954", "lin2022invariance"],
    },
    MethodCitations {
        module_path: "qemicore_opt::phonons::non_analytic",
        name: "Non-analytic term of polar crystals at the zone centre",
        keys: &["born1954", "gonze1997"],
    },
    MethodCitations {
        module_path: "qemicore_opt::phonons::qha",
        name: "Quasi-harmonic approximation",
        keys: &["birch1947", "togo2015"],
    },
    MethodCitations {
        module_path: "qemicore_opt::phonons::reciprocal",
        name: "Interatomic force constants from dynamical matrices on a wave-vector grid",
        keys: &["baroni2001", "gonze1997", "royo2019", "royo2020"],
    },
    MethodCitations {
        module_path: "qemicore_opt::phonons::regression",
        name: "Projector-plus-regression force constants",
        keys: &["born1954", "eriksson2019", "seko2024", "togo2015"],
    },
    MethodCitations {
        module_path: "qemicore_opt::phonons::symmetric",
        name: "Symmetry-reduced finite displacements for phonons",
        keys: &["born1954", "parlinski1997", "togo2015"],
    },
    MethodCitations {
        module_path: "qemicore_opt::phonons::tdep",
        name: "Temperature-dependent effective force constants",
        keys: &["hellman2011", "shulumba2017"],
    },
    MethodCitations {
        module_path: "qemicore_opt::proper_symmetry",
        name: "Complete bounded proper-rotation permutation action",
        keys: &["qemicore_proper_action"],
    },
    MethodCitations {
        module_path: "qemicore_opt::raman",
        name: "Native harmonic Raman cross sections",
        keys: &["porezag1996", "qemicore_raman_cross_sections"],
    },
    MethodCitations {
        module_path: "qemicore_opt::rfo",
        name: "RFO geometry optimization",
        keys: &["banerjee1985", "fletcher1970", "lindh1995"],
    },
    MethodCitations {
        module_path: "qemicore_opt::saddle",
        name: "P-RFO transition-state search",
        keys: &["baker1986", "banerjee1985", "bofill1994"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo",
        name: "RRHO thermochemistry",
        keys: &["grimme2012", "li2015qrrho", "mcquarrie2000"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor",
        name: "Native finite-Fourier quantum hindered rotor",
        keys: &["qemicore_rotor_derivation", "rmg_hindered_rotor"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::axial_symmetry",
        name: "Labelled axial rotor cyclic groups",
        keys: &["axial_source_rights", "gilson_irikura_2010", "qemicore_axial_groups"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::correspondence",
        name: "Local mass-metric rotor-mode correspondence",
        keys: &["qemicore_rotor_correspondence"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::correspondence::paths",
        name: "Explicit model-path rotor-mode correspondence",
        keys: &["qemicore_rotor_model_paths"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::counting",
        name: "Joint rigid-torsion configurational counting",
        keys: &["gilson_irikura_2010", "qemicore_joint_counting_2026"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::equivariance",
        name: "Full-motion rotor model correspondence",
        keys: &["gilson_irikura_2010", "qemicore_rotor_equivariance_2026"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::geometry",
        name: "Explicit molecular rotor geometry and local projected inertia",
        keys: &["qemicore_rotor_geometry", "rmg_inertia_comparison"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::path",
        name: "Local constrained rotor curvature and relaxed-path metric",
        keys: &["qemicore_rotor_path"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::refinement",
        name: "Native rotor cutoff refinement and partition-tail guard",
        keys: &["qemicore_rotor_refinement", "teschl_minmax_rotor"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::replacement",
        name: "Explicit harmonic-mode replacement by native rotor spectra",
        keys: &["qemicore_rotor_composition"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::scan",
        name: "Native rigid torsional scans and checked Fourier fitting",
        keys: &["qemicore_rigid_scan", "rmg_scan_context"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::scan::model",
        name: "Native scan-derived variable-inertia rotor models",
        keys: &["qemicore_scan_metric"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::scan::model::refinement",
        name: "Joint native rotor model-grid and spectrum refinement",
        keys: &["qemicore_joint_rotor"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::scan::relaxed",
        name: "Native constrained relaxed torsional scans",
        keys: &["qemicore_relaxed_scan"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::scan::relaxed::audit",
        name: "Scan-wide relaxed torsional curvature and metric audit",
        keys: &["qemicore_relaxed_scan_audit"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::torsions",
        name: "Automatic torsion detection and mode assignment",
        keys: &["cordero2008", "pitzer1942"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::variable",
        name: "Intrinsic variable-inertia quantum rotor",
        keys: &["qemicore_variable_rotor"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::rotor::variable::refinement",
        name: "Variable-inertia rotor cutoff and thermal refinement",
        keys: &["qemicore_variable_tail"],
    },
    MethodCitations {
        module_path: "qemicore_opt::thermo::solvation",
        name: "Garza solvation entropy",
        keys: &["bondi1964", "garza2019"],
    },
    MethodCitations {
        module_path: "qemicore_opt::vibrations",
        name: "Harmonic vibrational analysis",
        keys: &["porezag1996", "wilson1955"],
    },
    MethodCitations {
        module_path: "qemicore_opt::vibrations::uncertainty",
        name: "Per-mode harmonic frequency uncertainty from a Hessian error model",
        keys: &["grimme2012", "li2015qrrho", "richardson1911", "wilson1955"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::conventional",
        name: "Native conventional lattice-basis selection",
        keys: &["conventional_axis_rules"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::conventional::crystal",
        name: "Native conventional crystal and affine-group transport",
        keys: &["conventional_affine_transport"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::ewald",
        name: "Native point-charge Ewald sum (bulk, slab and wire)",
        keys: &["abramowitz1964", "borwein2013", "deleeuw1980", "ewald1921", "harris2008", "heyes1977", "kittel2005", "onegin2023", "parry1975", "porto2000", "prc2012", "takahasi1974", "yeh1999"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::hall",
        name: "Native embedded ordinary Hall reference catalogue",
        keys: &["spglib_pinned_hall_table"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::hall::crystal",
        name: "Native conventional-crystal Hall and Wyckoff assignment",
        keys: &["hall_crystal_reference"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::hall::fit",
        name: "Native explicit-Hall-frame lattice and site fitting",
        keys: &["hall_crystal_reference"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::hall::matching",
        name: "Native all-setting Hall origin matching",
        keys: &["origin_affine_convention"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::kpoints",
        name: "Regular reciprocal mesh and symmetry-orbit reduction",
        keys: &["bradley1972", "monkhorst1976", "vasp_kpoints"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::niggli",
        name: "Native Niggli lattice reduction",
        keys: &["niggli_algorithm_specification"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::niggli::crystal",
        name: "Native Niggli crystal rebasing",
        keys: &["niggli_crystal_basis_conventions"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::origin",
        name: "Native same-basis affine origin matching",
        keys: &["origin_affine_convention"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::origin::exact",
        name: "Exact rational same-basis origin matching",
        keys: &["qemicore_exact_origin"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::origin::exact::inclusion",
        name: "Exact directional origin inclusion",
        keys: &["qemicore_exact_origin_inclusion"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::plane_wave",
        name: "Native Gamma-point plane-wave basis",
        keys: &["abinit_wavefunctions", "nielsen1985", "payne1992"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::plane_wave::coulomb",
        name: "Plane-wave uniform-background Coulomb model interaction",
        keys: &["babbush2018materials", "giuliani2005"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::point_group",
        name: "Native crystallographic point-group classification",
        keys: &["iucr_point_group_visualization", "rigault_metric_symmetry"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::primitive",
        name: "Native primitive-cell reduction",
        keys: &["crystallographic_translation_subgroups", "integer_row_hermite", "primitive_basis_conventions"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::action_groups",
        name: "Native compatible anchored action groups",
        keys: &["qemicore_anchored_action_groups", "qemicore_anchored_site_bounds", "rust_binary64_endpoints"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::affine_canonical",
        name: "Source-bound affine canonical representation",
        keys: &["qemicore_affine_canonical"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::affine_canonical::compare",
        name: "Source-bound cross-frame affine comparison",
        keys: &["qemicore_affine_compare"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::affine_canonical::constraints",
        name: "Exact original-source site constraints",
        keys: &["qemicore_site_constraints"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::affine_canonical::constraints::projector",
        name: "Full-rank original-source site projector",
        keys: &["qemicore_site_projector"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::affine_canonical::containment",
        name: "Source-bound cross-frame affine containment",
        keys: &["qemicore_affine_containment"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::automatic",
        name: "Native automatic symmetry orchestration",
        keys: &["qemicore_automatic_symmetry"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::candidates",
        name: "Native guarded strain-compatible rotation candidates",
        keys: &["qemicore_guarded_rotation_bounds", "rust_binary64_endpoints"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::joint_fit",
        name: "Native bounded joint inverse-metric fit",
        keys: &["bauschke_dykstra_2020", "boyd_vandenberghe_convex_2004", "qemicore_joint_inverse_metric"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::joint_fit::primitive",
        name: "Native source-relative supplied primitive fit",
        keys: &["bauschke_dykstra_2020", "boyd_vandenberghe_convex_2004", "qemicore_joint_inverse_metric", "qemicore_primitive_composition", "qemicore_translation_frame"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::joint_fit::source",
        name: "Original-source joint metric and site fitting",
        keys: &["qemicore_source_fit"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::joint_fit::source::family",
        name: "Complete original-source fitting family",
        keys: &["qemicore_source_fit_family"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::joint_fit::source::family::cross",
        name: "Complete source-family physical cross-validation",
        keys: &["qemicore_source_family_cross"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::joint_fit::source::family::selection",
        name: "Witness-backed candidate symmetry selection",
        keys: &["qemicore_source_selection"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::joint_fit::source::validation",
        name: "Stored-source physical witness validation",
        keys: &["qemicore_source_validation"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::lifted",
        name: "Native exact lifted-action translation resolution",
        keys: &["qemicore_lifted_affine_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::primitive_fits",
        name: "Native source-bound primitive fitting family",
        keys: &["qemicore_primitive_fits"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::primitive_search",
        name: "Native guarded supplied-primitive action search",
        keys: &["qemicore_guarded_primitive_search"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::primitive_searches",
        name: "Native source-bound primitive-search family",
        keys: &["qemicore_primitive_searches"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::site_candidates",
        name: "Native guarded anchored site/image candidates",
        keys: &["qemicore_anchored_site_bounds", "rust_binary64_endpoints"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::translation_frame",
        name: "Native exact translation-subgroup frame",
        keys: &["qemicore_translation_frame"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::translation_frames",
        name: "Native source-bound translation-frame family",
        keys: &["qemicore_translation_frames"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::symmetry::translation_search",
        name: "Native guarded pure-translation candidate search",
        keys: &["qemicore_translation_search"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::wyckoff",
        name: "Native Wyckoff reference catalogue",
        keys: &["wyckoff_reference_data"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::wyckoff::parameters",
        name: "Native minimal Wyckoff reference parameters",
        keys: &["wyckoff_site_reference"],
    },
    MethodCitations {
        module_path: "qemicore_pbc::wyckoff::site",
        name: "Native Wyckoff reference-point classification",
        keys: &["wyckoff_site_reference"],
    },
    MethodCitations {
        module_path: "qemicore_props::bader",
        name: "Native regular-grid weighted attraction basins",
        keys: &["yu2011bader"],
    },
    MethodCitations {
        module_path: "qemicore_props::bader::association",
        name: "Periodic supplied-basin site association",
        keys: &["qemicore_periodic_association"],
    },
    MethodCitations {
        module_path: "qemicore_props::bader::periodic",
        name: "Periodic supplied-density site populations",
        keys: &["qemicore_periodic_populations"],
    },
    MethodCitations {
        module_path: "qemicore_props::bader::periodic::convergence",
        name: "Periodic population spacing and phase convergence",
        keys: &["qemicore_periodic_grid_stability"],
    },
    MethodCitations {
        module_path: "qemicore_props::bond_order",
        name: "Native Mayer and Lowdin-Wiberg bond indices",
        keys: &["orca61population"],
    },
    MethodCitations {
        module_path: "qemicore_props::ecp",
        name: "Paired ECP frozen-core electric moments",
        keys: &["ecp_moment_definition"],
    },
    MethodCitations {
        module_path: "qemicore_props::esp::resp",
        name: "Native explicit, graph-assigned, shared and mapped-conformer two-stage RESP",
        keys: &["openff_resp"],
    },
    MethodCitations {
        module_path: "qemicore_props::gtensor",
        name: "EPR g-tensor of an unrestricted reference (RMC, one-electron gauge correction, spin-orbit/orbital-Zeeman term)",
        keys: &["helgaker2000", "hess1996amfi", "neese2005somf", "sun2018"],
    },
    MethodCitations {
        module_path: "qemicore_props::hirshfeld_i",
        name: "Iterative Hirshfeld stockholder populations",
        keys: &["bultinck2007hirshfeldi"],
    },
    MethodCitations {
        module_path: "qemicore_props::hyperfine",
        name: "First-order EPR hyperfine coupling tensors",
        keys: &["codata2018_magnetic", "stone2014_moments", "sun2018"],
    },
    MethodCitations {
        module_path: "qemicore_props::nmr",
        name: "Closed-shell NMR shielding tensors (GIAO and common gauge origin, RHF and RKS)",
        keys: &["sun2018"],
    },
    MethodCitations {
        module_path: "qemicore_props::operators",
        name: "Property operators in the active orbital basis",
        keys: &["buckingham1959", "helgaker2000", "lowdin1950", "mulliken1955"],
    },
    MethodCitations {
        module_path: "qemicore_props::soc",
        name: "Spin-orbit coupling by state interaction (TDA/CIS and CASCI states), phosphorescence rates",
        keys: &["condon1930ci", "helgaker2000", "neese2005somf"],
    },
    MethodCitations {
        module_path: "qemicore_pw::bands",
        name: "Non-self-consistent band structure and band gaps",
        keys: &["davidson1975", "kohn1965", "lin2016", "setyawan2010"],
    },
    MethodCitations {
        module_path: "qemicore_pw::davidson",
        name: "Block Davidson diagonalisation with a kinetic preconditioner",
        keys: &["davidson1975", "kresse1996", "payne1992", "teter1989"],
    },
    MethodCitations {
        module_path: "qemicore_pw::dfpt",
        name: "Density-functional perturbation theory at the zone centre (plane waves)",
        keys: &["baroni1986", "baroni2001", "ewald1921", "gonze1997", "kleinman1982", "louie1982"],
    },
    MethodCitations {
        module_path: "qemicore_pw::dfpt::phonon",
        name: "Density-functional perturbation theory at a finite phonon wave vector (plane waves)",
        keys: &["baroni2001", "ewald1921", "gonze1997"],
    },
    MethodCitations {
        module_path: "qemicore_pw::dfpt::quadrupole",
        name: "Dynamical quadrupoles from finite-q charge responses (plane waves)",
        keys: &["baroni2001", "brunin2020", "richardson1911", "royo2019"],
    },
    MethodCitations {
        module_path: "qemicore_pw::dipole",
        name: "Dipole correction of a slab in a periodic cell",
        keys: &["bengtsson1999", "neugebauer1992", "yeh1999"],
    },
    MethodCitations {
        module_path: "qemicore_pw::dos",
        name: "Density of states by Gaussian broadening",
        keys: &["methfessel1989", "monkhorst1976"],
    },
    MethodCitations {
        module_path: "qemicore_pw::exchange",
        name: "Exact exchange in plane waves with adaptively compressed exchange",
        keys: &["adamo1999", "gygi1986", "heyd2003", "lin2016", "payne1992", "spencer2008"],
    },
    MethodCitations {
        module_path: "qemicore_pw::fixed_potential",
        name: "Fixed electron chemical potential (grand-canonical) outer loop in a continuum electrolyte",
        keys: &["islam2023"],
    },
    MethodCitations {
        module_path: "qemicore_pw::forces",
        name: "Hellmann-Feynman forces in a plane-wave basis",
        keys: &["bengtsson1999", "dudarev1998", "feynman1939", "ihm1979", "kleinman1982", "louie1982", "nielsen1985"],
    },
    MethodCitations {
        module_path: "qemicore_pw::hamiltonian",
        name: "Plane-wave Kohn-Sham Hamiltonian applied by FFT",
        keys: &["hamann2013", "kleinman1982", "payne1992", "sun2011", "vansetten2018"],
    },
    MethodCitations {
        module_path: "qemicore_pw::hubbard",
        name: "DFT+U, rotationally invariant with an effective U",
        keys: &["anisimov1991", "cococcioni2005", "dudarev1998", "liechtenstein1995"],
    },
    MethodCitations {
        module_path: "qemicore_pw::ladder",
        name: "Measured cutoff and k-mesh convergence ladder",
        keys: &["monkhorst1976", "payne1992"],
    },
    MethodCitations {
        module_path: "qemicore_pw::noncollinear",
        name: "Non-collinear spin-density functional ground state with spinor plane waves",
        keys: &["dalcorso2005", "giannozzi2009", "hamann2013", "harris1985", "kerker1981", "kubler1988", "pulay1980", "qe_noncollinear_source", "vansetten2018", "vonbarth1972"],
    },
    MethodCitations {
        module_path: "qemicore_pw::scf",
        name: "Self-consistent plane-wave Kohn-Sham ground state",
        keys: &["bartok2019rscan", "bartok2019uspp", "chadi1973", "foulkes1989", "harris1985", "herbst2021ldos", "ihm1979", "kerker1981", "kohn1965", "kresse1996", "louie1982", "marzari1999", "mermin1965", "methfessel1989", "monkhorst1976", "neumann1996", "pulay1980", "sun2011", "sun2015", "vansetten2018", "white1994", "yao2017"],
    },
    MethodCitations {
        module_path: "qemicore_pw::solvation",
        name: "Self-consistent continuum solvation (SCCS) for plane waves, with linear, nonlinear and size-modified Poisson-Boltzmann electrolytes",
        keys: &["andreussi2012", "andreussi2014", "dupont2013", "environ_input", "islam2023", "mathew2019", "sundararaman2015"],
    },
    MethodCitations {
        module_path: "qemicore_pw::stress",
        name: "Stress tensor in a plane-wave basis at fixed plane-wave number",
        keys: &["kleinman1982", "louie1982", "nielsen1985", "spencer2008", "sun2011", "white1994"],
    },
    MethodCitations {
        module_path: "qemicore_pw::symmetry",
        name: "Space-group reduction of the k mesh with symmetrisation",
        keys: &["chadi1973", "monkhorst1976"],
    },
    MethodCitations {
        module_path: "qemicore_pw::twoscale",
        name: "Two-scale Brillouin-zone quadrature of a smeared metal",
        keys: &["cances2020", "harris1985", "koelling1986", "pickett1988", "shirley1996"],
    },
    MethodCitations {
        module_path: "qemicore_qir::block_encoding",
        name: "LCU block encoding of a Pauli sum (constructive)",
        keys: &["babbush2018", "childs2012", "low2019", "mottonen2004"],
    },
    MethodCitations {
        module_path: "qemicore_qir::nuclear",
        name: "First-quantized grid wavepacket propagation as circuits",
        keys: &["feit1982", "kassal2008", "ollitrault2020nonadiabatic"],
    },
    MethodCitations {
        module_path: "qemicore_qir::optimize",
        name: "Unitary-preserving circuit optimization passes",
        keys: &["barenco1995", "nam2018"],
    },
    MethodCitations {
        module_path: "qemicore_qir::qpe",
        name: "Textbook quantum phase estimation over a program node",
        keys: &["cleve1998", "kitaev1995", "nielsen2000"],
    },
    MethodCitations {
        module_path: "qemicore_qir::state_prep",
        name: "Real-amplitude state preparation by a rotation tree",
        keys: &["mottonen2004", "shende2006"],
    },
    MethodCitations {
        module_path: "qemicore_qir::trotter",
        name: "Trotter-Suzuki product formulas, lowered to circuits",
        keys: &["childs2021", "suzuki1991", "trotter1959"],
    },
    MethodCitations {
        module_path: "qemicore_qir::vibrational",
        name: "Bosonic Hamiltonians on qubits and their Trotter evolution",
        keys: &["mcardle2019", "ollitrault2020", "sawaya2020"],
    },
    MethodCitations {
        module_path: "qemicore_qir::vibronic",
        name: "Gaussian boson sampler for Franck-Condon profiles",
        keys: &["huh2015"],
    },
    MethodCitations {
        module_path: "qemicore_qir::walk",
        name: "Qubitization walk operator of an LCU block encoding",
        keys: &["babbush2018", "barenco1995", "low2019"],
    },
    MethodCitations {
        module_path: "qemicore_resource::bloch::double_factorization",
        name: "Double-factorization Bloch-orbital qubitization cost",
        keys: &["lee2021", "rubin2023"],
    },
    MethodCitations {
        module_path: "qemicore_resource::bloch::single_factorization",
        name: "Single-factorization Bloch-orbital qubitization cost",
        keys: &["lee2021", "rubin2023"],
    },
    MethodCitations {
        module_path: "qemicore_resource::bloch::sparse",
        name: "Sparse Bloch-orbital qubitization cost",
        keys: &["rubin2023"],
    },
    MethodCitations {
        module_path: "qemicore_resource::bosonic",
        name: "Bosonic simulation and photonic sampling costs",
        keys: &["campbell2022", "childs2021", "hoeffding1963", "huh2015"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace",
        name: "Finite-matrix active-subspace loss bound",
        keys: &["qemicore_active_subspace_bound"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants",
        name: "Enclosed determinant active-space restriction",
        keys: &["qemicore_determinant_bound"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed",
        name: "Enclosed orbital-transform active-space bound",
        keys: &["qemicore_transformed_bound"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::comparison",
        name: "Actual active-operator comparison bound",
        keys: &["qemicore_active_operator_comparison"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized",
        name: "Enclosed factor-input active-operator comparison",
        keys: &["qemicore_factor_enclosure"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::df",
        name: "Enclosed finite-table and integer-angle DF operator",
        keys: &["qemicore_finite_df_enclosure"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::df::allocation",
        name: "Enclosed original-source DF family allocation",
        keys: &["qemicore_enclosed_df_allocation"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::orbital",
        name: "Enclosed integer-turn orbital projector",
        keys: &["qemicore_integer_orbital_enclosure"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::residual",
        name: "Enclosed actual AO factorization residual",
        keys: &["qemicore_actual_factor_residual"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::retained",
        name: "Enclosed retained-source active comparison",
        keys: &["qemicore_retained_source_active"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::sf",
        name: "Enclosed finite-table SF operator",
        keys: &["qemicore_finite_sf_enclosure"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::thc",
        name: "Enclosed finite-table and integer-angle THC operator",
        keys: &["qemicore_finite_thc_enclosure"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::thc::allocation",
        name: "Enclosed original-source THC width allocation",
        keys: &["qemicore_enclosed_thc_allocation"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::thc::allocation::family",
        name: "Enclosed original-source THC rank and width family",
        keys: &["qemicore_enclosed_thc_family"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::thc::preparation",
        name: "Enclosed flagged THC preparation",
        keys: &["qemicore_thc_preparation_enclosure"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::factorized::uniform",
        name: "Enclosed flagged uniform preparation",
        keys: &["qemicore_uniform_enclosure"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::metric",
        name: "Enclosed orthonormality correction for a supplied overlap",
        keys: &["lowdin1950", "qemicore_supplied_overlap_metric"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::determinants::transformed::projection",
        name: "Explicit enclosed Hermitian active projection",
        keys: &["qemicore_hermitian_projection"],
    },
    MethodCitations {
        module_path: "qemicore_resource::budget::active_subspace::gaussian",
        name: "Enclosed AO integrals of s-type Gaussians",
        keys: &["boys1950", "qemicore_s_gaussian_enclosure", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_resource::counts",
        name: "Per-encoding logical counts and Azure-named export",
        keys: &["beverland2022", "jones2013toffoli", "lee2021"],
    },
    MethodCitations {
        module_path: "qemicore_resource::dynamics",
        name: "Product-formula step bound for real-time evolution",
        keys: &["childs2021", "lloyd1996"],
    },
    MethodCitations {
        module_path: "qemicore_resource::encoding",
        name: "Block-encoding Toffoli costs",
        keys: &["berry2019", "lee2021", "vonburg2021"],
    },
    MethodCitations {
        module_path: "qemicore_resource::encoding::thc",
        name: "Nonorthogonal THC logical resource costs",
        keys: &["lee2021", "openfermion_thc_cost", "thc_coefficient_triangle", "thc_rotation_triangle"],
    },
    MethodCitations {
        module_path: "qemicore_resource::factory",
        name: "Serial and parallel 15-to-1 magic-state factory scenarios",
        keys: &["gidney2024cultivation", "jones2013toffoli", "litinski2019game"],
    },
    MethodCitations {
        module_path: "qemicore_resource::first_quantized",
        name: "First-quantized plane-wave qubitization cost",
        keys: &["su2021"],
    },
    MethodCitations {
        module_path: "qemicore_resource::first_quantized::pseudopotential",
        name: "First-quantized plane-wave qubitization with GTH pseudopotentials",
        keys: &["berry2024", "su2021"],
    },
    MethodCitations {
        module_path: "qemicore_resource::hamiltonian::sector::block",
        name: "Native multi-root sector Ritz search",
        keys: &["bai2000"],
    },
    MethodCitations {
        module_path: "qemicore_resource::hubbard::block_encoding",
        name: "Hubbard-model LCU block encoding, constructed as a circuit",
        keys: &["babbush2018", "childs2012", "jordan1928"],
    },
    MethodCitations {
        module_path: "qemicore_resource::hubbard::qubitization",
        name: "Qubitized walk for the square-lattice Hubbard model, leading order",
        keys: &["babbush2018"],
    },
    MethodCitations {
        module_path: "qemicore_resource::hubbard::trotter",
        name: "Trotterised phase estimation of the square-lattice Hubbard model",
        keys: &["campbell2022", "gidney2018", "kivlichan2020"],
    },
    MethodCitations {
        module_path: "qemicore_resource::materials::convergence",
        name: "Cutoff, k-mesh and supercell extrapolation terms",
        keys: &["aitken1926", "makov1995", "richardson1911"],
    },
    MethodCitations {
        module_path: "qemicore_resource::materials::downfolding",
        name: "Downfolding term from model-parameter sensitivities",
        keys: &["feynman1939", "georges1996", "hubbard1963", "kanamori1963", "richardson1911"],
    },
    MethodCitations {
        module_path: "qemicore_resource::materials::eos",
        name: "Equation-of-state comparison: Birch-Murnaghan fit, Delta, epsilon and nu",
        keys: &["acwfscripts", "birch1947", "bosoni2024", "lejaeghere2016"],
    },
    MethodCitations {
        module_path: "qemicore_resource::materials::pseudopotential",
        name: "Pseudopotential error term calibrated on the ACWF all-electron equations of state",
        keys: &["acwfscripts", "bosoni2024", "lejaeghere2016", "shafer2008conformal", "vansetten2018"],
    },
    MethodCitations {
        module_path: "qemicore_resource::qec",
        name: "Surface code resource model",
        keys: &["dennis2002", "fowler2012", "litinski2019"],
    },
    MethodCitations {
        module_path: "qemicore_resource::qec::bivariate_bicycle",
        name: "Bivariate bicycle qLDPC memory model",
        keys: &["bravyi2024", "litinski2019"],
    },
    MethodCitations {
        module_path: "qemicore_resource::sparsity",
        name: "Native ordered Hamiltonian coefficient sparsity",
        keys: &["berry2019"],
    },
    MethodCitations {
        module_path: "qemicore_resource::thc",
        name: "Native tensor hypercontraction",
        keys: &["lee2021"],
    },
    MethodCitations {
        module_path: "qemicore_resource::trotter_check",
        name: "Trotter step bound checked by running",
        keys: &["childs2021", "suzuki1991"],
    },
    MethodCitations {
        module_path: "qemicore_scf::basis_adapt",
        name: "Energy-adapted basis-set contraction",
        keys: &["lee1997", "pulay1969"],
    },
    MethodCitations {
        module_path: "qemicore_scf::cpks",
        name: "Native static coupled-perturbed Kohn-Sham response",
        keys: &["qemicore_supplied_response_contract"],
    },
    MethodCitations {
        module_path: "qemicore_scf::cpks::complex",
        name: "Native complex supplied-operator static HF/KS response",
        keys: &["native_complex_response"],
    },
    MethodCitations {
        module_path: "qemicore_scf::cpks::complex::directional",
        name: "Complex moving-metric supplied HF/KS response",
        keys: &["native_complex_directional_response"],
    },
    MethodCitations {
        module_path: "qemicore_scf::cpks::directional",
        name: "Native moving-metric directional Kohn-Sham response",
        keys: &["qemicore_supplied_response_contract"],
    },
    MethodCitations {
        module_path: "qemicore_scf::cpks::directional::operators",
        name: "Supplied-operator moving-metric Kohn-Sham response",
        keys: &["qemicore_supplied_response_contract"],
    },
    MethodCitations {
        module_path: "qemicore_scf::cpks::operators",
        name: "Supplied-operator static coupled-perturbed Kohn-Sham response",
        keys: &["qemicore_supplied_response_contract"],
    },
    MethodCitations {
        module_path: "qemicore_scf::finite_basis",
        name: "Shared real finite-basis Hartree–Fock and contributed SCF",
        keys: &["davidson1973", "pople1954", "roothaan1951", "roothaan1960", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_scf::finite_basis::complex",
        name: "Native complex supplied-Hamiltonian SCF",
        keys: &["native_complex_scf"],
    },
    MethodCitations {
        module_path: "qemicore_scf::finite_basis::contributed",
        name: "Supplied finite-basis contributed SCF",
        keys: &["qemicore_contribution_contract"],
    },
    MethodCitations {
        module_path: "qemicore_scf::finite_basis::contributed::adapter",
        name: "Checked supplied Fock contribution",
        keys: &["qemicore_contribution_contract"],
    },
    MethodCitations {
        module_path: "qemicore_scf::model",
        name: "Native open-shell ECP model references",
        keys: &["davidson1973", "pople1954", "roothaan1960"],
    },
    MethodCitations {
        module_path: "qemicore_scf::model::extended",
        name: "Native extended-envelope HF models",
        keys: &["davidson1973", "pople1954", "roothaan1960"],
    },
    MethodCitations {
        module_path: "qemicore_scf::model::general",
        name: "Native general-ECP HF models",
        keys: &["davidson1973", "pople1954", "roothaan1960"],
    },
    MethodCitations {
        module_path: "qemicore_scf::model::ks",
        name: "Native contributed valence ECP SCF",
        keys: &["qemicore_contribution_contract"],
    },
    MethodCitations {
        module_path: "qemicore_scf::model::ks::general",
        name: "Native contributed valence SCF on the general ECP model",
        keys: &["qemicore_contribution_contract"],
    },
    MethodCitations {
        module_path: "qemicore_scf::model::ks::general::gradient",
        name: "Stationary contributed valence gradients on the general ECP model",
        keys: &["native_contributed_derivative"],
    },
    MethodCitations {
        module_path: "qemicore_scf::model::ks::gradient",
        name: "Stationary contributed valence ECP gradients",
        keys: &["native_contributed_derivative"],
    },
    MethodCitations {
        module_path: "qemicore_scf::provider",
        name: "Molecular SCF on a caller-supplied two-electron interaction",
        keys: &["pople1954", "roothaan1951", "roothaan1960"],
    },
    MethodCitations {
        module_path: "qemicore_scf::provider::rijcosx",
        name: "RI-J + COSX Fock route with a grid schedule",
        keys: &["helmichparis2021", "izsak2011", "neese2003", "neese2009"],
    },
    MethodCitations {
        module_path: "qemicore_scf::provider::screened",
        name: "Screened integral-direct SCF with a propagated energy bound",
        keys: &["almlof1982", "haser1989"],
    },
    MethodCitations {
        module_path: "qemicore_scf::rhf",
        name: "RHF",
        keys: &["kahl2017deflated", "kohn1965", "lowdin1950", "pople1979derivatives", "pulay1980", "roothaan1951", "seeger1977", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_scf::rhf::analytic_model",
        name: "Native analytic-angular model RHF",
        keys: &["roothaan1951"],
    },
    MethodCitations {
        module_path: "qemicore_scf::rhf::analytic_model::wide",
        name: "Native wider-domain analytic-angular model RHF",
        keys: &["roothaan1951"],
    },
    MethodCitations {
        module_path: "qemicore_scf::rohf",
        name: "ROHF",
        keys: &["davidson1973", "gamess_rohf", "kahl2017deflated", "pople1954", "pulay1980", "roothaan1960", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_scf::uhf",
        name: "UHF",
        keys: &["amos1961", "kahl2017deflated", "pople1954", "pulay1980", "seeger1977", "slattery2023quotr", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_scf::x2c",
        name: "Native SF-X2C-1e RHF/UHF/ROHF references",
        keys: &["codata2018_x2c", "orca_x2c_equations", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_scf::x2c::ks",
        name: "Native contributed SF-X2C-1e KS iteration",
        keys: &["codata2018_x2c", "kohn1965", "orca_x2c_equations", "szabo1996"],
    },
    MethodCitations {
        module_path: "qemicore_sim::frame",
        name: "Pauli-frame sampler for noisy Clifford circuits",
        keys: &["aaronson2004", "gidney2021", "steele2014"],
    },
    MethodCitations {
        module_path: "qemicore_sim::logical",
        name: "Logical-level noiseless execution with resource trace",
        keys: &["bravyi2005", "matsumoto2008", "nielsen2000", "steele2014"],
    },
    MethodCitations {
        module_path: "qemicore_sim::memory",
        name: "Rotated surface-code memory experiment with union-find and minimum-weight perfect-matching decoding",
        keys: &["delfosse2020", "delfosse2021", "dennis2002", "edmonds1965", "fowler2012", "galil1986", "gidney2021", "gidney2021honeycomb", "huang2020weighted", "kolmogorov2009"],
    },
    MethodCitations {
        module_path: "qemicore_sim::mps",
        name: "Matrix-product-state simulator",
        keys: &["barenco1995", "hestenes1958", "schollwock2011", "steele2014", "vidal2003"],
    },
    MethodCitations {
        module_path: "qemicore_sim::stabilizer",
        name: "Stabilizer (Clifford) tableau simulator",
        keys: &["aaronson2004", "gottesman1998", "steele2014"],
    },
    MethodCitations {
        module_path: "qemicore_sim::statevector",
        name: "Dense statevector simulator",
        keys: &["nielsen2000", "steele2014"],
    },
    MethodCitations {
        module_path: "qemicore_sim::synthesis",
        name: "Clifford+T approximation of a z rotation by exhaustive normal-form search",
        keys: &["matsumoto2008", "nielsen2000"],
    },
    MethodCitations {
        module_path: "qemicore_sim::tensornet",
        name: "General tensor-network contraction of a unitary circuit",
        keys: &["markov2008"],
    },
    MethodCitations {
        module_path: "qemicore_solv::cavity",
        name: "Smooth solute cavity (switching/Gaussian discretisation)",
        keys: &["alvarez2013", "bondi1964", "klamt1993", "lange2010", "mantina2009", "york1999"],
    },
    MethodCitations {
        module_path: "qemicore_solv::conductor",
        name: "Ideal-conductor (epsilon -> infinity) screening surface, sigma-profile and .cosmo export",
        keys: &["bell2020", "klamt1993", "lange2010"],
    },
    MethodCitations {
        module_path: "qemicore_solv::cosmosac",
        name: "COSMO-SAC activity coefficients (2002 and 2010) on qemicore conductor surfaces",
        keys: &["bell2020", "ben_naim_1978", "cordero2008", "hsieh2010", "lang2012", "lin2002"],
    },
    MethodCitations {
        module_path: "qemicore_solv::cpcm",
        name: "Conductor-like continuum solvation (C-PCM / COSMO)",
        keys: &["barone1998", "born1920", "hestenes1952", "klamt1993", "lange2010", "marenich2009", "onsager1936", "york1999"],
    },
    MethodCitations {
        module_path: "qemicore_solv::embedding",
        name: "Electrostatic embedding in external point or Gaussian charges",
        keys: &["field1990", "warshel1976", "york1999"],
    },
    MethodCitations {
        module_path: "qemicore_solv::gradient",
        name: "Analytic Hartree-Fock and Kohn-Sham gradients in a continuum, in SMD or in external charges",
        keys: &["barone1998", "field1990", "lange2010"],
    },
    MethodCitations {
        module_path: "qemicore_solv::nonequilibrium",
        name: "Nonequilibrium continuum response (optical and static C-PCM/COSMO kernels)",
        keys: &["barone1998", "guido2016pisalr", "herbert2022", "klamt1993"],
    },
    MethodCitations {
        module_path: "qemicore_solv::outlying",
        name: "Outlying-charge correction by separate renormalisation of nuclear and electronic surface charges",
        keys: &["barone1998", "herbert2022"],
    },
    MethodCitations {
        module_path: "qemicore_solv::residual_features",
        name: "Physics features of an SMD calculation for a learned residual correction",
        keys: &["alibakhshi2021mlpcm", "bell2020", "marenich2009"],
    },
    MethodCitations {
        module_path: "qemicore_solv::sccs::molecular",
        name: "Density-based (SCCS) continuum solvation for Gaussian-basis molecules, shared with the plane-wave engine, on a free-space grid",
        keys: &["andreussi2012", "fisicaro2016", "martyna1999", "qemicore_sccs_molecular_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_solv::sensitivity",
        name: "Cavity-radius and dielectric sensitivities of continuum solvation, with a first-order certificate",
        keys: &["barone1998", "born1920", "cances1997", "herbert2022", "lange2010", "marenich2009", "york1999"],
    },
    MethodCitations {
        module_path: "qemicore_solv::smd",
        name: "SMD universal solvation model (IEF-PCM bulk electrostatics + CDS)",
        keys: &["bondi1964", "cances1997", "engelage2018", "hestenes1952", "kirkwood1934", "lange2010", "marenich2009", "marenich2009si", "saad1986", "winget1999mnsddb"],
    },
    MethodCitations {
        module_path: "qemicore_solv::sum",
        name: "Sum of Fock contributions",
        keys: &["becke1993", "roothaan1951"],
    },
    MethodCitations {
        module_path: "qemicore_stateprep::dmrg",
        name: "Minimal native two-site DMRG for an active space",
        keys: &["davidson1975", "ren2020", "schollwock2011", "white1992", "white1999"],
    },
    MethodCitations {
        module_path: "qemicore_stateprep::entropy",
        name: "Orbital entropies and mutual information of a matrix-product state",
        keys: &["legeza2003", "rissler2006"],
    },
    MethodCitations {
        module_path: "qemicore_stateprep::mps_prep",
        name: "Preparation of a matrix-product state by sequential generation",
        keys: &["householder1958", "mottonen2004", "schon2005"],
    },
    MethodCitations {
        module_path: "qemicore_stateprep::overlap",
        name: "Overlap analysis of an initial state for phase estimation",
        keys: &["eckart1930", "module_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_stateprep::sum_of_slaters",
        name: "Preparation of a sum of Slater determinants",
        keys: &["barenco1995", "fomichev2024", "moller1934", "mottonen2004"],
    },
    MethodCitations {
        module_path: "qemicore_uq::estimator::empirical",
        name: "Recorded native empirical error estimator",
        keys: &["qemicore_empirical_interval", "shafer2008conformal"],
    },
    MethodCitations {
        module_path: "qemicore_uq::estimator::group",
        name: "Native group-level split-conformal error estimator",
        keys: &["angelopoulos2022split"],
    },
    MethodCitations {
        module_path: "qemicore_uq::estimator::split",
        name: "Native held-out split-conformal error estimator",
        keys: &["angelopoulos2022split"],
    },
    MethodCitations {
        module_path: "qemicore_uq::learned::calibrate",
        name: "Split-conformal interval and out-of-distribution envelope of a learned rung",
        keys: &["angelopoulos2022split", "qemicore_delta_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_uq::learned::descriptor",
        name: "Coulomb-matrix eigenvalue descriptor",
        keys: &["qemicore_delta_derivation", "rupp2012"],
    },
    MethodCitations {
        module_path: "qemicore_uq::learned::exchange",
        name: "Exchangeability tests of a learned rung's query",
        keys: &["qemicore_learned_forces_derivation", "shafer2008conformal", "vovk2005algorithmic"],
    },
    MethodCitations {
        module_path: "qemicore_uq::learned::forces",
        name: "Forces of a learned rung and their held-out interval",
        keys: &["angelopoulos2022split", "qemicore_learned_forces_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_uq::learned::gp",
        name: "Gaussian-process regression on energies and gradients",
        keys: &["qemicore_delta_derivation", "rasmussen_williams_2006"],
    },
    MethodCitations {
        module_path: "qemicore_uq::learned::invariants",
        name: "Pair-power-mean descriptor",
        keys: &["braams2009pip", "hansen2015bob", "qemicore_learned_forces_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_uq::learned::residual",
        name: "Gaussian-process residual correction of a physical model against experiment, calibrated on held-out chemical groups",
        keys: &["alibakhshi2021mlpcm", "angelopoulos2022split", "qemicore_residual_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_uq::learned::train",
        name: "Local-first training of a learned rung",
        keys: &["qemicore_delta_derivation", "ramakrishnan2015"],
    },
    MethodCitations {
        module_path: "qemicore_uq::posterior",
        name: "Linearised (Gauss-Newton / Laplace) Bayesian posterior over model parameters, with an evidence-fitted model discrepancy",
        keys: &["mackay1992", "qemicore_posterior_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_uq::propagate::delta",
        name: "First-order (delta-method) interval propagation with a second-order remainder",
        keys: &["gum_2008", "qemicore_propagation_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_uq::propagate::linear",
        name: "Exact interval propagation through a linear combination",
        keys: &["gum_2008", "qemicore_propagation_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_uq::propagate::monotone",
        name: "Exact interval propagation through a monotone map by endpoint mapping",
        keys: &["moore_1966", "qemicore_propagation_derivation"],
    },
    MethodCitations {
        module_path: "qemicore_uq::reference_class",
        name: "Native reference-flag class rule and its held-out class bundle",
        keys: &["angelopoulos2022split", "seeger1977"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::active_ed",
        name: "Exact diagonalisation of an active space or of an Anderson impurity model with a discrete bath",
        keys: &["anderson1961", "bauer2016", "bowdler1968", "caffarel1994", "georges1996", "haydock1972", "lanczos1950"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::afqmc",
        name: "Constrained-path auxiliary-field quantum Monte Carlo for a Hubbard cluster",
        keys: &["flyvbjerg1989", "hirsch1983", "zhang1997"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::bloch",
        name: "Bloch states on a full uniform mesh at fixed self-consistent potential",
        keys: &["davidson1975", "kohn1965", "marzari1997"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::bse",
        name: "Periodic static-screening Bethe-Salpeter equation for insulators at q = 0 in plane waves (research track)",
        keys: &["casida1995", "delsole1993", "gygi1986", "onida2002", "rohlfing2000", "wiser1963"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::crossover",
        name: "Classical crossover baseline on a half-filled Hubbard cluster",
        keys: &["georges1996", "lanczos1950", "zhang1997"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::crpa",
        name: "Static constrained RPA screened interactions between Wannier functions",
        keys: &["aryasetiawan2004", "gygi1986", "hybertsen1987", "ismailbeigi2006", "lindhard1954", "makov1995", "sasioglu2011", "wehling2011", "wiser1963"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::disentangle",
        name: "Disentanglement of entangled bands into an optimal subspace",
        keys: &["marzari1997", "marzari2012", "souza2001"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::dmft",
        name: "Single-site dynamical mean-field theory of the one-band Hubbard model with an exact-diagonalisation impurity solver",
        keys: &["caffarel1994", "georges1996", "marquardt1963", "metzner1989"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::ed",
        name: "Exact diagonalisation of a Hubbard cluster in one particle-number sector",
        keys: &["hubbard1963", "lanczos1950"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::frequency",
        name: "Constrained RPA screened interactions between Wannier functions at imaginary frequencies",
        keys: &["adler1962", "aryasetiawan2004", "hybertsen1987", "wiser1963"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::gw",
        name: "Periodic G0W0 quasiparticle energies of insulators in plane waves (research track)",
        keys: &["adler1962", "gygi1986", "hedin1965", "hybertsen1987", "spencer2008", "vidberg1977", "wiser1963", "zhu2021"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::head",
        name: "Long-wavelength limit of the polarisation: k.p head and wings",
        keys: &["adler1962", "baroni1986", "hybertsen1987", "wiser1963", "yan2011"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::interactions",
        name: "Bare Coulomb interactions between Wannier functions",
        keys: &["aryasetiawan2004", "hubbard1963", "ismailbeigi2006", "makov1995", "marzari2012"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::interpolate",
        name: "Wannier interpolation and the real-space tight-binding Hamiltonian",
        keys: &["marzari1997", "marzari2012", "mostofi2008", "yates2007"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::kanamori",
        name: "Exact diagonalisation of a multi-orbital Hubbard-Kanamori cluster in one particle-number sector",
        keys: &["feynman1939", "georges2013", "kanamori1963", "lanczos1950"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::mlwf",
        name: "Maximally localised Wannier functions of an isolated group of states",
        keys: &["lowdin1950", "marzari1997", "marzari2012", "mostofi2008"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::model",
        name: "Downfolded model with typed error terms and its Hubbard-class reduction",
        keys: &["aryasetiawan2004", "hubbard1963", "marzari2012", "souza2001"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::overlaps",
        name: "Finite-difference vectors, overlap matrices and trial-function projections",
        keys: &["conway1992", "marzari1997", "marzari2012", "mostofi2008"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::polarisation",
        name: "Independent-particle polarisation in plane waves, static and at imaginary frequencies",
        keys: &["adler1962", "aryasetiawan2004", "hybertsen1987", "lindhard1954", "sasioglu2011", "wiser1963"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::spectral",
        name: "Constrained RPA screened interactions between Wannier functions at complex frequencies: real-axis U(omega) with a broadening, the imaginary axis without time-reversal symmetry, and the Drude limit of a metal",
        keys: &["adler1962", "aryasetiawan2004", "mermin1970", "wiser1963"],
    },
    MethodCitations {
        module_path: "qemicore_wannier::velocity",
        name: "Velocity matrix elements with the nonlocal pseudopotential commutator",
        keys: &["baroni1986", "hybertsen1987"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::counterpoise",
        name: "Native fixed-geometry counterpoise",
        keys: &["boys1970counterpoise"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::density_corrected",
        name: "Density-corrected DFT (HF-DFT) through the job layer",
        keys: &["kohn1965", "sim2018"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::double_hybrid",
        name: "Double-hybrid density functionals",
        keys: &["grimme2003", "grimme2006doublehybrid", "kozuch2013", "santra2019"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::focal_point",
        name: "MP2 focal-point composite",
        keys: &["csaszar1998", "east1993", "helgaker1997"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::force_cost",
        name: "Derivative Hamiltonians of the quantum-force cost model",
        keys: &["feynman1939", "pulay1969", "qemicore_force_assembly"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::frequency_response::spectroscopy",
        name: "Unscreened native RHF frequency spectroscopy adapter",
        keys: &["mcmurchie1978"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::mcpdft",
        name: "Multiconfiguration pair-density functional theory through the job layer",
        keys: &["king2022", "limanni2014", "mostafanejad2019", "pandharkar2020"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::stationary::budget",
        name: "One budget for a quantum energy difference",
        keys: &["gum_2008", "qemicore_barrier_budget"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::stationary::overlap",
        name: "Overlap of the active spaces of two structures",
        keys: &["bjorck1973", "kabsch1976", "lowdin1950"],
    },
    MethodCitations {
        module_path: "qemicore_workflow::vibronic::analysis",
        name: "Vibronic band from two stored harmonic analyses",
        keys: &["duschinsky1937", "huang1950", "qemicore_vibronic_workflow", "sharp1964"],
    },
];
