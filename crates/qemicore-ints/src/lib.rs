//! Molecular integrals: the engine trait, its backends, screening, density
//! fitting, and the relativistic transforms.

pub mod autoaux;
pub mod autodiff;
pub mod backend;
pub mod boys;
pub mod cholesky;
pub mod df;
pub mod df_gradient;
pub mod direct;
pub mod engine;
pub mod esp;
pub mod f12;
pub mod gradient;
pub mod magnetic;
pub mod one_electron;
pub mod operator;
pub mod packed;
pub mod range_separated;
pub mod relativistic;
pub mod repulsion;
pub mod rij;
pub mod screening;
pub mod seminumerical_k;
pub mod site_potential;
pub mod two_electron;

pub use backend::native::{ClassProfile, MdEngine, MdKernelEngine, SOnlyEngine};
pub use direct::Direct;
pub use engine::{
    Axis, Derivative, EriKernel, IntegralEngine, MAX_CARTESIAN_MOMENT_RANK, OneElectronOperator,
    Screening, eri_index,
};
pub use packed::{EriArray, PackedEri};
pub use repulsion::{Orbitals, Repulsion};
