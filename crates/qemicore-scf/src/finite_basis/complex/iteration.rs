use super::{
    C, Channel, Ctx, Hamiltonian, Matrix, Metadata, Result, Settings, State, algebra as a,
    hermitian, invalid, numeric,
};
use crate::{
    diis::Diis,
    fock::{Density, FockContribution},
};
use qemicore_common::QError;

#[derive(Clone, Copy)]
pub(super) struct Problem<'a> {
    pub ctx: &'a Ctx,
    pub provider: &'a Ctx,
    pub callback: &'a Ctx,
    pub h: Hamiltonian<'a>,
    pub x: &'a Matrix<C>,
    pub occupied: [usize; 2],
    pub settings: Settings,
    pub term: Option<&'a dyn FockContribution<C>>,
    pub metadata: Option<Metadata>,
    pub closed: bool,
}

pub(super) fn solve(p: Problem<'_>, mut c: [Matrix<C>; 2], storage: Ctx) -> Result<State> {
    let mut diis = Diis::new(p.settings.diis_space);
    let mut previous: Option<[Matrix<C>; 2]> = None;
    let mut residual = f64::INFINITY;
    for iteration in 1..=p.settings.max_iterations {
        p.ctx.check_cancelled()?;
        let density = [
            a::density(p.ctx, &c[0], p.occupied[0])?,
            a::density(p.ctx, &c[1], p.occupied[1])?,
        ];
        let (energy, f) = physical(&p, &density)?;
        let errors = [
            a::error(p.ctx, p.h.overlap, &density[0], &f[0], p.x)?,
            a::error(p.ctx, p.h.overlap, &density[1], &f[1], p.x)?,
        ];
        residual = a::norm(&errors)?;
        p.ctx.progress(
            Some(u64::from(iteration)),
            Some(energy + p.h.constant.as_hartree()),
            None,
        );
        p.ctx.check_cancelled()?;
        if residual <= p.settings.convergence {
            return finish(&p, c, density, f, energy, (iteration, residual), storage);
        }
        let packed = diis.extrapolate(a::pack(&f), &a::pack(&errors))?;
        let mut trial = a::unpack(&packed, p.h.core.rows())?;
        if let Some(old) = &previous {
            for spin in 0..2 {
                trial[spin] = a::combine(
                    &a::scaled(&trial[spin], 1. - p.settings.damping)?,
                    &old[spin],
                    p.settings.damping,
                )?;
            }
        }
        c[0] = a::diagonalize(p.ctx, &trial[0], p.x)?;
        c[1] = if p.closed {
            c[0].clone()
        } else {
            a::diagonalize(p.ctx, &trial[1], p.x)?
        };
        previous = Some(f);
    }
    Err(QError::ScfNoConvergence {
        iterations: p.settings.max_iterations,
        residual,
        threshold: p.settings.convergence,
        stage: p.ctx.scope().into(),
    })
}

fn checked(p: &Problem<'_>, m: &Matrix<C>) -> Result<()> {
    if m.rows() != p.h.core.rows() {
        return Err(invalid("provider/callback matrix dimension mismatch"));
    }
    hermitian::validate(p.ctx, m)
}

fn physical(p: &Problem<'_>, density: &[Matrix<C>; 2]) -> Result<(f64, [Matrix<C>; 2])> {
    let (ja, ka, jb, kb) =
        p.h.interaction
            .build_jk_pair(p.provider, &density[0], &density[1])?;
    p.ctx.check_cancelled()?;
    for m in [&ja, &ka, &jb, &kb] {
        checked(p, m)?;
    }
    let exchange = p.metadata.map_or(1., |m| m.exact_exchange);
    let j = a::combine(&ja, &jb, 1.)?;
    let g = [
        a::combine(&j, &ka, -exchange)?,
        a::combine(&j, &kb, -exchange)?,
    ];
    let mut f = [
        a::combine(p.h.core, &g[0], 1.)?,
        a::combine(p.h.core, &g[1], 1.)?,
    ];
    let mut energy = 0.;
    for spin in 0..2 {
        energy += a::trace(p.ctx, &density[spin], p.h.core)?
            + 0.5 * a::trace(p.ctx, &density[spin], &g[spin])?;
    }
    if let Some(term) = p.term {
        let total = if p.closed {
            Some(a::combine(&density[0], &density[1], 1.)?)
        } else {
            None
        };
        let input = match total.as_ref() {
            Some(total) => Density::Restricted(total),
            None => Density::Unrestricted {
                alpha: &density[0],
                beta: &density[1],
            },
        };
        let contribution = term.evaluate(p.callback, &input)?;
        p.ctx.check_cancelled()?;
        if !contribution.energy.is_finite() {
            return Err(numeric("nonfinite contribution energy"));
        }
        energy += contribution.energy;
        if let Some(v) = contribution.fock {
            checked(p, v.alpha())?;
            checked(p, v.beta())?;
            if p.closed && v.alpha() != v.beta() {
                return Err(invalid(
                    "restricted contribution spin potentials must agree",
                ));
            }
            f[0] = a::combine(&f[0], v.alpha(), 1.)?;
            f[1] = a::combine(&f[1], v.beta(), 1.)?;
        }
    }
    for m in &f {
        checked(p, m)?;
    }
    if p.closed && f[0] != f[1] {
        return Err(invalid("restricted physical Focks must agree"));
    }
    if !energy.is_finite() || !(energy + p.h.constant.as_hartree()).is_finite() {
        return Err(numeric("nonfinite SCF energy"));
    }
    Ok((energy, f))
}

fn finish(
    p: &Problem<'_>,
    c: [Matrix<C>; 2],
    density: [Matrix<C>; 2],
    f: [Matrix<C>; 2],
    energy: f64,
    (iterations, residual): (u32, f64),
    storage: Ctx,
) -> Result<State> {
    let [ca, cb] = c;
    let [pa, pb] = density;
    let [fa, fb] = f;
    let make =
        |c: Matrix<C>, density: Matrix<C>, fock: Matrix<C>, occupied: usize| -> Result<Channel> {
            let (orbital_energies, coefficients) = a::canonicalize(p.ctx, &fock, &c, occupied)?;
            a::orthonormal(p.ctx, p.h.overlap, &coefficients)?;
            let reconstructed = a::density(p.ctx, &coefficients, occupied)?;
            if a::difference(&reconstructed, &density) > 1e-8 {
                return Err(numeric(
                    "final canonicalization changed the occupied projector",
                ));
            }
            Ok(Channel {
                orbital_energies,
                coefficients,
                density,
                fock,
                occupied,
            })
        };
    let channels = [
        make(ca, pa, fa, p.occupied[0])?,
        make(cb, pb, fb, p.occupied[1])?,
    ];
    p.ctx.check_cancelled()?;
    Ok(State {
        energy_total: energy + p.h.constant.as_hartree(),
        energy_electronic: energy,
        energy_constant: p.h.constant.as_hartree(),
        channels,
        iterations,
        residual,
        contribution: p.metadata,
        _storage: storage,
    })
}
