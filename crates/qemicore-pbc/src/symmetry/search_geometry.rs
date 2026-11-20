//! Borrowed geometry for shared complete candidate enumeration.
use super::{candidates, enclosure::Frame, site_candidates::GaugedSite};
use crate::Crystal;
use qemicore_common::{Result, ctx::Ctx};
use std::borrow::Cow;

#[derive(Clone, Copy)]
pub(super) enum Input<'a> {
    Stored(&'a Crystal),
    Enclosed {
        frame: &'a Frame,
        species: &'a [u32],
        sites: &'a [GaugedSite],
    },
}

impl<'a> Input<'a> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Stored(c) => c.sites().len(),
            Self::Enclosed { species, .. } => species.len(),
        }
    }

    pub(super) fn species(self, i: usize) -> u32 {
        match self {
            Self::Stored(c) => c.sites()[i].z,
            Self::Enclosed { species, .. } => species[i],
        }
    }

    pub(super) fn periodic(self) -> [bool; 3] {
        match self {
            Self::Stored(c) => c.periodic(),
            Self::Enclosed { .. } => [true; 3],
        }
    }

    pub(super) fn frame(self) -> Result<Frame> {
        match self {
            Self::Stored(c) => Frame::new(c.lattice().vectors_bohr()),
            Self::Enclosed { frame, .. } => Ok(*frame),
        }
    }

    pub(super) fn sites(self, ctx: &Ctx) -> Result<Cow<'a, [GaugedSite]>> {
        match self {
            Self::Stored(c) => Ok(Cow::Owned(GaugedSite::prepare(ctx, c)?)),
            Self::Enclosed { sites, .. } => Ok(Cow::Borrowed(sites)),
        }
    }

    pub(super) fn rotations(
        self,
        ctx: &Ctx,
        strain: f64,
        limits: candidates::Limits,
    ) -> Result<candidates::Candidates<'_>> {
        match self {
            Self::Stored(c) => candidates::run(ctx, c.lattice(), strain, limits),
            Self::Enclosed { frame, .. } => candidates::run_enclosed(ctx, frame, strain, limits),
        }
    }
}
