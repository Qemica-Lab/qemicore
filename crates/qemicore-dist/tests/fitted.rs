//! The density-fitted build distributed over workers on threads and in
//! separate processes. Every equality is on bit patterns.

mod support;

use std::io::{BufRead, BufReader};
use std::net::SocketAddr;
use std::process::{Command, Stdio};

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dist::df::{self, DistributedDf};
use qemicore_dist::{Cluster, Fault, Session, SessionToken, Tiling};
use qemicore_ints::direct::tasks::Parts;
use qemicore_ints::repulsion::Repulsion;
use qemicore_ints::rij::tasks::Exchange;
use qemicore_ints::{MdEngine, rij};
use qemicore_mol::Molecule;
use qemicore_scf::driver::{DEFAULT_AUXILIARY, FockBuild, ScfSettings};
use qemicore_scf::{provider, rhf, uhf};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::{Orbitals, TwoElectron};

use support::{Threads, density, general, quick, same_bits, water};

fn bases(mol: &Molecule) -> (BasisSet, BasisSet) {
    (
        BasisSet::build("STO-3G", mol).expect("basis"),
        BasisSet::build(DEFAULT_AUXILIARY, mol).expect("auxiliary"),
    )
}

fn fitted(
    ctx: &Ctx,
    token: &SessionToken,
    addresses: &[SocketAddr],
    tiling: Tiling,
) -> DistributedDf {
    let (basis, auxiliary) = bases(&water());
    let cluster = Cluster {
        workers: addresses.to_vec(),
        token: token.clone(),
        timeouts: quick(),
    };
    let session = Session::connect(ctx, &cluster).expect("connect");
    DistributedDf::new(ctx, &basis, &auxiliary, tiling, session).expect("fit")
}

fn orbitals(n: usize) -> Matrix<f64> {
    let mut c = Matrix::zeros(n, n);
    for i in 0..n {
        for k in 0..n {
            c.set(i, k, 0.1 * ((i * 7 + k * 3) % 11) as f64 - 0.4);
        }
    }
    c
}

/// At one auxiliary function per tile every contraction is the in-process
/// fitted one, bit for bit, at zero to three workers; a lost worker changes
/// nothing.
#[test]
fn fitted_jk_is_the_in_process_build_bit_for_bit_at_zero_to_three_workers() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    let mut faults = vec![vec![], vec![None], vec![None, None], vec![None, None, None]];
    faults.push(vec![None, Some(Fault::Abandon { after: 2 }), None]);
    for faults in faults {
        let workers = Threads::start(&token, &faults);
        let jk = fitted(&ctx, &token, &workers.addresses, Tiling::EXACT);
        let reference = jk.fitted().clone();
        let n = reference.nbf;
        let (d, g) = (density(n), general(n));
        let e = g.axpy(1.0, &g.transpose()).expect("symmetric");
        let what = format!("{} workers", faults.len());
        let (j, k) = jk.build_jk(&ctx, &d).expect("jk");
        same_bits(&j, &rij::coulomb(&ctx, &d, &reference).expect("j"), &what);
        same_bits(
            &k,
            &rij::exchange_symmetric(&ctx, &d, &reference).expect("k"),
            &what,
        );
        let c = orbitals(n);
        let hint = Orbitals {
            coefficients: &c,
            occupied: 3,
            scale: 2.0,
        };
        let (_, ko) = jk.build_jk_from_orbitals(&ctx, &d, hint).expect("orbitals");
        same_bits(
            &ko,
            &rij::exchange_from_orbitals(&ctx, &c, 3, 2.0, &reference).expect("k"),
            &what,
        );
        let (ja, ka, jb, kb) = jk.build_jk_pair(&ctx, &d, &e).expect("pair");
        let native = Repulsion::Fitted(reference.clone());
        let (na, nka, nb, nkb) = native.build_jk_pair(&ctx, &d, &e).expect("native pair");
        for (got, want) in [(&ja, &na), (&ka, &nka), (&jb, &nb), (&kb, &nkb)] {
            same_bits(got, want, &what);
        }
        same_bits(
            &jk.build_exchange_general(&ctx, &g).expect("general"),
            &rij::exchange_general(&ctx, &g, &reference).expect("general"),
            &what,
        );
        if faults.len() == 3 && faults[1].is_some() {
            assert_eq!(jk.ledger().lost.len(), 1, "{:?}", jk.ledger());
        }
    }
}

/// A longer tile associates the terms differently, and still gives the same
/// bits at every worker count.
#[test]
fn a_longer_fitted_tile_is_independent_of_the_worker_count() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    let mut reference: Option<(Matrix<f64>, Matrix<f64>)> = None;
    for count in [0, 2, 3] {
        let workers = Threads::start(&token, &vec![None; count]);
        let jk = fitted(&ctx, &token, &workers.addresses, Tiling { tile_tasks: 7 });
        let d = density(jk.fitted().nbf);
        let (j, k) = jk.build_jk(&ctx, &d).expect("jk");
        match &reference {
            None => reference = Some((j, k)),
            Some((rj, rk)) => {
                same_bits(&j, rj, "J");
                same_bits(&k, rk, "K");
            }
        }
        assert!(jk.identity().contains("7 auxiliary function(s) per tile"));
    }
    let workers = Threads::start(&token, &[None]);
    let jk = fitted(&ctx, &token, &workers.addresses, Tiling::EXACT);
    let d = density(jk.fitted().nbf);
    let both = jk
        .build(&ctx, &[&d], Parts::BOTH, Exchange::General)
        .expect("general pass");
    same_bits(
        &both[0].1,
        &rij::exchange_general(&ctx, &d, jk.fitted()).expect("general"),
        "K general",
    );
}

/// The distributed fitted RHF and UHF are the supplied-interaction driver
/// over the in-process fitted integrals, and the native density-fitted RHF
/// and UHF, to the bit, at two and three workers.
#[test]
fn fitted_rhf_and_uhf_are_the_in_process_fitted_scf_bit_for_bit() {
    let ctx = Ctx::new();
    let mol = water();
    let (basis, auxiliary) = bases(&mol);
    let engine = MdEngine::new();
    let token = SessionToken::generate().expect("token");
    let reference =
        Repulsion::Fitted(qemicore_ints::df::fit(&ctx, &basis, &auxiliary).expect("fit"));
    let cation = Molecule::new(mol.atoms.clone(), 1, 2).expect("cation");
    for count in [2, 3] {
        let workers = Threads::start(&token, &vec![None; count]);
        let jk = fitted(&ctx, &token, &workers.addresses, Tiling::EXACT);
        let interaction = provider::Interaction {
            provider: &reference,
            ..jk.interaction()
        };
        let want = provider::run_rhf(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            interaction,
            None,
        )
        .expect("in process");
        let got = df::run_rhf(&ctx, &mol, &basis, &engine, ScfSettings::default(), &jk)
            .expect("distributed");
        assert_eq!(
            got.scf.energy_total.to_bits(),
            want.scf.energy_total.to_bits(),
            "{count} workers"
        );
        same_bits(
            &got.scf.coefficients,
            &want.scf.coefficients,
            "coefficients",
        );
        let native = rhf::run(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings {
                fock: FockBuild::DensityFitted {
                    auxiliary: DEFAULT_AUXILIARY,
                },
                ..ScfSettings::default()
            },
        )
        .expect("native fitted");
        assert_eq!(
            got.scf.energy_total.to_bits(),
            native.energy_total.to_bits(),
            "native fitted RHF: {} vs {}",
            got.scf.energy_total,
            native.energy_total
        );
        let want = provider::run_uhf(
            &ctx,
            &cation,
            &basis,
            &engine,
            ScfSettings::default(),
            interaction,
            None,
        )
        .expect("in process uhf");
        let got = df::run_uhf(&ctx, &cation, &basis, &engine, ScfSettings::default(), &jk)
            .expect("distributed uhf");
        assert_eq!(
            got.scf.energy_total.to_bits(),
            want.scf.energy_total.to_bits(),
            "UHF, {count} workers"
        );
        assert_eq!(got.scf.iterations, want.scf.iterations);
        let native = uhf::run(
            &ctx,
            &cation,
            &basis,
            &engine,
            ScfSettings {
                fock: FockBuild::DensityFitted {
                    auxiliary: DEFAULT_AUXILIARY,
                },
                ..ScfSettings::default()
            },
        )
        .expect("native fitted uhf");
        assert_eq!(
            got.scf.energy_total.to_bits(),
            native.energy_total.to_bits(),
            "native fitted UHF: {} vs {}",
            got.scf.energy_total,
            native.energy_total
        );
    }
}

/// Two worker processes fit the tensor themselves and return the
/// in-process bits.
#[test]
fn worker_processes_fit_the_same_tensor_and_return_the_in_process_bits() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    let mut children = Vec::new();
    let mut addresses = Vec::new();
    for _ in 0..2 {
        let mut child = Command::new(env!("CARGO_BIN_EXE_qemicore-dist-worker"))
            .args(["--listen", "127.0.0.1:0"])
            .env("QEMICORE_DIST_TOKEN", token.to_hex())
            .env("RAYON_NUM_THREADS", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn worker");
        let mut line = String::new();
        BufReader::new(child.stdout.take().expect("stdout"))
            .read_line(&mut line)
            .expect("first line");
        addresses.push(
            line.trim()
                .strip_prefix("listening on ")
                .expect("address line")
                .parse()
                .expect("address"),
        );
        children.push(child);
    }
    let jk = fitted(&ctx, &token, &addresses, Tiling::EXACT);
    let d = density(jk.fitted().nbf);
    let (j, k) = jk.build_jk(&ctx, &d).expect("jk");
    same_bits(&j, &rij::coulomb(&ctx, &d, jk.fitted()).expect("j"), "J");
    same_bits(
        &k,
        &rij::exchange_symmetric(&ctx, &d, jk.fitted()).expect("k"),
        "K",
    );
    assert_eq!(jk.ledger().tiles_local, 0);
    drop(jk);
    for mut child in children {
        let _ = child.kill();
        let _ = child.wait();
    }
}
