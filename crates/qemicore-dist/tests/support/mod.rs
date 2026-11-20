//! Shared fixtures: a molecule, a density, and workers on threads.
#![allow(dead_code)]

use std::net::{SocketAddr, TcpListener};
use std::thread::JoinHandle;
use std::time::Duration;

use qemicore_common::ctx::Ctx;
use qemicore_dist::{Fault, SessionToken, Timeouts, WorkerOptions, serve};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

pub(crate) fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
        ],
        0,
        1,
    )
    .expect("water")
}

/// A symmetric density with every element distinct and some negative.
pub(crate) fn density(n: usize) -> Matrix<f64> {
    let mut d = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let v = 0.3 / (1.0 + (i + 2 * j) as f64) - 0.01 * j as f64;
            d.set(i, j, v);
            d.set(j, i, v);
        }
    }
    d
}

/// A density with no symmetry.
pub(crate) fn general(n: usize) -> Matrix<f64> {
    let mut d = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            d.set(
                i,
                j,
                0.2 / (1.0 + (2 * i + j) as f64) - 0.03 * (i as f64 - j as f64),
            );
        }
    }
    d
}

/// Short waits, so a lost worker is noticed quickly.
pub(crate) fn quick() -> Timeouts {
    Timeouts {
        connect: Duration::from_secs(10),
        heartbeat: Duration::from_millis(50),
        silence: Duration::from_millis(800),
    }
}

pub(crate) fn same_bits(a: &Matrix<f64>, b: &Matrix<f64>, what: &str) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()), "{what}: shape");
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}: {x:e} vs {y:e}");
    }
}

/// Workers serving on threads of this process, cancelled and joined on drop.
pub(crate) struct Threads {
    pub(crate) addresses: Vec<SocketAddr>,
    ctx: Ctx,
    handles: Vec<JoinHandle<()>>,
}

impl Threads {
    pub(crate) fn start(token: &SessionToken, faults: &[Option<Fault>]) -> Self {
        let ctx = Ctx::new();
        let mut addresses = Vec::new();
        let mut handles = Vec::new();
        for &fault in faults {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            addresses.push(listener.local_addr().expect("address"));
            let options = WorkerOptions {
                token: token.clone(),
                fault,
            };
            let ctx = ctx.clone();
            handles.push(std::thread::spawn(move || {
                let _ = serve(&listener, &options, &ctx);
            }));
        }
        Self {
            addresses,
            ctx,
            handles,
        }
    }
}

impl Drop for Threads {
    fn drop(&mut self) {
        self.ctx.cancel_token().cancel();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}
