//! Shared observers for actual fixed and selected-family reference contractions.
use qemicore_common::ctx::{Ctx, Detail, Progress, ProgressSink};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

pub(super) struct Watch {
    root: Ctx,
    fixed_peak: Option<u64>,
    cancel: bool,
    pub(super) mulliken: AtomicUsize,
    pub(super) lowdin: AtomicUsize,
    pub(super) spin: AtomicUsize,
    moments: [AtomicUsize; 4],
    esp: AtomicUsize,
    cancel_esp_return: bool,
}

impl Watch {
    pub(super) fn new(root: &Ctx, fixed_peak: Option<u64>, cancel: bool) -> Arc<Self> {
        Arc::new(Self {
            root: root.clone(),
            fixed_peak,
            cancel,
            mulliken: AtomicUsize::new(0),
            lowdin: AtomicUsize::new(0),
            spin: AtomicUsize::new(0),
            moments: std::array::from_fn(|_| AtomicUsize::new(0)),
            esp: AtomicUsize::new(0),
            cancel_esp_return: false,
        })
    }

    pub(super) fn counts(&self) -> [usize; 3] {
        [&self.mulliken, &self.lowdin, &self.spin].map(|n| n.load(Ordering::SeqCst))
    }

    pub(super) fn moment_counts(&self) -> [usize; 4] {
        std::array::from_fn(|i| self.moments[i].load(Ordering::SeqCst))
    }

    pub(super) fn for_esp(root: &Ctx, fixed_peak: Option<u64>, cancel_return: bool) -> Arc<Self> {
        let mut watch = Self::new(root, fixed_peak, false);
        Arc::get_mut(&mut watch).unwrap().cancel_esp_return = cancel_return;
        watch
    }

    pub(super) fn esp_count(&self) -> usize {
        self.esp.load(Ordering::SeqCst)
    }
}

impl ProgressSink for Watch {
    fn emit(&self, event: &Progress) {
        if event.stage.contains("/esp-owned/") {
            assert!(self.root.memory().used() > 16 << 20);
            if let Some(peak) = self.fixed_peak {
                assert_eq!(self.root.memory().used(), peak);
            }
            if matches!(event.detail, Detail::Enter) {
                self.esp.fetch_add(1, Ordering::SeqCst);
            }
            if self.cancel_esp_return && matches!(event.detail, Detail::Leave { .. }) {
                self.root.cancel_token().cancel();
            }
            return;
        }
        if !matches!(event.detail, Detail::Enter) {
            return;
        }
        let moment = ["dipole", "quadrupole", "octupole", "hexadecapole"]
            .iter()
            .position(|name| event.stage.ends_with(&format!("/native-moments/{name}")));
        let counter = if let Some(index) = moment {
            &self.moments[index]
        } else if event.stage.ends_with("/population/mulliken") {
            &self.mulliken
        } else if event.stage.ends_with("/population/lowdin") {
            &self.lowdin
        } else if event.stage.ends_with("/population/spin") {
            &self.spin
        } else {
            return;
        };
        counter.fetch_add(1, Ordering::SeqCst);
        if let Some(peak) = self.fixed_peak {
            // Native/provider reservations coexist with the independently
            // admitted atomic output. These are the complete fixed plan bytes.
            assert_eq!(self.root.memory().used(), peak);
        }
        if self.cancel && event.stage.ends_with("/population/lowdin") {
            self.root.cancel_token().cancel();
        }
    }
}
