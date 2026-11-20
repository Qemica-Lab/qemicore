// Generated once by PySCF 2.13.0 (numpy 2.4.5, python 3.13.11) on 2026-10-18;
// script and provenance in GW.md. Water, cc-pVDZ, HOMO = MO 4, LUMO = MO 5.
// Pairs are (HOMO, LUMO) quasiparticle energies in Hartree.

pub(crate) struct Case {
    pub(crate) energy: f64,
    pub(crate) mo_homo: f64,
    pub(crate) mo_lumo: f64,
    pub(crate) rpa_lowest: f64,
    pub(crate) exact_iter: (f64, f64),
    pub(crate) exact_lin: (f64, f64),
    pub(crate) ac_iter: (f64, f64),
    /// The AC iterative solution re-solved on PySCF's own Padé coefficients
    /// with the standard continued fraction (GW.md).
    pub(crate) ac_iter_standard_thiele: (f64, f64),
    pub(crate) ac_lin: (f64, f64),
    pub(crate) ac_frozen1_iter: (f64, f64),
}

pub(crate) const NAUX: usize = 84;

pub(crate) const HF: Case = Case {
    energy: -76.02676567312002,
    mo_homo: -0.493132526187674,
    mo_lumo: 0.18543667779933504,
    rpa_lowest: 0.6972511959638328,
    exact_iter: (-0.446798198865, 0.172919817415),
    exact_lin: (-0.446840579563, 0.172920275556),
    ac_iter: (-0.446773936649, 0.172906258406),
    ac_iter_standard_thiele: (-0.446773936641, 0.172906258401),
    ac_lin: (-0.446816379929, 0.172906718582),
    ac_frozen1_iter: (-0.446873386303, 0.172882590345),
};

pub(crate) const PBE: Case = Case {
    energy: -76.33345764564044,
    mo_homo: -0.22486543821943217,
    mo_lumo: 0.03410839472901195,
    rpa_lowest: 0.28115623771884474,
    exact_iter: (-0.410491596210, 0.172907958350),
    exact_lin: (-0.413862023484, 0.173149714278),
    ac_iter: (-0.410447515282, 0.172884179200),
    ac_iter_standard_thiele: (-0.410461716691, 0.172884180831),
    ac_lin: (-0.413826297750, 0.173126850965),
    ac_frozen1_iter: (-0.410544561809, 0.172838343321),
};
