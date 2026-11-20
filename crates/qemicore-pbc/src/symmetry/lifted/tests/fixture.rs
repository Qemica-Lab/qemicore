use super::{Operation, Resolution, SiteImage};

type ScrewFixture = (
    Vec<[[i32; 3]; 3]>,
    Vec<[i32; 3]>,
    Vec<[i32; 3]>,
    Vec<SiteImage>,
);

fn multiply(a: [[i32; 3]; 3], b: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn act(r: [[i32; 3]; 3], f: [i32; 3]) -> [i32; 3] {
    r.map(|row| (0..3).map(|j| row[j] * f[j]).sum())
}

pub(super) fn screws(shear: i32) -> ScrewFixture {
    let quarter = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
    let half = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
    let p = [[1, shear, 0], [0, 1, 0], [0, 0, 1]];
    let inverse = [[1, -shear, 0], [0, 1, 0], [0, 0, 1]];
    let origin = [692, 868, 476];
    let mut rotations = Vec::new();
    let mut translations = Vec::new();
    for coset in [Operation::IDENTITY.rotation, half] {
        let mut power = Operation::IDENTITY.rotation;
        for k in 0..4 {
            let r = multiply(power, coset);
            let rotated_origin = act(r, origin);
            let translation = std::array::from_fn(|a| {
                origin[a] - rotated_origin[a] + if a == 2 { k * 1000 } else { 0 }
            });
            rotations.push(multiply(multiply(p, r), inverse));
            translations.push(act(p, translation));
            power = multiply(power, quarter);
        }
    }
    let mut sites = Vec::new();
    for seed in [[548, 932, 1676], [772, 1084, 1348]] {
        let seed = act(p, std::array::from_fn(|a| seed[a] + origin[a]));
        for (r, t) in rotations.iter().zip(&translations) {
            let image = act(*r, seed);
            sites.push(std::array::from_fn(|a| (image[a] + t[a]).rem_euclid(4000)));
        }
    }
    let mut images = Vec::new();
    for (r, t) in rotations.iter().zip(&translations) {
        for f in &sites {
            let image = act(*r, *f);
            let image: [i32; 3] = std::array::from_fn(|a| image[a] + t[a]);
            let wrapped = image.map(|v| v.rem_euclid(4000));
            let target = sites
                .iter()
                .position(|f| *f == wrapped)
                .expect("complete orbit");
            let shift = std::array::from_fn(|a| (image[a] - sites[target][a]) / 4000);
            images.push(SiteImage { target, shift });
        }
    }
    (rotations, translations, sites, images)
}

pub(super) fn cyclic(order: usize) -> (Vec<[[i32; 3]; 3]>, Vec<SiteImage>) {
    let rotations = vec![Operation::IDENTITY.rotation; order];
    let images = (0..order)
        .flat_map(|g| {
            (0..order).map(move |i| SiteImage {
                target: (i + g) % order,
                shift: [i32::try_from((i + g) / order).unwrap(), 0, 0],
            })
        })
        .collect();
    (rotations, images)
}

pub(super) fn project(
    rotations: &[[[i32; 3]; 3]],
    images: &[SiteImage],
    out: &Resolution<'_>,
    sites: &[[f64; 3]],
) -> Vec<[f64; 3]> {
    let mut projected = vec![[0.; 3]; sites.len()];
    let m = f64::from(out.denominator());
    for (g, r) in rotations.iter().enumerate() {
        for (i, f) in sites.iter().enumerate() {
            let image = images[g * sites.len() + i];
            for (axis, sum) in projected[image.target].iter_mut().enumerate() {
                *sum += ((0..3).map(|j| f64::from(r[axis][j]) * f[j]).sum::<f64>()
                    + out.translation_numerators()[g][axis] as f64 / m
                    - f64::from(image.shift[axis]))
                    / m;
            }
        }
    }
    projected
}
