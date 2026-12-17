use crate::Float;
use ndarray::{Array, Array1, Array2};
use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Normal;

pub fn spiral_data(
    points: usize,
    classes: usize,
) -> (Array2<Float>, Array1<Float>) {
    let mut y: Array<Float, ndarray::Dim<[usize; 1]>> =
        Array::zeros(points * classes);
    let mut x = Vec::with_capacity(points * classes * 2);

    for class_number in 0..classes {
        let r = Array::linspace(0.0, 1.0, points);
        let t = (Array::linspace(
            (class_number * 4) as Float,
            ((class_number + 1) * 4) as Float,
            points,
        ) + Array::random(points, Normal::new(0.0, 1.0).unwrap())
            * 0.2)
            * 2.5;
        let r2 = r.clone();
        let mut c = Vec::<Float>::new();
        for (x, y) in (r * t.map(|x| (x).sin()))
            .iter()
            .zip((r2 * t.map(|x| (x).cos())).iter())
        {
            c.push(*x);
            c.push(*y);
        }
        for (ix, n) in ((points * class_number)..(points * (class_number + 1)))
            .zip((0..).step_by(2))
        {
            x.push(c[n]);
            x.push(c[n + 1]);
            y[ix] = class_number as Float;
        }
    }
    (
        ndarray::ArrayBase::from_shape_vec((points * classes, 2), x).unwrap(),
        y,
    )
}
