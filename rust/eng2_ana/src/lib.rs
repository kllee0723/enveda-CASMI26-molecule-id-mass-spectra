use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

fn threads() -> usize {
    std::env::var("ENG2_RS_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 64)
}

fn select_score(original: f64, shifted: f64) -> f64 {
    if original > shifted {
        original
    } else {
        shifted
    }
}

fn entropy(values: &[f32]) -> f64 {
    values
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| f64::from(-p * p.ln()))
        .sum()
}

fn plogp(p: f64) -> f64 {
    if p > 0.0 {
        p * p.ln()
    } else {
        0.0
    }
}

fn raw_stats(p: &[f32]) -> (f64, f64) {
    let mut total = 0.0;
    let mut entropy = 0.0;
    for &v in p {
        if !v.is_finite() || v < 0.0 {
            return (f64::NAN, f64::NAN);
        }
        total += f64::from(v);
        entropy += plogp(f64::from(v));
    }
    (total, entropy)
}

#[pyfunction]
fn prepare<'py>(
    py: Python<'py>,
    offsets: PyReadonlyArray1<'py, i64>,
    rit: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let offsets = offsets.as_slice()?;
    let rit = rit.as_slice()?;
    let data = py
        .allow_threads(|| {
            let mut out = Vec::with_capacity(offsets.len().saturating_sub(1) * 2);
            for window in offsets.windows(2) {
                let (a, b) = (window[0], window[1]);
                if b <= a {
                    out.extend([0.0, 0.0]);
                } else {
                    let (a, b) = (usize::try_from(a).ok()?, usize::try_from(b).ok()?);
                    let (t, e) = raw_stats(rit.get(a..b)?);
                    out.extend([t, e]);
                }
            }
            Some(out)
        })
        .ok_or_else(|| PyValueError::new_err("invalid representative offsets"))?;
    Ok(data.into_pyarray_bound(py))
}

struct Query<'a> {
    masses: &'a [f32],
    intensities: &'a [f32],
    entropy: f64,
    tolerance: f64,
}

impl Query<'_> {
    fn sparse_similarity(
        &self,
        masses: &[f32],
        intensities: &[f32],
        entropy: f64,
        shift: Option<f32>,
        query_stats: (f64, f64),
        rep_stats: (f64, f64),
    ) -> f64 {
        let (mut total, mut raw_entropy) =
            (query_stats.0 + rep_stats.0, query_stats.1 + rep_stats.1);
        let (mut i, mut j) = (0, 0);
        while i < self.masses.len() && j < masses.len() {
            let mass = shift.map_or(masses[j], |s| masses[j] + s);
            let diff = f64::from(self.masses[i] - mass);
            if diff < -self.tolerance {
                i += 1;
            } else if diff > self.tolerance {
                j += 1;
            } else {
                let p = self.intensities[i];
                let q = intensities[j];
                let sum = f64::from(p + q);
                total += sum - f64::from(p) - f64::from(q);
                raw_entropy += plogp(sum) - plogp(f64::from(p)) - plogp(f64::from(q));
                i += 1;
                j += 1;
            }
        }
        if total <= 0.0 {
            return 0.0;
        }
        // For the merged probabilities v = p / total, H(v) = ln(total) - sum(p ln p) / total.
        let merged = total.ln() - raw_entropy / total;
        1.0 - (2.0 * merged - self.entropy - entropy) / f64::ln(4.0)
    }

    fn similarity(
        &self,
        masses: &[f32],
        intensities: &[f32],
        entropy: f64,
        shift: Option<f32>,
        buffer: &mut Vec<f64>,
    ) -> f64 {
        buffer.clear();
        let mut i = 0;
        let mut j = 0;
        while i < self.masses.len() && j < masses.len() {
            let mass = shift.map_or(masses[j], |s| masses[j] + s);
            let diff = f64::from(self.masses[i] - mass);
            if diff < -self.tolerance {
                buffer.push(f64::from(self.intensities[i]));
                i += 1;
            } else if diff > self.tolerance {
                buffer.push(f64::from(intensities[j]));
                j += 1;
            } else {
                buffer.push(f64::from(self.intensities[i] + intensities[j]));
                i += 1;
                j += 1;
            }
        }
        buffer.extend(self.intensities[i..].iter().copied().map(f64::from));
        buffer.extend(intensities[j..].iter().copied().map(f64::from));
        let total: f64 = buffer.iter().sum();
        if total <= 0.0 {
            return 0.0;
        }
        let merged: f64 = buffer
            .iter()
            .map(|p| p / total)
            .filter(|&p| p > 0.0)
            .map(|p| -p * p.ln())
            .sum();
        1.0 - (2.0 * merged - self.entropy - entropy) / f64::ln(4.0)
    }
}

#[pyfunction]
fn thread_count() -> usize {
    threads()
}

#[pyfunction]
#[pyo3(signature = (qmz, qp, lo, hi, roff, rmz, rit, tol, shift, sb, maxlen, prepared=None))]
#[allow(clippy::too_many_arguments)]
fn search_shift_pre2<'py>(
    py: Python<'py>,
    qmz: PyReadonlyArray1<'py, f32>,
    qp: PyReadonlyArray1<'py, f32>,
    lo: usize,
    hi: usize,
    roff: PyReadonlyArray1<'py, i64>,
    rmz: PyReadonlyArray1<'py, f32>,
    rit: PyReadonlyArray1<'py, f32>,
    tol: f64,
    shift: PyReadonlyArray1<'py, f32>,
    sb: PyReadonlyArray1<'py, f64>,
    maxlen: usize,
    prepared: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (qmz, qp, offsets, rmz, rit, shift, sb) = (
        qmz.as_slice()?,
        qp.as_slice()?,
        roff.as_slice()?,
        rmz.as_slice()?,
        rit.as_slice()?,
        shift.as_slice()?,
        sb.as_slice()?,
    );
    if qp.len() != qmz.len()
        || rmz.len() != rit.len()
        || lo > hi
        || hi >= offsets.len()
        || hi > sb.len()
        || shift.len() != hi - lo
    {
        return Err(PyValueError::new_err(
            "inconsistent spectrum or index dimensions",
        ));
    }

    let prepared = prepared.as_ref().map(|p| p.as_slice()).transpose()?;
    if prepared.is_some_and(|p| p.len() / 2 < hi) {
        return Err(PyValueError::new_err(
            "invalid prepared representative dimensions",
        ));
    }
    let query_stats = raw_stats(qp);
    let query = Query {
        masses: qmz,
        intensities: qp,
        entropy: entropy(qp),
        tolerance: tol,
    };
    let mut scores = vec![0.0; hi - lo];
    let nthreads = threads().min(scores.len().div_ceil(256).max(1));
    let compute = |first: usize, output: &mut [f32]| -> bool {
        let mut buffer = Vec::new();
        for (i, output) in (first..).zip(output) {
            let (a, b) = (offsets[lo + i], offsets[lo + i + 1]);
            if b <= a {
                continue;
            }
            if a < 0 || b as usize > rmz.len() || (b - a) as usize > maxlen {
                return false;
            }
            let interval = a as usize..b as usize;
            let masses = &rmz[interval.clone()];
            let intensities = &rit[interval];
            let e = sb[lo + i];
            let rep = prepared.map(|p| (p[2 * (lo + i)], p[2 * (lo + i) + 1]));
            let mut similarity = |sh| match rep {
                Some(r) if r.0.is_finite() && query_stats.0.is_finite() => {
                    query.sparse_similarity(masses, intensities, e, sh, query_stats, r)
                }
                _ => query.similarity(masses, intensities, e, sh, &mut buffer),
            };
            let x = similarity(None);
            let sh = shift[i];
            *output = if f64::from(sh) > -0.001 && f64::from(sh) < 0.001 {
                x
            } else {
                let y = similarity(Some(sh));
                select_score(x, y)
            } as f32;
        }
        true
    };
    let valid = py.allow_threads(|| {
        if nthreads == 1 {
            return compute(0, &mut scores);
        }
        let chunk = scores.len().div_ceil(nthreads);
        // These threads join before returning. No persistent pool can be inherited on fork.
        std::thread::scope(|scope| {
            let workers: Vec<_> = scores
                .chunks_mut(chunk)
                .enumerate()
                .map(|(i, out)| scope.spawn(move || compute(i * chunk, out)))
                .collect();
            workers
                .into_iter()
                .fold(true, |ok, worker| worker.join().unwrap() && ok)
        })
    });
    if !valid {
        return Err(PyValueError::new_err(
            "representative offsets exceed the spectrum store or maxlen",
        ));
    }
    Ok(scores.into_pyarray_bound(py))
}

#[pymodule]
fn eng2_ana(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(thread_count, module)?)?;
    module.add_function(wrap_pyfunction!(prepare, module)?)?;
    module.add_function(wrap_pyfunction!(search_shift_pre2, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::select_score;

    #[test]
    fn shifted_value_wins_when_original_is_not_greater() {
        assert_eq!(select_score(f64::NAN, 0.5), 0.5);
        assert!(select_score(0.5, f64::NAN).is_nan());
        assert!(select_score(0.0, -0.0).is_sign_negative());
        assert_eq!(select_score(0.6, 0.5), 0.6);
    }
}
