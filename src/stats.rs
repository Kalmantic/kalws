//! Small statistics helpers for check reports.

/// Wilson score interval for a binomial proportion.
pub fn wilson_interval(successes: usize, n: usize, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let n = n as f64;
    let p = successes as f64 / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = p + z2 / (2.0 * n);
    let margin = z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt();
    (((center - margin) / denom).max(0.0), ((center + margin) / denom).min(1.0))
}

/// Bootstrap percentile interval for the mean of `values`.
pub fn bootstrap_mean_ci(values: &[f64], rounds: usize, seed: u64) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    if values.len() == 1 || rounds == 0 {
        return (mean, mean, mean);
    }
    let mut rng = seed | 1;
    let mut means = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let mut sum = 0.0;
        for _ in 0..values.len() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let idx = (rng as usize) % values.len();
            sum += values[idx];
        }
        means.push(sum / values.len() as f64);
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = means[rounds * 25 / 1000]; // 2.5th percentile of `rounds`
    let hi = means[(rounds * 975 / 1000).min(rounds - 1)];
    (mean, lo, hi)
}
