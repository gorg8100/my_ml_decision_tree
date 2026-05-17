use super::*;
use my_functools::*;

use ordered_float::OrderedFloat;
use std::collections::HashMap;

pub fn all_params_mse_sse_loss(dataset_view: &[&Vec<f32>]) -> (f32, f32) {
    let mut sum_y: f32 = 0.;
    let mut sum_sq: f32 = 0.;
    for row in dataset_view {
        sum_y += row.last().unwrap();
        sum_sq += row.last().unwrap().powi(2);
    }
    (sum_y, sum_sq)
}

pub fn sse_loss(sum_y: f32, sum_sq: f32, n: usize) -> f32 {
    sum_sq - ((sum_y.powi(2)) / n as f32)
}

pub fn mse_loss(sum_y: f32, sum_sq: f32, n: usize) -> f32 {
    sse_loss(sum_y, sum_sq, n) / n as f32
}

pub fn all_params_miscl_entr_gini_loss(
    dataset_view: &[&Vec<f32>],
) -> HashMap<OrderedFloat<f32>, usize> {
    let mut class_distribution: HashMap<OrderedFloat<f32>, usize> = Default::default();
    for row in dataset_view {
        let y = *row.last().unwrap();
        class_distribution_update(&mut class_distribution, y);
    }
    return class_distribution;
}

pub fn misclassification_loss(
    class_distribution: &HashMap<OrderedFloat<f32>, usize>,
    n: usize,
) -> f32 {
    let max_distr = class_distribution
        .iter()
        .max_by_key(|entry| entry.1)
        .unwrap()
        .1;

    1. - *max_distr as f32 / n as f32
}

pub fn entropy_loss(class_distribution: &HashMap<OrderedFloat<f32>, usize>, n: usize) -> f32 {
    let class_distr_values: Vec<&usize> = class_distribution.values().collect();
    let mut ret: f32 = 0.;
    for value in class_distr_values {
        let p = *value as f32 / n as f32;
        ret += p * p.log2();
    }
    -ret
}

pub fn gini_loss(class_distribution: &HashMap<OrderedFloat<f32>, usize>, n: usize) -> f32 {
    let class_distr_values: Vec<&usize> = class_distribution.values().collect();
    let mut ret: f32 = 0.;
    for value in class_distr_values {
        let p = *value as f32 / n as f32;
        ret += p.powi(2);
    }
    1. - ret
}

pub fn calculate_classic_loss(y: &Vec<f32>, y_true: &Vec<f32>, loss_function: LossFunction) -> f32 {
    match loss_function {
        LossFunction::SSE => {
            return classic_sse_loss(y, y_true);
        }
        LossFunction::MSE => {
            return classic_mse_loss(y, y_true);
        }
        LossFunction::Misclassification => {
            return classic_misclassification_loss(y, y_true);
        }
        LossFunction::Entropy => {
            return classic_cross_entropy_loss(y, y_true);
        }
        LossFunction::Gini => {
            panic!("gini loss cannot be used as a classical loss function");
        }
    }
}

fn classic_sse_loss(y: &Vec<f32>, y_true: &Vec<f32>) -> f32 {
    let mut ret: f32 = 0.;
    for index in 0..y.len() {
        ret += (y[index] - y_true[index]).powi(2);
    }
    return ret;
}

fn classic_mse_loss(y: &Vec<f32>, y_true: &Vec<f32>) -> f32 {
    return classic_sse_loss(y, y_true) / y.len() as f32;
}

fn classic_misclassification_loss(y: &Vec<f32>, y_true: &Vec<f32>) -> f32 {
    let mut correctly_predicted: usize = 0;
    for index in 0..y.len() {
        if y[index] != y_true[index] {
            correctly_predicted += 1;
        }
    }
    return correctly_predicted as f32 / y.len() as f32;
}

fn classic_cross_entropy_loss(y: &Vec<f32>, y_true: &Vec<f32>) -> f32 {
    let mut y_class_distribution: HashMap<OrderedFloat<f32>, usize> = Default::default();
    let mut y_true_class_distribution: HashMap<OrderedFloat<f32>, usize> = Default::default();
    let mut ret: f32 = 0.;
    for index in 0..y.len() {
        class_distribution_update(&mut y_class_distribution, y[index]);
        class_distribution_update(&mut y_true_class_distribution, y_true[index]);
    }
    let k = y_true_class_distribution.keys().len();
    let n = y_true.len();
    let a: f32 = 1e-6;
    let mut ni_true;
    let mut ni_y;
    for key in y_true_class_distribution.keys() {
        ni_true = y_true_class_distribution[key];
        if y_class_distribution.get(key) == None {
            ni_y = 0;
        } else {
            ni_y = y_class_distribution[key];
        }
        let p: f32 = laplace_smoothing(ni_true, n, a, k);
        let q: f32 = laplace_smoothing(ni_y, n, a, k);
        ret += p * q.log2();
    }
    return -ret / y.len() as f32;
}

